# thyra/readers/imzml/imzml_reader.py
import io
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import (
    Any,
    Dict,
    Generator,
    List,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    Union,
    cast,
)

# The stdlib XML parser, used to read part of a document pyimzml parses in full
# with the same stdlib parser -- see _spectrum_list_head, which runs just before
# that parse, and _first_spectrum_array_lengths, which runs just after it. Thyra
# does depend on defusedxml, hard, and the Bruker `.mis` parser imports it
# unconditionally; it is deliberately not used here, because it would not change
# what is exposed: these two only read documents the reader is already committed
# to handing to pyimzml's own undefended xml.etree parse, and neither reads
# further into one than that parse does.
from xml.etree import ElementTree  # nosec B405

import numpy as np
from numpy.typing import NDArray
from pyimzml.ImzMLParser import ImzMLParser
from pyimzml.metadata import Metadata
from tqdm import tqdm

from ...core.base_extractor import MetadataExtractor
from ...core.base_reader import BaseMSIReader, summed_peak_mask
from ...core.drop_tally import DropTally
from ...core.mass_axis import (
    DEFAULT_MAX_MASS_AXIS_LENGTH,
    MassAxisAccumulator,
    validate_max_mass_axis_length,
)
from ...core.mobility import MobilityAxis, classify_mobility_array, value_span
from ...core.registry import register_reader
from ...errors import ConversionRefused
from ...metadata.constants import (
    POLARITY_OF_ACCESSION,
    ImzMLAccessions,
    normalize_spectrum_type,
)
from ...metadata.extractors.imzml_extractor import ImzMLMetadataExtractor
from ...utils.imzml_compression import (
    ENCODED_LENGTH_ACCESSION,
    NO_COMPRESSION_NAME,
    compression_terms,
    decode_zlib_array,
    encoded_lengths,
    is_zlib,
)
from ...utils.imzml_coordinate_base import (
    Z_GROUP_ATTRIBUTE,
    Z_STATES_ATTRIBUTE,
    coordinate_bases,
    z_is_stated,
)
from ...utils.ms_levels import MS_LEVELS_ATTRIBUTE, imzml_left_out
from ...utils.pyimzml_direct import (
    read_intensities_direct,
    read_spectrum,
    read_spectrum_mzs_only,
)
from ._pyimzml_compat import (
    ensure_lenient_cv_param_values,
    ensure_spectrum_check,
    ensure_spectrum_term_fix,
)
from .mobility_array import (
    BINARY_TYPE_ACCESSIONS,
    MobilityArraySpec,
    collect_array_offsets,
    detect_mobility_array,
    dtype_name,
)

logger = logging.getLogger(__name__)

# mzML's XML namespace, spelled the way pyimzml spells it.
_MZML_NS = "{http://psi.hupo.org/ms/mzml}"

# Number of values in a binary array, and the number of bytes those values
# occupy once encoded. pyimzml keeps the former and discards the latter.
_ARRAY_LENGTH_ACCESSION = "IMS:1000103"
_ENCODED_LENGTH_ACCESSION = "IMS:1000104"

# Precision characters whose numpy itemsize is not the itemsize pyimzml seeks
# with. ``SIZE_DICT['l']`` is 8 on every platform, but ``np.dtype('l').itemsize``
# is 4 on Windows and 8 on Linux, so pyimzml reads N*8 bytes and decodes 2N
# int32 values here where it decodes N int64 values there -- one file, two
# answers. '32-bit integer' ('i') is deliberately NOT in this set: MS:1000519 is
# spec-legal, pyimzml's own writer emits it for ``intensity_dtype=np.int32``,
# and it converts correctly today.
_PLATFORM_DEPENDENT_PRECISIONS = frozenset({"l"})


# A coalescing block reader for the .ibd was built and benchmarked here on
# 2026-08-26 and then removed: with the OS page cache warm, a 120k-spectrum
# iteration pass costs ~0.75 s whether reads are per-spectrum seek+read
# pairs or 8 MiB windows -- small cached reads are a few microseconds, so
# there was nothing to coalesce away. Do not re-add one without a
# measurement on storage where it wins (cold cache, network shares).


class _OffsetArrays(NamedTuple):
    """The four per-spectrum offset and length arrays, as int64."""

    mz_offsets: NDArray[np.int64]
    mz_lengths: NDArray[np.int64]
    int_offsets: NDArray[np.int64]
    int_lengths: NDArray[np.int64]


class _MobilitySurvey(NamedTuple):
    """What one read of every converted spectrum's mobility array found (D82)."""

    shared: Optional[NDArray[np.float64]]
    """The one array every spectrum carries, or ``None`` when they differ."""

    span: Optional[Tuple[float, float]]
    """The smallest and largest finite value, or ``None`` when they span nothing."""

    n_non_finite: int
    """Points whose mobility is NaN or infinite, over the converted spectra."""

    n_points: int
    """Points over the converted spectra."""


def _offset_arrays(parser: ImzMLParser) -> _OffsetArrays:
    """Materialise pyimzml's four offset/length lists as int64 arrays.

    ``np.fromiter(..., count=n)`` rather than ``np.asarray(..., dtype=...)``:
    measured 54.6 ms against 73.5 ms over xenium's 918,855 spectra, and these
    four conversions are most of what validation costs.

    Args:
        parser: An initialized ImzML parser.

    Returns:
        The parser's m/z and intensity offsets and lengths.
    """
    n = len(parser.mzOffsets)
    return _OffsetArrays(
        np.fromiter(parser.mzOffsets, dtype=np.int64, count=n),
        np.fromiter(parser.mzLengths, dtype=np.int64, count=n),
        np.fromiter(parser.intensityOffsets, dtype=np.int64, count=n),
        np.fromiter(parser.intensityLengths, dtype=np.int64, count=n),
    )


def _binary_array_specs(
    parser: ImzMLParser,
) -> Tuple[Tuple[str, Any, Optional[str]], ...]:
    """Return ``(label, param group id, precision char)`` for both arrays.

    Args:
        parser: An initialized ImzML parser.

    Returns:
        One tuple for the m/z array and one for the intensity array.
    """
    return (
        ("m/z", parser.mzGroupId, parser.mzPrecision),
        ("intensity", parser.intGroupId, parser.intensityPrecision),
    )


def _parsed_metadata(parser: ImzMLParser) -> Metadata:
    """Return the document metadata pyimzml parsed.

    pyimzml sets ``metadata`` to ``None`` until its parse has run, and
    ``_initialize_parser`` refuses a parser whose parse left it unset.

    Args:
        parser: An initialized ImzML parser.

    Returns:
        The parsed metadata.

    Raises:
        ConversionRefused: If the parser holds no metadata.
    """
    metadata = parser.metadata
    if metadata is None:
        raise ConversionRefused("Failed to parse metadata from imzML file.")
    return metadata


def _itemsize(parser: ImzMLParser, label: str, precision: Optional[str]) -> int:
    """Return the bytes per value pyimzml reads for one binary array.

    ``_validate_binary_group`` refuses an array with no resolved precision
    before any of these reads.

    Args:
        parser: An initialized ImzML parser.
        label: ``"m/z"`` or ``"intensity"``, for the message.
        precision: The precision character pyimzml resolved for the array.

    Returns:
        The width pyimzml reads each value at.

    Raises:
        ConversionRefused: If pyimzml resolved no precision for the array.
    """
    if precision is None:
        raise ConversionRefused(
            f"imzML declares no precision for the {label} array, so pyimzml "
            f"cannot know how to decode it."
        )
    itemsize: int = parser.sizeDict[precision]
    return itemsize


def _ibd_handle(parser: ImzMLParser) -> io.BufferedIOBase:
    """Return the open ``.ibd`` file pyimzml reads from.

    The reader always hands pyimzml its own ``open(ibd_path, "rb")`` handle,
    so this is that same object.

    Args:
        parser: An initialized ImzML parser.

    Returns:
        The binary file handle.

    Raises:
        RuntimeError: If the parser holds no open binary file.
    """
    handle = parser.m
    if not isinstance(handle, io.BufferedIOBase):
        raise RuntimeError("The imzML parser holds no open .ibd file")
    return handle


def _cv_param_int(elem: Any, accession: str) -> Optional[int]:
    """Read one cvParam's value off an element as an int.

    Args:
        elem: The XML element to search directly beneath.
        accession: The cvParam accession to look for.

    Returns:
        The integer value, or None if the param is absent or not an integer.
    """
    node = elem.find(f'{_MZML_NS}cvParam[@accession="{accession}"]')
    if node is None:
        return None
    try:
        return int(node.attrib["value"])
    except (KeyError, ValueError):
        return None


class _FirstArray(NamedTuple):
    """What spectrum 0 states on one of its binary arrays."""

    array_length: Optional[int]
    encoded_length: Optional[int]
    precision_names: Tuple[str, ...]
    """The binary data type terms on the array itself, by the name pyimzml
    would give them; empty when the array leaves precision to its group."""

    compression_names: Tuple[str, ...] = ()
    """The compression terms on the array itself, by name; empty when the
    array leaves compression to its group."""


def _array_precision_names(node: Any) -> Tuple[str, ...]:
    """The binary data type terms stated on one ``<binaryDataArray>``."""
    from pyimzml.ontology.ontology import lookup_and_convert_cv_param

    names = []
    for param in node.findall(f"{_MZML_NS}cvParam"):
        accession = param.get("accession")
        if accession not in BINARY_TYPE_ACCESSIONS:
            continue
        _accession, name, _value, _unit = lookup_and_convert_cv_param(
            accession, param.get("name"), param.get("value"), param.get("unitAccession")
        )
        names.append(str(name))
    return tuple(names)


def _array_compression_names(node: Any) -> Tuple[str, ...]:
    """The compression terms stated on one ``<binaryDataArray>``, by name."""
    from pyimzml.ontology.ontology import lookup_and_convert_cv_param

    params = []
    for param in node.findall(f"{_MZML_NS}cvParam"):
        accession, name, _value, _unit = lookup_and_convert_cv_param(
            param.get("accession"),
            param.get("name"),
            param.get("value"),
            param.get("unitAccession"),
        )
        params.append((name, accession))
    return tuple(sorted(compression_terms(SimpleNamespace(cv_params=params))))


def _first_spectrum_array_lengths(
    imzml_path: Path,
) -> Dict[Any, _FirstArray]:
    """Read spectrum 0's declared lengths and precision terms, per param group.

    ``ImzMLParser`` prunes every ``<spectrum>`` out of the tree as it streams
    and keeps only ``IMS:1000102`` and ``IMS:1000103``, so ``IMS:1000104`` --
    the *encoded* byte length, and the only independent witness to the decode
    width -- is gone by the time the parser returns. Re-reading it for the
    first spectrum costs the header plus one spectrum element however large the
    file is.

    The array's own precision term is read in the same pass. pyimzml
    decodes every array at its param group's precision and never looks at
    a term on the array itself, so an array that states another width was
    read wrong without a word.

    Args:
        imzml_path: Path to the imzML file.

    Returns:
        A mapping of ``referenceableParamGroupRef`` to what spectrum 0
        states on that array; either length is None when the file does not
        declare it. Empty if the file declares no spectra.
    """
    # Same document, same stdlib parser pyimzml itself used a moment ago; see
    # the note on the import.
    events = ElementTree.iterparse(str(imzml_path), events=("end",))  # nosec B314
    for _event, elem in events:
        if elem.tag != _MZML_NS + "spectrum":
            continue
        arrays: Dict[Any, _FirstArray] = {}
        for node in elem.findall(
            f"{_MZML_NS}binaryDataArrayList/{_MZML_NS}binaryDataArray"
        ):
            ref_node = node.find(f"{_MZML_NS}referenceableParamGroupRef")
            if ref_node is None:
                continue
            arrays[ref_node.attrib.get("ref")] = _FirstArray(
                _cv_param_int(node, _ARRAY_LENGTH_ACCESSION),
                _cv_param_int(node, _ENCODED_LENGTH_ACCESSION),
                _array_precision_names(node),
                _array_compression_names(node),
            )
        return arrays
    return {}


class _SpectrumListHead(NamedTuple):
    """What a document's ``<spectrumList>`` says before its first child."""

    declared: Optional[int]
    """The ``count`` attribute, or None if there is no list or no count."""

    has_spectra: bool
    """Whether a ``<spectrum>`` element follows the opening tag."""


def _spectrum_list_head(imzml_path: Path) -> Optional[_SpectrumListHead]:
    """Read the ``<spectrumList>`` opening tag and whether a spectrum follows.

    The ``count`` attribute is read but not believed: it is what the document
    claims, while ``has_spectra`` is what it holds, and a file can get those
    two wrong independently. Only the second decides anything.

    Stops at the first ``<spectrum>``, so a well-formed file costs its header
    and nothing else -- 0.26 ms on xenium's 1.97 GiB, against 64 s for the
    parse it guards. A file with no spectra is scanned to ``</spectrumList>``,
    which for such a file is the end of a small document.

    Args:
        imzml_path: Path to the imzML file.

    Returns:
        What the spectrum list declares and whether it holds anything, or None
        if the document could not be read this way -- in which case say
        nothing and let pyimzml report the file in its own words.
    """
    declared: Optional[int] = None
    try:
        with open(imzml_path, "rb") as handle:
            # Both events: the count is on the opening tag, and the closing tag
            # is what says a list with no children has ended rather than not
            # started yet.
            events = ElementTree.iterparse(  # nosec B314
                handle, events=("start", "end")
            )
            for event, elem in events:
                if elem.tag == _MZML_NS + "spectrum" and event == "start":
                    return _SpectrumListHead(declared, True)
                if elem.tag == _MZML_NS + "spectrumList":
                    if event == "start":
                        try:
                            declared = int(elem.attrib["count"])
                        except (KeyError, ValueError):
                            declared = None
                    else:
                        return _SpectrumListHead(declared, False)
    except (ElementTree.ParseError, OSError) as e:
        # A file this cannot read is pyimzml's to condemn, not this function's.
        logger.debug(f"Could not read the <spectrumList> of {imzml_path}: {e}")
        return None
    # No <spectrumList> at all. Still no spectra, and still worth naming: the
    # alternative is the same IndexError from the same empty coordinate list.
    return _SpectrumListHead(declared, False)


#: Bytes per value of each binary data type, by the name pyimzml gives it.
_ITEMSIZE_OF_PRECISION = {
    "16-bit float": 2,
    "32-bit float": 4,
    "64-bit float": 8,
    "32-bit integer": 4,
    "64-bit integer": 8,
}


def _group_itemsize(header: Any, group_id: str) -> Optional[int]:
    """Bytes per value of the arrays that reference ``group_id``, if stated.

    Read off the document head, for the preview's end-of-array check; one
    precision term in the group, or None.
    """
    groups = getattr(header.metadata, "referenceable_param_groups", None)
    group = groups.get(group_id) if isinstance(groups, dict) else None
    if group is None:
        return None
    if compression_terms(group) - {NO_COMPRESSION_NAME}:
        # Stored compressed: the bytes it takes are its encoded length,
        # not its count times its width.
        return None
    sizes = [
        size
        for name, size in _ITEMSIZE_OF_PRECISION.items()
        if name in group.param_by_name
    ]
    return sizes[0] if len(sizes) == 1 else None


def _unparseable(imzml_path: Path, error: Exception) -> str:
    """One line on why the imzML parser could not read a document.

    pyimzml raises whatever its XML parser or its own arithmetic raised,
    from deep inside its constructor; this names the file and the cause.

    Args:
        imzml_path: The ``.imzML`` file.
        error: What the parser raised.

    Returns:
        The refusal's message.
    """
    if isinstance(error, ElementTree.ParseError):
        return (
            f"{imzml_path.name} is not well-formed XML ({error}). The file may "
            f"be cut short, or it is not an imzML document."
        )
    return (
        f"{imzml_path.name} could not be read as imzML: the imzML parser "
        f"failed with {type(error).__name__}: {error}"
    )


def _as_float64(values: NDArray[Any]) -> NDArray[np.float64]:
    """An array the reader yields, widened to float64 (D36).

    imzML stores m/z and intensity as 32- or 64-bit floats (or integers),
    and pyimzml decodes them as stored. Everything after the reader --
    the TIC sum, the intensity threshold, the m/z bounds and the totals
    ``tic_preserving`` keeps -- computes in the array's own type, so a
    32-bit file got 32-bit sums and comparisons while every other reader
    yields float64. Widening is exact; a float64 array passes through
    without a copy.
    """
    return np.asarray(values, dtype=np.float64)


def _read_spectrum_mzs(parser: Any, idx: int) -> Optional[NDArray[Any]]:
    """Read one spectrum's m/z values, or None if missing or unreadable.

    Reads and decodes the m/z binary array only, with the same
    seek/read/frombuffer sequence pyimzml's ``getspectrum`` performs --
    that call also fetches the intensity array, which this caller (the
    processed-mode mass axis build) immediately discards, doubling the
    bytes read per spectrum for nothing. Duck-typed parsers without
    pyimzml's offset tables fall back to ``getspectrum``.

    Args:
        parser: An initialized ImzML parser.
        idx: Spectrum index.

    Returns:
        The m/z array, or None when the spectrum is empty or failed to read.
    """
    try:
        mzs = read_spectrum_mzs_only(parser, idx)
    except ConversionRefused:
        # A zlib stream that does not inflate to its declared count is a
        # fault of the file, said once by name, not a spectrum to skip.
        raise
    except Exception as e:
        logger.warning(f"Error getting spectrum {idx}: {e}")
        return None

    if mzs is None:
        return None
    return mzs if mzs.size else None


#: Keywords this reader used to take and no longer does. ``batch_size``
#: selected between two spectrum-iteration paths that read the file the
#: same way and returned the same output, so it configured nothing; the
#: branch went with it (issue #309).
#:
#: Refused rather than swallowed. Dropping it from the signature alone
#: would land it in ``**kwargs``, which forwards to ``BaseMSIReader``,
#: which never reads kwargs -- silently accepted and no longer
#: documented, which is what D10's Python-API half says a keyword must
#: not be. ``BrukerReader`` already refuses this same name
#: (``RETIRED_INIT_KEYWORDS``); it was accepted here and ignored, so one
#: keyword had two answers.
RETIRED_INIT_KEYWORDS = ("batch_size",)

#: Said after a type refusal on the parameter that moved up.
_POSITIONAL_SHIFT_NOTE = (
    "batch_size was removed from the ImzMLReader constructor, so every "
    "positional argument after it moved up one slot. A keyword refusal "
    "cannot see a positional call, so this is what catches one."
)


def _refuse_retired_keywords(passed: Dict[str, Any]) -> None:
    """Answer a keyword this reader used to take.

    Raises:
        ConversionRefused: When a retired keyword is passed.
    """
    retired = [name for name in RETIRED_INIT_KEYWORDS if name in passed]
    if not retired:
        return
    named = ", ".join(retired)
    raise ConversionRefused(
        f"{named} was removed: it chose between two spectrum-iteration "
        "paths that read the file one spectrum at a time either way and "
        "returned identical output, so it selected nothing. Delete the "
        "argument; there is no replacement keyword, because what it "
        "configured did not exist."
    )


def _refuse_shifted_cache_coordinates(cache_coordinates: object) -> None:
    """Answer a value ``cache_coordinates`` never accepted.

    It is the parameter that moved into ``batch_size``'s slot, so a
    positional call written against the old signature lands an int here.
    ``ImzMLReader(path, 50)`` would otherwise mean
    ``cache_coordinates=50``, which is truthy and silently wrong rather
    than an error.

    Typed ``object`` so mypy, which is told this parameter is a bool,
    does not call the check unreachable.

    Raises:
        ConversionRefused: When it is not a bool.
    """
    if not isinstance(cache_coordinates, bool):
        raise ConversionRefused(
            "cache_coordinates takes True or False, got "
            f"{type(cache_coordinates).__name__}. {_POSITIONAL_SHIFT_NOTE}"
        )


def _kept_indices(parser: Any) -> Sequence[int]:
    """The list positions of the spectra that are converted.

    Every spectrum but the MSn spectra the per-pixel rule leaves out (D73).
    A left-out spectrum keeps its place in the list, so the positions of
    the spectra after it do not move.
    """
    left_out = imzml_left_out(parser)
    if left_out is None:
        return range(len(parser.coordinates))
    return cast(List[int], np.flatnonzero(~left_out).tolist())


@register_reader("imzml")
class ImzMLReader(BaseMSIReader):
    """Reader for imzML format files with optimizations for performance."""

    def __init__(
        self,
        data_path: Path,
        cache_coordinates: bool = True,
        **kwargs,
    ) -> None:
        """Initialize an ImzML reader.

        Args:
            data_path: Path to the imzML file
            cache_coordinates: Whether to cache coordinates upfront
            **kwargs: Additional arguments. ``max_mass_axis_length`` caps the
                number of unique m/z values the processed-mode raw axis may
                reach before the build gives up. Defaults to
                ``DEFAULT_MAX_MASS_AXIS_LENGTH`` (10 million, SCiLS Lab's own
                limit); pass ``None`` explicitly for unlimited. See
                ``_extract_continuous_mass_axis``.

                ``spectrum_type`` declares the spectrum representation
                explicitly -- ``"profile"`` or ``"centroid"`` -- instead of
                letting Thyra read or guess it. SCiLS Lab spells the same thing
                ``--rep_type``. Use it when a file declares the wrong
                representation; it outranks the file's own ``MS:1000127`` /
                ``MS:1000128``, and contradicting a declaration is logged as a
                warning. Defaults to ``None`` (detect).

                ``metadata_only`` answers metadata from the head of the
                document instead of parsing the spectrum list and decoding
                the ``.ibd`` -- 0.4 ms against 64 s on a 2.0 GiB file.
                Passed by ``preview_msi``; see
                :mod:`thyra.readers.imzml.header` for what the head can
                and cannot say. A reader built this way still reads
                spectra if asked, at the usual cost of building the
                parser.
        """
        _refuse_retired_keywords(kwargs)
        _refuse_shifted_cache_coordinates(cache_coordinates)

        super().__init__(data_path, **kwargs)
        self.filepath: Optional[Union[str, Path]] = data_path
        self.cache_coordinates: bool = cache_coordinates
        # Overrides BaseMSIReader, which takes the same keyword for every
        # reader but leaves it uncapped; this is the one format with a
        # defensible default. Absent means "use the default"; an explicit
        # None means "unlimited", so this cannot be a bare ``.get(...)``
        # with a None fallback.
        self.max_mass_axis_length: Optional[int] = validate_max_mass_axis_length(
            kwargs.get("max_mass_axis_length", DEFAULT_MAX_MASS_AXIS_LENGTH)
        )
        # Read from kwargs rather than declared as a parameter: this
        # signature already carries a guard against a caller shifting
        # arguments into ``cache_coordinates``, and a third positional
        # slot is a third way to do it.
        self._metadata_only: bool = bool(kwargs.get("metadata_only", False))
        # Validated here rather than at extraction time, so a bad value fails
        # while the caller is still looking at its own arguments.
        self.spectrum_type: Optional[str] = normalize_spectrum_type(
            kwargs.get("spectrum_type")
        )
        self.parser: Optional[ImzMLParser] = None
        self.ibd_file: Optional[Any] = None
        self.imzml_path: Optional[Path] = None
        self.ibd_path: Optional[Path] = None
        self.is_continuous: bool = False
        self.is_processed: bool = False

        # Parser initialization flag for lazy loading
        self._parser_initialized: bool = False
        # And the failure, if it failed. Initialization is expensive -- 63
        # seconds of XML on a 2.1 GB imzML -- and every public entry point
        # calls _ensure_parser_initialized, so a refused file would otherwise
        # be parsed again for each of them before failing the same way.
        self._parser_init_error: Optional[Exception] = None

        # Cached properties
        self._common_mass_axis: Optional[NDArray[np.float64]] = None
        # Fast numpy array cache: int32 when the rebased positions fit,
        # int64 when they do not (issue #527).
        self._coordinates_array: Optional[NDArray[np.signedinteger]] = None
        # See _coordinate_bases(): one memoised pass gives all three.
        self._coordinate_bases_value: Optional[Tuple[int, int, int]] = None

        # Continuous-mode fast read: the shared m/z block, and whether the
        # file really does point every spectrum at one block -- verified
        # from the offsets, not assumed from the declared mode. See
        # _read_spectrum_arrays.
        self._continuous_mzs: Optional[NDArray[np.float64]] = None
        self._continuous_uniform: bool = False

        # The third binary array, when the file has one (see mobility_array.py).
        # Offsets are collected on first use; the shared array is decoded once
        # when every spectrum carries the same one.
        self._mobility: Optional[MobilityArraySpec] = None
        self._mobility_offsets: Optional[
            Tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]
        ] = None
        self._mobility_shared: Optional[NDArray[np.float64]] = None
        # What one pass over every converted spectrum's mobility array found:
        # whether one array describes them all, the smallest and largest
        # finite value, and how many values are not finite. ``None`` until
        # first asked; see _survey_mobility.
        self._mobility_survey: Optional[_MobilitySurvey] = None

        # Store path but don't initialize parser yet - wait for first use
        if data_path is not None:
            self.filepath = data_path

    def _ensure_parser_initialized(self) -> None:
        """Guarantee parser is initialized exactly once, success or failure.

        Raises:
            ValueError: If no file path was given.
            Exception: Whatever the first initialization attempt raised. A file
                that has been refused once is refused from the memo rather than
                parsed again.
        """
        if self._parser_initialized:
            return
        # The stored exception is re-raised as itself rather than rebuilt as
        # ``type(e)(str(e))``, which would lose both the type and the message
        # for any exception whose constructor takes something other than a
        # single string, and would drop the traceback of the attempt that
        # actually failed.
        if self._parser_init_error is not None:
            raise self._parser_init_error
        if self.filepath is None:
            # Not memoized: nothing was parsed, and the caller can still fix it
            # by setting a path.
            raise ValueError("No file path provided for parser initialization")
        try:
            self._initialize_parser(self.filepath)
        except Exception as e:
            self._parser_init_error = e
            raise
        self._parser_initialized = True

    def _initialize_parser(self, imzml_path: Union[str, Path]) -> None:
        """Initialize the ImzML parser with the given path.

        Args:
            imzml_path: Path to the imzML file to parse

        Raises:
            ConversionRefused: If ``batch_size`` is passed, if
                ``cache_coordinates`` is given a value its declared type
                does not allow, if the corresponding .ibd file is not found,
                if the document declares no spectra, or if metadata parsing
                fails
            Exception: If parser initialization fails
        """
        if isinstance(imzml_path, str):
            imzml_path = Path(imzml_path)

        self.imzml_path = imzml_path
        self.ibd_path = imzml_path.with_suffix(".ibd")

        if not self.ibd_path.exists():
            raise ConversionRefused(
                f"Corresponding .ibd file not found for {imzml_path}"
            )

        self._refuse_a_document_with_no_spectra(imzml_path)

        # Open the .ibd file for reading
        self.ibd_file = open(self.ibd_path, mode="rb")

        # Initialize the parser
        logger.info(f"Initializing ImzML parser for {imzml_path}")
        try:
            # ElementTree, NOT lxml. pyimzml prunes each <spectrum> out of the
            # tree (`slist.remove(elem)`) while iterparse is still streaming the
            # document, which invalidates libxml2's text-node coalescing
            # accelerator: ctxt->nodelen/nodemem go on describing a text node
            # inside the subtree that was just removed, so later character data
            # is appended at a stale offset and the buffer is doubled on every
            # miss until xmlRealloc fails. lxml surfaces libxml2's
            # XML_ERR_NO_MEMORY as a *syntax* error, so it reads as a corrupt
            # file when nothing is wrong with it:
            #     XMLSyntaxError: xmlSAX2Characters, line 212575, column 1
            # It only bites when the text between </spectrum> and <spectrum> is
            # exactly "\r\n" -- CRLF with no indentation, how IONTOF SurfaceLab
            # writes imzML. Indented or LF-only files coalesce differently and
            # survive, which is why most files never hit it. ElementTree builds
            # the tree in Python, so there is no C parser state to invalidate;
            # it is also pyimzml's own default, parses byte-identically, and is
            # faster here -- 67s vs 118s on a 2.1 GB imzML at the same peak RSS.
            #
            # Two more pyimzml constraints live on this call and neither is
            # visible from it. The parser holds one unsynchronised file handle:
            # get_spectrum_as_string does two seek-then-read pairs on self.m, so
            # sharing a parser across threads returns another pixel's masses at
            # the correct declared length -- 5.4% of reads over 8 threads on
            # real pea, 84 of 108 undetectable. Harmless today because these
            # reads are strictly serial; a trap directly under the obvious
            # parallelisation. And ibd_file= below is not a convenience: without
            # it pyimzml resolves the .ibd itself, by a rule that is worse than
            # this one on case, on directories and on partial downloads.
            # docs/imzml-parser-notes.md has both, with the measurements.
            # A third hazard, and the reason the ion mobility exports of
            # TIMSCONVERT and TIMSImaging could not be opened at all: see
            # _pyimzml_compat.
            ensure_lenient_cv_param_values()
            ensure_spectrum_term_fix()
            # Records each spectrum's z, and names a spectrum the parser
            # cannot read instead of raising from inside it (D63).
            ensure_spectrum_check()
            # The document is opened here and handed over, not named: a
            # refusal raised inside the parse would otherwise leave the
            # file iterparse opened held by the traceback, and on Windows
            # its folder could not be removed.
            with open(imzml_path, "rb") as xml_handle:
                self.parser = ImzMLParser(
                    filename=xml_handle,
                    parse_lib="ElementTree",
                    ibd_file=self.ibd_file,
                    # Read off each spectrum during the one pass the parser
                    # makes anyway, so polarity stated per spectrum is seen
                    # (D35); pyimzml's own polarity looks at the first only.
                    # The parser reads a mislabelled "positive scan" there as
                    # pyimzml reads it in a group (D55).
                    include_spectra_metadata=list(POLARITY_OF_ACCESSION),
                )
            self.parser.filename = str(imzml_path)
        except (ConversionRefused, MemoryError, RecursionError):
            # A refusal says why already; running out of memory or stack
            # is not a fact about the file, so it is not memoised as one.
            if self.ibd_file:
                self.ibd_file.close()
            raise
        except Exception as e:
            if self.ibd_file:
                self.ibd_file.close()
            raise ConversionRefused(_unparseable(imzml_path, e)) from e

        if self.parser.metadata is None:
            raise ConversionRefused("Failed to parse metadata from imzML file.")

        # Determine file mode
        # Determine if file is continuous mode
        self.is_continuous = (
            "continuous" in self.parser.metadata.file_description.param_by_name
        )
        # Determine if file is processed mode
        self.is_processed = (
            "processed" in self.parser.metadata.file_description.param_by_name
        )

        if self.is_continuous == self.is_processed:
            raise ConversionRefused(
                "Invalid file mode, expected either 'continuous' or " "'processed'."
            )

        # Cache coordinates if requested
        if self.cache_coordinates:
            self._cache_all_coordinates()

        try:
            # The mobility array is found first so the .ibd extent check
            # below can account for it like the other two arrays.
            self._mobility = detect_mobility_array(self.parser.metadata)
            if self._mobility is not None:
                logger.info(
                    "imzML carries an ion mobility array: %s (%s), unit %s",
                    self._mobility.array_name,
                    self._mobility.array_accession,
                    self._mobility.unit_accession or "undeclared",
                )
            self._validate_parser_state()
        except Exception:
            self.close()
            raise
        self._report_left_out_msn(imzml_path)

    def _report_left_out_msn(self, imzml_path: Path) -> None:
        """Say how many MSn spectra the per-pixel rule leaves out (D73)."""
        left_out = imzml_left_out(self.parser)
        if left_out is None:
            return
        levels = np.frombuffer(
            bytes(self.parser.__dict__[MS_LEVELS_ATTRIBUTE]), dtype=np.uint8
        )
        other = levels[left_out]
        logger.warning(
            "%s places %d MSn spectra (%s) on pixels that hold an MS1 "
            "spectrum too (level 1, 0 or none stated). They are left out: "
            "summed into those pixels, they would give spectra the "
            "instrument never measured. %d MSn spectra on pixels of their "
            "own are kept.",
            imzml_path.name,
            int(other.size),
            ", ".join(
                f"level {level}: {count}"
                for level, count in zip(*np.unique(other, return_counts=True))
            ),
            int(((levels >= 2) & ~left_out).sum()),
        )

    def _refuse_a_document_with_no_spectra(self, imzml_path: Path) -> None:
        """Refuse a file whose ``<spectrumList>`` holds nothing, by name.

        The one check here that cannot wait for :meth:`_validate_parser_state`,
        because the parser it validates is never built. ``ImzMLParser.__init__``
        finishes by taking the z extent off the coordinates it collected --
        ``np.asarray(self.coordinates)[:, 2].max()`` -- and an empty list
        becomes a 1-D array, so the constructor dies with ``IndexError: too
        many indices for array``. That names neither the file nor the reason,
        and it is what a preview used to report as its whole explanation.

        ``ImzMLMetadataExtractor._extract_essential_impl`` already refuses the
        same file with "No coordinates found in ImzML file"; this is the same
        fact, said earlier and said with the file in it.

        Args:
            imzml_path: Path to the imzML file about to be parsed.

        Raises:
            ConversionRefused: If the document holds no ``<spectrum>``.
        """
        head = _spectrum_list_head(imzml_path)
        if head is None or head.has_spectra:
            return

        # Only when the two disagree. A list that declares 0 and holds 0 is
        # consistent, and saying so twice reads like two separate faults.
        claimed = (
            f", though its count attribute says {head.declared:,}"
            if head.declared
            else ""
        )
        raise ConversionRefused(
            f"imzML {imzml_path.name} declares no spectra: its <spectrumList> "
            f"holds no <spectrum> elements{claimed}. The file describes no "
            f"pixels, so there is nothing to convert -- an acquisition cut "
            f"short, or an export that wrote its header and stopped. pyimzml "
            f"would take the z extent off the coordinates it collected and "
            f"index that empty list, failing with a numpy IndexError that "
            f"names neither the file nor the reason."
        )

    def _validate_parser_state(self) -> None:
        """Check pyimzml's parser state against the .ibd before anything reads.

        pyimzml seeks and reads unconditionally, and ``np.frombuffer`` objects
        only when the byte count is not a whole multiple of the item size -- so
        an offset pointing past the end of the ``.ibd`` yields an *empty* array
        rather than an error, and the affected pixels leave the store without a
        word. Nothing else in Thyra reads ``mzOffsets``, ``intensityOffsets``,
        ``mzLengths`` or ``intensityLengths``, and nothing else stats the
        ``.ibd``; the only check that exists today is that the file is there.

        What is refused, in order:

        1. A compression other than zlib on either binary array, two
           compressions in one group, or a zlib array some converted
           spectrum gives no encoded length. pyimzml 1.5.5 has no
           decompression path at all, so it would hand compressed bytes to
           ``np.frombuffer`` and get numbers of the declared length; the
           reader inflates zlib arrays itself (D96).
        2. A param group declaring no precision term, more than one, or one
           that disagrees with the precision pyimzml resolved -- pyimzml breaks
           ties by dictionary order rather than by the document. Also
           ``64-bit integer``, whose width is platform-dependent.
        3. Spectrum 0's ``IMS:1000104`` encoded byte length disagreeing with
           ``IMS:1000103 x itemsize``. This is the only check that catches a
           correct accession carrying a wrong *name*, which makes pyimzml
           decode float64 bytes as float32 at exactly the right length.
        4. A negative offset or length, or a spectrum whose m/z and intensity
           arrays declare different numbers of values.
        5. A spectrum whose array ends past the end of the ``.ibd``.
        6. Arrays whose byte ranges overlap, on any spectrum. Two arrays may
           share exactly the same bytes, as a continuous file's m/z axis
           does (D64).
        7. Position z stated on some spectra and not on others, or taken
           from a parameter group (D63).

        Spectrum 0's check in 3 also covers a precision term stated on an
        array itself: one that disagrees with its param group is refused,
        whether or not the array states ``IMS:1000104``.

        Warned about but allowed:

        - non-monotonic offsets, and a maximum end byte short of the file
          size. Both are legal.
        - more than one ``<scanSettings>`` block. Also legal, and mishandled
          downstream -- pyimzml resolves each scan-settings accession by first
          match anywhere in the list, so a two-block file yields a
          per-accession chimera -- but refusing it belongs with the pixel-size
          unit work rather than here.
        - an ``IMS:1000080`` UUID the ``.ibd`` header does not carry. A
          warning rather than a refusal on measured evidence; see
          ``_check_ibd_uuid``.

        Limitation: this runs *after* ``ImzMLParser.__fix_offsets``, which
        silently adds 2**32 to every offset from the first positive-to-negative
        transition onward. Seeing the raw offsets would need an override of the
        name-mangled ``_ImzMLParser__fix_offsets``; that buys exactly one case
        these checks miss -- a spurious negative on the very last spectrum,
        where the repair leaves no later read to push past the end of the file
        -- and roughly doubles what validation costs. The repair is dormant on
        every file measured (0 negatives and 0 inversions in 1,896,000 offsets
        across bellini, pea and xenium), so it is left alone.

        Raises:
            ValueError: If the parser's state cannot produce correct reads.
        """
        parser = cast(ImzMLParser, self.parser)

        for label, group_id, precision in _binary_array_specs(parser):
            self._validate_binary_group(parser, label, group_id, precision)

        self._validate_encoded_lengths(parser)

        arrays = _offset_arrays(parser)
        self._validate_offset_arrays(arrays)
        self._validate_ibd_extent(parser, arrays)
        self._validate_array_overlap(parser, arrays)
        self._check_ibd_uuid(parser)
        self._validate_z_statement(parser)

        # Does every spectrum point at one shared m/z block? True for a
        # well-formed continuous file, and the licence for the fast read in
        # _read_spectrum_arrays -- measured off the offsets rather than
        # trusted from the declared mode, so a file that declares
        # continuous while writing per-spectrum m/z blocks is read the
        # slow, correct way instead of being handed spectrum 0's axis. Only
        # the spectra that are converted count: an MSn spectrum left out
        # beside MS1 (D73) is never read, so its own block changes nothing.
        kept = np.asarray(_kept_indices(parser), dtype=np.int64)
        if self.is_continuous and kept.size:
            offsets = arrays.mz_offsets[kept]
            lengths = arrays.mz_lengths[kept]
            self._continuous_uniform = bool(
                (offsets == offsets[0]).all() and (lengths == lengths[0]).all()
            )
            if not self._continuous_uniform:
                logger.warning(
                    "%s declares continuous mode, but its spectra point at "
                    "%d different m/z blocks. It is read as a processed "
                    "file: each spectrum at its own m/z values, and no "
                    "shared (m/z, mobility) feature list.",
                    self.imzml_path,
                    int(np.unique(offsets).size),
                )

        n_scan_settings = len(_parsed_metadata(parser).scan_settings)
        if n_scan_settings != 1:
            logger.warning(
                f"imzML declares {n_scan_settings} <scanSettings> blocks. "
                "pyimzml resolves each scan-settings accession by first match "
                "anywhere in the list, so the pixel size and pixel counts "
                "Thyra reads may come from different blocks and describe no "
                "single region."
            )

    def _validate_binary_group(
        self,
        parser: ImzMLParser,
        label: str,
        group_id: Any,
        precision: Optional[str],
    ) -> None:
        """Check the referenceable param group behind one binary array.

        Args:
            parser: An initialized ImzML parser.
            label: ``"m/z"`` or ``"intensity"``, for the messages.
            group_id: The param group id pyimzml resolved for this array.
            precision: The precision character pyimzml resolved for it.

        Raises:
            ConversionRefused: If the group is missing, declares a
                compression other than zlib (or zlib on an array some
                spectrum gives no encoded length), declares no precision
                term or more than one,
                disagrees with the precision pyimzml resolved, or names a type
                whose width is platform-dependent.
        """
        groups = _parsed_metadata(parser).referenceable_param_groups
        group = groups.get(group_id)
        if group is None or precision is None:
            raise ConversionRefused(
                f"imzML declares no usable referenceable param group for the "
                f"{label} array, so pyimzml cannot know how to decode it "
                f"(looked for {group_id!r} among {sorted(map(str, groups))})."
            )

        if is_zlib(group, label):
            # pyimzml would read IMS:1000103 x itemsize deflate bytes as
            # numbers; the reader inflates the array itself, from the
            # encoded length every spectrum must state (D96).
            lengths = encoded_lengths(parser, label)
            # Judged on the spectra that are converted: an MSn spectrum
            # left out beside MS1 (D73) is never read.
            kept = np.asarray(_kept_indices(parser), dtype=np.int64)
            missing = kept[lengths[kept] < 0] if lengths is not None else np.array([0])
            if missing.size:
                raise ConversionRefused(
                    f"imzML spectrum {int(missing[0])} states no encoded length "
                    f"({ENCODED_LENGTH_ACCESSION}) for its zlib-compressed "
                    f"{label} array ({missing.size:,} spectra affected). Without "
                    f"it the bytes the array occupies in the .ibd are not known."
                )

        # param_by_name, not the group's own cv_params: declaring the precision
        # in a param group this one *references* is legal, and reading
        # cv_params would refuse that file.
        declared = [
            name for name in parser.precisionDict if name in group.param_by_name
        ]
        if len(declared) != 1:
            raise ConversionRefused(
                f"imzML param group {group_id!r} declares {len(declared)} "
                f"precision terms for the {label} array "
                f"({', '.join(declared) if declared else 'none'}); exactly one "
                f"is required. pyimzml breaks ties by dictionary order rather "
                f"than by the document, so the decode width would be arbitrary."
            )

        resolved = parser.precisionDict[declared[0]]
        if resolved != precision:
            raise ConversionRefused(
                f"imzML param group {group_id!r} declares {declared[0]!r} for "
                f"the {label} array, which is {resolved!r}, but pyimzml "
                f"resolved {precision!r} and will decode at that width."
            )

        if precision in _PLATFORM_DEPENDENT_PRECISIONS:
            raise ConversionRefused(
                f"imzML declares {declared[0]!r} for its {label} array. "
                f"pyimzml reads {parser.sizeDict[precision]} bytes per value "
                f"but decodes them as numpy's 'l', whose itemsize is "
                f"{np.dtype(precision).itemsize} on this platform, so the same "
                f"file reads differently on Windows and on Linux. Re-export "
                f"the array as 32-bit or 64-bit float."
            )

    def _validate_encoded_lengths(self, parser: ImzMLParser) -> None:
        """Cross-check spectrum 0's IMS:1000104 against IMS:1000103 x itemsize.

        pyimzml's ``ACCESSION_FIX_MAPPING`` rewrites the *accession* of a
        mis-declared 32/64-bit float term and keeps the raw *name*, and the
        precision is then derived from the name -- so a correct ``MS:1000523``
        carrying the name ``64-bit float`` makes every m/z value in the file
        decode at the wrong width, at exactly the declared length, announced
        only by a ``UserWarning`` worded as a successful repair. ``IMS:1000104``
        is the independent witness: it equalled ``IMS:1000103 x itemsize`` for
        all ~1.9M arrays across bellini, pea and xenium, 0 violations.

        Checked on spectrum 0 only. Every spectrum would mean re-reading the
        whole document. A zlib-compressed array is not checked here: its
        encoded length is the size of the stream, and the inflated bytes are
        checked against the count on every read instead (D96).

        Args:
            parser: An initialized ImzML parser.

        Raises:
            ConversionRefused: If a declared encoded length contradicts the
                precision pyimzml resolved.
        """
        if self.imzml_path is None:
            return
        try:
            arrays = _first_spectrum_array_lengths(self.imzml_path)
        except ElementTree.ParseError as e:
            # pyimzml has already parsed this document successfully, so a
            # failure here is this function's problem and must not condemn the
            # file.
            logger.debug(
                f"Could not re-read spectrum 0 for the "
                f"{_ENCODED_LENGTH_ACCESSION} cross-check: {e}"
            )
            return

        self._validate_own_precision(parser, arrays)
        self._validate_own_compression(parser, arrays)

        for label, group_id, precision in _binary_array_specs(parser):
            declared = arrays.get(group_id)
            if declared is None:
                continue
            array_length, encoded_length = declared[0], declared[1]
            if array_length is None or encoded_length is None:
                continue
            if encoded_lengths(parser, label) is not None:
                # zlib: the encoded length is the stream's size. The width
                # is witnessed instead on every read, where the inflated
                # bytes must be exactly IMS:1000103 x itemsize (D96).
                continue
            itemsize = _itemsize(parser, label, precision)
            expected = array_length * itemsize
            if encoded_length != expected:
                raise ConversionRefused(
                    f"imzML spectrum 0 declares {encoded_length:,} encoded "
                    f"bytes ({_ENCODED_LENGTH_ACCESSION}) for its {label} "
                    f"array, but its {array_length:,} values at the resolved "
                    f"precision {precision!r} occupy {expected:,} bytes "
                    f"({_ARRAY_LENGTH_ACCESSION} x {itemsize}). pyimzml reads "
                    f"{expected:,} bytes, so the array decodes at the wrong "
                    f"width or the wrong length."
                )

    def _validate_own_precision(
        self, parser: ImzMLParser, arrays: Dict[Any, _FirstArray]
    ) -> None:
        """Refuse an array on spectrum 0 whose own precision term disagrees.

        pyimzml takes each array's precision from its param group and reads
        no term on the array itself. An array that states another width was
        decoded at the group's: a 32-bit array stored as 514 instead of 15.
        Checked on spectrum 0 only, like the encoded length; a later array
        that states its own precision is a known limit (D64).

        Args:
            parser: An initialized ImzML parser.
            arrays: What spectrum 0 states on each array, by group id.

        Raises:
            ConversionRefused: If an array's own precision term names a
                width other than its param group's.
        """
        groups = _parsed_metadata(parser).referenceable_param_groups
        expected: List[Tuple[str, Any, Optional[str]]] = []
        for label, group_id, _precision in _binary_array_specs(parser):
            group = groups.get(group_id)
            names = [
                n for n in parser.precisionDict if group and n in group.param_by_name
            ]
            expected.append((label, group_id, names[0] if names else None))
        if self._mobility is not None:
            expected.append(
                (
                    "ion mobility",
                    self._mobility.group_id,
                    dtype_name(self._mobility.dtype),
                )
            )

        for label, group_id, group_name in expected:
            declared = arrays.get(group_id)
            if declared is None or not declared.precision_names:
                continue
            own = sorted(set(declared.precision_names))
            if own == [group_name]:
                continue
            raise ConversionRefused(
                f"imzML spectrum 0's {label} array states its own precision, "
                f"{' and '.join(own)}, but its param group {group_id!r} is "
                f"read as {group_name}. The parser reads every {label} array at "
                f"the group's width, so this one would decode to wrong values. "
                f"State one precision, in the group."
            )

    def _validate_own_compression(
        self, parser: ImzMLParser, arrays: Dict[Any, _FirstArray]
    ) -> None:
        """Refuse an array on spectrum 0 that states another compression.

        The parser and the reader take compression from the param group,
        as they take precision. An array that states its own compression,
        other than its group's, would be read the group's way. Checked on
        spectrum 0 only, like the precision (D64, D96).

        Args:
            parser: An initialized ImzML parser.
            arrays: What spectrum 0 states on each array, by group id.

        Raises:
            ConversionRefused: If an array's own compression term differs
                from its param group's.
        """
        groups = _parsed_metadata(parser).referenceable_param_groups
        specs = [
            (label, group_id) for label, group_id, _p in _binary_array_specs(parser)
        ]
        if self._mobility is not None:
            specs.append(("ion mobility", self._mobility.group_id))
        for label, group_id in specs:
            declared = arrays.get(group_id)
            if declared is None or not declared.compression_names:
                continue
            own = set(declared.compression_names) - {NO_COMPRESSION_NAME}
            stated = compression_terms(groups.get(group_id)) - {NO_COMPRESSION_NAME}
            if own == stated:
                continue
            raise ConversionRefused(
                f"imzML spectrum 0's {label} array states its own compression, "
                f"{' and '.join(declared.compression_names)}, but its param "
                f"group {group_id!r} states "
                f"{' and '.join(sorted(stated)) or NO_COMPRESSION_NAME}. Every "
                f"{label} array is read the group's way, so this one would "
                f"decode to wrong values. State one compression, in the group."
            )

    def _validate_offset_arrays(self, arrays: _OffsetArrays) -> None:
        """Check the offset and length arrays for internally impossible values.

        Note that ``mz_len == int_len`` is not a corruption guard: the lengths
        come from ``IMS:1000103`` while pyimzml's offset repair touches only
        ``IMS:1000102``, so a re-pointed read agrees with itself. It is here
        because it is nearly free and it does catch truncation faults.

        Args:
            arrays: The parser's offsets and lengths, as int64.

        Raises:
            ConversionRefused: If any value is negative, or if a spectrum's m/z
                and intensity arrays declare different numbers of values.
        """
        for label, values in (
            ("m/z offset", arrays.mz_offsets),
            ("m/z length", arrays.mz_lengths),
            ("intensity offset", arrays.int_offsets),
            ("intensity length", arrays.int_lengths),
        ):
            negative = np.flatnonzero(values < 0)
            if negative.size:
                idx = int(negative[0])
                raise ConversionRefused(
                    f"imzML spectrum {idx} declares a negative {label} of "
                    f"{int(values[idx]):,} ({negative.size:,} spectra "
                    f"affected). Offsets and lengths are byte and element "
                    f"counts and cannot be negative; pyimzml's signed-32-bit "
                    f"offset repair did not remove this one."
                )

        mismatch = np.flatnonzero(arrays.mz_lengths != arrays.int_lengths)
        if mismatch.size:
            idx = int(mismatch[0])
            raise ConversionRefused(
                f"imzML spectrum {idx} declares {int(arrays.mz_lengths[idx]):,} "
                f"m/z values but {int(arrays.int_lengths[idx]):,} intensity "
                f"values ({mismatch.size:,} spectra disagree). A spectrum's two "
                f"arrays describe the same peaks and must be the same length."
            )

    def _stored_blocks(
        self, parser: ImzMLParser, arrays: _OffsetArrays
    ) -> List[Tuple[str, NDArray[np.int64], NDArray[np.int64]]]:
        """Each array kind's per-spectrum start byte and byte count in the .ibd.

        An uncompressed array occupies its count times its width. A
        zlib-compressed one occupies its encoded length, ``IMS:1000104``
        (D96).

        Args:
            parser: An initialized ImzML parser.
            arrays: The parser's offsets and lengths, as int64.

        Returns:
            ``(label, offsets, byte counts)`` for m/z, intensity and, when
            the file has one, the ion mobility array.
        """
        blocks: List[Tuple[str, NDArray[np.int64], NDArray[np.int64]]] = []
        for label, offsets, counts, precision in (
            ("m/z", arrays.mz_offsets, arrays.mz_lengths, parser.mzPrecision),
            (
                "intensity",
                arrays.int_offsets,
                arrays.int_lengths,
                parser.intensityPrecision,
            ),
        ):
            encoded = encoded_lengths(parser, label)
            nbytes = (
                counts * _itemsize(parser, label, precision)
                if encoded is None
                else encoded.astype(np.int64)
            )
            blocks.append((label, offsets, nbytes))
        if self._mobility is not None:
            mob_offsets, mob_lengths, mob_encoded = self._ensure_mobility_offsets()
            blocks.append(
                (
                    "ion mobility",
                    mob_offsets,
                    (
                        mob_encoded
                        if self._mobility.compressed
                        else mob_lengths * self._mobility.dtype.itemsize
                    ),
                )
            )
        return blocks

    def _validate_ibd_extent(self, parser: ImzMLParser, arrays: _OffsetArrays) -> None:
        """Check that every declared array lies inside the .ibd.

        Args:
            parser: An initialized ImzML parser.
            arrays: The parser's offsets and lengths, as int64.

        Raises:
            ConversionRefused: If any spectrum's array ends past the end of the
                ``.ibd``.
        """
        if self.ibd_path is None or arrays.mz_offsets.size == 0:
            return
        ibd_size = self.ibd_path.stat().st_size

        # The third array is subject to the same check; without it a
        # mobility export always looked like it had trailing bytes.
        declared = self._stored_blocks(parser, arrays)

        max_end = 0
        for label, offsets, nbytes in declared:
            end = offsets + nbytes
            max_end = max(max_end, int(end.max()))
            past = np.flatnonzero(end > ibd_size)
            if past.size:
                idx = int(past[0])
                raise ConversionRefused(
                    f"imzML spectrum {idx} declares a {label} array ending at "
                    f"byte {int(end[idx]):,}, but {self.ibd_path.name} is "
                    f"{ibd_size:,} bytes ({past.size:,} spectra are affected; "
                    f"the furthest ends at {int(end.max()):,}). The .ibd is "
                    f"truncated or its offsets are wrong -- pyimzml would "
                    f"return empty arrays for these spectra without raising, "
                    f"and they would simply be missing from the output."
                )

        if max_end != ibd_size:
            logger.warning(
                f"{self.ibd_path.name} is {ibd_size:,} bytes but the last byte "
                f"any spectrum declares is {max_end:,}, leaving "
                f"{ibd_size - max_end:,} unaccounted for. Trailing bytes are "
                f"legal, but this is also what a partially-copied .ibd looks "
                f"like."
            )

        if np.any(np.diff(arrays.mz_offsets) < 0) or np.any(
            np.diff(arrays.int_offsets) < 0
        ):
            logger.warning(
                "imzML offsets are not monotonically non-decreasing. This is "
                "legal, but pyimzml's signed-32-bit offset repair assumes "
                "document order matches byte order and silently rewrites every "
                "offset after a sign flip when it does not."
            )

    def _validate_array_overlap(
        self, parser: ImzMLParser, arrays: _OffsetArrays
    ) -> None:
        """Refuse arrays whose byte ranges in the .ibd overlap, on any spectrum.

        A spectrum that states more values than it stores reads into the
        next array: its last m/z values are the next array's bytes, and an
        invented m/z of 134,217,760 joined the mass range at exit 0. The
        extent check above catches this only for the last array in the
        file. Every spectrum's m/z, intensity and ion mobility arrays are
        checked here from the offsets and lengths already in memory (0.46 s
        for 918,855 spectra).

        Two arrays of the same kind may point at exactly the same bytes: a
        continuous file's spectra share one m/z block, and an export may
        share one mobility block. Any other overlap is refused, including an
        m/z and an intensity array on the same bytes.
        A spectrum that states fewer values than it stores leaves a gap, not
        an overlap, and is a known limit (D64).

        Args:
            parser: An initialized ImzML parser.
            arrays: The parser's offsets and lengths, as int64.

        Raises:
            ConversionRefused: If any two arrays overlap without being the
                same range.
        """
        n = int(arrays.mz_offsets.size)
        if n == 0:
            return
        blocks = self._stored_blocks(parser, arrays)

        starts = np.concatenate([offsets for _l, offsets, _b in blocks])
        ends = starts + np.concatenate([nbytes for _l, _o, nbytes in blocks])
        kinds = np.repeat(np.arange(len(blocks)), n)
        spectra = np.tile(np.arange(n), len(blocks))

        present = ends > starts
        starts, ends = starts[present], ends[present]
        kinds, spectra = kinds[present], spectra[present]

        order = np.lexsort((kinds, ends, starts))
        starts, ends = starts[order], ends[order]
        kinds, spectra = kinds[order], spectra[order]
        shared = np.zeros(starts.size, dtype=bool)
        shared[1:] = (
            (starts[1:] == starts[:-1])
            & (ends[1:] == ends[:-1])
            & (kinds[1:] == kinds[:-1])
        )
        keep = ~shared
        starts, ends = starts[keep], ends[keep]
        kinds, spectra = kinds[keep], spectra[keep]
        if starts.size < 2:
            return

        reach = np.maximum.accumulate(ends)
        clash = np.flatnonzero(starts[1:] < reach[:-1])
        if clash.size == 0:
            return
        later = int(clash[0]) + 1
        earlier = int(np.argmax(ends[:later]))
        raise ConversionRefused(
            f"imzML spectrum {int(spectra[earlier])} declares its "
            f"{blocks[int(kinds[earlier])][0]} array from byte "
            f"{int(starts[earlier]):,} to byte {int(ends[earlier]):,}, which "
            f"runs into the {blocks[int(kinds[later])][0]} array of spectrum "
            f"{int(spectra[later])} at byte {int(starts[later]):,} "
            f"({clash.size:,} overlaps in all). The parser would read the "
            f"next array's bytes as values. Each array needs bytes of its own, "
            f"or exactly the same bytes as another, as a shared m/z axis has."
        )

    def _validate_z_statement(self, parser: ImzMLParser) -> None:
        """Refuse a file that states z on some spectra only, or in a group.

        The parser hook recorded each spectrum's z as pyimzml read it; see
        :func:`thyra.utils.imzml_coordinate_base.z_is_stated` for the rule.

        Args:
            parser: An initialized ImzML parser.

        Raises:
            ConversionRefused: If the file mixes stated and unstated z, or
                takes z from a parameter group.
        """
        states = parser.__dict__.get(Z_STATES_ATTRIBUTE)
        if states is None or self.imzml_path is None:
            return
        z_is_stated(states, self.imzml_path, parser.__dict__.get(Z_GROUP_ATTRIBUTE))

    def _check_ibd_uuid(self, parser: ImzMLParser) -> None:
        """Say so when the ``.ibd`` header does not carry the declared UUID.

        The imzML specification puts the binary file's UUID in the first 16
        bytes of the ``.ibd`` and the same value in the XML as
        ``IMS:1000080``. Matching them is the only check that tells an
        ``.imzML`` apart from a *different* acquisition's ``.ibd`` sitting
        beside it under the right name -- every other check here reads the
        XML's own numbers against the ``.ibd``'s size, which a wrong-but-
        plausible pairing can satisfy. Thyra read the term for the metadata
        store and never compared it (issue #261).

        **A warning, not a refusal**, and that is measured rather than
        cautious. Of the three real files in the corpus, ``pea`` and the
        Xenium export match byte for byte; ``bellini``, an IONTOF SurfaceLab
        export, declares ``{FC37F303-A9C0-4CD3-A28E-1D18E523C269}`` while its
        ``.ibd`` header reads ``3ad1bacd-dcc3-4f7b-aea7-f9b375dbf731``. Its
        first spectrum starts at byte 16, so the header slot is there and
        populated -- the writer simply put two different values in the two
        places. That file converts correctly under every other check, so a
        refusal here would reject data Thyra reads right today, for a
        disagreement between two copies of an identifier neither of which is
        used to locate a byte.

        Silent when either side is absent: a file that declares no UUID, or
        an ``.ibd`` shorter than its header, has nothing to compare and the
        extent checks above already speak for the truncated case.
        """
        if self.ibd_file is None:
            return

        declared = None
        try:
            metadata = parser.metadata
            if metadata is None:
                return
            param_by_name = metadata.file_description.param_by_name
            value = param_by_name.get(ImzMLAccessions.UUID_NAME)
            if isinstance(value, str):
                # Vendors differ on the registry-format braces (IONTOF writes
                # them, SCiLS does not) and on case; the hyphens are
                # positional, not data. Compare the 32 hex digits alone.
                declared = value.strip().strip("{}").replace("-", "").lower()
        except AttributeError:
            return
        if not declared:
            return

        try:
            here = self.ibd_file.tell()
            self.ibd_file.seek(0)
            header = self.ibd_file.read(16)
            self.ibd_file.seek(here)
        except OSError as e:
            logger.debug("Could not read the .ibd UUID header: %s", str(e))
            return
        if len(header) != 16:
            return

        found = header.hex()
        if found == declared:
            return

        name = self.ibd_path.name if self.ibd_path else ".ibd"
        logger.warning(
            "imzML declares binary-file UUID %s (IMS:1000080) but %s begins "
            "with %s. The two are meant to be the same value, so either the "
            "writer filled the two places independently, or %s is paired "
            "with another acquisition's binary file. Reading continues -- the "
            "offsets, not the UUID, locate the data -- but check the pair if "
            "the spectra look wrong.",
            declared,
            name,
            found,
            self.imzml_path.name if self.imzml_path else "this .imzML",
        )

    def _cache_all_coordinates(self) -> None:
        """Cache all coordinates for faster access.

        Converts the file's coordinates to 0-based coordinates for internal
        use. Uses vectorized numpy operations for speed. Stores as numpy
        array for O(1) index lookup without dict overhead.

        No axis gets a constant base. x and y are 1-based by the imzML
        specification, but 0-based exports exist and subtracting a constant
        1 cost them their first row and column (issue #244); z is not
        reliably either base. All three come from
        :meth:`_coordinate_bases`.
        """
        # Parser should already be initialized when this is called from
        # _initialize_parser

        if self.parser is None:
            raise RuntimeError("Parser is not initialized")
        n_coords = len(self.parser.coordinates)
        logger.info(f"Caching {n_coords:,} coordinates...")

        x_base, y_base, z_base = self._coordinate_bases()

        # Vectorized conversion using numpy (much faster than Python loop)
        # np.array() on the coordinates list is the main cost here
        # Read as int64 and rebased before narrowing: imzML allows any
        # non-negative position, and one of 2**31 or more failed the int32
        # cast here, before the converter could say the grid is too large
        # (issue #527). Narrowed to int32 once the rebased values fit.
        coordinates = np.array(self.parser.coordinates, dtype=np.int64)
        coordinates -= np.array([x_base, y_base, z_base], dtype=np.int64)
        info = np.iinfo(np.int32)
        if (
            coordinates.size
            and info.min <= coordinates.min()
            and coordinates.max() <= info.max
        ):
            self._coordinates_array = coordinates.astype(np.int32)
        else:
            self._coordinates_array = coordinates

        logger.info(f"Cached {n_coords:,} coordinates as numpy array")

    def _create_metadata_extractor(self) -> MetadataExtractor:
        """Create ImzML metadata extractor.

        With ``metadata_only``, the head of the document answers this
        without the parser being built at all -- which is the difference
        between 0.4 ms and 64 s on a 2.0 GiB file (issue #360). A file
        that declares no raster geometry cannot be described from its
        head, and falls back to the full parse rather than to an invented
        grid; see
        :func:`~thyra.metadata.extractors.imzml_header_extractor.head_shortfall`
        for the three files that do.
        """
        if self._metadata_only:
            extractor = self._header_metadata_extractor()
            if extractor is not None:
                return extractor

        self._ensure_parser_initialized()

        if not self.imzml_path:
            raise ValueError("ImzML path not available")
        if self.parser is None:
            raise RuntimeError("Parser is not initialized")

        return ImzMLMetadataExtractor(
            self.parser, self.imzml_path, spectrum_type=self.spectrum_type
        )

    def _header_metadata_extractor(self) -> Optional[MetadataExtractor]:
        """The head-only extractor, or ``None`` if the head is not enough.

        The ``.ibd`` is never opened, but it is checked twice: that it
        exists, and that it is long enough to hold the last array the
        document declares. Both are what a wizard card is for -- an
        acquisition nobody can convert should say so before someone
        tries, which is what ``preview_msi`` did when the full parse ran
        the validator on the way past. The second check is one-sided; see
        :func:`~thyra.readers.imzml.header.declared_binary_extent`.
        """
        # Imported here, not at module scope: the header extractor reaches
        # back into this package, and this module is what imports it.
        from ...metadata.extractors.imzml_header_extractor import (
            ImzMLHeaderExtractor,
            head_shortfall,
        )
        from .header import declared_binary_extent, read_header

        if self.filepath is None:
            raise ValueError("No file path provided for parser initialization")

        imzml_path = Path(self.filepath)
        ibd_path = imzml_path.with_suffix(".ibd")
        if not ibd_path.exists():
            raise ConversionRefused(
                f"Corresponding .ibd file not found for {imzml_path}"
            )

        try:
            header = read_header(imzml_path)
        except (ElementTree.ParseError, ValueError) as e:
            raise ConversionRefused(_unparseable(imzml_path, e)) from e

        ibd_size = ibd_path.stat().st_size
        extent = declared_binary_extent(
            imzml_path, itemsize_of=lambda group: _group_itemsize(header, group)
        )
        if extent is not None and extent.end_byte > ibd_size:
            spectrum = (
                f"spectrum {extent.spectrum_index}"
                if extent.spectrum_index is not None
                else "the last spectrum"
            )
            raise ConversionRefused(
                f"imzML {spectrum} declares an array ending at byte "
                f"{extent.end_byte:,}, but {ibd_path.name} is "
                f"{ibd_size:,} bytes. The .ibd is truncated or its offsets "
                f"are wrong -- pyimzml would return empty arrays for those "
                f"spectra without raising, and they would simply be missing "
                f"from the output."
            )

        shortfall = head_shortfall(header)
        if shortfall is not None:
            logger.info(
                "%s: %s, so its metadata is read the full way instead.",
                imzml_path.name,
                shortfall,
            )
            return None

        # Recorded so the rest of the reader agrees with what was read,
        # without the parser having been built.
        self.imzml_path = imzml_path
        self.ibd_path = ibd_path
        return ImzMLHeaderExtractor(
            header, imzml_path, spectrum_type=self.spectrum_type
        )

    @property
    def has_shared_mass_axis(self) -> bool:
        """Check if all spectra share the same m/z axis.

        True when every spectrum points at one m/z block, measured from the
        offsets rather than taken from the declared mode: a file that
        declares continuous mode but writes a block per spectrum is read as
        processed (D82).
        """
        self._ensure_parser_initialized()
        return self._one_mz_block

    @property
    def _one_mz_block(self) -> bool:
        """Declared continuous, and every spectrum points at one m/z block."""
        return self.is_continuous and self._continuous_uniform

    def get_common_mass_axis(self) -> NDArray[np.float64]:
        """Return the common mass axis composed of all unique m/z values.

        When every spectrum points at one m/z block, returns that block.
        Otherwise collects all unique m/z values across spectra, also for a
        file that declares continuous mode but writes a block per spectrum.

        Returns:
            NDArray[np.float64]: Array of m/z values in ascending order

        Raises:
            ValueError: If the common mass axis cannot be created
        """
        self._ensure_parser_initialized()

        if self._common_mass_axis is None:
            # We know parser is not None at this point
            parser = cast(ImzMLParser, self.parser)

            if self._one_mz_block:
                logger.info("Using m/z values from first spectrum (continuous mode)")
                if self._continuous_mzs is not None:
                    # Iteration already decoded the shared block; reuse the
                    # object so axis and yielded m/z stay identity-equal
                    # whichever is asked for first (unless the block has
                    # duplicates, in which case the axis is its unique form).
                    self._common_mass_axis = self._deduplicated_shared_axis(
                        self._continuous_mzs
                    )
                else:
                    spectrum_data = read_spectrum(parser, _kept_indices(parser)[0])
                    if spectrum_data is None or len(spectrum_data) < 1:
                        raise ValueError("Could not get first spectrum")

                    mzs = _as_float64(spectrum_data[0])
                    if mzs.size == 0:
                        raise ConversionRefused("First spectrum contains no m/z values")

                    self._common_mass_axis = self._deduplicated_shared_axis(mzs)
                    self._continuous_mzs = mzs
            else:
                # Widened once here, so the axis and the yielded arrays
                # share one precision (D36).
                self._common_mass_axis = _as_float64(
                    self._extract_continuous_mass_axis(parser)
                )

        # Return the common mass axis
        return self._common_mass_axis

    def _extract_continuous_mass_axis(self, parser: ImzMLParser) -> NDArray[np.float64]:
        """Build the common mass axis for processed-mode data.

        Returns exactly what ``np.unique(np.concatenate(all_mzs))`` returned:
        sorted, deduplicated, with the dtype following the file's mzPrecision.

        This streams the file rather than collecting it. The previous
        implementation held every spectrum's m/z array in a list, concatenated
        that into one array, and handed the result to ``np.unique`` -- three
        live copies of the whole m/z payload P, plus the output. Measured peak
        was 3.40-3.51x P on data whose spectra share m/z values and 4.32-4.39x
        P when every value is distinct, which put a hard ceiling around a
        40 GB input on a 128 GB machine.

        Here each spectrum is copied into a scratch buffer, and when that
        buffer fills it is sorted, deduplicated, and merged into the running
        axis. Peak memory becomes a function of the number of *unique* values
        rather than the payload: measured 15.2-15.5 MiB, flat, for payloads
        from 32 MiB to 16 GiB of shared-grid data, and 2.00x P in the
        all-distinct case, which is the structural floor for an out-of-place
        merge.

        Args:
            parser: An initialized ImzML parser.

        Returns:
            Sorted, unique m/z values across all spectra.

        Raises:
            ValueError: If no spectrum yielded any m/z values, or if
                ``max_mass_axis_length`` is set and the axis outgrows it.
        """
        logger.info(
            "Building common mass axis from all unique m/z values " "(processed mode)"
        )

        # A spectrum that is not converted adds no m/z to the axis (D73).
        kept = _kept_indices(parser)
        total_spectra = len(kept)
        accumulator = MassAxisAccumulator(total_spectra, self.max_mass_axis_length)

        with tqdm(
            total=total_spectra,
            desc="Building common mass axis",
            unit="spectrum",
        ) as pbar:
            for idx in kept:
                mzs = _read_spectrum_mzs(parser, idx)
                if mzs is not None:
                    # Deliberately outside the read's try/except: a
                    # max_mass_axis_length failure must not be swallowed and
                    # logged as a per-spectrum warning.
                    accumulator.add(mzs)
                mzs = None
                pbar.update(1)

        axis = accumulator.finish()
        logger.info(f"Created common mass axis with {axis.size} unique m/z values")
        return axis

    def _coordinate_bases(self) -> Tuple[int, int, int]:
        """The ``(x, y, z)`` values in this file that map onto index 0.

        Measured off the file rather than assumed, because imzML gives no
        guarantee about the base and pyimzml is inconsistent about it:
        when ``IMS:1000052`` is absent it synthesises ``z = 1``, but an
        explicit ``z = 0`` is passed through verbatim -- contradicting its
        own docstring, which promises zero.

        Both z conventions were previously folded onto plane 0 by
        ``np.maximum(z - 1, 0)``. On a file written 0-based that merges
        planes 0 and 1: a two-plane acquisition converts to a two-row table
        whose rows are the union of both planes, with nothing logged.

        x and y are **not** rebased the same way, and
        :mod:`thyra.utils.imzml_coordinate_base` holds the reasoning: they
        have a physical origin that z does not, so only a 0 is folded down
        (issue #244).

        Neither ``bellini``, ``pea`` nor ``xenium`` declares ``IMS:1000052``,
        so all three go through pyimzml's synthesised ``z = 1`` and this
        returns 1 for z -- the same answer the clamp gave. The whole z path
        is exercised only in the shape real data does not have, which is why
        this went unnoticed.

        Memoised: the scan is one pass over ``parser.coordinates``
        (~60 ms at 900k spectra, against a 63 s parse), and the callers
        below would otherwise repeat it per spectrum.

        Returns:
            ``(x_base, y_base, z_base)``.

        Raises:
            RuntimeError: If the parser is not initialised.
        """
        if self._coordinate_bases_value is None:
            if self.parser is None:
                raise RuntimeError("Parser is not initialized")
            self._coordinate_bases_value = coordinate_bases(
                self.parser.coordinates, log=True
            )
        return self._coordinate_bases_value

    def _get_spectrum_coordinates(
        self, parser: ImzMLParser, idx: int
    ) -> Tuple[int, int, int]:
        """Get 0-based coordinates for a spectrum."""
        if self._coordinates_array is not None:
            # Fast O(1) numpy array lookup
            row = self._coordinates_array[idx]
            return (int(row[0]), int(row[1]), int(row[2]))

        # Fallback: compute on the fly. Every axis is rebased on what the
        # file actually contains -- see _coordinate_bases().
        x, y, z = parser.coordinates[idx]
        x_base, y_base, z_base = self._coordinate_bases()
        return cast(
            Tuple[int, int, int],
            (x - x_base, y - y_base, z - z_base),
        )

    def _read_spectrum_arrays(
        self, parser: ImzMLParser, idx: int
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Read one spectrum's arrays, reusing the shared m/z block when legal.

        pyimzml's ``getspectrum`` seeks and decodes both binary arrays on
        every call. In continuous mode every spectrum references the same
        m/z block (verified against the offsets at init -- see
        ``_continuous_uniform``), so re-reading it per spectrum roughly
        triples the decode work: measured ~1.6 ms per 331k-point spectrum
        for both arrays against ~0.5 ms for the intensities alone, paid
        twice per streaming conversion. Here the m/z block is decoded once
        and only the intensity bytes are read per spectrum, with the same
        seek/read/frombuffer sequence pyimzml itself performs. A
        zlib-compressed array is inflated on the way, the shared m/z block
        once (D96).

        Args:
            parser: An initialized ImzML parser.
            idx: Spectrum index.

        Returns:
            The (m/z, intensity) arrays the file stores, as float64 (D36).
        """
        if not self._continuous_uniform:
            mzs, intensities = read_spectrum(parser, idx)
            return _as_float64(mzs), _as_float64(intensities)

        mzs = self._continuous_mzs
        if mzs is None:
            # Prefer the axis object get_common_mass_axis cached, so the
            # arrays this yields are identity-equal to the converter's
            # common axis and its equality checks cost O(1).
            if self._common_mass_axis is not None:
                mzs = self._continuous_mzs = self._common_mass_axis
            else:
                # Widened once, when cached: a cast per spectrum would hand
                # out a new object each time and lose that identity.
                mzs, intensities = read_spectrum(parser, idx)
                mzs = self._continuous_mzs = _as_float64(mzs)
                return mzs, _as_float64(intensities)

        if encoded_lengths(parser, "intensity") is not None:
            return mzs, _as_float64(read_intensities_direct(parser, idx))
        precision = parser.intensityPrecision
        m = _ibd_handle(parser)
        m.seek(parser.intensityOffsets[idx])
        data = m.read(
            parser.intensityLengths[idx] * _itemsize(parser, "intensity", precision)
        )
        return mzs, _as_float64(np.frombuffer(data, dtype=precision))

    def _process_single_spectrum(
        self, parser: ImzMLParser, idx: int, pbar, tally: DropTally
    ) -> Optional[
        Tuple[Tuple[int, int, int], NDArray[np.float64], NDArray[np.float64]]
    ]:
        """Process a single spectrum and return its data."""
        try:
            coords = self._get_spectrum_coordinates(parser, idx)
            mzs, intensities = self._read_spectrum_arrays(parser, idx)

            # Apply intensity threshold filtering if configured
            mzs, intensities = self._apply_intensity_filter(mzs, intensities)

            if mzs.size > 0 and intensities.size > 0:
                pbar.update(1)
                return coords, mzs, intensities

            pbar.update(1)
            return None
        except ConversionRefused:
            # A refusal is a decision, not a bad spectrum. It subclasses
            # ValueError, so the broad clause below would have demoted it
            # to one warning among thousands (#308).
            raise
        except Exception as e:
            tally.drop(f"spectrum {idx}", e)
            pbar.update(1)
            return None

    def _iter_spectra_single(
        self, parser: ImzMLParser, kept: Sequence[int], pbar
    ) -> Generator[
        Tuple[
            Tuple[int, int, int],
            int,
            NDArray[np.float64],
            NDArray[np.float64],
        ],
        None,
        None,
    ]:
        """Process spectra one at a time, each with its position in the list.

        Only the spectra in ``kept`` are read: the MSn spectra the
        per-pixel rule leaves out are skipped, and keep their positions.
        """
        tally = DropTally(logger, "spectra that could not be read")
        for idx in kept:
            result = self._process_single_spectrum(parser, idx, pbar, tally)
            if result is not None:
                coords, mzs, intensities = result
                yield coords, idx, mzs, intensities
        tally.summarise(len(kept))

    def iter_spectra(self) -> Generator[
        Tuple[Tuple[int, int, int], NDArray[np.float64], NDArray[np.float64]],
        None,
        None,
    ]:
        """Iterate through spectra with progress monitoring.

        Maps m/z values to the common mass axis using searchsorted for
        accurate representation in the output data structures.

        Yields:
            Tuple containing:
                - Tuple[int, int, int]: Coordinates (x, y, z) - 0-based
                - NDArray[np.float64]: m/z values array
                - NDArray[np.float64]: Intensity values array

        Raises:
            ValueError: If parser is not initialized and no filepath is
                available
        """
        for coords, _, mzs, intensities in self._iter_spectra_with_order():
            yield coords, mzs, intensities

    @property
    def has_acquisition_order(self) -> bool:
        """Always: the file lists its spectra in an order, which is taken as it."""
        return True

    def iter_spectra_with_acquisition_order(self) -> Generator[
        Tuple[
            Tuple[int, int, int],
            int,
            NDArray[np.float64],
            NDArray[np.float64],
        ],
        None,
        None,
    ]:
        """:meth:`iter_spectra` with each spectrum's position in the file's list.

        The position is 0-based, counted over every ``<spectrum>`` of the
        document -- empty ones included -- so it is the mzML ``index`` the
        spectrum was written with. imzML does not say whether a writer
        listed the spectra as they were acquired; the list is the only
        order the file has, and it is taken as the acquisition order. An
        MSn spectrum left out beside MS1 (D73) is not yielded, and keeps
        its position.
        """
        yield from self._iter_spectra_with_order()

    def _iter_spectra_with_order(
        self,
    ) -> Generator[
        Tuple[
            Tuple[int, int, int],
            int,
            NDArray[np.float64],
            NDArray[np.float64],
        ],
        None,
        None,
    ]:
        """The one loop behind both spectrum iterators, with list positions."""
        self._ensure_parser_initialized()

        parser = cast(ImzMLParser, self.parser)
        kept = _kept_indices(parser)
        total_spectra = len(kept)
        dimensions = self.get_essential_metadata().dimensions
        total_pixels = dimensions[0] * dimensions[1] * dimensions[2]

        logger.info(
            f"Processing {total_spectra} spectra in a grid of " f"{total_pixels} pixels"
        )

        with tqdm(
            total=total_spectra,
            desc="Reading spectra",
            unit="spectrum",
            disable=getattr(self, "_quiet_mode", False),
        ) as pbar:
            # One loop. The "batch" form was a nested loop over the same
            # flat range calling the same per-spectrum function, so both
            # branches read the file one spectrum at a time and returned
            # identical output -- verified on a real fixture before the
            # branch was removed (#309).
            yield from self._iter_spectra_single(parser, kept, pbar)

    def _deduplicated_shared_axis(
        self, mzs: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """The common axis a shared m/z block defines: its sorted unique values.

        A continuous file may legally repeat an m/z value -- an export with
        ion mobility lists a feature once per mobility at which it was
        found, so two isomers at one m/z are two entries. The MSI table's
        axis is strictly increasing by contract, so the duplicates collapse
        into one column there and their intensities are summed over
        mobility; the mobility-resolved table keeps them apart.
        """
        if mzs.size < 2 or bool(np.all(np.diff(mzs) > 0)):
            return mzs
        axis = np.unique(mzs)
        n_dup = int(mzs.size - axis.size)
        if self._mobility is not None:
            logger.info(
                "Shared m/z block repeats %d value(s), split by ion mobility; the "
                "MSI table sums them per m/z and the mobility table keeps them apart",
                n_dup,
            )
        else:
            logger.warning(
                "Shared m/z block is not strictly increasing (%d repeated or "
                "unordered value(s)); the common axis is its sorted unique form "
                "and coincident intensities are summed",
                n_dup,
            )
        return axis

    # ------------------------------------------------------------------
    # Ion mobility: the third binary array
    # ------------------------------------------------------------------

    @property
    def has_ion_mobility(self) -> bool:
        """Whether the file has a mobility array the store can use.

        The file declares one beside m/z and intensity, and every value in
        it is a finite number. A NaN or infinite mobility has no place on
        an axis, so such a file is converted without its mobility: no
        mobility table, heatmap, grid or ``mobility_axis`` (D82). Asking
        reads every converted spectrum's mobility array once
        (:meth:`_survey_mobility`); a file without the array reads nothing.
        """
        self._ensure_parser_initialized()
        if self._mobility is None:
            return False
        return self._survey_mobility().n_non_finite == 0

    @property
    def has_shared_mobility_axis(self) -> bool:
        """Whether every spectrum carries the same (m/z, mobility) pairs.

        Two checks, both on every converted spectrum (D82): all spectra
        point at one m/z block, measured from the offsets rather than taken
        from the declared mode, and every mobility array equals the first.
        The writer both TIMS tools use stores a mobility copy per spectrum
        even in continuous mode, so the copies are compared, not assumed.
        """
        if not self.has_ion_mobility:
            return False
        return self._survey_mobility().shared is not None

    def _ensure_mobility_offsets(
        self,
    ) -> Tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
        """Collect the mobility array's per-spectrum offsets once."""
        if self._mobility_offsets is not None:
            return self._mobility_offsets
        if self._mobility is None or self.imzml_path is None:
            raise ConversionRefused("This imzML declares no ion mobility array")
        parser = cast(ImzMLParser, self.parser)
        n_spectra = len(parser.coordinates)
        offsets, lengths, encoded = collect_array_offsets(
            self.imzml_path, self._mobility.group_id, n_spectra
        )
        # Judged on the spectra that are converted: an MSn spectrum left out
        # beside MS1 (D73) is never read, so its mobility array is not asked.
        left_out = imzml_left_out(parser)
        converted = (
            np.ones(n_spectra, dtype=bool)
            if left_out is None or left_out.size != n_spectra
            else ~left_out
        )
        missing = int(np.count_nonzero((offsets < 0) & converted))
        if missing:
            raise ConversionRefused(
                f"{missing} of {int(converted.sum())} spectra reference no ion "
                f"mobility array although the file declares one "
                f"({self._mobility.group_id})"
            )
        if self._mobility.compressed:
            unstated = np.flatnonzero((encoded < 0) & (offsets >= 0) & converted)
            if unstated.size:
                raise ConversionRefused(
                    f"imzML spectrum {int(unstated[0])} states no encoded "
                    f"length ({ENCODED_LENGTH_ACCESSION}) for its "
                    f"zlib-compressed ion mobility array ({unstated.size:,} "
                    f"spectra affected). Without it the bytes the array "
                    f"occupies in the .ibd are not known."
                )
        mz_lengths = np.fromiter(parser.mzLengths, dtype=np.int64, count=n_spectra)
        mismatch = np.flatnonzero((lengths != mz_lengths) & converted)
        if mismatch.size:
            first = int(mismatch[0])
            raise ConversionRefused(
                f"Spectrum {first} declares {int(lengths[first])} ion mobility "
                f"values for {int(mz_lengths[first])} m/z values; the arrays "
                "must be parallel"
            )
        self._mobility_offsets = (offsets, lengths, encoded)
        return self._mobility_offsets

    def _read_mobility_array(self, idx: int) -> NDArray[np.float64]:
        """Decode one spectrum's mobility array from the .ibd."""
        offsets, lengths, encoded = self._ensure_mobility_offsets()
        spec = cast(MobilityArraySpec, self._mobility)
        parser = cast(ImzMLParser, self.parser)
        m = _ibd_handle(parser)
        if spec.compressed:
            return decode_zlib_array(
                m,
                int(offsets[idx]),
                int(lengths[idx]),
                spec.dtype,
                int(encoded[idx]),
                f"spectrum {idx}'s ion mobility array",
            ).astype(np.float64, copy=False)
        m.seek(int(offsets[idx]))
        data = m.read(int(lengths[idx]) * spec.dtype.itemsize)
        values = np.frombuffer(data, dtype=spec.dtype)
        if values.size != int(lengths[idx]):
            raise ConversionRefused(
                f"Spectrum {idx}: ion mobility array truncated in the .ibd "
                f"({values.size} of {int(lengths[idx])} values)"
            )
        return values.astype(np.float64, copy=False)

    def _survey_mobility(self) -> _MobilitySurvey:
        """Read every converted spectrum's mobility array once, and remember it.

        One pass answers three questions (D82). Whether one array describes
        every spectrum: the spectra must point at one m/z block and declare
        one length, and every array must equal the first, NaN for NaN. An
        array at the first one's offset is that array and is not re-read,
        nor is any block twice. The smallest and largest finite value,
        which the heatmap and the grid bin over (D46). And how many values
        are not finite: any such value withholds the file's mobility from
        the store (:attr:`has_ion_mobility`), said once here by name.

        Only the spectra that are converted count: an MSn spectrum left out
        beside MS1 (D73) is not read. A file whose arrays cannot be read is
        said once, at ``WARNING``, and has no shared axis and no range, so
        the heatmap and the grid each decline by name rather than failing
        the conversion.
        """
        if self._mobility_survey is not None:
            return self._mobility_survey
        # Outside the try: a file that cannot be opened is refused, not
        # taken for one whose mobility arrays cannot be read.
        self._ensure_parser_initialized()
        try:
            survey = self._read_mobility_survey()
        except Exception as e:
            logger.warning("Could not read the ion mobility values: %s", str(e))
            survey = _MobilitySurvey(None, None, 0, 0)
        self._mobility_survey = survey
        self._mobility_shared = survey.shared
        if survey.n_non_finite:
            logger.warning(
                "%s: %d of %d ion mobility values are not finite numbers (NaN "
                "or infinity). The summed table is written; no mobility "
                "table, mass-mobility heatmap, mobility grid or mobility axis "
                "is.",
                self.imzml_path,
                survey.n_non_finite,
                survey.n_points,
            )
        return survey

    def _read_mobility_survey(self) -> _MobilitySurvey:
        """The pass :meth:`_survey_mobility` makes; may raise on a bad read."""
        offsets, lengths, _ = self._ensure_mobility_offsets()
        kept = np.asarray(_kept_indices(self.parser), dtype=np.int64)
        if kept.size == 0:
            return _MobilitySurvey(None, None, 0, 0)
        start = int(kept[0])
        # Each block once, and how many converted spectra point at it. A
        # block is its offset and its length: two lengths at one offset are
        # two arrays, read and counted apart.
        _, first_of_block, n_refs = np.unique(
            np.column_stack((offsets[kept], lengths[kept])),
            axis=0,
            return_index=True,
            return_counts=True,
        )
        blocks = kept[np.asarray(first_of_block).ravel()]
        n_refs_of = dict(zip(blocks.tolist(), np.asarray(n_refs).ravel().tolist()))
        # The first spectrum's block leads, so every other is compared to it.
        order = [start] + [int(i) for i in blocks if int(i) != start]
        same_lengths = bool(np.all(lengths[kept] == lengths[start]))
        first = self._read_mobility_array(start)
        alike = self._one_mz_block and same_lengths
        lower, upper = np.inf, -np.inf
        n_non_finite = n_points = 0
        for idx in tqdm(
            order,
            desc="Mobility values",
            unit="array",
            disable=getattr(self, "_quiet_mode", False) or len(order) < 2,
        ):
            values = first if idx == start else self._read_mobility_array(idx)
            if alike and idx != start:
                alike = np.array_equal(values, first, equal_nan=True)
            refs = int(n_refs_of.get(idx, 1))
            finite = np.isfinite(values)
            n_points += refs * int(values.size)
            n_non_finite += refs * int(values.size - np.count_nonzero(finite))
            if finite.any():
                lower = min(lower, float(values[finite].min()))
                upper = max(upper, float(values[finite].max()))
        span = value_span(np.array([lower, upper]))
        if not alike:
            logger.info(
                "%s; the mobility dimension is per pixel and no shared "
                "feature axis exists",
                (
                    "Ion mobility values differ between spectra"
                    if self._one_mz_block and same_lengths
                    else "The spectra do not share one m/z block and one "
                    "mobility length"
                ),
            )
        if span is None:
            logger.info(
                "The ion mobility values of this imzML span no range "
                "(no finite value, or a single one)"
            )
        else:
            logger.info("Ion mobility values of this imzML span [%.5f, %.5f]", *span)
        return _MobilitySurvey(first if alike else None, span, n_non_finite, n_points)

    def get_mobility_axis(self) -> Optional[MobilityAxis]:
        """Describe the mobility array, with the shared values when shared."""
        if not self.has_ion_mobility:
            return None
        spec = cast(MobilityArraySpec, self._mobility)
        kind_accession, kind_name = classify_mobility_array(
            spec.array_accession, spec.unit_accession
        )
        return MobilityAxis(
            kind_accession=kind_accession,
            kind_name=kind_name,
            unit_accession=spec.unit_accession,
            unit_name=spec.unit_name,
            array_accession=spec.array_accession,
            values=self._survey_mobility().shared,
            source="imzml",
        )

    def get_mobility_value_range(self) -> Optional[Tuple[float, float]]:
        """The smallest and largest mobility value in the file, or ``None``.

        Read off the values, shared or per pixel, by the one pass of
        :meth:`_survey_mobility`, cached so every caller gets the same two
        floats. A range the file might state is not used in their place:
        only the values are sure to hold every point, and the heatmap and
        the mobility grid both bin over this range, so a box on the one
        indexes the other (design decision D46). A file whose mobility
        arrays cannot be read has no range.
        """
        if not self.has_ion_mobility:
            return None
        return self._survey_mobility().span

    def get_shared_mobility_features(
        self,
    ) -> Optional[Tuple[NDArray[np.float64], NDArray[np.float64]]]:
        """The shared ``(mz, mobility)`` pairs of a continuous mobility export."""
        if not self.has_shared_mobility_axis:
            return None
        parser = cast(ImzMLParser, self.parser)
        if self._continuous_mzs is not None:
            mzs = self._continuous_mzs
        else:
            mzs = self._continuous_mzs = _as_float64(
                read_spectrum(parser, _kept_indices(parser)[0])[0]
            )
        mobility = cast(NDArray[np.float64], self._mobility_shared)
        if mzs.size != mobility.size:
            raise ConversionRefused(
                f"Shared m/z block has {mzs.size} values but the shared mobility "
                f"array has {mobility.size}"
            )
        return mzs, mobility

    def iter_mobility_spectra(self) -> Generator[
        Tuple[
            Tuple[int, int, int],
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
        ],
        None,
        None,
    ]:
        """Iterate spectra as ``(coords, mz, mobility, intensity)`` point clouds.

        The three arrays are parallel; the intensity threshold, when set,
        masks all three together so they stay parallel, keeping every point
        of a peak whose intensity summed over the spectrum reaches it. A
        point whose mobility is not a finite number has no channel to go
        to, so it is left out of the cloud (after the threshold, which
        tests the peak the summed table keeps) and counted once at the end;
        the summed table still holds it. The converter never asks for these
        clouds from such a file (:attr:`has_ion_mobility`), so this is the
        reader's own guard. An MSn spectrum left out beside MS1 (D73) is
        not read.
        """
        self._ensure_parser_initialized()
        if self._mobility is None:
            raise NotImplementedError(
                f"{self.imzml_path} declares no ion mobility array"
            )
        parser = cast(ImzMLParser, self.parser)
        kept = _kept_indices(parser)
        total_spectra = len(kept)
        # Only a file whose spectra share one m/z block can share a mobility
        # array; any other reads each spectrum's own.
        shared = self._survey_mobility().shared if self._one_mz_block else None
        with tqdm(
            total=total_spectra,
            desc="Reading mobility spectra",
            unit="spectrum",
            disable=getattr(self, "_quiet_mode", False),
        ) as pbar:
            tally = DropTally(logger, "mobility spectra that could not be read")
            n_unplaced = 0
            for idx in kept:
                try:
                    coords = self._get_spectrum_coordinates(parser, idx)
                    mzs, intensities = self._read_spectrum_arrays(parser, idx)
                    mobility = (
                        shared if shared is not None else self._read_mobility_array(idx)
                    )
                    if mobility.size != mzs.size:
                        raise ConversionRefused(
                            f"{mobility.size} mobility values for {mzs.size} m/z values"
                        )
                    if self._intensity_threshold is not None:
                        # The peak summed over the spectrum's mobility
                        # scans, as the summed table tests it (D34).
                        keep = summed_peak_mask(
                            mzs, intensities, self._intensity_threshold
                        )
                        mzs, mobility, intensities = (
                            mzs[keep],
                            mobility[keep],
                            intensities[keep],
                        )
                    placed = np.isfinite(mobility)
                    if not placed.all():
                        n_unplaced += int(placed.size - np.count_nonzero(placed))
                        mzs, mobility, intensities = (
                            mzs[placed],
                            mobility[placed],
                            intensities[placed],
                        )
                    if mzs.size > 0:
                        yield coords, mzs, mobility, intensities
                except ConversionRefused:
                    # The length-mismatch refusal raised a dozen lines
                    # above is a decision about the file, not a bad
                    # spectrum. ConversionRefused subclasses ValueError,
                    # so the broad clause below silently demoted it to a
                    # per-spectrum warning (#308).
                    raise
                except Exception as e:
                    tally.drop(f"mobility spectrum {idx}", e)
                finally:
                    pbar.update(1)
            tally.summarise(total_spectra)
            if n_unplaced:
                logger.warning(
                    "%d point(s) carry a mobility value that is not a finite "
                    "number; the summed table keeps them, the mass-mobility "
                    "heatmap and the mobility grid cannot place them",
                    n_unplaced,
                )

    def read(self) -> Dict[str, Any]:
        """Read the entire imzML file and return a structured data dictionary.

        Returns:
            Dict containing:
                - mzs: NDArray[np.float64] - common m/z values array
                - intensities: NDArray[np.float64] - array of intensity arrays
                - coordinates: List[Tuple[int, int, int]] - list of (x,y,z)
                  coordinates
                - width: int - number of pixels in x dimension
                - height: int - number of pixels in y dimension
                - depth: int - number of pixels in z dimension

        Raises:
            ValueError: If parser is not initialized and no filepath is
                available
        """
        self._ensure_parser_initialized()

        # Get common mass axis
        mzs = self.get_common_mass_axis()

        # Get dimensions
        width, height, depth = self.get_essential_metadata().dimensions

        # Collect all spectra
        coordinates: List[Tuple[int, int, int]] = []
        intensities: List[NDArray[np.float64]] = []

        # Iterate through all spectra
        for coords, spectrum_mzs, spectrum_intensities in self.iter_spectra():
            coordinates.append(coords)

            # Convert sparse representation to full array
            full_spectrum = np.zeros(len(mzs), dtype=np.float64)

            # Find indices in the common mass axis using searchsorted
            indices = np.searchsorted(mzs, spectrum_mzs)

            # Ensure indices are within bounds
            valid_indices = indices < len(mzs)
            indices = indices[valid_indices]
            valid_intensities = spectrum_intensities[valid_indices]

            # Fill spectrum array
            full_spectrum[indices] = valid_intensities
            intensities.append(full_spectrum)

        return {
            "mzs": mzs,
            "intensities": np.array(intensities, dtype=np.float64),
            "coordinates": coordinates,
            "width": width,
            "height": height,
            "depth": depth,
        }

    def close(self) -> None:
        """Close all open file handles."""
        if hasattr(self, "ibd_file") and self.ibd_file is not None:
            self.ibd_file.close()
            self.ibd_file = None

        if hasattr(self, "parser") and self.parser is not None:
            handle = getattr(self.parser, "m", None)
            if isinstance(handle, io.IOBase):
                handle.close()
            self.parser = None

    @property
    def n_spectra(self) -> int:
        """Return the number of spectra that are converted.

        Every spectrum in the file, but the MSn spectra left out beside MS1
        (D73).
        """
        self._ensure_parser_initialized()
        return len(_kept_indices(self.parser))

    def get_total_peak_count(self) -> int:
        """Get total number of peaks across all spectra.

        The imzML header already declares every spectrum's array length
        (``IMS:1000103``, held in ``parser.mzLengths``), so this is a sum
        over an in-memory list. It used to read and decode every binary
        array in the file to count values whose count was already known.
        An MSn spectrum left out beside MS1 (D73) is not counted.

        Returns:
            Total number of peaks across the spectra that are converted
        """
        self._ensure_parser_initialized()
        parser = cast(ImzMLParser, self.parser)

        n = len(parser.mzLengths)
        lengths = np.fromiter(parser.mzLengths, dtype=np.int64, count=n)
        left_out = imzml_left_out(parser)
        if left_out is not None and left_out.size == n:
            lengths = lengths[~left_out]
        total_peaks = int(np.sum(lengths))
        logger.info(f"Total peak count: {total_peaks:,}")
        return total_peaks

    @property
    def mass_range(self) -> Tuple[float, float]:
        """Return the mass range (min_mz, max_mz) of the dataset.

        Returns:
            Tuple of (min_mz, max_mz) values
        """
        # Get mass range from essential metadata
        essential_metadata = self.get_essential_metadata()
        return essential_metadata.mass_range

"""zlib-compressed binary arrays in imzML, read one array at a time (D96).

imzML lets a writer compress each binary array with zlib (``MS:1000574``).
TIMSCONVERT does so by default. pyimzml 1.5.5 has no decompression path: it
reads ``IMS:1000103 x itemsize`` bytes at the offset and decodes them as
numbers, which for a compressed array are deflate bytes and the wrong count.
So Thyra decodes these arrays itself, here, one array per read, so a
conversion still streams.

What a compressed array occupies in the ``.ibd`` is its encoded length,
``IMS:1000104``, not its count times its width. pyimzml keeps the count and
drops the encoded length, so the per-spectrum hook in
:mod:`thyra.readers.imzml._pyimzml_compat` records it during pyimzml's one
pass over the spectra (:func:`record_encoded_lengths`), for compressed arrays
only. An uncompressed file records nothing and is read as before.

Every other compression (MS-Numpress, truncation, zstd and the rest) is
refused by name: decoding those bytes as numbers gives values of the right
count and the wrong size, without an error.
"""

import sys
import zlib
from array import array
from typing import Any, Dict, FrozenSet, Optional

import numpy as np
from numpy.typing import NDArray

from ..errors import ConversionRefused

ZLIB_ACCESSION = "MS:1000574"
ZLIB_NAME = "zlib compression"
NO_COMPRESSION_ACCESSION = "MS:1000576"
NO_COMPRESSION_NAME = "no compression"
ENCODED_LENGTH_ACCESSION = "IMS:1000104"
ARRAY_LENGTH_ACCESSION = "IMS:1000103"

#: The parser attribute that holds, per compressed array kind (``"m/z"``,
#: ``"intensity"``), one encoded length per spectrum, -1 where the spectrum
#: states none. Absent when neither array is compressed.
ENCODED_LENGTHS_ATTRIBUTE = "thyra_zlib_encoded_lengths"

#: The parser attribute that holds ``{param group id: array kind}`` for the
#: zlib-compressed m/z and intensity groups, worked out at the first spectrum.
_COMPRESSED_GROUPS_ATTRIBUTE = "thyra_zlib_groups"


def _term_name(accession: Any) -> Optional[str]:
    """The ontology name of an accession, as pyimzml names it."""
    from pyimzml.ontology.ontology import convert_term_name

    name = convert_term_name(accession)
    return name if isinstance(name, str) else None


def compression_terms(group: Any) -> FrozenSet[str]:
    """Every compression term a param group declares, by name.

    Read off the group's own cvParams and, for a parsed pyimzml group, off
    the cvParams it takes from groups it references. A compression term is
    any controlled-vocabulary term named "... compression": ``no
    compression``, ``zlib compression`` and every other kind the
    vocabularies list. Names come from the accession where pyimzml knows
    it. A userParam is not a term, whatever its name, and is not read.

    Args:
        group: A pyimzml param group, or anything with ``cv_params``.

    Returns:
        The names; empty when the group says nothing about compression.
    """
    names = set()
    for param in getattr(group, "cv_params", None) or []:
        if len(param) < 2:
            continue
        name = param[0] if isinstance(param[0], str) else _term_name(param[1])
        if param[1] == ZLIB_ACCESSION:
            name = ZLIB_NAME
        elif param[1] == NO_COMPRESSION_ACCESSION:
            name = NO_COMPRESSION_NAME
        if isinstance(name, str) and name.endswith("compression"):
            names.add(name)
    # param_by_accession holds cvParams only, the group's own and those of
    # the groups it references; param_by_name would add userParams too.
    by_accession = getattr(group, "param_by_accession", None)
    if isinstance(by_accession, dict):
        for accession in by_accession:
            name = _term_name(accession)
            if name is not None and name.endswith("compression"):
                names.add(name)
    return frozenset(names)


def is_zlib(group: Any, label: str) -> bool:
    """Whether a binary array's param group declares zlib compression.

    Args:
        group: The param group the array references.
        label: ``"m/z"``, ``"intensity"`` or ``"ion mobility"``, for the
            message.

    Returns:
        True for zlib, False for no compression or none stated.

    Raises:
        ConversionRefused: If the group declares any other compression, or
            more than one.
    """
    stated = compression_terms(group)
    compressed = stated - {NO_COMPRESSION_NAME}
    if not compressed:
        return False
    if stated == {ZLIB_NAME}:
        return True
    raise ConversionRefused(unsupported_compression(label, stated))


def unsupported_compression(label: str, stated: FrozenSet[str]) -> str:
    """The refusal for a compression Thyra does not decode.

    Args:
        label: The array, as it reads mid-sentence.
        stated: The compression terms the array declares.

    Returns:
        One message, the same for every array.
    """
    return (
        f"imzML declares {' and '.join(sorted(stated))} on its {label} array. "
        f"Thyra reads arrays stored with no compression ({NO_COMPRESSION_ACCESSION}) "
        f"or with zlib compression ({ZLIB_ACCESSION}) only; read as numbers, "
        f"these bytes would give wrong values without an error. Export the "
        f"file again with no compression or with zlib compression."
    )


def zlib_group_kinds(parser: Any) -> Dict[Any, str]:
    """The zlib-compressed m/z and intensity groups, ``{group id: kind}``.

    Worked out once per parser. A group whose compression cannot be read is
    left out here: the reader's own check refuses it with the array named.

    Args:
        parser: A pyimzml parser whose metadata is parsed.

    Returns:
        The compressed groups; empty when neither array is compressed.
    """
    own = parser.__dict__
    kinds = own.get(_COMPRESSED_GROUPS_ATTRIBUTE)
    if kinds is not None:
        return dict(kinds)
    kinds = {}
    metadata = getattr(parser, "metadata", None)
    groups = getattr(metadata, "referenceable_param_groups", None)
    if isinstance(groups, dict):
        for kind, group_id in (
            ("m/z", getattr(parser, "mzGroupId", None)),
            ("intensity", getattr(parser, "intGroupId", None)),
        ):
            group = groups.get(group_id)
            if group is None:
                continue
            try:
                if is_zlib(group, kind):
                    kinds[group_id] = kind
            except ConversionRefused:
                continue
    own[_COMPRESSED_GROUPS_ATTRIBUTE] = kinds
    return dict(kinds)


def record_encoded_lengths(parser: Any, elem: Any, prefix: str) -> None:
    """Record one spectrum's encoded lengths, for its compressed arrays only.

    Called by the per-spectrum hook before pyimzml's own step, once per
    ``<spectrum>``. The array is found the way pyimzml finds it: the last
    ``<binaryDataArray>`` that references the group. A file with no
    compressed m/z or intensity array costs one dictionary lookup here.

    Args:
        parser: The pyimzml parser being built.
        elem: The ``<spectrum>`` element.
        prefix: pyimzml's namespace prefix for tags.
    """
    kinds = zlib_group_kinds(parser)
    if not kinds:
        return
    own = parser.__dict__
    lengths = own.get(ENCODED_LENGTHS_ATTRIBUTE)
    if lengths is None:
        lengths = own[ENCODED_LENGTHS_ATTRIBUTE] = {
            kind: array("q") for kind in kinds.values()
        }
    found: Dict[str, int] = {}
    array_list = elem.find(prefix + "binaryDataArrayList")
    for node in array_list if array_list is not None else ():
        ref = node.find(prefix + "referenceableParamGroupRef")
        kind = kinds.get(ref.get("ref")) if ref is not None else None
        if kind is None:
            continue
        found[kind] = -1
        for param in node.iter(prefix + "cvParam"):
            if param.get("accession") == ENCODED_LENGTH_ACCESSION:
                try:
                    found[kind] = int(param.get("value"))
                except (TypeError, ValueError):
                    pass
                break
    for kind, values in lengths.items():
        values.append(found.get(kind, -1))


def encoded_lengths(parser: Any, kind: str) -> Optional[NDArray[np.int64]]:
    """The recorded encoded lengths of one compressed array kind, or None.

    Args:
        parser: A pyimzml parser built with the per-spectrum hook.
        kind: ``"m/z"`` or ``"intensity"``.

    Returns:
        One encoded length per spectrum, -1 where none is stated; None when
        that array is not compressed.
    """
    if not hasattr(parser, "__dict__"):
        return None
    if kind not in zlib_group_kinds(parser).values():
        return None
    n_spectra = len(getattr(parser, "mzOffsets", None) or ())
    recorded = parser.__dict__.get(ENCODED_LENGTHS_ATTRIBUTE) or {}
    values = recorded.get(kind)
    if values is None or len(values) != n_spectra:
        # A parser built without the hook recorded nothing to read the
        # lengths from: every spectrum reads as stating none.
        return np.full(n_spectra, -1, dtype=np.int64)
    return np.frombuffer(values, dtype=np.int64)


def decode_zlib_array(
    handle: Any,
    offset: int,
    count: int,
    dtype: Any,
    encoded_length: int,
    where: str,
) -> NDArray[Any]:
    """Read and inflate one zlib-compressed binary array.

    The stream must hold exactly ``count`` values at ``dtype``'s width, end
    inside its encoded length and use all of it. Inflating stops one byte
    past the expected size, so a damaged length cannot make it allocate
    more than one array.

    Args:
        handle: The open ``.ibd``.
        offset: The array's first byte.
        count: The number of values it declares (``IMS:1000103``).
        dtype: The width and type of each value.
        encoded_length: The bytes it occupies (``IMS:1000104``).
        where: The array, for the message, e.g. "spectrum 12's m/z array".

    Returns:
        The values, as the file stores them.

    Raises:
        ConversionRefused: If the bytes are not one zlib stream of exactly
            ``count`` values.
    """
    dtype = np.dtype(dtype)
    if count <= 0:
        return np.array([], dtype=dtype)
    if encoded_length < 0:
        # Never handed to read(), where -1 means the rest of the .ibd.
        raise ConversionRefused(
            f"imzML {where} is zlib-compressed and states no encoded length "
            f"({ENCODED_LENGTH_ACCESSION}), so the bytes it occupies are not "
            f"known."
        )
    expected = count * dtype.itemsize
    if expected >= sys.maxsize:
        raise ConversionRefused(
            f"imzML {where} declares {count:,} values, more than any array "
            f"can hold. The array's count ({ARRAY_LENGTH_ACCESSION}) is wrong."
        )
    handle.seek(offset)
    raw = handle.read(encoded_length)
    if len(raw) != encoded_length:
        raise ConversionRefused(
            f"imzML {where}: the .ibd ends after {len(raw):,} of its "
            f"{encoded_length:,} compressed bytes. The .ibd is truncated."
        )
    inflater = zlib.decompressobj()
    try:
        data = inflater.decompress(raw, expected + 1)
    except zlib.error as e:
        raise ConversionRefused(
            f"imzML {where} is not a readable zlib stream ({e}). The .ibd is "
            f"damaged, or the array's offset or encoded length "
            f"({ENCODED_LENGTH_ACCESSION}) is wrong."
        ) from e
    problem = None
    if len(data) > expected:
        problem = f"holds more than the {count:,} values it declares"
    elif not inflater.eof:
        problem = (
            f"breaks off after {len(data):,} of {expected:,} bytes; the "
            f"stream is cut short"
        )
    elif len(data) != expected:
        problem = (
            f"holds {len(data):,} bytes, but its {count:,} values at "
            f"{dtype.itemsize} bytes each need {expected:,}"
        )
    elif inflater.unused_data:
        problem = (
            f"ends {len(inflater.unused_data):,} bytes before its encoded "
            f"length ({ENCODED_LENGTH_ACCESSION}) says"
        )
    if problem is not None:
        raise ConversionRefused(
            f"imzML {where} is zlib-compressed and {problem}. The .ibd is "
            f"damaged, or the array's declared lengths are wrong."
        )
    return np.frombuffer(data, dtype=dtype)

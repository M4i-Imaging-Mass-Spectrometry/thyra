# thyra/metadata/extractors/imzml_extractor.py
import gc
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from numpy.typing import NDArray
from pyimzml.ImzMLParser import ImzMLParser

from ...core.base_extractor import MetadataExtractor
from ...errors import ConversionRefused
from ...utils.imzml_coordinate_base import (
    Z_STATES_ATTRIBUTE,
    coordinate_bases,
    recorded_offsets,
)
from ...utils.imzml_spectrum_terms import (
    CONFIGURATION_CODES_ATTRIBUTE,
    REPRESENTATIONS_ATTRIBUTE,
    configuration_references,
    stated_representations,
)
from ...utils.ms_levels import imzml_left_out
from ...utils.pyimzml_direct import read_spectrum, read_spectrum_mzs_only
from ..constants import (
    MIXED_POLARITY,
    POLARITY_OF_ACCESSION,
    BinaryDataType,
    ImzMLAccessions,
    SpectrumType,
    StatedSpectrumType,
    agreed_polarity,
    normalize_spectrum_type,
    spectrum_type_from_statements,
)
from ..ontology.cache import ONTOLOGY
from ..types import ComprehensiveMetadata, EssentialMetadata

logger = logging.getLogger(__name__)

# Micrometres per declared pixel-size unit, keyed by unitAccession. Everything
# downstream of the extractor -- ``EssentialMetadata.pixel_size``,
# ``obs/spatial_*`` -- is micrometres, so a unit outside this table is refused
# rather than passed through as a silent scale error.
UM_PER_UNIT = {
    "UO:0000016": 1000.0,  # millimeter
    "UO:0000017": 1.0,  # micrometer
    "UO:0000018": 0.001,  # nanometer
}

# The name IMS:1000046 carried until imagingMS.obo commit 421481e of
# 2017-09-07. Under that name the value is the AREA of a pixel, and
# IMS:1000047 is "image shape", which is not a size at all. Files written
# under the old vocabulary are still published.
OLD_PIXEL_SIZE_NAME = "pixel size"


def has_old_pixel_size_name(name: object) -> bool:
    """Whether IMS:1000046 is spelled as it was when it gave an area."""
    return isinstance(name, str) and name.strip().lower() == OLD_PIXEL_SIZE_NAME


# Analyzer-component terms, in preference order. The first one found under a
# <componentList><analyzer> is surfaced as ``instrument_info["analyzer"]``, so
# on a hybrid that declares several analyzers the highest-resolution stage --
# the one that defines the mass axis of the stored spectra -- wins.
_ANALYZER_ACCESSIONS = (
    "MS:1000079",  # fourier transform ion cyclotron resonance mass spectrometer
    "MS:1000484",  # orbitrap
    "MS:1000084",  # time-of-flight
    "MS:1000264",  # ion trap
)

# The subset of analyzers whose axis-spacing law the resampling detector chain
# distinguishes. Values are the exact ``instrument_type`` strings
# ``FTICRDetector`` and ``OrbitrapDetector`` match on -- change both together.
# TOF is deliberately absent: an imzML declaring a TOF analyzer says nothing
# about which vendor grid the spectra arrived on, and stamping a TOF type here
# could arm detectors whose source-grid claims only hold for their own reader.
_ANALYZER_FAMILIES = {
    "MS:1000079": "FT-ICR",
    "MS:1000484": "Orbitrap",
}

# Instrument-model terms that imply an analyzer family when no analyzer
# component is declared. The local ontology tables are flat -- no is-a links --
# so family membership is enumerated rather than walked.
_FTICR_MODEL_ACCESSIONS = frozenset(
    {
        "MS:1000141",  # apex IV
        "MS:1000142",  # apex Q
        "MS:1000448",  # LTQ FT
        "MS:1000557",  # LTQ FT Ultra
        "MS:1000695",  # apex ultra
        "MS:1001548",  # Bruker Daltonics solarix series
        "MS:1001549",  # solariX
        "MS:1001556",  # Bruker Daltonics apex series
    }
)

_ORBITRAP_MODEL_ACCESSIONS = frozenset(
    {
        "MS:1000449",  # LTQ Orbitrap
        "MS:1000555",  # LTQ Orbitrap Discovery
        "MS:1000556",  # LTQ Orbitrap XL
        "MS:1000639",  # LTQ Orbitrap XL ETD
        "MS:1000643",  # MALDI LTQ Orbitrap
        "MS:1000649",  # Exactive
        "MS:1001742",  # LTQ Orbitrap Velos
        "MS:1001910",  # LTQ Orbitrap Elite
        "MS:1001911",  # Q Exactive
        "MS:1002416",  # Orbitrap Fusion
        "MS:1002417",  # Orbitrap Fusion ETD
        "MS:1002523",  # Q Exactive HF
        "MS:1002526",  # Exactive Plus
        "MS:1002634",  # Q Exactive Plus
        "MS:1002732",  # Orbitrap Fusion Lumos
        "MS:1002835",  # LTQ Orbitrap Classic
        "MS:1002877",  # Q Exactive HF-X
        "MS:1003028",  # Orbitrap Exploris 480
        "MS:1003029",  # Orbitrap Eclipse
        "MS:1003094",  # Orbitrap Exploris 240
        "MS:1003095",  # Orbitrap Exploris 120
        "MS:1003096",  # LTQ Orbitrap Velos Pro
        "MS:1003112",  # Orbitrap ID-X
    }
)

# timsTOF models carry no family here on purpose: the timsTOF decision is
# ``DataCharacteristics.is_timstof``, a substring match on the surfaced model
# name -- the same single path the native .d route goes through. Stamping an
# ``instrument_type`` as well would create a second, divergable path.
_TIMSTOF_MODEL_ACCESSIONS = frozenset(
    {
        "MS:1003005",  # timsTOF Pro
        "MS:1003123",  # Bruker Daltonics timsTOF series
        "MS:1003124",  # timsTOF fleX
        "MS:1003229",  # timsTOF
        "MS:1003230",  # timsTOF Pro 2
        "MS:1003231",  # timsTOF SCP
    }
)

_MODEL_FAMILIES: Dict[str, Optional[str]] = {
    **{acc: "FT-ICR" for acc in _FTICR_MODEL_ACCESSIONS},
    **{acc: "Orbitrap" for acc in _ORBITRAP_MODEL_ACCESSIONS},
    **{acc: None for acc in _TIMSTOF_MODEL_ACCESSIONS},
}

# Last-resort family match, applied to model text the file provides itself:
# the free-text value of MS:1000031 "instrument model", or the name of a model
# term newer than the shipped ontology tables. Tokens are vendor product names
# unambiguous enough that a substring hit identifies the family ("scimaX MRMS",
# "Orbitrap Astral", "solariX XR" all resolve correctly); generic words like
# "ft" or "tof" are deliberately not in the list.
_FAMILY_NAME_TOKENS = (
    ("solarix", "FT-ICR"),
    ("scimax", "FT-ICR"),
    ("mrms", "FT-ICR"),
    ("ft-icr", "FT-ICR"),
    ("fticr", "FT-ICR"),
    ("orbitrap", "Orbitrap"),
    ("exactive", "Orbitrap"),
    ("exploris", "Orbitrap"),
)


def _family_from_model_text(text: str) -> Optional[str]:
    """Resolve an analyzer family from free-form instrument-model text."""
    lowered = text.lower()
    for token, family in _FAMILY_NAME_TOKENS:
        if token in lowered:
            return family
    return None


def instrument_info_from_configurations(configs: List[Any]) -> Dict[str, Any]:
    """Instrument model, serial number, analyzer and family of a run.

    ``configs`` are the instrument configurations the converted spectra
    use, shaped as pyimzml parses them: each has ``param_by_accession``
    and ``param_by_name`` dicts, a valueless term reads as ``True``, and
    ``components`` lists objects with a ``type`` and their own
    ``param_by_accession``. The imzML extractor passes pyimzml's own; the
    mzPeak extractor builds the same shape from the archive's JSON.

    Each configuration is resolved on its own. A fact the configurations
    state differently is left unset, with a warning: no one of them
    describes every spectrum (D81).

    Returns:
        ``instrument_model``, ``instrument_serial_number``, ``analyzer`` and
        ``instrument_type``, each only when the configurations state it.
    """
    info: Dict[str, Any] = {}
    found = [_one_configuration_info(config) for config in configs]
    for key in (
        "instrument_model",
        "instrument_serial_number",
        "analyzer",
        "instrument_type",
    ):
        values = {entry[key] for entry in found if key in entry}
        if len(values) == 1:
            value = next(iter(values))
            if value is not None:
                info[key] = value
        elif values:
            logger.warning(
                "The instrument configurations the spectra use state "
                "different %s (%s); none is recorded.",
                key.replace("_", " "),
                ", ".join(
                    (
                        "no family the axis chain tells apart"
                        if value is None
                        else repr(value)
                    )
                    for value in sorted(values, key=str)
                ),
            )
    return info


def _one_configuration_info(config: Any) -> Dict[str, Any]:
    """Model, serial number, analyzer and family one configuration states."""
    configs = [config]
    info: Dict[str, Any] = {}

    model = _instrument_model(configs)
    if model:
        info["instrument_model"] = model

    serial = _serial_text(_config_param(configs, "MS:1000529"))
    if serial is not None:
        info["instrument_serial_number"] = serial

    analyzer_accession = _analyzer_accession(configs)
    if analyzer_accession is not None:
        info["analyzer"] = ONTOLOGY.terms[analyzer_accession][0]

    # A configuration that states a model or an analyzer states its family
    # even when it is none of those the axis chain tells apart (a TOF), so
    # it outvotes another configuration's Orbitrap.
    if model or analyzer_accession is not None:
        info["instrument_type"] = _analyzer_family(configs, analyzer_accession, model)

    return info


def _serial_text(value: Any) -> Optional[str]:
    """A serial number as text: a string, or a number written as one.

    An archive may state the serial as a JSON number. A valueless term
    reads as ``True`` and states no serial.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


#: IMS:1001211 "solvent": the solvent a DESI or nano-DESI source sprays.
SOLVENT_ACCESSION = "IMS:1001211"


def solvent_from_configurations(configs: List[Any]) -> Optional[str]:
    """The solvent the used configurations state, on themselves or a component.

    ``None`` when none states one, or when they state different ones.
    """
    values = set()
    for config in configs:
        for group in [config, *(getattr(config, "components", None) or [])]:
            params = getattr(group, "param_by_accession", None)
            if not isinstance(params, dict):
                continue
            value = params.get(SOLVENT_ACCESSION)
            if isinstance(value, str) and value.strip():
                values.add(value.strip())
    if len(values) > 1:
        logger.warning(
            "The instrument configurations the spectra use state different "
            "solvents (%s); none is recorded.",
            ", ".join(repr(value) for value in sorted(values)),
        )
        return None
    return next(iter(values), None)


def _config_param(configs: List[Any], accession: str) -> Any:
    """The first value any configuration declares for ``accession``."""
    for config in configs:
        params = getattr(config, "param_by_accession", None)
        if isinstance(params, dict) and accession in params:
            return params[accession]
    return None


def _instrument_model(configs: List[Any]) -> Optional[str]:
    """The declared instrument model, from the shape the exporter chose.

    Vendors write the model two ways: generic ``MS:1000031 instrument
    model`` carrying the name as free text, or the model's own child term
    as a valueless flag (``MS:1001549 solariX``, ``MS:1003124 timsTOF
    fleX``).  The explicit value wins; a known model accession resolves
    through the shipped ontology table; and a term newer than the table is
    still usable when its *name* identifies a family.
    """
    value = _config_param(configs, "MS:1000031")
    if isinstance(value, str) and value.strip():
        return value.strip()

    for config in configs:
        params = getattr(config, "param_by_accession", None)
        if not isinstance(params, dict):
            continue
        for accession in params:
            if accession in _MODEL_FAMILIES:
                return ONTOLOGY.terms[accession][0]

    for config in configs:
        params = getattr(config, "param_by_name", None)
        if not isinstance(params, dict):
            continue
        for name, value in params.items():
            if (
                isinstance(name, str)
                and value is True
                and _family_from_model_text(name) is not None
            ):
                return name

    return None


def _analyzer_accession(configs: List[Any]) -> Optional[str]:
    """The highest-priority analyzer term declared on any componentList."""
    declared: set = set()
    for config in configs:
        for component in getattr(config, "components", None) or []:
            if getattr(component, "type", None) != "analyzer":
                continue
            params = getattr(component, "param_by_accession", None)
            if isinstance(params, dict):
                declared.update(params)

    for accession in _ANALYZER_ACCESSIONS:
        if accession in declared:
            return accession
    return None


def _analyzer_family(
    configs: List[Any],
    analyzer_accession: Optional[str],
    model: Optional[str],
) -> Optional[str]:
    """Resolve the axis family, preferring the analyzer declaration.

    The analyzer cvParam states the physics outright, so it outranks the
    model term, which outranks a substring match on free-form model text.
    A file that declares none of the three resolves to ``None``.
    """
    if analyzer_accession in _ANALYZER_FAMILIES:
        return _ANALYZER_FAMILIES[analyzer_accession]
    if analyzer_accession is not None:
        # A recognised analyzer outside the family table (TOF, ion trap)
        # is a real declaration; do not second-guess it from the model.
        return None

    for config in configs:
        params = getattr(config, "param_by_accession", None)
        if not isinstance(params, dict):
            continue
        for accession in params:
            family = _MODEL_FAMILIES.get(accession)
            if family is not None:
                return family

    if model is not None:
        return _family_from_model_text(model)
    return None


def _finite_extent(mzs: NDArray[np.float64]) -> Optional[Tuple[float, float]]:
    """The smallest and largest finite m/z, ``None`` when none is finite.

    A NaN or an infinite m/z is not a position on any axis (D55). Taken into
    the extrema, an infinity made the source range infinite and the default
    axis an infinite bin count, and a NaN made the spectrum's own extrema NaN,
    which the running minimum then skipped along with its finite peaks.
    """
    low, high = float(np.min(mzs)), float(np.max(mzs))
    if np.isfinite(low) and np.isfinite(high):
        # Every ordinary spectrum: a NaN or an infinity shows in the extrema,
        # so no mask is allocated per spectrum of the scan.
        return low, high
    finite = mzs[np.isfinite(mzs)]
    if finite.size == 0:
        return None
    return float(np.min(finite)), float(np.max(finite))


class ImzMLMetadataExtractor(MetadataExtractor):
    """ImzML-specific metadata extractor with optimized two-phase extraction."""

    def __init__(
        self,
        parser: ImzMLParser,
        imzml_path: Path,
        spectrum_type: Optional[str] = None,
    ):
        """Initialize ImzML metadata extractor.

        Args:
            parser: Initialized ImzML parser
            imzml_path: Path to the ImzML file
            spectrum_type: Optional override for the spectrum representation,
                ``"profile"`` or ``"centroid"`` (SCiLS Lab spells this
                ``--rep_type``). When given, it wins over anything the file
                says. ``None`` -- the default -- leaves detection alone.

        Raises:
            ValueError: If ``spectrum_type`` is not a recognised
                representation.
        """
        super().__init__(parser)
        self.parser = parser
        self.imzml_path = imzml_path
        # Normalised at construction so a typo fails here rather than silently
        # falling through to auto-detection during extraction.
        self.spectrum_type_override = normalize_spectrum_type(spectrum_type)
        # See _coordinate_bases(): one memoised pass gives all three.
        self._coordinate_bases_value: Optional[Tuple[int, int, int]] = None
        # True when _detect_centroid_spectrum had to guess; see
        # _guess_spectrum_type_from_storage_mode().
        self._spectrum_type_guessed = False

    def _extract_essential_impl(self) -> EssentialMetadata:
        """Extract essential metadata optimized for speed."""
        # Single coordinate scan for efficiency
        coords = np.array(self.parser.coordinates)

        if len(coords) == 0:
            raise ValueError("No coordinates found in ImzML file")

        dimensions = self._calculate_dimensions(coords)
        coordinate_bounds = self._calculate_bounds(coords)
        mass_range, total_peaks = self._get_mass_range_complete()
        pixel_size = self._extract_pixel_size_fast()
        # The spectra that are converted: MSn spectra left out beside MS1
        # are not counted (D73). Every pixel keeps one, so the dimensions,
        # bounds and offsets here are those of every spectrum.
        n_spectra = len(self._kept_indices())

        # Check for centroid spectrum
        spectrum_type = self._detect_centroid_spectrum()

        return EssentialMetadata(
            dimensions=dimensions,
            coordinate_bounds=coordinate_bounds,
            mass_range=mass_range,
            pixel_size=pixel_size,
            n_spectra=n_spectra,
            total_peaks=total_peaks,
            source_path=str(self.imzml_path),
            # The file's own coordinate of index 0 on each axis, so the
            # store can say where its origin came from: the converter
            # writes it to coordinate_systems.global.coordinate_offsets_px.
            # (1, 1, 1) for an ordinary 1-based file, (0, 0, ...) for a
            # 0-based one -- see _coordinate_bases() (issue #244). z is 0
            # when the file states none (D30), judged over every spectrum
            # from what the parser hook recorded (D63).
            coordinate_offsets=recorded_offsets(
                self._coordinate_bases(coords),
                coords[:, 2],
                self.imzml_path,
                z_states=self._z_states(),
            ),
            spectrum_type=spectrum_type,
            spectrum_type_guessed=self._spectrum_type_guessed,
        )

    def _kept_indices(self) -> Sequence[int]:
        """The list positions of the spectra that are converted.

        Every spectrum but the MSn spectra the per-pixel rule leaves out
        (D73), as the reader reads them.
        """
        left_out = imzml_left_out(self.parser)
        if left_out is None:
            return range(len(self.parser.coordinates))
        return [int(i) for i in np.flatnonzero(~left_out)]

    def _z_states(self) -> Optional[bytearray]:
        """Each spectrum's z as the parser hook recorded it, or ``None``.

        ``None`` for a parser built without the hook; the offsets then
        fall back to :func:`~thyra.utils.imzml_coordinate_base.states_z`.
        """
        states = getattr(self.parser, "__dict__", {}).get(Z_STATES_ATTRIBUTE)
        return states if isinstance(states, bytearray) else None

    def _extract_comprehensive_impl(self) -> ComprehensiveMetadata:
        """Extract comprehensive metadata with full XML parsing."""
        essential = self.get_essential()

        return ComprehensiveMetadata(
            essential=essential,
            format_specific=self._extract_imzml_specific(),
            acquisition_params=self._extract_acquisition_params(),
            instrument_info=self._extract_instrument_info(),
            raw_metadata=self._extract_raw_metadata(),
        )

    def _calculate_dimensions(self, coords: NDArray[np.int_]) -> Tuple[int, int, int]:
        """Calculate dataset dimensions from coordinates.

        Every axis is sized from the maximum *above its own base* (see
        :meth:`_coordinate_bases`), never from the maximum alone. Assuming
        1 for x and y under-counted a 0-based file by one row and one
        column, and the spectra that fell off the resulting grid were
        dropped with a warning naming a grid the file never declared
        (issue #244); assuming it for z under-counted a 0-based two-plane
        file as ``n_z = 1``.
        """
        if len(coords) == 0:
            return (0, 0, 0)

        max_coords = np.max(coords, axis=0)
        x_base, y_base, z_base = self._coordinate_bases(coords)
        return (
            int(max_coords[0]) - x_base + 1,
            int(max_coords[1]) - y_base + 1,
            int(max_coords[2]) - z_base + 1,
        )

    def _calculate_bounds(
        self, coords: NDArray[np.int_]
    ) -> Tuple[float, float, float, float]:
        """Calculate coordinate bounds (min_x, max_x, min_y, max_y).

        The file's **own** coordinates, not the 0-based indices the reader
        yields: a 1-based file reports ``1..n`` where :meth:`_calculate_dimensions`
        counts ``n``. Left that way deliberately when #244 rebased
        everything else -- nothing places a pixel from this field, and
        normalising it would move the stored metadata of every imzML that
        converts correctly today for no gain. The file's coordinate of index
        0 on each axis is reported separately, as
        ``EssentialMetadata.coordinate_offsets``: on x and y that is what was
        subtracted, and on z too unless the file states no z (D30).
        """
        if len(coords) == 0:
            return (0.0, 0.0, 0.0, 0.0)

        x_coords = coords[:, 0].astype(float)
        y_coords = coords[:, 1].astype(float)

        return (
            float(np.min(x_coords)),
            float(np.max(x_coords)),
            float(np.min(y_coords)),
            float(np.max(y_coords)),
        )

    def _is_continuous_mode(self) -> bool:
        """Check if the ImzML file is in continuous mode.

        Continuous mode means all spectra share the same m/z axis.
        Detection checks file_description.param_by_name for "continuous" key.

        Returns:
            True if continuous mode, False otherwise (processed mode).
        """
        try:
            if not hasattr(self.parser, "metadata"):
                return False
            if self.parser.metadata is None:
                return False

            file_desc = getattr(self.parser.metadata, "file_description", None)
            if file_desc is None:
                return False

            param_by_name = getattr(file_desc, "param_by_name", None)
            if param_by_name is None or not isinstance(param_by_name, dict):
                return False

            return BinaryDataType.CONTINUOUS in param_by_name
        except Exception:
            return False

    def _shares_one_mz_block(self, kept: Sequence[int]) -> bool:
        """Whether every converted spectrum points at one m/z block of the ``.ibd``.

        The reader's own test (``ImzMLReader._continuous_uniform``): every
        m/z offset and every m/z length of the spectra in ``kept`` equal to
        the first. An MSn spectrum left out beside MS1 (D73) does not count.
        A parser that does not expose them is taken at its declared mode.
        """
        offsets = getattr(self.parser, "mzOffsets", None)
        lengths = getattr(self.parser, "mzLengths", None)
        if offsets is None or lengths is None or len(kept) == 0:
            return True
        index = np.asarray(kept, dtype=np.int64)
        offsets = np.asarray(offsets, dtype=np.int64)[index]
        lengths = np.asarray(lengths, dtype=np.int64)[index]
        return bool(np.all(offsets == offsets[0]) and np.all(lengths == lengths[0]))

    def _get_mass_range_complete(self) -> Tuple[Tuple[float, float], int]:
        """Complete mass range extraction.

        For continuous mode: reads only the first spectrum (all share same m/z axis).
        For processed mode: scans ALL spectra to find complete mass range.

        Also counts total peaks for COO matrix pre-allocation.

        Returns:
            Tuple of ((min_mass, max_mass), total_peaks).

        Raises:
            ValueError: If no spectrum yields a mass range. There is no
                defensible fallback range for a mass spectrometry dataset:
                the invented ``(0.0, 1000.0)`` this used to return reached
                disk as ``uns/essential_metadata/mass_range`` and, with
                resampling on, sized the whole common axis. The same file
                with resampling off was refused loudly, so a flag decided
                whether a dataset with no readable spectra failed or was
                silently described wrongly.
        """
        try:
            # Only the spectra that are converted shape the range (D73).
            kept = self._kept_indices()

            # One m/z block for every spectrum: measured from the offsets, not
            # taken from the declared mode. A file that declares continuous
            # mode but writes a block per spectrum is scanned in full, so a
            # peak outside spectrum 0's block is not dropped (D82).
            if self._is_continuous_mode() and self._shares_one_mz_block(kept):
                return self._get_mass_range_continuous(kept)
            else:
                return self._get_mass_range_processed(kept)

        except ValueError:
            # The two branches above raise this when they find no mass range.
            # Re-wrapping it here would double the message, since both of
            # them already name the file.
            raise
        except Exception as e:
            logger.error(f"Mass range extraction failed: {e}")
            raise ValueError(
                f"Could not determine the mass range of {self.imzml_path}: {e}"
            ) from e

    def _get_mass_range_continuous(
        self,
        kept: Sequence[int],
    ) -> Tuple[Tuple[float, float], int]:
        """Get mass range for continuous mode - read only first spectrum.

        In continuous mode, all spectra share the same m/z axis, so we only
        need to read one spectrum to get the mass range and peak count.

        Args:
            kept: List positions of the spectra that are converted.

        Raises:
            ValueError: If the first converted spectrum (spectrum 0, unless
                an MSn spectrum left out sits there) is empty. In continuous
                mode it is the only spectrum read, so an empty one leaves
                nothing to derive a range from.
        """
        logger.info(
            "Continuous mode detected - reading m/z axis from first spectrum only"
        )

        # Read first spectrum to get shared m/z axis
        first = kept[0]
        mzs, _ = read_spectrum(self.parser, first)
        n_peaks_per_spectrum = len(mzs)

        if n_peaks_per_spectrum == 0:
            raise ValueError(
                f"Could not determine the mass range of {self.imzml_path}: "
                "the file declares continuous mode, so every spectrum shares "
                f"the m/z axis of spectrum {first} -- and spectrum {first} "
                "has no peaks."
            )

        extent = _finite_extent(mzs)
        if extent is None:
            raise ValueError(
                f"Could not determine the mass range of {self.imzml_path}: "
                "the file declares continuous mode, so every spectrum shares "
                f"the m/z axis of spectrum {first} -- and not one of its m/z "
                "is a finite number."
            )
        min_mass, max_mass = extent
        total_peaks = n_peaks_per_spectrum * len(kept)

        logger.info(f"Mass range: {min_mass:.2f} - {max_mass:.2f} m/z")
        logger.info(
            f"Total peaks: {total_peaks:,} ({n_peaks_per_spectrum:,} per spectrum)"
        )
        return ((min_mass, max_mass), total_peaks)

    def _get_mass_range_processed(
        self,
        kept: Sequence[int],
    ) -> Tuple[Tuple[float, float], int]:
        """Get mass range for processed mode - scan all spectra.

        In processed mode, each spectrum can have different m/z values,
        so we must scan all spectra to find the complete mass range. An
        MSn spectrum left out beside MS1 (D73) is not scanned.

        Args:
            kept: List positions of the spectra that are converted.

        Raises:
            ValueError: If not one of the scanned spectra yielded a peak.
        """
        logger.info("Processed mode - scanning ALL spectra for complete mass range...")

        min_mass, max_mass, total_peaks = self._scan_all_spectra(kept)
        n_spectra = len(kept)

        if min_mass == float("inf"):
            if total_peaks > 0:
                raise ValueError(
                    f"Could not determine the mass range of {self.imzml_path}: "
                    f"the {n_spectra:,} spectra scanned hold {total_peaks:,} "
                    "peaks, and not one of their m/z is a finite number."
                )
            raise ValueError(
                f"Could not determine the mass range of {self.imzml_path}: "
                f"none of the {n_spectra:,} spectra scanned yielded a peak. "
                "The .ibd may be truncated or unreadable."
            )

        logger.info(f"Complete mass range: {min_mass:.2f} - {max_mass:.2f} m/z")
        logger.info(f"Total peaks: {total_peaks:,}")
        return ((min_mass, max_mass), total_peaks)

    def _scan_all_spectra(
        self,
        kept: Sequence[int],
    ) -> Tuple[float, float, int]:
        """Scan the converted spectra to find mass range and count peaks.

        Args:
            kept: List positions of the spectra that are converted.

        Returns:
            Tuple of (min_mass, max_mass, total_peaks).
        """
        from tqdm import tqdm

        min_mass = float("inf")
        max_mass = float("-inf")
        total_peaks = 0

        with tqdm(
            total=len(kept),
            desc="Scanning mass range and counting peaks",
            unit="spectrum",
        ) as pbar:
            for idx in kept:
                result = self._process_spectrum_for_range(idx)
                if result is not None:
                    spec_min, spec_max, n_peaks = result
                    min_mass = min(min_mass, spec_min)
                    max_mass = max(max_mass, spec_max)
                    total_peaks += n_peaks

                if idx % 50000 == 0 and idx > 0:
                    gc.collect()

                pbar.update(1)

        return min_mass, max_mass, total_peaks

    def _process_spectrum_for_range(
        self,
        idx: int,
    ) -> Optional[Tuple[float, float, int]]:
        """Process a single spectrum for mass range and peak count.

        Args:
            idx: Spectrum index.

        Returns:
            Tuple of (min_mz, max_mz, n_peaks) or None if failed.
        """
        try:
            # Read and decode the m/z array only. The scan needs the m/z
            # extrema and the peak count; the intensity array -- half the
            # bytes read per spectrum -- was fetched and immediately
            # discarded. Parsers without pyimzml's offset tables fall back
            # to the documented getspectrum.
            mzs = read_spectrum_mzs_only(self.parser, idx)
            n_peaks = len(mzs)

            if n_peaks == 0:
                return None
            # The peaks still count; a spectrum with no finite m/z adds
            # nothing to the range, as an empty one does.
            min_mz, max_mz = _finite_extent(mzs) or (float("inf"), float("-inf"))
            return (min_mz, max_mz, n_peaks)

        except ConversionRefused:
            # A zlib stream that does not inflate to its declared count
            # (D96) is a fault of the file, not a spectrum to skip.
            raise
        except Exception as e:
            logger.debug(f"Failed to read spectrum {idx}: {e}")
            return None

    def _coordinate_bases(self, coords: NDArray[np.int_]) -> Tuple[int, int, int]:
        """The ``(x, y, z)`` values in this file that map onto index 0.

        The same rebasing :meth:`ImzMLReader._coordinate_bases` does, and
        it has to agree with it: the store records this base as
        ``coordinate_systems.global.coordinate_offsets_px`` (on z only when
        the file states z, D30), while the reader's base is what the
        emitted pixel coordinates were actually measured from. A base the
        reader does not share leaves the store declaring an origin its own
        coordinates were never rebased on, and the whole image is offset
        against the source file by the difference. Both call
        :func:`thyra.utils.imzml_coordinate_base.coordinate_bases`, which
        holds the rule and the reasoning -- a 0 folds down on x and y, z
        takes the smallest value present.

        Memoised; the scan is one pass over the coordinate list.

        Args:
            coords: The parser's coordinates, one ``(x, y, z)`` row each.

        Returns:
            ``(x_base, y_base, z_base)``.
        """
        if self._coordinate_bases_value is None:
            self._coordinate_bases_value = coordinate_bases(coords)
        return self._coordinate_bases_value

    def get_mass_range_for_resampling(self) -> Tuple[float, float]:
        """Get accurate mass range required for resampling.

        This performs a complete scan of all spectra to ensure no m/z
        values are missed when building the resampled axis.

        Raises:
            ValueError: If the file yields no mass range at all. Propagated
                deliberately: resampling is precisely the path that used to
                turn the invented ``(0.0, 1000.0)`` into a real axis on disk.
        """
        mass_range, _ = self._get_mass_range_complete()
        return mass_range

    def _extract_pixel_size_fast(self) -> Optional[Tuple[float, float]]:
        """Fast pixel size extraction from imzmldict, converted to micrometres.

        ``imzmldict`` discards ``unitAccession`` -- ``convert_cv_param`` takes
        no unit argument -- so ``pixel size x`` is a bare number in whatever
        unit the vendor declared. Taking that number at face value stored a
        nanometre pixel size as micrometres, 1000x too large, and
        ``convert_msi`` still returned ``True``. The unit survives on the
        ParamGroup path, so it is read from there and the value converted.

        The name the file gave the term survives there too. Under its old
        name the value is an area, so it is not read, see
        :meth:`_is_old_pixel_size`.
        """
        imzmldict = getattr(self.parser, "imzmldict", None)
        if isinstance(imzmldict, dict):
            # Check for pixel size parameters in the parsed dictionary.
            # pyimzml fills it from inside <scanSettingsList> only, so a
            # size stated through a group the block references is taken
            # from the block's terms, where its name and unit are too.
            x_size = imzmldict.get("pixel size x")
            if x_size is None:
                x_size = self._scan_settings_value(ImzMLAccessions.PIXEL_SIZE_X)
            y_size = imzmldict.get("pixel size y")
            if y_size is None:
                y_size = self._scan_settings_value(ImzMLAccessions.PIXEL_SIZE_Y)

            if x_size is not None and self._is_old_pixel_size(
                self._pixel_size_raw_name(), x_size
            ):
                return None

            if x_size is not None and y_size is not None:
                try:
                    x_size, y_size = float(x_size), float(y_size)
                except (ValueError, TypeError):
                    return None  # Defer to comprehensive extraction

                units = self._pixel_size_unit_accessions()
                x_um = self._pixel_size_to_um(
                    x_size, units.get(ImzMLAccessions.PIXEL_SIZE_X)
                )
                y_um = self._pixel_size_to_um(
                    y_size, units.get(ImzMLAccessions.PIXEL_SIZE_Y)
                )
                if x_um is None or y_um is None:
                    return None
                return (x_um, y_um)

        return None  # Defer to comprehensive extraction

    def _scan_settings_value(self, accession: str) -> Any:
        """The parsed value of the first scan-settings term ``accession``."""
        for param in self._scan_settings_cv_params():
            if param[1] == accession:
                return param[2]
        return None

    def _scan_settings_cv_params(self) -> List[Any]:
        """Every cvParam the scan settings state, own terms before referenced.

        pyimzml's ``cv_params`` holds a block's own terms only, while the
        values it reports (``param_by_accession``) also come from the
        parameter groups the block references. A pixel size stated through
        such a group had its value read from the group and its name and unit
        looked for on the block, where they are not: an area or a
        nanometre value was reported as micrometres. This lists the terms
        in the order pyimzml resolves values: blocks in document order, each
        block's own terms first, then its groups, the last-listed group
        first.
        """
        metadata = getattr(self.parser, "metadata", None)
        scan_settings = getattr(metadata, "scan_settings", None)
        if not isinstance(scan_settings, dict):
            return []
        groups = getattr(metadata, "referenceable_param_groups", None)
        groups = groups if isinstance(groups, dict) else {}
        params: List[Any] = []
        for block in scan_settings.values():
            params.extend(getattr(block, "cv_params", []))
            for ref in reversed(getattr(block, "param_group_refs", []) or []):
                group = groups.get(ref)
                if group is not None:
                    params.extend(getattr(group, "cv_params", []))
        return params

    def _pixel_size_unit_accessions(self) -> Dict[str, Optional[str]]:
        """The declared ``unitAccession`` of each pixel-size cvParam.

        ``__readimzmlmeta`` resolves each accession by first match anywhere in
        the document, so the unit is looked up the same way: scan-settings
        blocks in document order, first declaration of each accession wins.
        That keeps the unit paired with the value ``imzmldict`` actually holds
        when a file carries more than one ``<scanSettings>`` block.
        """
        units: Dict[str, Optional[str]] = {}
        wanted = (ImzMLAccessions.PIXEL_SIZE_X, ImzMLAccessions.PIXEL_SIZE_Y)
        for param in self._scan_settings_cv_params():
            # (name, accession, value, raw_name, raw_value, unit_name,
            #  unit_accession)
            accession, unit_accession = param[1], param[6]
            if accession in wanted and accession not in units:
                units[accession] = unit_accession
        return units

    def _pixel_size_raw_name(self) -> Optional[str]:
        """The name the file itself gives IMS:1000046, or ``None``.

        pyimzml renames the term to its current name while parsing, so
        ``name`` always reads "pixel size (x)". ``raw_name`` is what the
        document says. First declaration wins, as for the unit.
        """
        for param in self._scan_settings_cv_params():
            if param[1] == ImzMLAccessions.PIXEL_SIZE_X:
                raw_name = param[3]
                return raw_name if isinstance(raw_name, str) else None
        return None

    def _is_old_pixel_size(self, name: object, value: object) -> bool:
        """Whether IMS:1000046 is written under its name of before 2017.

        Under that name the value is the area of a pixel. Read as a length
        it is wrong by its own square root: 10000 for a 100 um pixel. So it
        is not read, the log says why, and the conversion asks for
        ``--pixel-size``.
        """
        if not has_old_pixel_size_name(name):
            return False
        logger.warning(
            '%s names IMS:1000046 "pixel size", as the vocabulary did before '
            "2017, when the value (%r) was the area of a pixel. It is not "
            "read as a pixel size. Pass --pixel-size.",
            Path(self.imzml_path).name,
            value,
        )
        return True

    def _pixel_size_to_um(
        self, value: float, unit_accession: Optional[str]
    ) -> Optional[float]:
        """Convert a declared pixel size to micrometres, or leave it unread.

        No declared unit keeps the historical reading: the bare number is
        micrometres. Real vendor files (the IONTOF class among them) write
        ``IMS:1000046`` with no ``unitAccession`` at all, so refusing here
        would reject files that were being read correctly.

        A unit outside ``UM_PER_UNIT`` is not guessed at -- a factor for,
        say, centimetre would be the same silent scale error this method
        exists to close -- and the pixel size is left unread, with a warning
        that names the unit. A conversion then asks for ``--pixel-size``,
        and converts at the size given, as the mzPeak route does. It used to
        refuse here, so the file could not be converted even with the flag.

        Returns:
            The size in micrometres, or ``None`` for a unit Thyra cannot
            convert.
        """
        if unit_accession is None:
            return value
        factor = UM_PER_UNIT.get(unit_accession)
        if factor is None:
            logger.warning(
                "%s declares its pixel size in unit %r, which Thyra cannot "
                "convert to micrometres (supported: UO:0000016 millimeter, "
                "UO:0000017 micrometer, UO:0000018 nanometer). The pixel size "
                "is not read. Pass --pixel-size.",
                Path(self.imzml_path).name,
                unit_accession,
            )
            return None
        return value * factor

    def _extract_imzml_specific(self) -> Dict[str, Any]:
        """Extract ImzML format-specific metadata.

        ``file_mode`` goes through :meth:`_is_continuous_mode`, which reads
        ``IMS:1000030``/``IMS:1000031`` off the file description. It used to
        read ``getattr(self.parser, "continuous", False)`` -- an attribute
        ``ImzMLParser`` does not define, so the default always won and every
        store Thyra has ever written says ``"processed"`` regardless of what
        the file declares.
        """
        format_specific: Dict[str, Any] = {
            "imzml_version": "1.1.0",  # Default version
            "file_mode": (
                BinaryDataType.CONTINUOUS
                if self._is_continuous_mode()
                else BinaryDataType.PROCESSED
            ),
            "ibd_file": str(self.imzml_path.with_suffix(".ibd")),
            "uuid": self._extract_uuid(),
            "spectrum_count": self._spectrum_count(),
            "scan_settings": {},
            "ion_mobility": self._extract_ion_mobility(),
        }

        return format_specific

    def _spectrum_count(self) -> int:
        """How many spectra the file holds, counted from the coordinates.

        Separate from its one call site so the metadata-only extractor can
        take the same number off ``<spectrumList count>`` without the
        coordinate list being built at all (issue #360).
        """
        return len(self.parser.coordinates)

    def _extract_ion_mobility(self) -> Dict[str, Any]:
        """Whether the file declares a third, ion mobility, binary array.

        Reported from the referenceableParamGroups alone -- no spectrum is
        read here -- so this says what the file *declares* (the array term,
        its quantity and unit), not whether every pixel shares one axis;
        the reader settles that when it reads.
        """
        from ...core.mobility import classify_mobility_array
        from ...readers.imzml.mobility_array import detect_mobility_array

        spec = detect_mobility_array(getattr(self.parser, "metadata", None))
        if spec is None:
            return {"present": False}
        kind_accession, kind_name = classify_mobility_array(
            spec.array_accession, spec.unit_accession
        )
        report: Dict[str, Any] = {
            "present": True,
            "array_accession": spec.array_accession,
            "array_name": spec.array_name,
        }
        if kind_name is not None:
            report["separation"] = kind_name
            report["separation_accession"] = kind_accession
        if spec.unit_name is not None:
            report["unit"] = spec.unit_name
        if spec.unit_accession is not None:
            report["unit_accession"] = spec.unit_accession
        return report

    def _extract_uuid(self) -> Optional[str]:
        """Read the ``IMS:1000080`` binary-file UUID from the file description.

        Keyed by name rather than by position. The previous form was
        ``cv_params[0][2]`` -- the value of whichever cvParam the vendor
        happened to write first -- which on a real IONTOF file is
        ``MS:1000128 profile spectrum`` and so stored the boolean ``True``
        as the dataset's UUID. SCiLS puts the UUID first, so the same
        expression was correct there by luck.

        Vendors differ on whether the value carries the registry-format
        braces (IONTOF writes ``{...}``, SCiLS does not); they are stripped
        so the stored field is one shape whatever wrote the file.

        What is stored is what the *XML* declares, which is not always what
        the ``.ibd`` header carries -- ``ImzMLReader._check_ibd_uuid``
        compares the two and warns when they disagree (design decision D17).
        This value is not corrected against the binary: the store records the
        file's own declaration, and the warning is where the disagreement is
        reported.

        Returns:
            The UUID string, or ``None`` if the file declares none.
        """
        try:
            metadata = getattr(self.parser, "metadata", None)
            file_desc = getattr(metadata, "file_description", None)
            param_by_name = getattr(file_desc, "param_by_name", None)
            if not isinstance(param_by_name, dict):
                return None
            value = param_by_name.get(ImzMLAccessions.UUID_NAME)
            if not isinstance(value, str):
                return None
            return value.strip().strip("{}")
        except Exception as e:
            logger.debug(f"Could not extract UUID: {e}")
            return None

    def _extract_acquisition_params(self) -> Dict[str, Any]:
        """Extract acquisition parameters from XML metadata."""
        params: Dict[str, Any] = {}

        # Extract pixel size with full XML parsing if not found in fast
        # extraction
        if not self.get_essential().has_pixel_size:
            pixel_size = self._extract_pixel_size_from_xml()
            if pixel_size:
                params["pixel_size_x_um"] = pixel_size[0]
                params["pixel_size_y_um"] = pixel_size[1]

        # Only when the file states one. "mixed" when it states both, so
        # the builder cannot fall back to the file-level terms alone (D35).
        polarity = self._extract_polarity()
        if polarity is not None:
            params["polarity"] = polarity

        # IMS:1001211 on the configuration the spectra use (a DESI source's
        # spray solvent), for preparation.solvent.
        solvent = solvent_from_configurations(self._instrument_configurations())
        if solvent is not None:
            params["solvent"] = solvent

        # Add other acquisition parameters from imzmldict
        if hasattr(self.parser, "imzmldict") and self.parser.imzmldict:
            acquisition_keys = [
                "scan direction",
                "scan pattern",
                "scan type",
                "laser power",
                "laser frequency",
                "laser spot size",
            ]
            for key in acquisition_keys:
                if key in self.parser.imzmldict:
                    params[key.replace(" ", "_")] = self.parser.imzmldict[key]

        return params

    def _extract_polarity(self) -> Optional[str]:
        """The polarity every statement in the file agrees on (D35).

        An imzML can state it in three places: the ``fileContent`` terms,
        a referenceable parameter group, and each spectrum. Writers differ
        (pyimzml's writer uses the group), so all three are read. The
        spectra's terms come from the parser's own pass over them. A file
        that states both values, anywhere, is left unset and says so.
        """
        stated: List[str] = []
        metadata = getattr(self.parser, "metadata", None)
        groups = [getattr(metadata, "file_description", None)]
        param_groups = getattr(metadata, "referenceable_param_groups", None)
        if isinstance(param_groups, dict):
            groups.extend(param_groups.values())
        for group in groups:
            by_accession = getattr(group, "param_by_accession", None)
            if isinstance(by_accession, dict):
                stated.extend(
                    polarity
                    for accession, polarity in POLARITY_OF_ACCESSION.items()
                    if accession in by_accession
                )
        stated.extend(
            POLARITY_OF_ACCESSION[accession]
            for accession in self._spectrum_polarity_accessions()
        )
        polarity = agreed_polarity(stated)
        if polarity == MIXED_POLARITY:
            logger.warning(
                "%s states both positive and negative scan polarity; no "
                "polarity is recorded.",
                self.imzml_path.name,
            )
        return polarity

    def _spectrum_polarity_accessions(self) -> Set[str]:
        """The scan polarity terms any spectrum states itself.

        Collected by the parser during its one pass over the spectra, when
        it was built with ``include_spectra_metadata`` as the reader builds
        it. A parser built without it gives none, and the polarity then
        rests on ``fileContent`` and the groups.
        """
        fields = getattr(self.parser, "spectrum_metadata_fields", None)
        if not isinstance(fields, dict):
            return set()
        return {
            accession
            for accession in POLARITY_OF_ACCESSION
            if any(value is not None for value in fields.get(accession, ()))
        }

    def _extract_instrument_info(self) -> Dict[str, Any]:
        """Extract instrument information from the instrumentConfiguration blocks.

        This used to read ``imzmldict`` for "instrument model" and friends, but
        pyimzml's ``__readimzmlmeta`` only ever collects pixel-geometry and
        laser parameters -- none of those keys can exist, so every store Thyra
        wrote carried an empty ``instrument_information`` for imzML sources,
        and neither ``FTICRDetector`` nor ``OrbitrapDetector`` could ever fire
        on an imzML. The declarations survive on ``parser.metadata``, so they
        are read from there:

        - ``instrument_model`` / ``instrument_serial_number`` -- from the
          instrumentConfiguration's own cvParams, referenceableParamGroup
          inheritance included (Bruker and SCiLS exports put the model term in
          a ``CommonInstrumentParams`` group).
        - ``analyzer`` -- the CV name of the first recognised
          ``<componentList><analyzer>`` term, which is what
          ``normalize_analyzer`` in the metadata schema accepts.
        - ``instrument_type`` -- the exact string the resampling detector
          chain matches on (``"FT-ICR"`` / ``"Orbitrap"``), when the analyzer
          or the model resolves to a family the chain distinguishes.  Absent
          otherwise: an unstated analyzer stays unstated.

        The rules live in :func:`instrument_info_from_configurations`, which
        the mzPeak extractor calls too, so an archive and the imzML it was
        made from resolve to the same instrument.
        """
        return instrument_info_from_configurations(self._instrument_configurations())

    def _instrument_configurations(self) -> List[Any]:
        """The instrumentConfigurations the converted spectra use, in document order.

        A spectrum uses the configuration its first scan names, else the
        run's default; a name the list does not hold counts as none, so the
        default decides for it (the pyimzml writer names one that does not
        exist). Configurations no converted spectrum uses describe nothing
        that is stored (D81). When nothing names a listed configuration,
        every one is used, and the facts they disagree on stay unset.
        """
        metadata = getattr(self.parser, "metadata", None)
        configs = getattr(metadata, "instrument_configurations", None)
        if not isinstance(configs, dict):
            return []
        default = self._run_default_configuration()
        refs = self._spectrum_configuration_refs()
        used = set()
        for ref in refs if refs is not None else {None}:
            if ref in configs:
                used.add(ref)
            elif default in configs:
                used.add(default)
        if not used:
            return list(configs.values())
        return [config for key, config in configs.items() if key in used]

    def _spectrum_configuration_refs(self) -> Optional[Set[Optional[str]]]:
        """The configurations the converted spectra's scans name, as recorded.

        ``None`` for a parser built without the hook.
        """
        own = getattr(self.parser, "__dict__", {})
        if CONFIGURATION_CODES_ATTRIBUTE not in own:
            return None
        return configuration_references(self.parser, self._converted_spectra())

    def _run_default_configuration(self) -> Optional[str]:
        """``<run defaultInstrumentConfigurationRef>``, or ``None``.

        Read off the document root the parser keeps; pyimzml empties the
        spectrum list but keeps ``<run>`` itself.
        """
        root = getattr(self.parser, "__dict__", {}).get("root")
        find = getattr(root, "find", None)
        tag = getattr(root, "tag", None)
        if not callable(find) or not isinstance(tag, str):
            return None
        prefix = tag[: tag.index("}") + 1] if tag.startswith("{") else ""
        run = find(f"{prefix}run")
        get = getattr(run, "get", None)
        if not callable(get):
            return None
        ref = get("defaultInstrumentConfigurationRef")
        return ref if isinstance(ref, str) else None

    def _converted_spectra(self) -> Optional[Sequence[int]]:
        """The spectra whose statements count: the converted ones (D73).

        ``None`` means every spectrum the parser recorded.
        """
        return self._kept_indices()

    def _extract_raw_metadata(self) -> Dict[str, Any]:
        """Extract raw metadata from imzmldict and spectrum cvParams."""
        raw_metadata = {}

        if hasattr(self.parser, "imzmldict") and self.parser.imzmldict:
            raw_metadata = dict(self.parser.imzmldict)

        # Extract spectrum-level cvParams for centroid detection
        cv_params = self._extract_spectrum_cvparams()
        if cv_params:
            raw_metadata["cvParams"] = cv_params

        return raw_metadata

    def _extract_spectrum_cvparams(self) -> Optional[List[Dict[str, Any]]]:
        """Extract the file-description cvParams, accessions included.

        The tuples on ``ParamGroup.cv_params`` are
        ``(name, accession, value, raw_name, raw_value, unit_name,
        unit_accession)``.  The accession is the part that makes the
        stored copy lossless: the name alone cannot be resolved back to
        the CV concept, and the whole point of carrying these through is
        that the converted store is annotated with the same PSI CV terms
        as the raw file it came from.  Unit fields are included only
        when the source set them, following the omit-vs-empty
        convention.
        """
        try:
            if not hasattr(self.parser, "metadata") or not self.parser.metadata:
                return None

            file_desc = getattr(self.parser.metadata, "file_description", None)
            if file_desc is None or not hasattr(file_desc, "cv_params"):
                return None

            cv_params = []
            for (
                name,
                accession,
                value,
                _,
                _,
                unit_name,
                unit_acc,
            ) in file_desc.cv_params:
                entry: Dict[str, Any] = {
                    "name": name,
                    "accession": accession,
                    "value": value,
                }
                if unit_name:
                    entry["unit_name"] = unit_name
                if unit_acc:
                    entry["unit_accession"] = unit_acc
                cv_params.append(entry)

            return cv_params or None
        except Exception as e:
            logger.debug(f"Could not extract spectrum cvParams: {e}")
            return None

    def _detect_centroid_spectrum(self) -> Optional[str]:
        """The spectrum type every converted spectrum states (D81).

        An explicit ``spectrum_type`` override wins over everything, so a
        user can correct a file that states the wrong thing. Otherwise the
        type is the one the converted spectra state, through their own
        terms and the parameter groups they reference; a group no spectrum
        references counts for nothing. Spectra that state both leave the
        type unset, with a warning giving the counts. ``fileContent``
        counts only when no spectrum states a type, and only if it names
        one; the rule is :func:`spectrum_type_from_statements`, which the
        mzPeak extractor applies too. Only when nothing is stated anywhere
        does Thyra guess -- see :meth:`_guess_spectrum_type_from_storage_mode`
        for what that guess is worth.
        """
        self._spectrum_type_guessed = False
        try:
            # 0. An explicit override outranks the file.
            if self.spectrum_type_override is not None:
                self._report_spectrum_type_override()
                return self.spectrum_type_override

            # 1. What the spectra state, else what the file declares.
            stated = self._stated_spectrum_type()
            if stated.warning is not None:
                logger.warning(stated.warning)
            if stated.stated:
                if stated.spectrum_type is not None:
                    logger.info("Spectrum type: %s", stated.spectrum_type)
                return stated.spectrum_type

            # 2. Nothing stated. Only now is a guess appropriate.
            guess = self._guess_spectrum_type_from_storage_mode()
            # Recorded so the store's msi_metadata does not state a guess.
            self._spectrum_type_guessed = guess is not None
            return guess
        except Exception as e:
            logger.debug(f"Could not detect spectrum type: {e}")
            return None

    def _stated_spectrum_type(self) -> StatedSpectrumType:
        """The converted spectra's statements and ``fileContent``, by the rule."""
        centroid, profile = self._stated_representation_counts()
        return spectrum_type_from_statements(
            centroid,
            profile,
            self._declared_spectrum_types(),
            Path(self.imzml_path).name,
        )

    def _stated_representation_counts(self) -> Tuple[int, int]:
        """How many converted spectra state centroid, and how many profile.

        ``(0, 0)`` for a parser built without the hook.
        """
        own = getattr(self.parser, "__dict__", {})
        if REPRESENTATIONS_ATTRIBUTE not in own:
            return 0, 0
        counts = stated_representations(self.parser, self._converted_spectra())
        return counts if counts is not None else (0, 0)

    def _report_spectrum_type_override(self) -> None:
        """Log an override, loudly when it contradicts the type the file states.

        Overriding a stated ``MS:1000127``/``MS:1000128`` is a legitimate
        thing to want -- files do state the wrong representation -- and it is
        also a good way to corrupt a conversion silently. So the two cases are
        not logged alike: agreeing with the file, or overriding a file that
        states nothing, is INFO; contradicting the type the spectra give
        (else the one ``fileContent`` declares) is WARNING and names both
        values. It never compares against a guess -- there is nothing
        informative about contradicting a guess.
        """
        override = self.spectrum_type_override
        stated = self._stated_spectrum_type()
        declared = stated.spectrum_type

        if declared is None and stated.stated:
            logger.info(
                "Using spectrum_type override %r; the file states both %s "
                "(centroid) and %s (profile).",
                override,
                ImzMLAccessions.CENTROID_SPECTRUM,
                ImzMLAccessions.PROFILE_SPECTRUM,
            )
        elif declared is None:
            logger.info(
                "Using spectrum_type override %r; the file declares neither %s "
                "(centroid) nor %s (profile).",
                override,
                ImzMLAccessions.CENTROID_SPECTRUM,
                ImzMLAccessions.PROFILE_SPECTRUM,
            )
        elif declared == override:
            logger.info(
                "Using spectrum_type override %r, which agrees with the file.",
                override,
            )
        else:
            logger.warning(
                "spectrum_type override %r CONTRADICTS the file, which declares "
                "%r. Proceeding with the override -- the stored spectrum type, "
                "and any decision Thyra makes from it, will not match what the "
                "file says about itself. Remove the override to trust the file.",
                override,
                declared,
            )

    def _file_description_params(self) -> Optional[Dict[str, Any]]:
        """Return the fileDescription cvParams the parser already parsed.

        ``param_by_name`` maps a term's CV *name* to its parsed value, and a
        valueless cvParam -- which is what a flag like ``profile spectrum``
        is -- parses to ``True``.
        """
        if not (hasattr(self.parser, "metadata") and self.parser.metadata):
            return None

        if not hasattr(self.parser.metadata, "file_description"):
            return None

        file_desc = self.parser.metadata.file_description
        params = getattr(file_desc, "param_by_name", None)
        if not isinstance(params, dict):
            return None

        return params

    def _declared_spectrum_types(self) -> Set[str]:
        """The representations ``fileContent`` declares, as CV names.

        Cheap: the parser has already read this, so no XML pass is needed.
        ``SpectrumType.CENTROID`` and ``SpectrumType.PROFILE`` are the CV
        names of ``MS:1000127`` and ``MS:1000128``, which is what
        ``param_by_name`` is keyed on. A declaration naming both is
        returned as both, in no order: which one is listed first says
        nothing (D81).
        """
        params = self._file_description_params()
        if params is None:
            return set()
        return {
            name
            for name in (SpectrumType.CENTROID, SpectrumType.PROFILE)
            if params.get(name, False)
        }

    def _guess_spectrum_type_from_storage_mode(self) -> Optional[str]:
        """Last-resort guess: assume a processed-mode file is centroided.

        Processed and centroid are orthogonal. ``IMS:1000031`` says each
        spectrum carries its own m/z array; it says nothing about whether
        the peaks in it are centroided or profile. Plenty of instruments
        export profile spectra in processed mode -- ``bellini.imzML`` is
        processed *and* declares ``MS:1000128 profile spectrum``.

        This used to run before the declared accession was ever read, so
        every processed file was reported as centroid whatever it said about
        itself. It now runs only when the file declares neither
        ``MS:1000127`` nor ``MS:1000128`` anywhere, where a guess is all
        there is. Peak lists are the common case for processed exports, so
        centroid is the better guess -- but it is still a guess, hence the
        warning.
        """
        params = self._file_description_params()
        if params is None:
            return None

        if params.get(BinaryDataType.PROCESSED, False):
            logger.warning(
                "This imzML declares neither %s (centroid) nor %s (profile). "
                "Assuming centroid, because it is stored in processed mode -- "
                "but the two are independent, so check the result if the "
                "spectra are actually profile.",
                ImzMLAccessions.CENTROID_SPECTRUM,
                ImzMLAccessions.PROFILE_SPECTRUM,
            )
            return SpectrumType.CENTROID

        return None

    def _extract_pixel_size_from_xml(self) -> Optional[Tuple[float, float]]:
        """Extract pixel size using full XML parsing as fallback.

        The unit conversion happens outside the ``try`` so a refused unit
        propagates as loudly as it does on the fast path, while a merely
        unparseable document still degrades to "no pixel size".

        IMS:1000046 under its old name is not read here either, see
        :meth:`_is_old_pixel_size`.
        """
        x_size = None
        y_size = None
        x_unit = None
        y_unit = None
        x_name = None

        try:
            metadata = getattr(self.parser, "metadata", None)
            if metadata is None or not hasattr(metadata, "root"):
                return None

            root = metadata.root

            # Define namespaces for XML parsing
            namespaces = {
                "mzml": "http://psi.hupo.org/ms/mzml",
                "ims": "http://www.maldi-msi.org/download/imzml/imagingMS.obo",
            }

            # Search for cvParam elements with the pixel size accessions
            for cvparam in root.findall(".//mzml:cvParam", namespaces):
                accession = cvparam.get("accession")
                if accession == ImzMLAccessions.PIXEL_SIZE_X:
                    x_size = float(cvparam.get("value", 0))
                    x_unit = cvparam.get("unitAccession")
                    x_name = cvparam.get("name")
                elif accession == ImzMLAccessions.PIXEL_SIZE_Y:
                    y_size = float(cvparam.get("value", 0))
                    y_unit = cvparam.get("unitAccession")

        except Exception as e:
            logger.warning(f"Failed to parse XML metadata for pixel size: {e}")
            return None

        if x_size is not None and self._is_old_pixel_size(x_name, x_size):
            return None

        if x_size is not None and y_size is not None:
            x_um = self._pixel_size_to_um(x_size, x_unit)
            y_um = self._pixel_size_to_um(y_size, y_unit)
            if x_um is None or y_um is None:
                return None
            logger.info(f"Detected pixel size from XML: x={x_um}μm, y={y_um}μm")
            return (x_um, y_um)

        return None

# thyra/metadata/extractors/waters_extractor.py
"""Waters-specific metadata extractor for MSI data.

Extracts essential and comprehensive metadata from Waters .raw imaging
files using the MassLynx native library and pre-built imaging grid.
"""

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray
from tqdm import tqdm

from ...core.base_extractor import MetadataExtractor
from ..constants import SpectrumType
from ..types import ComprehensiveMetadata, EssentialMetadata

if TYPE_CHECKING:
    from ...readers.waters.instrument import StagePattern, WatersInstrument
    from ...readers.waters.masslynx_lib import MassLynxLib

logger = logging.getLogger(__name__)


class WatersMetadataExtractor(MetadataExtractor):
    """Waters-specific metadata extractor.

    Uses the pre-built ImagingGrid for spatial dimensions and pixel sizes,
    and scans all MS spectra via the native library for mass range and
    peak count information.
    """

    def __init__(
        self,
        ml: "MassLynxLib",
        handle,  # opaque file handle
        data_path: Path,
        imaging_grid,  # ImagingGrid instance
        function_types: Dict[int, Any],
        ms_functions: List[int],
        instrument: Optional["WatersInstrument"] = None,
        use_centroid: bool = True,
        excluded_functions: Optional[Dict[int, Dict[str, Any]]] = None,
        mobility_report: Optional[Dict[str, Any]] = None,
        function_settings: Optional[Dict[str, Dict[str, Any]]] = None,
        cyclic_sequence: Optional[Dict[str, Any]] = None,
        lock_mass: Optional[Dict[str, Any]] = None,
        repeated_pixels: Optional[Dict[str, Any]] = None,
        mz_scale: Optional[Callable[[float], float]] = None,
        scan_weights: Optional[Dict[Tuple[int, int], float]] = None,
        stage_pattern: Optional["StagePattern"] = None,
    ):
        """Initialize Waters metadata extractor.

        Args:
            ml: MassLynxLib instance for native library access.
            handle: Opaque file handle from ml.open_file().
            data_path: Path to the Waters .raw directory.
            imaging_grid: Pre-built ImagingGrid with spatial metadata.
            function_types: Map of function index to FunctionType.
            instrument: What the run's side files say about the analyser,
                from :func:`thyra.readers.waters.instrument.identify_waters_instrument`.
                ``None`` reports nothing instrument-specific.
            use_centroid: Whether the reader that owns ``handle`` delivers
                the vendor centroid (``True``) or the profile trace. The
                representation reported in the essential metadata is the
                one the reader *delivers*, not the one the file was
                acquired in: downstream axis and method selection act on
                the spectra they will actually receive.
            ms_functions: List of MS function indices that are converted.
            excluded_functions: MS functions the reader left out because
                the file also holds MS1 ones (MSe, data-dependent runs):
                function index -> ``{"ms_level", "precursor_mz", "n_scans"}``.
            mobility_report: The drift-time axis as the reader describes
                it (``MobilityAxis.to_extractor_report`` plus ``num_scans``),
                reported as ``format_specific["ion_mobility"]``. ``None``
                for a run without readable drift bins, which reports
                nothing: "not reported" is not "no mobility".
            function_settings: What the converted functions' sections of
                ``_extern.inf`` declare (``WatersReader.function_settings``),
                reported as ``format_specific["function_settings"]`` when
                any function declares something.
            cyclic_sequence: The Cyclic IMS separation sequence from the
                run's method file
                (:func:`thyra.readers.waters.instrument.read_cyclic_sequence`),
                reported as ``format_specific["cyclic_sequence"]``.
            lock_mass: The lock-mass correction the stored m/z carry
                (``WatersReader.lock_mass_report``, D84), reported as
                ``format_specific["lock_mass"]``. Its ``corrected`` replaces
                the library's ``isLockmassCorrected``, which describes the
                run folder and not the store. ``None`` reports the library's
                answer, as before.
            repeated_pixels: How scans one function took on the same pixel
                were combined (``WatersReader.repeated_pixels_report``,
                D85), reported as ``format_specific["repeated_pixels"]``
                when any pixel was.
            mz_scale: A scan's m/z multiplier from its retention time, the
                one the reader applies, so the observed mass range is that
                of the stored m/z. ``None`` multiplies by 1.
            scan_weights: The reader's scan weights; a scan weighing 0 is
                not stored and is not counted here either.
            stage_pattern: The stage pattern the run's method declares
                (:func:`thyra.readers.waters.instrument.read_stage_pattern`).
                Its steps are recorded next to the grid's pixel size in the
                raw metadata.
        """
        super().__init__(ml)
        self._ml = ml
        self._handle = handle
        self._data_path = data_path
        self._imaging_grid = imaging_grid
        self._function_types = function_types
        self._ms_functions = ms_functions
        self._instrument = instrument
        self._use_centroid = use_centroid
        self._excluded_functions = dict(excluded_functions or {})
        self._mobility_report = (
            dict(mobility_report) if mobility_report is not None else None
        )
        self._function_settings = dict(function_settings or {})
        self._cyclic_sequence = (
            dict(cyclic_sequence) if cyclic_sequence is not None else None
        )
        self._lock_mass = dict(lock_mass) if lock_mass is not None else None
        self._repeated_pixels = dict(repeated_pixels or {})
        self._mz_scale = mz_scale
        self._scan_weights = dict(scan_weights or {})
        self._stage_pattern = stage_pattern

    def _extract_essential_impl(self) -> EssentialMetadata:
        """Extract essential metadata.

        Uses imaging grid for dimensions/pixel_size,
        scans all MS function spectra for mass range and peak counts.
        """
        grid = self._imaging_grid
        dimensions = grid.dimensions  # (n_x, n_y, 1)

        # Coordinate bounds (0-based pixel indices)
        coordinate_bounds = (
            0.0,
            float(grid.pixel_count_x - 1),
            0.0,
            float(grid.pixel_count_y - 1),
        )

        # Pixel size in micrometers
        pixel_size: Optional[Tuple[float, float]] = None
        if grid.pixel_size_x > 0 and grid.pixel_size_y > 0:
            pixel_size = (grid.pixel_size_x, grid.pixel_size_y)

        # Scan all MS spectra for mass range, spectrum count, peak counts
        observed_range, n_spectra, total_peaks = self._scan_all_ms_spectra(dimensions)
        mass_range = self._axis_mass_range(observed_range)

        # Spectrum type -- determine from first MS function
        spectrum_type = self._detect_spectrum_type()

        return EssentialMetadata(
            dimensions=dimensions,
            coordinate_bounds=coordinate_bounds,
            mass_range=mass_range,
            pixel_size=pixel_size,
            n_spectra=n_spectra,
            total_peaks=total_peaks,
            source_path=str(self._data_path),
            spectrum_type=spectrum_type,
            stage_origin_um=self._stage_origin_um(),
        )

    def _stage_origin_um(self) -> Optional[Tuple[float, float]]:
        """Where grid index ``(0, 0)`` sits on the stage, in um.

        The grid is re-zeroed on the fitted lattice origin, the smallest
        reading on each axis, so index 0 is that reading. A hand-built grid
        has no fitted lattice and so no origin to report.
        """
        grid = self._imaging_grid
        if grid.x_lattice is None or grid.y_lattice is None:
            return None
        return (float(grid.x_lattice.origin), float(grid.y_lattice.origin))

    def _axis_mass_range(self, observed: Tuple[float, float]) -> Tuple[float, float]:
        """The range the resampled axis is built over.

        The acquisition setting (``getAcquisitionRangeStart/End``, e.g.
        100-1000) rather than the span of the stored values (100.007-1000.000
        on the reference MRT run), so that two runs acquired with the same
        method land on the same generated axis and share bins -- the same
        rule the timsTOF route follows with ``MzAcqRangeLower/Upper``. The
        stored span alone would differ from run to run by whatever the
        first and last stored samples happened to be.

        Falls back to the stored span when no MS function reports an
        acquisition range, and widens the declared one to cover the stored
        span when a value lies outside it, since a range that drops
        measured data is worse than one that varies.
        """
        acquired = [
            r
            for r in (
                self._ml.get_acquisition_range(self._handle, f)
                for f in self._ms_functions
            )
            if r is not None
        ]
        if not acquired:
            logger.info(
                "No acquisition mass range reported for %s; the source's mass "
                "range is the span of the stored m/z values, %.4f-%.4f",
                self._data_path.name,
                *observed,
            )
            return observed

        lo = min(float(r[0]) for r in acquired)
        hi = max(float(r[1]) for r in acquired)
        if lo <= observed[0] and hi >= observed[1]:
            logger.info(
                "Mass range %.4f-%.4f taken from the acquisition setting "
                "(stored values span %.4f-%.4f), so runs acquired with the "
                "same method share one resampled axis unless a range is set",
                lo,
                hi,
                *observed,
            )
            return (lo, hi)

        # Widen rather than abandon. The old fallback returned the observed
        # span and said "so nothing is dropped", which the axis builder
        # then contradicted in the same run: it drops the peaks sitting
        # exactly on the span's bounds, so the store lost 15 peaks of
        # 19.7 M on every Xevo DESI conversion measured while the log said
        # nothing was lost. The overshoot is real and small -- the vendor
        # centroid and the profile trace both exceed a declared 100-1200
        # range by 0.01 to 0.25 Da on those runs, which is why the shared
        # axis PR #207 added was never once used on them (issue #230).
        #
        # A widened range is run-specific where a purely declared one is
        # not, so two runs of one method share an axis only when they
        # overshoot alike. That is the honest trade: an axis that drops
        # measured data is worse than one that varies.
        #
        # Logged at debug: whether the axis is widened is not known here.
        # Typed bounds or a mass axis plan fix it later and drop those
        # peaks, so the axis planner warns, and only when this range sets
        # the axis (D56).
        widened = (min(lo, observed[0]), max(hi, observed[1]))
        logger.debug(
            "Stored m/z values %.4f-%.4f fall outside the acquisition range "
            "%.4f-%.4f; the source's mass range is widened to %.4f-%.4f to "
            "cover them.",
            *observed,
            lo,
            hi,
            *widened,
        )
        return widened

    def _detect_spectrum_type(self) -> Optional[str]:
        """The representation the reader delivers: profile trace or centroid.

        MassLynx can hand back either for a profile-acquired file; which one
        is a mode switch on the open handle that the owning reader has
        already set. A centroid-acquired file has no trace to give, so it
        is centroid whatever was asked for -- said out loud, since a caller
        who asked for the profile would otherwise get a centroid store
        that claims nothing was lost.
        """
        if not self._ms_functions:
            return None
        acquired_profile = self._ml.is_raw_spectrum_profile(
            self._handle, self._ms_functions[0]
        )
        if not acquired_profile:
            if not self._use_centroid:
                logger.warning(
                    "%s was acquired in centroid mode, so there is no profile "
                    "trace to read; the vendor centroids are delivered instead",
                    self._data_path.name,
                )
            return SpectrumType.CENTROID
        if self._use_centroid:
            return SpectrumType.CENTROID
        return SpectrumType.PROFILE

    def _read_scan_mzs(self, func: int, scan: int) -> Optional[NDArray[np.floating]]:
        """Read m/z array for a single scan, returning None on failure."""
        scan_info = self._imaging_grid.scan_map.get((func, scan))
        if scan_info is None or not scan_info.has_position:
            return None

        coords = self._imaging_grid.get_coordinates(scan_info)
        if coords is None:
            return None
        if self._scan_weights.get((func, scan), 1.0) == 0.0:
            return None

        try:
            mzs, _ = self._ml.read_spectrum(self._handle, func, scan)
        except Exception as e:
            logger.debug(f"Failed to read spectrum func={func} scan={scan}: {e}")
            return None

        if self._mz_scale is not None and len(mzs) > 0:
            mzs = mzs * self._mz_scale(scan_info.rt)
        return mzs if len(mzs) > 0 else None

    def _update_scan_stats(
        self,
        func: int,
        scan: int,
        mzs: NDArray[np.floating],
        stats: Dict[str, Any],
    ) -> None:
        """Update running statistics with data from one scan."""
        n_peaks = len(mzs)
        stats["min_mass"] = min(stats["min_mass"], float(mzs[0]))
        stats["max_mass"] = max(stats["max_mass"], float(mzs[-1]))
        stats["total_peaks"] += n_peaks

        coords = self._imaging_grid.get_coordinates(
            self._imaging_grid.scan_map[(func, scan)]
        )
        x, y, z = coords
        n_x, n_y = stats["n_x"], stats["n_y"]
        pixel_idx = z * (n_x * n_y) + y * n_x + x
        if 0 <= pixel_idx < stats["n_pixels"]:
            # Count pixels rather than scans. Two scans can report the same
            # stage position -- the registry's 100 um MALDI set has 1275
            # positioned scans on 1274 pixels, the stage having stopped
            # between two acquisitions 40 ms apart -- and the converter sums
            # them into the one pixel, so counting scans here would claim one
            # more spectrum than the store holds (issue #233).
            if not stats["seen"][pixel_idx]:
                stats["n_spectra"] += 1
                stats["seen"][pixel_idx] = True

    def _scan_all_ms_spectra(
        self,
        dimensions: Tuple[int, int, int],
    ) -> Tuple[Tuple[float, float], int, int]:
        """Single pass over all MS scans for mass range and counts.

        The occupancy bitmap built during the pass is not returned: it
        exists only so ``n_spectra`` counts occupied pixels rather than
        scans (issue #233).

        Returns:
            (mass_range, n_spectra, total_peaks)

        Raises:
            ValueError: If no scan yielded a mass range. This used to
                substitute a fabricated ``(0.0, 1000.0)``, which reached
                disk as the dataset's declared mass range and, with
                resampling on, sized the whole common axis. There is no
                defensible fallback range for a mass spectrometry dataset.
        """
        n_x, n_y, n_z = dimensions
        n_pixels = n_x * n_y * n_z

        stats: Dict[str, Any] = {
            "min_mass": float("inf"),
            "max_mass": float("-inf"),
            "total_peaks": 0,
            "n_spectra": 0,
            "seen": np.zeros(n_pixels, dtype=bool),
            "n_x": n_x,
            "n_y": n_y,
            "n_pixels": n_pixels,
        }

        total_scans = sum(
            self._ml.get_number_of_scans_in_function(self._handle, f)
            for f in self._ms_functions
        )

        with tqdm(
            total=total_scans,
            desc="Scanning Waters metadata",
            unit="scan",
        ) as pbar:
            for func in self._ms_functions:
                n_scans = self._ml.get_number_of_scans_in_function(self._handle, func)
                for scan in range(n_scans):
                    pbar.update(1)
                    mzs = self._read_scan_mzs(func, scan)
                    if mzs is not None:
                        self._update_scan_stats(func, scan, mzs, stats)

        if stats["min_mass"] == float("inf"):
            raise ValueError(
                f"Could not determine the mass range of {self._data_path}: "
                f"none of the {total_scans:,} MS scans yielded a peak."
            )

        logger.info(
            f"Waters metadata scan complete: {stats['n_spectra']} spectra, "
            f"mass range {stats['min_mass']:.2f}-{stats['max_mass']:.2f}, "
            f"total peaks {stats['total_peaks']:,}"
        )

        return (
            (stats["min_mass"], stats["max_mass"]),
            stats["n_spectra"],
            stats["total_peaks"],
        )

    def _extract_comprehensive_impl(self) -> ComprehensiveMetadata:
        """Extract comprehensive metadata including Waters-specific details."""
        essential = self.get_essential()

        return ComprehensiveMetadata(
            essential=essential,
            format_specific=self._extract_waters_specific(),
            acquisition_params=self._extract_acquisition_params(),
            instrument_info=self._extract_instrument_info(),
            raw_metadata=self._extract_raw_metadata(),
        )

    def _extract_waters_specific(self) -> Dict[str, Any]:
        """Extract Waters format-specific metadata.

        ``format`` is the key ``DataCharacteristics.from_metadata`` reads for
        its format flags (``is_waters_raw`` prefix-matches on "Waters ").
        ``data_format`` predates it and only ever fed the stored
        format-specific block, so both are kept: renaming it would change
        stored metadata for no downstream gain.

        ``is_mrt`` and ``profile_sample_spacing_da_at_1000`` are likewise
        read by ``DataCharacteristics.from_metadata``: the first selects the
        MRT bin width, the second lets another Waters instrument's profile
        conversion size its bins from its own digitiser.
        """
        specific: Dict[str, Any] = {
            "format": "Waters MassLynx raw",
            "data_format": "waters_raw",
            "data_path": str(self._data_path),
            "is_imaging": True,
            # What the reader delivers, as distinct from what was acquired
            # (``acquisition_params["function_N_is_profile"]``).
            "spectrum_source": (
                "vendor_centroid" if self._use_centroid else "profile_trace"
            ),
        }
        if self._instrument is not None:
            spacing = self._instrument.profile_sample_spacing_da(1000.0)
            specific.update(
                {
                    "instrument": self._instrument.name,
                    "is_mrt": self._instrument.is_mrt,
                    "instrument_decided_by": self._instrument.decided_by,
                    "profile_sample_spacing_da_at_1000": spacing,
                }
            )
        specific.update(self._function_layout())
        if self._mobility_report is not None:
            specific["ion_mobility"] = dict(self._mobility_report)
        if self._function_settings:
            specific["function_settings"] = {
                f: dict(entry) for f, entry in self._function_settings.items()
            }
        if self._cyclic_sequence is not None:
            specific["cyclic_sequence"] = dict(self._cyclic_sequence)
        if self._lock_mass is not None:
            specific["lock_mass"] = dict(self._lock_mass)
        if any(self._repeated_pixels.values()):
            specific["repeated_pixels"] = dict(self._repeated_pixels)
        specific.update(self._grid_provenance())
        return specific

    def _grid_provenance(self) -> Dict[str, Any]:
        """Where the pixel size came from, and how a region run was placed.

        ``pixel_size_source`` says per axis whether the size was measured
        from the stage positions or, on a single-position axis, taken from
        the method's declared step. ``regions`` is present when the grid
        was built region by region: each region's stage origin, the
        column and row of its first pixel on the grid, and
        ``placement_shift_um``: the region's stage origin minus the stage
        position of the pixel column and row it was placed on, in um
        (+9.2 when the origin lies 9.2 um beyond that column).

        ``position_source`` is present only when the scans were placed from
        the line file of a stage script, their own records carrying no
        raster (D94): the file's name, its header rows and how many scans
        it placed. Without the key the positions are the ones the scans
        report.
        """
        grid = self._imaging_grid
        provenance: Dict[str, Any] = {}
        source = getattr(grid, "pixel_size_source", None)
        if source is not None:
            provenance["pixel_size_source"] = {"x": source[0], "y": source[1]}
        position_source = getattr(grid, "position_source", None)
        if isinstance(position_source, dict):
            provenance["position_source"] = dict(position_source)
        if getattr(grid, "regions", ()):
            provenance["regions"] = [
                {
                    "region_number": placement.number,
                    "stage_origin_um": [
                        float(placement.x_lattice.origin),
                        float(placement.y_lattice.origin),
                    ],
                    "grid_offset_px": [placement.x_offset, placement.y_offset],
                    "placement_shift_um": [
                        float(placement.x_shift_um),
                        float(placement.y_shift_um),
                    ],
                }
                for placement in grid.regions
            ]
        return provenance

    def _function_layout(self) -> Dict[str, Any]:
        """The function and grid facts that have always been reported here."""
        return {
            "n_functions": self._ml.get_number_of_functions(self._handle),
            "ms_functions": self._ms_functions,
            "function_types": {
                str(f): ft.name if hasattr(ft, "name") else str(ft)
                for f, ft in self._function_types.items()
            },
            # MS functions left out because the file also holds MS1 ones;
            # the store's spectra are MS1, and this is where the MS/MS
            # functions of an MSe or data-dependent run are still visible.
            "excluded_functions": {
                str(f): dict(detail) for f, detail in self._excluded_functions.items()
            },
            "pixel_count_x": self._imaging_grid.pixel_count_x,
            "pixel_count_y": self._imaging_grid.pixel_count_y,
            "lateral_width_um": self._imaging_grid.lateral_width,
            "lateral_height_um": self._imaging_grid.lateral_height,
        }

    def _extract_acquisition_params(self) -> Dict[str, Any]:
        """Extract acquisition parameters."""
        params: Dict[str, Any] = {}

        acq_date = self._ml.get_acquisition_date(self._handle)
        if acq_date:
            params["acquisition_date"] = acq_date

        # Profile/centroid info per MS function
        for func in self._ms_functions:
            is_profile = self._ml.is_raw_spectrum_profile(self._handle, func)
            params[f"function_{func}_is_profile"] = is_profile

        # Acquisition mass range per function
        for func in self._ms_functions:
            acq_range = self._ml.get_acquisition_range(self._handle, func)
            if acq_range:
                params[f"function_{func}_acq_range_start"] = acq_range[0]
                params[f"function_{func}_acq_range_end"] = acq_range[1]

        # Lock mass info: what the store carries when the reader said (D84),
        # else the library's answer about the run folder.
        if self._lock_mass is not None:
            params["is_lockmass_corrected"] = bool(self._lock_mass["corrected"])
        else:
            params["is_lockmass_corrected"] = self._ml.is_lockmass_corrected(
                self._handle
            )
        lm_func = self._ml.get_lockmass_function(self._handle)
        params["lockmass_function"] = lm_func if lm_func >= 0 else None

        header = self._header_fields()
        ms_method = self._ms_method_name(header)
        if ms_method is not None:
            params["ms_method"] = ms_method
        params.update(self._calibration_time(header))

        return params

    def _header_fields(self) -> Dict[str, str]:
        """The ``$$ Key: value`` lines of ``_header.txt``, or an empty dict.

        Both spellings of the file name are tried because MassLynx writes
        it in capitals and a case-sensitive filesystem keeps them apart.
        """
        from ...readers.waters.instrument import parse_header_txt

        for file_name in ("_header.txt", "_HEADER.TXT"):
            path = self._data_path / file_name
            try:
                text = path.read_text(encoding="latin-1", errors="replace")
            except OSError:
                continue
            return parse_header_txt(text)
        return {}

    @staticmethod
    def _ms_method_name(header: Dict[str, str]) -> Optional[str]:
        """File name of the MS method from ``_header.txt``, without its directory.

        MassLynx records ``$$ MS Method`` as the full path of the ``.EXP``
        file on the acquisition PC; the name is what identifies the method
        and the path names a machine the store will not be opened on, so
        only the name is kept. ``None`` when the header is absent or has
        no such line.
        """
        value = header.get("MS Method", "")
        name = value.replace("\\", "/").rsplit("/", 1)[-1].strip()
        return name or None

    @staticmethod
    def _calibration_time(header: Dict[str, str]) -> Dict[str, str]:
        """When the calibration the acquisition ran under was made, as written.

        ``$$ Cal Date`` and ``$$ Cal Time`` in ``_header.txt`` (``08/15/19``
        and ``11:50`` on the acquisitions read), kept as the vendor wrote
        them; the schema builder parses them. The lines beside them that
        name the calibration and reference files are not taken: those are
        names the lab chose.
        """
        found: Dict[str, str] = {}
        for line, key in (
            ("Cal Date", "calibration_date"),
            ("Cal Time", "calibration_time"),
        ):
            value = header.get(line, "").strip()
            if value:
                found[key] = value
        return found

    def _extract_instrument_info(self) -> Dict[str, Any]:
        """Extract instrument information.

        The key is ``manufacturer`` because that is what
        ``DataCharacteristics.from_metadata`` reads; this used to say
        ``vendor``, which nothing downstream consumed, so the fact that a
        file was Waters never reached the resampling detector chain.
        """
        info: Dict[str, Any] = {
            "manufacturer": "Waters",
            "format": "MassLynx .raw",
        }
        if self._instrument is not None and (
            self._instrument.is_mrt or self._instrument.is_cyclic_ims
        ):
            info["instrument_model"] = self._instrument.name
        if self._instrument is not None and self._instrument.resolution is not None:
            info["declared_resolution"] = self._instrument.resolution
        return info

    def _extract_raw_metadata(self) -> Dict[str, Any]:
        """Extract raw metadata dictionary."""
        imaging_grid: Dict[str, Any] = {
            "pixel_count_x": self._imaging_grid.pixel_count_x,
            "pixel_count_y": self._imaging_grid.pixel_count_y,
            "pixel_size_x_um": self._imaging_grid.pixel_size_x,
            "pixel_size_y_um": self._imaging_grid.pixel_size_y,
            "lateral_width_um": self._imaging_grid.lateral_width,
            "lateral_height_um": self._imaging_grid.lateral_height,
            "stage_origin_um": self._stage_origin_um(),
        }
        pattern = self._stage_pattern
        if pattern is not None and pattern.x_step_um is not None:
            imaging_grid["declared_step_x_um"] = pattern.x_step_um
        if pattern is not None and pattern.y_step_um is not None:
            imaging_grid["declared_step_y_um"] = pattern.y_step_um
        return {"data_path": str(self._data_path), "imaging_grid": imaging_grid}

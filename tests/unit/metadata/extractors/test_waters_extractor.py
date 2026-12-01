"""Tests for the Waters metadata extractor."""

from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from thyra.metadata.extractors.waters_extractor import WatersMetadataExtractor
from thyra.readers.waters.imaging_grid import (
    AxisLattice,
    ImagingGrid,
    _grid_from_scan_map,
)
from thyra.readers.waters.instrument import DeclaredRegion, StagePattern
from thyra.readers.waters.masslynx_lib import FunctionType, ScanInfoData


def _make_scan_info(x_mm, y_mm, has_pos=True):
    """Create a ScanInfoData."""
    return ScanInfoData(
        ms_level=1,
        polarity=0,
        drift_scan_count=0,
        is_profile=0,
        precursor_mz=0.0,
        rt=1.0,
        laser_x_pos=x_mm if has_pos else -1.0,
        laser_y_pos=y_mm if has_pos else -1.0,
    )


def _make_grid_and_ml(n_x=3, n_y=2, n_peaks=5):
    """Create a mock MassLynxLib, handle, and ImagingGrid for testing.

    Returns:
        Tuple of (mock_ml, handle, grid, function_types, ms_functions).
    """
    # Build x/y index maps
    x_positions = [100.0 * (i + 1) for i in range(n_x)]
    y_positions = [100.0 * (i + 1) for i in range(n_y)]
    x_index_map = {v: i for i, v in enumerate(x_positions)}
    y_index_map = {v: i for i, v in enumerate(y_positions)}

    # Build scan map: 1 MS function, n_x * n_y scans
    scan_map = {}
    scan_idx = 0
    for yi, y_um in enumerate(y_positions):
        for xi, x_um in enumerate(x_positions):
            x_mm = x_um / 1000.0
            y_mm = y_um / 1000.0
            scan_map[(0, scan_idx)] = _make_scan_info(x_mm, y_mm)
            scan_idx += 1

    n_scans = n_x * n_y

    lateral_width = x_positions[-1] - x_positions[0] if n_x > 1 else 0.0
    lateral_height = y_positions[-1] - y_positions[0] if n_y > 1 else 0.0
    # Extent over intervals, matching build_imaging_grid; see issue #217.
    pixel_size_x = lateral_width / (n_x - 1) if n_x > 1 else 0.0
    pixel_size_y = lateral_height / (n_y - 1) if n_y > 1 else 0.0

    grid = ImagingGrid(
        x_index_map=x_index_map,
        y_index_map=y_index_map,
        pixel_count_x=n_x,
        pixel_count_y=n_y,
        pixel_size_x=pixel_size_x,
        pixel_size_y=pixel_size_y,
        lateral_width=lateral_width,
        lateral_height=lateral_height,
        scan_map=scan_map,
    )

    # Mock MassLynxLib
    mock_ml = MagicMock()
    mock_ml.get_number_of_scans_in_function.return_value = n_scans
    mock_ml.is_raw_spectrum_profile.return_value = False  # centroid
    mock_ml.get_acquisition_date.return_value = "2026-01-15"
    mock_ml.is_lockmass_corrected.return_value = False
    mock_ml.get_lockmass_function.return_value = -1
    mock_ml.get_number_of_functions.return_value = 1
    mock_ml.get_acquisition_range.return_value = (100.0, 1000.0)

    # Each spectrum returns n_peaks m/z values
    mzs = np.linspace(100.0, 1000.0, n_peaks)
    intensities = np.random.default_rng(42).uniform(10.0, 500.0, n_peaks)
    mock_ml.read_spectrum.return_value = (mzs, intensities)

    handle = "mock_handle"
    function_types = {0: FunctionType.MS}
    ms_functions = [0]

    return mock_ml, handle, grid, function_types, ms_functions


class TestWatersMetadataExtractorEssential:
    """Test essential metadata extraction."""

    def test_dimensions(self):
        """Test that dimensions match the imaging grid."""
        mock_ml, handle, grid, ft, ms = _make_grid_and_ml(n_x=3, n_y=2)
        extractor = WatersMetadataExtractor(
            mock_ml, handle, Path("/test/data.raw"), grid, ft, ms
        )
        essential = extractor.get_essential()

        assert essential.dimensions == (3, 2, 1)

    def test_coordinate_bounds(self):
        """Test coordinate bounds are 0-based pixel indices."""
        mock_ml, handle, grid, ft, ms = _make_grid_and_ml(n_x=4, n_y=3)
        extractor = WatersMetadataExtractor(
            mock_ml, handle, Path("/test/data.raw"), grid, ft, ms
        )
        essential = extractor.get_essential()

        assert essential.coordinate_bounds == (0.0, 3.0, 0.0, 2.0)

    def test_mass_range(self):
        """Test mass range from scanned spectra."""
        mock_ml, handle, grid, ft, ms = _make_grid_and_ml(n_x=2, n_y=2, n_peaks=10)
        extractor = WatersMetadataExtractor(
            mock_ml, handle, Path("/test/data.raw"), grid, ft, ms
        )
        essential = extractor.get_essential()

        assert essential.mass_range[0] == pytest.approx(100.0)
        assert essential.mass_range[1] == pytest.approx(1000.0)

    def test_spectra_count(self):
        """Test that n_spectra matches the number of positioned scans."""
        mock_ml, handle, grid, ft, ms = _make_grid_and_ml(n_x=3, n_y=2)
        extractor = WatersMetadataExtractor(
            mock_ml, handle, Path("/test/data.raw"), grid, ft, ms
        )
        essential = extractor.get_essential()

        assert essential.n_spectra == 6  # 3 * 2

    def test_total_peaks(self):
        """Test total peak count."""
        n_peaks = 20
        mock_ml, handle, grid, ft, ms = _make_grid_and_ml(n_x=2, n_y=2, n_peaks=n_peaks)
        extractor = WatersMetadataExtractor(
            mock_ml, handle, Path("/test/data.raw"), grid, ft, ms
        )
        essential = extractor.get_essential()

        assert essential.total_peaks == 4 * n_peaks  # 4 pixels * 20 peaks each

    def test_pixel_size(self):
        """Test pixel size from imaging grid."""
        mock_ml, handle, grid, ft, ms = _make_grid_and_ml(n_x=3, n_y=2)
        extractor = WatersMetadataExtractor(
            mock_ml, handle, Path("/test/data.raw"), grid, ft, ms
        )
        essential = extractor.get_essential()

        assert essential.pixel_size is not None
        assert essential.pixel_size[0] > 0
        assert essential.pixel_size[1] > 0

    def test_a_single_position_states_no_pixel_size(self):
        """A spot run read for its metadata alone (issue #494).

        Its grid is one pixel with a 0.0 um pitch, which is no pitch:
        ``thyra metadata`` then reports ``pixel_size_um`` as missing.
        """
        mock_ml, handle, grid, ft, ms = _make_grid_and_ml(n_x=1, n_y=1)
        extractor = WatersMetadataExtractor(
            mock_ml, handle, Path("/test/data.raw"), grid, ft, ms
        )
        essential = extractor.get_essential()

        assert essential.dimensions == (1, 1, 1)
        assert essential.pixel_size is None

    def test_spectrum_type_centroid(self):
        """Test centroid spectrum type detection."""
        mock_ml, handle, grid, ft, ms = _make_grid_and_ml()
        mock_ml.is_raw_spectrum_profile.return_value = False
        extractor = WatersMetadataExtractor(
            mock_ml, handle, Path("/test/data.raw"), grid, ft, ms
        )
        essential = extractor.get_essential()

        assert essential.spectrum_type == "centroid spectrum"

    def test_spectrum_type_profile(self):
        """A profile-acquired file read as the profile trace."""
        mock_ml, handle, grid, ft, ms = _make_grid_and_ml()
        mock_ml.is_raw_spectrum_profile.return_value = True
        extractor = WatersMetadataExtractor(
            mock_ml, handle, Path("/test/data.raw"), grid, ft, ms, use_centroid=False
        )
        essential = extractor.get_essential()

        assert essential.spectrum_type == "profile spectrum"

    def test_spectrum_type_is_what_the_reader_delivers(self):
        """The same profile-acquired file, read through the vendor centroider."""
        mock_ml, handle, grid, ft, ms = _make_grid_and_ml()
        mock_ml.is_raw_spectrum_profile.return_value = True
        extractor = WatersMetadataExtractor(
            mock_ml, handle, Path("/test/data.raw"), grid, ft, ms, use_centroid=True
        )
        essential = extractor.get_essential()

        assert essential.spectrum_type == "centroid spectrum"

    def test_source_path(self):
        """Test source path is preserved."""
        mock_ml, handle, grid, ft, ms = _make_grid_and_ml()
        extractor = WatersMetadataExtractor(
            mock_ml, handle, Path("/test/data.raw"), grid, ft, ms
        )
        essential = extractor.get_essential()

        assert essential.source_path == str(Path("/test/data.raw"))

    def test_caching(self):
        """Test that essential metadata is cached."""
        mock_ml, handle, grid, ft, ms = _make_grid_and_ml()
        extractor = WatersMetadataExtractor(
            mock_ml, handle, Path("/test/data.raw"), grid, ft, ms
        )
        e1 = extractor.get_essential()
        e2 = extractor.get_essential()

        assert e1 is e2

    def test_totals_cover_every_pixel(self):
        """Every pixel's peaks reach ``total_peaks``."""
        n_peaks = 15
        mock_ml, handle, grid, ft, ms = _make_grid_and_ml(n_x=2, n_y=2, n_peaks=n_peaks)
        extractor = WatersMetadataExtractor(
            mock_ml, handle, Path("/test/data.raw"), grid, ft, ms
        )
        essential = extractor.get_essential()

        assert essential.n_spectra == 4
        assert essential.total_peaks == 4 * n_peaks


class TestWatersMetadataExtractorComprehensive:
    """Test comprehensive metadata extraction."""

    def test_comprehensive_contains_essential(self):
        """Test that comprehensive metadata includes essential."""
        mock_ml, handle, grid, ft, ms = _make_grid_and_ml()
        extractor = WatersMetadataExtractor(
            mock_ml, handle, Path("/test/data.raw"), grid, ft, ms
        )
        comprehensive = extractor.get_comprehensive()

        assert comprehensive.essential is not None
        assert comprehensive.essential.dimensions == (3, 2, 1)

    def test_format_specific(self):
        """Test Waters-specific metadata fields."""
        mock_ml, handle, grid, ft, ms = _make_grid_and_ml()
        extractor = WatersMetadataExtractor(
            mock_ml, handle, Path("/test/data.raw"), grid, ft, ms
        )
        comprehensive = extractor.get_comprehensive()

        fs = comprehensive.format_specific
        # "format" is what DataCharacteristics.from_metadata reads for its
        # is_waters_raw flag; "data_format" predates it and stays for the
        # stored format-specific block.
        assert fs["format"] == "Waters MassLynx raw"
        assert fs["data_format"] == "waters_raw"
        assert fs["is_imaging"] is True
        assert fs["pixel_count_x"] == 3
        assert fs["pixel_count_y"] == 2
        assert fs["ms_functions"] == [0]

    def test_instrument_info(self):
        """The key must be "manufacturer" -- the one the detector chain reads.

        This said "vendor" once, which nothing downstream consumed, so the
        fact that a file was Waters never reached the resampling decision.
        """
        mock_ml, handle, grid, ft, ms = _make_grid_and_ml()
        extractor = WatersMetadataExtractor(
            mock_ml, handle, Path("/test/data.raw"), grid, ft, ms
        )
        comprehensive = extractor.get_comprehensive()

        assert comprehensive.instrument_info["manufacturer"] == "Waters"

    def test_acquisition_params(self):
        """Test acquisition parameters extraction."""
        mock_ml, handle, grid, ft, ms = _make_grid_and_ml()
        extractor = WatersMetadataExtractor(
            mock_ml, handle, Path("/test/data.raw"), grid, ft, ms
        )
        comprehensive = extractor.get_comprehensive()

        params = comprehensive.acquisition_params
        assert "acquisition_date" in params
        assert params["acquisition_date"] == "2026-01-15"
        assert "is_lockmass_corrected" in params

    def test_raw_metadata_imaging_grid(self):
        """Test raw metadata contains imaging grid details."""
        mock_ml, handle, grid, ft, ms = _make_grid_and_ml()
        extractor = WatersMetadataExtractor(
            mock_ml, handle, Path("/test/data.raw"), grid, ft, ms
        )
        comprehensive = extractor.get_comprehensive()

        raw = comprehensive.raw_metadata
        assert "imaging_grid" in raw
        assert raw["imaging_grid"]["pixel_count_x"] == 3
        assert raw["imaging_grid"]["pixel_count_y"] == 2


class TestTheStageOrigin:
    """Where index 0 sits on the stage: the fitted lattice origin (D48).

    Waters re-zeroes on it, in micrometres, and nothing stored it, so a
    store could not be placed back on the slide.
    """

    @staticmethod
    def _extractor(grid, ml, handle, ft, ms):
        return WatersMetadataExtractor(ml, handle, Path("/test/data.raw"), grid, ft, ms)

    def test_a_fitted_grid_reports_its_origin(self):
        mock_ml, handle, grid, ft, ms = _make_grid_and_ml(n_x=3, n_y=2)
        # DESI runs start at a negative stage position.
        fitted = replace(
            grid,
            x_lattice=AxisLattice(origin=-11400.25, pitch=100.0, count=3),
            y_lattice=AxisLattice(origin=3050.5, pitch=100.0, count=2),
        )
        essential = self._extractor(fitted, mock_ml, handle, ft, ms).get_essential()

        assert essential.stage_origin_um == (-11400.25, 3050.5)
        # Not an integer index, so not reported as one.
        assert essential.coordinate_offsets is None

    def test_a_hand_built_grid_reports_none(self):
        mock_ml, handle, grid, ft, ms = _make_grid_and_ml()
        essential = self._extractor(grid, mock_ml, handle, ft, ms).get_essential()

        assert essential.stage_origin_um is None

    def test_the_raw_metadata_records_it(self):
        mock_ml, handle, grid, ft, ms = _make_grid_and_ml(n_x=3, n_y=2)
        fitted = replace(
            grid,
            x_lattice=AxisLattice(origin=100.0, pitch=100.0, count=3),
            y_lattice=AxisLattice(origin=100.0, pitch=100.0, count=2),
        )
        raw = (
            self._extractor(fitted, mock_ml, handle, ft, ms)
            .get_comprehensive()
            .raw_metadata
        )

        assert raw["imaging_grid"]["stage_origin_um"] == (100.0, 100.0)


class TestWatersMetadataExtractorEdgeCases:
    """Test edge cases in metadata extraction."""

    def test_read_spectrum_error_handled(self):
        """Test that spectrum read errors during metadata scan are handled."""
        mock_ml, handle, grid, ft, ms = _make_grid_and_ml(n_x=2, n_y=1)

        # First spectrum succeeds, second fails
        mzs = np.array([100.0, 500.0, 1000.0])
        ints = np.array([10.0, 20.0, 30.0])
        mock_ml.read_spectrum.side_effect = [
            (mzs, ints),
            RuntimeError("DLL crash"),
        ]

        extractor = WatersMetadataExtractor(
            mock_ml, handle, Path("/test/data.raw"), grid, ft, ms
        )
        essential = extractor.get_essential()

        # Should still have data from the first spectrum
        assert essential.n_spectra == 1
        assert essential.total_peaks == 3


class TestNoFabricatedMassRange:
    """A dataset with no readable spectra must not acquire an invented range.

    ``_scan_all_ms_spectra`` used to substitute ``(0.0, 1000.0)`` behind one
    warning that never mentioned a mass range. That value reached disk as
    ``uns/essential_metadata/mass_range`` and, with resampling on, sized the
    whole common axis -- so a file whose real range is 100-200 came out with
    a 0-1000 axis and no indication that the number was made up.

    ``test_mass_range`` above asserts ``approx(100.0)``, which is the real
    range of its fixture; it never exercised the fallback and so could not
    have caught its removal.
    """

    def _extractor(self, mock_ml, handle, grid, ft, ms):
        return WatersMetadataExtractor(
            mock_ml, handle, Path("/test/data.raw"), grid, ft, ms
        )

    def test_no_readable_scan_raises(self):
        """Every read fails: there is nothing to derive a range from."""
        mock_ml, handle, grid, ft, ms = _make_grid_and_ml(n_x=2, n_y=2)
        mock_ml.read_spectrum.side_effect = RuntimeError("DLL crash")

        with pytest.raises(ValueError, match="Could not determine the mass range"):
            self._extractor(mock_ml, handle, grid, ft, ms).get_essential()

    def test_every_scan_empty_raises(self):
        """Reads succeed but return no peaks -- the truncated-data shape."""
        mock_ml, handle, grid, ft, ms = _make_grid_and_ml(n_x=2, n_y=2)
        mock_ml.read_spectrum.return_value = (np.array([]), np.array([]))

        with pytest.raises(ValueError, match="Could not determine the mass range"):
            self._extractor(mock_ml, handle, grid, ft, ms).get_essential()

    def test_the_error_names_the_dataset(self):
        """So the message identifies which acquisition failed."""
        mock_ml, handle, grid, ft, ms = _make_grid_and_ml(n_x=2, n_y=2)
        mock_ml.read_spectrum.return_value = (np.array([]), np.array([]))

        with pytest.raises(ValueError, match=r"data\.raw"):
            self._extractor(mock_ml, handle, grid, ft, ms).get_essential()

    def test_one_readable_scan_is_enough(self):
        """The guard must not fire while any real measurement survives."""
        mock_ml, handle, grid, ft, ms = _make_grid_and_ml(n_x=2, n_y=1)
        mock_ml.read_spectrum.side_effect = [
            (np.array([300.0, 400.0]), np.array([1.0, 2.0])),
            (np.array([]), np.array([])),
        ]
        # No acquisition range, so the stored span is the range; with one
        # reported, that setting would rightly be used instead.
        mock_ml.get_acquisition_range.return_value = None

        essential = self._extractor(mock_ml, handle, grid, ft, ms).get_essential()

        assert essential.mass_range == pytest.approx((300.0, 400.0))


class TestWatersResamplingDetection:
    """From the extractor's real output to the detector chain's answer.

    Built through ``_resampling_metadata_dict``, the same shaping the preview
    and the converter use, so what is asserted is the contract the two sides
    actually meet on. Before ``WatersDetector`` existed, the answer hinged on
    ``is_raw_spectrum_profile``: centroid landed on ``CentroidImzMLDetector``
    by accident, profile fell to ``DefaultDetector``'s CONSTANT axis.
    """

    @staticmethod
    def _chain_answer(is_profile, use_centroid, instrument=None):
        from thyra.preview import _resampling_metadata_dict
        from thyra.resampling.decision_tree import ResamplingDecisionTree

        mock_ml, handle, grid, ft, ms = _make_grid_and_ml()
        mock_ml.is_raw_spectrum_profile.return_value = is_profile
        extractor = WatersMetadataExtractor(
            mock_ml,
            handle,
            Path("/test/data.raw"),
            grid,
            ft,
            ms,
            instrument=instrument,
            use_centroid=use_centroid,
        )
        comprehensive = extractor.get_comprehensive()
        metadata = _resampling_metadata_dict(comprehensive.essential, comprehensive)
        tree = ResamplingDecisionTree()
        return (
            tree.select_axis_type(metadata),
            tree.select_strategy(metadata),
            tree.select_reference_width(metadata),
            tree.select_tof_law(metadata),
        )

    @pytest.mark.parametrize("is_profile", [True, False])
    def test_vendor_centroid_bins_on_reflector_tof(self, is_profile):
        """What the reader delivers decides, not what the file was acquired in."""
        from thyra.resampling.types import AxisType, ResamplingMethod

        axis, method, width, law = self._chain_answer(is_profile, use_centroid=True)
        assert axis is AxisType.REFLECTOR_TOF
        assert method is ResamplingMethod.NEAREST_NEIGHBOR
        assert width == (0.002, 1000.0)
        assert law is None

    def test_profile_trace_interpolates_on_linear_tof(self):
        from thyra.resampling.types import AxisType, ResamplingMethod

        axis, method, width, _ = self._chain_answer(True, use_centroid=False)
        assert axis is AxisType.LINEAR_TOF
        assert method is ResamplingMethod.TIC_PRESERVING
        # Not an MRT and no digitiser constants: the MRT width, with a warning.
        assert width == (0.0013, 1000.0)

    def test_mrt_profile_trace_is_pinned_at_1_3_mda(self):
        from thyra.readers.waters.instrument import WatersInstrument
        from thyra.resampling.types import AxisType, ResamplingMethod

        mrt = WatersInstrument(is_mrt=True, decided_by="OpticMode=MRT")
        axis, method, width, _ = self._chain_answer(
            True, use_centroid=False, instrument=mrt
        )
        assert axis is AxisType.LINEAR_TOF
        assert method is ResamplingMethod.TIC_PRESERVING
        assert width == (0.0013, 1000.0)

    def test_mrt_vendor_centroid_follows_the_measured_width_law(self):
        from thyra.readers.waters.instrument import WatersInstrument
        from thyra.resampling.mass_axis import MRT_TOF_LAW
        from thyra.resampling.types import AxisType, ResamplingMethod

        mrt = WatersInstrument(is_mrt=True, decided_by="OpticMode=MRT")
        axis, method, width, law = self._chain_answer(
            True, use_centroid=True, instrument=mrt
        )
        assert axis is AxisType.TOF
        assert method is ResamplingMethod.NEAREST_NEIGHBOR
        assert width is None
        assert law == MRT_TOF_LAW

    def test_centroid_acquired_file_cannot_deliver_a_trace(self):
        """Asked for the profile of a centroid-mode file: centroids, so reflector."""
        from thyra.resampling.types import AxisType, ResamplingMethod

        axis, method, _, _ = self._chain_answer(False, use_centroid=False)
        assert axis is AxisType.REFLECTOR_TOF
        assert method is ResamplingMethod.NEAREST_NEIGHBOR


class TestScansSharingAPixel:
    """Two scans on one stage position (issue #233).

    ``n_spectra`` counted scans, so it claimed one more spectrum than the
    converter -- which sums both scans into the one pixel -- actually
    writes. Real instance: the registry's 100 um MALDI set has 1275
    positioned scans on 1274 distinct pixels, the stage having stopped
    between two acquisitions 40 ms apart.

    ``total_peaks`` is the counterpart and counts *scans*: every peak read
    reaches the store, including both scans' peaks on the shared pixel. The
    two numbers answer different questions, and the test below pins that
    they disagree by exactly the repeated scan.
    """

    def _extractor_with_a_repeated_position(self, n_peaks=5):
        mock_ml, handle, grid, ft, ms = _make_grid_and_ml(n_x=2, n_y=2, n_peaks=n_peaks)
        # One more scan on the pixel scan 0 already covers.
        grid.scan_map[(0, 4)] = _make_scan_info(0.1, 0.1)
        mock_ml.get_number_of_scans_in_function.return_value = 5
        return WatersMetadataExtractor(
            mock_ml, handle, Path("/test/data.raw"), grid, ft, ms
        )

    def test_n_spectra_counts_pixels_not_scans(self):
        essential = self._extractor_with_a_repeated_position().get_essential()

        # Five scans land on four pixels; four spectra are written.
        assert essential.n_spectra == 4

    def test_the_shared_pixel_keeps_both_scans_peaks(self):
        essential = self._extractor_with_a_repeated_position(n_peaks=5).get_essential()

        # Five scans of five peaks all reach the store, on four pixels: the
        # shared pixel carries ten. Counting 4 x 5 here -- one scan per pixel
        # -- would drop the repeated scan's peaks from the total.
        assert essential.total_peaks == 25
        assert essential.n_spectra == 4

    def test_a_clean_raster_is_unaffected(self):
        mock_ml, handle, grid, ft, ms = _make_grid_and_ml(n_x=2, n_y=2, n_peaks=5)
        extractor = WatersMetadataExtractor(
            mock_ml, handle, Path("/test/data.raw"), grid, ft, ms
        )
        essential = extractor.get_essential()

        assert essential.n_spectra == 4
        assert essential.total_peaks == 20


class TestTheResampledAxisRange:
    """The acquisition range, widened rather than abandoned (issue #230).

    The Xevo DESI runs overshoot their declared 100-1200 range by 0.01 to
    0.25 Da on every conversion measured, so the shared axis PR #207 added
    was never once used on them -- and the fallback logged "using the
    stored span so nothing is dropped" in the same run in which the axis
    builder then dropped the edge peaks.
    """

    def _range_for(self, acquisition, observed):
        mock_ml, handle, grid, ft, ms = _make_grid_and_ml(n_x=2, n_y=2)
        mock_ml.get_acquisition_range.return_value = acquisition
        extractor = WatersMetadataExtractor(
            mock_ml, handle, Path("/test/data.raw"), grid, ft, ms
        )
        return extractor._axis_mass_range(observed)

    def test_a_contained_span_still_takes_the_declared_range(self):
        assert self._range_for((100.0, 1200.0), (100.5, 1199.5)) == (100.0, 1200.0)

    def test_an_overshoot_widens_the_range_instead_of_abandoning_it(self):
        # The measured Xevo DESI case: 99.9878-1200.2158 against 100-1200.
        assert self._range_for((100.0, 1200.0), (99.9878, 1200.2158)) == (
            99.9878,
            1200.2158,
        )

    def test_an_overshoot_on_one_side_keeps_the_declared_bound_on_the_other(self):
        assert self._range_for((100.0, 1200.0), (100.5, 1200.2158)) == (
            100.0,
            1200.2158,
        )

    def test_the_widened_range_covers_every_stored_value(self):
        observed = (99.9878, 1200.2158)
        lo, hi = self._range_for((100.0, 1200.0), observed)

        assert lo <= observed[0] and hi >= observed[1]

    def test_no_acquisition_range_falls_back_to_the_stored_span(self):
        assert self._range_for(None, (110.0, 900.0)) == (110.0, 900.0)

    def test_the_log_no_longer_claims_nothing_is_dropped(self, thyra_logs):
        import logging

        with thyra_logs("thyra.metadata", logging.DEBUG) as records:
            self._range_for((100.0, 1200.0), (99.9878, 1200.2158))

        assert "so nothing is dropped" not in records.text
        assert "widened" in records.text

    def test_the_widening_is_not_a_warning_here(self, thyra_logs):
        """Typed bounds or a plan may fix the axis later (D56).

        The axis planner warns, once it knows the range set the axis.
        """
        import logging

        with thyra_logs("thyra.metadata", logging.WARNING) as records:
            self._range_for((100.0, 1200.0), (99.9878, 1200.2158))

        assert "widened" not in records.text


class TestTheMsMethodName:
    """``$$ MS Method`` in ``_header.txt`` reaches the raw dict as a name."""

    def _params(self, data_path):
        mock_ml, handle, grid, ft, ms = _make_grid_and_ml()
        extractor = WatersMetadataExtractor(mock_ml, handle, data_path, grid, ft, ms)
        return extractor.get_comprehensive().acquisition_params

    def test_the_path_masslynx_recorded_is_reduced_to_the_file_name(self, tmp_path):
        raw = tmp_path / "run.raw"
        raw.mkdir()
        (raw / "_HEADER.TXT").write_text(
            "$$ Acquired Name: run\n"
            "$$ Acquired Date: 07-Nov-2019\n"
            "$$ Acquired Time: 14:09:44\n"
            "$$ MS Method: E:\\workshop2019.PRO\\ACQUDB\\neg_FastDDA.EXP\n",
            encoding="latin-1",
        )
        assert self._params(raw)["ms_method"] == "neg_FastDDA.EXP"

    def test_no_header_means_no_key(self, tmp_path):
        raw = tmp_path / "run.raw"
        raw.mkdir()
        assert "ms_method" not in self._params(raw)

    def test_a_header_without_the_line_means_no_key(self, tmp_path):
        raw = tmp_path / "run.raw"
        raw.mkdir()
        (raw / "_HEADER.TXT").write_text(
            "$$ Acquired Name: run\n$$ MS Method: \n", encoding="latin-1"
        )
        assert "ms_method" not in self._params(raw)


class TestTheCalibrationTime:
    """``$$ Cal Date`` and ``$$ Cal Time`` reach the raw dict as MassLynx wrote them.

    The lines naming the calibration and reference files beside them are not
    taken: those are names the lab chose.
    """

    _HEADER = (
        "$$ Acquired Name: run\n"
        "$$ Cal MS1 Dynamic Params: 300,1000,0.0000,0.00,0.0,0.0,0.0,"
        "ESI_NaFormate_Neg,20190815_CAL_A_NEG_01\n"
        "$$ Cal Time: 11:50\n"
        "$$ Cal Date: 08/15/19\n"
        "$$ Cal StdDev Function 1: 0.000000000000000e0\n"
    )

    def _params(self, data_path):
        mock_ml, handle, grid, ft, ms = _make_grid_and_ml()
        extractor = WatersMetadataExtractor(mock_ml, handle, data_path, grid, ft, ms)
        return extractor.get_comprehensive().acquisition_params

    def test_both_lines_are_kept_verbatim(self, tmp_path):
        raw = tmp_path / "run.raw"
        raw.mkdir()
        (raw / "_HEADER.TXT").write_text(self._HEADER, encoding="latin-1")
        params = self._params(raw)
        assert params["calibration_date"] == "08/15/19"
        assert params["calibration_time"] == "11:50"
        held = repr(params)
        assert "NaFormate" not in held and "20190815_CAL" not in held

    def test_no_header_means_no_keys(self, tmp_path):
        raw = tmp_path / "run.raw"
        raw.mkdir()
        params = self._params(raw)
        assert "calibration_date" not in params
        assert "calibration_time" not in params

    def test_the_section_follows_from_the_raw_keys(self, tmp_path):
        from thyra.metadata.schema import build_msi_metadata

        raw = tmp_path / "run.raw"
        raw.mkdir()
        (raw / "_HEADER.TXT").write_text(self._HEADER, encoding="latin-1")
        mock_ml, handle, grid, ft, ms = _make_grid_and_ml()
        extractor = WatersMetadataExtractor(mock_ml, handle, raw, grid, ft, ms)
        meta = build_msi_metadata(
            extractor.get_comprehensive(), pixel_size_um=(100.0, 100.0)
        )
        assert meta.calibration is not None
        assert meta.calibration.model_dump(exclude_none=True) == {
            "calibration_datetime": "2019-08-15T11:50",
            "lock_mass_corrected": False,
        }


class TestRegionRuns:
    """A line scan takes its short axis from the method; regions are reported."""

    @staticmethod
    def _grid(region=None, spot=False):
        pattern = StagePattern(
            x_step_um=20.1,
            y_step_um=20.0,
            regions=(
                DeclaredRegion(1, 66500.0, 74100.0, 500.0, 10.0),
                DeclaredRegion(2, 66670.0, 63940.0, 500.0, 10.0),
            ),
        )
        scan_map = {}
        for k in range(25):
            scan_map[(0, k)] = _make_scan_info((66500.0 + k * 20.1) / 1000.0, 74.1)
            scan_map[(0, 25 + k)] = _make_scan_info(
                (66670.0 + k * 20.1) / 1000.0, 63.94
            )
        if spot:
            scan_map = {
                (0, 0): _make_scan_info(1.0, 2.0),
                (0, 1): _make_scan_info(1.0, 2.0),
            }
            pattern = StagePattern(20.1, 20.0, ())
        grid = _grid_from_scan_map(
            scan_map, allow_single_position=spot, pattern=pattern, region=region
        )
        mock_ml, handle, _grid0, ft, ms = _make_grid_and_ml()
        mock_ml.get_number_of_scans_in_function.return_value = len(scan_map)
        return (
            WatersMetadataExtractor(
                mock_ml,
                handle,
                Path("/test/data.raw"),
                grid,
                ft,
                ms,
                stage_pattern=pattern,
            ),
            grid,
        )

    def test_a_line_scan_states_the_declared_step_as_its_pixel_size(self):
        extractor, _grid = self._grid(region=1)

        essential = extractor.get_essential()

        assert essential.dimensions == (25, 1, 1)
        assert essential.pixel_size == pytest.approx((20.1, 20.0))
        assert essential.n_spectra == 25

    def test_where_the_pixel_size_came_from_is_recorded(self):
        extractor, _grid = self._grid(region=1)

        specific = extractor.get_comprehensive().format_specific
        raw = extractor.get_comprehensive().raw_metadata["imaging_grid"]

        assert specific["pixel_size_source"] == {
            "x": "stage positions",
            "y": "method step",
        }
        assert raw["declared_step_x_um"] == pytest.approx(20.1)
        assert raw["declared_step_y_um"] == pytest.approx(20.0)

    def test_a_single_region_grid_reports_its_origin_and_placement(self):
        extractor, _grid = self._grid(region=2)

        specific = extractor.get_comprehensive().format_specific

        assert extractor.get_essential().stage_origin_um == pytest.approx(
            (66670.0, 63940.0)
        )
        (entry,) = specific["regions"]
        assert entry["region_number"] == 2
        assert entry["grid_offset_px"] == [0, 0]
        assert entry["placement_shift_um"] == [0.0, 0.0]

    def test_a_two_region_grid_reports_each_regions_placement(self):
        extractor, _grid = self._grid()

        essential = extractor.get_essential()
        regions = extractor.get_comprehensive().format_specific["regions"]

        assert essential.dimensions == (33, 509, 1)
        assert essential.stage_origin_um == pytest.approx((66500.0, 63940.0))
        assert [r["region_number"] for r in regions] == [1, 2]
        assert regions[0]["grid_offset_px"] == [0, 508]
        assert regions[1]["grid_offset_px"] == [8, 0]
        assert regions[1]["placement_shift_um"][0] == pytest.approx(9.2, abs=0.01)
        assert regions[1]["stage_origin_um"] == pytest.approx([66670.0, 63940.0])

    def test_a_run_without_regions_reports_none(self):
        mock_ml, handle, grid, ft, ms = _make_grid_and_ml()
        extractor = WatersMetadataExtractor(
            mock_ml, handle, Path("/test/data.raw"), grid, ft, ms
        )

        specific = extractor.get_comprehensive().format_specific

        assert "regions" not in specific
        assert specific["pixel_size_source"] == {
            "x": "stage positions",
            "y": "stage positions",
        }

    def test_positions_the_scans_report_are_not_given_a_source(self):
        # The key is written only for a run placed from the line file of a
        # stage script (D94); every other store stays as it was.
        mock_ml, handle, grid, ft, ms = _make_grid_and_ml()
        extractor = WatersMetadataExtractor(
            mock_ml, handle, Path("/test/data.raw"), grid, ft, ms
        )

        assert "position_source" not in extractor.get_comprehensive().format_specific

    def test_a_run_placed_from_a_line_file_says_so(self):
        mock_ml, handle, grid, ft, ms = _make_grid_and_ml()
        source = {"source": "stage_script_line_file", "file": "1_2_wrensdataMALDI.txt"}
        placed = _grid_from_scan_map(grid.scan_map, position_source=source)
        extractor = WatersMetadataExtractor(
            mock_ml, handle, Path("/test/data.raw"), placed, ft, ms
        )

        specific = extractor.get_comprehensive().format_specific

        assert specific["position_source"] == source
        assert specific["position_source"] is not source
        assert specific["pixel_size_source"] == {
            "x": "stage script file",
            "y": "stage script file",
        }

    def test_a_spot_run_still_states_no_pixel_size(self):
        extractor, grid = self._grid(spot=True)

        assert grid.no_raster_reason is not None
        assert extractor.get_essential().pixel_size is None

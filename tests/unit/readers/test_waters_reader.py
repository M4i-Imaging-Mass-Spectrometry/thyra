"""Tests for the Waters .raw MSI reader."""

import ctypes
import logging
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from thyra.errors import ConversionRefused
from thyra.readers.waters.imaging_grid import ImagingGrid, _grid_from_scan_map
from thyra.readers.waters.masslynx_lib import FunctionType, ScanInfoData, ScanInfoStruct
from thyra.readers.waters.waters_reader import WatersReader


def _fake_library():
    """A MassLynxLib stand-in for a run with no drift bins.

    A bare MagicMock answers every question with a truthy MagicMock, which
    would make every function look like it carries drift bins. It reports
    the 3 scans the ``mock_waters_data`` index lists, which the reader now
    checks (issue #527); a test with other counts sets its own.
    """
    mock_ml = MagicMock()
    mock_ml.is_ion_mobility_function.return_value = False
    mock_ml.get_number_of_scans_in_function.return_value = 3
    return mock_ml


def _make_scan_info(x_mm=0.1, y_mm=0.2, ms_level=1, has_pos=True, is_profile=0):
    """Helper to create a ScanInfoData with given laser position."""
    return ScanInfoData(
        ms_level=ms_level,
        polarity=0,
        drift_scan_count=0,
        is_profile=is_profile,
        precursor_mz=0.0,
        rt=1.0,
        laser_x_pos=x_mm if has_pos else -1.0,
        laser_y_pos=y_mm if has_pos else -1.0,
    )


def _make_imaging_grid():
    """Build a minimal 3x2 imaging grid for test fixtures."""
    # Simulate 3 x-positions and 2 y-positions in micrometers
    x_index_map = {100.0: 0, 200.0: 1, 300.0: 2}
    y_index_map = {50.0: 0, 150.0: 1}

    # Scan map: 1 MS function with 6 scans (one per pixel)
    scan_map = {}
    positions = [
        (0.1, 0.05),
        (0.2, 0.05),
        (0.3, 0.05),
        (0.1, 0.15),
        (0.2, 0.15),
        (0.3, 0.15),
    ]
    for scan, (x_mm, y_mm) in enumerate(positions):
        scan_map[(0, scan)] = _make_scan_info(x_mm, y_mm)

    return ImagingGrid(
        x_index_map=x_index_map,
        y_index_map=y_index_map,
        pixel_count_x=3,
        pixel_count_y=2,
        pixel_size_x=100.0,
        pixel_size_y=100.0,
        lateral_width=200.0,
        lateral_height=100.0,
        scan_map=scan_map,
    )


class TestWatersReaderValidation:
    """Test directory validation at construction time."""

    def test_rejects_nonexistent_path(self, tmp_path):
        """Test that a non-existent path raises ValueError."""
        bad_path = tmp_path / "missing.raw"
        with pytest.raises(ConversionRefused, match="must be a directory"):
            WatersReader(bad_path)

    def test_rejects_file_instead_of_dir(self, tmp_path):
        """Test that a regular file with .raw extension is rejected."""
        fake = tmp_path / "test.raw"
        fake.touch()
        with pytest.raises(ConversionRefused, match="must be a directory"):
            WatersReader(fake)

    def test_rejects_empty_raw_dir(self, tmp_path):
        """Test that a .raw dir without _FUNC*.DAT is rejected."""
        raw_dir = tmp_path / "empty.raw"
        raw_dir.mkdir()
        with pytest.raises(ConversionRefused, match="No _FUNC.*DAT files found"):
            WatersReader(raw_dir)

    def test_accepts_valid_raw_dir(self, mock_waters_data):
        """Test that a .raw dir with _FUNC001.DAT passes validation."""
        # Construction should not raise (lazy init means no DLL calls)
        reader = WatersReader(mock_waters_data)
        assert reader.data_path == mock_waters_data


class TestWatersReaderInit:
    """Test lazy initialization and lifecycle."""

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_ensure_initialized_opens_file(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        """Test that _ensure_initialized loads DLL and opens file."""
        mock_ml = _fake_library()
        mock_ml_cls.get_instance.return_value = mock_ml
        mock_ml.is_imaging_file.return_value = True
        mock_ml.get_number_of_functions.return_value = 1
        mock_ml.classify_function.return_value = FunctionType.MS
        mock_build_grid.return_value = _make_imaging_grid()

        reader = WatersReader(mock_waters_data)
        reader._ensure_initialized()

        mock_ml.open_file.assert_called_once()
        mock_ml.is_imaging_file.assert_called_once()
        mock_ml.set_centroid.assert_called_once()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    def test_rejects_non_imaging_file(self, mock_ml_cls, mock_waters_data):
        """Test error when DLL says file is not imaging."""
        mock_ml = _fake_library()
        mock_ml_cls.get_instance.return_value = mock_ml
        mock_ml.is_imaging_file.return_value = False

        reader = WatersReader(mock_waters_data)
        with pytest.raises(ConversionRefused, match="not a Waters imaging file"):
            reader._ensure_initialized()

        # Should have cleaned up the handle
        mock_ml.close_file.assert_called_once()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    def test_rejects_no_ms_functions(self, mock_ml_cls, mock_waters_data):
        """Test error when no MS functions are found."""
        mock_ml = _fake_library()
        mock_ml_cls.get_instance.return_value = mock_ml
        mock_ml.is_imaging_file.return_value = True
        mock_ml.get_number_of_functions.return_value = 1
        mock_ml.classify_function.return_value = FunctionType.LOCKMASS

        reader = WatersReader(mock_waters_data)
        with pytest.raises(ConversionRefused, match="No MS functions found"):
            reader._ensure_initialized()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_second_init_is_noop(self, mock_build_grid, mock_ml_cls, mock_waters_data):
        """Test that calling _ensure_initialized twice doesn't re-open."""
        mock_ml = _fake_library()
        mock_ml_cls.get_instance.return_value = mock_ml
        mock_ml.is_imaging_file.return_value = True
        mock_ml.get_number_of_functions.return_value = 1
        mock_ml.classify_function.return_value = FunctionType.MS
        mock_build_grid.return_value = _make_imaging_grid()

        reader = WatersReader(mock_waters_data)
        reader._ensure_initialized()
        reader._ensure_initialized()

        # open_file called only once
        assert mock_ml.open_file.call_count == 1


class TestWatersReaderClose:
    """Test close and cleanup behavior."""

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_close_releases_handle(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        """Test that close() calls close_file on the native library."""
        mock_ml = _fake_library()
        mock_ml_cls.get_instance.return_value = mock_ml
        mock_ml.is_imaging_file.return_value = True
        mock_ml.get_number_of_functions.return_value = 1
        mock_ml.classify_function.return_value = FunctionType.MS
        mock_build_grid.return_value = _make_imaging_grid()

        reader = WatersReader(mock_waters_data)
        reader._ensure_initialized()
        reader.close()

        mock_ml.close_file.assert_called_once()
        assert reader._closed is True

    def test_close_before_init_is_safe(self, mock_waters_data):
        """Test that close() on an uninitialized reader doesn't error."""
        reader = WatersReader(mock_waters_data)
        reader.close()
        assert reader._closed is True

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_double_close_is_safe(self, mock_build_grid, mock_ml_cls, mock_waters_data):
        """Test that closing twice doesn't call close_file twice."""
        mock_ml = _fake_library()
        mock_ml_cls.get_instance.return_value = mock_ml
        mock_ml.is_imaging_file.return_value = True
        mock_ml.get_number_of_functions.return_value = 1
        mock_ml.classify_function.return_value = FunctionType.MS
        mock_build_grid.return_value = _make_imaging_grid()

        reader = WatersReader(mock_waters_data)
        reader._ensure_initialized()
        reader.close()
        reader.close()

        assert mock_ml.close_file.call_count == 1

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_init_after_close_raises(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        """Test that re-initializing after close raises RuntimeError."""
        mock_ml = _fake_library()
        mock_ml_cls.get_instance.return_value = mock_ml
        mock_ml.is_imaging_file.return_value = True
        mock_ml.get_number_of_functions.return_value = 1
        mock_ml.classify_function.return_value = FunctionType.MS
        mock_build_grid.return_value = _make_imaging_grid()

        reader = WatersReader(mock_waters_data)
        reader._ensure_initialized()
        reader.close()

        with pytest.raises(RuntimeError, match="closed"):
            reader._ensure_initialized()


class TestWatersReaderWithoutRaster:
    """A run whose scans all report one stage position (issue #494).

    A conversion refuses it (issue #213). ``thyra metadata`` builds the
    reader with ``metadata_only=True`` and still writes the document, so
    the reader opens the run and refuses only a spectrum read.
    """

    @staticmethod
    def _spot_library(mock_ml_cls):
        mock_ml = _fake_library()
        mock_ml_cls.get_instance.return_value = mock_ml
        mock_ml.is_imaging_file.return_value = True
        mock_ml.get_number_of_functions.return_value = 1
        mock_ml.classify_function.return_value = FunctionType.MS
        mock_ml.get_number_of_scans_in_function.return_value = 3
        mock_ml.get_scan_info.return_value = _make_scan_info(0.5, 0.5)
        return mock_ml

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    def test_a_conversion_is_still_refused(self, mock_ml_cls, mock_waters_data):
        self._spot_library(mock_ml_cls)
        reader = WatersReader(mock_waters_data)
        with pytest.raises(ConversionRefused, match="same stage position"):
            reader._ensure_initialized()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    def test_a_metadata_reader_opens_it(self, mock_ml_cls, mock_waters_data):
        self._spot_library(mock_ml_cls)
        reader = WatersReader(mock_waters_data, metadata_only=True)
        reader._ensure_initialized()

        grid = reader._imaging_grid
        assert grid is not None
        assert grid.dimensions == (1, 1, 1)
        assert (grid.pixel_size_x, grid.pixel_size_y) == (0.0, 0.0)

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    def test_a_metadata_reader_refuses_its_spectra(self, mock_ml_cls, mock_waters_data):
        mock_ml = self._spot_library(mock_ml_cls)
        reader = WatersReader(mock_waters_data, metadata_only=True)
        # Opened first, so the refusals below come from the spectrum reads
        # and not from the grid build a conversion is refused at.
        reader._ensure_initialized()

        with pytest.raises(ConversionRefused, match="same stage position"):
            next(iter(reader.iter_spectra()))
        with pytest.raises(ConversionRefused, match="same stage position"):
            next(iter(reader.iter_spectra_with_acquisition_order()))
        with pytest.raises(ConversionRefused, match="same stage position"):
            reader.get_common_mass_axis()
        drift = MagicMock(values=np.array([1.0, 2.0]))
        with patch.object(reader, "get_mobility_axis", return_value=drift):
            with pytest.raises(ConversionRefused, match="same stage position"):
                next(iter(reader.iter_mobility_spectra()))
        mock_ml.read_spectrum.assert_not_called()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    def test_it_says_why_there_is_no_raster(self, mock_ml_cls, mock_waters_data):
        self._spot_library(mock_ml_cls)
        reader = WatersReader(mock_waters_data, metadata_only=True)
        assert reader.no_raster_reason is None  # not opened yet
        reader._ensure_initialized()
        assert reader.no_raster_reason is not None
        assert "same stage position" in reader.no_raster_reason


class TestWatersReaderIterSpectra:
    """Test spectrum iteration."""

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_iter_spectra_yields_correct_data(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        """Test that iter_spectra yields (coords, mzs, intensities) tuples."""
        mock_ml = _fake_library()
        mock_ml_cls.get_instance.return_value = mock_ml
        mock_ml.is_imaging_file.return_value = True
        mock_ml.get_number_of_functions.return_value = 1
        mock_ml.classify_function.return_value = FunctionType.MS

        grid = _make_imaging_grid()
        mock_build_grid.return_value = grid

        # Mock 6 scans, each returning a small spectrum
        mock_ml.get_number_of_scans_in_function.return_value = 6
        _declare_function_files(mock_waters_data, 1, 6)
        mzs = np.array([100.0, 200.0, 300.0])
        intensities = np.array([10.0, 20.0, 30.0])
        mock_ml.read_spectrum.return_value = (mzs, intensities)

        reader = WatersReader(mock_waters_data)
        spectra = list(reader.iter_spectra())

        assert len(spectra) == 6
        for coords, s_mzs, s_ints in spectra:
            assert len(coords) == 3
            assert coords[2] == 0  # z is always 0
            np.testing.assert_array_equal(s_mzs, mzs)
            np.testing.assert_array_equal(s_ints, intensities)

        reader.close()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_iter_spectra_skips_no_position_scans(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        """Test that scans without laser position are skipped."""
        mock_ml = _fake_library()
        mock_ml_cls.get_instance.return_value = mock_ml
        mock_ml.is_imaging_file.return_value = True
        mock_ml.get_number_of_functions.return_value = 1
        mock_ml.classify_function.return_value = FunctionType.MS

        # Grid with one positioned scan and one unpositioned
        scan_map = {
            (0, 0): _make_scan_info(0.1, 0.05, has_pos=True),
            (0, 1): _make_scan_info(has_pos=False),
        }
        grid = ImagingGrid(
            x_index_map={100.0: 0},
            y_index_map={50.0: 0},
            pixel_count_x=1,
            pixel_count_y=1,
            pixel_size_x=0.0,
            pixel_size_y=0.0,
            lateral_width=0.0,
            lateral_height=0.0,
            scan_map=scan_map,
        )
        mock_build_grid.return_value = grid

        mock_ml.get_number_of_scans_in_function.return_value = 2
        _declare_function_files(mock_waters_data, 1, 2)
        mock_ml.read_spectrum.return_value = (
            np.array([100.0]),
            np.array([50.0]),
        )

        reader = WatersReader(mock_waters_data)
        spectra = list(reader.iter_spectra())

        # Only 1 spectrum should be yielded (the one with a position)
        assert len(spectra) == 1
        reader.close()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_iter_spectra_skips_empty_spectra(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        """Test that spectra with no data points are skipped."""
        mock_ml = _fake_library()
        mock_ml_cls.get_instance.return_value = mock_ml
        mock_ml.is_imaging_file.return_value = True
        mock_ml.get_number_of_functions.return_value = 1
        mock_ml.classify_function.return_value = FunctionType.MS

        grid = _make_imaging_grid()
        mock_build_grid.return_value = grid

        mock_ml.get_number_of_scans_in_function.return_value = 6
        _declare_function_files(mock_waters_data, 1, 6)

        # First spectrum has data, rest are empty
        empty = (np.array([], dtype=np.float64), np.array([], dtype=np.float64))
        full = (np.array([100.0, 200.0]), np.array([10.0, 20.0]))
        mock_ml.read_spectrum.side_effect = [full] + [empty] * 5

        reader = WatersReader(mock_waters_data)
        spectra = list(reader.iter_spectra())

        assert len(spectra) == 1
        reader.close()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_iter_spectra_continues_on_error(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        """Test that read errors for individual spectra are logged and skipped."""
        mock_ml = _fake_library()
        mock_ml_cls.get_instance.return_value = mock_ml
        mock_ml.is_imaging_file.return_value = True
        mock_ml.get_number_of_functions.return_value = 1
        mock_ml.classify_function.return_value = FunctionType.MS

        grid = _make_imaging_grid()
        mock_build_grid.return_value = grid

        mock_ml.get_number_of_scans_in_function.return_value = 6
        _declare_function_files(mock_waters_data, 1, 6)

        good = (np.array([100.0]), np.array([50.0]))
        mock_ml.read_spectrum.side_effect = [
            RuntimeError("DLL error"),  # scan 0 fails
            good,  # scan 1 succeeds
            good,  # scan 2 succeeds
            good,  # scan 3 succeeds
            good,  # scan 4 succeeds
            good,  # scan 5 succeeds
        ]

        reader = WatersReader(mock_waters_data)
        spectra = list(reader.iter_spectra())

        assert len(spectra) == 5  # 6 scans minus 1 error
        reader.close()


class TestWatersReaderMassAxis:
    """Test common mass axis building."""

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_get_common_mass_axis(self, mock_build_grid, mock_ml_cls, mock_waters_data):
        """Test building common mass axis from multiple spectra."""
        mock_ml = _fake_library()
        mock_ml_cls.get_instance.return_value = mock_ml
        mock_ml.is_imaging_file.return_value = True
        mock_ml.get_number_of_functions.return_value = 1
        mock_ml.classify_function.return_value = FunctionType.MS

        grid = _make_imaging_grid()
        mock_build_grid.return_value = grid

        mock_ml.get_number_of_scans_in_function.return_value = 6
        _declare_function_files(mock_waters_data, 1, 6)

        # Each scan has slightly different m/z values
        mock_ml.read_spectrum.side_effect = [
            (np.array([100.0, 200.0]), np.array([10.0, 20.0])),
            (np.array([100.0, 300.0]), np.array([15.0, 25.0])),
            (np.array([200.0, 300.0]), np.array([12.0, 22.0])),
            (np.array([100.0, 200.0]), np.array([10.0, 20.0])),
            (np.array([100.0, 300.0]), np.array([15.0, 25.0])),
            (np.array([200.0, 300.0]), np.array([12.0, 22.0])),
        ]

        reader = WatersReader(mock_waters_data)
        mass_axis = reader.get_common_mass_axis()

        expected = np.array([100.0, 200.0, 300.0])
        np.testing.assert_array_equal(mass_axis, expected)
        reader.close()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_mass_axis_is_cached(self, mock_build_grid, mock_ml_cls, mock_waters_data):
        """Test that the mass axis is cached after first call."""
        mock_ml = _fake_library()
        mock_ml_cls.get_instance.return_value = mock_ml
        mock_ml.is_imaging_file.return_value = True
        mock_ml.get_number_of_functions.return_value = 1
        mock_ml.classify_function.return_value = FunctionType.MS

        grid = _make_imaging_grid()
        mock_build_grid.return_value = grid

        mock_ml.get_number_of_scans_in_function.return_value = 6
        _declare_function_files(mock_waters_data, 1, 6)
        mock_ml.read_spectrum.return_value = (
            np.array([100.0, 200.0]),
            np.array([10.0, 20.0]),
        )

        reader = WatersReader(mock_waters_data)
        axis1 = reader.get_common_mass_axis()
        axis2 = reader.get_common_mass_axis()

        assert axis1 is axis2  # Same object, not recomputed
        reader.close()


class TestWatersReaderProperties:
    """Test reader properties and repr."""

    def test_has_shared_mass_axis_is_false(self, mock_waters_data):
        """Test that Waters data reports no shared mass axis."""
        reader = WatersReader(mock_waters_data)
        assert reader.has_shared_mass_axis is False

    def test_repr_before_init(self, mock_waters_data):
        """Test repr before initialization."""
        reader = WatersReader(mock_waters_data)
        r = repr(reader)
        assert "WatersReader" in r
        assert "centroid=True" in r

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_repr_after_init(self, mock_build_grid, mock_ml_cls, mock_waters_data):
        """Test repr includes grid info after initialization."""
        mock_ml = _fake_library()
        mock_ml_cls.get_instance.return_value = mock_ml
        mock_ml.is_imaging_file.return_value = True
        mock_ml.get_number_of_functions.return_value = 1
        mock_ml.classify_function.return_value = FunctionType.MS
        mock_build_grid.return_value = _make_imaging_grid()

        reader = WatersReader(mock_waters_data)
        reader._ensure_initialized()
        r = repr(reader)
        assert "grid=3x2" in r
        reader.close()


def _two_function_grid(levels, precursors=None):
    """A 3x1 grid where every function records a scan at each of 3 pixels.

    ``levels`` maps function index -> MS level; ``precursors`` maps function
    index -> a precursor m/z per scan (a constant, or a list per scan).
    """
    precursors = precursors or {}
    positions = [(0.1, 0.05), (0.2, 0.05), (0.3, 0.05)]
    scan_map = {}
    for func, level in levels.items():
        per_scan = precursors.get(func, 0.0)
        for scan, (x_mm, y_mm) in enumerate(positions):
            mz = per_scan[scan] if isinstance(per_scan, list) else per_scan
            info = _make_scan_info(x_mm, y_mm, ms_level=level)
            scan_map[(func, scan)] = ScanInfoData(
                **{**info.__dict__, "precursor_mz": mz, "collision_energy": 25.0}
            )
    return ImagingGrid(
        x_index_map={100.0: 0, 200.0: 1, 300.0: 2},
        y_index_map={50.0: 0},
        pixel_count_x=3,
        pixel_count_y=1,
        pixel_size_x=100.0,
        pixel_size_y=100.0,
        lateral_width=200.0,
        lateral_height=0.0,
        scan_map=scan_map,
    )


def _chunked_grid(levels, scans_per_function=3, profile_functions=()):
    """A raster MassLynx split across functions, as the real files are.

    Function ``f`` records ``scans_per_function`` scans on pixels no other
    function visits, so the functions tile the stage instead of competing
    for it. ``levels`` maps function index -> the MS level MassLynx reports,
    which on a real chunked file is 1 for the first chunk, 2 for the middle
    ones and 0 for the last.
    """
    scan_map = {}
    x_index_map = {}
    for column, (func, scan) in enumerate(
        (f, s) for f in sorted(levels) for s in range(scans_per_function)
    ):
        x_mm = (column + 1) / 10.0
        x_index_map[round(x_mm * 1000.0, 2)] = column
        scan_map[(func, scan)] = _make_scan_info(
            x_mm,
            0.05,
            ms_level=levels[func],
            is_profile=1 if func in profile_functions else 0,
        )
    return ImagingGrid(
        x_index_map=x_index_map,
        y_index_map={50.0: 0},
        pixel_count_x=len(x_index_map),
        pixel_count_y=1,
        pixel_size_x=100.0,
        pixel_size_y=100.0,
        lateral_width=100.0 * (len(x_index_map) - 1),
        lateral_height=0.0,
        scan_map=scan_map,
    )


def _declare_function_files(raw_dir, n_funcs, scans=3):
    """Give a mock .raw directory one _FUNC*.DAT, .IDX and .STS per function.

    MassLynx numbers them from one, so function 0 is _FUNC001.DAT. The
    index holds one 30-byte record per scan, as on Xevo and Cyclic runs:
    ``scans`` is a count for every function, or a list of one per function,
    and must be what the mocked library returns (issue #527).
    """
    for f in range(n_funcs):
        n = scans[f] if isinstance(scans, (list, tuple)) else scans
        (raw_dir / f"_FUNC{f + 1:03d}.DAT").write_bytes(b"\x00" * 64)
        (raw_dir / f"_FUNC{f + 1:03d}.IDX").write_bytes(b"\x00" * 30 * n)
        (raw_dir / f"_FUNC{f + 1:03d}.STS").write_bytes(b"\x00" * 64)


def _open_reader(
    mock_ml_cls,
    mock_build_grid,
    mock_waters_data,
    grid,
    n_funcs,
    types=None,
    scans_per_function=3,
    use_centroid=True,
):
    # A real .raw directory has one _FUNC*.DAT per declared function, and
    # the reader now refuses one that does not (issue #229). The fixture
    # writes only _FUNC001.DAT, so a test mocking more functions than that
    # has to put their files there too, or it is asserting against a
    # directory MassLynx could not have produced.
    _declare_function_files(mock_waters_data, n_funcs, scans_per_function)

    mock_ml = _fake_library()
    mock_ml_cls.get_instance.return_value = mock_ml
    mock_ml.is_imaging_file.return_value = True
    mock_ml.get_number_of_functions.return_value = n_funcs
    if types is None:
        mock_ml.classify_function.return_value = FunctionType.MS
    else:
        mock_ml.classify_function.side_effect = lambda _h, f: types[f]
    mock_ml.get_number_of_scans_in_function.return_value = scans_per_function
    mock_ml.read_spectrum.return_value = (
        np.array([100.0, 200.0]),
        np.array([1.0, 2.0]),
    )
    mock_build_grid.return_value = grid
    return WatersReader(mock_waters_data, use_centroid=use_centroid), mock_ml


class TestWatersReaderMsLevels:
    """One MS level per store: MS1 wins, MS/MS is recorded, not summed in."""

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_ms1_and_msms_functions_convert_the_ms1_only(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        grid = _two_function_grid({0: 1, 1: 2}, {1: 500.25})
        reader, mock_ml = _open_reader(
            mock_ml_cls, mock_build_grid, mock_waters_data, grid, 2
        )
        spectra = list(reader.iter_spectra())

        # Three pixels, one spectrum each, all read from function 0
        assert len(spectra) == 3
        assert {c for c, _, _ in spectra} == {(0, 0, 0), (1, 0, 0), (2, 0, 0)}
        assert {call.args[1] for call in mock_ml.read_spectrum.call_args_list} == {0}

        schedule = reader.get_fragmentation()
        assert schedule.ms_level == 1 and not schedule.is_msms

        excluded = reader._excluded_functions
        assert set(excluded) == {1}
        assert excluded[1]["ms_level"] == 2
        assert excluded[1]["precursor_mz"] == pytest.approx(500.25)
        assert excluded[1]["n_scans"] == 3

        block = reader._create_metadata_extractor()._extract_waters_specific()
        assert block["ms_functions"] == [0]
        assert block["excluded_functions"]["1"]["precursor_mz"] == pytest.approx(500.25)
        reader.close()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_msms_only_file_converts_and_reports_its_precursor(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        grid = _two_function_grid({0: 2}, {0: 760.585})
        reader, _ = _open_reader(
            mock_ml_cls, mock_build_grid, mock_waters_data, grid, 1
        )
        assert len(list(reader.iter_spectra())) == 3
        assert reader._excluded_functions == {}

        schedule = reader.get_fragmentation()
        assert schedule.ms_level == 2 and schedule.constant_across_pixels
        assert len(schedule.windows) == 1
        assert schedule.windows[0].target == pytest.approx(760.585)
        assert schedule.windows[0].collision_energy == pytest.approx(25.0)
        assert not schedule.merges_precursors
        reader.close()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_data_dependent_precursors_are_not_a_constant_schedule(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        grid = _two_function_grid({0: 2}, {0: [500.0, 600.0, 700.0]})
        reader, _ = _open_reader(
            mock_ml_cls, mock_build_grid, mock_waters_data, grid, 1
        )
        schedule = reader.get_fragmentation()
        assert schedule.ms_level == 2
        assert not schedule.constant_across_pixels
        assert schedule.windows == ()
        reader.close()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_two_ms1_functions_are_both_kept(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        grid = _two_function_grid({0: 1, 1: 1})
        reader, mock_ml = _open_reader(
            mock_ml_cls, mock_build_grid, mock_waters_data, grid, 2
        )
        spectra = list(reader.iter_spectra())
        assert len(spectra) == 6
        assert {call.args[1] for call in mock_ml.read_spectrum.call_args_list} == {0, 1}
        assert reader.get_fragmentation().ms_level == 1
        reader.close()


class TestWatersReaderChunkedRaster:
    """One raster split across functions: every chunk is part of the image.

    MassLynx caps a ``_FUNC*.DAT`` at about 1.6 GB and opens a new function
    when a long imaging run reaches it. On the real files the chunks come
    back as MS level 1, then 2, then 0, the last one is what
    ``getLockmassFunction`` names, and none of them carries a precursor --
    so neither the level nor the lockmass index can decide what to convert.
    The laser positions can: chunks tile the stage, parallel functions
    repeat it.
    """

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_every_chunk_of_a_split_raster_is_converted(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        grid = _chunked_grid({0: 1, 1: 2, 2: 0})
        reader, mock_ml = _open_reader(
            mock_ml_cls,
            mock_build_grid,
            mock_waters_data,
            grid,
            3,
            types={0: FunctionType.MS, 1: FunctionType.MS, 2: FunctionType.LOCKMASS},
        )
        spectra = list(reader.iter_spectra())

        # Nine pixels, one spectrum each, read from all three functions
        assert len(spectra) == 9
        assert len({c for c, _, _ in spectra}) == 9
        assert {call.args[1] for call in mock_ml.read_spectrum.call_args_list} == {
            0,
            1,
            2,
        }
        assert reader._ms_functions == [0, 1, 2]
        assert reader._excluded_functions == {}
        reader.close()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_scans_are_numbered_on_through_the_chunks(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        # Every chunk restarts MassLynx's scan count at 0, and the
        # acquisition order carries on through them: the third chunk's
        # first scan is scan 6 of the run. The second chunk's middle scan
        # has no stage position, so it is skipped and keeps its number
        # (design decision D26).
        grid = _chunked_grid({0: 1, 1: 2, 2: 0})
        grid.scan_map[(1, 1)] = _make_scan_info(has_pos=False)
        reader, _ = _open_reader(
            mock_ml_cls,
            mock_build_grid,
            mock_waters_data,
            grid,
            3,
            types={0: FunctionType.MS, 1: FunctionType.MS, 2: FunctionType.LOCKMASS},
        )

        assert reader.has_acquisition_order
        ordered = list(reader.iter_spectra_with_acquisition_order())
        assert [order for _, order, _, _ in ordered] == [0, 1, 2, 3, 5, 6, 7, 8]
        assert [c for c, _, _, _ in ordered] == [c for c, _, _ in reader.iter_spectra()]
        reader.close()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_a_level_two_chunk_is_not_a_fragmentation_schedule(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        grid = _chunked_grid({0: 1, 1: 2, 2: 0})
        reader, _ = _open_reader(
            mock_ml_cls,
            mock_build_grid,
            mock_waters_data,
            grid,
            3,
            types={0: FunctionType.MS, 1: FunctionType.MS, 2: FunctionType.LOCKMASS},
        )
        schedule = reader.get_fragmentation()
        assert schedule.ms_level == 1 and not schedule.is_msms
        assert schedule.windows == ()

        block = reader._create_metadata_extractor()._extract_waters_specific()
        # The block keeps MassLynx's own classification next to what was
        # converted, so the rescue is visible in the store.
        assert block["ms_functions"] == [0, 1, 2]
        assert block["function_types"]["2"] == "LOCKMASS"
        reader.close()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_a_lockmass_function_on_the_image_pixels_stays_out(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        # A reference function acquired alongside the image covers no pixel
        # the MS function does not already cover, so it is not rescued.
        grid = _two_function_grid({0: 1, 1: 0})
        reader, mock_ml = _open_reader(
            mock_ml_cls,
            mock_build_grid,
            mock_waters_data,
            grid,
            2,
            types={0: FunctionType.MS, 1: FunctionType.LOCKMASS},
        )
        reader._ensure_initialized()
        assert reader._ms_functions == [0]
        assert len(list(reader.iter_spectra())) == 3
        assert {call.args[1] for call in mock_ml.read_spectrum.call_args_list} == {0}
        reader.close()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_a_chunked_mse_run_keeps_the_ms1_function_of_every_chunk(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        # Two chunks, each an MSe pair: functions 0/1 on one set of pixels,
        # functions 2/3 on the next.
        grid = _chunked_grid({0: 1, 2: 1})
        for func, twin in ((0, 1), (2, 3)):
            for (f, scan), info in list(grid.scan_map.items()):
                if f != func:
                    continue
                grid.scan_map[(twin, scan)] = ScanInfoData(
                    **{**info.__dict__, "ms_level": 2, "precursor_mz": 0.0}
                )
        reader, mock_ml = _open_reader(
            mock_ml_cls, mock_build_grid, mock_waters_data, grid, 4
        )
        reader._ensure_initialized()
        assert reader._ms_functions == [0, 2]
        assert sorted(reader._excluded_functions) == [1, 3]
        assert len(list(reader.iter_spectra())) == 6
        assert reader.get_fragmentation().ms_level == 1
        reader.close()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_a_chunk_masslynx_will_not_centroid_stays_out_of_a_centroid_store(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        # MassLynx's centroider skips the function it names the lockmass
        # function, so that chunk comes back as profile whatever was asked.
        # Converting it anyway would band the top of the image.
        grid = _chunked_grid({0: 1, 1: 2, 2: 0}, profile_functions={2})
        reader, mock_ml = _open_reader(
            mock_ml_cls,
            mock_build_grid,
            mock_waters_data,
            grid,
            3,
            types={0: FunctionType.MS, 1: FunctionType.MS, 2: FunctionType.LOCKMASS},
        )
        assert len(list(reader.iter_spectra())) == 6
        assert reader._ms_functions == [0, 1]
        assert {call.args[1] for call in mock_ml.read_spectrum.call_args_list} == {0, 1}

        left_out = reader._excluded_functions[2]
        assert left_out["n_scans"] == 3
        assert left_out["n_unique_pixels"] == 3
        assert left_out["reason"] == "MassLynx will not centroid this function"
        reader.close()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_the_profile_read_converts_that_chunk_too(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        # Reading the trace asks for no centroiding, so every chunk comes
        # back the same way and the whole image can be converted.
        grid = _chunked_grid({0: 1, 1: 2, 2: 0}, profile_functions={0, 1, 2})
        reader, _ = _open_reader(
            mock_ml_cls,
            mock_build_grid,
            mock_waters_data,
            grid,
            3,
            types={0: FunctionType.MS, 1: FunctionType.MS, 2: FunctionType.LOCKMASS},
            use_centroid=False,
        )
        assert len(list(reader.iter_spectra())) == 9
        assert reader._ms_functions == [0, 1, 2]
        assert reader._excluded_functions == {}
        reader.close()


class TestWatersReaderMissingFunctionFiles:
    """A function whose _FUNC*.DAT is gone still reports, with 0 scans.

    The DLL never complains, so the only symptom of a lost chunk file is a
    smaller scan total than the acquisition had -- and on a raster MassLynx
    split across functions, entire rows of the image simply do not appear
    (issue #229).
    """

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_a_missing_function_file_is_refused(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        grid = _chunked_grid({0: 1, 1: 2, 2: 0})
        reader, _ = _open_reader(
            mock_ml_cls,
            mock_build_grid,
            mock_waters_data,
            grid,
            3,
            types={0: FunctionType.MS, 1: FunctionType.MS, 2: FunctionType.LOCKMASS},
        )
        (mock_waters_data / "_FUNC002.DAT").unlink()

        with pytest.raises(ConversionRefused, match="_FUNC002.DAT"):
            list(reader.iter_spectra())

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_the_refusal_names_every_missing_file(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        grid = _chunked_grid({0: 1, 1: 2, 2: 0})
        reader, _ = _open_reader(
            mock_ml_cls,
            mock_build_grid,
            mock_waters_data,
            grid,
            3,
            types={0: FunctionType.MS, 1: FunctionType.MS, 2: FunctionType.LOCKMASS},
        )
        (mock_waters_data / "_FUNC002.DAT").unlink()
        (mock_waters_data / "_FUNC003.DAT").unlink()

        with pytest.raises(ConversionRefused) as excinfo:
            list(reader.iter_spectra())

        assert "_FUNC002.DAT" in str(excinfo.value)
        assert "_FUNC003.DAT" in str(excinfo.value)

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_a_complete_directory_opens(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        grid = _chunked_grid({0: 1, 1: 2, 2: 0})
        reader, _ = _open_reader(
            mock_ml_cls,
            mock_build_grid,
            mock_waters_data,
            grid,
            3,
            types={0: FunctionType.MS, 1: FunctionType.MS, 2: FunctionType.LOCKMASS},
        )

        assert len(list(reader.iter_spectra())) == 9
        reader.close()


class TestWatersReaderDamagedFunctionFiles:
    """A cut-short, empty or companion-less function file (issue #527, F16).

    Measured with the real library on a damaged copy of a 9-scan Cyclic
    export: a .DAT cut to 40% returns 3 scans and still reads as imaging;
    an empty .DAT, an empty or missing .IDX and a missing .STS all read as
    "not an imaging file".
    """

    def _three_functions(self, mock_ml_cls, mock_build_grid, mock_waters_data):
        return _open_reader(
            mock_ml_cls,
            mock_build_grid,
            mock_waters_data,
            _chunked_grid({0: 1, 1: 2, 2: 0}),
            3,
            types={0: FunctionType.MS, 1: FunctionType.MS, 2: FunctionType.LOCKMASS},
        )

    @pytest.mark.parametrize("suffix", [".IDX", ".STS"])
    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_a_missing_companion_is_refused_before_the_library_opens_it(
        self, mock_build_grid, mock_ml_cls, mock_waters_data, suffix
    ):
        reader, mock_ml = self._three_functions(
            mock_ml_cls, mock_build_grid, mock_waters_data
        )
        (mock_waters_data / f"_FUNC002{suffix}").unlink()

        with pytest.raises(ConversionRefused, match=f"_FUNC002{suffix} is missing"):
            reader._ensure_initialized()
        mock_ml.open_file.assert_not_called()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_an_empty_index_is_refused(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        reader, _ = self._three_functions(
            mock_ml_cls, mock_build_grid, mock_waters_data
        )
        (mock_waters_data / "_FUNC002.IDX").write_bytes(b"")

        with pytest.raises(ConversionRefused, match="_FUNC002.IDX is empty"):
            reader._ensure_initialized()

    @pytest.mark.parametrize("imaging", [True, False])
    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_fewer_scans_than_the_index_lists_is_refused(
        self, mock_build_grid, mock_ml_cls, mock_waters_data, imaging
    ):
        reader, mock_ml = self._three_functions(
            mock_ml_cls, mock_build_grid, mock_waters_data
        )
        # A .DAT cut short: the library returns 1 of function 1's 3 scans,
        # and one cut to nothing also reads as "not imaging".
        mock_ml.get_number_of_scans_in_function.side_effect = lambda _h, f: (
            1 if f == 1 else 3
        )
        mock_ml.is_imaging_file.return_value = imaging

        with pytest.raises(
            ConversionRefused,
            match=r"returned 1 scans of function 2, but _FUNC002.IDX lists 3",
        ):
            reader._ensure_initialized()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_a_g1_index_of_22_byte_records_is_read_too(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        reader, _ = self._three_functions(
            mock_ml_cls, mock_build_grid, mock_waters_data
        )
        for f in (1, 2, 3):
            (mock_waters_data / f"_FUNC00{f}.IDX").write_bytes(b"\x00" * 22 * 3)

        assert len(list(reader.iter_spectra())) == 9
        reader.close()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_an_index_no_known_record_size_divides_is_warned_about(
        self, mock_build_grid, mock_ml_cls, mock_waters_data, thyra_logs
    ):
        """A MassLynx version not measured is not refused for its records."""
        reader, _ = self._three_functions(
            mock_ml_cls, mock_build_grid, mock_waters_data
        )
        (mock_waters_data / "_FUNC002.IDX").write_bytes(b"\x00" * 25 * 3)

        with thyra_logs("thyra.readers.waters", logging.WARNING) as records:
            assert len(list(reader.iter_spectra())) == 9
        reader.close()
        assert "_FUNC002.IDX of mock.raw is 75 bytes" in records.text

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_a_refusal_closes_the_run(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        reader, mock_ml = self._three_functions(
            mock_ml_cls, mock_build_grid, mock_waters_data
        )
        mock_ml.get_number_of_scans_in_function.side_effect = lambda _h, f: (
            1 if f == 1 else 3
        )

        with pytest.raises(ConversionRefused):
            reader._ensure_initialized()
        mock_ml.close_file.assert_called_once()
        assert reader._handle is None


class TestWatersReaderOffRasterFunctions:
    """The #210 rescue rule assumed what it did not check.

    "Covers pixels no MS function covers" is true of the tail of a split
    raster and equally true of a reference spot parked off the sample. The
    tail continues the raster, so it lands on the same lattice; the spot
    does not (issue #232).
    """

    def _grid(self, spot_mm=None):
        scan_map = {}
        scan = 0
        for col in range(6):
            scan_map[(0, scan)] = _make_scan_info((col * 100) / 1000.0, 0.05)
            scan += 1
        if spot_mm is not None:
            scan_map[(1, 0)] = _make_scan_info(*spot_mm)
        else:
            # The tail of the same raster, as its own function.
            for col in range(6, 9):
                scan_map[(1, scan)] = _make_scan_info((col * 100) / 1000.0, 0.05)
                scan += 1
        return _grid_from_scan_map(scan_map, functions=[0])

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_a_lockmass_spot_off_the_raster_is_excluded(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        grid = self._grid(spot_mm=(11.0, 4.4))
        reader, _ = _open_reader(
            mock_ml_cls,
            mock_build_grid,
            mock_waters_data,
            grid,
            2,
            types={0: FunctionType.MS, 1: FunctionType.LOCKMASS},
        )
        reader._ensure_initialized()

        assert reader._ms_functions == [0]
        assert (
            reader._excluded_functions[1]["reason"]
            == "stage positions do not lie on the imaging raster"
        )
        reader.close()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_the_tail_of_a_split_raster_is_still_rescued(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        grid = self._grid()
        reader, _ = _open_reader(
            mock_ml_cls,
            mock_build_grid,
            mock_waters_data,
            grid,
            2,
            types={0: FunctionType.MS, 1: FunctionType.LOCKMASS},
            use_centroid=False,
        )
        reader._ensure_initialized()

        assert reader._ms_functions == [0, 1]
        assert reader._excluded_functions == {}
        # The grid grew to hold the rescued tail.
        assert reader._imaging_grid.pixel_count_x == 9
        assert reader._imaging_grid.pixel_size_x == pytest.approx(100.0)
        reader.close()


class TestScanInfoStructLayout:
    """The struct must match the C ScanInfo byte for byte on every Python."""

    def test_size_and_offsets_match_the_c_struct(self):
        offsets = {
            name: getattr(ScanInfoStruct, name).offset
            for name, _ in ScanInfoStruct._fields_
        }

        assert ctypes.sizeof(ScanInfoStruct) == 44
        assert offsets == {
            "msLevel": 0,
            "polarity": 4,
            "driftScanCount": 8,
            "isProfile": 12,
            "precursorMz": 16,
            "quadIsolationStart": 20,
            "quadIsolationEnd": 24,
            "collisionEnergy": 28,
            "rt": 32,
            "laserXPos": 36,
            "laserYPos": 40,
        }

    def test_layout_is_explicit(self):
        # Without it, Python 3.14 warns at import on Linux and macOS.
        assert ScanInfoStruct._layout_ == "ms"


# ----------------------------------------------------------------------
# Ion mobility (drift time)
# ----------------------------------------------------------------------

#: What a Synapt G2-Si or XS run declares in _extern.inf, and what an older
#: Synapt G1 run does not.
ADC_EXTERN = (
    "Instrument Configuration:\n"
    "Acquisition Device\t\t\t\tWatersADC\n"
    "Acquisition Algorithm\t\t\t\tADC Mode\n"
    "ADC Pushes Per IMS Increment\t\t\t1\n"
    # A Synapt function section: none of the Cyclic timing fields, so the
    # library's axis is stored as it comes (D72).
    "Function Parameters - Function 1 - MALDI MOBILITY TOF MS FUNCTION\n"
    "ADC Pusher Frequency (\xb5s)\t\t\t66.0\n"
    "Function Parameters - Function 2 - MALDI MOBILITY TOF MS FUNCTION\n"
    "ADC Pusher Frequency (\xb5s)\t\t\t66.0\n"
)

#: Drift times of a three-bin run, ms, as getMobility reports them.
DRIFT_MS = np.array([0.0, 0.05425, 0.1085])


def _drift_grid(levels, n_bins=3, chunked=False):
    """A grid whose scans each report ``n_bins`` drift bins."""
    grid = _chunked_grid(levels) if chunked else _two_function_grid(levels)
    for key, info in list(grid.scan_map.items()):
        grid.scan_map[key] = ScanInfoData(
            **{**info.__dict__, "drift_scan_count": n_bins}
        )
    return grid


def _drift_bin(_handle, func, scan, drift_bin):
    """Two points per bin, intensities that say which bin and scan they are."""
    mzs = np.array([100.0, 200.0])
    return mzs, np.array([1.0, 2.0]) * (drift_bin + 1) + 10.0 * scan + 100.0 * func


def _open_drift_reader(
    mock_ml_cls,
    mock_build_grid,
    raw_dir,
    grid,
    types,
    drift_functions,
    extern=ADC_EXTERN,
    cdt=True,
    use_centroid=True,
    intensity_threshold=None,
    header=None,
):
    """A reader over a fake run whose ``drift_functions`` carry drift bins."""
    n_funcs = len(types)
    _declare_function_files(raw_dir, n_funcs)
    if extern is not None:
        (raw_dir / "_extern.inf").write_text(extern, encoding="latin-1")
    if header is not None:
        (raw_dir / "_header.txt").write_text(header, encoding="latin-1")
    if cdt:
        for f in drift_functions:
            (raw_dir / f"_func{f + 1:03d}.cdt").write_bytes(b"\x00" * 16)

    mock_ml = _fake_library()
    mock_ml_cls.get_instance.return_value = mock_ml
    mock_ml.is_imaging_file.return_value = True
    mock_ml.get_number_of_functions.return_value = n_funcs
    mock_ml.classify_function.side_effect = lambda _h, f: types[f]
    mock_ml.is_ion_mobility_function.side_effect = lambda _h, f: f in drift_functions
    mock_ml.get_number_of_scans_in_function.return_value = 3
    mock_ml.read_spectrum.return_value = (
        np.array([100.0, 200.0]),
        np.array([1.0, 2.0]),
    )
    mock_ml.get_number_of_drift_bins.return_value = DRIFT_MS.size
    mock_ml.get_drift_times.side_effect = lambda _h, n: DRIFT_MS[:n].copy()
    mock_ml.read_drift_bin.side_effect = _drift_bin
    mock_build_grid.return_value = grid
    reader = WatersReader(
        raw_dir, use_centroid=use_centroid, intensity_threshold=intensity_threshold
    )
    return reader, mock_ml


class TestWatersReaderDriftTime:
    """A Waters image acquired with ion mobility on: read, and read safely."""

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_a_mobility_image_is_no_longer_refused(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        reader, _ = _open_drift_reader(
            mock_ml_cls,
            mock_build_grid,
            mock_waters_data,
            _drift_grid({0: 1}),
            {0: FunctionType.IMS_MS},
            {0},
        )

        spectra = list(reader.iter_spectra())

        assert {c for c, _, _ in spectra} == {(0, 0, 0), (1, 0, 0), (2, 0, 0)}
        assert reader.has_ion_mobility is True
        reader.close()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_a_run_without_adc_mode_is_refused_before_any_read(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        reader, mock_ml = _open_drift_reader(
            mock_ml_cls,
            mock_build_grid,
            mock_waters_data,
            _drift_grid({0: 1}),
            {0: FunctionType.IMS_MS},
            {0},
            extern="Instrument Configuration:\nPusher Interval (us)\t90\n",
        )

        with pytest.raises(ConversionRefused, match="ADC Mode"):
            list(reader.iter_spectra())

        # The library crashes on these files, so nothing may have read one.
        mock_ml.read_spectrum.assert_not_called()
        mock_ml.read_drift_bin.assert_not_called()
        mock_ml.get_drift_times.assert_not_called()
        mock_ml.close_file.assert_called_once()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_a_missing_drift_file_is_refused(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        reader, mock_ml = _open_drift_reader(
            mock_ml_cls,
            mock_build_grid,
            mock_waters_data,
            _drift_grid({0: 1}),
            {0: FunctionType.IMS_MS},
            {0},
            cdt=False,
        )

        with pytest.raises(ConversionRefused, match="_FUNC001.CDT"):
            list(reader.iter_spectra())
        mock_ml.read_spectrum.assert_not_called()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_an_old_run_without_mobility_still_converts(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        # The guard is about drift bins: a G1 run without them is untouched.
        reader, _ = _open_drift_reader(
            mock_ml_cls,
            mock_build_grid,
            mock_waters_data,
            _drift_grid({0: 1}, n_bins=0),
            {0: FunctionType.MS},
            set(),
            extern=None,
        )

        assert len(list(reader.iter_spectra())) == 3
        assert reader.has_ion_mobility is False
        assert reader.get_mobility_axis() is None
        assert reader.mobility_report() is None
        block = reader._create_metadata_extractor()._extract_waters_specific()
        assert "ion_mobility" not in block
        with pytest.raises(NotImplementedError):
            list(reader.iter_mobility_spectra())
        reader.close()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_the_axis_is_drift_time_in_ms(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        reader, mock_ml = _open_drift_reader(
            mock_ml_cls,
            mock_build_grid,
            mock_waters_data,
            _drift_grid({0: 1}),
            {0: FunctionType.IMS_MS},
            {0},
        )

        axis = reader.get_mobility_axis()

        assert axis.kind_accession == "MS:1002476"
        assert axis.unit_accession == "UO:0000028"
        assert axis.unit_name == "millisecond"
        assert axis.source == "waters_raw"
        np.testing.assert_array_equal(axis.values, DRIFT_MS)
        # The bins are declared as bins, so the heatmap gets one channel
        # per bin (D53).
        assert axis.bin_width == pytest.approx(0.05425)
        assert axis.to_uns()["bin_width"] == pytest.approx(0.05425)
        assert reader.has_shared_mobility_axis is False
        # Never asked past the count the library gave.
        mock_ml.get_drift_times.assert_called_once()
        assert mock_ml.get_drift_times.call_args.args[1] == DRIFT_MS.size

        report = reader.mobility_report()
        assert report["separation_accession"] == "MS:1002476"
        assert report["num_scans"] == DRIFT_MS.size
        block = reader._create_metadata_extractor()._extract_waters_specific()
        assert block["ion_mobility"]["unit_accession"] == "UO:0000028"
        reader.close()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_each_scan_is_its_bins_concatenated(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        reader, mock_ml = _open_drift_reader(
            mock_ml_cls,
            mock_build_grid,
            mock_waters_data,
            _drift_grid({0: 1}),
            {0: FunctionType.IMS_MS},
            {0},
        )

        clouds = list(reader.iter_mobility_spectra())
        summed = list(reader.iter_spectra())

        assert [c for c, *_ in clouds] == [c for c, _, _ in summed]
        _, mzs, mobility, intensities = clouds[1]
        np.testing.assert_array_equal(mzs, np.tile([100.0, 200.0], 3))
        np.testing.assert_array_equal(mobility, np.repeat(DRIFT_MS, 2))
        np.testing.assert_array_equal(
            intensities, np.array([1.0, 2.0, 2.0, 4.0, 3.0, 6.0]) + 10.0
        )
        bins = {call.args[3] for call in mock_ml.read_drift_bin.call_args_list}
        assert bins == {0, 1, 2}
        reader.close()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_a_scan_never_reads_past_the_function_bin_count(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        reader, mock_ml = _open_drift_reader(
            mock_ml_cls,
            mock_build_grid,
            mock_waters_data,
            _drift_grid({0: 1}, n_bins=7),
            {0: FunctionType.IMS_MS},
            {0},
        )

        list(reader.iter_mobility_spectra())

        bins = {call.args[3] for call in mock_ml.read_drift_bin.call_args_list}
        assert max(bins) == DRIFT_MS.size - 1
        reader.close()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_the_threshold_keeps_a_peak_across_its_bins(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        # Scan 0: m/z 100 sums to 1 + 2 + 3 = 6 over its bins, m/z 200 to
        # 2 + 4 + 6 = 12. A threshold of 7 drops every point of m/z 100 and
        # keeps every point of m/z 200, though no single one reaches 7 (D34).
        reader, _ = _open_drift_reader(
            mock_ml_cls,
            mock_build_grid,
            mock_waters_data,
            _drift_grid({0: 1}),
            {0: FunctionType.IMS_MS},
            {0},
            intensity_threshold=7.0,
        )

        _, mzs, _, intensities = next(iter(reader.iter_mobility_spectra()))

        np.testing.assert_array_equal(mzs, [200.0, 200.0, 200.0])
        np.testing.assert_array_equal(intensities, [2.0, 4.0, 6.0])
        reader.close()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_a_lockmass_named_tail_with_drift_bins_keeps_the_mobility(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        # A mobility raster split across functions: MassLynx names the tail
        # the lockmass function, and it still carries drift bins.
        reader, _ = _open_drift_reader(
            mock_ml_cls,
            mock_build_grid,
            mock_waters_data,
            _drift_grid({0: 1, 1: 0}, chunked=True),
            {0: FunctionType.IMS_MS, 1: FunctionType.LOCKMASS},
            {0, 1},
            use_centroid=False,
        )

        clouds = list(reader.iter_mobility_spectra())

        assert reader._ms_functions == [0, 1]
        assert reader.has_ion_mobility is True
        assert len(clouds) == 6
        reader.close()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_a_function_without_bins_in_the_image_drops_the_mobility(
        self, mock_build_grid, mock_ml_cls, mock_waters_data, thyra_logs
    ):
        with thyra_logs("thyra.readers.waters.waters_reader", logging.WARNING) as logs:
            reader, _ = _open_drift_reader(
                mock_ml_cls,
                mock_build_grid,
                mock_waters_data,
                _drift_grid({0: 1, 1: 1}, chunked=True),
                {0: FunctionType.IMS_MS, 1: FunctionType.MS},
                {0},
            )
            assert len(list(reader.iter_spectra())) == 6
            assert reader.has_ion_mobility is False

        assert any("carry drift bins and 1 do not" in m for m in logs.messages)
        with pytest.raises(NotImplementedError):
            list(reader.iter_mobility_spectra())
        reader.close()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_the_lossless_option_follows_the_representation(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        centroid, _ = _open_drift_reader(
            mock_ml_cls,
            mock_build_grid,
            mock_waters_data,
            _drift_grid({0: 1}),
            {0: FunctionType.IMS_MS},
            {0},
        )
        profile = WatersReader(mock_waters_data, use_centroid=False)

        assert centroid.lossless_spectrum_option == "--waters-spectrum profile"
        assert profile.lossless_spectrum_option is None

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_a_parallel_mobility_function_stays_out_as_before(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        # Plain MS and mobility functions on the same pixels: before drift
        # time was read the plain one alone was stored, and it still is.
        reader, mock_ml = _open_drift_reader(
            mock_ml_cls,
            mock_build_grid,
            mock_waters_data,
            _drift_grid({0: 1, 1: 1}),
            {0: FunctionType.MS, 1: FunctionType.IMS_MS},
            {1},
        )

        assert len(list(reader.iter_spectra())) == 3
        assert reader._ms_functions == [0]
        assert "drift bins" in reader._excluded_functions[1]["reason"]
        assert {c.args[1] for c in mock_ml.read_spectrum.call_args_list} == {0}
        assert reader.has_ion_mobility is False
        reader.close()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_without_adc_mode_the_plain_functions_still_convert(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        # A run the library cannot read drift bins from keeps converting
        # what it converted before: the mobility functions stay out, and
        # nothing is ever read from them.
        reader, mock_ml = _open_drift_reader(
            mock_ml_cls,
            mock_build_grid,
            mock_waters_data,
            _drift_grid({0: 1, 1: 1}),
            {0: FunctionType.MS, 1: FunctionType.IMS_MS},
            {1},
            extern=None,
        )

        assert len(list(reader.iter_spectra())) == 3
        assert reader._ms_functions == [0]
        assert "ADC Mode" in reader._excluded_functions[1]["reason"]
        assert {c.args[1] for c in mock_ml.read_spectrum.call_args_list} == {0}
        reader.close()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_without_adc_mode_a_lockmass_named_drift_tail_is_not_rescued(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        reader, mock_ml = _open_drift_reader(
            mock_ml_cls,
            mock_build_grid,
            mock_waters_data,
            _drift_grid({0: 1, 1: 0}, chunked=True),
            {0: FunctionType.MS, 1: FunctionType.LOCKMASS},
            {1},
            extern=None,
            use_centroid=False,
        )

        list(reader.iter_spectra())

        assert reader._ms_functions == [0]
        assert {c.args[1] for c in mock_ml.read_spectrum.call_args_list} == {0}
        reader.close()


# ----------------------------------------------------------------------
# SELECT SERIES Cyclic IMS (D72)
# ----------------------------------------------------------------------

#: What a Cyclic IMS run writes in _header.txt.
CYCLIC_HEADER = "$$ Version: 04.20\n$$ Instrument: Cyclic-IMS\n#GBA001\n"


def _cyclic_extern(sections):
    """A Cyclic run's _extern.inf: the digitiser, then one section per function.

    ``sections`` is a list of ``{field: value}``, one per function in order.
    No ``Acquisition Algorithm`` line, as on every real Cyclic run.
    """
    lines = ["Instrument Configuration:", "Acquisition Device\tWatersADC", ""]
    for number, fields in enumerate(sections, start=1):
        lines.append(f"Function Parameters - Function {number} - TOF HDMS FUNCTION")
        lines.extend(
            f"{key}                    \t{value}" for key, value in fields.items()
        )
        lines.append("")
    return "\n".join(lines) + "\n"


#: Real Cyclic bin timing: bins start 4682 pushes into the IMS cycle and
#: each spans three pushes.
CYCLIC_TIMING = {
    "IMS Cycle Start Delay (ms)": "4682",
    "Pushes Per IMS Increment": "3",
    "MSMSMode": "MS",
    "CCS Calibration": "No",
}


class TestWatersReaderCyclicIms:
    """A Cyclic IMS image: read, on its own drift axis, as MS1."""

    def _reader(self, mock_ml_cls, mock_build_grid, raw_dir, **kwargs):
        options = {
            "grid": _drift_grid({0: 1}),
            "types": {0: FunctionType.IMS_MS},
            "drift_functions": {0},
            "extern": _cyclic_extern([CYCLIC_TIMING]),
            "header": CYCLIC_HEADER,
        }
        options.update(kwargs)
        return _open_drift_reader(mock_ml_cls, mock_build_grid, raw_dir, **options)

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_a_cyclic_run_converts_without_adc_mode(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        reader, mock_ml = self._reader(mock_ml_cls, mock_build_grid, mock_waters_data)

        assert len(list(reader.iter_spectra())) == 3
        assert reader.has_ion_mobility is True
        assert reader._excluded_functions == {}
        mock_ml.read_drift_bin.assert_not_called()
        reader.close()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_without_the_cyclic_label_it_is_still_refused(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        # The same _extern.inf under a G1-style header: never read.
        reader, mock_ml = self._reader(
            mock_ml_cls,
            mock_build_grid,
            mock_waters_data,
            header="$$ Instrument: UAA232\n",
        )

        with pytest.raises(ConversionRefused, match="ADC Mode"):
            list(reader.iter_spectra())
        mock_ml.read_spectrum.assert_not_called()
        mock_ml.get_drift_times.assert_not_called()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_the_axis_starts_at_the_declared_delay(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        reader, _ = self._reader(mock_ml_cls, mock_build_grid, mock_waters_data)
        period = 0.05425  # the library's step in DRIFT_MS

        axis = reader.get_mobility_axis()

        expected = (4682 + 3 * np.arange(DRIFT_MS.size)) * period
        np.testing.assert_allclose(axis.values, expected, rtol=1e-12)
        assert axis.values[0] == pytest.approx(4682 * period)
        assert axis.bin_width == pytest.approx(3 * period)
        report = reader.mobility_report()
        assert report["range"] == pytest.approx([expected[0], expected[-1]])
        assert report["start_delay_pushes"] == 4682
        assert report["pushes_per_bin"] == 3
        # The drift-time cloud carries the same values.
        _, _, mobility, _ = next(iter(reader.iter_mobility_spectra()))
        np.testing.assert_allclose(np.unique(mobility), expected, rtol=1e-12)
        reader.close()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_one_push_and_no_delay_is_the_library_axis(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        timing = {"IMS Cycle Start Delay (ms)": "0", "Pushes Per IMS Increment": "1"}
        reader, _ = self._reader(
            mock_ml_cls,
            mock_build_grid,
            mock_waters_data,
            extern=_cyclic_extern([timing]),
        )

        np.testing.assert_allclose(reader.get_mobility_axis().values, DRIFT_MS)
        reader.close()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_functions_with_different_timings_record_no_mobility(
        self, mock_build_grid, mock_ml_cls, mock_waters_data, thyra_logs
    ):
        other = {**CYCLIC_TIMING, "Pushes Per IMS Increment": "2"}
        with thyra_logs("thyra.readers.waters.waters_reader", logging.WARNING) as logs:
            reader, _ = self._reader(
                mock_ml_cls,
                mock_build_grid,
                mock_waters_data,
                grid=_drift_grid({0: 1, 1: 1}, chunked=True),
                types={0: FunctionType.IMS_MS, 1: FunctionType.IMS_MS},
                drift_functions={0, 1},
                extern=_cyclic_extern([CYCLIC_TIMING, other]),
            )
            assert reader.has_ion_mobility is False

        assert any("different drift bin timings" in m for m in logs.messages)
        reader.close()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_a_timing_in_ms_records_no_mobility(
        self, mock_build_grid, mock_ml_cls, mock_waters_data, thyra_logs
    ):
        # Were the delay ever written in the unit its label claims, it is no
        # count of pushes; nothing is placed rather than a guessed axis.
        timing = {**CYCLIC_TIMING, "IMS Cycle Start Delay (ms)": "309.002"}
        with thyra_logs("thyra.readers.waters.waters_reader", logging.WARNING) as logs:
            reader, _ = self._reader(
                mock_ml_cls,
                mock_build_grid,
                mock_waters_data,
                extern=_cyclic_extern([timing]),
            )
            assert reader.get_mobility_axis() is None

        assert any("do not place its drift bins" in m for m in logs.messages)
        assert len(list(reader.iter_spectra())) == 3
        reader.close()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_uneven_library_steps_cannot_be_placed(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        reader, mock_ml = self._reader(mock_ml_cls, mock_build_grid, mock_waters_data)
        mock_ml.get_drift_times.side_effect = lambda _h, n: np.array([0.0, 0.05, 0.2])

        assert reader.get_mobility_axis() is None
        reader.close()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_a_full_scan_reporting_a_precursor_is_ms1(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        # A Cyclic full scan reports its fixed quadrupole mass, 500.0, as
        # the precursor of every scan, at MS level 1.
        grid = _drift_grid({0: 1})
        for key, info in list(grid.scan_map.items()):
            grid.scan_map[key] = ScanInfoData(
                **{**info.__dict__, "precursor_mz": 500.0}
            )
        reader, _ = self._reader(
            mock_ml_cls, mock_build_grid, mock_waters_data, grid=grid
        )

        schedule = reader.get_fragmentation()

        assert schedule.ms_level == 1 and not schedule.is_msms
        assert schedule.windows == ()
        assert schedule.dissociation_accession is None
        assert reader.function_settings() == {
            "0": {"msms_mode": "MS", "ccs_calibration": "No"}
        }
        reader.close()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_a_sim_run_is_ms1_and_keeps_its_set_mass(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        grid = _drift_grid({0: 1})
        for key, info in list(grid.scan_map.items()):
            grid.scan_map[key] = ScanInfoData(
                **{**info.__dict__, "precursor_mz": 524.4}
            )
        reader, _ = self._reader(
            mock_ml_cls,
            mock_build_grid,
            mock_waters_data,
            grid=grid,
            extern=_cyclic_extern([{**CYCLIC_TIMING, "MSMSMode": "SIM"}]),
        )

        schedule = reader.get_fragmentation()

        assert schedule.ms_level == 1 and not schedule.is_msms
        settings = reader.function_settings()["0"]
        assert settings["msms_mode"] == "SIM"
        assert settings["sim_set_mass_mz"] == pytest.approx(524.4)
        block = reader._create_metadata_extractor()._extract_waters_specific()
        assert block["function_settings"]["0"]["msms_mode"] == "SIM"
        reader.close()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_the_store_says_what_the_run_was(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        (mock_waters_data / "run.xml").write_text(
            '<?xml version="1.0"?><MsMethod><Settings>'
            '<Table Name="CyclicSequence" Filename="LPC 20 passes" '
            'IMSCycleTime="348.58"><Row>'
            '<Setting Name="CyclicFunction" Value="1"/>'
            '<Setting Name="Time" Value="298.98"/>'
            "</Row></Table></Settings></MsMethod>",
            encoding="utf-8",
        )
        reader, _ = self._reader(mock_ml_cls, mock_build_grid, mock_waters_data)
        extractor = reader._create_metadata_extractor()

        block = extractor._extract_waters_specific()

        assert block["instrument"] == "SELECT SERIES Cyclic IMS"
        assert block["cyclic_sequence"]["sequence_name"] == "LPC 20 passes"
        assert block["cyclic_sequence"]["ims_cycle_time_ms"] == pytest.approx(348.58)
        assert block["cyclic_sequence"]["steps"] == [
            {"function": 1, "time_ms": pytest.approx(298.98)}
        ]
        assert block["ion_mobility"]["pushes_per_bin"] == 3
        info = extractor._extract_instrument_info()
        assert info["instrument_model"] == "SELECT SERIES Cyclic IMS"
        reader.close()


class TestWatersReaderMsmsMode:
    """``MSMSMode`` decides fragmentation where a function declares it (D72)."""

    @staticmethod
    def _extern(mode):
        return (
            "Function Parameters - Function 1 - TOF MS FUNCTION\n"
            f"MSMSMode                                     \t{mode}\n"
        )

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    @pytest.mark.parametrize("mode", ["MS", "SIM", "ms"])
    def test_a_mode_that_fragments_nothing_is_ms1(
        self, mock_build_grid, mock_ml_cls, mock_waters_data, mode
    ):
        (mock_waters_data / "_extern.inf").write_text(
            self._extern(mode), encoding="latin-1"
        )
        grid = _two_function_grid({0: 1}, {0: 500.0})
        reader, _ = _open_reader(
            mock_ml_cls, mock_build_grid, mock_waters_data, grid, 1
        )

        assert reader.get_fragmentation().ms_level == 1
        reader.close()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_a_fragmenting_mode_keeps_its_precursor(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        (mock_waters_data / "_extern.inf").write_text(
            self._extern("MSMS"), encoding="latin-1"
        )
        grid = _two_function_grid({0: 2}, {0: 760.585})
        reader, _ = _open_reader(
            mock_ml_cls, mock_build_grid, mock_waters_data, grid, 1
        )

        schedule = reader.get_fragmentation()

        assert schedule.ms_level == 2
        assert schedule.windows[0].target == pytest.approx(760.585)
        assert reader.function_settings() == {"0": {"msms_mode": "MSMS"}}
        reader.close()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_an_excluded_full_scan_reports_no_precursor(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        # Function 1 declares MS and reports 500.0; it is listed without one.
        (mock_waters_data / "_extern.inf").write_text(
            self._extern("MS")
            + "Function Parameters - Function 2 - TOF MS FUNCTION\n"
            + "MSMSMode\tMS\n",
            encoding="latin-1",
        )
        grid = _two_function_grid({0: 1, 1: 2}, {1: 500.0})
        reader, _ = _open_reader(
            mock_ml_cls, mock_build_grid, mock_waters_data, grid, 2
        )

        list(reader.iter_spectra())

        assert reader._excluded_functions[1]["precursor_mz"] is None
        reader.close()


# ---------------------------------------------------------------------------
# Declared regions
# ---------------------------------------------------------------------------

_REGION_METHOD = """<?xml version="1.0"?>
<MsMethod><Settings>
  <Setting Name="MaldiXStep" Value="0.0201"/>
  <Setting Name="MaldiYStep" Value="0.0200"/>
  <Table Name="MultiRegions">
    <Row><Setting Name="MaldiXStart" Value="66.5"/>
         <Setting Name="MaldiYStart" Value="74.1"/>
         <Setting Name="MaldiXLength" Value="0.5"/>
         <Setting Name="MaldiYLength" Value="0.01"/></Row>
    <Row><Setting Name="MaldiXStart" Value="66.67"/>
         <Setting Name="MaldiYStart" Value="63.94"/>
         <Setting Name="MaldiXLength" Value="0.5"/>
         <Setting Name="MaldiYLength" Value="0.01"/></Row>
  </Table>
</Settings></MsMethod>
"""


def _two_line_scans():
    """Region 1: scans 0-24 on one line; region 2: scans 25-49 on another."""
    scan_map = {}
    for k in range(25):
        scan_map[(0, k)] = _make_scan_info((66500.0 + k * 20.1) / 1000.0, 74.1)
        scan_map[(0, 25 + k)] = _make_scan_info((66670.0 + k * 20.1) / 1000.0, 63.94)
    return scan_map


def _region_reader(mock_ml_cls, mock_build_grid, raw_dir, region=None, method=True):
    """A reader over the two-line run, its grid fitted by the real code."""
    if method:
        (raw_dir / "mock.xml").write_text(_REGION_METHOD, encoding="utf-8")
    scan_map = _two_line_scans()
    mock_ml = _fake_library()
    mock_ml_cls.get_instance.return_value = mock_ml
    mock_ml.is_imaging_file.return_value = True
    mock_ml.get_number_of_functions.return_value = 1
    mock_ml.classify_function.return_value = FunctionType.MS
    mock_ml.get_number_of_scans_in_function.return_value = 50
    _declare_function_files(raw_dir, 1, 50)

    def spectrum(_handle, _func, scan):
        mzs = [100.0, 200.0] if scan < 25 else [300.0, 400.0]
        return np.array(mzs), np.array([1.0, 2.0])

    mock_ml.read_spectrum.side_effect = spectrum

    def build(
        _ml,
        _handle,
        _types,
        include_functions=None,
        allow_single_position=False,
        pattern=None,
        region=None,
        line_marks=None,
    ):
        return _grid_from_scan_map(
            scan_map, include_functions, allow_single_position, pattern, region
        )

    mock_build_grid.side_effect = build
    return WatersReader(raw_dir, region=region), mock_ml


class TestWatersReaderRegions:
    """A run whose method declares regions is gridded and mapped by them."""

    def test_the_reader_says_it_selects_regions(self):
        assert WatersReader.selects_regions is True

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_the_whole_run_maps_both_regions(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        reader, _ = _region_reader(mock_ml_cls, mock_build_grid, mock_waters_data)

        region_map = reader.get_region_map()
        info = reader.get_region_info()

        assert len(region_map) == 50
        assert {region_map[(k, 508)] for k in range(25)} == {1}
        assert {region_map[(8 + k, 0)] for k in range(25)} == {2}
        assert info == [
            {"region_number": 1, "n_spectra": 25, "bounds": (0, 508, 24, 508)},
            {"region_number": 2, "n_spectra": 25, "bounds": (8, 0, 32, 0)},
        ]
        assert len(list(reader.iter_spectra())) == 50
        reader.close()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_region_2_alone_is_a_25_by_1_store(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        reader, _ = _region_reader(
            mock_ml_cls, mock_build_grid, mock_waters_data, region=2
        )

        spectra = list(reader.iter_spectra())

        assert reader.get_region_info() == [
            {"region_number": 2, "n_spectra": 25, "bounds": (0, 0, 24, 0)}
        ]
        assert set(reader.get_region_map().values()) == {2}
        assert [coords for coords, _mz, _i in spectra] == [(k, 0, 0) for k in range(25)]
        kwargs = mock_build_grid.call_args.kwargs
        assert kwargs["region"] == 2
        assert [r.number for r in kwargs["pattern"].regions] == [1, 2]
        reader.close()

    @pytest.mark.parametrize(
        "region, expected", [(1, [100.0, 200.0]), (2, [300.0, 400.0])]
    )
    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_the_common_axis_holds_only_the_selected_region(
        self, mock_build_grid, mock_ml_cls, mock_waters_data, region, expected
    ):
        reader, _ = _region_reader(
            mock_ml_cls, mock_build_grid, mock_waters_data, region=region
        )

        np.testing.assert_array_equal(reader.get_common_mass_axis(), expected)
        reader.close()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_the_whole_run_axis_holds_both(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        reader, _ = _region_reader(mock_ml_cls, mock_build_grid, mock_waters_data)

        np.testing.assert_array_equal(
            reader.get_common_mass_axis(), [100.0, 200.0, 300.0, 400.0]
        )
        reader.close()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_a_run_without_a_table_has_no_region_maps(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        reader, _ = _open_reader(
            mock_ml_cls, mock_build_grid, mock_waters_data, _make_imaging_grid(), 1
        )

        assert reader.get_region_map() is None
        assert reader.get_region_info() is None
        reader.close()

    @pytest.mark.parametrize("value", ["2", 2, np.int64(2)])
    def test_a_region_number_may_be_any_integer_or_a_decimal_string(
        self, mock_waters_data, value
    ):
        (mock_waters_data / "mock.xml").write_text(_REGION_METHOD, encoding="utf-8")

        reader = WatersReader(mock_waters_data, region=value)

        assert reader._region == 2
        assert type(reader._region) is int

    @pytest.mark.parametrize("value", [True, 1.0, "one", "1.5", [1]])
    def test_a_value_that_is_no_region_number_is_refused(self, mock_waters_data, value):
        with pytest.raises(ConversionRefused, match="region takes a region number"):
            WatersReader(mock_waters_data, region=value)

    def test_an_undeclared_region_is_refused_before_the_library_opens(
        self, mock_waters_data
    ):
        (mock_waters_data / "mock.xml").write_text(_REGION_METHOD, encoding="utf-8")

        with patch("thyra.readers.waters.waters_reader.MassLynxLib") as ml_cls:
            with pytest.raises(ConversionRefused, match=r"region=3.*1, 2"):
                WatersReader(mock_waters_data, region=3)

        ml_cls.get_instance.assert_not_called()

    def test_region_1_is_the_whole_run_without_a_table(self, mock_waters_data):
        assert WatersReader(mock_waters_data, region=1)._region == 1
        with pytest.raises(ConversionRefused, match=r"region=2.*region 1"):
            WatersReader(mock_waters_data, region=2)


_THREE_REGION_METHOD = _REGION_METHOD.replace(
    "  </Table>",
    """    <Row><Setting Name="MaldiXStart" Value="66.5"/>
         <Setting Name="MaldiYStart" Value="70.0"/>
         <Setting Name="MaldiXLength" Value="0.3"/>
         <Setting Name="MaldiYLength" Value="0.01"/></Row>
  </Table>""",
)


class TestARegionHeldByAnotherFunction:
    """The tail chunk of a split raster can hold a whole declared region."""

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_the_function_is_kept_and_its_region_is_placed(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        (mock_waters_data / "mock.xml").write_text(
            _THREE_REGION_METHOD, encoding="utf-8"
        )
        scan_map = _two_line_scans()
        for k in range(10):
            scan_map[(1, k)] = _make_scan_info((66500.0 + k * 20.1) / 1000.0, 70.0)
        types = {0: FunctionType.MS, 1: FunctionType.LOCKMASS}
        reader, _ = _open_reader(
            mock_ml_cls,
            mock_build_grid,
            mock_waters_data,
            None,
            2,
            types=types,
            use_centroid=False,
        )
        mock_build_grid.side_effect = lambda _ml, _h, _t, **kw: _grid_from_scan_map(
            scan_map,
            kw["include_functions"],
            kw["allow_single_position"],
            kw["pattern"],
            kw["region"],
        )

        reader._ensure_initialized()

        assert reader._ms_functions == [0, 1]
        assert reader._excluded_functions == {}
        assert [p.number for p in reader._imaging_grid.regions] == [1, 2, 3]
        assert {r["region_number"] for r in reader.get_region_info()} == {1, 2, 3}
        reader.close()


# ----------------------------------------------------------------------
# Lock mass (D84) and scans one function took on the same pixel (D85)
# ----------------------------------------------------------------------


def _at(info, rt):
    """``info`` acquired at retention time ``rt`` (minutes)."""
    return ScanInfoData(**{**info.__dict__, "rt": rt})


def _raster_with_reference(
    image_rts=(1.0, 2.0, 3.0), reference_rts=(0.5, 2.5), repeat=None
):
    """Function 0 rasters three pixels; function 1 is a lock-mass spot off it.

    ``repeat`` = (scan, rt) adds one more function-0 scan on the pixel of
    ``scan``, acquired at ``rt``.
    """
    scan_map = {}
    for scan, rt in enumerate(image_rts):
        scan_map[(0, scan)] = _at(_make_scan_info(scan / 10.0, 0.05), rt)
    if repeat is not None:
        of, rt = repeat
        scan_map[(0, len(image_rts))] = _at(_make_scan_info(of / 10.0, 0.05), rt)
    for scan, rt in enumerate(reference_rts):
        scan_map[(1, scan)] = _at(_make_scan_info(11.0, 4.4), rt)
    return _grid_from_scan_map(scan_map, functions=[0])


def _open_lock_mass_reader(
    mock_ml_cls, mock_build_grid, raw_dir, grid, lock_mass=None, n_image_scans=3
):
    reader, mock_ml = _open_reader(
        mock_ml_cls,
        mock_build_grid,
        raw_dir,
        grid,
        2,
        types={0: FunctionType.MS, 1: FunctionType.LOCKMASS},
        scans_per_function=n_image_scans,
    )
    mock_ml.get_lockmass_function.return_value = 1
    reader._lock_mass_option = lock_mass
    return reader, mock_ml


def _lmgt(raw_dir, factors=(0.99990, 0.99980), times=(0.5, 2.5)):
    lines = ["1", "526.5545,0.01"] + [f"{t},{f}" for t, f in zip(times, factors)]
    (raw_dir / "lmgt.inf").write_text("\n".join(lines) + "\n")


def _stored_mz(reader):
    return {coords[0]: mzs for coords, mzs, _ in reader.iter_spectra()}


class TestWatersLockMass:
    """Which correction the stored m/z carry, and that it reaches every read."""

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_a_saved_correction_is_kept_as_the_library_applied_it(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        _lmgt(mock_waters_data)
        reader, _ = _open_lock_mass_reader(
            mock_ml_cls, mock_build_grid, mock_waters_data, _raster_with_reference()
        )

        stored = _stored_mz(reader)

        # The library already applied it: nothing more is done.
        assert stored[0].tolist() == [100.0, 200.0]
        report = reader.lock_mass_report()
        assert report["corrected"] is True
        assert report["source"] == "lmgt.inf"
        reader.close()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_off_undoes_a_saved_correction(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        _lmgt(mock_waters_data)
        reader, _ = _open_lock_mass_reader(
            mock_ml_cls,
            mock_build_grid,
            mock_waters_data,
            _raster_with_reference(),
            lock_mass="off",
        )

        stored = _stored_mz(reader)

        # Scan 0 at 1.0 min: the library multiplied by 0.999875 (interpolated).
        assert stored[0] == pytest.approx(np.array([100.0, 200.0]) / 0.999875)
        report = reader.lock_mass_report()
        assert report["corrected"] is False
        assert report["undone"]["source"] == "lmgt.inf"
        reader.close()

    @patch("thyra.readers.waters.waters_reader.measure_lock_mass")
    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_a_reference_mz_corrects_every_scan_by_its_own_factor(
        self, mock_build_grid, mock_ml_cls, mock_measure, mock_waters_data
    ):
        from thyra.readers.waters.lockmass import LockMassCorrection

        mock_measure.return_value = LockMassCorrection(
            reference_mz=526.5545,
            tolerance_da=0.01,
            times_min=np.array([0.5, 2.5]),
            factors=np.array([0.99990, 0.99980]),
            source="computed",
        )
        reader, _ = _open_lock_mass_reader(
            mock_ml_cls,
            mock_build_grid,
            mock_waters_data,
            _raster_with_reference(),
            lock_mass=526.5545,
        )

        stored = _stored_mz(reader)

        assert mock_measure.call_args.args[2:] == (1, 526.5545)
        assert stored[0] == pytest.approx(np.array([100.0, 200.0]) * 0.999875)
        assert stored[2] == pytest.approx(np.array([100.0, 200.0]) * 0.99980)
        # The shared axis is built from the same corrected values.
        axis = reader.get_common_mass_axis()
        assert axis.min() == pytest.approx(100.0 * 0.99980)
        assert reader.lock_mass_report()["source"] == "computed"
        reader.close()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_a_reference_mz_without_reference_scans_is_refused(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        # Function 1 is the tail of a split raster, not a reference spot.
        scan_map = {(0, s): _make_scan_info(s / 10.0, 0.05) for s in range(3)}
        scan_map.update(
            {(1, s): _make_scan_info((3 + s) / 10.0, 0.05) for s in range(3)}
        )
        grid = _grid_from_scan_map(scan_map, functions=[0])
        reader, _ = _open_lock_mass_reader(
            mock_ml_cls, mock_build_grid, mock_waters_data, grid, lock_mass=526.5545
        )
        reader._use_centroid = False  # the tail is converted on a profile read

        with pytest.raises(ConversionRefused, match="no lock-mass function holding"):
            reader._ensure_initialized()
        reader.close()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_an_uncorrected_run_with_reference_scans_is_warned_about(
        self, mock_build_grid, mock_ml_cls, mock_waters_data, thyra_logs
    ):
        reader, _ = _open_lock_mass_reader(
            mock_ml_cls, mock_build_grid, mock_waters_data, _raster_with_reference()
        )

        with thyra_logs("thyra.readers", logging.WARNING) as records:
            reader._ensure_initialized()

        assert "without lock-mass correction" in records.text
        assert "--waters-lock-mass" in records.text
        reader.close()

    def test_a_bad_value_is_refused_at_construction(self, mock_waters_data):
        with pytest.raises(ConversionRefused, match="positive m/z"):
            WatersReader(mock_waters_data, lock_mass=-5.0)
        with pytest.raises(ConversionRefused, match="reference m/z or 'off'"):
            WatersReader(mock_waters_data, lock_mass="auto")


class TestWatersRepeatedPixels:
    """A pixel one function acquired twice (D85)."""

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_a_scan_cut_short_by_a_lock_mass_acquisition_is_left_out(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        # Scan 1 at 2.0 min, a lock-mass scan at 2.5, scan 3 on scan 1's
        # pixel at 3.5: scan 1 was cut short and acquired again.
        grid = _raster_with_reference(
            image_rts=(1.0, 2.0, 4.0), reference_rts=(2.5,), repeat=(1, 3.5)
        )
        reader, mock_ml = _open_lock_mass_reader(
            mock_ml_cls, mock_build_grid, mock_waters_data, grid, n_image_scans=4
        )

        spectra = list(reader.iter_spectra())

        assert len(spectra) == 3
        read = [call.args[1:3] for call in mock_ml.read_spectrum.call_args_list]
        assert (0, 1) not in read
        assert all(ints.tolist() == [1.0, 2.0] for _, _, ints in spectra)
        report = reader.repeated_pixels_report()
        assert report["interrupted_scans_left_out"] == [
            {"function": 0, "scan": 1, "pixel": (1, 0)}
        ]
        assert report["pixels_averaged"] == []
        reader.close()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_two_complete_scans_of_one_pixel_store_their_mean(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        # No lock-mass scan between scan 1 (2.0 min) and its repeat (2.1).
        grid = _raster_with_reference(
            image_rts=(1.0, 2.0, 4.0), reference_rts=(0.5,), repeat=(1, 2.1)
        )
        reader, _ = _open_lock_mass_reader(
            mock_ml_cls, mock_build_grid, mock_waters_data, grid, n_image_scans=4
        )

        spectra = list(reader.iter_spectra())

        on_pixel_1 = [ints for coords, _, ints in spectra if coords[0] == 1]
        assert [ints.tolist() for ints in on_pixel_1] == [[0.5, 1.0], [0.5, 1.0]]
        # Summed by the converter, they make the mean of the two scans.
        assert np.sum(on_pixel_1, axis=0).tolist() == [1.0, 2.0]
        report = reader.repeated_pixels_report()
        assert report["pixels_averaged"] == [
            {"function": 0, "scans": [1, 3], "pixel": (1, 0)}
        ]
        reader.close()

    @patch("thyra.readers.waters.waters_reader.MassLynxLib")
    @patch("thyra.readers.waters.waters_reader.build_imaging_grid")
    def test_the_metadata_records_both_decisions(
        self, mock_build_grid, mock_ml_cls, mock_waters_data
    ):
        _lmgt(mock_waters_data)
        grid = _raster_with_reference(
            image_rts=(1.0, 2.0, 4.0), reference_rts=(2.5,), repeat=(1, 3.5)
        )
        reader, _ = _open_lock_mass_reader(
            mock_ml_cls, mock_build_grid, mock_waters_data, grid, n_image_scans=4
        )
        reader._ensure_initialized()

        specific = reader._create_metadata_extractor()._extract_waters_specific()

        assert specific["lock_mass"]["corrected"] is True
        assert specific["lock_mass"]["source"] == "lmgt.inf"
        assert len(specific["repeated_pixels"]["interrupted_scans_left_out"]) == 1
        reader.close()

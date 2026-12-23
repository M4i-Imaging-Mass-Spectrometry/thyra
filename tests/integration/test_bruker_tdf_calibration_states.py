"""Which calibration Bruker's library applies, checked through the library itself.

Each test edits a copy of ``tests/data/fixtures/synthetic_tims.d`` (the
fixture stays as committed) and opens it through the bundled Bruker
library, so what the reader records is compared with what the library
actually did to the m/z and the 1/K0. Anywhere the library cannot be
loaded these tests skip rather than fail. Issue #518.
"""

from __future__ import annotations

import logging
import shutil
import sqlite3
from contextlib import closing
from ctypes import c_char_p, c_uint32, c_uint64
from pathlib import Path
from typing import Iterable

import numpy as np
import pytest
import spatialdata as sd

from thyra import convert_msi
from thyra.readers.bruker.timstof.timstof_reader import BrukerReader
from thyra.utils.bruker_exceptions import SDKError

pytestmark = pytest.mark.integration

FIXTURE = Path(__file__).resolve().parents[1] / "data" / "fixtures" / "synthetic_tims.d"

#: Moves the m/z of the fixture's only state by about +20 ppm, so whether
#: the library applied it shows in the m/z.
SHIFT_STATE_1 = "UPDATE FrameMzCalibration SET C1 = C1 * 1.00002"

#: Gives frame 6 a TIMS calibration row of its own in state 1, with the
#: kind of drift a real state shows between frames.
OWN_ROW_FOR_FRAME_6 = (
    "INSERT INTO TimsCalibration SELECT CalibrationState, 2, ModelType, C0, C1, "
    "C2, C3, C4, C5, C6 * 1.007, C7 * 1.007, C8, C9 FROM TimsCalibration "
    "WHERE Id = 1",
    "UPDATE TimsCalibrationMapping SET TimsCalibrationId = 2 WHERE FrameId = 6",
)

#: A second state, a copy of the first that moves m/z by about +20 ppm.
SECOND_STATE = (
    "INSERT INTO CalibrationState VALUES "
    "(2, 'k2', '2026-03-01T00:00:00+00:00', 'RecalTool', NULL, NULL, 1)",
    "INSERT INTO DigitizerConstants SELECT 2, DigitizerTimebase, DigitizerDelay "
    "FROM DigitizerConstants WHERE CalibrationState = 1",
    "INSERT INTO FrameMzCalibration SELECT 2, Id, ModelType, C0, C1 * 1.00002, "
    "C2, C3, C4 FROM FrameMzCalibration WHERE CalibrationState = 1",
    "INSERT INTO FrameMzCalibrationMapping SELECT 2, FrameId, FrameMzCalibrationId "
    "FROM FrameMzCalibrationMapping WHERE CalibrationState = 1",
    "INSERT INTO TimsCalibration SELECT 2, Id, ModelType, C0, C1, C2, C3, C4, C5, "
    "C6, C7, C8, C9 FROM TimsCalibration WHERE CalibrationState = 1",
    "INSERT INTO TimsCalibrationMapping SELECT 2, FrameId, TimsCalibrationId "
    "FROM TimsCalibrationMapping WHERE CalibrationState = 1",
)


def _copy(tmp_path: Path, statements: Iterable[str] = ()) -> Path:
    """A copy of the fixture with ``statements`` run on its calibration.sqlite."""
    data_path = tmp_path / "copy.d"
    shutil.copytree(FIXTURE, data_path)
    with closing(sqlite3.connect(data_path / "calibration.sqlite")) as conn:
        for statement in statements:
            conn.execute(statement)
        conn.commit()
    return data_path


def _open(data_path: Path, use_recalibrated_state: bool = True) -> BrukerReader:
    try:
        return BrukerReader(
            data_path,
            tdf_spectrum="scan_sum",
            use_recalibrated_state=use_recalibrated_state,
        )
    except (SDKError, OSError) as exc:  # the vendor library is not loadable here
        pytest.skip(f"Bruker library not loadable on this platform: {exc}")


def _first_mz(data_path: Path, use_recalibrated_state: bool) -> np.ndarray:
    with _open(data_path, use_recalibrated_state) as reader:
        return reader._read_frame_spectrum(1)[0]


def _ppm(on: np.ndarray, off: np.ndarray) -> float:
    return float(np.median(on / off - 1.0) * 1e6)


class TestTheOptionReachesTheLibrary:
    def test_the_m_z_differ_with_the_option_on_and_off(self, tmp_path):
        """Fails when the option stops reaching the library's open call (F95)."""
        data_path = _copy(tmp_path, [SHIFT_STATE_1])

        on, off = _first_mz(data_path, True), _first_mz(data_path, False)

        assert _ppm(on, off) == pytest.approx(20.0, abs=0.5)


class TestTheStateThatIsApplied:
    def test_a_state_mapping_one_frame_too_few_is_not_named(self, tmp_path):
        """The library skips it, so the store names the analysis database (F35)."""
        data_path = _copy(
            tmp_path,
            [SHIFT_STATE_1, "DELETE FROM FrameMzCalibrationMapping WHERE FrameId = 6"],
        )

        with _open(data_path) as reader:
            on = reader._read_frame_spectrum(1)[0]
            applied = reader.get_applied_mz_calibration()
            metadata = reader._calibration_metadata
        off = _first_mz(data_path, False)

        assert _ppm(on, off) == pytest.approx(0.0, abs=0.01)
        assert applied == {
            "use_recalibrated_state": True,
            "calibration": "analysis.tdf",
        }
        assert metadata["calibration_id"] is None
        assert metadata["latest_calibration_id"] == 1

    def test_a_newest_state_that_does_not_map_falls_back_to_the_one_before(
        self, tmp_path
    ):
        data_path = _copy(
            tmp_path,
            [
                *SECOND_STATE,
                "DELETE FROM FrameMzCalibrationMapping "
                "WHERE CalibrationState = 2 AND FrameId = 6",
                "UPDATE FrameMzCalibration SET C1 = C1 * 1.00001 "
                "WHERE CalibrationState = 1",
            ],
        )

        with _open(data_path) as reader:
            on = reader._read_frame_spectrum(1)[0]
            applied = reader.get_applied_mz_calibration()
            metadata = reader._calibration_metadata
        off = _first_mz(data_path, False)

        # State 1's +10 ppm, not state 2's +20 ppm.
        assert _ppm(on, off) == pytest.approx(10.0, abs=0.5)
        assert applied["calibration_state_id"] == 1
        assert metadata["calibration_id"] == 1
        assert metadata["latest_calibration_id"] == 2

    def test_a_missing_calibration_info_table_costs_only_the_version(self, tmp_path):
        """F37: the state is still named, and its m/z are applied."""
        data_path = _copy(tmp_path, [*SECOND_STATE, "DROP TABLE CalibrationInfo"])

        with _open(data_path) as reader:
            on = reader._read_frame_spectrum(1)[0]
            applied = reader.get_applied_mz_calibration()
            metadata = reader._calibration_metadata
        off = _first_mz(data_path, False)

        assert _ppm(on, off) == pytest.approx(20.0, abs=0.5)
        assert applied["calibration_state_id"] == 2
        assert metadata["calibration_id"] == 2
        assert metadata["calibration_software_version"] is None
        assert metadata["recalibrated"] is True
        assert metadata["num_calibration_versions"] == 2

    def test_a_file_with_no_state_names_the_analysis_database(self, tmp_path):
        """F61: the library applies the analysis database's, which is known."""
        data_path = _copy(tmp_path, [SHIFT_STATE_1, "DELETE FROM CalibrationState"])

        with _open(data_path) as reader:
            on = reader._read_frame_spectrum(1)[0]
            applied = reader.get_applied_mz_calibration()
        off = _first_mz(data_path, False)

        assert _ppm(on, off) == pytest.approx(0.0, abs=0.01)
        assert applied == {
            "use_recalibrated_state": True,
            "calibration": "analysis.tdf",
        }

    def test_the_library_agrees_with_the_state_named(self, tmp_path):
        data_path = _copy(tmp_path, [*SECOND_STATE])

        with _open(data_path) as reader:
            assert reader.sdk.has_recalibrated_state(reader.handle) is True
            assert reader._calibration_metadata["calibration_id"] == 2
        with _open(data_path, use_recalibrated_state=False) as reader:
            assert reader.sdk.has_recalibrated_state(reader.handle) is False
            assert reader._calibration_metadata["calibration_id"] is None


class TestEachFrameTakesItsOwnMobility:
    """F14: a state that calibrates frames apart gives each frame its own 1/K0."""

    def test_a_frame_with_its_own_row_takes_its_own_1_over_k0(self, tmp_path):
        data_path = _copy(tmp_path, OWN_ROW_FOR_FRAME_6)

        with _open(data_path) as reader:
            axis = reader.get_mobility_axis().values
            frames = {frame.frame_id: frame for frame in reader.iter_frame_scans()}
            own = reader.sdk.scannum_to_oneoverk0(
                reader.handle, 6, np.arange(axis.size, dtype=np.float64)
            )
            first = reader.sdk.scannum_to_oneoverk0(
                reader.handle, 1, np.arange(axis.size, dtype=np.float64)
            )
            sixth = frames[6].mobility_points()
            one = frames[1].mobility_points()
            span = reader.get_mobility_value_range()

        assert not np.allclose(own, axis)
        np.testing.assert_array_equal(sixth[1], own[frames[6].scans])
        np.testing.assert_array_equal(one[1], first[frames[1].scans])
        np.testing.assert_array_equal(first, axis)
        # The range covers frame 6's ramp too, so no point is binned past an edge.
        assert span[0] <= own.min() and span[1] >= own.max()
        assert span[0] <= axis.min() and span[1] >= axis.max()

    def test_the_iterator_and_the_frame_records_agree(self, tmp_path):
        data_path = _copy(tmp_path, OWN_ROW_FOR_FRAME_6)

        with _open(data_path) as reader:
            from_records = {
                frame.coords: frame.mobility_points()[1]
                for frame in reader.iter_frame_scans()
            }
            from_iterator = {
                coords: mobility
                for coords, _mz, mobility, _i in reader.iter_mobility_spectra()
            }

        assert from_records.keys() == from_iterator.keys()
        for coords, mobility in from_records.items():
            np.testing.assert_array_equal(mobility, from_iterator[coords])

    def test_with_the_option_off_the_analysis_row_applies_to_every_frame(
        self, tmp_path
    ):
        data_path = _copy(tmp_path, OWN_ROW_FOR_FRAME_6)

        with _open(data_path, use_recalibrated_state=False) as reader:
            axis = reader.get_mobility_axis().values
            sixth = next(f for f in reader.iter_frame_scans() if f.frame_id == 6)
            mobility = sixth.mobility_points()[1]
            assert not reader._mobility_calibrated_per_frame()

        np.testing.assert_array_equal(mobility, axis[sixth.scans])

    def test_the_fixture_as_committed_keeps_one_axis(self):
        """One row for every frame: nothing is converted per frame."""
        with _open(FIXTURE) as reader:
            assert not reader._mobility_calibrated_per_frame()
            assert reader.get_mobility_value_range() == (
                float(reader.get_mobility_axis().values.min()),
                float(reader.get_mobility_axis().values.max()),
            )


class TestTheRecordedTimsCalibration:
    """F36: the block names the row the library applied to the axis frame."""

    def test_it_follows_the_option(self, tmp_path):
        data_path = _copy(
            tmp_path, ["UPDATE TimsCalibration SET C6 = C6 * 1.02, C7 = C7 + 3.0"]
        )
        with closing(sqlite3.connect(data_path / "calibration.sqlite")) as conn:
            state_c6_c7 = conn.execute("SELECT C6, C7 FROM TimsCalibration").fetchone()
        with closing(sqlite3.connect(data_path / "analysis.tdf")) as conn:
            analysis_c6_c7 = conn.execute(
                "SELECT C6, C7 FROM TimsCalibration"
            ).fetchone()

        with _open(data_path) as reader:
            on = reader.get_mobility_axis()
        with _open(data_path, use_recalibrated_state=False) as reader:
            off = reader.get_mobility_axis()

        assert tuple(on.calibration["coefficients"][6:8]) == pytest.approx(
            state_c6_c7, rel=1e-15
        )
        assert on.calibration["stored_in"] == "calibration.sqlite"
        assert on.calibration["calibration_state_id"] == 1
        assert on.calibration["frame_id"] == 1
        assert tuple(off.calibration["coefficients"][6:8]) == pytest.approx(
            analysis_c6_c7, rel=1e-15
        )
        assert off.calibration["stored_in"] == "analysis.tdf"
        assert "calibration_state_id" not in off.calibration
        assert on.values[0] != off.values[0]

    def test_it_counts_the_rows_the_frames_take(self, tmp_path):
        data_path = _copy(tmp_path, OWN_ROW_FOR_FRAME_6)

        with _open(data_path) as reader:
            assert reader.get_mobility_axis().calibration["n_frame_calibrations"] == 2
        with _open(FIXTURE) as reader:
            assert reader.get_mobility_axis().calibration["n_frame_calibrations"] == 1


#: The fixture's reference pressure and factor (``CalibrationInfo``), and the
#: pressure its frames were given.
REFERENCE_PRESSURE, PRESSURE_FACTOR, FRAME_PRESSURE = 2.713167, 50.0, 2.7


def _compensated(pressure: float) -> float:
    """What the acquisition software multiplies C6 and C7 by at ``pressure``."""
    return 1.0 / (1.0 + PRESSURE_FACTOR / 100.0 * (REFERENCE_PRESSURE - pressure))


def _library_one_over_k0(
    data_path: Path, strategy: int, n_scans: int, frame_id: int = 1
) -> np.ndarray:
    """1/K0 of a frame as the library compensates it, without a state.

    ``tims_open_v2`` takes the strategy: 0 none, 1 one for the analysis,
    2 one per frame.
    """
    with _open(data_path, use_recalibrated_state=False) as reader:
        sdk = reader.sdk
        dll = sdk.dll_manager.dll
        dll.tims_open_v2.argtypes = [c_char_p, c_uint32, c_uint32]
        dll.tims_open_v2.restype = c_uint64
        handle = dll.tims_open_v2(str(data_path).encode("utf-8"), 0, strategy)
        assert handle
        try:
            return sdk.scannum_to_oneoverk0(
                handle, frame_id, np.arange(n_scans, dtype=np.float64)
            )
        finally:
            dll.tims_close(handle)


class TestTheRecordedPressureCompensation:
    """D97: the block says whether the 1/K0 allow for the tunnel pressure."""

    def _axis(self, data_path: Path, use_recalibrated_state: bool = True):
        with _open(data_path, use_recalibrated_state) as reader:
            return reader.get_mobility_axis()

    def test_a_state_that_follows_the_pressure_is_per_frame(self, tmp_path):
        scale = _compensated(FRAME_PRESSURE)
        data_path = _copy(
            tmp_path,
            [f"UPDATE TimsCalibration SET C6 = C6 * {scale!r}, C7 = C7 * {scale!r}"],
        )

        axis = self._axis(data_path)

        assert axis.calibration["pressure_compensation"] == "per_frame"
        np.testing.assert_allclose(
            axis.values,
            _library_one_over_k0(data_path, 2, len(axis.values)),
            rtol=1e-9,
        )

    def test_without_a_state_there_is_none(self, tmp_path):
        data_path = _copy(tmp_path)

        axis = self._axis(data_path, use_recalibrated_state=False)

        assert axis.calibration["pressure_compensation"] == "none"
        np.testing.assert_array_equal(
            axis.values, _library_one_over_k0(data_path, 0, len(axis.values))
        )
        assert not np.allclose(
            axis.values,
            _library_one_over_k0(data_path, 2, len(axis.values)),
            rtol=1e-4,
        )

    def test_a_state_that_leaves_the_rows_alone_is_none(self):
        assert self._axis(FIXTURE).calibration["pressure_compensation"] == "none"

    def test_a_state_with_another_mobility_calibration_is_not_named(self, tmp_path):
        data_path = _copy(tmp_path, ["UPDATE TimsCalibration SET C6 = C6 * 1.02"])

        assert "pressure_compensation" not in self._axis(data_path).calibration


class TestAFolderWithoutAState:
    """D97: the library corrects 1/K0 when no calibration.sqlite does."""

    def _without_state(self, tmp_path: Path, *analysis: str) -> Path:
        data_path = _copy(tmp_path)
        (data_path / "calibration.sqlite").unlink()
        with closing(sqlite3.connect(data_path / "analysis.tdf")) as conn:
            for statement in analysis:
                conn.execute(statement)
            conn.commit()
        return data_path

    def test_each_frame_is_corrected_for_its_own_pressure(self, tmp_path):
        data_path = self._without_state(
            tmp_path, "UPDATE Frames SET Pressure = 2.7 - 0.01 * Id"
        )

        with _open(data_path) as reader:
            axis = reader.get_mobility_axis()
            n_scans = len(axis.values)
            frames = {
                frame: reader._frame_mobility_values(frame, axis.values, n_scans)
                for frame in (1, 6)
            }
            lower, upper = reader.get_mobility_value_range()

        assert axis.calibration["pressure_compensation"] == "per_frame"
        assert axis.calibration["stored_in"] == "analysis.tdf"
        for frame, values in frames.items():
            np.testing.assert_array_equal(
                values, _library_one_over_k0(data_path, 2, n_scans, frame)
            )
            np.testing.assert_allclose(
                values,
                _library_one_over_k0(data_path, 0, n_scans, frame)
                / _compensated(2.7 - 0.01 * frame),
                rtol=1e-12,
            )
        assert lower <= frames[1].min() and frames[6].max() <= upper

    def test_the_m_z_do_not_move(self, tmp_path):
        data_path = self._without_state(tmp_path)
        np.testing.assert_array_equal(
            _first_mz(data_path, True), _first_mz(data_path, False)
        )

    def test_without_the_recalibrated_state_nothing_is_corrected(self, tmp_path):
        data_path = self._without_state(tmp_path)
        with _open(data_path, use_recalibrated_state=False) as reader:
            axis = reader.get_mobility_axis()
        assert axis.calibration["pressure_compensation"] == "none"
        np.testing.assert_array_equal(
            axis.values, _library_one_over_k0(data_path, 0, len(axis.values))
        )

    @pytest.mark.parametrize(
        "statement",
        [
            "DROP TABLE CalibrationInfo",
            "DELETE FROM CalibrationInfo "
            "WHERE KeyName = 'MobilitiyPressureCompensationFactor'",
            "UPDATE Frames SET Pressure = 0 WHERE Id = 3",
        ],
        ids=["no CalibrationInfo", "no factor", "pressure 0"],
    )
    def test_an_incomplete_record_opens_uncorrected(
        self, tmp_path, statement, thyra_logs
    ):
        """The library fails, crashes or misreads these when asked to correct."""
        data_path = self._without_state(tmp_path, statement)
        with thyra_logs("thyra", logging.WARNING) as records:
            with _open(data_path) as reader:
                axis = reader.get_mobility_axis()
                assert not reader._mobility_calibrated_per_frame()
        assert axis.calibration["pressure_compensation"] == "none"
        assert self._said(records) == 1

    @staticmethod
    def _said(records) -> int:
        return sum("1/K0 is not corrected" in r.getMessage() for r in records)

    @pytest.mark.parametrize("option", [True, False])
    def test_nothing_is_said_of_a_sound_record_or_with_the_option_off(
        self, tmp_path, option, thyra_logs
    ):
        broken = () if option else ("UPDATE Frames SET Pressure = 0 WHERE Id = 3",)
        data_path = self._without_state(tmp_path, *broken)
        with thyra_logs("thyra", logging.WARNING) as records:
            with _open(data_path, use_recalibrated_state=option):
                pass
        assert self._said(records) == 0

    def test_each_polarity_takes_its_own_reference(self, tmp_path):
        data_path = self._without_state(
            tmp_path,
            "INSERT INTO CalibrationInfo SELECT '-', KeyName, "
            "CASE KeyName WHEN 'MobilitiyReferencePressure' THEN '2.8' "
            "ELSE Value END FROM CalibrationInfo WHERE KeyName LIKE 'Mobilitiy%'",
            "UPDATE Frames SET Polarity = '-' WHERE Id > 3",
        )
        with _open(data_path) as reader:
            axis = reader.get_mobility_axis()
            negative = reader._frame_mobility_values(6, axis.values, len(axis.values))
        plain = _library_one_over_k0(data_path, 0, len(axis.values))
        assert negative / plain == pytest.approx(1.0 + 0.5 * (2.8 - 2.7), rel=1e-12)
        assert axis.values / plain == pytest.approx(1.0 / _compensated(2.7), rel=1e-12)

    def test_an_applied_state_is_taken_as_it_is(self, tmp_path):
        """The fixture's state leaves 1/K0 uncorrected, and so must Thyra."""
        data_path = _copy(tmp_path)
        with closing(sqlite3.connect(data_path / "analysis.tdf")) as conn:
            conn.execute("UPDATE Frames SET Pressure = 2.7 - 0.01 * Id")
            conn.commit()
        with _open(data_path) as reader:
            axis = reader.get_mobility_axis()
            last = reader._frame_mobility_values(6, axis.values, len(axis.values))
        plain = _library_one_over_k0(data_path, 0, len(axis.values))
        assert axis.calibration["pressure_compensation"] == "none"
        np.testing.assert_array_equal(axis.values, plain)
        np.testing.assert_array_equal(last, plain)

    def test_the_vendor_centroids_do_not_move(self, tmp_path):
        data_path = self._without_state(tmp_path)
        spectra = []
        for option in (True, False):
            with BrukerReader(
                data_path,
                tdf_spectrum="vendor_centroid",
                use_recalibrated_state=option,
            ) as reader:
                spectra.append(reader._read_frame_spectrum(1))
        for corrected, uncorrected in zip(*spectra):
            np.testing.assert_array_equal(corrected, uncorrected)

    def test_a_store_moves_in_mobility_only(self, tmp_path):
        """Grid, heatmap and CCS follow 1/K0; the summed table stays."""
        data_path = self._without_state(tmp_path)
        tables = {}
        for option in (True, False):
            output = tmp_path / f"{option}.zarr"
            assert convert_msi(
                str(data_path),
                str(output),
                mobility_grid=True,
                reader_options={"use_recalibrated_state": option},
            )
            tables[option] = sd.read_zarr(output).tables
        summed, grid = "msi_dataset_z0", "msi_dataset_z0_mobility"

        def _axis(option):
            return tables[option][summed].uns["mobility_axis"]

        assert _axis(True)["calibration"]["pressure_compensation"] == "per_frame"
        assert _axis(False)["calibration"]["pressure_compensation"] == "none"
        corrected, plain = tables[True][summed], tables[False][summed]
        np.testing.assert_array_equal(corrected.X.toarray(), plain.X.toarray())
        np.testing.assert_array_equal(corrected.var["mz"], plain.var["mz"])

        # Every frame sits at one pressure, so one factor moves everything.
        factor = 1.0 / _compensated(FRAME_PRESSURE)
        for name in ("mobility", "ccs"):
            np.testing.assert_allclose(
                tables[True][grid].var[name],
                tables[False][grid].var[name] * factor,
                rtol=1e-6,
            )
        np.testing.assert_allclose(
            corrected.uns["mobility_heatmap"]["mobility_edges"],
            plain.uns["mobility_heatmap"]["mobility_edges"] * factor,
            rtol=1e-6,
        )

    def test_a_store_gives_each_pixel_its_own_frame_s_correction(self, tmp_path):
        """Frames at different pressures, in a written store."""
        data_path = self._without_state(
            tmp_path, "UPDATE Frames SET Pressure = 2.7 - 0.03 * Id"
        )
        means = {}
        for option in (True, False):
            output = tmp_path / f"{option}.zarr"
            assert convert_msi(
                str(data_path),
                str(output),
                mobility_grid=True,
                reader_options={"use_recalibrated_state": option},
            )
            grid = sd.read_zarr(output).tables["msi_dataset_z0_mobility"]
            counts = grid.X.toarray()
            means[option] = counts @ grid.var["mobility"].to_numpy() / counts.sum(1)
        frames = grid.obs["acquisition_order"].to_numpy()
        assert sorted(frames) == list(range(1, 7))
        expected = 1.0 / np.array([_compensated(2.7 - 0.03 * f) for f in frames])
        # The corrections are 0.015 apart; a mobility channel is a third of that.
        np.testing.assert_allclose(means[True] / means[False], expected, atol=0.004)

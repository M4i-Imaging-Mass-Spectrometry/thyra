"""Telling whether a timsTOF file's 1/K0 allow for the tunnel pressure (D97).

The rule itself, on made-up coefficients, and the reader's two databases
read without the Bruker library. The library's own answer is compared in
``tests/integration/test_bruker_tdf_calibration_states.py``.
"""

from __future__ import annotations

import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from thyra.readers.bruker.timstof.timstof_reader import (
    BrukerReader,
    pressure_correction_is_sound,
    pressure_record_flaw,
    rows_follow_pressure,
)

FIXTURE = Path(__file__).resolve().parents[2] / "data" / "fixtures" / "synthetic_tims.d"

REFERENCE, FACTOR = 2.7, 50.0
#: Two frames at two pressures: a model type, one coefficient that never
#: moves (NULL in the database for the second frame's twin), and C6, C7.
STORED = np.array([[2.0, np.nan, 0.06, 129.0], [2.0, np.nan, 0.06, 129.0]])
SCALED = np.array([False, False, True, True])
PRESSURES = np.array([2.60, 2.65])


def _divisors(pressures: np.ndarray, factor: float = FACTOR) -> np.ndarray:
    return 1.0 + factor / 100.0 * (REFERENCE - pressures)


def _scaled(pressures: np.ndarray) -> np.ndarray:
    applied = STORED.copy()
    applied[:, 2:] /= _divisors(pressures)[:, np.newaxis]
    return applied


def _rule(applied: np.ndarray, divisors: np.ndarray = _divisors(PRESSURES)) -> bool:
    return rows_follow_pressure(STORED, applied, divisors, SCALED)


class TestTheRule:
    def test_rows_scaled_by_each_frame_s_pressure(self):
        assert _rule(_scaled(PRESSURES))

    def test_one_factor_for_two_pressures(self):
        assert not _rule(_scaled(np.array([2.60, 2.60])))

    def test_another_coefficient_moved_too(self):
        applied = _scaled(PRESSURES)
        applied[:, 0] = 3.0
        assert not _rule(applied)

    def test_a_divisor_that_is_not_known(self):
        assert not _rule(_scaled(PRESSURES), _divisors(np.array([2.60, np.nan])))

    def test_a_formula_that_moves_nothing_explains_nothing(self):
        """A factor of 0 predicts unchanged rows: rounding is not a correction."""
        applied = STORED * np.array([1.0, 1.0, 1.0 + 5e-7, 1.0 + 5e-7])
        assert not _rule(applied, _divisors(PRESSURES, factor=0.0))


class TestWhenTheLibraryIsAsked:
    @pytest.mark.parametrize(
        "divisors, sound",
        [
            ([1.02, 1.03], True),
            ([0.99, 1.0], True),
            ([1.0, 1.0], False),
            ([1.02, np.nan], False),
            ([1.02, 2.36], False),
            ([], False),
        ],
        ids=[
            "corrections",
            "one frame at the reference",
            "nothing to correct",
            "a frame without a pressure",
            "a gauge that read 0",
            "no frames",
        ],
    )
    def test_only_for_a_sound_record(self, divisors, sound):
        assert pressure_correction_is_sound(np.array(divisors)) is sound

    @pytest.mark.parametrize(
        "divisors, flaw",
        [
            (None, "no usable record"),
            ([1.02, np.nan, np.nan], "2 of 3 frames"),
            ([1.02, 2.36], "by 136%"),
            ([1.02, 1.03], None),
            ([1.0, 1.0], None),
        ],
        ids=["unreadable", "missing", "too large", "sound", "nothing to correct"],
    )
    def test_a_flaw_is_named(self, divisors, flaw):
        found = pressure_record_flaw(None if divisors is None else np.array(divisors))
        assert found is None if flaw is None else flaw in found


#: Edits of ``analysis.tdf`` after which the library cannot be trusted with
#: the correction.
INCOMPLETE = {
    "no pressure column": "ALTER TABLE Frames DROP COLUMN Pressure",
    "no CalibrationInfo": "DROP TABLE CalibrationInfo",
    "no reference": "DELETE FROM CalibrationInfo "
    "WHERE KeyName = 'MobilitiyReferencePressure'",
    "no factor": "DELETE FROM CalibrationInfo "
    "WHERE KeyName = 'MobilitiyPressureCompensationFactor'",
    "reference not a number": "UPDATE CalibrationInfo SET Value = 'n/a' "
    "WHERE KeyName = 'MobilitiyReferencePressure'",
    "one pressure missing": "UPDATE Frames SET Pressure = NULL WHERE Id = 3",
    "one pressure 0": "UPDATE Frames SET Pressure = 0 WHERE Id = 3",
    "another polarity": "UPDATE Frames SET Polarity = '-'",
}


class TestTheReader:
    """The two databases, read with ``metadata_only`` (no Bruker library)."""

    def _recorded(self, data_path: Path, **options) -> dict:
        with BrukerReader(data_path, metadata_only=True, **options) as reader:
            return reader.get_mobility_axis().calibration

    def _copy(self, tmp_path: Path, analysis=(), state=()) -> Path:
        data_path = tmp_path / "copy.d"
        tmp_path.mkdir(exist_ok=True)
        shutil.copytree(FIXTURE, data_path)
        for name, statements in (
            ("analysis.tdf", analysis),
            ("calibration.sqlite", state),
        ):
            with closing(sqlite3.connect(data_path / name)) as conn:
                for statement in statements:
                    conn.execute(statement)
                conn.commit()
        return data_path

    #: The fixture's frames sit at 2.7, its reference at 2.713167.
    SCALE = 1.0 / (1.0 + 0.5 * (2.713167 - 2.7))
    COMPENSATED = f"UPDATE TimsCalibration SET C6 = C6 * {SCALE}, C7 = C7 * {SCALE}"

    def test_a_compensated_state(self, tmp_path):
        data_path = self._copy(tmp_path, state=[self.COMPENSATED])
        assert self._recorded(data_path)["pressure_compensation"] == "per_frame"

    def test_the_same_file_without_its_state(self, tmp_path):
        data_path = self._copy(tmp_path, state=[self.COMPENSATED])
        calibration = self._recorded(data_path, use_recalibrated_state=False)
        assert calibration["pressure_compensation"] == "none"

    def test_a_file_that_has_no_state(self, tmp_path):
        data_path = self._copy(tmp_path)
        (data_path / "calibration.sqlite").unlink()
        assert self._recorded(data_path)["pressure_compensation"] == "per_frame"
        uncorrected = self._recorded(data_path, use_recalibrated_state=False)
        assert uncorrected["pressure_compensation"] == "none"

    @pytest.mark.parametrize("analysis", INCOMPLETE.values(), ids=INCOMPLETE)
    def test_no_state_and_an_incomplete_record(self, tmp_path, analysis):
        """The library is not asked: it fails, crashes or half corrects these."""
        data_path = self._copy(tmp_path, analysis=[analysis])
        (data_path / "calibration.sqlite").unlink()
        assert self._recorded(data_path)["pressure_compensation"] == "none"

    @pytest.mark.parametrize(
        "analysis",
        [
            "ALTER TABLE Frames DROP COLUMN Pressure",
            "DELETE FROM CalibrationInfo",
            "UPDATE Frames SET Pressure = NULL WHERE Id = 1",
        ],
        ids=["no pressure column", "no reference", "one pressure missing"],
    )
    def test_a_file_that_does_not_say_enough(self, tmp_path, analysis):
        data_path = self._copy(tmp_path, analysis=[analysis], state=[self.COMPENSATED])
        calibration = self._recorded(data_path)
        assert "pressure_compensation" not in calibration
        assert calibration["stored_in"] == "calibration.sqlite"

    @pytest.mark.parametrize(
        "analysis",
        [
            "ALTER TABLE Frames DROP COLUMN Pressure",
            "DROP TABLE CalibrationInfo",
            "UPDATE CalibrationInfo SET Value = 'n/a' "
            "WHERE KeyName = 'MobilitiyReferencePressure'",
        ],
        ids=["no pressure column", "no CalibrationInfo", "reference not a number"],
    )
    def test_unchanged_rows_need_no_pressure(self, tmp_path, analysis):
        data_path = self._copy(tmp_path, analysis=[analysis])
        assert self._recorded(data_path)["pressure_compensation"] == "none"

    #: Frame 6 at 2.6 with a row of its own, the others at the fixture's 2.7.
    LOW = 1.0 / (1.0 + 0.5 * (2.713167 - 2.6))
    TWO_ROWS = (
        "INSERT INTO TimsCalibration SELECT CalibrationState, 2, ModelType, C0, "
        f"C1, C2, C3, C4, C5, C6 * {LOW}, C7 * {LOW}, C8, C9 FROM TimsCalibration "
        "WHERE Id = 1",
        f"{COMPENSATED} WHERE Id = 1",
        "UPDATE TimsCalibrationMapping SET TimsCalibrationId = 2 WHERE FrameId = 6",
    )

    def test_each_frame_is_held_to_its_own_row_and_pressure(self, tmp_path):
        data_path = self._copy(
            tmp_path / "a",
            analysis=["UPDATE Frames SET Pressure = 2.6 WHERE Id = 6"],
            state=self.TWO_ROWS,
        )
        calibration = self._recorded(data_path)
        assert calibration["pressure_compensation"] == "per_frame"
        assert calibration["n_frame_calibrations"] == 2

        # The same rows, with the low pressure on another frame.
        data_path = self._copy(
            tmp_path / "b",
            analysis=["UPDATE Frames SET Pressure = 2.6 WHERE Id = 5"],
            state=self.TWO_ROWS,
        )
        assert "pressure_compensation" not in self._recorded(data_path)

    def test_only_the_applied_state_s_rows_count(self, tmp_path):
        """State 2 is compensated and applied; state 1 is not."""
        copies = (
            ("DigitizerConstants", "DigitizerTimebase, DigitizerDelay"),
            ("FrameMzCalibration", "Id, ModelType, C0, C1, C2, C3, C4"),
            ("FrameMzCalibrationMapping", "FrameId, FrameMzCalibrationId"),
            (
                "TimsCalibration",
                "Id, ModelType, C0, C1, C2, C3, C4, C5, C6, C7, C8, C9",
            ),
            ("TimsCalibrationMapping", "FrameId, TimsCalibrationId"),
        )
        data_path = self._copy(
            tmp_path,
            state=[
                "INSERT INTO CalibrationState VALUES (2, 'k2', "
                "'2026-03-01T00:00:00+00:00', 'RecalTool', NULL, NULL, 1)",
                *(
                    f"INSERT INTO {table} SELECT 2, {columns} FROM {table} "
                    "WHERE CalibrationState = 1"
                    for table, columns in copies
                ),
                f"{self.COMPENSATED} WHERE CalibrationState = 2",
            ],
        )
        calibration = self._recorded(data_path)
        assert calibration["calibration_state_id"] == 2
        assert calibration["pressure_compensation"] == "per_frame"

    def test_the_reference_of_another_polarity_does_not_count(self, tmp_path):
        data_path = self._copy(
            tmp_path,
            analysis=["UPDATE Frames SET Polarity = '-'"],
            state=[self.COMPENSATED],
        )
        assert "pressure_compensation" not in self._recorded(data_path)

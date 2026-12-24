"""TSF line spectra read without Bruker's library (D98)."""

import sqlite3
from contextlib import closing
from unittest.mock import patch

import numpy as np
import pytest

from tests.fixtures.synthetic_tsf import planted_spectra, write_tsf
from thyra.readers.bruker.timstof import tsf_blocks
from thyra.readers.bruker.timstof.timstof_reader import BrukerReader
from thyra.readers.bruker.timstof.tsf_blocks import TsfBlocks, UnsupportedTsf
from thyra.utils.bruker_exceptions import DataError, SDKError

STATE = (311.0, 154390.0, 0.0, 0.0, 0.0)


@pytest.fixture
def spectra():
    return planted_spectra()


def _same(read, planted):
    mzs, intensities = read
    np.testing.assert_allclose(mzs, planted[0], rtol=1e-12)
    np.testing.assert_array_equal(intensities, planted[1])


def _refuse_the_library():
    return patch.object(
        BrukerReader, "_initialize_sdk", side_effect=AssertionError("library loaded")
    )


@pytest.mark.parametrize("state", [None, STATE, (311.0, 154390.0, -0.004, 1e-6, 0.01)])
def test_the_planted_spectra_come_back(tmp_path, spectra, state):
    folder = write_tsf(tmp_path / "a.d", spectra, state=state)
    blocks = TsfBlocks(folder, None if state is None else 1)
    for frame, planted in enumerate(spectra, start=1):
        _same(blocks.read(frame), planted)


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("batch", [1, 5, 2048])
def test_the_stream_keeps_the_order_asked_for(tmp_path, spectra, threads, batch):
    blocks = TsfBlocks(write_tsf(tmp_path / "a.d", spectra), None)
    ids = [3, 4, 5, 6, 12, 1, 2, 9]
    with patch.object(tsf_blocks, "BATCH_SPECTRA", batch):
        streamed = list(blocks.stream(ids, threads))
    assert [frame for frame, _ in streamed] == ids
    for frame, read in streamed:
        _same(read, spectra[frame - 1])


def test_a_damaged_block_costs_one_spectrum(tmp_path, spectra):
    folder = write_tsf(tmp_path / "a.d", spectra)
    with closing(sqlite3.connect(folder / "analysis.tsf")) as conn:
        (at,) = conn.execute("SELECT TimsId FROM Frames WHERE Id = 7").fetchone()
    with open(folder / "analysis.tsf_bin", "r+b") as file:
        file.seek(at + 8)
        file.write(bytes(30))
    streamed = dict(TsfBlocks(folder, None).stream(range(1, 13)))
    assert isinstance(streamed.pop(7), DataError)
    for frame, read in streamed.items():
        _same(read, spectra[frame - 1])


def test_a_frame_that_does_not_exist_is_named(tmp_path, spectra):
    blocks = TsfBlocks(write_tsf(tmp_path / "a.d", spectra), None)
    with pytest.raises(DataError, match="Frame 99"):
        blocks.read(99)


@pytest.mark.parametrize(
    "change, reason",
    [
        ({"model": 2}, "model 2"),
        ({"metadata": {"TimsCompressionType": "1"}}, "TimsCompressionType is 1"),
        ({"metadata": {"HasLineSpectraPeakWidth": "1"}}, "HasLineSpectraPeakWidth"),
    ],
)
def test_a_file_it_cannot_read_exactly_is_left_to_the_library(
    tmp_path, spectra, change, reason
):
    folder = write_tsf(tmp_path / "a.d", spectra, **change)
    with pytest.raises(UnsupportedTsf, match=reason):
        TsfBlocks(folder, None)


@pytest.mark.parametrize(
    "sql",
    [
        "UPDATE Frames SET NumPeaks = NumPeaks + 1 WHERE Id = 1",
        "UPDATE Frames SET TimsId = 100000000 WHERE Id = 12",
        "UPDATE Frames SET T1 = NULL WHERE Id = 3",
        "UPDATE Frames SET MzCalibration = 2 WHERE Id = 3",
        "UPDATE MzCalibration SET C1 = 0",
        "UPDATE MzCalibration SET C2 = NULL",
        "DROP TABLE MzCalibration",
        "DELETE FROM Frames",
    ],
)
def test_a_database_that_does_not_fit_is_refused(tmp_path, spectra, sql):
    folder = write_tsf(tmp_path / "a.d", spectra)
    with closing(sqlite3.connect(folder / "analysis.tsf")) as conn:
        conn.execute(sql)
        conn.commit()
    with pytest.raises(UnsupportedTsf):
        TsfBlocks(folder, None)


def test_a_state_that_misses_a_frame_is_refused(tmp_path, spectra):
    folder = write_tsf(tmp_path / "a.d", spectra, state=STATE)
    with closing(sqlite3.connect(folder / "calibration.sqlite")) as conn:
        conn.execute("DELETE FROM FrameMzCalibrationMapping WHERE FrameId = 2")
        conn.commit()
    with pytest.raises(UnsupportedTsf, match="does not cover"):
        TsfBlocks(folder, 1)


def test_the_reader_needs_no_library(tmp_path, spectra):
    folder = write_tsf(tmp_path / "a.d", spectra, state=STATE)
    with _refuse_the_library(), BrukerReader(folder) as reader:
        read = list(reader.iter_spectra())
        assert reader.get_applied_mz_calibration() == {
            "use_recalibrated_state": True,
            "calibration": "calibration.sqlite",
            "calibration_state_id": 1,
        }
    filled = [(i, s) for i, s in enumerate(spectra) if s[0].size]
    assert [coords for coords, _, _ in read] == [(i % 4, i // 4, 0) for i, _ in filled]
    for (_, mzs, intensities), (_, planted) in zip(read, filled):
        _same((mzs, intensities), planted)


def test_the_reader_follows_the_calibration_option(tmp_path, spectra):
    folder = write_tsf(tmp_path / "a.d", spectra, state=STATE)
    with _refuse_the_library():
        with BrukerReader(folder) as recalibrated:
            with BrukerReader(folder, use_recalibrated_state=False) as original:
                _same(recalibrated._read_frame_spectrum(1), spectra[0])
                other = original._read_frame_spectrum(1)[0]
    assert np.abs(other / spectra[0][0] - 1).min() > 1e-6


def test_a_closed_reader_says_so(tmp_path, spectra):
    with _refuse_the_library():
        reader = BrukerReader(write_tsf(tmp_path / "a.d", spectra))
    reader.close()
    with pytest.raises(SDKError, match="the reader has been closed"):
        reader._read_frame_spectrum(1)


def test_without_a_library_the_error_says_why_one_is_needed(tmp_path, spectra):
    folder = write_tsf(tmp_path / "a.d", spectra, model=2)
    module = "thyra.readers.bruker.timstof.timstof_reader.DLLManager"
    with patch(module, side_effect=SDKError("not supported on macOS")):
        with pytest.raises(SDKError, match="macOS.*calibration is model 2"):
            BrukerReader(folder)

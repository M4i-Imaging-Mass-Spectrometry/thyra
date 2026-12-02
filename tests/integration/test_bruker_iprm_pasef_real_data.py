"""The precursor split on a real MALDI iprm-PASEF acquisition.

These tests run only when ``THYRA_BRUKER_IPRM_PASEF_DATASET`` names a ``.d``
acquired with the released iprm-PASEF mode, such as one of the three
``250321_JB182_Pen12_iPRM_precursors*.d`` runs of MassIVE MSV000097837
(timsTOF fleX, a fungal-bacterial co-culture, 3 to 5 scheduled precursors,
about 12,000 pixels each). With the variable unset the module skips. The
vendor library is bundled for Windows and Linux only; anywhere it cannot be
loaded the tests skip.

Such a run stores what the synthetic fixture of
``test_bruker_iprm_pasef_synthetic.py`` imitates: every frame of type 9, all
of one window group, the group's windows in ``DiaFrameMsMsWindows``. What the
fixture could not show is that the instrument keeps recording between the
windows. On the three runs above the windows hold 50 to 56% of the ion
current, so the split does not add back up to the summed table, unlike on the
PASEF runs of ``test_bruker_tdf_synthetic.py``. The tests below therefore pin
the split to the raw scans, window by window, and pin what the store says
about the rest.
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pytest

from tests.integration.test_bruker_tdf_synthetic import (
    _CLI_RESAMPLING,
    _flat_copy,
    _open,
    _read_table,
    _rows,
)
from thyra.readers.bruker.timstof.timstof_reader import TdfFrameScans

DATASET = os.environ.get("THYRA_BRUKER_IPRM_PASEF_DATASET")

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not DATASET,
        reason=(
            "Set THYRA_BRUKER_IPRM_PASEF_DATASET to a Bruker iprm-PASEF .d "
            "directory to run"
        ),
    ),
]

#: Pixels each conversion covers: enough that the windows hold signal on
#: the runs measured, few enough that any acquisition converts in seconds.
_FRAMES = 128

Window = Tuple[int, int, float, float, float]


def _query(source: Path, sql: str) -> List[tuple]:
    uri = f"file:{(source / 'analysis.tdf').as_posix()}?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        return conn.execute(sql).fetchall()


def _windows(source: Path) -> List[Window]:
    """The windows of the group the frames name, by target m/z."""
    return [
        (int(b), int(e), float(mz), float(width), float(energy))
        for b, e, mz, width, energy in _query(
            source,
            "SELECT ScanNumBegin, ScanNumEnd, IsolationMz, IsolationWidth, "
            "CollisionEnergy FROM DiaFrameMsMsWindows WHERE WindowGroup IN "
            "(SELECT WindowGroup FROM DiaFrameMsMsInfo) "
            "ORDER BY IsolationMz, ScanNumBegin DESC",
        )
    ]


def _convert(source: Path, out: Path, streaming: bool) -> Path:
    from thyra.convert import convert_msi

    assert convert_msi(
        str(source),
        str(out),
        dataset_id="real",
        include_optical=False,
        streaming=streaming,
        resampling_config=dict(_CLI_RESAMPLING),
    )
    return out


def _raw_current(source: Path, windows: List[Window]) -> Dict[Tuple[int, int], tuple]:
    """Per pixel, from the raw scans: the current inside each window, and in all.

    Read from the frames, one scan number per point, with no table in
    between. It shares the scan decoding with the split, so the tests below
    pin the scan map and the assembly of the tables, not the numbering of
    the scans. A frame with no points is left out, as it is from the store.
    Every point is assumed to lie inside the mass range the store keeps, as
    it does on the runs measured.
    """
    current = {}
    with _open("scan_sum", source) as reader:
        for frame_id, coords in reader._iter_frames():
            frame = TdfFrameScans(reader, frame_id, coords)
            scans = np.asarray(frame.scans)
            intensities = np.asarray(frame.intensities, dtype=np.float64)
            if intensities.sum() == 0:
                continue
            inside = [
                float(intensities[(scans >= begin) & (scans < end)].sum())
                for begin, end, _, _, _ in windows
            ]
            current[(int(coords[0]), int(coords[1]))] = (
                inside,
                float(intensities.sum()),
            )
    return current


@pytest.fixture(scope="module")
def iprm(tmp_path_factory):
    """The first pixels of the acquisition, converted on both write routes."""
    pytest.importorskip("spatialdata")
    source = Path(DATASET)  # type: ignore[arg-type]
    _open("scan_sum", source).close()
    root = tmp_path_factory.mktemp("iprm")
    capped = _flat_copy(source, root / "capped.d", _FRAMES)
    windows = _windows(capped)
    return {
        "source": capped,
        "windows": windows,
        "raw": _raw_current(capped, windows),
        "streaming": _convert(capped, root / "streaming.zarr", True),
        "buffered": _convert(capped, root / "buffered.zarr", False),
    }


class TestRealIprmPasefAcquisition:
    """What the released acquisition mode stores, and what the split makes of it."""

    def test_every_frame_is_a_type_9_frame_of_one_window_group(self, iprm):
        """The layout the split is documented for: no survey frame, one group."""
        source = iprm["source"]

        assert _query(source, "SELECT DISTINCT MsMsType FROM Frames") == [(9,)]
        assert (
            len(_query(source, "SELECT DISTINCT WindowGroup FROM DiaFrameMsMsInfo"))
            == 1
        )
        frames = _query(source, "SELECT COUNT(*) FROM Frames")[0][0]
        assert _query(source, "SELECT COUNT(*) FROM DiaFrameMsMsInfo")[0][0] == frames
        assert len(iprm["windows"]) >= 2

    def test_the_schedule_is_the_groups_window_list(self, iprm):
        windows = iprm["windows"]
        schedule = _read_table(iprm["streaming"], "real_z0").uns["msms_schedule"]

        assert schedule["resolved_table"] == "real_z0_msms"
        assert bool(np.asarray(schedule["constant_across_pixels"]).ravel()[0])
        assert int(schedule["n_windows"]) == len(windows)
        for key, column in (
            ("scan_begin", 0),
            ("scan_end", 1),
            ("isolation_window_target", 2),
            ("collision_energy", 4),
        ):
            np.testing.assert_allclose(
                np.asarray(schedule[key], dtype=float),
                [window[column] for window in windows],
                err_msg=key,
            )
        for key in ("isolation_window_lower_offset", "isolation_window_upper_offset"):
            np.testing.assert_allclose(
                np.asarray(schedule[key], dtype=float),
                [window[3] / 2 for window in windows],
                err_msg=key,
            )

    def test_both_routes_write_the_same_split(self, iprm):
        """The route is a performance choice; it must not be a data choice."""
        streaming = _read_table(iprm["streaming"], "real_z0_msms")
        buffered = _read_table(iprm["buffered"], "real_z0_msms")

        assert streaming.shape == buffered.shape
        assert list(streaming.var.index) == list(buffered.var.index)
        assert list(streaming.obs.index) == list(buffered.obs.index)
        np.testing.assert_array_equal(_rows(streaming), _rows(buffered))

    def test_each_block_is_the_current_inside_its_window(self, iprm):
        """A precursor's columns hold its window's scans, and nothing else."""
        msms = _read_table(iprm["streaming"], "real_z0_msms")
        rows = _rows(msms)
        precursor = msms.var["precursor_index"].to_numpy()

        # A window with no current in these pixels has no column, and adds 0.
        assert set(precursor.tolist()) <= set(range(len(iprm["windows"])))
        assert len(iprm["raw"]) == msms.n_obs
        for at, (x, y) in enumerate(zip(msms.obs["x"], msms.obs["y"])):
            inside, _ = iprm["raw"][(int(x), int(y))]
            for index, expected in enumerate(inside):
                assert rows[at, precursor == index].sum() == pytest.approx(
                    expected, rel=1e-12
                ), (x, y, index)
        assert rows.sum() > 0

    def test_the_summed_table_keeps_what_no_window_covers(self, iprm):
        """The current recorded between the windows stays in the summed table."""
        summed = _read_table(iprm["streaming"], "real_z0")
        msms = _read_table(iprm["streaming"], "real_z0_msms")
        per_pixel = np.asarray(summed.X.sum(axis=1)).ravel()
        split = np.asarray(msms.X.sum(axis=1)).ravel()

        for at, (x, y) in enumerate(zip(summed.obs["x"], summed.obs["y"])):
            inside, everything = iprm["raw"][(int(x), int(y))]
            assert per_pixel[at] == pytest.approx(everything, rel=1e-12), (x, y)
            assert per_pixel[at] - split[at] == pytest.approx(
                everything - sum(inside), rel=1e-9, abs=1e-6
            ), (x, y)

    def test_the_store_says_how_much_of_the_current_the_split_holds(self, iprm):
        """``demultiplexed_current`` is the measured share, whatever it is."""
        raw = iprm["raw"].values()
        inside = sum(sum(windows) for windows, _ in raw)
        everything = sum(total for _, total in raw)
        shares = [sum(windows) / total for windows, total in raw if total > 0]

        for route in ("streaming", "buffered"):
            block = _read_table(iprm[route], "real_z0_msms").uns[
                "demultiplexed_current"
            ]
            assert block["summed_table"] == "real_z0"
            assert float(block["current_ratio"]) == pytest.approx(inside / everything)
            assert float(block["current_ratio_pixel_min"]) == pytest.approx(min(shares))
            assert float(block["current_ratio_pixel_max"]) == pytest.approx(max(shares))

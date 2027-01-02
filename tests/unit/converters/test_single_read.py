"""One read of the source gives the store two reads give (D98)."""

from __future__ import annotations

import filecmp
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest
import zarr

from tests.fixtures.mock_msi_generator import MockMSIConfig, MockMSIReader
from thyra.converters.spatialdata import csc_assembly, entry_log
from thyra.converters.spatialdata.entry_log import EntryLog, column_ranges
from thyra.converters.spatialdata.source_state import (
    refuse_a_changed_source,
    source_state,
)
from thyra.converters.spatialdata.streaming_converter import (
    StreamingSpatialDataConverter,
)
from thyra.errors import ConversionRefused

_LOG = "thyra.converters.spatialdata.entry_log"


class _Reader(MockMSIReader):
    """Counts how often it is read."""

    def __init__(self, **config: Any) -> None:
        settings: Dict[str, Any] = dict(
            n_x=4, n_y=3, n_z=1, n_mz_bins=40, peaks_per_spectrum=(3, 9), seed=5
        )
        settings.update(config)
        super().__init__(MockMSIConfig(**settings))
        self.reads = 0

    def iter_spectra(self):
        self.reads += 1
        yield from super().iter_spectra()


class _Backwards(_Reader):
    """Hands its pixels out last first, so every column needs sorting."""

    def iter_spectra(self):
        yield from reversed(list(super().iter_spectra()))


class _MeasuredTwice(_Reader):
    """Every pixel comes a second time, after all the others."""

    def iter_spectra(self):
        spectra = list(super().iter_spectra())
        yield from spectra
        for coords, mzs, intensities in spectra:
            yield coords, mzs, intensities * 0.3


class _Awkward(_Reader):
    """Empty spectra, one off the grid, and one holding every bin."""

    def iter_spectra(self):
        axis = self.get_common_mass_axis()
        for n, (coords, mzs, intensities) in enumerate(super().iter_spectra()):
            if n % 4 == 1:
                yield coords, mzs[:0], intensities[:0]
            elif n == 6:
                yield coords, axis, np.linspace(1.0, 2.0, axis.size)
            else:
                yield coords, mzs, intensities
        yield (99, 0, 0), axis[:3], np.ones(3)


def _converter(reader: Any, output: Path, **options: Any) -> Any:
    return StreamingSpatialDataConverter(
        reader=reader,
        output_path=output,
        dataset_id="m",
        pixel_size_um=10.0,
        include_optical=False,
        **options,
    )


def _without_time(path: Path) -> Any:
    document = json.loads(path.read_text())
    document.get("attributes", {}).pop("conversion_timestamp", None)
    return document


def _assert_same_store(one: Path, other: Path) -> None:
    """Every stored file, byte for byte, but for the time in the root."""
    files = {p.relative_to(one) for p in one.rglob("*") if p.is_file()}
    assert files == {p.relative_to(other) for p in other.rglob("*") if p.is_file()}
    for name in files - {Path("zarr.json")}:
        assert filecmp.cmp(one / name, other / name, shallow=False), name
    assert _without_time(one / "zarr.json") == _without_time(other / "zarr.json")


def _read_twice(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        StreamingSpatialDataConverter, "_set_entries_aside", lambda self, units: None
    )


_CASES = [
    pytest.param(_Reader, {}, {}, id="plane"),
    pytest.param(_Backwards, {}, {}, id="backwards"),
    pytest.param(_MeasuredTwice, {}, {}, id="measured-twice"),
    pytest.param(_Awkward, {}, {}, id="awkward"),
    pytest.param(_Reader, {"n_z": 3}, {}, id="planes"),
    pytest.param(_MeasuredTwice, {"n_z": 3}, {}, id="planes-measured-twice"),
    pytest.param(_Reader, {"n_z": 3}, {"handle_3d": True}, id="volume"),
    pytest.param(
        _Reader,
        {},
        {"resampling_config": {"method": "nearest_neighbor", "target_bins": 25}},
        id="nearest",
    ),
    pytest.param(
        _Reader,
        {},
        {"resampling_config": {"method": "tic_preserving", "target_bins": 25}},
        id="tic-preserving",
    ),
]


@pytest.mark.parametrize("budget", [7, None])
@pytest.mark.parametrize("reader, config, options", _CASES)
def test_the_store_is_the_one_two_reads_write(
    reader: Any,
    config: Dict[str, Any],
    options: Dict[str, Any],
    budget: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Whether the entries fill one segment in memory or many on disk."""
    with monkeypatch.context() as patch:
        _read_twice(patch)
        twice = reader(**config)
        assert _converter(twice, tmp_path / "two.zarr", **options).convert()
    if budget is not None:
        monkeypatch.setattr(csc_assembly, "SORT_CHUNK_ENTRIES", budget)
    once = reader(**config)
    assert _converter(once, tmp_path / "one.zarr", **options).convert()

    assert once.reads == twice.reads - 1
    _assert_same_store(tmp_path / "one.zarr", tmp_path / "two.zarr")
    assert list(tmp_path.glob(".thyra_*")) == []


def test_a_small_source_needs_no_file(tmp_path: Path, monkeypatch: Any) -> None:
    def refuse(self: Any) -> Any:
        raise AssertionError("a file was opened")

    monkeypatch.setattr(EntryLog, "_open", refuse)
    reader = _Reader()
    assert _converter(reader, tmp_path / "s.zarr").convert()


def test_planes_share_one_file(tmp_path: Path, monkeypatch: Any) -> None:
    opened: List[EntryLog] = []
    original = EntryLog._open

    def count(self: EntryLog) -> Any:
        if self._file is None:
            opened.append(self)
        return original(self)

    monkeypatch.setattr(EntryLog, "_open", count)
    monkeypatch.setattr(csc_assembly, "SORT_CHUNK_ENTRIES", 5)
    assert _converter(_Reader(n_z=6), tmp_path / "p.zarr").convert()
    assert len(opened) == 1


class TestNoRoom:
    """The source is read a second time, and the store is the same."""

    @pytest.fixture(autouse=True)
    def _small_segments(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(csc_assembly, "SORT_CHUNK_ENTRIES", 10)

    def _check(self, tmp_path: Path, monkeypatch: Any) -> None:
        reader = _Reader()
        plain = _Reader()
        assert _converter(reader, tmp_path / "short.zarr").convert()
        _read_twice(monkeypatch)
        assert _converter(plain, tmp_path / "plain.zarr").convert()
        assert reader.reads == plain.reads
        _assert_same_store(tmp_path / "short.zarr", tmp_path / "plain.zarr")
        assert list(tmp_path.glob(".thyra_*")) == []

    @pytest.mark.parametrize("error", [MemoryError(), OSError(28, "No space left")])
    def test_while_reading(
        self, error: Exception, tmp_path: Path, monkeypatch: Any, thyra_logs: Any
    ) -> None:
        calls = []
        original = EntryLog._in_column_order

        def fail_later(self: EntryLog, *args: Any) -> Any:
            calls.append(1)
            if len(calls) == 3:
                raise error
            return original(self, *args)

        monkeypatch.setattr(EntryLog, "_in_column_order", fail_later)
        with thyra_logs(_LOG) as records:
            self._check(tmp_path, monkeypatch)
        assert any("second time" in r.getMessage() for r in records)

    def test_while_laying_the_matrix_out(
        self, tmp_path: Path, monkeypatch: Any
    ) -> None:
        taken = []
        original = entry_log._Segment.take

        def fail_later(self: Any, *args: Any) -> Any:
            taken.append(1)
            if len(taken) == 5:
                raise MemoryError
            return original(self, *args)

        monkeypatch.setattr(entry_log._Segment, "take", fail_later)
        self._check(tmp_path, monkeypatch)
        assert len(taken) == 5

    def test_a_drive_that_fills_up_while_reading(
        self, tmp_path: Path, monkeypatch: Any
    ) -> None:
        """The log goes, which frees its space, and the matrix then fits."""
        answers = [100]

        def free(folder: Path) -> Any:
            return answers.pop() if answers else None

        monkeypatch.setattr(csc_assembly, "free_disk_bytes", free)
        self._check(tmp_path, monkeypatch)

    def test_a_drive_that_holds_only_the_matrix(
        self, tmp_path: Path, monkeypatch: Any
    ) -> None:
        from thyra.converters.spatialdata import streaming_converter

        # A byte short of the matrix, until the entries set aside are gone.
        assert _converter(_Reader(), tmp_path / "count.zarr").convert()
        stored = zarr.open_group(str(tmp_path / "count.zarr/tables/m_z0/X"), mode="r")
        room = csc_assembly.matrix_file_bytes(stored["data"].shape[0], 12) - 1
        monkeypatch.setattr(streaming_converter, "free_disk_bytes", lambda folder: room)
        self._check(tmp_path, monkeypatch)


class TestAFailureComesEarly:
    """What would refuse the conversion at the end stops it on the way."""

    @pytest.fixture(autouse=True)
    def _small_segments(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(csc_assembly, "SORT_CHUNK_ENTRIES", 10)

    def _spectra_read(self, reader: Any, tmp_path: Path, match: str) -> int:
        seen: List[int] = []
        original = reader.iter_spectra

        def iter_spectra() -> Any:
            for spectrum in original():
                seen.append(1)
                yield spectrum

        reader.iter_spectra = iter_spectra
        converter = _converter(reader, tmp_path / "e.zarr")
        converter._initialize_conversion()
        try:
            with pytest.raises(ConversionRefused, match=match):
                converter._process_spectra(converter._create_data_structures())
        finally:
            converter.siblings.release_scratch()
        assert list(tmp_path.glob(".thyra_*")) == []
        return len(seen)

    def test_a_drive_too_small_for_the_matrix(
        self, tmp_path: Path, monkeypatch: Any
    ) -> None:
        """Also once the entries are no longer kept for lack of room."""
        from thyra.converters.spatialdata import streaming_converter

        for module in (csc_assembly, streaming_converter):
            monkeypatch.setattr(module, "free_disk_bytes", lambda folder: 300)
        assert self._spectra_read(_Reader(), tmp_path, "read so far need") < 12

    def test_a_source_that_changes(self, tmp_path: Path) -> None:
        source = tmp_path / "run.raw"
        source.write_bytes(b"values")

        class _Changing(_Reader):
            def iter_spectra(self):
                for n, spectrum in enumerate(super().iter_spectra()):
                    if n == 1:
                        source.write_bytes(b"other values")
                    yield spectrum

        reader = _Changing()
        reader.data_path = source
        assert self._spectra_read(reader, tmp_path, "run.raw changed while") < 12

    @pytest.mark.parametrize("free, warned", [(10, True), (10**9, False)])
    def test_the_warning_before_the_read(
        self, free: int, warned: bool, tmp_path: Path, monkeypatch: Any, thyra_logs: Any
    ) -> None:
        from thyra.converters.spatialdata import streaming_converter

        reader = _Reader()
        stated = reader.get_essential_metadata().total_peaks
        assert stated > 0
        monkeypatch.setattr(streaming_converter, "free_disk_bytes", lambda folder: free)
        with thyra_logs(streaming_converter.__name__) as records:
            _converter(reader, tmp_path / "w.zarr")._warn_of_a_small_drive()
        messages = [r.getMessage() for r in records]
        assert any(f"states {stated:,} peaks" in m for m in messages) is warned


class TestTheSourceMustNotChange:
    def _source(self, tmp_path: Path) -> Path:
        folder = tmp_path / "source"
        folder.mkdir()
        (folder / "run.imzML").write_text("positions")
        (folder / "run.ibd").write_bytes(b"values")
        (folder / "other.txt").write_text("unrelated")
        return folder

    def test_a_file_written_to_during_the_read_is_refused(self, tmp_path: Path) -> None:
        source = self._source(tmp_path)

        class _Growing(_Reader):
            def iter_spectra(self):
                yield from super().iter_spectra()
                with open(source / "run.ibd", "ab") as f:
                    f.write(b"more")

        reader = _Growing()
        reader.data_path = source / "run.imzML"
        converter = _converter(reader, tmp_path / "g.zarr")
        converter._initialize_conversion()
        with pytest.raises(ConversionRefused, match="run.ibd changed while"):
            converter._process_spectra(converter._create_data_structures())

    def test_an_untouched_source_is_not(self, tmp_path: Path) -> None:
        reader = _Reader()
        reader.data_path = self._source(tmp_path)
        assert _converter(reader, tmp_path / "u.zarr").convert()

    def test_what_counts_as_the_source(self, tmp_path: Path) -> None:
        folder = self._source(tmp_path)
        names = {p.name for p in source_state(folder / "run.imzML")}
        assert names == {"run.imzML", "run.ibd"}
        assert len(source_state(folder)) == 3
        assert source_state(None) == source_state(folder / "absent") == {}

    def test_a_new_file_is_no_change_and_a_lost_one_is(self, tmp_path: Path) -> None:
        folder = self._source(tmp_path)
        before = source_state(folder)
        (folder / "lock.tmp").write_text("the vendor library's")
        refuse_a_changed_source(before)
        (folder / "run.ibd").unlink()
        with pytest.raises(ConversionRefused, match="could not be found again"):
            refuse_a_changed_source(before)


def test_a_sparse_volume_costs_its_spectra_not_its_grid(tmp_path: Path) -> None:
    """Two spectra on a grid of 270 million positions."""
    log = EntryLog(1000, 3000 * 3000 * 30, lambda: tmp_path)
    log.add("v", 5, np.array([1, 7]), np.array([1.0, 2.0]))
    log.add("v", 269_999_999, np.array([7]), np.array([3.0]))
    log.finish()
    (segment,) = log._tables["v"].segments
    columns, counts, grids, values = segment.take(0, 1000)
    assert columns.tolist() == [1, 7] and counts.tolist() == [1, 2]
    assert grids.tolist() == [5, 5, 269_999_999] and values.tolist() == [1, 2, 3]


def test_column_ranges_keep_to_the_budget() -> None:
    counts = np.array([3, 0, 4, 20, 0, 1, 1, 1, 0])
    indptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    ranges = list(column_ranges(indptr, 7))
    assert [r[0] for r in ranges] == [0] + [r[1] for r in ranges[:-1]]
    assert ranges[-1][1] == counts.size and ranges[-1][3] == counts.sum()
    assert all(hi - lo <= 7 or end - start == 1 for start, end, lo, hi in ranges)


def test_the_stored_matrix_is_canonical(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setattr(csc_assembly, "SORT_CHUNK_ENTRIES", 6)
    assert _converter(_Backwards(), tmp_path / "c.zarr").convert()
    group = zarr.open_group(
        str(tmp_path / "c.zarr" / "tables" / "m_z0" / "X"), mode="r"
    )
    indices, indptr = np.asarray(group["indices"][:]), np.asarray(group["indptr"][:])
    for lo, hi in zip(indptr[:-1], indptr[1:]):
        assert np.all(np.diff(indices[lo:hi]) > 0)

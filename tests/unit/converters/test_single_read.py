"""The source is read once, and the store is the one two reads give (D98).

Pass 1 keeps its rows in column-ordered batches (``spill.RowSpill``) and the
matrix is filled from those. The route that reads the source a second time
is still there for sibling tables and full disks, so it is the oracle: every
array of the two stores has to be the same.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import zarr
from scipy import sparse

from tests.fixtures.mock_msi_generator import MockMSIConfig, MockMSIReader
from thyra.converters.spatialdata import csc_assembly
from thyra.converters.spatialdata import spill as spill_module
from thyra.converters.spatialdata import streaming_converter
from thyra.converters.spatialdata.csc_assembly import CscAssembly
from thyra.converters.spatialdata.sibling_tables import SiblingTables
from thyra.converters.spatialdata.spectrum_statistics import RowStatistics
from thyra.converters.spatialdata.spill import RowSpill
from thyra.converters.spatialdata.streaming_converter import (
    StreamingSpatialDataConverter,
)
from thyra.errors import ConversionRefused
from thyra.resampling.memory_guard import GRID_BYTES_PER_POSITION

SPAN = 300


# --- The batches against scipy ----------------------------------------------


def _rows(order):
    rng = np.random.default_rng(3)
    rows = []
    for row in order:
        keys = np.unique(rng.integers(0, SPAN, rng.integers(1, 40)))
        rows.append((int(row), keys, rng.random(keys.size) + 0.5))
    return rows


def _filled(rows, n_rows, tmp_path, every):
    """The matrix from one read, writing a batch after each ``every`` rows."""
    assembly = CscAssembly(SPAN, n_rows, keep_empty_columns=True)
    spill = RowSpill(SPAN, lambda: _made(tmp_path / "rows"))
    seen = set()
    for number, (row, keys, values) in enumerate(rows, start=1):
        assembly.count(row, keys)
        assembly.merge_duplicates |= row in seen
        seen.add(row)
        spill.add(row, keys, values)
        if every and number % every == 0:
            spill.write_batch()
    assembly.finish_counting()
    assembly.allocate(tmp_path / "matrix")
    spill.fill(assembly, np.arange(n_rows))
    spill.release()
    return assembly.matrix()


def _made(folder: Path) -> Path:
    folder.mkdir()
    return folder


@pytest.mark.parametrize("every", [0, 1, 7, 60], ids=lambda n: f"batch of {n}")
@pytest.mark.parametrize("fill_entries", [1, 90, 10**6])
@pytest.mark.parametrize("order", ["raster", "shuffled", "with repeats"])
def test_the_matrix_is_the_one_scipy_builds(
    tmp_path, monkeypatch, every, fill_entries, order
) -> None:
    monkeypatch.setattr(spill_module, "BATCH_ENTRIES", fill_entries)
    n_rows = 60
    sequence = {
        "raster": np.arange(n_rows),
        "shuffled": np.random.default_rng(5).permutation(n_rows),
        "with repeats": np.r_[np.arange(n_rows), 4, 4, 59, 0],
    }[order]
    rows = _rows(sequence)

    built = _filled(rows, n_rows, tmp_path, every)

    r = np.concatenate([np.full(k.size, row) for row, k, _ in rows])
    c = np.concatenate([k for _, k, _ in rows])
    v = np.concatenate([v for _, _, v in rows])
    expected = sparse.coo_matrix((v, (r, c)), shape=(n_rows, SPAN)).tocsc()
    expected.sum_duplicates()
    assert built.has_canonical_format
    np.testing.assert_array_equal(built.indptr, expected.indptr)
    np.testing.assert_array_equal(built.indices, expected.indices)
    np.testing.assert_allclose(built.data, expected.data, rtol=1e-15)


def test_one_batch_never_touches_the_disk(tmp_path) -> None:
    def refuse() -> Path:
        raise AssertionError("a folder was made for rows that fit in memory")

    assembly = CscAssembly(SPAN, 1, keep_empty_columns=True)
    spill = RowSpill(SPAN, refuse)
    assembly.count(0, np.array([2, 5]))
    spill.add(0, np.array([2, 5]), np.array([1.0, 3.0]))
    assembly.finish_counting()
    assembly.allocate(tmp_path / "matrix")
    spill.fill(assembly, np.array([0]))
    assert assembly.matrix()[0, 5] == 3.0


def test_a_buffer_the_reader_reuses_is_copied(tmp_path) -> None:
    assembly = CscAssembly(SPAN, 2, keep_empty_columns=True)
    spill = RowSpill(SPAN, lambda: _made(tmp_path / "rows"))
    keys, values = np.array([1, 2]), np.array([1.0, 2.0])
    for row in range(2):
        values[:] = [row + 1.0, row + 2.0]
        assembly.count(row, keys)
        spill.add(row, keys, values)
    assembly.finish_counting()
    assembly.allocate(tmp_path / "matrix")
    spill.fill(assembly, np.arange(2))
    np.testing.assert_array_equal(
        assembly.matrix()[:, [1, 2]].toarray(), [[1.0, 2.0], [2.0, 3.0]]
    )


# --- Whole stores ------------------------------------------------------------


class _CountsReads(MockMSIReader):
    reads = 0

    def iter_spectra(self):
        self.reads += 1
        yield from super().iter_spectra()


class _Repeats(_CountsReads):
    """One pixel measured again, after the rest."""

    def iter_spectra(self):
        again = None
        for coords, mzs, intensities in super().iter_spectra():
            again = again or (coords, mzs[:2].copy(), intensities[:2] * 0.3)
            yield coords, mzs, intensities
        assert again is not None
        yield again


def _convert(reader_class, output: Path, n_z: int, handle_3d: bool):
    config = MockMSIConfig(
        n_x=5, n_y=4, n_z=n_z, n_mz_bins=64, peaks_per_spectrum=(3, 9), seed=11
    )
    reader = reader_class(config)
    converter = StreamingSpatialDataConverter(
        reader=reader,
        output_path=output,
        dataset_id="m",
        pixel_size_um=10.0,
        include_optical=False,
        handle_3d=handle_3d,
    )
    assert converter.convert() is True
    return reader.reads


def _arrays(store: Path):
    root = zarr.open_group(str(store), mode="r")
    return {
        path: item[...]
        for path, item in root.members(max_depth=None)
        if isinstance(item, zarr.Array)
    }


def _assert_same_store(one: Path, two: Path) -> None:
    a, b = _arrays(one), _arrays(two)
    assert a.keys() == b.keys()
    for path in a:
        np.testing.assert_array_equal(a[path], b[path], err_msg=path)


def _two_reads(monkeypatch) -> None:
    monkeypatch.setattr(
        StreamingSpatialDataConverter, "_reads_once", staticmethod(lambda passes: False)
    )


@pytest.mark.parametrize(
    "batch, reader_class, n_z, handle_3d",
    [
        pytest.param(10**6, _CountsReads, 1, False, id="2D, in memory"),
        pytest.param(25, _Repeats, 1, False, id="2D, a pixel measured twice"),
        pytest.param(25, _Repeats, 3, False, id="planes, a pixel measured twice"),
        pytest.param(1, _CountsReads, 3, True, id="3D, a batch per pixel"),
    ],
)
def test_one_read_gives_the_store_two_reads_give(
    tmp_path, monkeypatch, batch, reader_class, n_z, handle_3d
) -> None:
    monkeypatch.setattr(streaming_converter, "BATCH_ENTRIES", batch)
    once = _convert(reader_class, tmp_path / "once.zarr", n_z, handle_3d)
    _two_reads(monkeypatch)
    twice = _convert(reader_class, tmp_path / "twice.zarr", n_z, handle_3d)

    assert twice == once + 1
    _assert_same_store(tmp_path / "once.zarr", tmp_path / "twice.zarr")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["once.zarr", "twice.zarr"]


@pytest.mark.parametrize("fills_after", [0, 2])
def test_a_drive_without_room_gets_a_second_read(
    tmp_path, monkeypatch, fills_after
) -> None:
    """The rows kept so far are dropped, and the store is still the same."""
    plenty = _convert(_CountsReads, tmp_path / "plenty.zarr", 1, False)
    monkeypatch.setattr(streaming_converter, "BATCH_ENTRIES", 25)
    asked = []

    def free(folder):
        asked.append(folder)
        return 0 if len(asked) > fills_after else 10**12

    monkeypatch.setattr(streaming_converter, "free_disk_bytes", free)
    full = _convert(_CountsReads, tmp_path / "full.zarr", 1, False)

    assert len(asked) == fills_after + 1
    assert full == plenty + 1
    _assert_same_store(tmp_path / "plenty.zarr", tmp_path / "full.zarr")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["full.zarr", "plenty.zarr"]


@pytest.mark.parametrize("good_batches", [0, 1, 10**6], ids=["first", "second", "last"])
def test_a_failed_write_gets_a_second_read(tmp_path, monkeypatch, good_batches) -> None:
    """A quota is not in the free space; the write itself is what fails."""
    plenty = _convert(_CountsReads, tmp_path / "plenty.zarr", 1, False)
    monkeypatch.setattr(streaming_converter, "BATCH_ENTRIES", 25)
    write, finish, written = RowSpill._write, RowSpill.finish_writing, []

    def limited(self, folder, waiting):
        written.append(1)
        if len(written) > good_batches:
            raise OSError(122, "Disk quota exceeded")
        return write(self, folder, waiting)

    def last_one_fails(self):
        finish(self)
        if good_batches == 10**6:
            raise OSError(122, "Disk quota exceeded")

    monkeypatch.setattr(RowSpill, "_write", limited)
    monkeypatch.setattr(RowSpill, "finish_writing", last_one_fails)
    full = _convert(_CountsReads, tmp_path / "full.zarr", 1, False)

    assert full == plenty + 1
    _assert_same_store(tmp_path / "plenty.zarr", tmp_path / "full.zarr")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["full.zarr", "plenty.zarr"]


def test_the_kept_rows_give_way_to_the_matrix(tmp_path, monkeypatch) -> None:
    """A matrix that fits only without them is written, not refused."""
    plenty = _convert(_CountsReads, tmp_path / "plenty.zarr", 1, False)
    monkeypatch.setattr(streaming_converter, "BATCH_ENTRIES", 25)
    asked = []

    def refuse(self, assemblies, passes=None):
        asked.append(any("rows" in p.name for p in tmp_path.iterdir()))
        if asked[-1]:
            raise ConversionRefused("no room")

    monkeypatch.setattr(SiblingTables, "refuse_a_full_disk", refuse)
    full = _convert(_CountsReads, tmp_path / "full.zarr", 1, False)

    assert asked == [True, False]
    assert full == plenty + 1
    _assert_same_store(tmp_path / "plenty.zarr", tmp_path / "full.zarr")


def test_the_grid_guard_counts_what_the_one_read_allocates() -> None:
    n = 1000
    statistics = RowStatistics(n, 10)
    held = sum(
        getattr(statistics, name).nbytes
        for name in ("sum_sq", "nnz", "max_intensity", "median_all")
    )
    assert GRID_BYTES_PER_POSITION * n == held + 3 * n + 8 * n


def test_an_error_of_the_writer_thread_reaches_the_caller(tmp_path):
    spill = RowSpill(5, lambda: tmp_path / "missing" / "folder")
    spill.add(0, np.array([1, 3]), np.array([1.0, 2.0]))
    spill.write_batch()
    with pytest.raises(OSError):
        spill.finish_writing()
    spill.release()


def test_many_batches_keep_few_files_open_and_few_bytes(tmp_path):
    """Not three files a batch, nor a batch as wide as the mass axis."""
    fds = Path("/proc/self/fd")
    span, n = 1_000_000, 60
    spill = RowSpill(span, lambda: _made(tmp_path / "rows"))
    assembly = CscAssembly(span, n, keep_empty_columns=True)
    before = len(list(fds.iterdir())) if fds.exists() else 0
    for row in range(n):
        keys = np.array([row, 500_000, 999_999])
        assembly.count(row, keys)
        spill.add(row, keys, np.ones(3))
        spill.write_batch()
    spill.finish_writing()
    if fds.exists():
        assert len(list(fds.iterdir())) - before <= 4
    assert sum(f.stat().st_size for f in (tmp_path / "rows").iterdir()) < 10_000
    assembly.finish_counting()
    assembly.allocate(tmp_path / "matrix")
    spill.fill(assembly, np.arange(n))
    spill.release()
    matrix = assembly.matrix()
    assert matrix.nnz == 3 * n and matrix[:, 500_000].sum() == n
    assert not (tmp_path / "rows").exists()


def test_a_release_that_was_interrupted_can_be_repeated(tmp_path, monkeypatch):
    spill = RowSpill(5, lambda: _made(tmp_path / "rows"))
    spill.add(0, np.array([1]), np.array([1.0]))
    spill.write_batch()

    def interrupted(path):
        raise KeyboardInterrupt

    with monkeypatch.context() as patched:
        patched.setattr(spill_module, "remove_scratch", interrupted)
        with pytest.raises(KeyboardInterrupt):
            spill.release()
    assert (tmp_path / "rows").exists()
    spill.release()
    assert not (tmp_path / "rows").exists()


@pytest.mark.parametrize("at_once", [1, 7, 1 << 20])
def test_counts_do_not_depend_on_how_many_keys_are_added_at_once(at_once):
    rng = np.random.default_rng(1)
    rows = [np.flatnonzero(rng.random(40) < 0.3) for _ in range(50)]
    with patch.object(csc_assembly, "_COUNT_AT_ONCE", at_once):
        assembly = CscAssembly(40, 50, keep_empty_columns=True)
        for i, keys in enumerate(rows):
            assembly.count(i, keys)
        assembly.finish_counting()
    np.testing.assert_array_equal(
        assembly._counts, np.bincount(np.concatenate(rows), minlength=40)
    )

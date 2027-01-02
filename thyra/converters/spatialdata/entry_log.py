# thyra/converters/spatialdata/entry_log.py

"""The entries of one read of the source, set aside until the matrix is sized (D98).

A CSC matrix is stored column by column and a source hands out rows, so
where an entry goes is known only once every row was read. The converter
used to read the source twice for that: count, then scatter each value to
its place. Those places are spread over the whole matrix, and when it does
not fit in the page cache the system writes the same pages to disk over and
over.

:class:`EntryLog` keeps the entries of the one read instead. They collect
in memory up to ``csc_assembly.SORT_CHUNK_ENTRIES``, are put in column order
and appended to one file as a *segment* per table. Once the counts are
known, :meth:`EntryLog.fill` takes a range of columns at a time, collects
its entries from every segment and writes the range to its final place. So
each entry is written twice, in order, whatever the size of the matrix; a
source that fits in one segment never touches the file.

Entries of a column come out in the order the source gave them, which is the
order a scatter leaves, so both routes hand the assembly the same arrays.

The log is an optimisation the converter can do without. When the drive or
the memory has no room for it, it is dropped with a log line and the source
is read a second time (:attr:`EntryLog.usable`).
"""

import logging
from io import BufferedRandom
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy import sparse

from . import csc_assembly
from .spectrum_statistics import RowStatistics

logger = logging.getLogger(__name__)

_COUNT = np.dtype(np.int32)
_VALUE = np.dtype(np.float64)


def column_ranges(
    indptr: NDArray[np.int64], budget: int
) -> Iterator[Tuple[int, int, int, int]]:
    """Consecutive column ranges of at most ``budget`` entries each.

    A column larger than the budget is a range of its own.

    Yields:
        ``(first column, end column, first entry, end entry)``.
    """
    n_cols = int(indptr.size - 1)
    start = 0
    while start < n_cols:
        end = int(np.searchsorted(indptr, indptr[start] + budget, side="right")) - 1
        end = max(min(end, n_cols), start + 1)
        yield start, end, int(indptr[start]), int(indptr[end])
        start = end


class _Segment:
    """Entries of one table in column order, in memory or in the log's file.

    Four arrays: the occupied columns, how many entries each has, and the
    grid position and value of every entry. Read front to back, a range of
    columns at a time.
    """

    def __init__(self, arrays: List[NDArray[Any]]) -> None:
        """Hold the four arrays in memory."""
        self._arrays: Optional[List[NDArray[Any]]] = arrays
        self._file: Optional[BufferedRandom] = None
        self._layout = [(0, a.dtype) for a in arrays]
        self._n_columns = int(arrays[0].size)
        self._column = 0
        self._entry = 0

    def move_to(self, file: BufferedRandom) -> None:
        """Append the arrays to ``file`` and let go of them."""
        assert self._arrays is not None
        layout = []
        for array in self._arrays:
            layout.append((file.tell(), array.dtype))
            file.write(memoryview(array).cast("B"))
        self._layout = layout
        self._file = file
        self._arrays = None

    def rewind(self) -> None:
        """Start over at the first column."""
        self._column = 0
        self._entry = 0

    def _read(self, which: int, start: int, n: int) -> NDArray[Any]:
        if self._arrays is not None:
            return self._arrays[which][start : start + n]
        assert self._file is not None
        offset, dtype = self._layout[which]
        out = np.empty(n, dtype=dtype)
        if n:
            self._file.seek(offset + start * dtype.itemsize)
            if self._file.readinto(memoryview(out).cast("B")) != out.nbytes:
                raise OSError("the temporary file of this conversion was cut short")
        return out

    def take(self, first: int, end: int) -> Optional[Tuple[NDArray[Any], ...]]:
        """``(columns, counts, grids, values)`` of the next range of columns."""
        ahead = min(end - first, self._n_columns - self._column)
        columns = self._read(0, self._column, ahead)
        n = int(np.searchsorted(columns, end))
        if n == 0:
            return None
        counts = self._read(1, self._column, n)
        n_entries = int(counts.sum(dtype=np.int64))
        grids = self._read(2, self._entry, n_entries)
        values = self._read(3, self._entry, n_entries)
        self._column += n
        self._entry += n_entries
        return columns[:n], counts, grids, values


class _Table:
    """What the log holds for one table."""

    def __init__(self) -> None:
        self.segments: List[_Segment] = []
        self.statistics: List[Tuple[NDArray[np.int64], RowStatistics]] = []


class EntryLog:
    """Every entry of one read, by table, until the matrices are sized.

    Args:
        n_cols: Length of the mass axis, the same for every table.
        n_grid: Largest grid index any table can have, plus one.
        folder: Makes the directory for the file; called only when the
            entries outgrow one segment.
        watch: Called each time another segment's worth of entries was read,
            whether or not they are still being kept. What it raises ends
            the read.
    """

    def __init__(
        self,
        n_cols: int,
        n_grid: int,
        folder: Callable[[], Path],
        watch: Callable[[], None] = lambda: None,
    ) -> None:
        """Start empty: nothing is allocated before the first entry."""
        self._n_cols = int(n_cols)
        self._column = csc_assembly.index_dtype(0, n_cols)
        self._grid = np.dtype(csc_assembly.index_dtype(0, n_grid))
        self._folder = folder
        self._watch = watch
        self._unwatched = 0
        self._path: Optional[Path] = None
        self._file: Optional[BufferedRandom] = None
        self._tables: Dict[str, _Table] = {}
        #: False once the log was dropped: the source has to be read again.
        self.usable = True
        #: Bytes of the file, which the final matrices have to fit beside.
        self.bytes_on_disk = 0
        self._n_logged = 0
        self._reset()

    def _reset(self) -> None:
        self._n = 0
        self._columns: Optional[NDArray[Any]] = None
        self._values: Optional[NDArray[np.float64]] = None
        self._ends: List[int] = []
        self._rows: List[Tuple[str, int]] = []

    # -- while the source is read ----------------------------------------

    def add(
        self, table: str, grid: int, columns: NDArray[Any], values: NDArray[Any]
    ) -> None:
        """Keep a copy of one spectrum's entries; its columns are ascending."""
        self._unwatched += int(columns.size)
        if self._unwatched >= csc_assembly.SORT_CHUNK_ENTRIES:
            self._unwatched = 0
            self._watch()
        if not self.usable or not columns.size:
            return
        try:
            n = int(columns.size)
            if self._columns is not None and self._n + n > self._columns.size:
                self._close_segment(to_disk=True)
            if self._columns is None or self._values is None:
                # Untouched pages of these cost nothing.
                size = max(csc_assembly.SORT_CHUNK_ENTRIES, n)
                self._columns = np.empty(size, dtype=self._column)
                self._values = np.empty(size, dtype=_VALUE)
            end = self._n + n
            self._columns[self._n : end] = columns
            self._values[self._n : end] = values
            self._n = end
            self._ends.append(end)
            self._rows.append((table, int(grid)))
        except (MemoryError, OSError) as e:
            self._give_up(e)

    def finish(self) -> None:
        """The source is read: close the last segment, which stays in memory."""
        if self.usable:
            try:
                self._close_segment(to_disk=False)
            except (MemoryError, OSError) as e:
                self._give_up(e)

    def _close_segment(self, to_disk: bool) -> None:
        """Put the collected spectra in column order, one segment per table."""
        if not self._n:
            return
        assert self._columns is not None and self._values is not None
        if to_disk:
            self._check_room()
        n_rows = len(self._rows)
        spectra = sparse.csr_matrix(
            (
                self._values[: self._n],
                self._columns[: self._n],
                np.array([0, *self._ends], dtype=np.int64),
            ),
            shape=(n_rows, self._n_cols),
            copy=False,
        )
        rows_of: Dict[str, List[int]] = {}
        for i, (table, _) in enumerate(self._rows):
            rows_of.setdefault(table, []).append(i)
        grid_of = np.array([grid for _, grid in self._rows], dtype=np.int64)
        for table, rows in rows_of.items():
            chosen = np.array(rows, dtype=np.int64)
            part = spectra if chosen.size == n_rows else spectra[chosen]
            kept = self._tables.setdefault(table, _Table())
            kept.statistics.append((grid_of[chosen], self._statistics(part)))
            segment = self._in_column_order(part, grid_of[chosen])
            if to_disk:
                segment.move_to(self._open())
            kept.segments.append(segment)
        if self._file is not None:
            self.bytes_on_disk = self._file.tell() if to_disk else self.bytes_on_disk
        self._n_logged += self._n
        self._reset()

    def _statistics(self, spectra: Any) -> RowStatistics:
        """The row statistics of each spectrum, while its values are in hand."""
        statistics = RowStatistics(spectra.shape[0], self._n_cols)
        for i in range(spectra.shape[0]):
            statistics.record(
                i, spectra.data[spectra.indptr[i] : spectra.indptr[i + 1]]
            )
        return statistics

    def _in_column_order(self, spectra: Any, grids: NDArray[np.int64]) -> _Segment:
        # A counting sort that keeps the order of the rows, and so the order
        # the source gave the entries of a column in.
        by_column = spectra.tocsc()
        counts = np.diff(by_column.indptr)
        occupied = np.flatnonzero(counts)
        return _Segment(
            [
                occupied.astype(self._column),
                counts[occupied].astype(_COUNT),
                grids.astype(self._grid)[by_column.indices],
                by_column.data,
            ]
        )

    def _check_room(self) -> None:
        """Stop logging while the drive can still take the matrices themselves."""
        parent = self._open_path().parent
        free = csc_assembly.free_disk_bytes(parent)
        if free is None:
            return
        segment = self._n * (self._grid.itemsize + _VALUE.itemsize)
        n_entries = self._n_logged + self._n
        matrix = csc_assembly.matrix_file_bytes(n_entries, 0)
        if segment + matrix > free:
            raise OSError(f"{free / 1024**3:.2f} GB free in {parent}")

    def _open_path(self) -> Path:
        if self._path is None:
            self._path = self._folder() / "entries.bin"
        return self._path

    def _open(self) -> BufferedRandom:
        if self._file is None:
            self._file = open(self._open_path(), "w+b")
        return self._file

    # -- once the matrices are sized -------------------------------------

    def fill(self, table: str, assembly: Any, row_of_grid: NDArray[np.int64]) -> bool:
        """Write a table's entries to their places in its allocated matrix.

        Returns:
            False when the memory for it ran out; the matrix is then as
            :meth:`~.csc_assembly.CscAssembly.allocate` left it, ready for a
            scatter.
        """
        segments = self._tables[table].segments if table in self._tables else []
        indptr = np.asarray(assembly.indptr, dtype=np.int64)
        for segment in segments:
            segment.rewind()
        try:
            for first, end, lo, hi in column_ranges(
                indptr, csc_assembly.SORT_CHUNK_ENTRIES
            ):
                rows = np.empty(hi - lo, dtype=assembly.index_dtype)
                values = np.empty(hi - lo, dtype=_VALUE)
                cursor = indptr[first:end] - lo
                for segment in segments:
                    part = segment.take(first, end)
                    if part is None:
                        continue
                    columns, counts, grids, entries = part
                    where = columns - first
                    # Entry j of a column goes j places past its cursor.
                    before = np.cumsum(counts, dtype=np.int64) - counts
                    places = np.repeat(cursor[where] - before, counts)
                    places += np.arange(places.size)
                    rows[places] = row_of_grid[grids]
                    values[places] = entries
                    cursor[where] += counts
                if not np.array_equal(cursor, indptr[first + 1 : end + 1] - lo):
                    raise RuntimeError("the entries set aside do not match the counts")
                assembly.write_range(lo, rows, values)
        except MemoryError as e:
            self._give_up(e)
            return False
        assembly.mark_filled()
        return True

    def fill_statistics(
        self,
        table: str,
        statistics: RowStatistics,
        row_of_grid: NDArray[np.int64],
        repeats: NDArray[np.bool_],
    ) -> None:
        """Hand the statistics of each spectrum to the row it became.

        A position with several spectra is left out: its row is their sum,
        and is taken from the finished matrix.
        """
        for grids, taken in self._tables[table].statistics:
            single = np.flatnonzero(~repeats[grids])
            statistics.take(row_of_grid[grids[single]], taken, single)

    # -- letting go ------------------------------------------------------

    def _give_up(self, reason: BaseException) -> None:
        logger.info(
            "No room to keep the spectra of the first read (%s); the source "
            "will be read a second time instead",
            str(reason) or type(reason).__name__,
        )
        self.drop()

    def drop(self) -> None:
        """Forget every entry; the source has to be read again."""
        self.usable = False
        self.release()

    def release(self) -> None:
        """Free the memory and remove the file. Safe to call again."""
        self._tables = {}
        self._reset()
        self.bytes_on_disk = 0
        if self._file is not None:
            self._file.close()
            self._file = None
        if self._path is not None:
            self._path.unlink(missing_ok=True)

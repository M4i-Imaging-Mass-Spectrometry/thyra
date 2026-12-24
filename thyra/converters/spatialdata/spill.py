"""The rows of a matrix, kept from the one read of the source until its size is known.

:class:`~thyra.converters.spatialdata.csc_assembly.CscAssembly` needs the
number of entries in every column before it can place the first value. It
used to get the values from a second read of the source. A
:class:`RowSpill` keeps them from the first one instead (design decision
D98).

Rows are gathered into batches of a bounded number of entries. A full
batch is transposed to column order in memory and appended to four files:
the columns it has entries in, where each of those starts, and the row and
the value of each entry. Once the source is read, the matrix is filled one
range of columns at a time, from the slice of that range in every batch.
However many batches there are, four files are open, and a batch takes room
for the columns it fills, not for the whole width of the matrix.

Within a column the entries come out in the order their rows were handed
in, exactly as :meth:`CscAssembly.scatter` leaves them, so everything the
assembly does afterwards (sorting rows that arrived out of order, summing
a position measured twice) is the same on both routes.
"""

import os
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path
from typing import (
    Any,
    BinaryIO,
    Callable,
    Deque,
    Iterator,
    List,
    NamedTuple,
    Optional,
    Tuple,
)

import numpy as np
from numpy.typing import NDArray
from scipy import sparse

from .csc_assembly import CscAssembly, matrix_file_bytes, remove_scratch

#: Entries gathered before a batch is transposed, and entries of the matrix
#: filled at once. Bounds both steps to a few hundred megabytes.
BATCH_ENTRIES = 4_000_000
#: Batches sorted and written at a time, beside the reading.
BATCHES_IN_FLIGHT = 2
#: Threads that fill the matrix, each its own range of columns.
FILL_THREADS = max(1, min(4, os.cpu_count() or 1))

#: Row numbers, keys and values of the rows waiting to become a batch.
_Rows = Tuple[List[int], List[NDArray[np.int32]], List[NDArray[np.float64]]]


class _Batch(NamedTuple):
    """Some rows in column order: arrays, or slices of the mapped files.

    ``columns`` are the ones with entries, ascending. Those of ``columns[i]``
    are ``rows`` and ``values`` from ``starts[i]`` to ``starts[i + 1]``.
    """

    columns: NDArray[np.int64]
    starts: NDArray[np.int64]
    rows: NDArray[np.int64]
    values: NDArray[np.float64]


def _in_column_order(
    keys: NDArray[Any], values: NDArray[Any], starts: NDArray[Any], n_cols: int
) -> Any:
    """Transpose rows to columns by counting, which keeps the rows' order."""
    shape = (starts.size - 1, n_cols)
    return sparse.csr_matrix((values, keys, starts), shape=shape).tocsc()


class RowSpill:
    """The rows of one matrix, in batches, until they can be placed.

    Args:
        span: Columns of the matrix.
        new_folder: Makes the folder the batches are written to. Called only
            when there is a second batch: one that is still in memory at the
            end is used from there.
    """

    def __init__(self, span: int, new_folder: Callable[[], Path]) -> None:
        """Start with no rows and nothing on disk."""
        self.span = int(span)
        self._new_folder = new_folder
        self._folder: Optional[Path] = None
        # How many columns and entries each batch on disk has.
        self._written: List[Tuple[int, int]] = []
        self._files: List[BinaryIO] = []
        self._rows: List[int] = []
        self._keys: List[NDArray[np.int32]] = []
        self._values: List[NDArray[np.float64]] = []
        #: Entries waiting in memory.
        self.pending = 0
        # Batches being sorted and written beside the reading, oldest first,
        # with their entries; the thread is started by the first one.
        self._writing: Deque[Tuple[Future, int]] = deque()
        self._writer: Optional[ThreadPoolExecutor] = None
        #: Entries handed in so far.
        self.n_entries = 0

    def add(
        self, row: int, keys: NDArray[np.int_], values: NDArray[np.float64]
    ) -> None:
        """Take one row's entries: unique keys, ascending, and their values."""
        self._rows.append(int(row))
        # Copies: a reader may hand out views of a buffer it reuses.
        self._keys.append(np.array(keys, dtype=np.int32))
        self._values.append(np.array(values, dtype=np.float64))
        self.pending += int(keys.size)
        self.n_entries += int(keys.size)

    def _take_pending(self) -> _Rows:
        """Hand the waiting rows over and start again with none."""
        rows = (self._rows, self._keys, self._values)
        self._rows, self._keys, self._values = [], [], []
        self.pending = 0
        return rows

    def _transpose(self, waiting: _Rows) -> _Batch:
        numbers, keys, values = waiting
        sizes = [key.size for key in keys]
        starts = np.concatenate(([0], np.cumsum(sizes, dtype=np.int64)))
        columns = _in_column_order(
            np.concatenate(keys), np.concatenate(values), starts, self.span
        )
        rows = np.asarray(numbers, dtype=np.int64)[columns.indices]
        filled = np.flatnonzero(np.diff(columns.indptr))
        ends = np.append(columns.indptr[filled], rows.size).astype(np.int64)
        return _Batch(filled.astype(np.int64), ends, rows, columns.data)

    def bytes_needed(self) -> int:
        """Disk the waiting rows, and then the matrix, still need.

        The matrix is written while the batches are there, so every entry
        needs its place once more.
        """
        unwritten = self.pending + sum(entries for _, entries in self._writing)
        batches = 1 + len(self._writing)
        batch = 16 * unwritten + 16 * min(unwritten, (self.span + 1) * batches)
        return batch + matrix_file_bytes(self.n_entries, 0)

    def write_batch(self) -> None:
        """Have the waiting rows written to disk as one batch.

        Sorted and written by a thread of its own, while the caller reads
        on. At most :data:`BATCHES_IN_FLIGHT` are under way at a time, so
        a slow drive holds the reading up rather than filling the memory.
        An error of the thread is raised here, in a later call, or in
        :meth:`finish_writing`.
        """
        if not self._rows:
            return
        if self._folder is None:
            self._folder = self._new_folder()
        if self._writer is None:
            self._writer = ThreadPoolExecutor(1, thread_name_prefix="spill")
        self._collect(BATCHES_IN_FLIGHT - 1)
        entries = self.pending
        task = self._writer.submit(self._write, self._folder, self._take_pending())
        self._writing.append((task, entries))

    def _write(self, folder: Path, waiting: _Rows) -> Tuple[int, int]:
        if not self._files:
            for name in _Batch._fields:
                self._files.append(open(folder / name, "wb"))
        batch = self._transpose(waiting)
        for file, array in zip(self._files, batch):
            file.write(memoryview(np.ascontiguousarray(array)).cast("B"))
        return batch.columns.size, batch.rows.size

    def _collect(self, leave: int = 0) -> None:
        """Wait until at most ``leave`` batches are still being written."""
        while self._writing and (
            len(self._writing) > leave or self._writing[0][0].done()
        ):
            task, _ = self._writing.popleft()
            self._written.append(task.result())

    def finish_writing(self) -> None:
        """Wait for the batches under way; raises what went wrong with them."""
        self._collect()
        for file in self._files:
            file.flush()

    def _all_batches(self) -> List[_Batch]:
        """Every batch in the order written, then the rows still in memory."""
        self.finish_writing()
        batches = []
        if self._written and self._folder is not None:
            maps: List[Any] = [
                np.memmap(self._folder / name, dtype=dtype, mode="r")
                for name, dtype in zip(
                    _Batch._fields, (np.int64, np.int64, np.int64, np.float64)
                )
            ]
            column = entry = 0
            for number, (n_columns, n_entries) in enumerate(self._written):
                # ``starts`` has one more value per batch than ``columns``.
                start = column + number
                batches.append(
                    _Batch(
                        maps[0][column : column + n_columns],
                        maps[1][start : start + n_columns + 1],
                        maps[2][entry : entry + n_entries],
                        maps[3][entry : entry + n_entries],
                    )
                )
                column += n_columns
                entry += n_entries
        if self._rows:
            batches.append(self._transpose(self._take_pending()))
        return batches

    def _column_ranges(self, indptr: NDArray[np.int64]) -> Iterator[Tuple[int, int]]:
        """Ranges of columns holding about :data:`BATCH_ENTRIES` entries each."""
        lo = 0
        while lo < self.span:
            hi = int(np.searchsorted(indptr, indptr[lo] + BATCH_ENTRIES, side="right"))
            hi = max(min(hi - 1, self.span), lo + 1)
            yield lo, hi
            lo = hi

    def fill(self, assembly: CscAssembly, row_of: NDArray[np.int64]) -> None:
        """Place every row in ``assembly``, whose arrays are allocated.

        Args:
            assembly: Counted from the same rows, with every key a column.
            row_of: The table row of each row handed to :meth:`add`.
        """
        assert assembly.indptr is not None
        batches = self._all_batches()

        def place(columns: Tuple[int, int]) -> None:
            rows, values = self._columns(batches, *columns)
            assembly.place_columns(*columns, row_of[rows], values)

        # The ranges do not overlap, so neither do the threads' writes.
        ranges = self._column_ranges(assembly.indptr.astype(np.int64))
        pool = ThreadPoolExecutor(FILL_THREADS, thread_name_prefix="fill")
        try:
            for _ in pool.map(place, ranges):
                pass
        finally:
            pool.shutdown(wait=True, cancel_futures=True)

    @staticmethod
    def _columns(
        batches: List[_Batch], lo: int, hi: int
    ) -> Tuple[NDArray[np.int64], NDArray[np.float64]]:
        """The entries of columns ``lo`` to ``hi`` of every batch, column by column."""
        keys, rows, values = [], [], []
        for batch in batches:
            first, stop = np.searchsorted(batch.columns, (lo, hi))
            if first == stop:
                continue
            starts = np.asarray(batch.starts[first : stop + 1])
            piece = slice(int(starts[0]), int(starts[-1]))
            columns = (batch.columns[first:stop] - lo).astype(np.int32)
            keys.append(np.repeat(columns, np.diff(starts)))
            rows.append(batch.rows[piece])
            values.append(batch.values[piece])
        if not keys:
            return np.empty(0, dtype=np.int64), np.empty(0)
        sizes = np.concatenate(([0], np.cumsum([k.size for k in keys])))
        # Each batch stands in for a row: transposing puts its entries of a
        # column after those of the batches before it.
        key = np.concatenate(keys)
        order = _in_column_order(key, np.arange(key.size), sizes, hi - lo)
        placed: NDArray[np.int64] = order.data
        return np.concatenate(rows)[placed], np.concatenate(values)[placed]

    def release(self) -> None:
        """Drop every row and remove the files. Safe to call twice."""
        if self._writer is not None:
            # Its files are open until it is done, and cannot be removed.
            self._writer.shutdown(wait=True, cancel_futures=True)
            self._writer = None
        self._writing.clear()
        self._written = []
        for file in self._files:
            with suppress(OSError):  # a full disk fails the last flush again
                file.close()
        self._files = []
        self._rows, self._keys, self._values = [], [], []
        self.pending = 0
        if self._folder is not None:
            remove_scratch(self._folder)
            # Forgotten only once it is gone, so that a call after an
            # interrupted one tries again.
            if not self._folder.exists():
                self._folder = None

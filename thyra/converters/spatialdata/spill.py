"""The rows of a matrix, kept from the one read of the source until its size is known.

:class:`~thyra.converters.spatialdata.csc_assembly.CscAssembly` needs the
number of entries in every column before it can place the first value. It
used to get the values from a second read of the source. A
:class:`RowSpill` keeps them from the first one instead (design decision
D97).

Rows are gathered into batches of a bounded number of entries. A full
batch is transposed to column order in memory and written to three files:
where each column starts, the row of each entry, and its value. Once the
source is read, the matrix is filled one range of columns at a time, from
the slice of that range in every batch.

Within a column the entries come out in the order their rows were handed
in, exactly as :meth:`CscAssembly.scatter` leaves them, so everything the
assembly does afterwards (sorting rows that arrived out of order, summing
a position measured twice) is the same on both routes.
"""

from pathlib import Path
from typing import Any, Callable, Iterator, List, NamedTuple, Optional, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy import sparse

from .csc_assembly import CscAssembly, matrix_file_bytes, remove_scratch

#: Entries gathered before a batch is transposed, and entries of the matrix
#: filled at once. Bounds both steps to a few hundred megabytes.
BATCH_ENTRIES = 4_000_000


class _Batch(NamedTuple):
    """Some rows in column order: arrays, or read-only maps of their files."""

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
        self._batches: List[_Batch] = []
        self._rows: List[int] = []
        self._keys: List[NDArray[np.int32]] = []
        self._values: List[NDArray[np.float64]] = []
        #: Entries waiting in memory.
        self.pending = 0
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

    def _transpose_pending(self) -> _Batch:
        sizes = [keys.size for keys in self._keys]
        starts = np.concatenate(([0], np.cumsum(sizes, dtype=np.int64)))
        columns = _in_column_order(
            np.concatenate(self._keys),
            np.concatenate(self._values),
            starts,
            self.span,
        )
        rows = np.asarray(self._rows, dtype=np.int64)[columns.indices]
        self._rows, self._keys, self._values = [], [], []
        self.pending = 0
        return _Batch(columns.indptr.astype(np.int64), rows, columns.data)

    def bytes_needed(self) -> int:
        """Disk the waiting rows, and then the matrix, still need.

        The matrix is written while the batches are there, so every entry
        needs its place once more.
        """
        batch = 16 * self.pending + 8 * (self.span + 1)
        return batch + matrix_file_bytes(self.n_entries, 0)

    def write_batch(self) -> None:
        """Write the waiting rows to disk as one batch."""
        if not self._rows:
            return
        if self._folder is None:
            self._folder = self._new_folder()
        batch = self._transpose_pending()
        number = len(self._batches)
        mapped = []
        for name, array in zip(_Batch._fields, batch):
            path = self._folder / f"{name}_{number}.npy"
            np.save(path, array)
            mapped.append(np.load(path, mmap_mode="r") if array.size else array)
        self._batches.append(_Batch(*mapped))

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
        if self._rows:
            self._batches.append(self._transpose_pending())
        assert assembly.indptr is not None
        for lo, hi in self._column_ranges(assembly.indptr.astype(np.int64)):
            rows, values = self._columns(lo, hi)
            assembly.place_columns(lo, hi, row_of[rows], values)

    def _columns(
        self, lo: int, hi: int
    ) -> Tuple[NDArray[np.int64], NDArray[np.float64]]:
        """The entries of columns ``lo`` to ``hi`` of every batch, column by column."""
        keys, rows, values = [], [], []
        for batch in self._batches:
            starts = np.asarray(batch.starts[lo : hi + 1])
            piece = slice(int(starts[0]), int(starts[-1]))
            keys.append(np.repeat(np.arange(hi - lo, dtype=np.int32), np.diff(starts)))
            rows.append(batch.rows[piece])
            values.append(batch.values[piece])
        sizes = np.concatenate(([0], np.cumsum([k.size for k in keys])))
        # Each batch stands in for a row: transposing puts its entries of a
        # column after those of the batches before it.
        key = np.concatenate(keys)
        order = _in_column_order(key, np.arange(key.size), sizes, hi - lo)
        placed: NDArray[np.int64] = order.data
        return np.concatenate(rows)[placed], np.concatenate(values)[placed]

    def release(self) -> None:
        """Drop every row and remove the files. Safe to call twice."""
        self._batches = []
        self._rows, self._keys, self._values = [], [], []
        self.pending = 0
        if self._folder is not None:
            folder, self._folder = self._folder, None
            remove_scratch(folder)

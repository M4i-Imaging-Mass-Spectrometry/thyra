# thyra/converters/spatialdata/streaming_converter.py

"""The read loop of the SpatialData converter: every table built out of core.

What this module owns (design decision D24): the table units, one per z
plane or one for the volume (``_TableUnit``, ``_plan_tables``,
``_locate``); the two passes over the source (``_count_pass``,
``_scatter_pass``) and the per-spectrum step they share
(``_process_spectrum``); the refusal of a conversion nothing survived; the
per-region averages; and the finalize step that turns each unit's memmaps
into an AnnData, parses it through spatialdata's ``TableModel`` and gives
it its ``obs``, its per-spectrum statistics (``tic``, ``sum_sq``, ``nnz``,
``max_intensity``, ``median_all`` and ``uns["spectrum_statistics"]``, D90),
its shapes and its TIC image (``_finalize_table``, ``_table_obs``,
``_tic_image``).

- Pass 1 resamples every spectrum onto the common mass axis, in blocks
  where it can (``spectrum_blocks.binned_spectra``, D99), counts the
  entries each m/z column will hold, records which grid positions carry a
  spectrum and sets the entries aside (``entry_log.EntryLog``, D98). The
  matrix is laid out from those, in memory-mapped CSC arrays
  (``csc_assembly.CscAssembly``, shared with the sibling tables).
- Pass 2 is for a conversion that feeds sibling tables, or has no room to
  keep the entries: it resamples every spectrum again -- the strategy is
  deterministic -- and scatters it into those arrays.
- Each table is an AnnData over those memmaps and is written by
  spatialdata's own writer, so the matrix is never a scipy object in RAM
  and the on-disk layout is anndata's.
- One table per z plane (``handle_3d=False``) or one for the whole volume
  (``handle_3d=True``), the way the in-memory converters it replaced wrote
  them (D11).

What it deliberately does not do: lay the axis, build the strategy, read
the source's metadata, or write the store -- those are the lifecycle in
``base_spatialdata_converter.py``, which this subclasses. When the reader
hands its frames over as records, the sibling sinks are fed from these
same two passes (D5), but the sinks belong to ``SiblingTables``; this
module only asks for them and feeds them. It reads four things the base
lays for it -- the grid dimensions, the common mass axis, the strategy
and the region map -- and the base reads nothing of its state back: the
three hooks the base workflow calls, ``_create_data_structures``,
``_process_spectra`` and ``_finalize_data``, are the whole contract.
"""

import logging
import math
import numbers
from typing import Any, Dict, Generator, List, Literal, Optional, Tuple, Union

import numpy as np
import pandas as pd
import xarray as xr
from anndata import AnnData
from numpy.typing import NDArray
from spatialdata.models import Image2DModel, Image3DModel, TableModel
from spatialdata.transformations import Affine, Scale
from spatialdata.transformations import Sequence as SequenceTransform
from spatialdata.transformations import Translation
from tqdm import tqdm

from ...core.conversion_state import ConversionState
from ...errors import ConversionRefused
from ...metadata.schema import (
    MSI_OBS_ACQUISITION_ORDER_COLUMN,
    MSI_OBS_SPECTRUM_STATISTICS_COLUMNS,
    MSI_SPECTRUM_STATISTICS_UNS_KEY,
)
from .acquisition_frame import element_transformations
from .base_spatialdata_converter import BaseSpatialDataConverter
from .csc_assembly import (
    CscAssembly,
    disk_refusal,
    free_disk_bytes,
    index_dtype,
    matrix_file_bytes,
)
from .entry_log import EntryLog
from .source_state import SourceState, refuse_a_changed_source, source_state
from .spectrum_blocks import binned_spectra
from .spectrum_statistics import RowStatistics, statistics_block

logger = logging.getLogger(__name__)

#: The acquisition order of a grid position no spectrum has reached yet:
#: larger than any real one, so the first spectrum's order replaces it.
_NOT_ACQUIRED = np.iinfo(np.int64).max


def _obs_frame(adata: AnnData) -> pd.DataFrame:
    """``adata.obs`` as the DataFrame this converter built the table from.

    anndata types ``obs`` as a DataFrame or a lazily read ``Dataset2D``;
    a table built here in memory always holds the DataFrame.

    Raises:
        TypeError: When ``obs`` is anything else.
    """
    obs = adata.obs
    if not isinstance(obs, pd.DataFrame):
        raise TypeError(f"Expected obs as a DataFrame, got {type(obs).__name__}")
    return obs


def _column_sums_and_means(
    matrix: Any, n_rows: int
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The sum and the mean of each column of ``matrix`` over ``n_rows`` rows.

    Summed, then divided, so every store with finite column sums keeps the
    values it always had. A column whose sum overflows -- finite values
    near the float64 maximum -- is taken again dividing first, so a
    matrix of finite values never gets an infinite mean (issue #516). The
    sums are returned as summed: such a column keeps its non-finite sum,
    and its mean keeps the finite value. The matrix is summed once, for
    both the mean and ``uns["spectrum_statistics"]`` (D90).
    """
    rows = max(n_rows, 1)
    sums = np.asarray(matrix.sum(axis=0), dtype=np.float64).ravel()
    means = sums / rows
    overflowed = np.flatnonzero(~np.isfinite(means))
    if overflowed.size:
        columns = matrix[:, overflowed]
        means[overflowed] = np.asarray(
            (columns / rows).sum(axis=0), dtype=np.float64
        ).ravel()
    return sums, means


def _column_means(matrix: Any, n_rows: int) -> NDArray[np.float64]:
    """The mean of each column of ``matrix`` over its ``n_rows`` rows."""
    return _column_sums_and_means(matrix, n_rows)[1]


def _cell_centred_scale(pitches: List[float], axes: Tuple[str, ...]) -> Any:
    """Raster cells to micrometres, each cell centred on its own position.

    Cell ``i`` spans ``[i, i + 1)``; moving it back half a cell first puts
    its centre on ``i * pitch``, the position ``obs`` records (D32).
    """
    return SequenceTransform(
        [Translation([-0.5] * len(axes), axes=axes), Scale(pitches, axes=axes)]
    )


class _TableUnit:
    """One table of the store in the making: a z plane, or the whole volume.

    Holds what the two passes accumulate for it -- the column counts and
    the scattered matrix (``assembly``), which grid positions carry a
    spectrum (``occupancy``), the TIC raster and, when the reader knows
    it, each position's acquisition order -- and, once pass 1 is done,
    the row layout: ``kept_grid`` is the grid index of each table row and
    ``row_of_grid`` the table row of each grid position (-1 when dropped
    as empty). Pass 2 also hands each row it scatters to ``statistics``
    (D90), except the rows of repeated positions, which are taken from the
    finished matrix.

    Args:
        key: The table's element key (``{id}_z{z}`` or ``{id}``).
        region_key: The shapes element the table annotates.
        plane: The z plane this table covers, or ``None`` for a volume.
        n_grid: Grid positions the table may hold rows for.
        n_cols: Length of the mass axis.
        tic_shape: ``(n_y, n_x)`` for a plane, ``(n_z, n_y, n_x)`` for a
            volume.
        records_order: Whether every spectrum comes with its acquisition
            order (the reader's ``has_acquisition_order``).
    """

    def __init__(
        self,
        key: str,
        region_key: str,
        plane: Optional[int],
        n_grid: int,
        n_cols: int,
        tic_shape: Tuple[int, ...],
        records_order: bool = False,
    ) -> None:
        """Allocate the pass-1 accumulators; the matrix comes after pass 1."""
        self.key = key
        self.region_key = region_key
        self.plane = plane
        self.n_grid = int(n_grid)
        # Every m/z bin is a column, occupied or not: the summed table's
        # var is the mass axis, and an empty column is still a bin.
        self.assembly = CscAssembly(n_cols, n_rows=0, keep_empty_columns=True)
        self.occupancy = np.zeros(self.n_grid, dtype=bool)
        #: Positions a spectrum reached, empty or not. A position measured
        #: but left empty is dropped like one never measured, and the log
        #: tells the two apart (issue #516).
        self.measured = np.zeros(self.n_grid, dtype=bool)
        #: Positions the source gave more than one spectrum for. Their
        #: entries are summed into the one row the position gets, so both
        #: the row's TIC and pass 2's per-row check have to accumulate
        #: rather than compare a single spectrum (#241, #247).
        self.repeats = np.zeros(self.n_grid, dtype=bool)
        #: Pass 2's running total per repeated position, with the
        #: coordinate to name if it does not come out as pass 1's.
        self.observed: Dict[int, Tuple[float, Tuple[int, int, int]]] = {}
        self.tic = np.zeros(tic_shape, dtype=np.float64)
        #: Per grid position, the smallest acquisition order among the
        #: spectra it got; ``None`` when the reader does not know the
        #: order. A position no spectrum reached keeps the sentinel and
        #: never becomes a row, so no row can read it.
        self.acquisition_order: Optional[NDArray[np.int64]] = (
            np.full(self.n_grid, _NOT_ACQUIRED, dtype=np.int64)
            if records_order
            else None
        )
        self.kept_grid: Optional[NDArray[np.int64]] = None
        self.row_of_grid: Optional[NDArray[np.int64]] = None
        self.n_rows = 0
        self.n_cols = int(n_cols)
        #: The per-row statistics, created once the row count is known.
        self.statistics: Optional[RowStatistics] = None
        #: Where pass 1 sets its entries aside, when one read is enough.
        self.entries: Optional[EntryLog] = None

    def count(
        self,
        grid: int,
        mz_indices: NDArray[np.int_],
        values: NDArray[np.float64],
        order: Optional[int] = None,
    ) -> None:
        """Pass 1: one spectrum at grid position ``grid``.

        ``order`` is the spectrum's acquisition order, required when the
        unit records one.
        """
        self.assembly.count(grid, mz_indices)
        if self.entries is not None:
            self.entries.add(self.key, grid, mz_indices, values)
        if self.occupancy[grid]:
            # A pixel the source measured twice. One position is one row,
            # so the two spectra are summed into it -- what the COO route
            # got from ``coo.tocsc()`` before this engine replaced it --
            # and the assembly is told the repeats are coming.
            self.repeats[grid] = True
            self.assembly.merge_duplicates = True
        self.occupancy[grid] = True
        self.measured[grid] = True
        self.tic.reshape(-1)[grid] += values.sum()
        if self.acquisition_order is not None:
            if order is None:
                raise ValueError(
                    f"{self.key}: a spectrum reached the table without its "
                    "acquisition order"
                )
            # A row summed from two measurements was first measured at the
            # earlier one, whatever order the reader yields them in.
            if order < self.acquisition_order[grid]:
                self.acquisition_order[grid] = order

    def finish_counting(self, no_spectrum_note: str = "") -> None:
        """Decide which grid positions become rows, and in what order.

        ``no_spectrum_note`` adds another reason a position can have no
        spectrum to the log line, such as a reader's intensity threshold.

        Kept rows stay in grid order and keep their **grid index** as
        ``instance_id``: the index has gaps where the empty positions
        were, so a consumer can still recover the position from it. Only
        the row *offsets* are compacted, because the matrix has to be
        dense in its rows. Acquisitions are polygon-shaped and the grid
        is their bounding box, so the corners are the usual casualties
        (#88; on real ``pea.imzML`` 4,686 of 17,423 positions).
        """
        self.kept_grid = np.flatnonzero(self.occupancy).astype(np.int64)
        self.row_of_grid = np.full(self.n_grid, -1, dtype=np.int64)
        self.row_of_grid[self.kept_grid] = np.arange(
            self.kept_grid.size, dtype=np.int64
        )
        self.n_rows = int(self.kept_grid.size)
        self.assembly.n_rows = self.n_rows
        self.assembly.finish_counting()
        self.statistics = RowStatistics(self.n_rows, self.n_cols)
        n_dropped = self.n_grid - self.n_rows
        if n_dropped:
            # A measured spectrum left empty -- every peak below the
            # threshold or outside the mass range -- is not a position
            # outside the polygon, and was logged as one (issue #516).
            n_emptied = int(np.count_nonzero(self.measured & ~self.occupancy))
            logger.info(
                "%s: dropping %d empty pixel rows from obs (%d non-empty pixels "
                "remain): %d positions the reader gave no spectrum for (inside "
                "the bounding box but outside the acquisition polygon%s); %d "
                "measured spectra empty after processing.",
                self.key,
                n_dropped,
                self.n_rows,
                n_dropped - n_emptied,
                no_spectrum_note,
                n_emptied,
            )
        self.observed = {}
        n_repeats = int(np.count_nonzero(self.repeats))
        if n_repeats:
            logger.warning(
                "%s: %d pixel position(s) carry more than one spectrum. Their "
                "spectra are summed into the one row the position has, which "
                "is what the COO route stored before this one replaced it; "
                "the TIC image and the row agree on the sum.",
                self.key,
                n_repeats,
            )

    def row_of(self, grid: int) -> int:
        """Pass 2: the table row of grid position ``grid`` (-1 when dropped).

        Raises:
            RuntimeError: Before :meth:`finish_counting` decided the rows.
        """
        if self.row_of_grid is None:
            raise RuntimeError(f"{self.key}: the row layout is not decided yet")
        return int(self.row_of_grid[grid])

    def record_statistics(
        self, grid: int, row: int, values: NDArray[np.float64]
    ) -> None:
        """Pass 2: take the statistics of the row about to be scattered.

        A repeated position is skipped: its stored row is the sum of
        several spectra and exists only once the assembly merged them, so
        :meth:`finish_statistics` takes it from the finished matrix.
        """
        if self.statistics is None or self.repeats[grid]:
            return
        self.statistics.record(row, values)

    def finish_statistics(self, matrix: Any) -> None:
        """Take the rows of the repeated positions from the finished matrix."""
        if self.statistics is None or self.row_of_grid is None:
            return
        rows = self.row_of_grid[np.flatnonzero(self.repeats)]
        self.statistics.recompute_rows(matrix, np.sort(rows[rows >= 0]))

    def statistics_columns(self) -> Dict[str, NDArray[Any]]:
        """The five statistics columns of the table's rows.

        ``tic`` is read off the TIC image's own numbers, pass 1's totals,
        so a row and its pixel in the image are the same float.
        """
        if self.statistics is None or self.kept_grid is None:
            raise RuntimeError(f"{self.key}: the row layout is not decided yet")
        tic = self.tic.reshape(-1)[self.kept_grid].astype(np.float64)
        return self.statistics.columns(tic)

    def check_against_pass_one(
        self,
        grid: int,
        coords: Tuple[int, int, int],
        values: NDArray[np.float64],
    ) -> None:
        """Pass 2: refuse unless this position's total is the one pass 1 saw.

        A position the source gives one spectrum for is settled here. One
        it gives several for cannot be: pass 1 recorded the sum, so the
        running total is accumulated and
        :meth:`check_repeated_positions` compares it once the pass is
        over.

        Raises:
            ConversionRefused: When the two passes disagree.
        """
        total = float(np.sum(values))
        expected = float(self.tic.reshape(-1)[grid])
        if self.repeats[grid]:
            running = self.observed.get(grid, (0.0, coords))[0] + total
            self.observed[grid] = (running, coords)
            return
        if not _passes_agree(total, expected):
            raise ConversionRefused(_disagreement(self.key, coords, expected, total))

    def check_repeated_positions(self) -> None:
        """The same check for the positions whose spectra had to be summed.

        Raises:
            ConversionRefused: When the two passes disagree.
        """
        flat = self.tic.reshape(-1)
        for grid, (total, coords) in self.observed.items():
            expected = float(flat[grid])
            if not _passes_agree(total, expected):
                raise ConversionRefused(
                    _disagreement(self.key, coords, expected, total)
                )


#: How far pass 2's total for a pixel may sit from pass 1's before the
#: conversion is refused. The two passes run the same deterministic code
#: over the same spectrum, so the difference is normally exactly zero;
#: the tolerance is only there so a reader whose arithmetic is merely
#: re-associated between iterations is not refused for it. The divergence
#: this exists to catch was a factor of two.
PASS_AGREEMENT_RTOL = 1e-9


def _passes_agree(observed: float, expected: float) -> bool:
    """Whether pass 2's total for a pixel is pass 1's."""
    return math.isclose(observed, expected, rel_tol=PASS_AGREEMENT_RTOL, abs_tol=0.0)


def _disagreement(
    key: str, coords: Tuple[int, int, int], expected: float, observed: float
) -> str:
    """What to tell someone whose reader did not repeat itself."""
    x, y, z = coords
    return (
        f"{key}: the two passes over the source disagree at pixel "
        f"(x={x}, y={y}, z={z}). The pre-scan totalled {expected:.6g} for it "
        f"and the second pass totalled {observed:.6g}. This conversion "
        "read the source twice and the second read has to reproduce the first "
        "exactly; a reader whose iteration is not repeatable would otherwise "
        "write a store whose TIC image and average spectrum describe "
        "different data from its matrix."
    )


class StreamingSpatialDataConverter(BaseSpatialDataConverter):
    """Convert MSI data to SpatialData in two passes over the source.

    **Pass 1** resamples every spectrum onto the common mass axis, counts
    the entries each m/z column will hold and notes which grid positions
    carry a spectrum at all. **Pass 2** resamples every spectrum again --
    the resampling is deterministic -- and scatters its values straight
    to their final positions in memory-mapped CSC arrays. Each table is
    then an AnnData over those memmaps and goes through spatialdata's
    writer like any other element, so the matrix is never a scipy object
    in RAM and nothing here composes a Zarr layout by hand.

    Before v3.23 this was one of three converters. Two in-memory ones held
    the matrix as COO triples for one pass and converted it at the end;
    this one, the streaming route, hand-wrote the table's Zarr layout and
    wrote a single plane. Measured on the real files in ``test_data/``,
    warm, ``--no-optical``, before they were folded in (peak process RSS
    over the whole process tree, sampled at 50 ms):

    ===================  ==========  ===================  ==================
    dataset              spectra     one pass, in memory  two passes (this)
    ===================  ==========  ===================  ==================
    pea.imzML            12,737      12.2 s / 4.0 GB      15.7 s / 1.0 GB
    bellini.imzML        (36M nnz)   8.3 s / 1.1 GB       10.8 s / 0.6 GB
    TSF (33,800 px)      33,800      19.2 s / 5.1 GB      28.2 s / 1.3 GB
    TDF PASEF (713 px)   713         10.7 s / 0.42 GB     10.0 s / 0.40 GB
    ===================  ==========  ===================  ==================

    The second pass costs a quarter to a third of a small conversion and
    buys a peak memory that does not grow with the matrix; on a TDF the
    fused sibling passes (D5) already made the two routes equal. Design
    decision D11 records why the one-pass route went anyway.

    The route that preceded this one's second pass -- COO, count per row,
    CSR to a temporary Zarr, ``.tocsc()`` in RAM -- was measured against
    it on the mock reader before it was removed (D9): 7.4 s / 540 MB
    against 10.4 s / 655 MB at 16M non-zeros, 35.6 s / 1.1 GB against
    58.5 s / 1.9 GB at 64M. Note what those numbers do *not* say: peak
    RSS is not "~200 MB regardless of dataset size". Much of it is memmap
    pages, which count toward the working set while remaining evictable,
    and the ``var`` frame is O(bins) -- but "bounded" was never true and
    is not claimed here.
    """

    def __init__(
        self,
        *args,
        use_csc: Union[bool, Literal["auto"]] = "auto",
        **kwargs,
    ):
        """Initialize the converter.

        Args:
            *args: Arguments passed to BaseSpatialDataConverter
            use_csc: Kept for the callers that pinned the PCS route while a
                second one existed (Ousia's import wizard passes ``True``).
                ``True`` and ``"auto"`` both mean this route, which is the
                only one; ``False`` used to select the COO route and now
                raises, since there is nothing left for it to select.
            **kwargs: Keyword arguments passed to BaseSpatialDataConverter;
                ``handle_3d=True`` writes one table for the whole volume,
                the default writes one per z plane.

        Raises:
            ConversionRefused: On ``use_csc=False``. There is one route
                left for it to select, and falling through to it as if it
                had been chosen is how a caller ends up with the opposite
                of what they asked for. (``sparse_format`` is refused by
                the base converter: CSC is the only layout, design
                decision D10.)

        Note:
            Intensity thresholding (filtering noise below a minimum value) is
            handled at the reader level via the `intensity_threshold` parameter
            passed to the reader constructor.
        """
        super().__init__(*args, **kwargs)
        #: Each plane's table, once the pre-scan has met the plane.
        self._units_by_plane: Dict[int, _TableUnit] = {}
        #: The entries of the one read, while a conversion needs no second.
        self._entries: Optional[EntryLog] = None
        #: The source's files as they were before that read.
        self._source_before: SourceState = {}

        if use_csc is False:
            raise ConversionRefused(
                "use_csc=False selected the streaming COO route, which has been "
                "removed: the PCS route was faster and lighter at every size "
                "measured. Pass use_csc=True or leave it out."
            )

    def _suppress_reader_progress(self) -> None:
        """Suppress progress output from reader during the passes."""
        setattr(self.reader, "_quiet_mode", True)

    def _matrix_size_gb(self, units: List[_TableUnit]) -> float:
        """What the counted matrices come to, uncompressed, in GB.

        Not an estimate: the pre-scan has counted every entry by the time
        this is called, and the matrix is those entries -- eight bytes of
        value and four or eight of row index each. The store itself is
        smaller, because zarr compresses it, and a source with repeated
        coordinates ends with fewer entries than were counted because
        those are summed into one. Measured on
        ``TIMS-test-data/02_tiny_longramp_1465px``, converted with the
        defaults: 9,149,840 non-zeros, 0.10 GB here, 27 MB on disk. So
        the number is an upper bound, and it is on the right side to be
        one.

        It replaces an "Estimated output size" line that multiplied the
        *bounding box* by the bin count as though the matrix were dense
        and logged 40.3 GB for that dataset -- 2.5 GB for a 7.6 MB store,
        240.7 GB for a 329 MB one (issue #254). Since the route stopped
        being chosen by size (design decision D11) that number selected
        nothing, so the only thing left for it to do was talk somebody out
        of a conversion they had room for.

        Args:
            units: The tables, after their pre-scan.

        Returns:
            Size in gigabytes.
        """
        entry_bytes = 0
        n_entries = 0
        for unit in units:
            nnz = int(unit.assembly.n_nonzeros)
            n_entries += nnz
            entry_bytes += nnz * (8 + np.dtype(index_dtype(nnz, unit.n_rows)).itemsize)
        size_gb = entry_bytes / (1024**3)
        logger.info(
            "Matrix: %s non-zero entries over %s rows, %.2f GB uncompressed",
            f"{n_entries:,}",
            f"{sum(unit.n_rows for unit in units):,}",
            size_gb,
        )
        return size_gb

    # ------------------------------------------------------------------
    # The passes
    # ------------------------------------------------------------------

    def _process_spectrum(
        self, mzs: np.ndarray, intensities: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Resample one spectrum onto the axis: ``(bin indices, values)``.

        The indices are unique and ascending on every path -- what
        :class:`CscAssembly` requires of a row -- and carry no zeros.
        Deterministic, which is what lets pass 2 reproduce pass 1.

        Note: Intensity thresholding is handled at the reader level before data
        reaches this method. This method only handles resampling and zero filtering.

        Args:
            mzs: Mass values (already filtered by reader if threshold is set)
            intensities: Intensity values (already filtered by reader if threshold is set)

        Returns:
            Tuple of (mz_indices, resampled_intensities) with zeros filtered out
        """
        # Before either resampling method, so both are handed the same
        # spectrum and cannot disagree about it (issue #248).
        mzs, intensities = self._drop_unusable_intensities(mzs, intensities)

        if not self._resampling_config:
            # No resampling - map m/z values to indices directly. Entries
            # that share a bin (a repeated m/z) are summed so the CSC never
            # carries two values at one (row, col), and zeros are dropped
            # so a dense continuous-mode spectrum does not fill the matrix
            # with explicit zeros -- which the in-memory converters never
            # stored, and the hand-written layout did.
            mz_indices, values = self._coalesce_duplicate_bins(
                self._map_mass_to_indices(mzs), intensities
            )
            keep = values != 0
            if not bool(keep.all()):
                mz_indices, values = mz_indices[keep], values[keep]
            return mz_indices, values

        # One operator, chosen when the axis was built, called here once
        # per spectrum per pass. Both methods return the bins they fill
        # and nothing else: on a zero-suppressed profile source the dense
        # form of the TIC-preserving call -- interpolate onto every bin,
        # then mask -- was 35x the cost of reading the file.
        # A plain ValueError, not a ConversionRefused: nobody can act on
        # an internal invariant, and its traceback is the useful part
        # (thyra/errors.py names this one).
        if self._resampler is None:
            raise ValueError("Common mass axis is not initialized")
        return self._resampler.resample(mzs, intensities)

    def _plan_tables(self) -> List[_TableUnit]:
        """The tables known before the pre-scan: the volume, or a lone plane.

        A plane's table indexes its rows by ``y * n_x + x`` and is named
        ``{id}_z{z}``; the volume's by ``z * n_x * n_y + y * n_x + x`` and
        is named ``{id}``, with ``z`` and ``spatial_z`` in ``obs``. Those
        are the layouts the per-slice and volume converters wrote before
        they were folded in here, kept so a store reads back the same.

        With several planes and no volume, the list starts empty and the
        pre-scan adds a plane's table when it meets the plane's first
        spectrum (:meth:`_locate`). The z span is not the planes: a source
        stating z 1 and z 120 has two, and planning the 118 between cost a
        table, a scratch folder and a warning each (issue #495).
        """
        n_x, n_y, n_z = self._grid_dimensions()
        if self._common_mass_axis is None:
            raise ValueError("Common mass axis is not initialized")
        if self.handle_3d:
            return [
                _TableUnit(
                    self.dataset_id,
                    f"{self.dataset_id}_pixels",
                    None,
                    n_x * n_y * n_z,
                    len(self._common_mass_axis),
                    (n_z, n_y, n_x),
                    bool(self.reader.has_acquisition_order),
                )
            ]
        return [self._plane_unit(0)] if n_z == 1 else []

    def _plane_unit(self, z: int) -> _TableUnit:
        """A new table for plane ``z``."""
        n_x, n_y, _ = self._grid_dimensions()
        if self._common_mass_axis is None:
            raise ValueError("Common mass axis is not initialized")
        return _TableUnit(
            f"{self.dataset_id}_z{z}",
            f"{self.dataset_id}_z{z}_pixels",
            z,
            n_x * n_y,
            len(self._common_mass_axis),
            (n_y, n_x),
            bool(self.reader.has_acquisition_order),
        )

    def _create_data_structures(self) -> ConversionState:
        """Plan the tables and the accumulators the two passes fill.

        Returns:
            The mapping the base workflow threads through
            :meth:`_process_spectra`, :meth:`_finalize_data` and
            :meth:`_save_output`: the table units, the sibling sinks (or
            ``None``), the dataset-wide intensity accumulators, and the
            ``tables`` / ``shapes`` / ``images`` the finalize step fills.
        """
        if self._common_mass_axis is None:
            raise ValueError("Common mass axis is not initialized")

        units = self._plan_tables()
        self._units_by_plane = {
            unit.plane: unit for unit in units if unit.plane is not None
        }
        n_cols = len(self._common_mass_axis)
        # Each region adds to what a bin costs; asked again with them before
        # their arrays and the sibling sinks exist (issue #528).
        n_regions = len(set((self._region_map or {}).values()))
        if n_regions >= 2:
            self._refuse_wide_mass_axis(n_cols, max(len(units), 1), n_regions)
        if units:
            logger.info(
                "Streaming CSC: %s grid positions x %s m/z bins in %d table(s)",
                f"{sum(unit.n_grid for unit in units):,}",
                f"{n_cols:,}",
                len(units),
            )
        else:
            logger.info(
                "Streaming CSC: %s m/z bins, one table per plane the pre-scan "
                "finds a spectrum on",
                f"{n_cols:,}",
            )

        # The sibling tables' sinks, fed from the two passes below when the
        # reader hands its frames over as records (design decision D5): one
        # raw read per frame per pass for every table. Only for a single
        # table -- the sinks take one row space -- which every source with
        # frame records (a Bruker TDF) has; a multi-plane source scans on
        # its own per plane, as it always did.
        passes = (
            self.siblings.fused_passes(self._sibling_context(), units[0].key)
            if len(units) == 1
            else None
        )

        # ``mode`` ("3d_volume" / "2d_slices") is not carried: it restated
        # ``self.handle_3d``, which every stage already has, and nothing in
        # the package ever read it back (issue #273).
        state = ConversionState(
            units=units,
            passes=passes,
            var_df=self._create_mass_dataframe(),
        )

        # Per-region accumulators for multi-region datasets. Unlike the
        # per-table average these stay dataset-wide, because a region is:
        # ``get_region_map`` is keyed on ``(x, y)`` with no z, so one
        # region is one in-plane footprint sampled on every plane. See
        # _finalize_table for what that means for a multi-plane store.
        # Only for two regions or more: one region's mean is the table's
        # own average_spectrum, so a single-region store does not get the
        # same vector twice (D57).
        unique_regions = sorted(set((self._region_map or {}).values()))
        if len(unique_regions) >= 2:
            state.region_total_intensity = {
                r: np.zeros(n_cols, dtype=np.float64) for r in unique_regions
            }
            state.region_row_count = {r: 0 for r in unique_regions}

        return state

    def _grid_dimensions(self) -> Tuple[int, int, int]:
        """The declared ``(n_x, n_y, n_z)``, which initialization sets.

        Raises:
            ValueError: When the dimensions were never read.
        """
        if self._dimensions is None:
            raise ValueError("Dimensions are not initialized")
        return self._dimensions

    def _locate(
        self,
        units: List[_TableUnit],
        x: int,
        y: int,
        z: int,
        create: bool = False,
    ) -> Tuple[Optional[_TableUnit], int]:
        """The table a coordinate belongs to and its grid index there.

        ``(None, -1)`` for a coordinate outside the declared grid. Left
        unchecked, a negative coordinate is a legal negative numpy index
        and wraps silently onto an unrelated pixel; a ``z`` past the
        planes would pick a table that does not exist.

        ``create`` is the pre-scan's: a plane with no table yet gets one,
        appended to ``units``. Later passes only look tables up, so a
        plane the pre-scan gave no table gives ``(None, -1)``.
        """
        n_x, n_y, n_z = self._grid_dimensions()
        if not (0 <= x < n_x and 0 <= y < n_y and 0 <= z < n_z):
            return None, -1
        if self.handle_3d:
            return units[0], z * n_x * n_y + y * n_x + x
        by_plane = self._units_by_plane
        unit = by_plane.get(z)
        if unit is None:
            if not create:
                return None, -1
            unit = self._plane_unit(z)
            unit.entries = self._entries
            by_plane[z] = unit
            units.append(unit)
        return unit, y * n_x + x

    def _on_an_unmet_plane(
        self, units: List[_TableUnit], coords: Tuple[int, int, int]
    ) -> bool:
        """Whether an in-grid coordinate sits on a plane the pre-scan gave no table."""
        if self.handle_3d:
            return False
        n_x, n_y, n_z = self._grid_dimensions()
        x, y, z = coords
        in_grid = 0 <= x < n_x and 0 <= y < n_y and 0 <= z < n_z
        return in_grid and z not in self._units_by_plane

    def _has_row(self, units: List[_TableUnit], coords: Tuple[int, int, int]) -> bool:
        """Whether a position has a row in the summed table of its plane or volume.

        Asked once the passes have decided the rows, by the raw mobility
        pass that reads the source on its own (D58).
        """
        x, y, z = coords
        unit, grid = self._locate(units, int(x), int(y), int(z))
        return unit is not None and unit.row_of(grid) >= 0

    def _iter_pass_spectra(self, passes: Any, phase: str) -> Generator[
        Tuple[Tuple[int, int, int], Optional[int], Any, Any, Any],
        None,
        None,
    ]:
        """The summed spectra of one pass, with the frame record they came from.

        Yields ``(coords, order, mzs, intensities, frame)``: ``order`` is
        the spectrum's acquisition order, or ``None`` when the reader does
        not know it, and ``frame`` is the record the sinks are fed from,
        or ``None`` when the pass reads the summed spectra directly (no
        sinks, or a reader without records). A frame whose summed spectrum
        is empty is not yielded, exactly as ``iter_spectra`` never yields
        it, but the sinks of ``phase`` (``"count"`` or ``"scatter"``) still
        see it with no row, which is what their own pass would have shown
        them.
        """
        ordered = bool(self.reader.has_acquisition_order)
        if passes is None or passes.empty:
            if ordered:
                for (
                    coords,
                    order,
                    mzs,
                    intensities,
                ) in self.reader.iter_spectra_with_acquisition_order():
                    yield coords, order, mzs, intensities, None
                return
            for coords, mzs, intensities in self.reader.iter_spectra():
                yield coords, None, mzs, intensities, None
            return
        feed = getattr(passes, phase)
        for frame in self.reader.iter_frame_scans():
            spectrum = frame.spectrum()
            if spectrum is None:
                feed(frame, None)
                continue
            order = frame.acquisition_order if ordered else None
            yield frame.coords, order, spectrum[0], spectrum[1], frame

    def _process_spectra(self, state: ConversionState) -> None:
        """Read the source: count, size the arrays, put the entries in place.

        One read is enough when only the summed table is built: pass 1 sets
        its entries aside (:class:`EntryLog`) and the matrix is laid out from
        them. The sibling sinks need the frames again once they are sized,
        so with ``passes`` the source is read twice, as it is when there is
        no room to keep the entries (D98).
        """
        units: List[_TableUnit] = state.units
        passes = state.passes

        logger.info("Step 1/3: Reading the source (counting entries per column)...")
        if passes is None:
            self._warn_of_a_small_drive()
            self._source_before = source_state(getattr(self.reader, "data_path", None))
            self._set_entries_aside(units)
        self._count_pass(state)
        if self._entries is not None:
            self._entries.finish()
            refuse_a_changed_source(self._source_before)
        # The pre-scan adds plane tables in the order it meets the planes;
        # the store lists them by plane.
        units.sort(key=lambda unit: -1 if unit.plane is None else unit.plane)

        logger.info("Step 2/3: Allocating memory-mapped CSC arrays...")
        threshold = self._intensity_threshold()
        note = (
            ""
            if threshold is None
            else f", or every peak below --intensity-threshold {threshold:g}"
        )
        for unit in units:
            unit.finish_counting(note)

        # The rows that are written, not the spectra that were read: a
        # position measured twice is one row, and an empty or out-of-grid
        # spectrum is none. The root attrs report this as
        # ``non_empty_pixels``, where it used to be the reader's spectrum
        # count and so disagreed with the table it described (#241).
        self._non_empty_pixel_count = sum(unit.n_rows for unit in units)

        # Before anything is allocated and before the source is read a
        # second time: a conversion with no row has nothing left to do
        # and no store to write (#242).
        self._refuse_an_empty_conversion(state)
        # The pre-scan has met every plane, so the tables are known now;
        # then the counted matrix files against the drive (issue #528).
        if len(units) > 1:
            self._refuse_wide_mass_axis(
                units[0].assembly.span,
                len(units),
                len(set((self._region_map or {}).values())),
            )
        self._make_room_for_the_matrices(units)
        self.siblings.refuse_a_full_disk((unit.assembly for unit in units), passes)
        self._finish_region_averages(state)

        for unit in units:
            unit.assembly.allocate(
                self.siblings.register_scratch("summed", unit.assembly)
            )

        self._matrix_size_gb(units)

        if passes is not None:
            passes.finish_counting(units[0].n_rows, self.siblings.register_scratch)
            if units[0].repeats.any():
                # A position measured twice is scattered twice into every
                # table fed from these passes, not just the summed one.
                passes.merge_duplicate_rows()

        if self._lay_out(units):
            return
        logger.info("Step 3/3: Processing spectra and scattering to CSC...")
        self._scatter_pass(state)
        if passes is not None:
            passes.finish_scattering()
            self.siblings.take_fused_results(passes)

    def _set_entries_aside(self, units: List[_TableUnit]) -> None:
        """Have pass 1 keep what it reads, so that no second pass is needed."""
        n_x, n_y, n_z = self._grid_dimensions()
        if self._common_mass_axis is None:
            raise ValueError("Common mass axis is not initialized")
        entries = EntryLog(
            len(self._common_mass_axis),
            n_x * n_y * (n_z if self.handle_3d else 1),
            lambda: self.siblings.register_scratch("entries", entries),
            watch=lambda: self._refuse_what_cannot_succeed(units),
        )
        self._entries = entries
        for unit in units:
            unit.entries = entries

    def _warn_of_a_small_drive(self) -> None:
        """Say before the read when the drive may not hold the matrix.

        Only a warning: the peaks a source states are not the entries a
        matrix gets. Resampling merges some and a mass range drops some.
        """
        n_peaks = self.reader.get_essential_metadata().total_peaks
        folder = self.siblings.store_path().parent
        free = free_disk_bytes(folder)
        if free is None or not n_peaks:
            return
        needed = matrix_file_bytes(n_peaks, 0)
        if needed > free:
            logger.warning(
                "The source states %s peaks. If all are kept, the matrix needs "
                "%.2f GB in %s, and that drive has %.2f GB free. The conversion "
                "stops during the read if it does not fit.",
                f"{n_peaks:,}",
                needed / 1024**3,
                folder,
                free / 1024**3,
            )

    def _refuse_what_cannot_succeed(self, units: List[_TableUnit]) -> None:
        """During the one read: stop as soon as its end would be a refusal.

        Raises:
            ConversionRefused: When a file of the source changed, or the
                entries counted so far already need more than the drive has.
        """
        refuse_a_changed_source(self._source_before)
        folder = self.siblings.store_path().parent
        free = free_disk_bytes(folder)
        if free is None or self._entries is None:
            return
        # The entries set aside go first when the drive runs short.
        refusal = disk_refusal(
            sum(matrix_file_bytes(unit.assembly.n_nonzeros, 0) for unit in units),
            folder,
            free_bytes=free + self._entries.bytes_on_disk,
            warn=False,
            what="the matrix files of the spectra read so far",
        )
        if refusal is not None:
            raise ConversionRefused(refusal)

    def _make_room_for_the_matrices(self, units: List[_TableUnit]) -> None:
        """Drop the entries set aside when the drive cannot hold both."""
        if self._entries is None or not self._entries.bytes_on_disk:
            return
        needed = sum(
            matrix_file_bytes(unit.assembly.n_nonzeros, unit.n_rows) for unit in units
        )
        free = free_disk_bytes(self.siblings.store_path().parent)
        if free is not None and needed > free:
            logger.info(
                "The drive cannot hold the matrix beside the spectra of the "
                "first read; the source will be read a second time instead"
            )
            self._entries.drop()

    def _lay_out(self, units: List[_TableUnit]) -> bool:
        """Build every matrix from the entries of the one read.

        Returns:
            False when a second read of the source has to do it.
        """
        entries = self._entries
        if entries is None or not entries.usable:
            return False
        logger.info("Step 3/3: Laying out the matrix from the spectra read...")
        for unit in units:
            if unit.row_of_grid is None or unit.statistics is None:
                raise RuntimeError(f"{unit.key}: the row layout is not decided yet")
            if not unit.n_rows:
                continue
            entries.fill_statistics(
                unit.key, unit.statistics, unit.row_of_grid, unit.repeats
            )
            if not entries.fill(unit.key, unit.assembly, unit.row_of_grid):
                return False
        entries.release()
        return True

    def _kept_in_plane_xy(
        self, unit: _TableUnit
    ) -> Tuple[NDArray[np.int64], NDArray[np.int64]]:
        """The in-plane ``(x, y)`` of one table's rows, in row order."""
        if unit.kept_grid is None or self._dimensions is None:
            raise RuntimeError("The row layout is not decided yet")
        n_x, n_y, _ = self._dimensions
        kept = unit.kept_grid
        in_plane = kept % (n_x * n_y) if unit.plane is None else kept
        return in_plane % n_x, in_plane // n_x

    def _refuse_an_empty_conversion(self, state: ConversionState) -> None:
        """Refuse a conversion in which no position carries a spectrum.

        Such a run used to report success: ``convert_msi`` returned
        ``True``, the CLI exited 0, and a store was written with no table,
        no image and no shapes -- while the log said "No non-zero entries
        found!" and, per plane, "no position carries a spectrum". A
        calling script saw a finished conversion and a zarr it could not
        read a spectrum out of (issue #242).

        Checked here, on the row count, rather than on the empty
        ``tables`` mapping in ``_save_output``: the pre-scan has just
        settled every table's rows, a full second read of the source is
        still ahead, and the same count covers every route into the empty
        store -- an all-zero source, every spectrum empty, every peak
        outside a narrowed resampling range, every coordinate off the
        grid.

        A **multi-plane** source with some empty planes is not refused.
        Those planes are dropped with a warning and the rest are written,
        which is the #88 behaviour: an acquisition is polygon-shaped and
        its bounding box has empty corners. Only a conversion with no row
        anywhere is refused.

        Raises:
            ConversionRefused: When no table would have a single row.
        """
        if self._non_empty_pixel_count > 0:
            return

        raise ConversionRefused(
            f"{self.dataset_id}: no pixel carries a spectrum, so there is no "
            f"table to write -- {self._why_nothing_survived(state)}. "
            f"Nothing was written to {self.output_path}."
        )

    def _why_nothing_survived(self, state: ConversionState) -> str:
        """Which of the routes into an empty store this conversion took.

        "Every spectrum was empty" and "every peak fell outside
        250-1200 m/z" send a user to different places, so the refusal has
        to tell them apart rather than name the possibilities. Each test
        is on a total rather than on a counter being non-zero: a
        resampled axis lands a few tenths of a mDa inside the source's
        own range, so two of a spectrum's twenty peaks falling off its
        ends is routine and says nothing about why the store is empty.

        Both peak counters are read after pass 1 and before pass 2, so
        they hold that one pass's totals -- they count resample calls,
        and an ordinary conversion resamples every spectrum twice.
        """
        pixel_count = int(state.pixel_count)
        off_grid = int(state.out_of_grid_spectra)
        peaks_in = int(state.input_peaks)

        # A reader skips a spectrum its threshold emptied, so a threshold
        # above every peak looked like a source with no spectra (#516).
        threshold = self._intensity_threshold()
        if threshold is not None and (pixel_count == 0 or peaks_in == 0):
            return (
                f"every peak was below --intensity-threshold {threshold:g}, "
                "or the source holds none -- lower the threshold to keep them"
            )
        if pixel_count == 0:
            return "the reader yielded no spectra at all"
        if off_grid == pixel_count:
            n_x, n_y, n_z = self._grid_dimensions()
            return (
                f"all {pixel_count} spectra sat outside the declared "
                f"{n_x}x{n_y}x{n_z} grid"
            )
        if peaks_in == 0:
            return "every spectrum the reader yielded was empty"
        if self._unusable_intensities >= peaks_in:
            return (
                "every intensity was dropped as not a measurement "
                "(non-finite, negative, or at a non-finite m/z)"
            )
        usable = peaks_in - self._unusable_intensities
        if self._resampler is not None and self._resampler.out_of_range_peaks >= usable:
            lo_mz, hi_mz = self._resampler.kept_range
            config = self._resampling_config
            if config is not None and config.mass_axis_sha256 is not None:
                fix = (
                    "plan again with this source among the sources, or widen "
                    "the plan's range, to keep them"
                )
            else:
                fix = (
                    "widen the resampling range (--resample-min-mz / "
                    "--resample-max-mz) to keep them"
                )
            return (
                "every peak fell outside the target mass range "
                f"[{lo_mz:.4f}, {hi_mz:.4f}] m/z -- {fix}"
            )
        return "every intensity in the source is zero"

    def _intensity_threshold(self) -> Optional[float]:
        """The reader's ``--intensity-threshold``, or ``None`` when none is set."""
        threshold = getattr(self.reader, "intensity_threshold", None)
        if isinstance(threshold, numbers.Real):
            return float(threshold)
        return None

    def _finish_region_averages(self, state: ConversionState) -> None:
        """Divide each region's summed intensity by the rows it covers.

        The numerator is every spectrum that got a row in the region, so
        the denominator has to be rows too, exactly as for the per-table
        average (#243): counting the spectra fed in instead made a region
        holding a position the source measured twice come out low by that
        position's share.

        Regions stay dataset-wide, spanning z. That is what a region *is*
        here -- ``get_region_map`` is keyed on ``(x, y)`` and has no z
        component, so one region is one in-plane footprint sampled on
        every plane, and splitting it per plane would answer a question
        the source never asked.

        A region with no row has no mean, so it gets no entry (issue
        #496): dividing by ``max(rows, 1)`` wrote it a vector of zeros.
        """
        region_total = state.region_total_intensity
        rows = state.region_row_count
        if region_total is None or rows is None:
            return

        for unit in state.units:
            x_idx, y_idx = self._kept_in_plane_xy(unit)
            numbers, counts = np.unique(
                self.build_region_numbers(x_idx, y_idx), return_counts=True
            )
            for region, count in zip(numbers.tolist(), counts.tolist()):
                if region in rows:
                    rows[region] += int(count)

        # The accumulators exist only for a map of two regions or more
        # (D57), so a multi-region store keeps the key even when only one
        # of its regions holds rows.
        state.avg_spectrum_per_region = {
            str(region): total / rows[region]
            for region, total in region_total.items()
            if rows.get(region, 0) > 0
        }

    def _note_emptied(
        self,
        units: List[_TableUnit],
        unit: Optional[_TableUnit],
        grid: int,
        coords: Tuple[int, int, int],
        emptied_early: Dict[int, List[int]],
    ) -> None:
        """Pass 1: record a measured spectrum that was left empty.

        On a plane with no table yet, the position waits in
        ``emptied_early`` until :meth:`_mark_emptied_early`: the table may
        come later, and its log counts the position as measured.
        """
        if unit is not None:
            unit.measured[grid] = True
        elif self._on_an_unmet_plane(units, coords):
            x, y, z = coords
            n_x = self._grid_dimensions()[0]
            emptied_early.setdefault(z, []).append(y * n_x + x)

    def _mark_emptied_early(self, emptied_early: Dict[int, List[int]]) -> None:
        """After pass 1: mark the positions :meth:`_note_emptied` held back."""
        for plane, grids in emptied_early.items():
            met = self._units_by_plane.get(plane)
            if met is not None:
                met.measured[grids] = True

    def _count_pass(self, state: ConversionState) -> None:
        """Pass 1: count entries per column, TIC, occupancy, region totals.

        The mean spectrum is *not* accumulated here. It is each table's
        own column sums divided by its own rows, and both are read off the
        finished matrix in :meth:`_finalize_table` (#243).

        Also feeds the sibling tables' pass-1 sinks, when ``passes`` is
        set, from the same frame read (see ``fused_passes.py``).
        """
        units: List[_TableUnit] = state.units
        passes = state.passes
        region_total = state.region_total_intensity
        region_map = self._region_map

        pixel_count = 0
        n_out_of_bounds = 0
        # Peaks handed in, before anything is dropped. The empty-store
        # refusal tells its causes apart by comparing the dropped totals
        # with this one (see _why_nothing_survived).
        n_input_peaks = 0
        # Empty spectra measured on a plane that has no table yet, by plane:
        # the table may come later, and its log counts them as measured.
        emptied_early: Dict[int, List[int]] = {}
        self._suppress_reader_progress()

        with tqdm(
            total=self._get_total_spectra_count(),
            desc="Pre-scan" if passes is None else "Pre-scan + sibling tables",
            unit="spectrum",
        ) as pbar:
            for coords, order, n_peaks, frame, (mz_indices, values) in binned_spectra(
                self._iter_pass_spectra(passes, "count"),
                self._process_spectrum,
                self._resampler if self._resampling_config else None,
            ):
                x, y, z = coords
                n_input_peaks += n_peaks
                nnz = int(mz_indices.size)
                unit, grid = self._locate(units, x, y, z, create=nnz > 0)
                if nnz == 0:
                    self._note_emptied(units, unit, grid, coords, emptied_early)

                if frame is not None and passes is not None:
                    # The row the sinks count under is the grid position,
                    # which is the table row's own order: rows are numbered
                    # in grid order once the empty positions are dropped.
                    # A spectrum that gets no row (empty, or off the grid)
                    # is a pixel the siblings skip, as their own pass
                    # skips one that is not in obs.
                    gets_row = nnz > 0 and unit is not None
                    passes.count(frame, grid if gets_row else None)

                if nnz > 0:
                    # Column counts, TIC and occupancy all describe a
                    # spectrum that is going to get a row, so all three sit
                    # behind the bounds check: a reader yielding a
                    # coordinate outside the declared dimensions would
                    # otherwise wrap round and land on an unrelated pixel,
                    # and counting it would reserve slots the scatter pass
                    # never writes -- explicit zeros, out of order, which
                    # scipy reports as a non-canonical matrix.
                    if unit is not None:
                        unit.count(grid, mz_indices, values, order)

                        # Behind the same check, and for the same reason
                        # the per-table average is taken over rows: the
                        # numerator has to be the current the store
                        # actually holds. A spectrum off the grid is
                        # written nowhere, so it belongs in no mean
                        # (#243). Indices are unique within a spectrum,
                        # so the fancy-indexed add is exact.
                        if region_total is not None and region_map is not None:
                            region = region_map.get((x, y), -1)
                            if region in region_total:
                                region_total[region][mz_indices] += values
                    else:
                        n_out_of_bounds += 1

                pixel_count += 1
                pbar.update(1)

        self._mark_emptied_early(emptied_early)

        total_nnz = sum(unit.assembly.n_nonzeros for unit in units)
        if total_nnz == 0:
            logger.warning("No non-zero entries found!")
        logger.info(
            "  Pre-scan complete: %s entries across %s columns",
            f"{total_nnz:,}",
            f"{len(state.var_df):,}",
        )
        if n_out_of_bounds:
            n_x, n_y, n_z = self._grid_dimensions()
            logger.warning(
                "%d spectra sat outside the declared %dx%dx%d grid and were "
                "skipped: their coordinates fall beyond the raster the source "
                "declares, so there is no pixel to write them to.",
                n_out_of_bounds,
                n_x,
                n_y,
                n_z,
            )

        # ``pixel_count`` is every spectrum the reader yielded. It is not
        # the table's row count -- an empty spectrum gets no row, an
        # out-of-grid one gets no row, and a position measured twice gets
        # one -- so ``non_empty_pixels`` is set from the rows in
        # _process_spectra rather than from here (#241), and no average is
        # taken over it any more (#243). All it sizes now is pass 2's
        # progress bar, which counts the same spectra pass 1 walked.
        state.pixel_count = pixel_count
        state.out_of_grid_spectra = n_out_of_bounds
        state.input_peaks = n_input_peaks

    def _scatter_pass(self, state: ConversionState) -> None:
        """Pass 2: resample every spectrum again and scatter it into its table.

        Same resampling as the pre-scan, so the two passes agree on which
        rows exist and how many entries each column holds; the assembly
        checks that agreement before it hands the matrix out. With
        ``passes`` it also scatters the sibling tables from the same
        frame read.

        The assembly's check is on *counts*, and counts are not enough. A
        reader whose second iteration hands back the same number of
        entries with different values wrote a store in which ``X`` came
        from pass 2 while the TIC image and ``average_spectrum`` came from
        pass 1 -- measured, on a probe reader that scaled its values:
        ``TIC sum=147066`` against ``X.sum=294132``, and nothing said so
        (issue #247). Pass 1 already recorded each position's total in
        ``unit.tic``, so pass 2 compares the row it is about to scatter
        with it and refuses on the first disagreement. That also catches
        two pixels exchanging spectra, which no count can.
        """
        units: List[_TableUnit] = state.units
        passes = state.passes

        # Reset reader for second pass. For real readers (ImzML, Bruker),
        # iter_spectra() is a generator factory that creates a fresh
        # iterator each time; a mock reader with random data reseeds.
        if hasattr(self.reader, "reset"):
            self.reader.reset()
        self._suppress_reader_progress()

        with tqdm(
            total=state.pixel_count,
            desc="Scatter to CSC" if passes is None else "Scatter to CSC + siblings",
            unit="spectrum",
        ) as pbar:
            for coords, _, mzs, intensities, frame in self._iter_pass_spectra(
                passes, "scatter"
            ):
                x, y, z = coords
                mz_indices, values = self._process_spectrum(mzs, intensities)
                unit, grid = self._locate(units, x, y, z)

                # Table row for this grid position -- not the grid index
                # itself, because the empty positions are dropped and the
                # rows compacted. row_of_grid comes from the same pre-scan
                # that sized the columns, so the two agree by construction;
                # a position with no row (empty, or a coordinate outside
                # the grid, both skipped there) comes back as -1.
                row = -1
                if mz_indices.size > 0 and unit is not None:
                    unit.check_against_pass_one(grid, coords, values)
                    row = unit.row_of(grid)
                elif mz_indices.size > 0 and self._on_an_unmet_plane(units, coords):
                    # Pass 1 gave this plane no table because nothing on it
                    # survived; finding current there now is the same
                    # disagreement check_against_pass_one refuses.
                    raise ConversionRefused(
                        _disagreement(
                            f"{self.dataset_id}_z{z}",
                            coords,
                            0.0,
                            float(np.sum(values)),
                        )
                    )

                if frame is not None and passes is not None:
                    passes.scatter(frame, row if row >= 0 else None)
                if row >= 0 and unit is not None:
                    unit.assembly.scatter(row, mz_indices, values)
                    # The row's final values are in hand here, so its
                    # statistics need no further pass over the data (D90).
                    unit.record_statistics(grid, row, values)

                pbar.update(1)

        for unit in units:
            unit.check_repeated_positions()

        logger.info("  Scatter complete")

    # ------------------------------------------------------------------
    # From memmaps to elements
    # ------------------------------------------------------------------

    def _finalize_data(self, state: ConversionState) -> None:
        """Build every table, its shapes and its TIC image from the memmaps.

        Args:
            state: What the passes filled.
        """
        for unit in state.units:
            if unit.n_rows == 0:
                logger.warning(
                    "%s: no position carries a spectrum; no table is written " "for it",
                    unit.key,
                )
                continue
            self._finalize_table(state, unit)

        # Add optical images if available
        self.optical.add_images(state.images)

    def _finalize_table(self, state: ConversionState, unit: _TableUnit) -> None:
        """One table over its memmaps, parsed, with its shapes and TIC image."""
        # The matrix is canonical as scattered when the reader handed its
        # pixels over in raster order (rows are numbered in raster order,
        # so every column's row indices are ascending); the assembly
        # sorts each column in place otherwise, and checks that pass 2
        # wrote every slot pass 1 counted. The constructor takes the
        # memmaps without copying them.
        matrix = unit.assembly.matrix()
        logger.info("%s: %s non-zero entries (CSC)", unit.key, f"{matrix.nnz:,}")
        unit.finish_statistics(matrix)

        adata = AnnData(
            X=matrix,
            obs=self._table_obs(unit),
            var=state.var_df.copy(),
        )

        # This table's own mean spectrum, taken from this table's own
        # matrix: the column sums over the rows that were written. Until
        # #243 a multi-slice source converted as 2D put one dataset-wide
        # vector in every plane's table, and the ratio to the plane's real
        # mean was measured at 1.96 / 0.996 / 0.67 across three planes of
        # a source scaled by z. Read off the matrix rather than
        # accumulated alongside it so it *is* ``X.mean(axis=0)``, which is
        # what docs/output-format.md promises and what Ousia reads, rather
        # than a second number that has to be kept in step with it.
        sums, means = _column_sums_and_means(matrix, unit.n_rows)
        adata.uns["average_spectrum"] = means
        # The sums the means were divided from, beside the per-row
        # statistics in obs: together they describe the table as stored.
        adata.uns[MSI_SPECTRUM_STATISTICS_UNS_KEY] = statistics_block(sums)
        # The per-region means stay dataset-wide, because a region has no
        # z: see _finish_region_averages. On a multi-plane store they
        # therefore describe a wider population than the key above, which
        # docs/output-format.md says out loud.
        per_region = state.avg_spectrum_per_region
        if per_region is not None:
            adata.uns["average_spectrum_per_region"] = per_region

        # Decide on the sibling tables first so uns can name them, then
        # run the raw mobility pass once for the heatmap and the grid's
        # discovery together, before uns is built -- unless both were fed
        # from the summed table's own passes already (see
        # SiblingTables.fused_passes, which also planned the siblings of
        # the one table it serves; planning is idempotent per key, so this
        # re-decides nothing it already decided).
        sibling_ctx = self._sibling_context()
        self.siblings.plan(sibling_ctx, unit.key)
        self.siblings.prepare_scans(
            sibling_ctx,
            self._sibling_obs(adata),
            z_value=unit.plane,
            has_row=lambda coords: self._has_row(state.units, coords),
        )

        # Add MSI metadata to .uns
        self._add_metadata_to_uns(adata)

        # Per-spectrum statistics: after the position columns and
        # ``acquisition_order``, before ``instance_key``. They describe the
        # summed table's rows, so the siblings are handed the frame without
        # them (see _sibling_obs).
        for name, column in unit.statistics_columns().items():
            adata.obs[name] = column

        # Make sure instance_key is a string column
        adata.obs["instance_key"] = adata.obs.index.astype(str)

        table = TableModel.parse(
            adata,
            region=unit.region_key,
            region_key="region",
            instance_key="instance_key",
        )

        state.tables[unit.key] = table
        state.shapes[unit.region_key] = self._create_pixel_shapes(adata)
        self.siblings.attach(
            sibling_ctx,
            state.tables,
            unit.key,
            unit.region_key,
            self._sibling_obs(adata),
            z_value=unit.plane,
            # A position measured twice is one summed row here; the
            # siblings read the same spectra and must sum them as well,
            # on the fused route and on the standalone passes alike.
            merge_duplicates=bool(unit.repeats.any()),
        )
        state.images[f"{unit.key}_tic"] = self._tic_image(unit)

    @staticmethod
    def _sibling_obs(adata: AnnData) -> pd.DataFrame:
        """The summed table's ``obs`` without the statistics columns.

        A sibling table copies the obs frame it is handed, but its rows
        are not the summed table's rows: a mobility or MS/MS row holds
        other values, and a statistic of the summed row would describe the
        wrong thing there (D90).
        """
        return _obs_frame(adata).drop(
            columns=list(MSI_OBS_SPECTRUM_STATISTICS_COLUMNS), errors="ignore"
        )

    def _table_obs(self, unit: _TableUnit) -> pd.DataFrame:
        """``obs`` for the kept rows of one table.

        The positions are recovered from the grid indices. A plane's table
        carries ``y``, ``x`` and the in-plane positions; the volume's adds
        ``z`` and ``spatial_z``, the latter from the z spacing rather than
        the in-plane pitch so the table lands in the same micrometre frame
        as the TIC volume's ``Scale``. Column order and dtypes are the ones
        the two in-memory converters wrote, so a store reads back the same.
        ``acquisition_order`` follows, int64, when the reader knows the
        order (design decision D26); the rows stay in grid order either
        way.
        """
        if unit.kept_grid is None or self._dimensions is None:
            raise RuntimeError("The row layout is not decided yet")
        kept = unit.kept_grid
        n_x, n_y, n_z = self._dimensions

        if unit.plane is None:
            z_idx = kept // (n_x * n_y)
            remainder = kept % (n_x * n_y)
            y_idx = remainder // n_x
            x_idx = remainder % n_x
            obs = pd.DataFrame(
                {
                    "x": x_idx,
                    "y": y_idx,
                    "z": z_idx if n_z > 1 else np.zeros(kept.size, dtype=np.int64),
                    "instance_id": kept.astype(str),
                    "region": pd.Categorical(np.full(kept.size, unit.region_key)),
                    "spatial_x": x_idx * self.pixel_size_um,
                    "spatial_y": y_idx * self.pixel_size_y_um,
                    "spatial_z": (
                        z_idx * self.z_spacing_um
                        if n_z > 1
                        else np.zeros(kept.size, dtype=np.float64)
                    ),
                }
            )
        else:
            y_idx = (kept // n_x).astype(np.int32)
            x_idx = (kept % n_x).astype(np.int32)
            obs = pd.DataFrame(
                {
                    "y": y_idx,
                    "x": x_idx,
                    "instance_id": kept.astype(str),
                    "region": pd.Categorical(np.full(kept.size, unit.region_key)),
                    "spatial_x": x_idx * self.pixel_size_um,
                    "spatial_y": y_idx * self.pixel_size_y_um,
                }
            )
        obs.set_index("instance_id", inplace=True)
        # Always add per-pixel region numbers for a consistent schema.
        obs["region_number"] = self.build_region_numbers(x_idx, y_idx)
        # Indexed by the same kept grid as every column above, so a row's
        # order is its own position's, region filtering included: the
        # filter removes frames before pass 1 ever sees them.
        if unit.acquisition_order is not None:
            obs[MSI_OBS_ACQUISITION_ORDER_COLUMN] = unit.acquisition_order[kept]
        return obs

    def _tic_image(self, unit: _TableUnit) -> Any:
        """The TIC raster of one table as a SpatialData image element.

        Full-grid, and deliberately not subset with the rows: it is a
        dense image of the bounding box, not a per-pixel table. The image
        array is intrinsically in raster indices; its transformation to
        ``"global"`` expresses the conversion into the chosen global
        frame -- optical-image pixels when FlexImaging alignment is
        applied, physical micrometres otherwise, so that ``"global"``
        agrees with the pixel-polygon shapes.

        SpatialData draws cell ``i`` over ``[i, i + 1)``. In micrometres
        the cell is moved back half a step before it is scaled, so its
        centre lands on ``obs["spatial_x"] = i * pixel_size_um``, where
        the pixel's polygon is centred (D32).
        """
        n_z = self._grid_dimensions()[2]
        if unit.plane is None and n_z > 1:
            # A volume, on the axes Image3DModel declares. z gets its own
            # spacing (see BaseMSIConverter._resolve_z_spacing). Scale
            # pairs values with axis *names*, so ("x", "y", "z") against
            # a (c, z, y, x) image is deliberate.
            transform: Any = _cell_centred_scale(
                [self.pixel_size_um, self.pixel_size_y_um, self.z_spacing_um],
                axes=("x", "y", "z"),
            )
            return Image3DModel.parse(
                xr.DataArray(unit.tic[np.newaxis, ...], dims=("c", "z", "y", "x")),
                transformations=element_transformations(
                    self.dataset_id,
                    transform,
                    self._acquisition_origin(),
                    axes=("x", "y", "z"),
                ),
            )

        plane = unit.tic if unit.plane is not None else unit.tic[0]
        # Gate the alignment-based affine on apply_optical_alignment. When
        # the caller opts out (e.g. Ousia's wizard), MSI lands in pure
        # micrometer coordinates so downstream registration is the
        # canonical alignment step.
        # msi_in_pixel_space already requires the matrix; naming it here
        # lets the type checker see that too.
        tic_to_image = self.optical.tic_to_image
        if self.optical.msi_in_pixel_space and tic_to_image is not None:
            transform = Affine(
                tic_to_image,
                input_axes=("x", "y"),
                output_axes=("x", "y"),
            )
        else:
            transform = _cell_centred_scale(
                [self.pixel_size_um, self.pixel_size_y_um], axes=("x", "y")
            )
        return Image2DModel.parse(
            xr.DataArray(plane[np.newaxis, ...], dims=("c", "y", "x")),
            transformations=element_transformations(
                self.dataset_id, transform, self._acquisition_origin()
            ),
        )

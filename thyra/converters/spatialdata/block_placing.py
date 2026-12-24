"""Putting spectra on the mass axis many at a time, on several cores.

One spectrum is a few hundred to a few thousand peaks, and handing work
that small to a thread costs more than doing it. So consecutive spectra
are gathered into blocks, a few threads place a block each, and the
results come out one spectrum at a time in the order they went in.

Only the ordinary spectrum is placed here. One with a peak outside the
range, an unusable intensity or m/z values that do not rise comes out
unplaced, and the converter takes it through its own per-spectrum step,
which is the one that counts and reports such things. The results are the
same either way, bit for bit (D100).
"""

import os
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Deque, Iterable, Iterator, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from ...resampling.strategies.nearest_neighbor import NearestNeighborStrategy

Placed = Tuple[NDArray[np.int_], NDArray[np.float64]]

#: Peaks in a block. Small enough for its arrays to stay in the CPU cache.
BLOCK_PEAKS = 1 << 17
#: Threads that place blocks, beside the one that reads and counts.
PLACE_THREADS = max(1, min(3, (os.cpu_count() or 1) - 1))


class _Block:
    """Consecutive spectra, their peaks end to end."""

    def __init__(self, capacity: int) -> None:
        self.mzs = np.empty(capacity, dtype=np.float64)
        self.intensities = np.empty(capacity, dtype=np.float64)
        self.starts: List[int] = [0]
        self.items: List[Any] = []

    def has_room(self, n_peaks: int) -> bool:
        return self.starts[-1] + n_peaks <= len(self.mzs)

    def add(self, item: Any, mzs: NDArray, intensities: NDArray) -> None:
        # Copied at once: a reader may hand out views of a buffer it reuses.
        begin, end = self.starts[-1], self.starts[-1] + mzs.size
        self.mzs[begin:end] = mzs
        self.intensities[begin:end] = intensities
        self.starts.append(end)
        self.items.append(item)


def can_place_blocks(resampler: Any) -> bool:
    """Whether this operator's spectra can be placed a block at a time.

    Not while the source may still turn out to give every spectrum the same
    m/z values: the operator then maps them once, which nothing beats.
    """
    if not isinstance(resampler, NearestNeighborStrategy):
        return False
    return not resampler.may_share_an_axis


def can_join_block(mzs: Any, intensities: Any) -> bool:
    """Whether a spectrum can go into a block unchanged."""
    return (
        isinstance(mzs, np.ndarray)
        and isinstance(intensities, np.ndarray)
        and mzs.dtype == np.float64
        and intensities.dtype.kind in "fiu"
        and mzs.ndim == 1
        and mzs.shape == intensities.shape
    )


def _place(
    resampler: NearestNeighborStrategy, block: _Block
) -> Iterator[Tuple[Any, NDArray, NDArray, Optional[Placed]]]:
    """Place one block; the per-spectrum slices are cut as they are asked for."""
    starts = np.array(block.starts, dtype=np.int64)
    n = block.starts[-1]
    mzs, intensities = block.mzs[:n], block.intensities[:n]
    bins, values, bounds, ordinary = resampler.resample_many(mzs, intensities, starts)
    return zip(
        block.items,
        (mzs[a:b] for a, b in zip(block.starts[:-1], block.starts[1:])),
        (intensities[a:b] for a, b in zip(block.starts[:-1], block.starts[1:])),
        (
            (bins[a:b], values[a:b]) if fine else None
            for a, b, fine in zip(
                bounds[:-1].tolist(), bounds[1:].tolist(), ordinary.tolist()
            )
        ),
    )


def place_in_blocks(
    resampler: Any,
    spectra: Iterable[Tuple[Any, Any, Any]],
    threads: int = PLACE_THREADS,
) -> Iterator[Tuple[Any, Any, Any, Optional[Placed]]]:
    """Place a stream of spectra, keeping its order.

    Args:
        resampler: The conversion's operator.
        spectra: ``(item, mzs, intensities)``; ``item`` is passed through.
        threads: Threads that place blocks.

    Yields:
        ``(item, mzs, intensities, placed)``. ``placed`` is the spectrum's
        bins and values, or ``None`` when the caller has to place it.
    """
    waiting: Deque[Future] = deque()
    block: Optional[_Block] = None
    pool = ThreadPoolExecutor(threads, thread_name_prefix="place")
    try:
        for item, mzs, intensities in spectra:
            joins = can_place_blocks(resampler) and can_join_block(mzs, intensities)
            if block is not None and not (joins and block.has_room(mzs.size)):
                waiting.append(pool.submit(_place, resampler, block))
                block = None
            if not joins:
                while waiting:
                    yield from waiting.popleft().result()
                yield item, mzs, intensities, None
                continue
            if block is None:
                block = _Block(max(BLOCK_PEAKS, mzs.size))
            block.add(item, mzs, intensities)
            while len(waiting) > threads:
                yield from waiting.popleft().result()
        if block is not None:
            waiting.append(pool.submit(_place, resampler, block))
        while waiting:
            yield from waiting.popleft().result()
    finally:
        # Also reached when the conversion stops early.
        pool.shutdown(wait=True, cancel_futures=True)

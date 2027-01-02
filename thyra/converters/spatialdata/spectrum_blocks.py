# thyra/converters/spatialdata/spectrum_blocks.py

"""Spectra binned a block at a time instead of one by one (D99).

Binning a centroid spectrum is a dozen NumPy calls on about a thousand
peaks, and much of their time is the call itself. Joined end to end, some
fifty spectra need the same dozen calls.

:func:`binned_spectra` is the loop that joins them. It changes neither the
result nor the order: every spectrum comes out as the one-by-one step bins
it, where the source put it. A spectrum a block cannot take goes through
that step itself, after the spectra before it.
"""

from typing import Any, Callable, Iterable, Iterator, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from ...resampling.strategies.base import ResamplingStrategy

#: Peaks joined before they are binned. Measured in D99: a quarter of it is
#: as fast, four times as many are slower.
BLOCK_PEAKS = 1 << 16

Binned = Tuple[NDArray[Any], NDArray[Any]]
#: ``(coords, order, mzs, intensities, frame)``, as a pass reads it.
Spectrum = Tuple[Tuple[int, int, int], Optional[int], Any, Any, Any]
#: ``(coords, order, number of peaks, frame, binned)``.
BinnedSpectrum = Tuple[Tuple[int, int, int], Optional[int], int, Any, Binned]


class _Block:
    """Spectra copied end to end, until they are binned together."""

    def __init__(self) -> None:
        self._mzs = np.empty(BLOCK_PEAKS, dtype=np.float64)
        self._intensities = np.empty(BLOCK_PEAKS, dtype=np.float64)
        self._ends: List[int] = []
        self._origins: List[Tuple[Tuple[int, int, int], Optional[int]]] = []

    @property
    def n_peaks(self) -> int:
        return self._ends[-1] if self._ends else 0

    def takes(self, mzs: Any, intensities: Any) -> bool:
        """Whether a block can hold this spectrum without changing it."""
        return bool(
            mzs.dtype == np.float64
            and mzs.shape == intensities.shape
            and 0 < mzs.size <= BLOCK_PEAKS
        )

    def add(
        self,
        coords: Tuple[int, int, int],
        order: Optional[int],
        mzs: NDArray[Any],
        intensities: NDArray[Any],
    ) -> None:
        start = self.n_peaks
        end = start + int(mzs.size)
        self._mzs[start:end] = mzs
        self._intensities[start:end] = intensities
        self._ends.append(end)
        self._origins.append((coords, order))

    def empty(
        self,
        resampler: ResamplingStrategy,
        bin_one: Callable[[Any, Any], Binned],
    ) -> Iterator[BinnedSpectrum]:
        """Bin what was added, hand it out in order and start over."""
        if not self._ends:
            return
        n = self.n_peaks
        ends = np.array(self._ends, dtype=np.int64)
        block = resampler.resample_block(self._mzs[:n], self._intensities[:n], ends)
        start = 0
        for (coords, order), end, binned in zip(self._origins, self._ends, block):
            if binned is None:
                binned = bin_one(self._mzs[start:end], self._intensities[start:end])
            yield coords, order, end - start, None, binned
            start = end
        self._ends = []
        self._origins = []


def binned_spectra(
    spectra: Iterable[Spectrum],
    bin_one: Callable[[Any, Any], Binned],
    resampler: Optional[ResamplingStrategy],
) -> Iterator[BinnedSpectrum]:
    """Bin every spectrum of a pass, in blocks where that is possible.

    Args:
        spectra: What the pass reads. One that comes with a frame record is
            never put in a block, so the sibling tables' sinks see a frame
            before the next one is read.
        bin_one: The one-by-one step.
        resampler: The strategy ``bin_one`` uses, or ``None`` when it uses
            none.

    Yields:
        ``(coords, order, number of peaks, frame, (bin indices, values))``.
        The arrays are the caller's to keep.
    """
    if resampler is None:
        for coords, order, mzs, intensities, frame in spectra:
            yield coords, order, int(np.size(mzs)), frame, bin_one(mzs, intensities)
        return
    block = _Block()
    for coords, order, mzs, intensities, frame in spectra:
        if frame is None and resampler.takes_blocks and block.takes(mzs, intensities):
            if block.n_peaks + mzs.size > BLOCK_PEAKS:
                yield from block.empty(resampler, bin_one)
            block.add(coords, order, mzs, intensities)
            continue
        yield from block.empty(resampler, bin_one)
        yield coords, order, int(np.size(mzs)), frame, bin_one(mzs, intensities)
    yield from block.empty(resampler, bin_one)

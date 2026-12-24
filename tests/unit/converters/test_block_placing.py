"""Spectra placed a block at a time are the ones placed one by one (D100)."""

from unittest.mock import patch

import numpy as np
import pytest

from thyra.converters.spatialdata import block_placing
from thyra.converters.spatialdata.block_placing import place_in_blocks
from thyra.resampling.strategies.nearest_neighbor import NearestNeighborStrategy

AXIS = np.linspace(100.0, 200.0, 401)


def _strategy(settled: bool = True) -> NearestNeighborStrategy:
    strategy = NearestNeighborStrategy(AXIS, (99.9, 200.1))
    if settled:
        strategy._shared_cache = False
    return strategy


def _spectra(n: int = 60, seed: int = 0):
    """Ordinary spectra, dense enough to share bins, among awkward ones."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        size = int(rng.integers(1, 300))
        mzs = np.sort(rng.uniform(100, 200, size))
        values = rng.uniform(0, 1e4, size).astype(np.float32)
        values[rng.random(size) < 0.1] = 0
        kind = i % 10
        if kind == 1:
            mzs = np.append(mzs, 250.0)
            values = np.append(values, np.float32(5))
        elif kind == 3:
            mzs, values = mzs[:0], values[:0]
        elif kind == 5:
            values[0] = np.nan
        elif kind == 6:
            values[-1] = -1
        elif kind == 7:
            mzs = mzs[::-1].copy()
        elif kind == 8:
            values[:] = 0
        out.append((i, mzs, values))
    return out


@pytest.mark.parametrize("block_peaks", [1, 500, 1 << 17])
@pytest.mark.parametrize("threads", [1, 3])
def test_same_result_as_one_by_one(block_peaks, threads):
    spectra = _spectra()
    alone = _strategy()
    n_placed = 0
    with patch.object(block_placing, "BLOCK_PEAKS", block_peaks):
        results = list(place_in_blocks(_strategy(), iter(spectra), threads))
    assert [item for item, *_ in results] == list(range(len(spectra)))
    for (_, mzs, values, placed), (i, own_mzs, own_values) in zip(results, spectra):
        np.testing.assert_array_equal(mzs, own_mzs)
        np.testing.assert_array_equal(values, own_values)
        if i % 10 in (1, 5, 6) or (i % 10 == 7 and own_mzs.size > 5):
            assert placed is None, "left to the converter's own step"
            continue
        if placed is None:
            continue
        n_placed += 1
        bins, sums = alone.resample(own_mzs, own_values)
        np.testing.assert_array_equal(placed[0], bins)
        np.testing.assert_array_equal(placed[1], sums)
        assert placed[1].dtype == sums.dtype and placed[0].dtype == bins.dtype
    assert n_placed >= 30


def test_a_buffer_the_reader_reuses_is_copied():
    buffer = np.empty(3)

    def reader():
        for i in range(20):
            buffer[:] = [110.0 + i, 120.0 + i, 130.0 + i]
            yield i, buffer, np.ones(3)

    for i, _, _, placed in place_in_blocks(_strategy(), reader(), 2):
        np.testing.assert_allclose(AXIS[placed[0]], np.array([110.0, 120, 130]) + i)


def test_a_shared_axis_is_left_to_its_cache():
    mzs = np.linspace(100, 200, 50)
    results = list(
        place_in_blocks(
            _strategy(settled=False), ((i, mzs, np.ones(50)) for i in range(9)), 2
        )
    )
    assert [r[0] for r in results] == list(range(9))
    assert all(placed is None for *_, placed in results)


def test_an_error_in_the_reader_comes_through():
    def reader():
        yield 0, np.array([150.0]), np.array([1.0])
        raise OSError("the drive is gone")

    with pytest.raises(OSError, match="the drive is gone"):
        list(place_in_blocks(_strategy(), reader(), 2))

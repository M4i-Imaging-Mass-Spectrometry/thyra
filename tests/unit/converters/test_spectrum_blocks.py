"""Spectra binned in blocks come out as they do one by one (D99)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Tuple

import numpy as np
import pytest

from tests.unit.converters.test_single_read import (
    _assert_same_store,
    _Awkward,
    _Backwards,
    _converter,
    _MeasuredTwice,
    _Reader,
)
from thyra.converters.spatialdata import spectrum_blocks
from thyra.converters.spatialdata.spectrum_blocks import binned_spectra
from thyra.resampling.strategies.nearest_neighbor import NearestNeighborStrategy
from thyra.resampling.strategies.tic_preserving import TICPreservingStrategy
from thyra.resampling.types import AxisLinearisation

_AXIS = np.linspace(100.0, 200.0, 301)


def _strategy(**options: Any) -> NearestNeighborStrategy:
    strategy = NearestNeighborStrategy(_AXIS, (100.0, 200.0), **options)
    # What six spectra with different m/z values leave behind.
    strategy._shared_cache = False
    return strategy


def _spectra(seed: int = 1, n: int = 300) -> List[Tuple[Any, Any]]:
    """Ordinary spectra, and every kind a block must not get wrong."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        mzs = np.sort(rng.uniform(100.0, 200.0, int(rng.integers(1, 60))))
        values = rng.lognormal(3.0, 2.0, mzs.size)
        kind = i % 12
        if kind == 1:
            mzs[0], mzs[-1] = 50.0, 250.0
        elif kind == 2:
            values[0] = np.nan
        elif kind == 3:
            values[-1] = -4.0
        elif kind == 4:
            values[0] = np.inf
        elif kind == 5:
            mzs[-1] = np.nan
        elif kind == 6:
            mzs = mzs[::-1].copy()
        elif kind == 7:
            values[:] = 0.0
        elif kind == 8:
            mzs[:] = mzs[0]
        elif kind == 9:
            values = values.astype(np.float32)
        elif kind == 10:
            mzs = mzs.astype(np.float32)
        elif kind == 11:
            mzs, values = mzs[:0], values[:0]
        out.append((mzs, values))
    return out


def _with_coords(spectra: List[Tuple[Any, Any]]) -> Any:
    for i, (mzs, values) in enumerate(spectra):
        yield (i, 0, 0), i, mzs, values, None


class _Step:
    """The one-by-one step: what it is given and what it drops."""

    def __init__(self, strategy: Any) -> None:
        self.strategy = strategy
        self.calls = 0

    def __call__(self, mzs: Any, values: Any) -> Any:
        self.calls += 1
        keep = np.isfinite(values) & (values >= 0) & np.isfinite(mzs)
        return self.strategy.resample(mzs[keep], values[keep])


_LINEAR = AxisLinearisation(forward=lambda mz: mz, u0=100.0, du=100.0 / 300)


@pytest.mark.parametrize("linearisation", [None, _LINEAR])
@pytest.mark.parametrize("peaks", [64, 500, 1 << 16])
def test_every_spectrum_is_binned_as_on_its_own(
    peaks: int, linearisation: Any, monkeypatch: Any
) -> None:
    monkeypatch.setattr(spectrum_blocks, "BLOCK_PEAKS", peaks)
    spectra = _spectra()
    alone, joined = (_Step(_strategy(linearisation=linearisation)) for _ in range(2))
    expected = [alone(*spectrum) for spectrum in spectra]
    found = list(binned_spectra(_with_coords(spectra), joined, joined.strategy))

    assert [coords[0] for coords, *_ in found] == list(range(len(spectra)))
    assert [order for _, order, *_ in found] == list(range(len(spectra)))
    assert [n for _, _, n, *_ in found] == [mzs.size for mzs, _ in spectra]
    for (bins, values), (*_, (got_bins, got_values)) in zip(expected, found):
        np.testing.assert_array_equal(got_bins, bins, strict=True)
        np.testing.assert_array_equal(got_values, values, strict=True)
    # Both counted the same peaks as out of range, and blocks were used.
    assert joined.strategy.out_of_range_peaks == alone.strategy.out_of_range_peaks > 0
    assert joined.calls < alone.calls


def test_only_the_spectra_a_block_cannot_take_go_one_by_one() -> None:
    step = _Step(_strategy())
    spectra = _spectra()
    list(binned_spectra(_with_coords(spectra), step, step.strategy))
    # Of each twelve: out of range, four kinds of bad value, float32, empty,
    # and a reversed one, which needs no second look when it has one peak.
    reversed_ones = sum(spectra[i][0].size > 1 for i in range(6, 300, 12))
    assert step.calls <= 25 * 7 + reversed_ones


def test_a_spectrum_larger_than_a_block(monkeypatch: Any) -> None:
    monkeypatch.setattr(spectrum_blocks, "BLOCK_PEAKS", 10)
    step = _Step(_strategy())
    mzs = np.linspace(100.0, 200.0, 11)
    ((*_, (bins, values)),) = binned_spectra(
        _with_coords([(mzs, mzs)]), step, step.strategy
    )
    assert step.calls == 1
    np.testing.assert_array_equal(values, mzs)


def test_a_reader_may_use_its_arrays_again() -> None:
    """A block holds copies, as the source reads on before it is binned."""
    mzs, values = np.empty(2), np.empty(2)

    def spectra() -> Any:
        for i in range(5):
            mzs[:] = (110.0 + i, 150.0 + i)
            values[:] = (i + 1, i + 2)
            yield (i, 0, 0), None, mzs, values, None

    step = _Step(_strategy())
    found = [v for *_, (_, v) in binned_spectra(spectra(), step, step.strategy)]
    assert [v.tolist() for v in found] == [[i + 1, i + 2] for i in range(5)]


def test_a_frame_is_handed_on_before_the_next_is_read() -> None:
    read: List[int] = []

    def spectra() -> Any:
        for i in range(3):
            read.append(i)
            yield (i, 0, 0), i, np.array([150.0]), np.array([1.0]), f"frame {i}"

    step = _Step(_strategy())
    for i, (_, _, _, frame, _) in enumerate(
        binned_spectra(spectra(), step, step.strategy)
    ):
        assert frame == f"frame {i}" and read[-1] == i


def test_which_sources_use_blocks() -> None:
    """Not a shared m/z axis, which has a faster way, nor the other method."""
    shared = NearestNeighborStrategy(_AXIS, None)
    mzs = np.linspace(100.0, 200.0, 20)
    for _ in range(10):
        shared.resample(mzs, mzs)
    assert not shared.takes_blocks
    for i in range(6):
        shared.resample(mzs + i * 1e-3, mzs)
    assert shared.takes_blocks

    other = TICPreservingStrategy(_AXIS, None)
    assert not other.takes_blocks
    assert other.resample_block(mzs, mzs, np.array([20])) == [None]


class _OwnPeaks(_Reader):
    """Every spectrum has m/z values of its own, and some are awkward."""

    def iter_spectra(self):
        for n, (coords, mzs, values) in enumerate(super().iter_spectra()):
            mzs = mzs + n * 1e-4
            if n % 7 == 3:
                mzs = np.concatenate([[1.0], mzs])
                values = np.concatenate([[9.0], values])
            if n % 7 == 5:
                values = values.copy()
                values[0] = -1.0
            yield coords, mzs, values


class _OwnPeaksTwice(_OwnPeaks):
    def iter_spectra(self):
        spectra = list(super().iter_spectra())
        yield from spectra
        for coords, mzs, values in spectra:
            yield coords, mzs, values * 0.3


@pytest.mark.parametrize("method", ["nearest_neighbor", "tic_preserving"])
@pytest.mark.parametrize(
    "reader", [_OwnPeaks, _OwnPeaksTwice, _Reader, _Backwards, _MeasuredTwice, _Awkward]
)
@pytest.mark.parametrize("n_z", [1, 3])
def test_the_store_is_the_same(
    reader: Any, method: str, n_z: int, tmp_path: Path, monkeypatch: Any
) -> None:
    """The whole conversion, with a resampling configuration."""
    options = {"resampling_config": {"method": method, "target_bins": 25}}
    used: List[int] = []
    original = NearestNeighborStrategy.resample_block

    def count(self: Any, mzs: Any, values: Any, ends: Any) -> Any:
        out = original(self, mzs, values, ends)
        used.append(sum(binned is not None for binned in out))
        return out

    monkeypatch.setattr(NearestNeighborStrategy, "resample_block", count)
    assert _converter(reader(n_z=n_z), tmp_path / "blocks.zarr", **options).convert()
    if reader is _OwnPeaks and method == "nearest_neighbor":
        assert sum(used) > 0

    monkeypatch.setattr(NearestNeighborStrategy, "takes_blocks", False)
    assert _converter(reader(n_z=n_z), tmp_path / "alone.zarr", **options).convert()
    _assert_same_store(tmp_path / "blocks.zarr", tmp_path / "alone.zarr")

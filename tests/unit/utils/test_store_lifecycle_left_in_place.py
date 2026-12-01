"""A caller that moves a whole work folder aside keeps its parts in place.

``quarantine_partial_store`` moves a partial store to ``<output>.failed``.
Inside ``partial_stores_left_in_place`` it does nothing: a call that
converts several inputs sets its work folder aside as one piece, and a
part moved first would leave a path in the log that the second move makes
wrong.
"""

from __future__ import annotations

import pytest

from thyra.utils.store_lifecycle import (
    partial_stores_left_in_place,
    quarantine_partial_store,
)


@pytest.fixture
def partial(tmp_path):
    store = tmp_path / "out.zarr.incomplete-0a1b2c3d"
    store.mkdir()
    return store


def test_a_partial_store_is_moved_aside(tmp_path, partial):
    quarantine_partial_store(partial, tmp_path / "out.zarr")

    assert not partial.exists()
    assert (tmp_path / "out.zarr.failed").is_dir()


def test_it_stays_put_inside_the_block(tmp_path, partial):
    with partial_stores_left_in_place():
        quarantine_partial_store(partial, tmp_path / "out.zarr")

    assert partial.is_dir()
    assert not (tmp_path / "out.zarr.failed").exists()


def test_the_block_ends_with_the_block(tmp_path, partial):
    with pytest.raises(RuntimeError):
        with partial_stores_left_in_place():
            raise RuntimeError("the conversion failed")

    quarantine_partial_store(partial, tmp_path / "out.zarr")

    assert (tmp_path / "out.zarr.failed").is_dir()

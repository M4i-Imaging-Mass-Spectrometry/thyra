"""Stores built by hand, so each test states exactly what its store holds.

A converted store is a Zarr group with a ``tables`` group of AnnData
tables and an ``images`` group. Writing one directly takes milliseconds
and lets a test choose the pixel positions, the table kinds and the
metadata, which a conversion would decide for it. The tests that need a
real conversion use a committed fixture instead.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import anndata as ad
import numpy as np
import pandas as pd
import zarr
from scipy import sparse

#: The mass axis of the default table: ten bins, one m/z apart.
MZ = np.arange(500.0, 510.0)

#: An L-shaped region whose positions start far from zero: the corner at
#: column 12, row 7 was never measured.
L_SHAPE = [(10, 5), (11, 5), (12, 5), (10, 6), (11, 6), (12, 6), (10, 7), (11, 7)]


def dense_matrix(n_rows: int, n_columns: int = MZ.size) -> np.ndarray:
    """Intensities no two cells share: row ``r``, column ``c`` holds ``100 r + c + 1``.

    Column 3 is left empty, so a window over it alone has no signal.
    """
    rows, columns = np.indices((n_rows, n_columns))
    values = 100.0 * rows + columns + 1.0
    values[:, 3] = 0.0
    return values


def make_table(
    positions: Sequence[Sequence[int]] = tuple(L_SHAPE),
    mz: np.ndarray = MZ,
    extra_var: Optional[Dict[str, Any]] = None,
    uns: Optional[Dict[str, Any]] = None,
    matrix: Optional[np.ndarray] = None,
    csr: bool = False,
) -> ad.AnnData:
    """One table: a row per position, a column per ``mz`` value."""
    coordinates = np.asarray(positions, dtype=np.int64)
    dense = dense_matrix(len(coordinates), len(mz)) if matrix is None else matrix
    obs = pd.DataFrame(
        {"x": coordinates[:, 0], "y": coordinates[:, 1]},
        index=[f"pixel_{i}" for i in range(len(coordinates))],
    )
    if coordinates.shape[1] == 3:
        obs["z"] = coordinates[:, 2]
    var = pd.DataFrame({"mz": mz}, index=[f"bin_{i}" for i in range(len(mz))])
    for column, values in (extra_var or {}).items():
        var[column] = values
    stored = dict(uns or {})
    stored.setdefault("average_spectrum", dense.mean(axis=0))
    layout = sparse.csr_matrix if csr else sparse.csc_matrix
    return ad.AnnData(X=layout(dense), obs=obs, var=var, uns=stored)


def write_store(
    path: Path,
    tables: Dict[str, ad.AnnData],
    images: Optional[Dict[str, Sequence[np.ndarray]]] = None,
    attrs: Optional[Dict[str, Any]] = None,
) -> Path:
    """Write ``tables`` and ``images`` as a store at ``path``.

    Each image is a list of levels, finest first, named as its OME
    metadata says and not ``s0``, ``s1``.
    """
    root = zarr.open_group(str(path), mode="w")
    root.attrs.update(attrs or {})
    group = root.create_group("tables")
    for name, table in tables.items():
        ad.io.write_elem(group, name, table)
    image_group = root.create_group("images")
    for name, levels in (images or {}).items():
        element = image_group.create_group(name)
        paths = [f"level{index}" for index in range(len(levels))]
        element.attrs["ome"] = {
            "multiscales": [{"datasets": [{"path": path_} for path_ in paths]}]
        }
        for path_, level in zip(paths, levels):
            element.create_array(path_, data=np.asarray(level))
    return path


#: The two datasets of :func:`write_two_dataset_store`: a pixel size in
#: micrometres and a mass range each, and no m/z in common.
TWO_DATASETS = {
    "pos": {"pixel": (50.0, 50.0), "mz": np.linspace(100.0, 500.0, 10)},
    "neg": {"pixel": (70.0, 150.0), "mz": np.linspace(600.0, 900.0, 10)},
}


def write_two_dataset_store(
    path: Path,
    datasets: Optional[Dict[str, Dict[str, Any]]] = None,
    with_metadata: bool = True,
) -> Path:
    """Write a store converted from two inputs in one call.

    Each dataset ``<id>`` holds a table ``<id>_z0`` and its TIC image
    ``<id>_z0_tic``. The root names the datasets under ``msi_datasets``, in
    the order of ``datasets``, and keeps nothing flat.

    Args:
        path: Where to write the store.
        datasets: ``{id: {"pixel": (x, y), "mz": axis}}``; defaults to
            :data:`TWO_DATASETS`.
        with_metadata: Whether each table carries a valid ``msi_metadata``
            block.
    """
    from thyra.metadata.schema import build_msi_metadata

    chosen = datasets or TWO_DATASETS
    tables: Dict[str, ad.AnnData] = {}
    images: Dict[str, Sequence[np.ndarray]] = {}
    blocks: Dict[str, Any] = {}
    for dataset_id, spec in chosen.items():
        pixel_x, pixel_y = spec["pixel"]
        uns = None
        if with_metadata:
            uns = {
                "msi_metadata": build_msi_metadata(
                    None, pixel_size_um=(pixel_x, pixel_y), source_format="imzml"
                ).to_uns_dict()
            }
        name = f"{dataset_id}_z0"
        tables[name] = make_table(mz=spec["mz"], uns=uns)
        images[f"{name}_tic"] = [np.ones((1, 8, 13))]
        blocks[dataset_id] = {
            "pixel_size_x_um": pixel_x,
            "pixel_size_y_um": pixel_y,
            "elements": {"images": [f"{name}_tic"], "shapes": [], "tables": [name]},
        }
    return write_store(
        path,
        tables,
        images=images,
        attrs={"spatialdata_attrs": {"version": "0.2"}, "msi_datasets": blocks},
    )

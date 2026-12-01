"""Put the finished stores of several inputs into one store (issue #571).

``convert_msi`` with several inputs converts each one with the one-input
code, into a store of its own inside a work folder: a *part*. This module
is what happens next. It reads what each part says of itself, refuses two
parts that cannot share a store, and builds the store: every element
folder is moved, not copied and not rewritten, so each dataset is stored
byte for byte as its one-input store has it.

What a part keeps flat in its root attributes moves whole under the root
attribute ``msi_datasets``, keyed by dataset id, with the names of that
dataset's elements beside it (:mod:`thyra.datasets` reads it back). The
flat keys are not written: no single pixel size or grid describes the
store.

Nothing here reads a spectrum or imports SpatialData: the parts are Zarr
groups, and a move is a rename inside one folder.
"""

from __future__ import annotations

import os
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence

from ...datasets import (
    ELEMENTS_KEY,
    MSI_DATASETS_KEY,
    SPATIALDATA_ATTRS_KEY,
    element_names,
)
from ...utils.store_lifecycle import retry_on_os_error
from ...utils.windows_paths import prepare_zarr_read_path


@contextmanager
def _zarr_warnings_ignored() -> Iterator[None]:
    """Ignore what Zarr says of every SpatialData store it walks.

    The two lines the one-input save ignores around the same call
    (``_suppress_upstream_warnings`` in ``base_spatialdata_converter``):
    a pixel shapes element holds a ``shapes.parquet`` that is no Zarr
    node, and consolidated metadata is not yet in the Zarr 3
    specification. Shown, they followed every conversion of several
    inputs, and a caller that turns warnings into errors lost the call
    after every input had been converted.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Object at.*is not recognized", category=UserWarning
        )
        warnings.filterwarnings(
            "ignore",
            message="Consolidated metadata is currently not",
            category=UserWarning,
        )
        yield


@dataclass(frozen=True)
class Part:
    """One input's finished store, and what it says of itself.

    Attributes:
        dataset_id: The dataset id the input was converted under.
        path: Where the part is, spelled so that every key in it opens.
        block: The part's root attributes without SpatialData's own.
        spatialdata_attrs: SpatialData's root attribute, as the part has it.
        elements: The part's element names, by element type.
        kind_attrs: The attributes of each element-type group.
        zarr_format: The Zarr format the part is written in.
    """

    dataset_id: str
    path: Path
    block: Dict[str, Any]
    spatialdata_attrs: Any
    elements: Dict[str, List[str]]
    kind_attrs: Dict[str, Dict[str, Any]]
    zarr_format: Any

    def names(self) -> List[str]:
        """Every element name of the part, whatever its type."""
        return [name for names in self.elements.values() for name in names]


def read_part(dataset_id: str, path: Path) -> Part:
    """Read what a finished one-input store says of itself.

    Args:
        dataset_id: The dataset id the store was converted under.
        path: The store.

    Returns:
        The part, ready for :func:`part_problem` and :func:`assemble`.
    """
    import zarr

    read_path = prepare_zarr_read_path(path)
    with _zarr_warnings_ignored():
        root = zarr.open_group(str(read_path), mode="r")
        attrs = dict(root.attrs)
        elements = element_names(root)
        return Part(
            dataset_id=dataset_id,
            path=read_path,
            block={k: v for k, v in attrs.items() if k != SPATIALDATA_ATTRS_KEY},
            spatialdata_attrs=attrs.get(SPATIALDATA_ATTRS_KEY),
            elements=elements,
            kind_attrs={kind: dict(root[kind].attrs) for kind in elements},
            zarr_format=root.metadata.zarr_format,
        )


def _pixel_space_problem(part: Part) -> Optional[str]:
    """Why a part placed in optical-image pixels cannot share a store."""
    systems = part.block.get("coordinate_systems")
    shared = systems.get("global") if isinstance(systems, Mapping) else None
    unit = shared.get("unit") if isinstance(shared, Mapping) else None
    if unit != "pixel":
        return None
    return (
        f"Dataset {part.dataset_id!r} is placed in the pixels of its optical "
        "image, not in micrometres, so it cannot share the coordinate system "
        "'global' with another dataset. Convert it into a store of its own, "
        "or convert the inputs in micrometres from Python, with "
        "convert_msi(..., apply_optical_alignment=False); the command line "
        "has no option for that."
    )


def _name_clash_problem(part: Part, earlier: Sequence[Part]) -> Optional[str]:
    """Why two parts cannot share a store: an element name both of them use.

    Names are compared without regard to upper and lower case. Each
    element is a folder, and a store may be copied to a file system that
    does not tell the two apart.
    """
    taken = {
        name.casefold(): (name, other.dataset_id)
        for other in earlier
        for name in other.names()
    }
    for name in part.names():
        clash = taken.get(name.casefold())
        if clash is None:
            continue
        other_name, other_id = clash
        if other_name == name:
            both = f"would both write an element named {name!r}"
        else:
            both = (
                f"would write elements named {other_name!r} and {name!r}, "
                "which differ only in upper and lower case"
            )
        return (
            f"Dataset {other_id!r} and dataset {part.dataset_id!r} {both}. "
            "Every element of a store needs its own name: choose dataset "
            "ids that do not build the same names."
        )
    return None


def _image_named_as_a_dataset(part: Part, earlier: Sequence[Part]) -> Optional[str]:
    """Why a dataset id that is another dataset's image name is refused.

    An optical image the store holds no alignment for sits in a coordinate
    system named after itself (D69). A dataset whose id is that name would
    share the system: asked for that dataset alone, the store would hand
    back the other dataset's image with it. Whether an image is aligned is
    not in its name, so every image name counts.
    """
    for one, other in [(part, e) for e in earlier] + [(e, part) for e in earlier]:
        images = {name.casefold() for name in other.elements.get("images", [])}
        if one.dataset_id.casefold() in images:
            return (
                f"Dataset ID {one.dataset_id!r} is also the name of an image of "
                f"dataset {other.dataset_id!r}. An image can have a coordinate "
                "system named after itself, and the system named after a "
                "dataset id has to hold that dataset alone: choose another id."
            )
    return None


def part_problem(part: Part, earlier: Sequence[Part]) -> Optional[str]:
    """Why ``part`` cannot go into one store with ``earlier``, or ``None``.

    Three refusals, each one line: a part whose ``global`` coordinate
    system is in optical-image pixels (every dataset of a store shares
    ``global``, in micrometres), an element name an earlier part already
    uses, and a dataset id that is the name of another part's image.

    Args:
        part: The part just converted.
        earlier: The parts converted before it in the same call.
    """
    return (
        _pixel_space_problem(part)
        or _name_clash_problem(part, earlier)
        or _image_named_as_a_dataset(part, earlier)
    )


def datasets_attr(parts: Sequence[Part]) -> Dict[str, Dict[str, Any]]:
    """The root attribute ``msi_datasets`` for a store of these parts."""
    return {
        part.dataset_id: {**part.block, ELEMENTS_KEY: dict(part.elements)}
        for part in parts
    }


def assemble(parts: Sequence[Part], store: Path) -> None:
    """Build one store at ``store`` out of the parts' element folders.

    The element folders are moved out of the parts, which are left as
    empty skeletons for the caller to delete. The store's metadata is
    consolidated once, at the end. A store cut short before that is not
    finished, so the caller builds it under a temporary name and renames
    it only when this returns.

    Args:
        parts: The parts, in the order their datasets are listed.
        store: Where to build the store. Nothing may be there yet, and it
            has to be on the volume that holds the parts.
    """
    import zarr

    root = zarr.open_group(str(store), mode="w", zarr_format=parts[0].zarr_format)
    made: Dict[str, Any] = {}
    for part in parts:
        for kind, names in part.elements.items():
            if kind not in made:
                made[kind] = root.create_group(kind, attributes=part.kind_attrs[kind])
            for name in names:
                move = partial(os.rename, part.path / kind / name, store / kind / name)
                retry_on_os_error(move)
    root.attrs.update(
        {
            SPATIALDATA_ATTRS_KEY: parts[0].spatialdata_attrs,
            MSI_DATASETS_KEY: datasets_attr(parts),
        }
    )
    # Through a path every key opens under: one that Windows reports as
    # missing would be left out of the consolidated metadata in silence.
    with _zarr_warnings_ignored():
        zarr.consolidate_metadata(str(prepare_zarr_read_path(store)))

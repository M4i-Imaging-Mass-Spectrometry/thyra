"""Which datasets a converted store holds, and what it says of each.

A dataset is one converted input, named by its dataset id. A store made
from one input keeps the facts about it flat in the root attributes:
``pixel_size_x_um``, ``coordinate_systems``, ``msi_dataset_info`` and the
rest. A store made from several inputs in one call (issue #571) has no
single value for any of those, so each dataset's block sits whole under
the root attribute ``msi_datasets``, keyed by dataset id, and the flat
keys are absent: a reader that expects them fails where it can be seen
instead of applying the first dataset's pixel size to all of them.

:func:`list_datasets` reads either shape and returns the same mapping, so
a tool does not have to know both. Nothing here reads a spectrum, and
only Zarr is imported, when a store is opened.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Union

from .utils.windows_paths import prepare_zarr_read_path

if TYPE_CHECKING:
    import zarr

#: The root attribute of a store that holds several datasets.
MSI_DATASETS_KEY = "msi_datasets"

#: The key of a dataset's block that names its elements, by element type.
ELEMENTS_KEY = "elements"

#: The element types a SpatialData store can hold, each a group at the root.
ELEMENT_KINDS = ("images", "labels", "points", "shapes", "tables")

#: SpatialData's own root attribute: about the store, not about a dataset.
SPATIALDATA_ATTRS_KEY = "spatialdata_attrs"


def holds_several_datasets(root_attrs: Mapping[str, Any]) -> bool:
    """Whether these root attributes are those of a store of several datasets."""
    return isinstance(root_attrs.get(MSI_DATASETS_KEY), Mapping)


def _stated_dataset_id(block: Mapping[str, Any]) -> Optional[str]:
    """The dataset id a one-input store states in its root attributes."""
    for key in ("msi_dataset_info", "conversion_options"):
        section = block.get(key)
        if isinstance(section, Mapping):
            dataset_id = section.get("dataset_id")
            if isinstance(dataset_id, str) and dataset_id:
                return dataset_id
    return None


def datasets_in_root_attrs(
    root_attrs: Mapping[str, Any],
    elements: Optional[Mapping[str, List[str]]] = None,
) -> Dict[str, Dict[str, Any]]:
    """The dataset blocks a store's root attributes hold, by dataset id.

    Args:
        root_attrs: The root attributes of a converted store.
        elements: The store's element names by element type. Given for a
            store of one dataset, they become that dataset's ``elements``,
            so both shapes answer "which elements are this dataset" the
            same way. A store of several datasets states them itself.

    Returns:
        ``{dataset_id: block}``, in the order the datasets were converted.
        Empty when the attributes name no dataset: the store was not
        written by Thyra, or by a version that recorded no dataset id.
    """
    several = root_attrs.get(MSI_DATASETS_KEY)
    if isinstance(several, Mapping):
        return {
            str(dataset_id): dict(block)
            for dataset_id, block in several.items()
            if isinstance(block, Mapping)
        }
    block = {
        key: value for key, value in root_attrs.items() if key != SPATIALDATA_ATTRS_KEY
    }
    dataset_id = _stated_dataset_id(block)
    if dataset_id is None:
        return {}
    if elements is not None:
        block[ELEMENTS_KEY] = {kind: list(names) for kind, names in elements.items()}
    return {dataset_id: block}


def dataset_of(
    datasets: Mapping[str, Mapping[str, Any]], element: str
) -> Optional[str]:
    """The id of the dataset that lists ``element`` among its elements.

    Args:
        datasets: A mapping as :func:`list_datasets` returns it.
        element: The name of an image, a shapes element or a table.

    Returns:
        The dataset id, or ``None`` when no dataset lists the element.
    """
    for dataset_id, block in datasets.items():
        listed = block.get(ELEMENTS_KEY)
        if not isinstance(listed, Mapping):
            continue
        for names in listed.values():
            if isinstance(names, (list, tuple)) and element in names:
                return dataset_id
    return None


def element_names(root: "zarr.Group") -> Dict[str, List[str]]:
    """The names of a store's elements, by element type, each list sorted.

    An element type the store holds nothing of is left out.
    """
    import zarr

    found: Dict[str, List[str]] = {}
    for kind in ELEMENT_KINDS:
        group = root.get(kind)
        if not isinstance(group, zarr.Group):
            continue
        names = sorted(group.group_keys())
        if names:
            found[kind] = names
    return found


def list_datasets(store: Union[str, Path]) -> Dict[str, Dict[str, Any]]:
    """The datasets of a converted store, and what the store says of each.

    A store converted from one input holds one dataset; a store converted
    from several inputs in one call holds one per input. Both give the
    same mapping here, so the caller does not need to know which shape
    the root attributes have.

    Args:
        store: Path to a converted ``.zarr`` store.

    Returns:
        ``{dataset_id: block}``, in the order the datasets were converted.
        A block holds what a one-input store keeps in its root attributes
        (``pixel_size_x_um``, ``pixel_size_y_um``, ``coordinate_systems``,
        ``msi_dataset_info``, ``conversion_options`` and the rest), and
        ``elements``: the names of that dataset's images, shapes and
        tables, by element type.

    Raises:
        ValueError: If the path holds no Zarr group, or a group whose root
            attributes name no dataset. Some stores written by early
            Thyra versions record no dataset id (neither
            ``msi_dataset_info`` nor ``conversion_options``) and are
            refused this way: no id is guessed from element names.
    """
    import zarr

    path = Path(store)
    try:
        root = zarr.open_group(str(prepare_zarr_read_path(path)), mode="r")
    except Exception as exc:  # zarr raises several unrelated types here
        raise ValueError(
            f"{path} is not a Thyra store: no Zarr group can be opened there."
        ) from exc
    found = datasets_in_root_attrs(dict(root.attrs), element_names(root))
    if not found:
        raise ValueError(
            f"{path} names no dataset in its root attributes: it was not "
            "converted by Thyra, or by a version that recorded no dataset id."
        )
    return found

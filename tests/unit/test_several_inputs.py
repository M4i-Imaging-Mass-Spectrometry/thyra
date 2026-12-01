"""Several inputs of one experiment converted into one store (issue #571).

One call converts a list of inputs into one store that holds one dataset
per input. Three committed fixtures stand in for the scan filters of one
acquisition: their rasters, pixel sizes and mass ranges all differ.

What is pinned here:

- the store opens with ``spatialdata.read_zarr`` and holds every element,
  through the API and through the command line;
- every element of every dataset equals the one its one-input conversion
  writes, array for array and attribute for attribute;
- ``msi_datasets[<id>]`` is the one-input store's root attributes, plus
  the names of the dataset's elements;
- a one-input store keeps its flat root attributes;
- a failing input leaves nothing at the output name, and the reason names
  the input;
- ids that cannot share a store, an element name used twice and a dataset
  placed in optical-image pixels are each refused in one line.
"""

from __future__ import annotations

import importlib.util
import logging
import shutil
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pytest
import spatialdata
from click.testing import CliRunner

import thyra
from thyra import convert as convert_module
from thyra.__main__ import _options_that_reach, main
from thyra.convert import convert_msi, dataset_ids_problem
from thyra.converters.spatialdata import store_assembly
from thyra.converters.spatialdata.optical_image import OpticalImages
from thyra.converters.spatialdata.store_assembly import Part, part_problem, read_part
from thyra.core.base_converter import log_interrupt_after_save
from thyra.errors import ConversionFailed, ConversionRefused
from thyra.metadata.schema.cli import validate_command
from thyra.quicklook.cli import ion_image_command, report_command

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = REPO_ROOT / "tests" / "data" / "fixtures"

#: Dataset id -> fixture. Rasters 3 x 2, 4 x 4 and 2 x 2 pixels; pixel
#: sizes 50, 4.40625 and 10 um; three different mass ranges.
SCANS = {
    "scan_a": FIXTURES / "pixel_size_unit_declared.imzML",
    "scan_b": FIXTURES / "iontof_sparse.imzML",
    "scan_c": FIXTURES / "solarix_fticr.imzML",
}
IDS = list(SCANS)
INPUTS = list(SCANS.values())
PIXEL_SIZES = {"scan_a": 50.0, "scan_b": 4.40625, "scan_c": 10.0}

#: The only values two conversions of one input may differ in.
TIMESTAMPS = {"conversion_timestamp"}


def _harness():
    """The store-identity harness, which is a script and not a package."""
    path = REPO_ROOT / "tests" / "tools" / "store_identity.py"
    spec = importlib.util.spec_from_file_location("store_identity", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("store_identity", module)
    spec.loader.exec_module(module)
    return module


def _beside(output: Path) -> List[str]:
    """Everything in the output's folder that carries the output's name."""
    return sorted(
        path.name for path in output.parent.iterdir() if output.name in path.name
    )


@pytest.fixture(scope="module")
def several(tmp_path_factory) -> Path:
    """The three scans in one store, through the API."""
    out = tmp_path_factory.mktemp("several") / "scans.zarr"
    assert convert_msi(INPUTS, out, dataset_id=IDS, resampling_config={}) is True
    return out


@pytest.fixture(scope="module")
def singles(tmp_path_factory) -> Dict[str, Path]:
    """Each scan in a store of its own, under the id it has in ``several``."""
    folder = tmp_path_factory.mktemp("singles")
    stores = {}
    for dataset_id, source in SCANS.items():
        stores[dataset_id] = folder / f"{dataset_id}.zarr"
        assert convert_msi(
            source, stores[dataset_id], dataset_id=dataset_id, resampling_config={}
        )
    return stores


class TestOneCallOneStore:
    def test_the_store_opens_and_holds_every_element(self, several):
        sdata = spatialdata.read_zarr(several)
        assert sorted(sdata.tables) == [f"{i}_z0" for i in IDS]
        assert sorted(sdata.images) == [f"{i}_z0_tic" for i in IDS]
        assert sorted(sdata.shapes) == [f"{i}_z0_pixels" for i in IDS]

    def test_the_rasters_and_mass_axes_differ(self, several):
        tables = spatialdata.read_zarr(several).tables
        assert len({tables[f"{i}_z0"].n_obs for i in ("scan_a", "scan_c")}) == 2
        assert len({tables[f"{i}_z0"].n_vars for i in IDS}) == 3

    def test_nothing_is_left_beside_it(self, several):
        assert _beside(several) == ["scans.zarr"]

    def test_all_datasets_share_global(self, several):
        sdata = spatialdata.read_zarr(several)
        everywhere = sdata.filter_by_coordinate_system("global")
        assert len(list(everywhere.shapes)) == 3

    def test_a_dataset_is_alone_in_its_own_coordinate_system(self, several):
        sdata = spatialdata.read_zarr(several)
        alone = sdata.filter_by_coordinate_system("scan_b")
        assert list(alone.shapes) == ["scan_b_z0_pixels"]
        assert list(alone.images) == ["scan_b_z0_tic"]

    def test_the_command_line_writes_the_same_store(self, tmp_path, several):
        out = tmp_path / "cli.zarr"
        arguments = [str(path) for path in INPUTS] + [str(out)]
        for dataset_id in IDS:
            arguments += ["--dataset-id", dataset_id]

        result = CliRunner().invoke(main, arguments)

        assert result.exit_code == 0, result.output
        assert _beside(out) == ["cli.zarr"]
        harness = _harness()
        ours = harness.build_manifest(out, TIMESTAMPS)
        theirs = harness.build_manifest(several, TIMESTAMPS)
        assert ours["arrays"] == theirs["arrays"]
        assert ours["files"] == theirs["files"]
        assert ours["groups"] == theirs["groups"]


@pytest.fixture(scope="module")
def manifests(several, singles):
    """The harness's manifest of the one store, and of each scan's own."""
    harness = _harness()
    return (
        harness.build_manifest(several, TIMESTAMPS),
        {i: harness.build_manifest(path, TIMESTAMPS) for i, path in singles.items()},
    )


class TestEachDatasetIsItsOneInputStore:
    """Only timestamps may differ between a dataset and its own store."""

    @pytest.mark.parametrize("dataset_id", IDS)
    @pytest.mark.parametrize("section", ["arrays", "groups", "files"])
    def test_every_element_equals(self, manifests, dataset_id, section):
        together, alone = manifests
        expected = {
            path: entry
            for path, entry in alone[dataset_id][section].items()
            if path.count("/") >= 1
        }
        assert expected, "the one-input store has elements"
        found = {path: together[section].get(path) for path in expected}
        assert found == expected

    def test_nothing_else_is_in_the_store(self, manifests):
        together, alone = manifests
        for section in ("arrays", "files"):
            expected = set()
            for manifest in alone.values():
                expected |= set(manifest[section])
            assert set(together[section]) == expected

    @pytest.mark.parametrize("dataset_id", IDS)
    def test_the_consolidated_metadata_lists_it(self, manifests, dataset_id):
        together, alone = manifests
        expected = alone[dataset_id]["consolidated"]["metadata"]
        found = together["consolidated"]["metadata"]
        elements = {path: entry for path, entry in expected.items() if "/" in path}
        assert elements
        assert {path: found.get(path) for path in elements} == elements

    def test_the_matrix_reads_back_equal(self, several, singles):
        together = spatialdata.read_zarr(several).tables["scan_b_z0"]
        alone = spatialdata.read_zarr(singles["scan_b"]).tables["scan_b_z0"]
        assert np.array_equal(together.X.toarray(), alone.X.toarray())
        assert np.array_equal(together.var["mz"], alone.var["mz"])
        assert together.obs.equals(alone.obs)


class TestTheRootAttributes:
    def test_the_flat_keys_are_absent(self, several):
        attrs = spatialdata.read_zarr(several).attrs
        assert list(attrs) == ["msi_datasets"]

    def test_the_datasets_are_listed_in_input_order(self, several):
        attrs = spatialdata.read_zarr(several).attrs
        assert list(attrs["msi_datasets"]) == IDS

    def test_the_order_is_the_inputs_and_not_the_alphabet(self, tmp_path):
        out = tmp_path / "scans.zarr"
        ids = ["zeta", "alpha", "mid"]
        assert ids != sorted(ids)

        assert convert_msi(INPUTS, out, dataset_id=ids, resampling_config={})

        assert list(spatialdata.read_zarr(out).attrs["msi_datasets"]) == ids
        assert list(thyra.list_datasets(out)) == ids

    @pytest.mark.parametrize("dataset_id", IDS)
    def test_a_block_is_the_one_input_root(self, several, singles, dataset_id):
        block = dict(spatialdata.read_zarr(several).attrs["msi_datasets"][dataset_id])
        root = dict(spatialdata.read_zarr(singles[dataset_id]).attrs)

        assert block.pop("elements") == {
            "images": [f"{dataset_id}_z0_tic"],
            "shapes": [f"{dataset_id}_z0_pixels"],
            "tables": [f"{dataset_id}_z0"],
        }
        assert block.pop("conversion_timestamp") != ""
        root.pop("conversion_timestamp")
        assert block == root
        assert block["pixel_size_x_um"] == PIXEL_SIZES[dataset_id]

    def test_spatialdata_keeps_its_own_root_attribute(self, several, singles):
        import zarr

        together = zarr.open_group(str(several), mode="r").attrs.asdict()
        alone = zarr.open_group(str(singles["scan_a"]), mode="r").attrs.asdict()
        assert sorted(together) == ["msi_datasets", "spatialdata_attrs"]
        assert together["spatialdata_attrs"] == alone["spatialdata_attrs"]


class TestListDatasets:
    def test_both_shapes_give_the_same_mapping(self, several, singles):
        together = thyra.list_datasets(several)
        assert list(together) == IDS
        for dataset_id in IDS:
            alone = thyra.list_datasets(singles[dataset_id])
            assert list(alone) == [dataset_id]
            ours, theirs = dict(together[dataset_id]), dict(alone[dataset_id])
            ours.pop("conversion_timestamp")
            theirs.pop("conversion_timestamp")
            assert ours == theirs

    def test_a_block_names_its_elements_and_its_pixel_size(self, several):
        block = thyra.list_datasets(several)["scan_b"]
        assert block["elements"]["tables"] == ["scan_b_z0"]
        assert block["pixel_size_x_um"] == block["pixel_size_y_um"] == 4.40625

    def test_a_folder_that_is_no_store_is_refused(self, tmp_path):
        with pytest.raises(ValueError, match="not a Thyra store"):
            thyra.list_datasets(tmp_path / "nothing.zarr")

    def test_a_store_that_names_no_dataset_is_refused(self, tmp_path):
        import zarr

        zarr.open_group(str(tmp_path / "other.zarr"), mode="w")
        with pytest.raises(ValueError, match="names no dataset"):
            thyra.list_datasets(tmp_path / "other.zarr")


class TestOneInputIsUnchanged:
    def test_a_one_input_store_keeps_its_flat_root(self, singles):
        attrs = spatialdata.read_zarr(singles["scan_a"]).attrs
        assert "msi_datasets" not in attrs
        assert attrs["pixel_size_x_um"] == 50.0
        assert attrs["msi_dataset_info"]["dataset_id"] == "scan_a"

    @pytest.mark.parametrize("dataset_id", ["scan_a", ["scan_a"]])
    def test_a_list_of_one_input_is_one_input(self, tmp_path, singles, dataset_id):
        out = tmp_path / "one.zarr"
        assert convert_msi(
            [SCANS["scan_a"]], out, dataset_id=dataset_id, resampling_config={}
        )

        harness = _harness()
        ours = harness.build_manifest(out, TIMESTAMPS)
        theirs = harness.build_manifest(singles["scan_a"], TIMESTAMPS)
        assert ours == theirs

    def test_a_list_of_one_input_takes_the_default_id(self, tmp_path):
        out = tmp_path / "one.zarr"
        assert convert_msi([SCANS["scan_a"]], out, resampling_config={})
        assert list(spatialdata.read_zarr(out).tables) == ["msi_dataset_z0"]

    def test_one_path_still_refuses_a_list_of_ids(self, tmp_path):
        with pytest.raises(ConversionRefused, match="must be a string, not list"):
            convert_msi(
                SCANS["scan_a"],
                tmp_path / "one.zarr",
                dataset_id=["scan_a"],
                raise_on_failure=True,
            )


def _broken_copy(folder: Path) -> Path:
    """A copy of a fixture whose binary file is cut short."""
    source = SCANS["scan_c"]
    broken = folder / "broken.imzML"
    shutil.copy(source, broken)
    data = source.with_suffix(".ibd").read_bytes()
    broken.with_suffix(".ibd").write_bytes(data[: len(data) // 3])
    return broken


class TestAFailingInput:
    @pytest.mark.parametrize("position", [0, 1, 2])
    def test_nothing_is_at_the_output_name(self, tmp_path, position):
        inputs = list(INPUTS)
        inputs[position] = _broken_copy(tmp_path)
        out = tmp_path / "out" / "scans.zarr"

        assert convert_msi(inputs, out, dataset_id=IDS, resampling_config={}) is False

        assert not out.exists()
        # The first input is refused before anything is written: there is
        # then nothing to set aside, as when that input is converted alone.
        assert _beside(out) == ([] if position == 0 else ["scans.zarr.failed"])

    def test_a_refused_first_input_leaves_no_folder_however_often(self, tmp_path):
        out = tmp_path / "scans.zarr"
        inputs = [_broken_copy(tmp_path), INPUTS[0]]

        for _ in range(3):
            assert not convert_msi(inputs, out, dataset_id=IDS[:2])

        assert _beside(out) == []

    def test_no_line_claims_an_output_was_moved_then(self, tmp_path, thyra_logs):
        out = tmp_path / "scans.zarr"
        inputs = [_broken_copy(tmp_path), INPUTS[0]]

        with thyra_logs("thyra", logging.ERROR) as records:
            convert_msi(inputs, out, dataset_id=IDS[:2])

        assert not any("was moved to" in message for message in records.messages)

    def test_what_was_written_is_set_aside_in_one_folder(self, tmp_path):
        out = tmp_path / "scans.zarr"
        inputs = [INPUTS[0], INPUTS[1], _broken_copy(tmp_path)]

        assert not convert_msi(inputs, out, dataset_id=IDS, resampling_config={})

        aside = tmp_path / "scans.zarr.failed"
        assert sorted(spatialdata.read_zarr(aside / "part0").tables) == ["scan_a_z0"]
        assert sorted(spatialdata.read_zarr(aside / "part1").tables) == ["scan_b_z0"]
        assert not (aside / "store").exists()

    @pytest.mark.parametrize("position", [0, 1, 2])
    def test_the_exception_names_the_input(self, tmp_path, position):
        inputs = list(INPUTS)
        inputs[position] = _broken_copy(tmp_path)
        out = tmp_path / "scans.zarr"

        with pytest.raises(ConversionFailed) as raised:
            convert_msi(
                inputs,
                out,
                dataset_id=IDS,
                resampling_config={},
                raise_on_failure=True,
            )

        message = str(raised.value)
        assert f"Input {position + 1} of 3" in message
        assert "broken.imzML" in message
        assert repr(IDS[position]) in message
        assert not out.exists()

    def test_the_call_can_be_run_again_at_once(self, tmp_path):
        out = tmp_path / "scans.zarr"
        inputs = [INPUTS[0], _broken_copy(tmp_path)]
        assert not convert_msi(inputs, out, dataset_id=IDS[:2], resampling_config={})

        assert convert_msi(INPUTS[:2], out, dataset_id=IDS[:2], resampling_config={})
        assert sorted(spatialdata.read_zarr(out).tables) == ["scan_a_z0", "scan_b_z0"]

    def test_the_log_says_one_folder_was_moved(self, tmp_path, thyra_logs):
        out = tmp_path / "scans.zarr"
        inputs = [INPUTS[0], _broken_copy(tmp_path)]

        with thyra_logs("thyra", logging.ERROR) as records:
            convert_msi(inputs, out, dataset_id=IDS[:2], resampling_config={})

        moved = [m for m in records.messages if "was moved to" in m]
        assert len(moved) == 1
        assert "scans.zarr.failed" in moved[0]

    def test_a_missing_input_is_refused_before_any_is_read(self, tmp_path):
        out = tmp_path / "scans.zarr"
        inputs = [INPUTS[0], tmp_path / "absent.imzML"]

        with pytest.raises(ConversionRefused, match="absent.imzML"):
            convert_msi(inputs, out, dataset_id=IDS[:2], raise_on_failure=True)

        assert list(tmp_path.iterdir()) == []


def _refusal(tmp_path: Path, inputs, dataset_id, **kwargs) -> str:
    """The one line a refused call raises, having written nothing at all."""
    before = sorted(path.name for path in tmp_path.iterdir())
    with pytest.raises(ConversionRefused) as raised:
        convert_msi(
            inputs,
            tmp_path / "scans.zarr",
            dataset_id=dataset_id,
            raise_on_failure=True,
            **kwargs,
        )
    assert sorted(path.name for path in tmp_path.iterdir()) == before
    message = str(raised.value)
    assert "\n" not in message
    return message


class TestRefusedBeforeAnythingIsWritten:
    def test_an_id_given_twice(self, tmp_path):
        message = _refusal(tmp_path, INPUTS[:2], ["scan_a", "scan_a"])
        assert "'scan_a' is given for two inputs" in message

    def test_ids_that_differ_only_in_case(self, tmp_path):
        message = _refusal(tmp_path, INPUTS[:2], ["scan_a", "Scan_A"])
        assert "differ only in upper and lower case" in message

    @pytest.mark.parametrize("ids", [["scan_a"], ["scan_a", "scan_b", "scan_c"]])
    def test_a_wrong_number_of_ids(self, tmp_path, ids):
        message = _refusal(tmp_path, INPUTS[:2], ids)
        assert "2 inputs need 2 dataset ids" in message
        assert f"got {len(ids)}" in message

    def test_no_ids_at_all(self, tmp_path):
        before = sorted(path.name for path in tmp_path.iterdir())
        with pytest.raises(ConversionRefused, match="2 inputs need 2 dataset ids"):
            convert_msi(INPUTS[:2], tmp_path / "scans.zarr", raise_on_failure=True)
        assert sorted(path.name for path in tmp_path.iterdir()) == before

    def test_an_id_no_element_can_carry(self, tmp_path):
        message = _refusal(tmp_path, INPUTS[:2], ["scan_a", "has space"])
        assert "'has space'" in message

    def test_no_input(self, tmp_path):
        message = _refusal(tmp_path, [], [])
        assert "No input was given" in message

    def test_a_volume_whose_image_is_named_as_another_table(self, tmp_path):
        message = _refusal(tmp_path, INPUTS[:2], ["a", "a_tic"], handle_3d=True)
        assert "would both write an element named 'a_tic'" in message

    def test_the_id_global_names_no_dataset_alone(self, tmp_path):
        message = _refusal(tmp_path, INPUTS[:2], ["scan_a", "global"])
        assert "cannot be 'global' in a store with several datasets" in message

    def test_the_refusals_return_false_by_default(self, tmp_path):
        out = tmp_path / "scans.zarr"
        assert convert_msi(INPUTS[:2], out, dataset_id=["x", "x"]) is False
        assert list(tmp_path.iterdir()) == []


class TestTheIdRule:
    def test_it_passes_one_id_for_each_input(self):
        assert dataset_ids_problem(["a", "b"], 2) is None

    def test_a_string_is_not_a_list_of_ids(self):
        assert "got one" in (dataset_ids_problem("a", 2) or "")

    def test_it_counts_one_input_in_the_singular(self):
        problem = dataset_ids_problem(["a", "b"], 1) or ""
        assert problem.startswith("1 input needs 1 dataset id,")


def _stores_of_clashing_names(folder: Path) -> List[Part]:
    """A slice converted as ``a`` and a volume converted as ``a_z0``."""
    flat, volume = folder / "flat.zarr", folder / "volume.zarr"
    assert convert_msi(SCANS["scan_a"], flat, dataset_id="a", resampling_config={})
    assert convert_msi(
        SCANS["scan_b"],
        volume,
        dataset_id="a_z0",
        handle_3d=True,
        resampling_config={},
    )
    return [read_part("a", flat), read_part("a_z0", volume)]


class TestElementNamesAcrossDatasets:
    def test_a_slice_named_a_and_a_volume_named_a_z0_clash(self, tmp_path):
        flat, volume = _stores_of_clashing_names(tmp_path)
        assert "a_z0" in flat.elements["tables"]
        assert "a_z0" in volume.elements["tables"]

        problem = part_problem(volume, [flat])

        assert problem is not None and "\n" not in problem
        assert "Dataset 'a' and dataset 'a_z0'" in problem
        assert "would both write an element named 'a_z0" in problem

    def test_the_first_part_has_nothing_to_clash_with(self, tmp_path):
        flat, _ = _stores_of_clashing_names(tmp_path)
        assert part_problem(flat, []) is None

    def test_names_are_compared_without_case(self, several):
        part = read_part("scan_a", several)
        other = Part(
            dataset_id="other",
            path=several,
            block={},
            spatialdata_attrs=None,
            elements={"tables": ["SCAN_A_Z0"]},
            kind_attrs={},
            zarr_format=3,
        )

        problem = part_problem(other, [part]) or ""

        assert "'scan_a_z0' and 'SCAN_A_Z0'" in problem
        assert "differ only in upper and lower case" in problem

    def test_a_clash_met_while_converting_writes_no_store(self, tmp_path, monkeypatch):
        real = store_assembly.read_part

        def as_one_name(dataset_id, path):
            part = real(dataset_id, path)
            return Part(
                dataset_id=part.dataset_id,
                path=part.path,
                block=part.block,
                spatialdata_attrs=part.spatialdata_attrs,
                elements={"tables": ["shared"]},
                kind_attrs=part.kind_attrs,
                zarr_format=part.zarr_format,
            )

        monkeypatch.setattr(store_assembly, "read_part", as_one_name)
        out = tmp_path / "scans.zarr"

        with pytest.raises(ConversionRefused) as raised:
            convert_msi(
                INPUTS,
                out,
                dataset_id=IDS,
                resampling_config={},
                raise_on_failure=True,
            )

        message = str(raised.value)
        assert "\n" not in message
        assert "Dataset 'scan_a' and dataset 'scan_b'" in message
        assert f"Nothing was written to {out}" in message
        # Refused when the second input was converted: the third was never read.
        assert sorted(
            path.name for path in (tmp_path / "scans.zarr.failed").iterdir()
        ) == [
            "part0",
            "part1",
        ]
        assert not out.exists()


def _align_to_an_optical_image(monkeypatch) -> None:
    """Give every conversion alignment data, as a FlexImaging source has."""

    def build(self) -> None:
        self._tic_to_image = np.array(
            [[4.0, 0.0, 10.0], [0.0, 4.0, 20.0], [0.0, 0.0, 1.0]]
        )
        self.primary_filename = "slide_overview.tif"

    monkeypatch.setattr(OpticalImages, "build_tic_to_image_affine", build)


class TestADatasetInOpticalImagePixels:
    def test_it_is_refused_beside_another_dataset(self, tmp_path, monkeypatch):
        _align_to_an_optical_image(monkeypatch)
        out = tmp_path / "scans.zarr"

        with pytest.raises(ConversionRefused) as raised:
            convert_msi(
                INPUTS[:2],
                out,
                dataset_id=IDS[:2],
                resampling_config={},
                include_optical=False,
                raise_on_failure=True,
            )

        message = str(raised.value)
        assert "\n" not in message
        assert (
            "Dataset 'scan_a' is placed in the pixels of its optical image" in message
        )
        assert "apply_optical_alignment=False" in message
        assert not out.exists()
        # Refused when the first input was converted: the second was never read.
        assert sorted(
            path.name for path in (tmp_path / "scans.zarr.failed").iterdir()
        ) == ["part0"]

    def test_it_is_accepted_in_micrometres(self, tmp_path, monkeypatch):
        _align_to_an_optical_image(monkeypatch)
        out = tmp_path / "scans.zarr"

        assert convert_msi(
            INPUTS[:2],
            out,
            dataset_id=IDS[:2],
            resampling_config={},
            include_optical=False,
            apply_optical_alignment=False,
        )

        for block in thyra.list_datasets(out).values():
            assert block["coordinate_systems"]["global"]["unit"] == "micrometer"

    def test_one_such_input_alone_still_converts(self, tmp_path, monkeypatch):
        _align_to_an_optical_image(monkeypatch)
        out = tmp_path / "one.zarr"

        assert convert_msi(INPUTS[0], out, dataset_id="scan_a", include_optical=False)

        attrs = spatialdata.read_zarr(out).attrs
        assert attrs["coordinate_systems"]["global"]["unit"] == "pixel"


class TestInterrupts:
    def test_one_while_the_store_is_put_together(self, tmp_path, monkeypatch):
        def interrupted(parts, store):
            raise KeyboardInterrupt

        monkeypatch.setattr(store_assembly, "assemble", interrupted)
        out = tmp_path / "scans.zarr"

        assert not convert_msi(
            INPUTS[:2], out, dataset_id=IDS[:2], resampling_config={}
        )

        assert _beside(out) == ["scans.zarr.failed"]

    def test_it_is_raised_again_on_request(self, tmp_path, monkeypatch):
        def interrupted(parts, store):
            raise KeyboardInterrupt

        monkeypatch.setattr(store_assembly, "assemble", interrupted)

        with pytest.raises(KeyboardInterrupt):
            convert_msi(
                INPUTS[:2],
                tmp_path / "scans.zarr",
                dataset_id=IDS[:2],
                resampling_config={},
                raise_on_failure=True,
            )

    def test_one_that_an_input_survives_still_stops_the_call(
        self, tmp_path, monkeypatch, thyra_logs
    ):
        real = convert_module._run_conversion
        seen = []

        def survives_an_interrupt(input_path, output_path, *args, **kwargs):
            seen.append(Path(input_path).name)
            done = real(input_path, output_path, *args, **kwargs)
            log_interrupt_after_save(output_path)
            return done

        monkeypatch.setattr(convert_module, "_run_conversion", survives_an_interrupt)
        out = tmp_path / "scans.zarr"

        with thyra_logs("thyra", logging.WARNING) as records:
            done = convert_msi(INPUTS, out, dataset_id=IDS, resampling_config={})

        assert done is False
        assert seen == [INPUTS[0].name]
        assert _beside(out) == ["scans.zarr.failed"]
        assert not any("was kept" in message for message in records.messages)
        assert any("interrupted after input 1 of 3" in m for m in records.messages)


class TestTheFinalRename:
    def test_an_output_that_appears_meanwhile_keeps_the_finished_store(
        self, tmp_path, monkeypatch
    ):
        real = store_assembly.assemble
        out = tmp_path / "scans.zarr"

        def and_the_output_appears(parts, store):
            real(parts, store)
            out.mkdir()

        monkeypatch.setattr(store_assembly, "assemble", and_the_output_appears)

        with pytest.raises(ConversionFailed, match="The store is complete") as raised:
            convert_msi(
                INPUTS[:2],
                out,
                dataset_id=IDS[:2],
                resampling_config={},
                raise_on_failure=True,
            )

        assert not isinstance(raised.value, ConversionRefused)
        kept = [p for p in tmp_path.iterdir() if ".incomplete-" in p.name]
        assert len(kept) == 1
        assert sorted(spatialdata.read_zarr(kept[0] / "store").tables) == [
            "scan_a_z0",
            "scan_b_z0",
        ]
        assert not (tmp_path / "scans.zarr.failed").exists()


class TestTheCommandLine:
    def test_several_inputs_need_an_id_each(self, tmp_path):
        arguments = [str(INPUTS[0]), str(INPUTS[1]), str(tmp_path / "out.zarr")]

        result = CliRunner().invoke(main, arguments + ["--dataset-id", "only"])

        assert result.exit_code == 2
        assert "2 inputs need 2 dataset ids" in result.output
        assert "Give --dataset-id once for each input" in result.output
        assert list(tmp_path.iterdir()) == []

    def test_several_inputs_have_no_default_id(self, tmp_path):
        arguments = [str(INPUTS[0]), str(INPUTS[1]), str(tmp_path / "out.zarr")]

        result = CliRunner().invoke(main, arguments)

        assert result.exit_code == 2
        assert "got 0" in result.output

    def test_one_input_takes_one_id(self, tmp_path):
        arguments = [str(INPUTS[0]), str(tmp_path / "out.zarr")]

        result = CliRunner().invoke(
            main, arguments + ["--dataset-id", "a", "--dataset-id", "b"]
        )

        assert result.exit_code == 2
        assert "1 input needs 1 dataset id" in result.output

    def test_one_input_keeps_the_default_id(self, tmp_path):
        out = tmp_path / "out.zarr"

        result = CliRunner().invoke(main, [str(INPUTS[0]), str(out)])

        assert result.exit_code == 0, result.output
        assert list(spatialdata.read_zarr(out).tables) == ["msi_dataset_z0"]

    def test_one_path_alone_lacks_its_output(self):
        result = CliRunner().invoke(main, [str(INPUTS[0])])

        assert result.exit_code == 2
        assert "Missing argument 'OUTPUT'" in result.output

    def test_a_failing_input_exits_one_and_leaves_no_store(self, tmp_path):
        out = tmp_path / "out.zarr"
        arguments = [str(INPUTS[0]), str(_broken_copy(tmp_path)), str(out)]

        result = CliRunner().invoke(
            main, arguments + ["--dataset-id", "a", "--dataset-id", "b"]
        )

        assert result.exit_code == 1
        assert not out.exists()
        assert (tmp_path / "out.zarr.failed").is_dir()


class TestTheCommandsThatReadAStore:
    """``validate``, ``report`` and ``ion-image`` on the three scans.

    The scans differ in pixel size and in mass range: ``scan_a`` covers a
    fraction of one m/z around 184, the other two run from 100 to 500.
    """

    def test_validate_passes_every_table(self, several):
        result = CliRunner().invoke(validate_command, [str(several)])

        assert result.exit_code == 0, result.output
        for dataset_id in IDS:
            assert f"{dataset_id}_z0: OK" in result.output

    def test_validate_merge_needs_a_table(self, several, tmp_path):
        overlay = tmp_path / "overlay.json"
        overlay.write_text("{}", encoding="utf-8")

        result = CliRunner().invoke(
            validate_command, [str(several), "--merge", str(overlay)]
        )

        assert result.exit_code == 1
        assert "holds several datasets" in result.output
        assert "pick one with --table" in result.output
        assert "scan_a_z0, scan_b_z0, scan_c_z0" in result.output

    def test_validate_merge_takes_one_table(self, several, tmp_path):
        overlay = tmp_path / "overlay.json"
        overlay.write_text("{}", encoding="utf-8")

        result = CliRunner().invoke(
            validate_command,
            [str(several), "--merge", str(overlay), "--table", "scan_b_z0"],
        )

        assert result.exit_code == 0, result.output
        assert "scan_b_z0: OK" in result.output
        assert "scan_a_z0" not in result.output

    def test_report_has_a_section_for_each_dataset(self, several, tmp_path):
        page = tmp_path / "report.html"

        result = CliRunner().invoke(report_command, [str(several), "-o", str(page)])

        assert result.exit_code == 0, result.output
        text = page.read_text(encoding="utf-8")
        headings = [text.index(f"<h2>{dataset_id}</h2>") for dataset_id in IDS]
        assert headings == sorted(headings)
        assert "<th>Dataset</th>" in text
        for size in ("50", "4.40625", "10"):
            assert f"<td>{size} \u00b5m</td>" in text

    def test_ion_image_skips_the_dataset_that_lacks_the_mz(self, several, tmp_path):
        target = tmp_path / "ion.png"

        result = CliRunner().invoke(
            ion_image_command, [str(several), "300", "-o", str(target)]
        )

        assert result.exit_code == 0, result.output
        assert "scan_a_z0: no image. m/z 300.0000 is outside its mass axis" in (
            result.output
        )
        assert sorted(path.name for path in tmp_path.iterdir()) == [
            "ion_scan_b_z0.png",
            "ion_scan_c_z0.png",
        ]

    def test_ion_image_fails_when_no_dataset_has_the_mz(self, several, tmp_path):
        target = tmp_path / "ion.png"

        result = CliRunner().invoke(
            ion_image_command, [str(several), "700", "-o", str(target)]
        )

        assert result.exit_code == 1
        assert "No table has an image for m/z 700.0000" in result.output
        for dataset_id in IDS:
            assert f"{dataset_id}_z0: m/z 700.0000 is outside" in result.output
        assert list(tmp_path.iterdir()) == []


class TestOtherFormatsAndSiblingTables:
    """A timsTOF run and an imzML with a mobility array, in one store."""

    SOURCES = {
        "tims": FIXTURES / "synthetic_tims.d",
        "mob": FIXTURES / "mobility_continuous.imzML",
    }

    @pytest.fixture(scope="class")
    def stores(self, tmp_path_factory):
        folder = tmp_path_factory.mktemp("mixed")
        together = folder / "mixed.zarr"
        assert convert_msi(
            list(self.SOURCES.values()),
            together,
            dataset_id=list(self.SOURCES),
            resampling_config={},
        )
        alone = {}
        for dataset_id, source in self.SOURCES.items():
            alone[dataset_id] = folder / f"{dataset_id}.zarr"
            assert convert_msi(
                source, alone[dataset_id], dataset_id=dataset_id, resampling_config={}
            )
        return together, alone

    def test_a_sibling_table_is_listed_with_its_dataset(self, stores):
        together, _ = stores
        datasets = thyra.list_datasets(together)
        assert datasets["mob"]["elements"]["tables"] == ["mob_z0", "mob_z0_mobility"]
        assert datasets["tims"]["elements"]["tables"] == ["tims_z0"]

    def test_each_dataset_equals_its_own_store(self, stores):
        together, alone = stores
        harness = _harness()
        ours = harness.build_manifest(together, TIMESTAMPS)
        for dataset_id, path in alone.items():
            theirs = harness.build_manifest(path, TIMESTAMPS)
            for section in ("arrays", "groups", "files"):
                expected = {
                    key: entry for key, entry in theirs[section].items() if "/" in key
                }
                assert expected
                assert {key: ours[section].get(key) for key in expected} == expected


class TestAPartThatFailsWhileItIsSaved:
    """The partial part stays in the work folder, which moves as one piece."""

    @pytest.fixture
    def second_save_fails(self, monkeypatch):
        import zarr

        real = zarr.consolidate_metadata

        def consolidate(store, *args, **kwargs):
            if "part1" in str(store):
                raise OSError("no space left on device")
            return real(store, *args, **kwargs)

        monkeypatch.setattr(zarr, "consolidate_metadata", consolidate)

    def test_one_folder_is_set_aside(self, tmp_path, second_save_fails):
        out = tmp_path / "scans.zarr"

        assert not convert_msi(
            INPUTS[:2], out, dataset_id=IDS[:2], resampling_config={}
        )

        assert _beside(out) == ["scans.zarr.failed"]
        left = sorted(path.name for path in (tmp_path / "scans.zarr.failed").iterdir())
        assert left[0] == "part0"
        assert len(left) == 2 and left[1].startswith("part1.incomplete-")

    def test_one_line_says_where_it_went(self, tmp_path, second_save_fails, thyra_logs):
        out = tmp_path / "scans.zarr"

        with thyra_logs("thyra", logging.ERROR) as records:
            convert_msi(INPUTS[:2], out, dataset_id=IDS[:2], resampling_config={})

        moved = [m for m in records.messages if "was moved to" in m]
        assert len(moved) == 1
        assert moved[0].split(" It will not open")[0].endswith("scans.zarr.failed.")

    def test_the_reason_names_the_input(self, tmp_path, second_save_fails):
        with pytest.raises(ConversionFailed) as raised:
            convert_msi(
                INPUTS[:2],
                tmp_path / "scans.zarr",
                dataset_id=IDS[:2],
                resampling_config={},
                raise_on_failure=True,
            )

        message = str(raised.value)
        assert message.startswith("Input 2 of 2, ")
        assert "no space left on device" in message


class TestAnInterruptThatComesTooLate:
    """Past the final rename the call has succeeded, whatever interrupts it."""

    def test_one_while_the_work_folder_is_removed(self, tmp_path, monkeypatch):
        def interrupted(work):
            raise KeyboardInterrupt

        monkeypatch.setattr(convert_module, "_remove_work_folder", interrupted)
        out = tmp_path / "scans.zarr"

        done = convert_msi(INPUTS[:2], out, dataset_id=IDS[:2], resampling_config={})

        assert done is True
        assert sorted(spatialdata.read_zarr(out).tables) == ["scan_a_z0", "scan_b_z0"]

    def test_the_command_line_keeps_the_store_then(self, tmp_path, monkeypatch):
        def interrupted(work):
            raise KeyboardInterrupt

        monkeypatch.setattr(convert_module, "_remove_work_folder", interrupted)
        out = tmp_path / "scans.zarr"
        arguments = [str(INPUTS[0]), str(INPUTS[1]), str(out)]

        result = CliRunner().invoke(
            main, arguments + ["--dataset-id", "a", "--dataset-id", "b"]
        )

        assert result.exit_code == 0, result.output
        assert out.is_dir()
        assert not (tmp_path / "scans.zarr.failed").exists()

    def test_one_just_after_the_rename(self, tmp_path, monkeypatch):
        real = convert_module.retry_on_os_error

        def then_interrupted(action):
            real(action)
            raise KeyboardInterrupt

        monkeypatch.setattr(convert_module, "retry_on_os_error", then_interrupted)
        out = tmp_path / "scans.zarr"

        done = convert_msi(INPUTS[:2], out, dataset_id=IDS[:2], resampling_config={})

        assert done is True
        assert _beside(out) == ["scans.zarr"]
        assert sorted(spatialdata.read_zarr(out).tables) == ["scan_a_z0", "scan_b_z0"]


class TestOneInputOnTheCommandLineRefusesAsBefore:
    """The words one INPUT and one OUTPUT were refused with, unchanged."""

    def test_no_path_lacks_its_input(self):
        result = CliRunner().invoke(main, [])

        assert result.exit_code == 2
        assert "Missing argument 'INPUT'." in result.output

    def test_a_path_that_does_not_exist_is_an_invalid_input(self, tmp_path):
        result = CliRunner().invoke(main, [str(tmp_path / "nope.imzML")])

        assert result.exit_code == 2
        assert "Invalid value for 'INPUT': Path" in result.output
        assert "does not exist." in result.output

    def test_a_missing_input_among_several_is_named(self, tmp_path):
        arguments = [str(INPUTS[0]), str(tmp_path / "nope.imzML"), str(tmp_path / "o")]

        result = CliRunner().invoke(main, arguments)

        assert result.exit_code == 2
        assert "Invalid value for 'INPUT': Path" in result.output
        assert "nope.imzML" in result.output

    def test_a_bad_id_is_refused_in_its_old_words(self, tmp_path):
        arguments = [str(INPUTS[0]), str(tmp_path / "out.zarr")]

        result = CliRunner().invoke(main, arguments + ["--dataset-id", "bad id"])

        assert result.exit_code == 2
        assert "Invalid value for dataset_id: Dataset ID names every" in result.output
        assert "once for each input" not in result.output

    def test_the_pixel_size_is_still_refused_first(self, tmp_path):
        arguments = [str(INPUTS[0]), str(tmp_path / "out.zarr")]

        result = CliRunner().invoke(
            main, arguments + ["--dataset-id", "bad id", "--pixel-size", "-1"]
        )

        assert result.exit_code == 2
        assert "Invalid value for '--pixel-size'" in result.output

    def test_version_needs_no_path(self):
        result = CliRunner().invoke(main, ["--version"])

        assert result.exit_code == 0
        assert "Missing argument" not in result.output


class _Typed:
    """A click context in which the named parameters were typed."""

    def __init__(self, *names: str) -> None:
        self.names = names

    def get_parameter_source(self, name: str):
        import click

        typed = name in self.names
        source = click.core.ParameterSource
        return source.COMMANDLINE if typed else source.DEFAULT


class TestReaderOptionsForSeveralKindsOfSource:
    """``use_recalibrated_state`` is always set; it must not be named unasked."""

    OPTIONS = {"use_recalibrated_state": True}
    IMZML, BRUKER = ("imzml", False), ("bruker", False)

    def test_one_kind_keeps_what_reaches_it(self):
        assert _options_that_reach(self.OPTIONS, [self.BRUKER], None) == self.OPTIONS
        assert _options_that_reach(self.OPTIONS, [self.IMZML], None) == {}

    def test_a_default_that_reaches_only_some_inputs_is_left_out(self):
        kinds = [self.IMZML, self.BRUKER]
        assert _options_that_reach(self.OPTIONS, kinds, _Typed()) == {}

    def test_a_typed_option_that_reaches_some_input_is_kept(self):
        kinds = [self.IMZML, self.BRUKER]
        typed = _Typed("use_recalibrated")
        assert _options_that_reach(self.OPTIONS, kinds, typed) == self.OPTIONS

    def test_an_option_that_reaches_every_input_is_kept(self):
        options = {"intensity_threshold": 5.0}
        kinds = [self.IMZML, self.BRUKER]
        assert _options_that_reach(options, kinds, _Typed()) == options

    def test_an_undetected_source_keeps_every_option(self):
        kinds = [("", False), self.BRUKER]
        assert _options_that_reach(self.OPTIONS, kinds, None) == self.OPTIONS


class TestAnOutputThatAppearsDuringTheRun:
    """Something else wrote at the output name: the command leaves it alone."""

    def test_the_command_line_does_not_move_it_aside(self, tmp_path, monkeypatch):
        real = store_assembly.assemble
        out = tmp_path / "scans.zarr"

        def and_the_output_appears(parts, store):
            real(parts, store)
            out.mkdir()
            (out / "written_by_another_run").write_text("kept", encoding="utf-8")

        monkeypatch.setattr(store_assembly, "assemble", and_the_output_appears)
        arguments = [str(INPUTS[0]), str(INPUTS[1]), str(out)]

        result = CliRunner().invoke(
            main, arguments + ["--dataset-id", "a", "--dataset-id", "b"]
        )

        assert result.exit_code == 1
        assert (out / "written_by_another_run").read_text(encoding="utf-8") == "kept"
        assert not (tmp_path / "scans.zarr.failed").exists()
        kept = [path for path in tmp_path.iterdir() if ".incomplete-" in path.name]
        assert len(kept) == 1
        assert sorted(spatialdata.read_zarr(kept[0] / "store").tables) == [
            "a_z0",
            "b_z0",
        ]


class TestNoUpstreamWarningsFromTheAssembly:
    """The assembly is as quiet as the one-input save it follows."""

    PATTERNS = ("is not recognized as a component", "Consolidated metadata is")

    def test_none_is_shown(self, tmp_path):
        import warnings

        with warnings.catch_warnings(record=True) as shown:
            warnings.simplefilter("always")
            assert convert_msi(
                INPUTS[:2],
                tmp_path / "scans.zarr",
                dataset_id=IDS[:2],
                resampling_config={},
            )

        texts = [str(warning.message) for warning in shown]
        assert not [t for t in texts if any(p in t for p in self.PATTERNS)]

    def test_a_caller_that_makes_them_errors_still_gets_its_store(self, tmp_path):
        import warnings

        out = tmp_path / "scans.zarr"
        with warnings.catch_warnings():
            for pattern in ("Object at.*is not recognized", "Consolidated metadata"):
                warnings.filterwarnings("error", message=pattern)
            done = convert_msi(
                INPUTS[:2], out, dataset_id=IDS[:2], resampling_config={}
            )

        assert done is True
        assert out.is_dir()


def _part(dataset_id: str, images: List[str]) -> Part:
    return Part(
        dataset_id=dataset_id,
        path=Path("unused"),
        block={},
        spatialdata_attrs=None,
        elements={"images": images, "tables": [f"{dataset_id}_z0"]},
        kind_attrs={},
        zarr_format=3,
    )


class TestADatasetIdThatIsAnImageName:
    """An image can have a coordinate system named after itself."""

    def test_the_later_dataset_carries_the_name(self):
        first = _part("slide", ["slide_z0_tic", "slide_optical_overview"])
        second = _part("slide_optical_overview", ["slide_optical_overview_z0_tic"])

        problem = part_problem(second, [first]) or ""

        assert "\n" not in problem
        assert "'slide_optical_overview' is also the name of an image" in problem
        assert "of dataset 'slide'" in problem

    def test_the_earlier_dataset_carries_the_name(self):
        first = _part("slide_optical_overview", ["slide_optical_overview_z0_tic"])
        second = _part("slide", ["slide_z0_tic", "slide_optical_overview"])

        problem = part_problem(second, [first]) or ""

        assert "'slide_optical_overview' is also the name of an image" in problem

    def test_other_ids_pass(self):
        first = _part("slide", ["slide_z0_tic", "slide_optical_overview"])
        second = _part("slide_b", ["slide_b_z0_tic"])

        assert part_problem(second, [first]) is None


class TestAnEmptyInputOnTheCommandLine:
    """An empty string is no path: it must not be read as the current folder."""

    @pytest.mark.parametrize("arguments", [["", "out.zarr"], [""]])
    def test_it_is_refused_as_an_input_that_does_not_exist(self, arguments):
        result = CliRunner().invoke(main, arguments)

        assert result.exit_code == 2
        assert "Invalid value for 'INPUT': Path '' does not exist." in result.output

    def test_it_is_refused_among_several_inputs(self, tmp_path):
        arguments = [str(INPUTS[0]), "", str(tmp_path / "out.zarr")]

        result = CliRunner().invoke(main, arguments)

        assert result.exit_code == 2
        assert "Invalid value for 'INPUT': Path '' does not exist." in result.output
        assert list(tmp_path.iterdir()) == []

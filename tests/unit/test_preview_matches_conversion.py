"""What a preview promises is what a conversion records (issue #581).

``preview_msi`` reads metadata only and a conversion opens the source in
full, so the two take different routes through several readers. Each test
here previews an acquisition, converts the same one, and compares the
preview with what the store says.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from unittest.mock import patch

import numpy as np
import pytest

from thyra import preview_msi
from thyra.convert import convert_msi
from thyra.metadata.schema import build_msi_metadata
from thyra.metadata.schema.store_io import read_msi_metadata_blocks
from thyra.readers.waters.masslynx_lib import FunctionType
from thyra.readers.waters.waters_reader import WatersReader
from thyra.resampling.axis_planner import AxisPlanner
from thyra.resampling.types import ResamplingConfig

from .metadata.extractors.test_spectrum_type_statements import (
    CENTROID_TERM,
    PROFILE_TERM,
    _write_imzml,
)
from .readers.test_reader_conformance import CASES
from .readers.test_waters_reader import _fake_library, _make_imaging_grid

FIXTURES = Path(__file__).resolve().parents[1] / "data" / "fixtures"

Facts = Tuple[Optional[str], Optional[str], Optional[Tuple[float, float]]]


def _previewed(path: Path) -> Facts:
    preview = preview_msi(path)
    assert preview.readable, preview.error
    return preview.spectrum_representation, preview.analyzer, preview.width_at_mz


def _converted(path: Path, output: Path) -> Facts:
    """The same three facts, read back from a store with every default."""
    assert convert_msi(
        path, output, pixel_size_um=10.0, resampling_config={"method": "auto"}
    )
    block: Dict[str, Any] = next(iter(read_msi_metadata_blocks(output).values()))
    analysis = block["ms_analysis"]
    axis = next(
        step["parameters"]
        for step in block["processing"]
        if step["name"] == "mass axis resampling"
    )
    return (
        analysis.get("spectrum_representation"),
        analysis.get("analyzer"),
        (axis["mass_width_da"], axis["reference_mz"]),
    )


@pytest.mark.parametrize("format_name", sorted(CASES))
def test_every_format_previews_what_it_converts_to(format_name, tmp_path):
    with CASES[format_name](tmp_path) as reader:
        source = Path(reader.data_path)

    previewed = _previewed(source)

    assert previewed == _converted(source, tmp_path / "out.zarr")
    assert previewed[0] is not None, "every one of these sources states it"


@pytest.mark.parametrize(
    "stem, expected",
    [
        ("solarix_fticr", ("profile", "FTICR")),
        ("mobility_processed", ("centroid", "TOF")),
    ],
)
def test_an_imzml_that_states_its_analyser(stem, expected, tmp_path):
    source = FIXTURES / f"{stem}.imzML"

    previewed = _previewed(source)

    assert previewed[:2] == expected
    assert previewed == _converted(source, tmp_path / "out.zarr")


def test_a_guessed_representation_is_left_out_of_both(tmp_path):
    """Nothing in the file says profile or centroid, so neither may the preview."""
    with CASES["imzml"](tmp_path) as reader:
        source = Path(reader.data_path)
    text = source.read_text(encoding="iso-8859-1")
    text, removed = re.subn(r"<cvParam[^>]*MS:100012[78][^>]*/>", "", text)
    assert removed, "the fixture states no representation to remove"
    source.write_text(text, encoding="iso-8859-1")

    previewed = _previewed(source)

    assert previewed[0] is None
    assert previewed == _converted(source, tmp_path / "out.zarr")


def test_an_imzml_of_mixed_spectra_previews_as_its_first(tmp_path):
    """The one admitted difference: a preview stops at the first spectrum (D81)."""
    source = _write_imzml(
        tmp_path / "mixed.imzML",
        file_content=(),
        group_term="",
        spectrum_terms=[CENTROID_TERM] + [PROFILE_TERM] * 5,
    )

    previewed = _previewed(source)

    assert previewed[0] == "centroid"
    assert _converted(source, tmp_path / "out.zarr")[0] is None


@pytest.mark.parametrize("profile", [False, True])
@patch("thyra.readers.waters.waters_reader.build_imaging_grid")
@patch("thyra.readers.waters.waters_reader.MassLynxLib")
def test_waters_agrees_with_the_reader_a_conversion_opens(
    library_class, build_grid, profile, mock_waters_data
):
    """MassLynx is mocked, so the full reader is compared, not a store."""
    library = _fake_library()
    library_class.get_instance.return_value = library
    library.is_imaging_file.return_value = True
    library.get_number_of_functions.return_value = 1
    library.classify_function.return_value = FunctionType.MS
    library.is_raw_spectrum_profile.return_value = profile
    library.get_acquisition_range.return_value = (100.0, 1000.0)
    library.get_acquisition_date.return_value = "2026-01-15"
    library.is_lockmass_corrected.return_value = False
    library.get_lockmass_function.return_value = -1
    library.read_spectrum.return_value = (np.array([200.0, 400.0]), np.ones(2))
    build_grid.return_value = _make_imaging_grid()

    previewed = _previewed(mock_waters_data)

    with WatersReader(mock_waters_data) as reader:
        recorded = build_msi_metadata(
            reader.get_comprehensive_metadata(),
            pixel_size_um=(100.0, 100.0),
            source_format="waters",
        ).ms_analysis
        planner = AxisPlanner(reader, ResamplingConfig())
        width = planner.reference_params(planner.resolve().axis_type)
    assert previewed == (recorded.spectrum_representation, recorded.analyzer, width)
    assert previewed[0] == "centroid", "the vendor centroid is the default"
    assert previewed[2] == (0.002, 1000.0)

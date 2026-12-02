"""Scan positions from the line file of a stage script (D94).

The run these tests build is a small copy of the measured ones: one
function, every scan reporting stage position 0, 0, and a line file whose
marks are line starts. Line ``k`` column ``c`` is MassLynx scan number
``mark_k + row 8 + c`` (scans counted from 1), so 0-based scan index
``mark_k + row 8 + c - 1``.
"""

import logging
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from thyra.errors import ConversionRefused
from thyra.readers.waters.imaging_grid import build_imaging_grid, regrid_for_functions
from thyra.readers.waters.instrument import DeclaredRegion, StagePattern
from thyra.readers.waters.masslynx_lib import FunctionType, ScanInfoData
from thyra.readers.waters.scripted_stage import (
    LineMarks,
    UnusableLineMarks,
    parse_line_marks,
    place_scans,
    read_line_marks,
)
from thyra.readers.waters.waters_reader import WatersReader

FILE_NAME = "200101_1200_wrensdataMALDI.txt"

#: Four pixels a line, first pixel two scans after the mark, first mark 1.
X0, Y0, PX, PY, COUNT, DELAY, FIRST = -2.0, 3.0, 50.0, 40.0, 4, 2, 1
#: Later lines start every nine scans, give or take one.
LISTED = [10, 20, 29]
N_LINES = len(LISTED) + 1
N_SCANS = 40


def _text(
    x0=X0,
    y0=Y0,
    flags=(1, 1),
    px=PX,
    py=PY,
    count=COUNT,
    delay=DELAY,
    first=FIRST,
    listed=LISTED,
    newline="\r\n",
):
    rows = [x0, y0, *flags, px, py, count, delay, first, *listed]
    return newline.join(f"{row:g}" for row in rows) + newline


def _marks(**kwargs) -> LineMarks:
    parsed = parse_line_marks(_text(**kwargs), FILE_NAME)
    assert isinstance(parsed, LineMarks), parsed
    return parsed


def _scan(x_mm=0.0, y_mm=0.0, rt=1.0):
    return ScanInfoData(
        ms_level=2,
        polarity=0,
        drift_scan_count=0,
        is_profile=0,
        precursor_mz=885.55,
        rt=rt,
        laser_x_pos=x_mm,
        laser_y_pos=y_mm,
    )


def _one_position_run(n_scans=N_SCANS, func=0):
    """Scan map of a run whose scans all report stage position 0, 0."""
    return {(func, scan): _scan(rt=float(scan)) for scan in range(n_scans)}


def _expected_pixels(marks=(FIRST, *LISTED), count=COUNT, delay=DELAY):
    """0-based scan index -> (column, line), by the rule in the docstring."""
    return {
        mark + delay + column - 1: (column, line)
        for line, mark in enumerate(marks)
        for column in range(count)
    }


def _library(scan_map):
    """A MassLynxLib stand-in that reports the records of ``scan_map``."""
    ml = MagicMock()
    functions = sorted({func for func, _scan_index in scan_map})
    ml.get_number_of_functions.return_value = len(functions)
    ml.get_number_of_scans_in_function.side_effect = lambda _h, func: sum(
        1 for f, _scan_index in scan_map if f == func
    )
    ml.get_scan_info.side_effect = lambda _h, func, scan: scan_map[(func, scan)]
    return ml


def _two_boxes():
    """A method's region table: two disjoint boxes, two lines in each.

    The lines lie at y = 3000, 3040, 3080 and 3120 um, the pixels at
    x = -2000 to -1850 um.
    """
    width = (COUNT - 1) * PX
    return StagePattern(
        None,
        None,
        (
            DeclaredRegion(1, X0 * 1000.0, Y0 * 1000.0, width, PY),
            DeclaredRegion(2, X0 * 1000.0, Y0 * 1000.0 + 2 * PY, width, PY),
        ),
    )


def enumerate_scans(scan_map):
    """``scan_map`` renumbered from 0, as one function's scans are."""
    for index, (_key, info) in enumerate(sorted(scan_map.items())):
        yield (0, index), info


def _grid(scan_map, line_marks=None, **kwargs):
    types = {func: FunctionType.MS for func, _scan_index in scan_map}
    return build_imaging_grid(
        _library(scan_map), None, types, line_marks=line_marks, **kwargs
    )


class TestReadingTheFile:
    def test_the_header_rows_and_the_marks(self):
        marks = _marks()

        assert (marks.x_start_mm, marks.y_start_mm) == (X0, Y0)
        assert (marks.x_pixel_um, marks.y_pixel_um) == (PX, PY)
        assert marks.flags == (1.0, 1.0)
        assert marks.pixels_per_line == COUNT
        assert marks.scans_to_first_pixel == DELAY
        assert marks.file_name == FILE_NAME

    def test_the_first_lines_mark_is_row_nine(self):
        marks = _marks()

        assert marks.marks == (FIRST, *LISTED)
        assert marks.n_lines == len(LISTED) + 1

    def test_scan_numbers_count_from_one(self):
        marks = _marks()

        assert marks.first_scan(0) == FIRST + DELAY - 1
        assert marks.first_scan(1) == LISTED[0] + DELAY - 1

    def test_the_row_ending_does_not_matter(self):
        assert _marks(newline="\n") == _marks(newline="\r\n")

    @pytest.mark.parametrize(
        "kwargs, said",
        [
            ({"flags": (1, -1)}, "rows 3 and 4 are 1 and -1"),
            ({"flags": (0, 1)}, "rows 3 and 4 are 0 and 1"),
            ({"px": 0}, "pixel size"),
            ({"py": -50}, "pixel size"),
            ({"count": 0}, "row 7"),
            ({"count": 1}, "row 7"),
            ({"count": 4.5}, "row 7"),
            ({"delay": -1}, "row 8"),
            ({"first": 1.5}, "row 9"),
            ({"delay": 0, "first": 0}, "before the run's first scan"),
            ({"listed": [10, 20, 20]}, "do not rise"),
            ({"listed": [10, 13, 23]}, "fewer than the 4 pixels"),
            ({"listed": [10.5, 20, 29]}, "not whole"),
            ({"listed": []}, "at least one line"),
        ],
    )
    def test_a_file_that_cannot_be_trusted_is_not_used(self, kwargs, said):
        parsed = parse_line_marks(_text(**kwargs), FILE_NAME)

        assert isinstance(parsed, UnusableLineMarks)
        assert said in parsed.reason
        assert FILE_NAME in parsed.note()

    def test_text_in_the_file_is_not_a_number(self):
        parsed = parse_line_marks(_text() + "end\r\n", FILE_NAME)

        assert isinstance(parsed, UnusableLineMarks)
        assert "not a number" in parsed.reason

    def test_a_first_line_longer_than_the_others_is_not_trusted(self):
        # Row 9 puts the first line 30 scans before the second, and every
        # other line is 9 or 10 scans long.
        parsed = parse_line_marks(_text(listed=[31, 41, 50]), FILE_NAME)

        assert isinstance(parsed, UnusableLineMarks)
        assert "first line is 30 scans long" in parsed.reason

    def test_a_first_line_a_little_off_the_others_is_kept(self):
        # 12 scans against 9 and 10: within the three scans a run's own
        # steps differ by.
        assert _marks(listed=[13, 23, 32]).marks[0] == FIRST


class TestFindingTheFile:
    def test_a_folder_without_one(self, tmp_path):
        assert read_line_marks(tmp_path) is None

    def test_a_folder_with_one(self, tmp_path):
        (tmp_path / FILE_NAME).write_text(_text(), newline="")

        assert read_line_marks(tmp_path) == _marks()

    def test_the_name_is_matched_without_case(self, tmp_path):
        (tmp_path / "1_2_WRENSDATAMALDI.TXT").write_text(_text(), newline="")

        assert isinstance(read_line_marks(tmp_path), LineMarks)

    def test_two_of_them_are_not_used(self, tmp_path):
        (tmp_path / FILE_NAME).write_text(_text(), newline="")
        (tmp_path / "200102_0900_wrensdataMALDI.txt").write_text(_text(), newline="")

        found = read_line_marks(tmp_path)

        assert isinstance(found, UnusableLineMarks)
        assert "2 of them" in found.reason

    def test_a_missing_folder_has_none(self, tmp_path):
        assert read_line_marks(tmp_path / "gone.raw") is None


class TestPlacingTheScans:
    def test_each_pixel_is_the_scan_the_rule_names(self):
        placed, _report = place_scans(_one_position_run(), _marks())

        expected = _expected_pixels()
        for (_func, scan), info in placed.items():
            if scan not in expected:
                assert not info.has_position, scan
                continue
            column, line = expected[scan]
            assert info.laser_x_pos == pytest.approx(X0 + column * PX / 1000.0)
            assert info.laser_y_pos == pytest.approx(Y0 + line * PY / 1000.0)

    def test_the_first_pixel_of_a_line(self):
        placed, _report = place_scans(_one_position_run(), _marks())

        # Line 1's mark is scan number 10, row 8 says 2 scans: scan number
        # 12, which is index 11.
        first = placed[(0, 11)]
        assert (first.laser_x_pos, first.laser_y_pos) == (X0, Y0 + PY / 1000.0)
        assert not placed[(0, 10)].has_position

    def test_everything_but_the_position_is_kept(self):
        run = _one_position_run()
        placed, _report = place_scans(run, _marks())

        for key, info in placed.items():
            assert (info.rt, info.precursor_mz, info.ms_level) == (
                run[key].rt,
                885.55,
                2,
            )

    def test_the_run_it_was_given_is_left_alone(self):
        run = _one_position_run()
        place_scans(run, _marks())

        assert all(info.laser_x_pos == 0.0 for info in run.values())

    def test_the_report(self):
        _placed, report = place_scans(_one_position_run(), _marks())

        assert report == {
            "source": "stage_script_line_file",
            "file": FILE_NAME,
            "start_mm": [X0, Y0],
            "unread_rows_3_4": [1.0, 1.0],
            "pixel_size_um": [PX, PY],
            "pixels_per_line": COUNT,
            "scans_to_first_pixel": DELAY,
            "first_line_mark": FIRST,
            "n_lines": N_LINES,
            "scans_placed": N_LINES * COUNT,
            "scans_not_placed": N_SCANS - N_LINES * COUNT,
        }

    def test_a_run_stopped_inside_its_last_line(self):
        # The last line starts at index 30; a run of 32 scans holds two of
        # its four pixels.
        placed, report = place_scans(_one_position_run(n_scans=32), _marks())

        assert report["scans_placed"] == (N_LINES - 1) * COUNT + 2
        assert placed[(0, 31)].has_position

    def test_a_first_pixel_at_the_first_scan(self):
        # Rows 8 and 9 of 1 and 0 name scan number 1, the run's first.
        marks = _marks(delay=1, first=0, listed=[9, 18, 27])
        placed, report = place_scans(_one_position_run(), marks)

        assert placed[(0, 0)].laser_x_pos == X0
        assert report["scans_placed"] == N_LINES * COUNT

    def test_a_run_that_ends_soon_after_its_last_line_is_quiet(self, thyra_logs):
        with thyra_logs("thyra.readers.waters", logging.WARNING) as records:
            place_scans(_one_position_run(), _marks())

        assert not records.messages

    def test_a_run_that_goes_on_long_after_its_last_line(self, thyra_logs):
        # The last pixel is index 33 and a line takes 10 scans at most; 30
        # more scans is room for lines the file does not list.
        with thyra_logs("thyra.readers.waters", logging.WARNING) as records:
            _placed, report = place_scans(_one_position_run(n_scans=64), _marks())

        assert report["scans_placed"] == N_LINES * COUNT
        assert len(records.messages) == 1
        assert "30 scans after the last line" in records.messages[0]

    def test_a_file_saved_with_a_byte_order_mark(self, tmp_path):
        (tmp_path / FILE_NAME).write_text(_text(), newline="", encoding="utf-8-sig")

        assert read_line_marks(tmp_path) == _marks()

    def test_a_file_that_runs_past_the_scans(self):
        result = place_scans(_one_position_run(n_scans=30), _marks())

        assert isinstance(result, UnusableLineMarks)
        assert "last line starts at scan 31" in result.reason
        assert "30 scans" in result.reason

    def test_a_run_of_two_functions(self):
        run = {**_one_position_run(func=0), **_one_position_run(func=1)}

        result = place_scans(run, _marks())

        assert isinstance(result, UnusableLineMarks)
        assert "2 functions" in result.reason

    def test_a_pixel_at_the_no_position_value_stays_a_pixel(self):
        # Column 2 of line 1 lies at exactly (-1.0, -1.0) mm, which a scan
        # record also uses to say it has no position.
        marks = _marks(x0=-2.0, px=500.0, y0=-2.0, py=1000.0)
        placed, _report = place_scans(_one_position_run(), marks)

        pixel = placed[(0, LISTED[0] + DELAY + 2 - 1)]
        assert pixel.has_position
        assert pixel.laser_x_pos == pytest.approx(-1.0)
        assert pixel.laser_y_pos == -1.0


class TestTheGrid:
    def test_a_run_of_one_position_is_placed_from_the_file(self):
        grid = _grid(_one_position_run(), _marks())

        assert grid.dimensions == (COUNT, N_LINES, 1)
        assert (grid.pixel_size_x, grid.pixel_size_y) == (PX, PY)
        assert grid.no_raster_reason is None
        assert grid.x_lattice.origin == pytest.approx(X0 * 1000.0)
        assert grid.y_lattice.origin == pytest.approx(Y0 * 1000.0)

    def test_every_placed_scan_has_its_pixel(self):
        grid = _grid(_one_position_run(), _marks())

        expected = _expected_pixels()
        located = {
            scan: grid.get_coordinates(info)
            for (_func, scan), info in grid.scan_map.items()
        }
        assert {s: c for s, c in located.items() if c is not None} == {
            scan: (column, line, 0) for scan, (column, line) in expected.items()
        }

    def test_the_grid_says_where_the_positions_came_from(self):
        grid = _grid(_one_position_run(), _marks())

        assert grid.position_source["source"] == "stage_script_line_file"
        assert grid.position_source["file"] == FILE_NAME
        assert grid.pixel_size_source == ("stage script file", "stage script file")

    def test_without_the_file_the_run_is_refused_as_before(self):
        with pytest.raises(ConversionRefused) as refused:
            _grid(_one_position_run())

        assert "same stage position" in str(refused.value)
        assert "line file" not in str(refused.value)

    def test_a_file_that_was_not_used_is_named_in_the_refusal(self):
        unusable = parse_line_marks(_text(flags=(1, -1)), FILE_NAME)

        with pytest.raises(ConversionRefused) as refused:
            _grid(_one_position_run(), unusable)

        message = str(refused.value)
        assert "same stage position" in message
        assert FILE_NAME in message
        assert "rows 3 and 4 are 1 and -1" in message

    def test_a_file_that_does_not_fit_the_scans_is_named_too(self):
        with pytest.raises(ConversionRefused, match="last line starts at scan 31"):
            _grid(_one_position_run(n_scans=30), _marks())

    def test_a_metadata_reader_is_told_why_as_well(self):
        unusable = parse_line_marks(_text(flags=(1, -1)), FILE_NAME)

        grid = _grid(_one_position_run(), unusable, allow_single_position=True)

        assert FILE_NAME in grid.no_raster_reason
        assert grid.position_source is None

    def test_a_run_that_carries_its_raster_ignores_the_file(self):
        # Scans report a real 5 x 8 raster; the file describes another.
        run = {
            (0, scan): _scan(0.1 * (scan % 5), 0.2 * (scan // 5), rt=float(scan))
            for scan in range(N_SCANS)
        }

        with_file, without = _grid(run, _marks()), _grid(run)

        assert with_file.position_source is None
        assert with_file.dimensions == without.dimensions == (5, 8, 1)
        assert with_file.x_index_map == without.x_index_map
        assert with_file.y_index_map == without.y_index_map
        assert with_file.pixel_size_source == ("stage positions", "stage positions")
        assert with_file.scan_map == run

    def test_regions_the_method_declares_are_not_applied(self):
        # The script moved the stage; a region table left in the method
        # describes some other acquisition.
        grid = _grid(_one_position_run(), _marks(), pattern=_two_boxes())

        assert grid.dimensions == (COUNT, N_LINES, 1)
        assert grid.regions == ()
        assert grid.declared == ()

    def test_the_same_boxes_do_split_a_run_that_carries_those_positions(self):
        # What the test above would see if the regions were applied: the
        # boxes are disjoint and each holds two of the four lines.
        placed, _report = place_scans(_one_position_run(), _marks())
        carried = {key: info for key, info in placed.items() if info.has_position}

        grid = _grid(dict(enumerate_scans(carried)), pattern=_two_boxes())

        assert [placement.number for placement in grid.regions] == [1, 2]

    def test_a_pixel_size_that_is_not_a_round_number(self):
        grid = _grid(_one_position_run(), _marks(px=33.333, py=12.5))

        assert grid.dimensions == (COUNT, N_LINES, 1)
        assert grid.pixel_size_x == pytest.approx(33.333, abs=0.005)
        assert grid.pixel_size_y == pytest.approx(12.5, abs=0.005)

    def test_a_refit_keeps_the_source(self):
        # The reader re-fits with the method's pattern, regions included.
        # A re-fit that forgot the source would apply them and return a
        # grid split in two without the source.
        grid = _grid(_one_position_run(), _marks(), pattern=_two_boxes())

        refitted = regrid_for_functions(grid, [0], pattern=_two_boxes())

        assert refitted.position_source == grid.position_source is not None
        assert refitted.regions == ()
        assert refitted.dimensions == (COUNT, N_LINES, 1)

    def test_a_refit_stays_quiet_about_the_no_position_value(self, thyra_logs):
        # As the test below, through the re-fit: forgetting the source there
        # brings both warnings back.
        marks = _marks(x0=-2.0, px=500.0, y0=-2.0, py=1000.0)
        grid = _grid(_one_position_run(), marks)

        with thyra_logs("thyra.readers.waters", logging.WARNING) as records:
            regrid_for_functions(grid, [0])

        assert not records.messages

    def test_a_refit_still_names_a_file_that_was_not_used(self):
        unusable = parse_line_marks(_text(flags=(1, -1)), FILE_NAME)
        grid = _grid(_one_position_run(), unusable, allow_single_position=True)

        with pytest.raises(ConversionRefused, match="rows 3 and 4 are 1 and -1"):
            regrid_for_functions(grid, [0], pattern=_two_boxes())

    def test_a_raster_through_the_no_position_value_gets_no_warning(self, thyra_logs):
        # This raster passes through (-1.0, -1.0) mm, and a row and a column
        # of it read -1.0 mm on one axis. On a run that carries its own
        # positions both are worth a warning; here every pixel is kept.
        marks = _marks(x0=-2.0, px=500.0, y0=-2.0, py=1000.0)
        with thyra_logs("thyra.readers.waters", logging.WARNING) as records:
            grid = _grid(_one_position_run(), marks)

        assert grid.dimensions == (COUNT, N_LINES, 1)
        placed = [grid.get_coordinates(info) for info in grid.scan_map.values()]
        assert len([coords for coords in placed if coords]) == N_LINES * COUNT
        assert not records.messages


def _declare_run(raw_dir, n_scans):
    """The files MassLynx writes for one function of ``n_scans`` scans."""
    (raw_dir / "_FUNC001.DAT").write_bytes(b"\x00" * 64)
    (raw_dir / "_FUNC001.IDX").write_bytes(b"\x00" * 30 * n_scans)
    (raw_dir / "_FUNC001.STS").write_bytes(b"\x00" * 64)


def _open(mock_ml_cls, raw_dir, **kwargs):
    """A reader on a one-function run whose scans all report 0, 0.

    Each scan's spectrum carries its own 0-based index as an intensity, so
    a test can tell which scan a pixel holds.
    """
    _declare_run(raw_dir, N_SCANS)
    run = _one_position_run()
    ml = _library(run)
    ml.is_imaging_file.return_value = True
    ml.is_ion_mobility_function.return_value = False
    ml.classify_function.return_value = FunctionType.MS
    ml.get_lockmass_function.return_value = -1
    ml.read_spectrum.side_effect = lambda _h, _func, scan: (
        np.array([100.0, 200.0]),
        np.array([1.0, float(scan)]),
    )
    mock_ml_cls.get_instance.return_value = ml
    return WatersReader(raw_dir, **kwargs)


@patch("thyra.readers.waters.waters_reader.MassLynxLib")
class TestTheReader:
    def test_it_yields_each_pixel_with_its_scan(self, mock_ml_cls, mock_waters_data):
        (mock_waters_data / FILE_NAME).write_text(_text(), newline="")
        reader = _open(mock_ml_cls, mock_waters_data)

        spectra = {
            int(intensities[1]): coords
            for coords, _mzs, intensities in reader.iter_spectra()
        }

        assert spectra == {
            scan: (column, line, 0)
            for scan, (column, line) in _expected_pixels().items()
        }
        reader.close()

    def test_the_acquisition_order_is_the_scan_index(
        self, mock_ml_cls, mock_waters_data
    ):
        (mock_waters_data / FILE_NAME).write_text(_text(), newline="")
        reader = _open(mock_ml_cls, mock_waters_data)

        orders = [
            (order, int(intensities[1]))
            for _c, order, _mzs, intensities in (
                reader.iter_spectra_with_acquisition_order()
            )
        ]

        assert all(order == scan for order, scan in orders)
        assert len(orders) == N_LINES * COUNT
        reader.close()

    def test_the_precursor_is_reported(self, mock_ml_cls, mock_waters_data):
        (mock_waters_data / FILE_NAME).write_text(_text(), newline="")
        reader = _open(mock_ml_cls, mock_waters_data)

        schedule = reader.get_fragmentation()

        assert schedule is not None
        assert schedule.ms_level == 2
        assert schedule.windows[0].target == pytest.approx(885.55)
        reader.close()

    def test_the_store_is_told_where_the_positions_came_from(
        self, mock_ml_cls, mock_waters_data
    ):
        (mock_waters_data / FILE_NAME).write_text(_text(), newline="")
        reader = _open(mock_ml_cls, mock_waters_data)

        specific = reader.get_comprehensive_metadata().format_specific

        assert specific["position_source"]["source"] == "stage_script_line_file"
        assert specific["position_source"]["file"] == FILE_NAME
        assert specific["position_source"]["scans_placed"] == N_LINES * COUNT
        assert specific["pixel_size_source"] == {
            "x": "stage script file",
            "y": "stage script file",
        }
        assert (specific["pixel_count_x"], specific["pixel_count_y"]) == (
            COUNT,
            N_LINES,
        )
        reader.close()

    def test_without_the_file_it_is_refused_as_before(
        self, mock_ml_cls, mock_waters_data
    ):
        reader = _open(mock_ml_cls, mock_waters_data)

        with pytest.raises(ConversionRefused, match="same stage position"):
            reader._ensure_initialized()

    def test_a_file_that_cannot_be_used_is_named(self, mock_ml_cls, mock_waters_data):
        (mock_waters_data / FILE_NAME).write_text(_text(flags=(-1, 1)), newline="")
        reader = _open(mock_ml_cls, mock_waters_data)

        with pytest.raises(ConversionRefused, match="rows 3 and 4 are -1 and 1"):
            reader._ensure_initialized()

    def test_a_metadata_reader_gets_the_image_too(self, mock_ml_cls, mock_waters_data):
        (mock_waters_data / FILE_NAME).write_text(_text(), newline="")
        reader = _open(mock_ml_cls, mock_waters_data, metadata_only=True)
        reader._ensure_initialized()

        assert reader.no_raster_reason is None
        assert reader._imaging_grid.dimensions == (COUNT, N_LINES, 1)
        reader.close()

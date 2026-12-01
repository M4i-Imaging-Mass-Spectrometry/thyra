# thyra/readers/waters/scripted_stage.py
"""Scan positions of a run whose stage was driven by a script (D94).

A MALDI imaging run normally carries its stage position in every scan
record, and :mod:`thyra.readers.waters.imaging_grid` builds the raster from
those. A run acquired with the method's imaging switched off and the stage
moved by a script carries none: every scan reports the same position. The
script leaves a small text file in the ``.raw`` directory instead, named
``<date>_<time>_wrensdataMALDI.txt``, one number per row:

====  =======================================================
Row   Meaning
====  =======================================================
1, 2  stage position of the first pixel, x and y, in mm
3, 4  not read; 1 on every run measured
5, 6  pixel size along x and y, in um
7     pixels per line
8     scans from a line's mark to its first pixel
9     the first line's mark
10+   the mark of every later line, one scan number each
====  =======================================================

A line is one pass along x, and every line runs the same way: the stage
flies back between lines. Pixel ``c`` (from 0) of the line whose mark is
``m`` is MassLynx scan number ``m + row 8 + c``, counting scans from 1.
Scans outside those belong to no pixel: they were taken while the stage
settled or flew back.

Measured on three Synapt G2-Si runs (32,358 to 65,398 scans) against the
copies of them the acquiring laboratory had processed, which hold the
placed scans only and carry a stage position in each: 131,582 scans, every
one the scan this rule names, at the position this rule gives.
"""

import dataclasses
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from .masslynx_lib import NO_POSITION, ScanInfoData

logger = logging.getLogger(__name__)

#: What the side file's name ends in, compared without case.
_SIDE_FILE_SUFFIX = "wrensdatamaldi.txt"

#: Rows before the first listed mark.
_HEADER_ROWS = 9

#: What rows 3 and 4 held on every run measured. Their meaning is not
#: known, so a file with anything else is not placed.
_KNOWN_FLAGS = (1.0, 1.0)

#: How far the first line's step may lie outside the range of the other
#: lines' steps, in scans. The steps of one measured run differ by two.
_FIRST_STEP_SLACK = 3

#: The value written to ``format_specific["position_source"]["source"]``.
SOURCE_NAME = "stage_script_line_file"


@dataclass(frozen=True)
class LineMarks:
    """A stage script's side file, read and checked.

    Attributes:
        file_name: The side file's name, without its directory.
        x_start_mm: Stage x of the first pixel of every line.
        y_start_mm: Stage y of the first line.
        flags: Rows 3 and 4, kept as written.
        x_pixel_um: Pixel size along a line.
        y_pixel_um: Distance between lines.
        pixels_per_line: Scans placed on each line.
        scans_to_first_pixel: Scans from a line's mark to its first pixel.
        marks: The mark of every line in order, the first line's included.
    """

    file_name: str
    x_start_mm: float
    y_start_mm: float
    flags: Tuple[float, float]
    x_pixel_um: float
    y_pixel_um: float
    pixels_per_line: int
    scans_to_first_pixel: int
    marks: Tuple[int, ...]

    @property
    def n_lines(self) -> int:
        """Lines of the image."""
        return len(self.marks)

    def first_scan(self, line: int) -> int:
        """0-based scan index of pixel 0 of ``line``.

        The file counts scans from 1, as MassLynx does; the library and
        the scan map count from 0.
        """
        return self.marks[line] + self.scans_to_first_pixel - 1


@dataclass(frozen=True)
class UnusableLineMarks:
    """A side file that is present and cannot place the scans.

    Attributes:
        file_name: The side file's name, or the names when there are
            several.
        reason: Why it was not used, as a clause that completes
            "... was not used: ".
    """

    file_name: str
    reason: str

    def note(self) -> str:
        """The sentence a refusal adds about this file."""
        return (
            f" A stage script's line file ({self.file_name}) is in the run "
            f"folder, but it was not used: {self.reason}."
        )


def _side_files(raw_path: Path) -> List[Path]:
    """The side files of a ``.raw`` directory, in name order."""
    try:
        return sorted(
            path
            for path in raw_path.iterdir()
            if path.name.lower().endswith(_SIDE_FILE_SUFFIX) and path.is_file()
        )
    except OSError:
        return []


def _whole(value: float) -> Optional[int]:
    """``value`` as an int when it is a whole number, else ``None``."""
    if not math.isfinite(value) or value != int(value):
        return None
    return int(value)


def _header_problem(header: List[float]) -> Optional[str]:
    """Why the nine header rows cannot be used, or ``None``."""
    flag_x, flag_y, x_pixel, y_pixel = header[2:6]
    if not all(math.isfinite(v) for v in header):
        return "a header row is not a finite number"
    if (flag_x, flag_y) != _KNOWN_FLAGS:
        return (
            f"rows 3 and 4 are {flag_x:g} and {flag_y:g}; they were 1 and 1 on "
            "every run this file's layout was measured on, and what another "
            "value means is not known"
        )
    if x_pixel <= 0 or y_pixel <= 0:
        return (
            f"the pixel size in rows 5 and 6 ({x_pixel:g}, {y_pixel:g}) is not positive"
        )
    count, delay, first = (_whole(v) for v in header[6:9])
    if count is None or count < 2:
        # One pixel a line leaves no pitch along the line to fit.
        return f"row 7 ({header[6]:g}) is not a pixel count of two or more"
    if delay is None or delay < 0:
        return f"row 8 ({header[7]:g}) is not a scan count"
    if first is None or first < 0:
        return f"row 9 ({header[8]:g}) is not a scan number"
    if delay + first < 1:
        # Scans count from 1, so the first pixel would be scan number 0.
        return (
            f"rows 8 and 9 ({delay} and {first}) put the first pixel before "
            "the run's first scan"
        )
    return None


def _marks_problem(marks: List[int], count: int) -> Optional[str]:
    """Why the lines' marks cannot be used, or ``None``.

    ``marks`` holds the first line's mark too. Two lines must start at
    least a line's pixels apart, so that no scan is placed twice, and the
    first line, whose mark comes from the header, must be as long as the
    others.
    """
    steps = [later - earlier for earlier, later in zip(marks, marks[1:])]
    if any(step <= 0 for step in steps):
        return "the listed scan numbers do not rise"
    shortest = min(steps)
    if shortest < count:
        return (
            f"two lines start {shortest} scans apart, fewer than the "
            f"{count} pixels of a line"
        )
    later_steps = steps[1:]
    if later_steps:
        low = min(later_steps) - _FIRST_STEP_SLACK
        high = max(later_steps) + _FIRST_STEP_SLACK
        if not low <= steps[0] <= high:
            return (
                f"the first line is {steps[0]} scans long and the others "
                f"{min(later_steps)} to {max(later_steps)}, so the first "
                "line's start in row 9 cannot be trusted"
            )
    return None


def parse_line_marks(text: str, file_name: str) -> Union[LineMarks, UnusableLineMarks]:
    """Read a side file's text.

    Args:
        text: The file's content: one number per row.
        file_name: Its name, for messages and for the store.

    Returns:
        The checked file, or why it cannot be used.
    """
    try:
        values = [float(token) for token in text.split()]
    except ValueError:
        return UnusableLineMarks(file_name, "it holds something that is not a number")
    if len(values) <= _HEADER_ROWS:
        return UnusableLineMarks(
            file_name,
            f"it holds {len(values)} numbers, and nine header rows and at "
            "least one line are needed",
        )
    header, listed = values[:_HEADER_ROWS], values[_HEADER_ROWS:]
    problem = _header_problem(header)
    if problem is not None:
        return UnusableLineMarks(file_name, problem)
    whole = [_whole(v) for v in listed]
    if any(v is None for v in whole):
        return UnusableLineMarks(file_name, "a listed scan number is not whole")
    count, delay, first = int(header[6]), int(header[7]), int(header[8])
    marks = [first] + [v for v in whole if v is not None]
    problem = _marks_problem(marks, count)
    if problem is not None:
        return UnusableLineMarks(file_name, problem)
    return LineMarks(
        file_name=file_name,
        x_start_mm=header[0],
        y_start_mm=header[1],
        flags=(header[2], header[3]),
        x_pixel_um=header[4],
        y_pixel_um=header[5],
        pixels_per_line=count,
        scans_to_first_pixel=delay,
        marks=tuple(marks),
    )


def read_line_marks(raw_path: Path) -> Union[LineMarks, UnusableLineMarks, None]:
    """The stage script's side file of a ``.raw`` directory.

    Returns:
        ``None`` when the directory holds no such file, the checked file
        when it holds one that reads cleanly, and otherwise why the file
        (or files: two cannot both describe the run) cannot be used.
    """
    files = _side_files(raw_path)
    if not files:
        return None
    if len(files) > 1:
        return UnusableLineMarks(
            ", ".join(path.name for path in files),
            f"there are {len(files)} of them and nothing says which one "
            "describes this run",
        )
    path = files[0]
    try:
        # The script writes plain digits; a byte order mark an editor added
        # on saving is not part of the first number.
        text = path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError as exc:
        return UnusableLineMarks(path.name, f"it could not be read ({exc})")
    return parse_line_marks(text, path.name)


def _positioned(info: ScanInfoData, x_mm: float, y_mm: float) -> ScanInfoData:
    """``info`` at a stage position that is never the no-position sentinel.

    A raster can pass through (-1.0, -1.0) mm, which a scan record also
    uses to say it has no position. The pixel there is moved by the
    smallest step a float allows, far below the 0.01 um the grid rounds
    positions to, so it stays the pixel it is and stays positioned.
    """
    if x_mm == NO_POSITION and y_mm == NO_POSITION:
        x_mm = math.nextafter(x_mm, 0.0)
    return dataclasses.replace(info, laser_x_pos=x_mm, laser_y_pos=y_mm)


def place_scans(
    scan_map: Dict[Tuple[int, int], ScanInfoData], marks: LineMarks
) -> Union[
    Tuple[Dict[Tuple[int, int], ScanInfoData], Dict[str, Any]], UnusableLineMarks
]:
    """Give every scan the stage position the side file says it was taken at.

    Args:
        scan_map: ``(function, scan)`` to scan record, as the grid build
            collected it. Not modified.
        marks: The run's side file.

    Returns:
        A new scan map and a report of what was placed, or why the file
        does not fit these scans. In the new map a placed scan carries its
        pixel's stage position in mm and every other scan carries the
        no-position sentinel, so the grid build leaves it out as it leaves
        out any scan without a position.
    """
    functions = sorted({func for func, _scan in scan_map})
    if len(functions) != 1:
        return UnusableLineMarks(
            marks.file_name,
            f"the run holds {len(functions)} functions, and the file's scan "
            "numbers were only measured on runs that hold one",
        )
    func = functions[0]
    n_scans = max(scan for _func, scan in scan_map) + 1
    last_start = marks.first_scan(marks.n_lines - 1)
    if last_start >= n_scans:
        return UnusableLineMarks(
            marks.file_name,
            f"its last line starts at scan {last_start + 1} and the run "
            f"holds {n_scans} scans",
        )

    placed: Dict[Tuple[int, int], ScanInfoData] = {
        key: dataclasses.replace(info, laser_x_pos=NO_POSITION, laser_y_pos=NO_POSITION)
        for key, info in scan_map.items()
    }
    n_placed = 0
    for line in range(marks.n_lines):
        y_mm = marks.y_start_mm + line * marks.y_pixel_um / 1000.0
        start = marks.first_scan(line)
        for column in range(marks.pixels_per_line):
            info = scan_map.get((func, start + column))
            if info is None:
                # An acquisition stopped by hand ends inside its last line.
                break
            x_mm = marks.x_start_mm + column * marks.x_pixel_um / 1000.0
            placed[(func, start + column)] = _positioned(info, x_mm, y_mm)
            n_placed += 1

    # The measured runs end within one line of their last pixel. A run that
    # goes on for longer may have rastered lines the file does not list.
    trailing = n_scans - (last_start + marks.pixels_per_line)
    longest = max(
        later - earlier for earlier, later in zip(marks.marks, marks.marks[1:])
    )
    if trailing > longest:
        logger.warning(
            "The run holds %d scans after the last line that %s lists, more "
            "than the %d scans a line takes. If the stage went on to further "
            "lines, they are not in the image.",
            trailing,
            marks.file_name,
            longest,
        )

    report: Dict[str, Any] = {
        "source": SOURCE_NAME,
        "file": marks.file_name,
        "start_mm": [marks.x_start_mm, marks.y_start_mm],
        "unread_rows_3_4": list(marks.flags),
        "pixel_size_um": [marks.x_pixel_um, marks.y_pixel_um],
        "pixels_per_line": marks.pixels_per_line,
        "scans_to_first_pixel": marks.scans_to_first_pixel,
        "first_line_mark": marks.marks[0],
        "n_lines": marks.n_lines,
        "scans_placed": n_placed,
        "scans_not_placed": len(scan_map) - n_placed,
    }
    logger.info(
        "Every scan reports one stage position; placed %d of %d scans on "
        "%d lines of %d pixels from the stage script's line file %s.",
        n_placed,
        len(scan_map),
        marks.n_lines,
        marks.pixels_per_line,
        marks.file_name,
    )
    return placed, report

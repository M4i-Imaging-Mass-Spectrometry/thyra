"""Bruker reader implementation combining best features from all implementations.

This module provides a high-performance, memory-efficient reader for
Bruker TSF/TDF data formats with lazy loading, intelligent caching, and
comprehensive error handling.
"""

import logging
import math
import numbers
import os
import re
import sqlite3
import uuid
from contextlib import closing
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Generator,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
    cast,
)

import numpy as np
from numpy.typing import NDArray

# Set OpenMP thread limit before any SDK imports to control Bruker DLL
# threading
if "OMP_NUM_THREADS" not in os.environ:
    os.environ["OMP_NUM_THREADS"] = "4"
    logging.getLogger(__name__).info(
        "Set OMP_NUM_THREADS=4 to limit Bruker DLL threading"
    )
else:
    current_setting = os.environ.get("OMP_NUM_THREADS")
    logging.getLogger(__name__).info(
        f"Using existing OMP_NUM_THREADS={current_setting}"
    )

from ....core.base_extractor import MetadataExtractor
from ....core.drop_tally import DropTally
from ....core.mass_axis import MassAxisAccumulator
from ....core.mobility import (
    INVERSE_REDUCED_MOBILITY_ACCESSION,
    MOBILITY_KIND_NAMES,
    MobilityAxis,
)
from ....core.msms import (
    COLLISION_INDUCED_DISSOCIATION_ACCESSION,
    FragmentationSchedule,
    IsolationWindow,
    windows_overlap,
)
from ....core.positions import whole_number, whole_sql
from ....core.region_map import build_region_map
from ....core.registry import register_reader
from ....errors import ConversionRefused
from ....metadata.constants import SpectrumType
from ....metadata.extractors.bruker_extractor import (
    BrukerMetadataExtractor,
    analysis_database,
    imaging_area_bounds,
)
from ....utils.bruker_exceptions import DataError, FileFormatError, SDKError
from ..base_bruker_reader import BrukerBaseMSIReader
from ..folder_structure import BrukerFolderStructure, BrukerFormat, several_runs_message
from ..mis_parser import parse_mis_file
from ..vendor_db import open_read_only
from .sdk.dll_manager import DLLManager
from .sdk.sdk_functions import (
    DEFAULT_TDF_SPECTRUM,
    TDF_SPECTRUM_MODES,
    SDKFunctions,
    sum_scans_per_index,
)
from .tsf_blocks import TsfBlocks, UnsupportedTsf

logger = logging.getLogger(__name__)

#: The MaldiFrameInfo rows whose position and region number are whole
#: numbers: the frames the reader places. A frame whose position is text,
#: NULL or a REAL with a fraction is skipped and counted by the frame loop,
#: so the region map, the region boxes and the alignment positions leave it
#: out too, where ``int()`` used to cut it onto a neighbour (issue #527).
_WHOLE = " AND ".join(
    whole_sql(column) for column in ("XIndexPos", "YIndexPos", "RegionNumber")
)
_WHOLE_M = " AND ".join(
    whole_sql(f"m.{column}") for column in ("XIndexPos", "YIndexPos", "RegionNumber")
)

# Module-level dedupe for the "No calibration.sqlite" warning.  The
# reader is constructed multiple times per dataset open (preview +
# metadata + actual extraction); warning every time floods consumer
# session logs.  Keys are the resolved data_path strings; entries
# never get cleared (process lifetime is short enough).
_NO_CALIBRATION_WARNED: set = set()

#: Frames whose raster position is fetched by one query.
_POSITIONS_AT_ONCE = 1024

# The unit of 1/K0 as PSI-MS names it; the same strings the Bruker
# metadata extractor reports, so the store and the schema block agree.
_ONE_OVER_K0_UNIT_ACCESSION = "MS:1002814"
_ONE_OVER_K0_UNIT_NAME = "volt-second per square centimeter"

#: Constructor keywords retired with the timsTOF utils package they
#: configured (issue #301).  They are named in a refusal rather than left
#: to ``**kwargs``, which forwards them to ``BaseMSIReader.__init__`` --
#: which never reads kwargs, so a caller who still passes one would hear
#: nothing at all.  That silence is what D10's Python-API half refuses: a
#: keyword accepted and doing nothing is the shape of option being cleared
#: out, and D10 refuses even ``sparse_format="csc"``, the value that asked
#: for what it would have got anyway.
RETIRED_INIT_KEYWORDS = ("cache_coordinates", "memory_limit_gb", "batch_size")

#: Said after every type refusal on a parameter that moved into the slots
#: the three above vacated.  A keyword refusal cannot see an old
#: positional call -- ``BrukerReader(path, True, True, 4.0, 100)`` arrives
#: with an empty ``kwargs`` and three truthy values bound to the wrong
#: parameters -- so the types are what catch it.
_POSITIONAL_SHIFT_NOTE = (
    "cache_coordinates, memory_limit_gb and batch_size were removed from the "
    "positional slots that used to precede this parameter, so a positional "
    "call written against the old signature binds their values to the "
    "parameters that moved up. Delete those arguments, or pass by keyword."
)


def build_raw_mass_axis(
    spectra_iterator: Generator[
        Tuple[Tuple[int, int, int], NDArray[np.float64], NDArray[np.float64]],
        None,
        None,
    ],
    progress_callback: Optional[Callable[[int], None]] = None,
) -> Tuple[NDArray[np.float64], int]:
    """Build raw mass axis from spectra iterator.

    Raw Mass axis in case the user wants the full data. Not recommended for
    normal use.
    Future interpolation module will create optimized mass axis using
    min/max mass + bin width.

    Also counts total peaks for COO matrix pre-allocation.

    Args:
        spectra_iterator: Iterator yielding (coords, mzs, intensities) tuples
        progress_callback: Optional callback for progress updates

    Returns:
        Tuple of (numpy array of unique m/z values in ascending order, total_peaks)
    """
    from tqdm import tqdm

    # A ``set[float]`` is O(unique) in elements but roughly ten times that
    # in bytes: every value becomes a boxed CPython float (24 bytes, 32
    # with pymalloc's block rounding),
    # plus the set's own table, plus the pointer list ``sorted()`` builds,
    # plus the output array. The progress line reported the cost as
    # ``len(unique_mzs) * 8``, which is the output array alone. The shared
    # accumulator holds numpy arrays throughout (#294).
    #
    # It also fixes a latent defect: ``set`` dedupes NaN by identity and
    # ``sorted()`` on NaN is meaningless, so a frame carrying a NaN m/z
    # produced an UNSORTED axis with the NaNs duplicated. The converter
    # refuses a non-finite axis downstream, so it never shipped, but every
    # other reader returns ``np.unique``'s answer and now so does this one.
    #
    # No cap: ``max_mass_axis_length`` stays an imzML-only default.
    accumulator = MassAxisAccumulator()
    count = 0
    total_peaks = 0

    # Create progress bar
    pbar = tqdm(
        desc="Building raw mass axis and counting peaks",
        unit=" spectra",
        dynamic_ncols=True,
        bar_format="{l_bar}{bar}| {n_fmt} spectra [{elapsed}<{remaining}]",
    )

    try:
        for coords, mzs, intensities in spectra_iterator:
            if mzs.size > 0:
                accumulator.add(mzs)
                total_peaks += len(mzs)
            count += 1
            pbar.update(1)

            # Log progress periodically
            if count % 10000 == 0:
                pbar.set_postfix(
                    {
                        # A lower bound, not the exact count the set
                        # gave: values still in the scratch buffer are
                        # not folded yet, so this can sit up to a
                        # buffer behind and jump. Named so nobody reads
                        # it as exact.
                        "unique_mz>=": accumulator.n_unique,
                        "total_peaks": total_peaks,
                    }
                )

            if progress_callback and count % 100 == 0:
                progress_callback(count)
    finally:
        pbar.close()

    logger.info(f"Total peaks counted: {total_peaks:,}")
    if not accumulator.saw_any:
        # Unchanged: an empty source returns an empty axis and lets the
        # converter refuse it (base_spatialdata_converter), rather than
        # refusing here. test_build_raw_mass_axis_empty_input pins it.
        return (np.array([], dtype=np.float64), total_peaks)
    return (accumulator.finish(), total_peaks)


def _get_frame_coordinates(
    db_path: Path,
    frame_id: int,
    coordinate_offsets: Optional[Tuple[int, int, int]] = None,
) -> Optional[Tuple[int, int, int]]:
    """Get normalized coordinates for a specific frame directly from database.

    Args:
        db_path: Path to the SQLite database file
        frame_id: Frame ID to look up
        coordinate_offsets: Optional coordinate offsets for normalization
                           (x_offset, y_offset, z_offset)

    Returns:
        Tuple of normalized (x, y, z) coordinates (0-based), or None if not
        found
    """
    try:
        with closing(open_read_only(db_path)) as conn:
            cursor = conn.cursor()

            # Check if this is MALDI data
            try:
                result = _frame_position_row(cursor, frame_id)
                if result:
                    # A position or region number that is text, NULL or
                    # not a whole number places the frame nowhere: it is
                    # skipped and counted with the other frames without
                    # coordinates, where int() used to cut 100.9999999
                    # onto pixel 100 (#527). The same rule as _WHOLE, so
                    # the region map holds exactly these frames.
                    x, y = whole_number(result[0]), whole_number(result[1])
                    if x is None or y is None or whole_number(result[2]) is None:
                        return None
                    # Apply coordinate offsets if provided (Bruker-specific
                    # normalization)
                    if coordinate_offsets:
                        offset_x, offset_y, offset_z = coordinate_offsets
                        return (x - offset_x, y - offset_y, 0)
                    else:
                        return (x, y, 0)
            except sqlite3.OperationalError:
                # No MALDI table, use generated coordinates
                pass

            # For non-MALDI data, generate coordinates (simple sequential
            # mapping)
            return (frame_id - 1, 0, 0)

    except Exception as e:
        logger.warning(f"Error getting coordinates for frame {frame_id}: {e}")
        return None


def _frame_position_row(cursor: Any, frame_id: int) -> Optional[Tuple[Any, ...]]:
    """``(XIndexPos, YIndexPos, RegionNumber)`` of one frame, or ``None``.

    A ``MaldiFrameInfo`` without a ``RegionNumber`` column is read for its
    position alone, with region 0: falling through to the generated
    coordinates of a non-imaging file would place every frame wrongly.
    A missing table still raises, as it did, for the caller's fallback.
    """
    try:
        cursor.execute(
            "SELECT XIndexPos, YIndexPos, RegionNumber FROM MaldiFrameInfo "
            "WHERE Frame = ?",
            (frame_id,),
        )
    except sqlite3.OperationalError:
        cursor.execute(
            "SELECT XIndexPos, YIndexPos FROM MaldiFrameInfo WHERE Frame = ?",
            (frame_id,),
        )
        row = cursor.fetchone()
        return None if row is None else (row[0], row[1], 0)
    found: Optional[Tuple[Any, ...]] = cursor.fetchone()
    return found


def _frame_position_rows(
    cursor: Any, first: int, stop: int
) -> Dict[int, Tuple[Any, ...]]:
    """:func:`_frame_position_row` for the frames ``first`` to ``stop - 1``."""
    where = "FROM MaldiFrameInfo WHERE Frame >= ? AND Frame < ? ORDER BY rowid"
    try:
        cursor.execute(
            f"SELECT Frame, XIndexPos, YIndexPos, RegionNumber {where}",  # nosec B608
            (first, stop),
        )
    except sqlite3.OperationalError:
        cursor.execute(
            f"SELECT Frame, XIndexPos, YIndexPos, 0 {where}",  # nosec B608
            (first, stop),
        )
    rows: Dict[int, Tuple[Any, ...]] = {}
    for frame, *position in cursor.fetchall():
        # The first row of a frame, as a query for that frame alone gives.
        rows.setdefault(frame, tuple(position))
    return rows


def _optional_float(value: Any) -> Optional[float]:
    """A nullable numeric column as a float, keeping NULL as ``None``."""
    return None if value is None else float(value)


def _usable_window_row(row: Tuple[Any, ...]) -> bool:
    """Whether a schedule row's target, width and collision energy can be stored.

    ``row`` starts ``(target, width, energy, ...)`` in every one of the
    three tables. The target must be a finite m/z above 0 (a NULL target
    is none); a width, when the row has one, finite and not negative; an
    energy finite, of either sign, as the schema allows; a scan range,
    when the row has one, ascending from 0 or above. A damaged row
    stored as read became a ``precursor_mz`` of ``inf`` that ``thyra
    validate`` refuses, a negative precursor, or an ``Infinity`` in the
    metadata (issue #498).
    """
    target, width, energy = row[0], row[1], row[2]
    try:
        if not (math.isfinite(float(target)) and float(target) > 0):
            return False
        if width is not None and not (
            math.isfinite(float(width)) and float(width) >= 0
        ):
            return False
        if energy is not None and not math.isfinite(float(energy)):
            return False
        if len(row) > 5:
            return _scan_range(row) is not None or row[3] is None or row[4] is None
        return True
    except (TypeError, ValueError, OverflowError):
        return False


def _scan_range(row: Tuple[Any, ...]) -> Optional[Tuple[int, int]]:
    """A PASEF or DIA row's ``[begin, end)``, when it is a usable range.

    Those rows go on ``(..., begin, end, count)``; a range ascends from 0,
    since a negative begin would slice the frame's scans from the end.
    """
    if len(row) <= 5 or row[3] is None or row[4] is None:
        return None
    try:
        begin, end = float(row[3]), float(row[4])
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(begin) and math.isfinite(end)):
        return None
    if not 0 <= int(begin) < int(end):
        return None
    return int(begin), int(end)


def _optional_int(value: Any) -> Optional[int]:
    """A nullable integer column, keeping NULL as ``None``."""
    return None if value is None else int(value)


def acquisition_frame_ids(db_path: Optional[Path]) -> Optional[set]:
    """Every ``Frames.Id`` of an analysis database, or ``None`` if unreadable."""
    if db_path is None:
        return None
    try:
        with closing(open_read_only(db_path)) as conn:
            return {int(row[0]) for row in conn.execute("SELECT Id FROM Frames")}
    except (sqlite3.Error, OSError, TypeError, ValueError, OverflowError) as e:
        logger.debug(f"Could not read the frame ids of {db_path}: {e}")
        return None


def _state_maps_frames(
    cursor: sqlite3.Cursor, state_id: int, frame_ids: set, file_type: str
) -> Optional[bool]:
    """Whether a state's frame mappings name exactly ``frame_ids``.

    ``None`` when a mapping table cannot be read, so it cannot be told.
    """
    queries = [
        "SELECT FrameId FROM FrameMzCalibrationMapping WHERE CalibrationState = ?"
    ]
    if file_type == "tdf":
        queries.append(
            "SELECT FrameId FROM TimsCalibrationMapping WHERE CalibrationState = ?"
        )
    for query in queries:
        try:
            mapped = {int(row[0]) for row in cursor.execute(query, (state_id,))}
        except (sqlite3.Error, TypeError, ValueError, OverflowError):
            return None
        if mapped != frame_ids:
            return False
    return True


def applied_calibration_state_id(
    cursor: sqlite3.Cursor,
    state_ids: List[int],
    frame_ids: Optional[set],
    file_type: str,
) -> Optional[int]:
    """The state Bruker's library applies with ``use_recalibrated_state``.

    The newest state whose frame mappings name exactly the acquisition's
    frames. Measured with the bundled library on a copy of
    ``synthetic_tims.d`` (2026-10-19): a newest state that maps one frame
    too few, or one frame that is not in the acquisition, is skipped and
    the state before it applied; when no state qualifies,
    ``has_recalibrated_state`` answers 0 and the m/z are the analysis
    database's, so this is ``None``. A TDF state needs both
    ``FrameMzCalibrationMapping`` and ``TimsCalibrationMapping`` to
    match; a TSF one only the first, as a TSF's ``TimsCalibrationMapping``
    is empty.

    When this cannot be checked (``frame_ids`` is ``None``, or a mapping
    table cannot be read), the newest state is taken.

    Args:
        cursor: A cursor on ``calibration.sqlite``.
        state_ids: Every ``CalibrationState.Id``, oldest first; not empty.
        frame_ids: The acquisition's ``Frames.Id``
            (:func:`acquisition_frame_ids`).
        file_type: ``"tsf"`` or ``"tdf"``.

    Returns:
        The applied state's id, or ``None`` when the library applies none.
    """
    if frame_ids is None:
        return state_ids[-1]
    for state_id in reversed(state_ids):
        maps = _state_maps_frames(cursor, state_id, frame_ids, file_type)
        if maps is None:
            return state_ids[-1]
        if maps:
            return state_id
    return None


#: How closely a recalibrated row must follow the pressure formula. On six
#: real runs (66,183 frames) the largest difference was 2.3e-7; the smallest
#: compensation any of their frames got was 1.1e-3.
_PRESSURE_FORMULA_TOLERANCE = 1e-6

#: The ``TimsCalibration`` coefficients the compensation scales. The others
#: were unchanged on every frame measured.
_PRESSURE_SCALED_COEFFICIENTS = ("C6", "C7")

#: The largest correction taken for real, as a fraction of 1/K0. The largest
#: on eight real runs was 0.031; a gauge that read 0 would ask for 1.4.
_MAX_PRESSURE_CORRECTION = 0.1

#: The ``CalibrationInfo`` keys the compensation needs. "Mobilitiy" is the
#: vendor's spelling, on every file read.
_REFERENCE_PRESSURE_KEY = "MobilitiyReferencePressure"
_PRESSURE_FACTOR_KEY = "MobilitiyPressureCompensationFactor"


def rows_follow_pressure(
    stored: NDArray[np.float64],
    applied: NDArray[np.float64],
    divisors: NDArray[np.float64],
    scaled: NDArray[np.bool_],
) -> bool:
    """Whether a recalibrated state's TIMS rows are corrected for pressure.

    A ``calibration.sqlite`` state written by the acquisition software gives
    every distinct frame pressure a ``TimsCalibration`` row of its own: the
    analysis database's row with ``C6`` and ``C7`` divided by
    ``1 + factor / 100 * (reference - pressure)``. Read back through the
    bundled library, those rows give the 1/K0 of its per-frame pressure
    compensation.

    Args:
        stored: The analysis database's coefficients, one row per frame.
        applied: The state's coefficients, one row per frame.
        divisors: Each frame's divisor; NaN where the file does not state
            what it needs.
        scaled: Which coefficient columns the compensation scales.

    Returns:
        True when every row follows the formula and the formula moves at
        least one of them.
    """
    if not len(stored) or not np.isfinite(divisors).all():
        return False
    expected = np.where(scaled, stored / divisors[:, np.newaxis], stored)

    def _same(rows: NDArray[np.float64]) -> bool:
        same = np.allclose(
            rows,
            expected,
            rtol=_PRESSURE_FORMULA_TOLERANCE,
            atol=0.0,
            equal_nan=True,
        )
        return bool(same)

    return _same(applied) and not _same(stored)


def read_pressure_divisors(conn: sqlite3.Connection) -> NDArray[np.float64]:
    """Each frame's pressure divisor, in ``Frames.Id`` order.

    ``1 + factor / 100 * (reference - pressure)``: the library multiplies a
    frame's 1/K0 by it. NaN for a frame with no pressure, or whose polarity
    has no reference or factor.
    """
    info: Dict[Tuple[str, str], float] = {
        (str(polarity), str(name)): float(value)
        for polarity, name, value in conn.execute(
            "SELECT KeyPolarity, KeyName, Value FROM CalibrationInfo "
            "WHERE KeyName IN (?, ?)",
            (_REFERENCE_PRESSURE_KEY, _PRESSURE_FACTOR_KEY),
        )
    }
    nan = float("nan")
    return np.array(
        [
            1.0
            + info.get((str(polarity), _PRESSURE_FACTOR_KEY), nan)
            / 100.0
            * (
                info.get((str(polarity), _REFERENCE_PRESSURE_KEY), nan)
                - (nan if pressure is None else float(pressure))
            )
            for polarity, pressure in conn.execute(
                "SELECT Polarity, Pressure FROM Frames ORDER BY Id"
            )
        ],
        dtype=np.float64,
    )


def pressure_record_flaw(divisors: Optional[NDArray[np.float64]]) -> Optional[str]:
    """Why the library cannot be asked for its per-frame correction, if so.

    Measured with the bundled library on edited copies of a small file: a
    missing reference, factor or ``CalibrationInfo`` table makes it fail to
    open the file or crash; a frame with no pressure is left uncorrected
    between corrected ones; a pressure of 0 moved that frame's 1/K0 by a
    factor of 2.4. So every frame must have its divisor, and none may move
    1/K0 by more than :data:`_MAX_PRESSURE_CORRECTION`.

    Args:
        divisors: Each frame's divisor (:func:`read_pressure_divisors`), or
            ``None`` when the file could not give any.

    Returns:
        The flaw in words, or ``None`` for a sound record.
    """
    if divisors is None:
        return "the file has no usable record of the tunnel pressure"
    unknown = int(np.count_nonzero(~np.isfinite(divisors)))
    if unknown:
        return (
            f"{unknown} of {len(divisors)} frames have no tunnel pressure, "
            "or no reference to correct it with"
        )
    largest = float(np.abs(divisors - 1.0).max()) if len(divisors) else 0.0
    if largest > _MAX_PRESSURE_CORRECTION:
        return (
            f"a recorded tunnel pressure would move 1/K0 by {largest:.0%}, "
            "which no real correction does"
        )
    return None


def pressure_correction_is_sound(divisors: Optional[NDArray[np.float64]]) -> bool:
    """Whether to ask the library for its per-frame correction.

    True for a record without a flaw (:func:`pressure_record_flaw`) that
    moves at least one frame.
    """
    if divisors is None or pressure_record_flaw(divisors) is not None:
        return False
    return bool(np.any(divisors != 1.0))


def read_calibration_states(
    data_path: Path, use_recalibrated_state: bool = True
) -> List[Dict[str, Any]]:
    """Every calibration state of a Bruker ``.d``, oldest first.

    Each state says whether Bruker's library applies it. Opened with
    ``use_recalibrated_state`` (the default), the library applies the
    newest state that maps exactly the acquisition's frames
    (:func:`applied_calibration_state_id`, the rule
    :meth:`BrukerReader._applied_state` follows), which may be an older
    one or none; opened without it, the library applies none of them.
    ``len(states) - 1`` is how many times the acquisition has been
    recalibrated since.

    This is a plain file read rather than a method, because the CLI
    displays it before any reader exists; constructing a
    :class:`BrukerReader` to answer it would load the vendor DLL and
    open the SDK just to print three lines.

    Args:
        data_path: The ``.d`` directory.
        use_recalibrated_state: Whether the conversion asks the library
            for a recalibrated state at all.

    Returns:
        One dict per state with ``id``, ``datetime``, ``source`` and
        ``applied``; at most one state is applied. Empty when the file is
        absent or unreadable -- a missing calibration is not an error
        here, it is simply nothing to show.
    """
    cal_file = data_path / "calibration.sqlite"
    if not cal_file.exists():
        return []

    try:
        with closing(open_read_only(cal_file)) as conn:
            # The reader's own columns, ``Key`` included: a file the reader
            # cannot read names no state in the store, so it lists none here.
            rows = conn.execute(
                "SELECT Id, Key, DateTime, Source FROM CalibrationState ORDER BY Id"
            ).fetchall()
            # Inside the guard: a NULL or non-integer ``Id`` would otherwise
            # escape as a TypeError through the click callback, where the
            # code this replaced returned an empty list and the CLI carried
            # on. A calibration listing is informational; it must not be the
            # thing that ends a run.
            state_ids = [int(row[0]) for row in rows]
            applied_id = None
            if use_recalibrated_state and state_ids:
                found = analysis_database(data_path)
                file_type, db_path = found if found else ("tdf", None)
                applied_id = applied_calibration_state_id(
                    conn.cursor(),
                    state_ids,
                    acquisition_frame_ids(db_path),
                    file_type,
                )
        return [
            {
                "id": state_id,
                "datetime": datetime_str or "Unknown",
                "source": source or "Unknown",
                "applied": state_id == applied_id,
            }
            for state_id, (_, _, datetime_str, source) in zip(state_ids, rows)
        ]
    except (sqlite3.Error, TypeError, ValueError, OverflowError) as e:
        logger.debug(f"Could not read calibration states from {cal_file}: {e}")
        return []


#: The keys of ``_read_calibration_metadata`` that describe the applied state.
_APPLIED_STATE_KEYS = (
    "calibration_id",
    "calibration_uuid",
    "calibration_datetime",
    "calibration_source",
    "calibration_software_version",
)


#: The first 16 bytes of every sqlite database file.
_SQLITE_MAGIC = b"SQLite format 3\x00"


def is_wal_database(path: Path) -> bool:
    """Whether a sqlite file is in WAL mode, read from its header bytes alone.

    Bytes 18 and 19 of the 100-byte header are the file format's write
    and read versions: 2 in WAL mode, 1 in rollback mode. Read with a
    plain ``open``, so nothing is written beside the file, which even a
    read-only sqlite connection to a WAL database does. A file that is
    shorter than the header, is not sqlite, or cannot be read is not WAL.
    """
    try:
        with open(path, "rb") as handle:
            header = handle.read(100)
    except OSError:
        return False
    if len(header) < 100 or not header.startswith(_SQLITE_MAGIC):
        return False
    return header[18] == 2 or header[19] == 2


def folder_is_writable(folder: Path) -> bool:
    """Whether a file can be created in ``folder``: an empty folder is made and removed.

    Asked of the folder itself rather than of its permission bits
    (``os.access``), which a network share or a Windows access list can
    answer wrongly. One ``mkdir`` under a random name, not
    ``tempfile.mkdtemp``: on Windows that retries a permission error for
    as long as ``os.access`` calls the folder writable, which in a folder
    denied by an access list is forever.
    """
    probe = folder / f".thyra-write-check-{uuid.uuid4().hex}"
    try:
        probe.mkdir()
    except OSError:
        return False
    try:
        probe.rmdir()
    except OSError:
        logger.warning(
            "Could not remove the empty folder %s that checked the source "
            "could be written; it can be deleted",
            probe,
        )
    return True


def _get_frame_count(db_path: Path) -> int:
    """Get total frame count directly from database.

    A database that cannot be read is refused rather than reported as
    zero frames. Zero is a real answer -- it is what an empty
    acquisition has -- and returning it for an unreadable file made the
    two indistinguishable: the caller got the empty-conversion refusal,
    which blames the user's data, for a file that was merely open in
    DataAnalysis. The count is also cached by ``BrukerReader``, so a
    zero read under a transient lock was never retried.

    Args:
        db_path: Path to the SQLite database file

    Returns:
        Total number of frames

    Raises:
        ConversionRefused: When the database cannot be read.
    """
    try:
        with closing(open_read_only(db_path)) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM Frames")
            return int(cursor.fetchone()[0])
    except sqlite3.Error as e:
        raise ConversionRefused(
            f"Cannot read the frame table of {db_path}: {e}. The file may be "
            "open in another program (DataAnalysis holds it exclusively), or "
            "it may be truncated."
        ) from e


class TdfFrameScans:
    """One TDF frame's raw scan read, with every view of it derived on demand.

    The :class:`~thyra.core.frames.FrameScans` record of the Bruker
    reader: one ``tims_read_scans_v2`` over the full ramp at construction,
    ``tims_index_to_mz`` on the frame's unique indices the first time any
    view needs m/z, and the three views computed by the very helpers the
    reader's iterators use, so a converter fed from records sees what its
    own pass would have read.
    """

    __slots__ = (
        "coords",
        "frame_id",
        "indices",
        "intensities",
        "scans",
        "unique_indices",
        "inverse",
        "_reader",
        "_unique_mz",
        "_index_sums",
    )

    def __init__(
        self, reader: "BrukerReader", frame_id: int, coords: Tuple[int, int, int]
    ) -> None:
        """Read the frame's scans once; every view is derived from them."""
        self.coords = coords
        self.frame_id = int(frame_id)
        self._reader = reader
        sdk, handle = reader._library()
        self.indices, self.intensities, self.scans = sdk.read_tdf_scans(
            handle,
            frame_id,
            0,
            reader._frame_num_scans(frame_id),
            reader._num_peaks_cache.get(frame_id),
        )
        if self.indices.size:
            unique_indices, inverse = np.unique(self.indices, return_inverse=True)
            self.unique_indices = unique_indices
            self.inverse = np.asarray(inverse).ravel()
        else:
            self.unique_indices = np.zeros(0, dtype=self.indices.dtype)
            self.inverse = np.zeros(0, dtype=np.int64)
        self._unique_mz: Optional[NDArray[np.float64]] = None
        self._index_sums: Optional[NDArray[np.float64]] = None

    @property
    def acquisition_order(self) -> int:
        """The frame's ``Frames.Id``, as the reader's ordered iterator gives it."""
        return self.frame_id

    @property
    def unique_mz(self) -> NDArray[np.float64]:
        """m/z of each unique digitizer index, ascending; converted once."""
        if self._unique_mz is None:
            sdk, handle = self._reader._library()
            self._unique_mz = sdk.index_to_mz(
                handle,
                self.frame_id,
                self.unique_indices.astype(np.float64),
            )
        return self._unique_mz

    @property
    def index_sums(self) -> NDArray[np.float64]:
        """Each unique digitizer index's intensity summed over the whole ramp.

        The scan-summed spectrum, and the one quantity the intensity
        threshold tests in every table (D34); summed once.
        """
        if self._index_sums is None:
            self._index_sums = sum_scans_per_index(
                self.inverse, self.intensities, self.unique_indices.size
            )
        return self._index_sums

    def spectrum(
        self,
    ) -> Optional[Tuple[NDArray[np.float64], NDArray[np.float64]]]:
        """The summed spectrum as :meth:`BrukerReader.iter_spectra` yields it."""
        reader = self._reader
        try:
            if reader.tdf_spectrum == "vendor_centroid":
                # Bruker's own picker over the same ramp: a second library
                # call, which is the price of that mode; the raw read still
                # serves every other view.
                mzs, intensities = reader._read_frame_spectrum(self.frame_id)
            else:
                if self.indices.size == 0:
                    return None
                mzs = self.unique_mz
                intensities = self.index_sums
            mzs, intensities = reader._apply_intensity_filter(mzs, intensities)
        except Exception as e:
            logger.warning(f"Error reading spectrum for frame {self.frame_id}: {e}")
            return None
        if mzs.size > 0 and intensities.size > 0:
            return mzs, intensities
        return None

    def mobility_points(
        self,
    ) -> Optional[Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]]:
        """The point cloud as :meth:`BrukerReader.iter_mobility_spectra` yields it."""
        reader = self._reader
        try:
            values, n_axis = reader._mobility_values()
            return reader._mobility_points_from(self, values, n_axis)
        except Exception as e:
            logger.warning(
                f"Error reading mobility scans for frame {self.frame_id}: {e}"
            )
            return None

    def mobility_points_indexed(
        self,
    ) -> Optional[
        Tuple[
            NDArray[np.float64],
            NDArray[np.int64],
            NDArray[np.float64],
            NDArray[np.float64],
        ]
    ]:
        """The point cloud with the m/z left factored (:class:`~thyra.core.frames.FrameScans`).

        ``unique_mz[inverse]`` is :meth:`mobility_points`' ``mzs``: the
        frame is read as digitizer indices, and this hands over the
        conversion of the unique ones together with the map back to the
        points, which is what the reader has anyway.
        """
        reader = self._reader
        try:
            values, n_axis = reader._mobility_values()
            return reader._indexed_mobility_points_from(self, values, n_axis)
        except Exception as e:
            logger.warning(
                f"Error reading mobility scans for frame {self.frame_id}: {e}"
            )
            return None

    def precursor_spectra(
        self,
    ) -> List[Tuple[int, NDArray[np.float64], NDArray[np.float64]]]:
        """The fragment spectra as :meth:`BrukerReader.iter_precursor_spectra` yields them."""
        context = self._reader._precursor_context()
        if context is None:
            return []
        scan_map, n_windows = context
        return self._reader._precursor_spectra_from(self, scan_map, n_windows)


def _refuse_retired_keywords(passed: Dict[str, Any]) -> None:
    """Answer the keywords that went with the timsTOF utils package.

    All of the ones that were passed are named in one message. Refusing
    them one at a time would make a caller with an old three-keyword call
    run the conversion three times to learn it needs three edits.
    """
    retired = [name for name in RETIRED_INIT_KEYWORDS if name in passed]
    if not retired:
        return

    if len(retired) == 1:
        named, verb, noun, pronoun = retired[0], "was", "the argument", "it"
    else:
        named = f"{', '.join(retired[:-1])} and {retired[-1]}"
        verb, noun, pronoun = "were", "the arguments", "they"

    raise ConversionRefused(
        f"{named} {verb} removed: coordinates are read straight from the .d "
        "database and spectra one frame at a time, so there is nothing left "
        f"to cache, to cap or to batch. Delete {noun}; there is no "
        f"replacement keyword, because what {pronoun} configured was deleted "
        "as dead code."
    )


def _refuse_shifted_positional_types(
    progress_callback: object, region: object, metadata_only: object
) -> None:
    """Answer a value that none of these three parameters ever accepted.

    These are the parameters that moved up when the retired three were
    removed, and a positional call written against the old signature lands
    a bool, a float and an int in exactly this window. ``progress_callback``
    is the one that has to catch it: positional arguments are contiguous,
    so no old call could reach ``memory_limit_gb``'s slot or
    ``batch_size``'s without also filling ``cache_coordinates``', which is
    this one, and a bool is not callable. The other two are the same rule
    applied to the rest of the window, and each is independently right --
    a float region resolves to the string ``"4.0"`` and fails much later
    in ``--region`` vocabulary an API caller never used, and
    ``metadata_only=100`` builds a reader whose ``iter_spectra`` raises
    SDKError about a handle that is None.

    The arguments are typed ``object`` so that mypy, which is told these
    parameters are already a callable, an int-or-str and a bool, does not
    call the checks unreachable.
    """
    if progress_callback is not None and not callable(progress_callback):
        raise ConversionRefused(
            "progress_callback takes a callable or None, got "
            f"{type(progress_callback).__name__}. {_POSITIONAL_SHIFT_NOTE}"
        )
    # Any integer type counts, not only ``int``: a region number read back
    # from ``obs["region_number"]`` is a numpy integer (issue #496).
    if region is not None and (
        isinstance(region, bool) or not isinstance(region, (numbers.Integral, str))
    ):
        raise ConversionRefused(
            "region takes a DB RegionNumber int, a .mis Area Name string or "
            f"None, got {type(region).__name__}. {_POSITIONAL_SHIFT_NOTE}"
        )
    if not isinstance(metadata_only, bool):
        raise ConversionRefused(
            "metadata_only takes True or False, got "
            f"{type(metadata_only).__name__}. {_POSITIONAL_SHIFT_NOTE}"
        )


def _plain_region(region: object) -> Optional[Union[int, str]]:
    """The checked ``region`` request, a numpy integer made a plain int.

    Every later test of the request is ``isinstance(..., int)``, and
    sqlite binds only plain ints. A numpy integer left as it was went
    down the Area Name path as a string, where ``"1"`` could match an
    Area named "1" (issue #496). Typed ``object`` for the reason given in
    :func:`_refuse_shifted_positional_types`.
    """
    if isinstance(region, numbers.Integral):
        return int(region)
    return cast(Optional[Union[int, str]], region)


@register_reader("bruker")
class BrukerReader(BrukerBaseMSIReader):
    """Bruker reader for TSF/TDF data formats.

    Features:
    - Sequential spectrum iteration
    - Direct database coordinate access
    - Robust SDK integration with fallback mechanisms
    - Comprehensive error handling and recovery
    - Compatible with spatialdata_converter.py interface
    """

    selects_regions = True

    #: The last run of positions fetched: first frame, end, rows by frame.
    _position_run: Tuple[int, int, Dict[int, Tuple[Any, ...]]] = (0, 0, {})

    def __init__(
        self,
        data_path: Path,
        use_recalibrated_state: bool = True,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        region: Optional[Union[int, str]] = None,
        metadata_only: bool = False,
        tdf_spectrum: str = DEFAULT_TDF_SPECTRUM,
        **kwargs,
    ):
        """Initialize the Bruker reader.

        Args:
            data_path: Path to Bruker .d directory, or parent folder containing it.
                If a parent folder is provided, the reader will automatically find
                the .d folder within it.
            use_recalibrated_state: Passed to Bruker's library, which turns
                every index into m/z itself. True (default): it applies the
                newest state in ``calibration.sqlite``, when there is one.
                False: it applies the calibration in the analysis database
                and none of the states. On a TDF, True also corrects 1/K0
                for each frame's tunnel pressure when no state does, and
                False leaves it uncorrected.
            progress_callback: Optional callback for progress updates
            region: Region selector for multi-region datasets.
                None (default): convert all regions (no filtering).
                int: select that DB RegionNumber (0-indexed). Any integer
                type but bool, so a value read from
                ``obs["region_number"]`` works.
                str: select by FlexImaging .mis Area Name (e.g. "03"); falls back
                to integer parse if the string doesn't match any area name.
            metadata_only: If True, skip the Bruker SDK DLL load and the
                NumPeaks preload pass.  All metadata reads (essential +
                comprehensive) come from the sqlite database alone and
                work without the vendor SDK.  Spectrum iteration is NOT
                possible in this mode -- attempting to call iter_spectra
                will raise SDKError because the SDK handle is None.
                Used by ``thyra.preview_msi`` so the Import Wizard's
                step 2 doesn't need the Bruker SDK to be installed.
            tdf_spectrum: How a TDF (TIMS engaged) frame's mobility scans
                are collapsed into the one spectrum yielded per pixel.
                ``"scan_sum"`` (default) sums every scan per digitizer
                index and keeps all of the ion current, which is also
                Bruker's own per-frame total; ``"vendor_centroid"`` is
                Bruker's frame-level centroid extraction over the full
                ramp, the same peak picker behind the TSF line spectrum.
                Ignored for TSF. See
                :mod:`thyra.readers.bruker.timstof.sdk.sdk_functions`.
            **kwargs: Additional arguments, forwarded to
                :class:`~thyra.core.base_reader.BaseMSIReader` (which reads
                ``intensity_threshold`` and ignores the rest).  Three names
                are the exception and are refused rather than forwarded:
                ``cache_coordinates``, ``memory_limit_gb`` and
                ``batch_size`` configured the timsTOF utils package, which
                was deleted as dead code (issue #301), so they have no
                replacement and the call should drop them.  Note that they
                also vacated the three positional slots now held by
                ``progress_callback``, ``region`` and ``metadata_only``: a
                positional call written against the old signature is
                refused on the type of what lands there.

        Raises:
            ConversionRefused: If ``cache_coordinates``, ``memory_limit_gb``
                or ``batch_size`` is passed; if ``progress_callback``,
                ``region`` or ``metadata_only`` is given a value its
                declared type does not allow; or if ``tdf_spectrum`` is not
                one of the supported modes.
        """
        _refuse_retired_keywords(kwargs)
        _refuse_shifted_positional_types(progress_callback, region, metadata_only)

        super().__init__(data_path, **kwargs)
        self.use_recalibrated_state = use_recalibrated_state
        self.progress_callback = progress_callback
        self._requested_region = _plain_region(region)
        self._metadata_only = bool(metadata_only)
        if tdf_spectrum not in TDF_SPECTRUM_MODES:
            raise ConversionRefused(
                f"tdf_spectrum must be one of {TDF_SPECTRUM_MODES}, "
                f"got {tdf_spectrum!r}"
            )
        self.tdf_spectrum = tdf_spectrum

        # Validate and setup paths
        self._validate_data_path()
        self._detect_file_type()
        if not self._metadata_only:
            # Ahead of the SDK load and everything after it: an
            # acquisition with no raster is not going to be converted
            # whatever any of that finds.
            self._refuse_an_acquisition_with_no_raster()

        # Read calibration metadata
        self._calibration_metadata = self._read_calibration_metadata()

        # Whether the library corrects 1/K0 for the tunnel pressure. Without
        # the library this is what a conversion would ask it for.
        self._pressure_corrected = self._pressure_is_correctable()

        # Initialize SDK + connections.  In metadata-only mode we
        # skip the SDK (no DLL load, no open_file) since all metadata
        # reads come from the sqlite database.  A TSF that Thyra can read
        # by itself needs no SDK either (D99).
        self.dll_manager = None
        self.sdk = None
        self.handle = None
        self._why_library: Optional[str] = None
        self._tsf: Optional[TsfBlocks] = self._open_tsf_blocks()
        if self._tsf is not None:
            logger.info("Reading the TSF file directly, without Bruker's library")
        elif not self._metadata_only:
            # Ahead of the library opening the .d (issue #518).
            self._refuse_a_folder_the_library_cannot_write()
            self._initialize_sdk()
            self._confirm_applied_calibration()
        else:
            logger.debug(
                "BrukerReader: metadata_only=True, skipping SDK initialization"
            )
        self._initialize_database()

        # Optical alignment data (parsed from .mis file + database).
        # Loaded BEFORE _select_region so Area-Name -> RegionNumber resolution
        # and startup logging have access to the area list.
        self._mis_metadata: Dict[str, Any] = self._parse_mis_alignment()

        # Region detection and selection (must be after database init)
        self._region_info: List[Tuple[int, int]] = self._detect_regions()
        # Before the selection: a lone region's Area Name comes from the
        # spot names these positions carry (_single_region_area), and a
        # request naming it is answered from there.
        self._positions: List[Dict[str, Any]] = self._build_positions_from_db()
        self._selected_region: Optional[int]
        self._region_frame_ids: Optional[set]
        self._selected_region, self._region_frame_ids = self._select_region()
        self._header: Dict[str, Any] = self._build_header_alignment()

        # Cached properties (lazy loaded)
        self._common_mass_axis: Optional[np.ndarray] = None
        self._frame_count: Optional[int] = None
        self._coordinate_offsets: Optional[Tuple[int, int, int]] = None
        self._mobility_axis: Optional[MobilityAxis] = None
        # frame id -> (state id, TimsCalibration Id), and whether the frames
        # take more than one row; both read on first use.
        self._tims_calibration_map: Optional[Dict[int, Tuple[Optional[int], int]]] = (
            None
        )
        self._per_frame_mobility: Optional[bool] = None
        self._mobility_value_range: Optional[Tuple[float, float]] = None
        if not self._metadata_only:
            self._warn_of_uncorrected_mobility()
        self._fragmentation: Optional[FragmentationSchedule] = None
        self._fragmentation_read: bool = False
        #: Scan ranges of schedule rows the screen left out (#498); any
        #: makes the precursor split refuse, as its ions belong to no window.
        self._screened_scans: List[Tuple[int, int]] = []
        self._mobility_scan_overflow_warned: bool = False
        self._mixed_ms_levels_checked: bool = False
        # (scan -> window map, window count) for the frame records' precursor
        # view; built once per reader, like iter_precursor_spectra's own.
        self._precursor_scan_map_cache: Optional[Tuple[NDArray[np.int64], int]] = None
        self._closed: bool = False  # Track if resources have been closed

        # Preload the per-frame NumPeaks (buffer sizing) and, for TDF, the
        # NumScans every read needs.  Skipped in metadata-only mode because
        # both are only consulted during spectrum iteration, which
        # metadata-only mode forbids.
        self._num_scans_cache: Dict[int, int] = {}
        if not self._metadata_only:
            self._num_peaks_cache: Dict[int, int] = self._preload_frame_num_peaks()
        else:
            self._num_peaks_cache = {}

        cache_status = (
            "metadata-only (SDK + NumPeaks skipped)"
            if self._metadata_only
            else (
                f"with {len(self._num_peaks_cache)} NumPeaks cached"
                if self._num_peaks_cache
                else "with fallback spectrum reading"
            )
        )
        logger.info(
            f"Initialized BrukerReader for {self.file_type.upper()} data at "
            f"{data_path} ({cache_status})"
        )

    def _validate_data_path(self) -> None:
        """Validate the data path and find .d directory if needed.

        If the path is not a .d directory, uses BrukerFolderStructure to
        find a .d folder within the given path. This allows users to pass
        a parent directory containing the .d folder; a parent holding
        several runs is refused, naming them (issue #525).
        """
        if not self.data_path.exists():
            raise FileFormatError(f"Data path does not exist: {self.data_path}")

        if not self.data_path.is_dir():
            raise FileFormatError(f"Data path must be a directory: {self.data_path}")

        # If already a .d directory, use it directly
        if self.data_path.suffix.lower() == ".d":
            return

        # A folder holding several runs is refused by name, never read as
        # its first run in name order (issue #525). A refusal, not a
        # FileFormatError: nothing is wrong with the files.
        runs = BrukerFolderStructure.runs_in(self.data_path)
        if len(runs) > 1:
            raise ConversionRefused(several_runs_message(self.data_path, runs))

        # Otherwise, use BrukerFolderStructure to find the .d folder
        try:
            folder = BrukerFolderStructure(self.data_path)
            info = folder.analyze()

            if info.format != BrukerFormat.TIMSTOF:
                raise FileFormatError(
                    f"Path does not contain timsTOF data: {self.data_path}. "
                    f"Detected format: {info.format.value}"
                )

            # Update data_path to point to the actual .d folder
            self.data_path = info.data_path
            logger.info(f"Found .d folder at: {self.data_path}")

        except ValueError as e:
            raise FileFormatError(str(e)) from e
        except Exception as e:
            raise FileFormatError(
                f"Could not find .d folder in {self.data_path}: {e}"
            ) from e

    def _detect_file_type(self) -> None:
        """Detect whether this is TSF or TDF data (:func:`analysis_database`)."""
        found = analysis_database(self.data_path)
        if found is None:
            raise FileFormatError(
                f"No analysis.tsf or analysis.tdf found in {self.data_path}"
            )
        self.file_type, self.db_path = found
        logger.debug(f"Detected file type: {self.file_type.upper()}")

    def _read_calibration_metadata(self) -> Optional[Dict]:
        """Read calibration metadata from calibration.sqlite.

        Returns:
            Dictionary containing calibration metadata, or None if unavailable.
            The first five keys describe the state Bruker's library applies,
            and are all None when it applies none
            (``use_recalibrated_state=False``, or no state maps this
            acquisition's frames; see :meth:`_applied_state`):
            - calibration_id: ``Id`` of the applied state
            - calibration_uuid: its unique ``Key``
            - calibration_datetime: when it was made
            - calibration_source: the software that made it
            - calibration_software_version: that software's version, None
              when ``CalibrationInfo`` does not record it
            The rest describe the file, whichever state was applied:
            - num_calibration_versions: Total number of calibration states
            - recalibrated: Whether a state was added after the first
            - original_calibration_datetime: The first state's datetime (if recalibrated)
            - calibration_file_size: Size of calibration.sqlite in bytes
            - latest_calibration_id, latest_calibration_uuid,
              latest_calibration_datetime, latest_calibration_source,
              latest_calibration_software_version: the newest state, present
              only when it is not the applied one
        """
        cal_file = self.data_path / "calibration.sqlite"
        # Whether the calibration the library applies is known. False only
        # when calibration.sqlite exists, would be applied, and cannot be
        # read (or the library disagrees with what was read).
        self._applied_calibration_known = True

        if not cal_file.exists():
            # Dedupe: this reader is instantiated multiple times per
            # dataset open (preview + metadata extraction + actual
            # read), so warning every time floods consumer logs.
            # Warn once per unique data_path per process.
            key = str(self.data_path)
            if key not in _NO_CALIBRATION_WARNED:
                _NO_CALIBRATION_WARNED.add(key)
                logger.warning(f"No calibration.sqlite found in {self.data_path}")
            return None

        try:
            # ``closing``, not ``with conn``: a sqlite connection used as
            # a context manager commits a transaction and leaves the
            # handle open. The old bare open closed only on the happy
            # path, so any raise inside this block leaked a handle on a
            # vendor file.
            with closing(open_read_only(cal_file)) as conn:
                return self._parse_calibration_state(conn, cal_file)
        except ConversionRefused:
            raise
        except Exception as e:
            logger.error(f"Failed to read calibration metadata: {e}")
            self._applied_calibration_known = not self.use_recalibrated_state
            return None

    def _parse_calibration_state(
        self, conn: sqlite3.Connection, cal_file: Path
    ) -> Optional[Dict]:
        """What ``calibration.sqlite`` holds, and which state gets applied.

        Bruker's library applies the newest state that maps this
        acquisition's frames when opened with ``use_recalibrated_state``,
        and none of them without it (:meth:`_applied_state`): it then
        applies the calibration in the analysis database, which the
        extractor reports as ``instrument_calibration``. That is not the
        first state, although timsControl writes one as a MALDI run
        starts. Opened without the option, the library's own
        ``has_recalibrated_state`` answers 0 on a file that holds one, and
        a TSF whose only state is a later recalibration reads exactly like
        its copy without the file. So with no state applied, the applied
        state's keys are all ``None``. Whenever the newest state is not
        the applied one, it is reported under ``latest_`` names: it is
        still what the source states as current, and the schema's
        ``calibration`` section describes it whichever state a conversion
        applied.

        A file with no state at all is ``None``: the library then applies
        the analysis database's calibration, which is known, so the m/z
        calibration step still names it (issue #518).
        """
        cursor = conn.cursor()
        cursor.execute(
            "SELECT Id, Key, DateTime, Source FROM CalibrationState ORDER BY Id"
        )
        states = cursor.fetchall()
        if not states:
            logger.warning(
                f"{cal_file} holds no calibration state; Bruker's library "
                "applies the analysis database's calibration"
            )
            return None
        num_versions = len(states)
        newest = self._calibration_state(cursor, states[-1])
        applied_row = (
            self._applied_state(cursor, states) if self.use_recalibrated_state else None
        )
        if applied_row is None:
            applied = dict.fromkeys(newest)
        elif applied_row is states[-1]:
            applied = newest
        else:
            applied = self._calibration_state(cursor, applied_row)

        metadata: Dict[str, Any] = {
            **applied,
            "num_calibration_versions": num_versions,
            "recalibrated": num_versions > 1,
            "original_calibration_datetime": (
                states[0][2] if num_versions > 1 else None
            ),
            "calibration_file_size": cal_file.stat().st_size,
        }
        if applied is not newest:
            metadata.update({f"latest_{key}": value for key, value in newest.items()})

        # Log which calibration is being used
        if not self.use_recalibrated_state:
            logger.info(
                "Using the analysis database's calibration "
                "(use_recalibrated_state=False), none of the "
                f"{num_versions} state(s) in calibration.sqlite"
            )
        elif applied is newest:
            recalibrations = num_versions - 1
            recal_info = (
                f" (recalibrated {recalibrations} "
                f"time{'s' if recalibrations > 1 else ''})"
                if recalibrations
                else ""
            )
            logger.info(
                f"Using calibration state {newest['calibration_id']} from "
                f"{newest['calibration_datetime']}{recal_info}"
            )
        else:
            fallback = (
                "the analysis database's calibration"
                if applied["calibration_id"] is None
                else f"calibration state {applied['calibration_id']}"
            )
            logger.warning(
                f"Calibration state {newest['calibration_id']} in "
                "calibration.sqlite does not map exactly this acquisition's "
                "frames, so Bruker's library does not apply it; it applies "
                f"{fallback} instead"
            )

        return metadata

    def _applied_state(
        self, cursor: sqlite3.Cursor, states: List[Tuple[Any, ...]]
    ) -> Optional[Tuple[Any, ...]]:
        """The ``CalibrationState`` row Bruker's library applies, or ``None``.

        The rule is :func:`applied_calibration_state_id`, shared with the
        CLI's calibration display. When it cannot be checked, the newest
        state is taken; the library's own answer is checked once it is
        open (:meth:`_confirm_applied_calibration`).
        """
        applied_id = applied_calibration_state_id(
            cursor,
            [int(state[0]) for state in states],
            acquisition_frame_ids(getattr(self, "db_path", None)),
            # Only read when the frames are known, which needs ``db_path``,
            # set together with ``file_type``.
            getattr(self, "file_type", "tdf"),
        )
        return next((state for state in states if int(state[0]) == applied_id), None)

    @staticmethod
    def _calibration_state(
        cursor: sqlite3.Cursor, state: Tuple[Any, ...]
    ) -> Dict[str, Any]:
        """One ``CalibrationState`` row and its software version, as stored."""
        state_id, key, datetime_str, source = state
        # The software version only. CalibrationInfo also records who
        # calibrated (CalibrationUser, MobilityCalibrationUser): a person,
        # which does nothing in a store and is not read at all -- see
        # thyra.metadata.personal_data. A file without the table loses the
        # version only, not the state (issue #518).
        try:
            cursor.execute(
                """
                SELECT KeyName, Value
                FROM CalibrationInfo
                WHERE CalibrationState = ?
                AND KeyName = 'CalibrationSoftwareVersion'
            """,
                (state_id,),
            )
            extra_info = dict(cursor.fetchall())
        except sqlite3.Error as e:
            logger.debug(f"No software version for calibration state {state_id}: {e}")
            extra_info = {}

        return {
            "calibration_id": state_id,
            "calibration_uuid": key,
            "calibration_datetime": datetime_str,
            "calibration_source": source,
            "calibration_software_version": extra_info.get(
                "CalibrationSoftwareVersion"
            ),
        }

    def _confirm_applied_calibration(self) -> None:
        """Check the state read from the file against the library's own answer.

        Bruker's library says whether it applied a ``calibration.sqlite``
        state to the open file. When it applied none but the file read
        named one, the store must not name it; when it applied one the
        file read did not find, which one is unknown, so the m/z
        calibration step leaves ``calibration`` out.
        """
        if not self.use_recalibrated_state:
            return
        sdk = getattr(self, "sdk", None)
        ask = getattr(sdk, "has_recalibrated_state", None)
        if ask is None:
            return
        answer = ask(self.handle)
        if not isinstance(answer, bool):
            return
        metadata = self._calibration_metadata
        named = (metadata or {}).get("calibration_id")
        if not answer:
            # No state applied: the analysis database's calibration is, and
            # that is known even when calibration.sqlite could not be read.
            self._applied_calibration_known = True
        if answer == (named is not None):
            return
        if metadata is not None and named is not None:
            logger.warning(
                f"Bruker's library applies no calibration.sqlite state to this "
                f"file, though state {named} maps its frames; the analysis "
                "database's calibration is recorded as applied"
            )
            if "latest_calibration_id" not in metadata:
                metadata.update(
                    {f"latest_{key}": metadata[key] for key in _APPLIED_STATE_KEYS}
                )
            metadata.update(dict.fromkeys(_APPLIED_STATE_KEYS))
            return
        logger.warning(
            "Bruker's library applies a calibration.sqlite state to this file "
            "that Thyra could not identify; the store does not say which"
        )
        self._applied_calibration_known = False

    def get_applied_mz_calibration(self) -> Optional[Dict[str, Any]]:
        """Which calibration Bruker's library applies, and where it is stored.

        Bruker's library converts every digitiser index to m/z itself, and
        Thyra's one decision is ``use_recalibrated_state``. With it on, the
        library applies the newest state in ``calibration.sqlite`` that
        maps this acquisition's frames; with it off, or without such a
        state, it applies the calibration in the analysis database and
        none of the states. That holds for both file types. Measured with
        the bundled library on 2026-09-28: a DataAnalysis 6.1
        recalibration moved every ion of a TSF by +1.3 to +1.7 ppm with the
        option on, and left the m/z exactly as acquired with it off. A
        SCiLS Lab 2027a alignment, written into a TDF as its second state,
        moved each frame by -2.3 to +0.1 ppm with it on and not at all with
        it off.

        What a state changes is still the library's business. The online
        lock-mass state a MALDI run writes as it starts removed a 1.5 ppm
        drift across the run from a TSF, and changed no m/z on the two TDFs
        read. So the step names the calibration that was applied, not what
        it did.

        Returns:
            ``use_recalibrated_state``, the option, and ``calibration``,
            where the applied calibration is stored: ``"calibration.sqlite"``
            with the state's ``Id`` as ``calibration_state_id``, or the
            analysis database, ``"analysis.tsf"`` or ``"analysis.tdf"``.
            ``calibration`` is left out when the option is on and a
            ``calibration.sqlite`` exists whose applied state is unknown
            (it could not be read, or the library applied a state the read
            did not find). ``None`` for a metadata-only reader, which
            converts nothing.
        """
        if self._metadata_only:
            return None
        applied: Dict[str, Any] = {
            "use_recalibrated_state": bool(self.use_recalibrated_state)
        }
        state_id = (self._calibration_metadata or {}).get("calibration_id")
        if state_id is not None:
            applied["calibration"] = "calibration.sqlite"
            applied["calibration_state_id"] = int(state_id)
        elif getattr(self, "_applied_calibration_known", True):
            applied["calibration"] = f"analysis.{self.file_type}"
        return applied

    def _open_tsf_blocks(self) -> Optional[TsfBlocks]:
        """Thyra's own reader for this file, or ``None`` to use the library.

        ``None`` for a TDF, for a metadata-only reader, and for a TSF the
        own reader cannot read exactly; :attr:`_why_library` then says why.
        """
        if self._metadata_only or self.file_type != "tsf":
            return None
        state_id = (self._calibration_metadata or {}).get("calibration_id")
        try:
            if not getattr(self, "_applied_calibration_known", True):
                raise UnsupportedTsf("which calibration applies could not be read")
            return TsfBlocks(self.data_path, state_id)
        except UnsupportedTsf as e:
            self._why_library = str(e)
            logger.info(f"Reading this TSF with Bruker's library, because {e}")
            return None

    def _initialize_sdk(self) -> None:
        """Initialize the Bruker SDK with error handling."""
        try:
            # Initialize DLL manager
            self.dll_manager = DLLManager(
                data_directory=self.data_path, force_reload=False
            )

            # Initialize SDK functions
            self.sdk = SDKFunctions(
                self.dll_manager, self.file_type, tdf_spectrum=self.tdf_spectrum
            )
            # A library without the centroid export falls back to scan_sum
            # (with a warning). Adopt the mode it will actually deliver, so
            # the store's processing step and spectrum representation
            # describe the data rather than the request.
            delivered = getattr(self.sdk, "tdf_spectrum", None)
            if delivered in TDF_SPECTRUM_MODES:
                self.tdf_spectrum = delivered

            # Open the data file
            self.handle = self.sdk.open_file(
                str(self.data_path),
                self.use_recalibrated_state,
                correct_pressure=self._pressure_corrected,
            )
            self._pressure_corrected = (
                self._pressure_corrected and self.sdk.pressure_corrected
            )

            logger.debug(f"Successfully initialized {self.file_type.upper()} SDK")

        except Exception as e:
            logger.error(f"Failed to initialize SDK: {e}")
            why = (
                f". This TSF file needs Bruker's library because {self._why_library}"
                if getattr(self, "_why_library", None)
                else ""
            )
            raise SDKError(f"Failed to initialize Bruker SDK: {e}{why}") from e

    def _initialize_database(self) -> None:
        """Initialize database connection with optimizations."""
        try:
            # Open database in read-only mode to avoid locking issues.
            # The URI is built rather than interpolated: a mapped network
            # drive resolves to a UNC path, whose leading "//" reads as a
            # URI authority and is rejected ("invalid uri authority").
            # This connection is shared across threads.
            self.conn = open_read_only(self.db_path, check_same_thread=False)

            # Apply read-only compatible SQLite optimizations
            # Note: journal_mode and synchronous are not needed for read-only access
            self.conn.execute("PRAGMA cache_size = 10000")
            self.conn.execute("PRAGMA temp_store = MEMORY")

            logger.debug("Initialized database connection in read-only mode")

        except sqlite3.OperationalError as e:
            if "database is locked" in str(e):
                logger.error(
                    f"Database is locked. This may occur if another process "
                    f"(e.g., DataAnalysis) has the file open: {self.db_path}"
                )
                raise DataError(
                    f"Database is locked. Please close any other applications "
                    f"that may have this dataset open: {e}"
                ) from e
            elif "unable to open database file" in str(e):
                logger.error(f"Cannot access database file: {self.db_path}")
                raise DataError(f"Cannot access database file: {e}") from e
            else:
                raise DataError(f"Failed to open database: {e}") from e
        except Exception as e:
            logger.error(f"Failed to initialize database: {e}")
            raise DataError(f"Failed to open database: {e}") from e

    def _refuse_a_folder_the_library_cannot_write(self) -> None:
        """Refuse a ``.d`` that Bruker's library must write into and cannot.

        The library opens a database that is in WAL mode read-write, in
        place, and creates ``-shm`` and ``-wal`` files beside it for as
        long as it is open. Real ``calibration.sqlite`` files are in WAL
        mode, and so are some ``analysis.tsf``. In a folder the library
        cannot write, a run ended in a traceback, or converted with the
        recalibrated state silently not applied while the store named it.

        So before the library is loaded, the header of each database it
        will open is read: the analysis database always, and
        ``calibration.sqlite`` when the recalibrated state is asked for.
        When one is in WAL mode and the ``.d`` folder cannot be written,
        the conversion stops here, in one line, before any spectrum is
        read. A writable folder, or databases in rollback mode, are not
        checked further. ``metadata_only`` readers open no library and
        never get here.

        Raises:
            ConversionRefused: Naming the database, when it is in WAL mode
                and the folder cannot be written.
        """
        databases = [self.db_path]
        calibration = self.data_path / "calibration.sqlite"
        if self.use_recalibrated_state and calibration.exists():
            databases.append(calibration)
        in_wal = [database for database in databases if is_wal_database(database)]
        if not in_wal or folder_is_writable(self.data_path):
            return
        hint = (
            ", or convert without the recalibrated state "
            "(--no-recalibrated, use_recalibrated_state=False)"
            if [database.name for database in in_wal] == ["calibration.sqlite"]
            else ""
        )
        raise ConversionRefused(
            f"{in_wal[0].name} in {self.data_path} is in WAL mode, so "
            "Bruker's library must create -shm and -wal files beside it, and "
            f"that folder cannot be written. Copy the .d to a writable folder{hint}."
        )

    def _refuse_an_acquisition_with_no_raster(self) -> None:
        """Refuse to convert a ``.d`` whose frames were never placed.

        ``MaldiFrameInfo`` is where a frame gets its ``(XIndexPos,
        YIndexPos)``. A ``.d`` without it holds spectra that belong to no
        position -- an electrospray run on a timsTOF-family instrument,
        for instance -- and there is no image to write, whatever pixel
        size is supplied.

        Raised only for a conversion. ``metadata_only=True`` builds the
        reader anyway, because everything such a file says about the mass
        spectrometry is still readable and worth reading; that is what
        ``thyra metadata`` and :func:`thyra.preview_msi` do with it.

        Asked before the SDK is loaded and through a connection of its
        own, rather than through ``self.conn``, which does not exist yet
        at that point: opening a vendor DLL and a file whose conversion
        is already refused is work for an answer nobody gets.

        A database that cannot be opened or queried at all is not
        refused here. That is not this method's answer to give, and
        ``_initialize_database`` a few lines later says it far better --
        it names the locked file and the application likely holding it.
        Saying anything here would only put a worse message in front of
        a better one.

        Raises:
            ConversionRefused: When the database has no ``MaldiFrameInfo``
                table.
        """
        try:
            with closing(open_read_only(self.db_path)) as conn:
                found = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND "
                    "name = 'MaldiFrameInfo'"
                ).fetchone()
        except sqlite3.Error as e:
            logger.debug("Could not check for the imaging tables yet: %s", e)
            return
        if found is not None:
            return
        raise ConversionRefused(
            f"{self.data_path.name} has no MaldiFrameInfo table, so its "
            "frames carry no pixel positions and there is no image to "
            "convert -- no pixel size makes one. Thyra converts imaging "
            "acquisitions. What this file records about the mass "
            "spectrometry is still readable: run 'thyra metadata' on it "
            "to write that out as a metadata document."
        )

    def _delivered_spectrum_type(self) -> str:
        """The spectrum representation this reader yields, as a CV name.

        TSF holds line spectra, so it is centroid. For TDF it depends on how
        the TIMS scans are collapsed: ``vendor_centroid`` is Bruker's own
        centroiding, while ``scan_sum`` sums the unpicked intensities on the
        TOF grid and so stays profile (sparse, but not peak-picked), the same
        call PHI makes.
        """
        if self.file_type == "tsf":
            return SpectrumType.CENTROID
        if self.tdf_spectrum == "vendor_centroid":
            return SpectrumType.CENTROID
        return SpectrumType.PROFILE

    def _library(self, purpose: str = "Reading spectra") -> Tuple[SDKFunctions, int]:
        """The Bruker library and the open file handle, for a spectral read.

        Args:
            purpose: What the caller is doing, to begin the error message.

        Raises:
            SDKError: When the reader holds no library: it was opened with
                ``metadata_only=True``, or it has been closed.
        """
        sdk: Optional[SDKFunctions] = getattr(self, "sdk", None)
        handle: Optional[int] = getattr(self, "handle", None)
        if sdk is None or not handle:
            if getattr(self, "_closed", False):
                reason = "the reader has been closed"
            elif getattr(self, "_metadata_only", False):
                reason = "the reader was opened in metadata-only mode"
            else:
                reason = "the reader holds no open file handle"
            raise SDKError(f"{purpose} needs the Bruker library; {reason}")
        return sdk, handle

    def _database(self) -> sqlite3.Connection:
        """The open ``analysis.tdf``/``.tsf`` connection.

        Raises:
            DataError: When the reader has been closed.
        """
        conn: Optional[sqlite3.Connection] = getattr(self, "conn", None)
        if conn is None:
            raise DataError(
                "The analysis database is not open; the reader has been closed"
            )
        return conn

    def _create_metadata_extractor(self) -> MetadataExtractor:
        """Create Bruker metadata extractor."""
        if not hasattr(self, "conn") or self.conn is None:
            raise ValueError("Database connection not available")
        # Pass selected region so extractor computes per-region bounds
        region_for_extractor = None
        if self._region_frame_ids is not None:
            region_for_extractor = self._selected_region
        return BrukerMetadataExtractor(
            self.conn,
            self.data_path,
            self._calibration_metadata,
            region=region_for_extractor,
            skip_total_peaks=self._metadata_only,
            mis_metadata=(
                self._mis_metadata if getattr(self, "_mis_found", False) else None
            ),
            spectrum_type=self._delivered_spectrum_type(),
            file_type=self.file_type,
        )

    def _detect_regions(self) -> List[Tuple[int, int]]:
        """Detect available regions in the dataset.

        Returns:
            List of (region_number, frame_count) tuples sorted by frame
            count descending. Empty list if no region info available.
        """
        try:
            cursor = self._database().cursor()
            cursor.execute(
                "SELECT RegionNumber, COUNT(*) as n_frames "
                f"FROM MaldiFrameInfo WHERE {_WHOLE} "  # nosec B608
                "GROUP BY RegionNumber "
                "ORDER BY COUNT(*) DESC"
            )
            regions = [(int(r), int(n)) for r, n in cursor.fetchall()]
            if len(regions) > 1:
                region_desc = ", ".join(
                    f"Region {r} ({n:,} frames)" for r, n in regions
                )
                logger.info(f"Detected {len(regions)} regions: {region_desc}")
            return regions
        except sqlite3.OperationalError:
            return []

    def _get_region_name_map(self) -> Dict[int, str]:
        """Build a mapping from DB RegionNumber to .mis Area Name.

        FlexImaging assigns ``MaldiFrameInfo.RegionNumber`` in the same order
        the areas appear in the ``.mis`` document, so the mapping is purely
        positional: the i-th area in the .mis file corresponds to
        RegionNumber i.
        """
        areas = self._mis_metadata.get("areas") if self._mis_metadata else None
        if not areas:
            return {}
        return {i: str(area.get("name", "")) for i, area in enumerate(areas)}

    def _log_region_mapping(self) -> None:
        """Log the DB RegionNumber to .mis Area Name mapping at startup.

        Surfaces the (often confusing) fact that ``--region <N>`` selects by
        DB index, not by the human-readable area label. Logged once per init.
        """
        if not self._region_info or len(self._region_info) <= 1:
            return
        name_map = self._get_region_name_map()
        if not name_map:
            return
        lines = ["Region mapping (DB RegionNumber -> .mis Area Name):"]
        for region_num, n_frames in self._region_info:
            name = name_map.get(region_num, "?")
            lines.append(
                f"  RegionNumber {region_num} -> Area '{name}' ({n_frames:,} frames)"
            )
        logger.info("\n".join(lines))

    def _resolve_requested_region(self) -> Optional[int]:
        """Resolve ``self._requested_region`` to a DB RegionNumber int.

        Accepts either an int (used as RegionNumber directly) or a string. A
        string is first matched against ``.mis`` Area Names; if no name
        matches it is parsed as an int.
        """
        if self._requested_region is None:
            return None
        if isinstance(self._requested_region, int):
            return self._requested_region

        request_str = str(self._requested_region)
        name_map = self._get_region_name_map()
        carriers = sorted(num for num, name in name_map.items() if name == request_str)
        if len(carriers) > 1:
            # A name on two Areas says nothing about which region is meant;
            # the last one used to win, silently (#520).
            raise ConversionRefused(
                f"--region {request_str!r} is the .mis Area Name of RegionNumbers "
                f"{', '.join(str(n) for n in carriers)}, so it does not say which "
                "region to convert. Pass the RegionNumber instead."
            )
        # Reverse map: name -> region_number; names are unique past the check.
        name_to_num = {name: num for num, name in name_map.items() if name}
        if request_str in name_to_num:
            resolved = name_to_num[request_str]
            logger.info(
                f"Resolved --region '{request_str}' (Area Name) to "
                f"RegionNumber {resolved}"
            )
            return resolved
        try:
            resolved = int(request_str)
        except ValueError:
            available = ", ".join(sorted(name_to_num)) or "(none)"
            raise ConversionRefused(
                f"--region '{request_str}' is not a recognised .mis Area "
                f"Name and is not a valid integer. Available area names: "
                f"{available}"
            )
        # Said out loud, because the two spellings look alike and pick
        # different areas: on a three-area set '02' matches no Area Name,
        # falls through to here as RegionNumber 2, and selects Area '04'.
        # The name path has always logged what it resolved; this one
        # logged nothing at all (issue #252).
        available = ", ".join(sorted(name_to_num)) or "(none)"
        logger.info(
            "--region '%s' matches no .mis Area Name (found: %s), so it is "
            "read as DB RegionNumber %d. Area Names are what flexImaging "
            "shows; pass one of those to select by name.",
            request_str,
            available,
            resolved,
        )
        return resolved

    def _select_region(self) -> Tuple[Optional[int], Optional[set]]:
        """Select region based on user request or convert all regions.

        By default, all regions are converted (no filtering). The user can
        explicitly select a single region via the region= parameter.

        Returns:
            Tuple of (selected_region_number, set_of_frame_ids).
            Both are None when no filtering is needed (default: all regions).
        """
        # Always log the DB-number/name mapping for multi-region datasets so
        # users can correlate the log with their .mis labels (#89).
        self._log_region_mapping()

        if not self._region_info or len(self._region_info) <= 1:
            # A request still has to be answered. Returning here first
            # meant --region was never even parsed on a single-area set:
            # '--region foo' converted all 713 pixels at exit 0 while the
            # three-area set refused the same word (issue #252).
            self._check_region_on_single_region_set()
            return (None, None)

        # Multiple regions exist
        valid_regions = [r for r, _ in self._region_info]
        total_spectra = sum(n for _, n in self._region_info)

        resolved = self._resolve_requested_region()
        if resolved is not None:
            # User explicitly requested a specific region
            if resolved not in valid_regions:
                raise ConversionRefused(
                    f"Region {resolved} not found. "
                    f"Available regions: {valid_regions}"
                )

            # Get frame IDs for selected region
            cursor = self._database().cursor()
            cursor.execute(
                "SELECT Frame FROM MaldiFrameInfo WHERE RegionNumber = ?",
                (resolved,),
            )
            frame_ids = {int(row[0]) for row in cursor.fetchall()}
            logger.info(
                f"Region {resolved}: {len(frame_ids):,} frames selected "
                f"(use region=None to convert all regions)"
            )
            return (resolved, frame_ids)

        # Default: convert all regions, no filtering
        logger.info(
            f"Multi-region dataset: converting all {len(self._region_info)} "
            f"regions ({total_spectra:,} total spectra). "
            f"Use region= parameter to select a specific region."
        )
        return (None, None)

    def _check_region_on_single_region_set(self) -> None:
        """Answer a ``--region`` request on a set with nothing to select from.

        There is no filtering to do either way -- one region is the whole
        dataset -- so a request naming that region converts exactly as it
        would have without it. A request naming anything else is refused,
        in the same words the multi-region path uses, rather than being
        dropped on the floor.
        """
        if self._requested_region is None:
            return

        if not self._region_info:
            raise ConversionRefused(
                f"--region {self._requested_region!r} was given but this "
                "dataset carries no region information (no MaldiFrameInfo "
                "table), so there is nothing to select. Drop the option to "
                "convert it."
            )

        # The name list_regions gives the lone region is the Area its spot
        # names point to (D57), which on a run cut from a slide is not the
        # Area at the DB number; a request for that name is this region.
        lone_name = self._lone_region_name()
        names = set(self._get_region_name_map().values())
        if (
            lone_name
            and isinstance(self._requested_region, str)
            and self._requested_region != lone_name
            and self._requested_region in names
        ):
            # Read by position, '01' would resolve to DB number 0 and so to
            # this run, whose own listed name is something else.
            raise ConversionRefused(
                f"--region {self._requested_region!r} names another Area of "
                f"the slide; this single-region run is Area {lone_name!r}, "
                "as its spot names and list_regions say. Pass that name, or "
                "drop the option."
            )
        if lone_name and self._requested_region == lone_name:
            logger.info(
                "Region %r is the only region in this dataset; all %d frames "
                "are converted.",
                lone_name,
                self._region_info[0][1],
            )
            return

        resolved = self._resolve_requested_region()
        valid_regions = [r for r, _ in self._region_info]
        if resolved not in valid_regions:
            raise ConversionRefused(
                f"Region {resolved} not found. Available regions: " f"{valid_regions}"
            )
        logger.info(
            "Region %d is the only region in this dataset; all %d frames are "
            "converted.",
            resolved,
            self._region_info[0][1],
        )

    def get_region_map(self) -> Optional[Dict[tuple, int]]:
        """Get per-pixel region mapping from MaldiFrameInfo.

        Maps each normalized (0-based) (x, y) coordinate to its acquisition
        region number. Uses the same coordinate offsets as iter_spectra() so
        the mapping is consistent with obs indices.

        One region is a map too, so the store keeps the number the
        database states rather than a placeholder (D57).

        Returns:
            Dict mapping (x, y) tuples to region numbers, or None if
            region information is not available (no MaldiFrameInfo).
        """
        if not self._region_info:
            return None

        coordinate_offsets = self._get_coordinate_offsets()
        x_off, y_off = (
            (coordinate_offsets[0], coordinate_offsets[1])
            if coordinate_offsets
            else (0, 0)
        )

        try:
            cursor = self._database().cursor()
            # A position two regions measured takes the region of its first
            # frame that holds peaks, whose id is also its acquisition_order
            # (issue #496). An empty frame gives no row and no order, so it
            # sorts after every frame with peaks.
            if self._selected_region is not None:
                cursor.execute(
                    "SELECT XIndexPos, YIndexPos, RegionNumber "  # nosec B608
                    f"FROM MaldiFrameInfo WHERE RegionNumber = ? AND {_WHOLE} "
                    "ORDER BY Frame",
                    (self._selected_region,),
                )
            else:
                cursor.execute(
                    "SELECT m.XIndexPos, m.YIndexPos, m.RegionNumber "  # nosec B608
                    "FROM MaldiFrameInfo m LEFT JOIN Frames f ON f.Id = m.Frame "
                    f"WHERE {_WHOLE_M} "
                    "ORDER BY COALESCE(f.NumPeaks, 1) = 0, m.Frame"
                )

            region_map: Dict[tuple, int] = build_region_map(
                (int(x) - x_off, int(y) - y_off, int(region_num))
                for x, y, region_num in cursor.fetchall()
            )

            logger.info(
                f"Built region map: {len(region_map)} pixels across "
                f"{len(set(region_map.values()))} regions"
            )
            return region_map

        except sqlite3.OperationalError as e:
            logger.warning(f"Could not build region map: {e}")
            return None

    def _region_bounds(self) -> Dict[int, Tuple[int, int, int, int]]:
        """Per-region raster bounding boxes as ``(x_min, y_min, x_max, y_max)``.

        Normalized by the same coordinate offsets :meth:`get_region_map`
        applies, so a box is in the frame of
        :attr:`EssentialMetadata.dimensions` -- the grid a caller already
        has. Reporting raw ``XIndexPos`` instead would hand back numbers
        that cannot be drawn against that grid without the offsets, which
        are not public.

        One SQL aggregate over ``MaldiFrameInfo``, which is indexed and
        already open: this stays cheap enough for the metadata-only
        preview path, where it is the whole point. No spectra are read.

        Returns:
            Region number to box. Empty when the table cannot be queried.
        """
        offsets = self._get_coordinate_offsets()
        x_off, y_off = (offsets[0], offsets[1]) if offsets else (0, 0)
        try:
            cursor = self._database().cursor()
            cursor.execute(
                "SELECT RegionNumber, MIN(XIndexPos), MIN(YIndexPos), "  # nosec B608
                "MAX(XIndexPos), MAX(YIndexPos) "
                f"FROM MaldiFrameInfo WHERE {_WHOLE} GROUP BY RegionNumber"
            )
            rows = cursor.fetchall()
        except sqlite3.OperationalError as e:
            logger.warning(f"Could not read region bounds: {e}")
            return {}
        return {
            int(region): (
                int(x_min) - x_off,
                int(y_min) - y_off,
                int(x_max) - x_off,
                int(y_max) - y_off,
            )
            for region, x_min, y_min, x_max, y_max in rows
        }

    def get_region_info(self) -> Optional[list]:
        """Get summary information about acquisition regions.

        ``bounds`` is what lets a caller tell one region from another.
        The names FlexImaging writes are frequently just "01", "02",
        "03" and the spectrum counts of two serial sections are nearly
        equal, so neither identifies which piece of tissue a region is.
        Where it sits on the slide does.

        Returns:
            List of region summary dicts with region_number, n_spectra,
            bounds (``(x_min, y_min, x_max, y_max)``, 0-based, in the
            frame of :attr:`EssentialMetadata.dimensions`), and name
            (from .mis Area definitions when available), or None if
            region information is not available. One region is one
            entry (D57).

            Order follows ``_detect_regions``: frame count descending,
            NOT region number. Sort before displaying.

            Under ``region=`` only the selected region is listed: the
            store holds no other, and the other regions' boxes lie
            outside its raster (issue #496).
        """
        if not self._region_info:
            return None

        areas = self._mis_metadata.get("areas", [])
        single_area = (
            self._single_region_area() if len(self._region_info) == 1 else None
        )
        bounds = self._region_bounds()
        result = []
        for region_num, n_frames in self._region_info:
            if (
                self._selected_region is not None
                and region_num != self._selected_region
            ):
                continue
            info: Dict[str, Any] = {
                "region_number": region_num,
                "n_spectra": n_frames,
            }
            box = bounds.get(region_num)
            if box is not None:
                info["bounds"] = box
            area = region_num if single_area is None else single_area
            if area < len(areas) and areas[area].get("name"):
                info["name"] = areas[area]["name"]
            result.append(info)
        return result

    def _single_region_area(self) -> int:
        """Which ``.mis`` Area a run's one region is, by the alignment's rule.

        A single-region ``.d`` cut from a multi-region slide often states
        RegionNumber 0 whatever area it was, and names the true one in its
        spot names (``R03X...``); the alignment already reads it from
        there (:meth:`_query_maldi_frame_positions`). The name follows
        that area, while the number stays the database's, the one
        ``region=`` accepts.
        """
        areas = self._mis_metadata.get("areas", []) if self._mis_metadata else []
        regions = {position["region"] for position in self._positions}
        if len(regions) == 1:
            area = int(regions.pop())
            if area < len(areas):
                return area
        return int(self._region_info[0][0])

    def _lone_region_name(self) -> Optional[str]:
        """The ``.mis`` Area Name of a single-region run, or ``None``."""
        if not self._region_info or len(self._region_info) != 1:
            return None
        areas = self._mis_metadata.get("areas", []) if self._mis_metadata else []
        area = self._single_region_area()
        if area < len(areas) and areas[area].get("name"):
            return str(areas[area]["name"])
        return None

    def get_common_mass_axis(self) -> NDArray[np.float64]:
        """Return the common mass axis composed of all unique m/z values.

        Returns:
            Array of unique m/z values in ascending order
        """
        if self._common_mass_axis is None:
            self._common_mass_axis = self._build_common_mass_axis()

        return self._common_mass_axis

    def _build_common_mass_axis(self) -> NDArray[np.float64]:
        """Build the common mass axis and cache total peaks."""
        logger.info("Building raw mass axis")

        # Create iterator for mass axis building
        def mz_iterator():
            for coords, mzs, intensities in self._iter_spectra_raw():
                yield coords, mzs, intensities

        # Build raw mass axis using simplified function (returns mass_axis and total_peaks)
        mass_axis, total_peaks = build_raw_mass_axis(
            mz_iterator(), self.progress_callback  # type: ignore[arg-type]
        )

        # Cache total_peaks for later retrieval (if not already set from NumPeaks cache)
        if not hasattr(self, "_total_peaks_from_mass_axis"):
            self._total_peaks_from_mass_axis = total_peaks

        if len(mass_axis) == 0:
            logger.warning("No m/z values found in dataset")
            return np.array([])

        logger.info(f"Built raw mass axis with {len(mass_axis)} unique m/z values")
        return mass_axis

    def iter_spectra(self) -> Generator[
        Tuple[Tuple[int, int, int], NDArray[np.float64], NDArray[np.float64]],
        None,
        None,
    ]:
        """Iterate through all spectra sequentially.

        Yields:
            Tuples of (coordinates, mz_array, intensity_array)
        """
        # Always use simple sequential iteration
        yield from self._iter_spectra_raw()

    @property
    def has_acquisition_order(self) -> bool:
        """Always: every frame is numbered, and the numbers grow with time."""
        return True

    def iter_spectra_with_acquisition_order(self) -> Generator[
        Tuple[
            Tuple[int, int, int],
            int,
            NDArray[np.float64],
            NDArray[np.float64],
        ],
        None,
        None,
    ]:
        """:meth:`iter_spectra` with each frame's ``Frames.Id`` as its order.

        The id is the 1-based ``Frames.Id`` the frame loop walks, as the
        file stores it and never renumbered, so a region-split acquisition
        keeps the gaps where the other regions' frames were. On four real
        acquisitions, two TDF and two TSF, ``Frames.Time`` never decreases
        along it (D26).
        """
        yield from self._iter_spectra_with_order()

    def _iter_spectra_raw(
        self,
    ) -> Generator[
        Tuple[Tuple[int, int, int], NDArray[np.float64], NDArray[np.float64]],
        None,
        None,
    ]:
        """Raw spectrum iteration without batching.

        One summed spectrum per frame, over the frames
        :meth:`_iter_frames` selects. A frame whose read fails is logged
        and skipped; a frame that reads empty is skipped silently.
        """
        for coords, _, mzs, intensities in self._iter_spectra_with_order():
            yield coords, mzs, intensities

    def _iter_spectra_with_order(
        self,
    ) -> Generator[
        Tuple[
            Tuple[int, int, int],
            int,
            NDArray[np.float64],
            NDArray[np.float64],
        ],
        None,
        None,
    ]:
        """The frame loop behind both spectrum iterators, with each frame's id.

        One place for the read, the threshold and the skips, so
        :meth:`iter_spectra` and
        :meth:`iter_spectra_with_acquisition_order` cannot disagree about
        which frames they yield.
        """
        tally = DropTally(logger, "frames whose spectrum could not be read")
        n_seen = 0
        read = self._spectrum_source()
        for frame_id, coords in self._iter_frames():
            n_seen += 1
            try:
                mzs, intensities = read(frame_id)
                # Apply intensity threshold filtering if configured
                mzs, intensities = self._apply_intensity_filter(mzs, intensities)
            except Exception as e:
                tally.drop(f"frame {frame_id}", e)
                continue
            if mzs.size > 0 and intensities.size > 0:
                yield coords, frame_id, mzs, intensities
        tally.summarise(n_seen)

    def _spectrum_source(self) -> Callable[[int], Tuple[NDArray, NDArray]]:
        """What the frame loop reads its spectra with.

        Bruker's library is asked one frame at a time. Thyra's own TSF
        reader is given every frame the loop will ask for, so its threads
        unpack the next ones while the loop works on this one. The loop
        may skip a frame but asks in the same order.
        """
        tsf = getattr(self, "_tsf", None)
        if tsf is None:
            return self._read_frame_spectrum
        stream = tsf.stream(self._frame_ids_to_read()[0])

        def read(frame_id: int) -> Tuple[NDArray, NDArray]:
            try:
                for streamed_id, found in stream:
                    if streamed_id == frame_id:
                        break
                else:
                    found = None
            except Exception as e:
                logger.warning(f"Reading ahead stopped ({e}); reading on without it")
                found = None
            if isinstance(found, Exception):
                raise found
            if found is None:
                # The stream is over, but the frames after it are not lost.
                return self._read_frame_spectrum(frame_id)
            return cast(Tuple[NDArray, NDArray], found)

        return read

    def _frame_ids_to_read(self) -> Tuple[Sequence[int], int]:
        """The ids the frame loop goes through, in order, and how many."""
        if self._region_frame_ids is not None:
            frame_ids: Sequence[int] = sorted(self._region_frame_ids)
            return frame_ids, len(frame_ids)
        # Use actual frame IDs from MaldiFrameInfo when available,
        # rather than assuming sequential 1..N. This handles .d files
        # where frame IDs are non-contiguous (e.g., region-split files).
        maldi_frame_ids = self._get_maldi_frame_ids()
        if maldi_frame_ids is not None:
            return maldi_frame_ids, len(maldi_frame_ids)
        total = self._get_frame_count()
        return range(1, total + 1), total

    def _iter_frames(
        self,
    ) -> Generator[Tuple[int, Tuple[int, int, int]], None, None]:
        """The frames to read, in order, each with its normalised coordinates.

        The one frame loop behind both :meth:`iter_spectra` and
        :meth:`iter_mobility_spectra`: the region filter, the source of
        frame ids (``MaldiFrameInfo`` when present, else ``1..N`` -- ids
        are the 1-based ``Frames.Id`` throughout and are never
        renumbered) and the coordinate normalisation live here so the two
        iterations cannot drift apart. A frame without coordinates is
        skipped with a warning. The progress callback fires once per
        frame handed out.
        """
        self._warn_if_positions_mix_ms_levels()
        frame_ids, total = self._frame_ids_to_read()
        coordinate_offsets = self._get_coordinate_offsets()
        tally = DropTally(logger, "frames with no usable coordinates")
        for frame_id in frame_ids:
            coords = self._get_frame_coordinates_cached(frame_id, coordinate_offsets)
            if coords is None:
                tally.drop(
                    f"frame {frame_id}, whose position is missing or not a "
                    "whole number"
                )
                continue
            yield frame_id, coords
            if self.progress_callback:
                self.progress_callback(frame_id, total)
        tally.summarise(total)

    def _warn_if_positions_mix_ms_levels(self) -> None:
        """Say once when a raster position holds frames of two MS levels.

        A spot can carry a survey frame (``MsMsType`` 0) and a fragment
        frame (9, say) at once. Both reach the frame loop with the same
        coordinates, and the converter sums them into the one pixel row,
        so the stored spectrum mixes MS1 and MS/MS ion current. Nothing in
        the store marks that, so it is said here, by ``MsMsType``. One SQL
        aggregate over the selected region; quiet where the database has
        no raster or no ``MsMsType``.
        """
        if self._mixed_ms_levels_checked:
            return
        self._mixed_ms_levels_checked = True
        # ``? IS NULL`` keeps every region when none was selected.
        try:
            conn = self._database()
            rows = conn.execute(
                "SELECT COUNT(*), GROUP_CONCAT(DISTINCT kinds) FROM ("
                "SELECT GROUP_CONCAT(DISTINCT f.MsMsType) AS kinds "
                "FROM MaldiFrameInfo m JOIN Frames f ON f.Id = m.Frame "
                "WHERE ? IS NULL OR m.RegionNumber = ? "
                "GROUP BY m.XIndexPos, m.YIndexPos "
                "HAVING COUNT(DISTINCT f.MsMsType) > 1)",
                (self._selected_region, self._selected_region),
            ).fetchone()
        except sqlite3.OperationalError as e:
            logger.debug(f"Could not compare MS levels per position: {e}")
            return
        n_positions = int(rows[0] or 0) if rows else 0
        if not n_positions:
            return
        kinds = sorted({int(k) for k in str(rows[1]).split(",") if k.strip()})
        logger.warning(
            "%d raster position(s) hold frames of more than one MsMsType (%s). "
            "Their spectra are summed into one pixel, so those pixels mix "
            "survey (MS1) and fragment (MS/MS) ion current; Thyra does not "
            "separate them yet.",
            n_positions,
            ", ".join(str(k) for k in kinds),
        )

    # ------------------------------------------------------------------
    # Ion mobility (TDF only)
    #
    # A TDF frame's scans are its mobility dimension: scan number maps
    # onto 1/K0 through the TimsCalibration row the library applies to
    # that frame, with 1/K0 decreasing as the scan number grows. Frames
    # can take different rows (a calibration.sqlite state maps each frame
    # to its own), or share a row the library corrects for each frame's
    # tunnel pressure (D97), and then each frame's scans are converted for
    # that frame (issue #518). Mobility is a
    # coordinate on a feature, never on a pixel -- nothing here touches
    # coordinates, and iter_spectra keeps yielding the summed spectrum.
    # ------------------------------------------------------------------

    @property
    def has_ion_mobility(self) -> bool:
        """True for TDF (TIMS engaged); a TSF file has no mobility dimension."""
        return self.file_type == "tdf"

    def get_mobility_axis(self) -> Optional[MobilityAxis]:
        """The per-scan 1/K0 axis of a TDF file, or ``None`` for TSF.

        ``values[s]`` is the 1/K0 of scan ``s`` of the first frame, from
        the SDK's own calibration (never a linear model: the mapping is
        non-linear by up to 0.3%), for the longest ramp in the file. When
        every frame takes the same ``TimsCalibration`` row, uncorrected for
        pressure, these are the values of every frame; when frames take rows
        of their own, or each is corrected for its own tunnel pressure, each
        frame's points are converted for that frame instead
        (:meth:`_mobility_calibrated_per_frame`). The declared acquisition
        range and the row applied to the first frame travel with it for
        provenance (:meth:`_tims_calibration`). Read once and cached.
        Without the SDK (``metadata_only``) the axis is described but
        carries no values.
        """
        if self.file_type != "tdf":
            return None
        if self._mobility_axis is None:
            self._mobility_axis = self._build_mobility_axis()
        return self._mobility_axis

    def _build_mobility_axis(self) -> MobilityAxis:
        n_scans, frame_id = self._mobility_ramp()
        values: Optional[NDArray[np.float64]] = None
        sdk = getattr(self, "sdk", None)
        if sdk is not None and self.handle:
            values = sdk.scannum_to_oneoverk0(
                self.handle, frame_id, np.arange(n_scans, dtype=np.float64)
            )
        else:
            logger.info(
                "Mobility axis described without per-scan values: the Bruker "
                "library is not loaded (metadata-only mode)"
            )
        return MobilityAxis(
            kind_accession=INVERSE_REDUCED_MOBILITY_ACCESSION,
            kind_name=MOBILITY_KIND_NAMES[INVERSE_REDUCED_MOBILITY_ACCESSION],
            unit_accession=_ONE_OVER_K0_UNIT_ACCESSION,
            unit_name=_ONE_OVER_K0_UNIT_NAME,
            values=values,
            acq_range=self._one_over_k0_acq_range(),
            calibration=self._tims_calibration(),
            source="bruker_tdf",
        )

    def _mobility_ramp(self) -> Tuple[int, int]:
        """``(longest NumScans in the file, a frame id to calibrate against)``."""
        conn = self._database()
        row = conn.execute("SELECT MAX(NumScans), MIN(Id) FROM Frames").fetchone()
        if row is None or row[0] is None:
            raise DataError("The Frames table carries no NumScans; not a TIMS file")
        return int(row[0]), int(row[1])

    def _one_over_k0_acq_range(self) -> Optional[Tuple[float, float]]:
        """The acquired 1/K0 range from ``GlobalMetadata``, when declared."""
        try:
            conn = self._database()
            rows = conn.execute(
                "SELECT Key, Value FROM GlobalMetadata WHERE Key IN "
                "('OneOverK0AcqRangeLower', 'OneOverK0AcqRangeUpper')"
            ).fetchall()
            bounds = {key: float(value) for key, value in rows}
        except (sqlite3.OperationalError, TypeError, ValueError) as e:
            logger.debug(f"Could not read the 1/K0 acquisition range: {e}")
            return None
        lower = bounds.get("OneOverK0AcqRangeLower")
        upper = bounds.get("OneOverK0AcqRangeUpper")
        if lower is None or upper is None:
            return None
        return (lower, upper)

    def _tims_calibration(self) -> Optional[Dict[str, Any]]:
        """The ``TimsCalibration`` row the library applies to the axis frame.

        Provenance only: nothing in Thyra evaluates the model, the SDK
        does. The row is the one the library applies to the frame the
        axis values come from (``frame_id``, the first frame): the applied
        ``calibration.sqlite`` state's row for that frame, or the analysis
        database's when no state is applied (``stored_in`` says which,
        ``calibration_state_id`` names the state). It used to be the
        analysis database's first row whatever was applied, so stores with
        different axes recorded the same coefficients (issue #518).
        ``n_frame_calibrations`` counts the rows the frames use between
        them; above 1, each frame's points take that frame's own 1/K0
        (:meth:`_mobility_calibrated_per_frame`). ``pressure_compensation``
        says whether the 1/K0 allow for the tunnel pressure
        (:meth:`_pressure_compensation`). A state's row holds that
        correction; the analysis database's does not, and is recorded as
        stored when the library corrects it (D97). Coefficients keep their
        column order (``C0``, ``C1``, ...); a NULL becomes NaN so
        positions are preserved.
        """
        if not getattr(self, "_applied_calibration_known", True):
            # The library applied a state Thyra could not identify, so which
            # row it applied is unknown too; none is recorded.
            return None
        frame_id = self._mobility_ramp()[1]
        mapping = self._frame_tims_calibrations()
        state_id, row_id = mapping.get(frame_id, (None, None))
        try:
            if state_id is not None:
                with closing(
                    open_read_only(self.data_path / "calibration.sqlite")
                ) as conn:
                    cursor = conn.execute(
                        "SELECT * FROM TimsCalibration "
                        "WHERE CalibrationState = ? AND Id = ?",
                        (state_id, row_id),
                    )
                    row = cursor.fetchone()
                    columns = [d[0] for d in cursor.description]
            else:
                conn = self._database()
                if row_id is None:
                    cursor = conn.execute("SELECT * FROM TimsCalibration ORDER BY Id")
                else:
                    cursor = conn.execute(
                        "SELECT * FROM TimsCalibration WHERE Id = ?", (row_id,)
                    )
                row = cursor.fetchone()
                columns = [d[0] for d in cursor.description]
        except sqlite3.Error as e:
            logger.debug(f"No TimsCalibration row: {e}")
            return None
        if row is None:
            return None
        by_name = dict(zip(columns, row))
        coefficients = [
            float("nan") if by_name[name] is None else float(by_name[name])
            for name in columns
            if name.startswith("C") and name[1:].isdigit()
        ]
        calibration: Dict[str, Any] = {"coefficients": coefficients}
        if by_name.get("ModelType") is not None:
            calibration["model_type"] = int(by_name["ModelType"])
        calibration["frame_id"] = int(frame_id)
        if state_id is not None:
            calibration["stored_in"] = "calibration.sqlite"
            calibration["calibration_state_id"] = int(state_id)
        else:
            calibration["stored_in"] = "analysis.tdf"
        if mapping:
            calibration["n_frame_calibrations"] = len(set(mapping.values()))
        compensation = self._pressure_compensation(mapping)
        if compensation is not None:
            calibration["pressure_compensation"] = compensation
        return calibration

    def _pressure_compensation(
        self, mapping: Dict[int, Tuple[Optional[int], int]]
    ) -> Optional[str]:
        """Whether the 1/K0 of this file allow for the tunnel pressure.

        With no recalibrated state applied, ``"per_frame"`` when the library
        was asked for its own correction (:meth:`_pressure_is_correctable`)
        and ``"none"`` when it was not. With a state applied its rows decide
        (:meth:`_state_compensation`). ``None`` when that cannot be told.

        Args:
            mapping: The row each frame takes
                (:meth:`_frame_tims_calibrations`).
        """
        if not mapping:
            return None
        if all(state_id is None for state_id, _ in mapping.values()):
            return "per_frame" if self._pressure_corrected else "none"
        try:
            return self._state_compensation(mapping)
        except (
            sqlite3.Error,
            KeyError,
            TypeError,
            ValueError,
            OverflowError,
        ) as e:
            logger.debug(f"Could not tell the pressure compensation: {e}")
            return None

    def _state_compensation(
        self, mapping: Dict[int, Tuple[Optional[int], int]]
    ) -> Optional[str]:
        """What the applied state's rows do to the analysis database's.

        ``"none"`` when they leave every one as it was, which needs no
        pressure; ``"per_frame"`` when they follow each frame's pressure
        (:func:`rows_follow_pressure`); ``None`` for anything else, such as
        a new mobility calibration.
        """
        conn = self._database()
        names = [
            str(column[1])
            for column in conn.execute("PRAGMA table_info(TimsCalibration)")
            if str(column[1])[:1] == "C" and str(column[1])[1:].isdigit()
        ]
        # The names are the database's own column names, C0, C1, ...
        query = f"SELECT Id, ModelType, {', '.join(names)} FROM TimsCalibration"  # nosec B608
        stored = {int(row[0]): row[1:] for row in conn.execute(query)}
        state_id = next(iter(mapping.values()))[0]
        with closing(open_read_only(self.data_path / "calibration.sqlite")) as cal:
            applied = {
                int(row[0]): row[1:]
                for row in cal.execute(
                    f"{query} WHERE CalibrationState = ?", (state_id,)
                )
            }
        frames = conn.execute(
            "SELECT Id, TimsCalibration FROM Frames ORDER BY Id"
        ).fetchall()
        before = np.array([stored[int(row)] for _, row in frames], dtype=np.float64)
        after = np.array(
            [applied[mapping[int(frame)][1]] for frame, _ in frames], dtype=np.float64
        )
        if np.array_equal(before, after, equal_nan=True):
            return "none"
        scaled = np.array(
            [False, *(name in _PRESSURE_SCALED_COEFFICIENTS for name in names)]
        )
        divisors = self._pressure_divisors()
        if divisors is not None and rows_follow_pressure(
            before, after, divisors, scaled
        ):
            return "per_frame"
        return None

    #: Whether the library was asked to correct 1/K0 for the tunnel pressure.
    _pressure_corrected: bool = False

    def _pressure_divisors(self) -> Optional[NDArray[np.float64]]:
        """What the pressure compensation divides by, per frame in ``Id`` order.

        From the frame's own pressure and the reference its polarity has in
        ``CalibrationInfo``; NaN for a frame that lacks either. ``None``
        when the file does not hold them at all. Read once, on a connection
        of its own: the answer is needed before the library opens the file.
        """
        if not hasattr(self, "_pressure_divisors_read"):
            self._pressure_divisors_read: Optional[NDArray[np.float64]] = None
            try:
                with closing(open_read_only(self.db_path)) as conn:
                    self._pressure_divisors_read = read_pressure_divisors(conn)
            except (
                sqlite3.Error,
                OSError,
                TypeError,
                ValueError,
                OverflowError,
            ) as e:
                logger.debug(f"Could not read the tunnel pressures: {e}")
        return self._pressure_divisors_read

    def _pressure_is_correctable(self) -> bool:
        """Whether to ask the library to correct 1/K0 for the tunnel pressure.

        Only with ``use_recalibrated_state``, and only when every frame has
        a usable pressure and its polarity a reference
        (:func:`pressure_correction_is_sound`). The answer needs no library,
        so a ``metadata_only`` reader describes what a conversion does.
        """
        if self.file_type != "tdf" or not self.use_recalibrated_state:
            return False
        return pressure_correction_is_sound(self._pressure_divisors())

    def _warn_of_uncorrected_mobility(self) -> None:
        """Say why 1/K0 stays uncorrected when the pressure record is flawed.

        Silent when a state is applied (its rows are taken as they are) and
        when the option turned the correction off.
        """
        if self.file_type != "tdf" or not self.use_recalibrated_state:
            return
        states = {state_id for state_id, _ in self._frame_tims_calibrations().values()}
        flaw = pressure_record_flaw(self._pressure_divisors())
        if states == {None} and flaw is not None:
            logger.warning(
                f"1/K0 is not corrected for the TIMS tunnel pressure: {flaw}. It "
                "can differ by a few percent from the 1/K0 of a corrected run."
            )

    def _frames_corrected_apart(self) -> bool:
        """Whether the library corrects frames of one row by different amounts.

        Never with a state applied: the library then takes the state's rows
        as they are, whatever correction it was asked for.
        """
        states = {state_id for state_id, _ in self._frame_tims_calibrations().values()}
        if not self._pressure_corrected or states != {None}:
            return False
        divisors = self._pressure_divisors()
        return divisors is not None and bool(np.ptp(divisors) > 0.0)

    def _frame_tims_calibrations(self) -> Dict[int, Tuple[Optional[int], int]]:
        """``frame id -> (state id, TimsCalibration Id)`` the library applies.

        From the applied ``calibration.sqlite`` state's
        ``TimsCalibrationMapping`` when a state is applied, the state id
        then set; from ``Frames.TimsCalibration`` of the analysis database
        otherwise, the state id ``None``. Empty when neither can be read.
        Read once.
        """
        cached: Optional[Dict[int, Tuple[Optional[int], int]]] = getattr(
            self, "_tims_calibration_map", None
        )
        if cached is not None:
            return cached
        mapping: Dict[int, Tuple[Optional[int], int]] = {}
        state_id = (self._calibration_metadata or {}).get("calibration_id")
        try:
            if state_id is not None:
                with closing(
                    open_read_only(self.data_path / "calibration.sqlite")
                ) as conn:
                    rows = conn.execute(
                        "SELECT FrameId, TimsCalibrationId FROM "
                        "TimsCalibrationMapping WHERE CalibrationState = ?",
                        (int(state_id),),
                    ).fetchall()
                mapping = {int(f): (int(state_id), int(t)) for f, t in rows}
            else:
                rows = (
                    self._database()
                    .execute("SELECT Id, TimsCalibration FROM Frames")
                    .fetchall()
                )
                mapping = {int(f): (None, int(t)) for f, t in rows if t is not None}
        except (sqlite3.Error, TypeError, ValueError) as e:
            logger.debug(f"Could not read which TIMS calibration each frame takes: {e}")
            mapping = {}
            self._tims_calibration_map_unread = True
        self._tims_calibration_map = mapping
        return mapping

    def _mobility_calibrated_per_frame(self) -> bool:
        """Whether 1/K0 differs between frames at one scan number.

        It does when the frames take more than one TIMS calibration row, or
        when they share one and the library corrects each for its own tunnel
        pressure (:meth:`_frames_corrected_apart`).

        Then each frame's scans are turned into 1/K0 by the library for
        that frame, as its m/z already are, rather than through the axis
        of the first frame. Real acquisitions do this: the
        ``calibration.sqlite`` state of a MALDI timsTOF run maps its frames
        to hundreds of rows, and on one 713-frame run a frame's 1/K0 sat
        up to 9e-4 (about three scans) from the first frame's. With one
        row and no such correction, every frame's 1/K0 equals the axis,
        which is then used as is.

        Also True when which rows the frames take cannot be told: the
        library applied a state Thyra could not identify, or the mapping
        could not be read. Converting each frame through the library is
        exact whatever the rows are; assuming one row is not.
        """
        flag: Optional[bool] = getattr(self, "_per_frame_mobility", None)
        if flag is None:
            mapping = self._frame_tims_calibrations()
            flag = bool(
                len(set(mapping.values())) > 1
                or not getattr(self, "_applied_calibration_known", True)
                or getattr(self, "_tims_calibration_map_unread", False)
                or self._frames_corrected_apart()
            )
            self._per_frame_mobility = flag
        return flag

    def _frame_mobility_values(
        self, frame_id: int, values: NDArray[np.float64], n_axis: int
    ) -> NDArray[np.float64]:
        """The 1/K0 of each scan of ``frame_id``: its own when frames differ.

        ``values`` (the axis) when 1/K0 is the same in every frame
        (:meth:`_mobility_calibrated_per_frame`); otherwise the library's
        conversion for this frame, over the same ``n_axis`` scans.
        """
        if not self._mobility_calibrated_per_frame():
            return values
        sdk, handle = self._library("Converting scans to 1/K0")
        return sdk.scannum_to_oneoverk0(
            handle, int(frame_id), np.arange(n_axis, dtype=np.float64)
        )

    def get_mobility_value_range(self) -> Optional[Tuple[float, float]]:
        """The 1/K0 the points can take, over every frame's own calibration.

        The axis values when 1/K0 is the same in every frame
        (:meth:`_mobility_calibrated_per_frame`). When it is not, a frame's
        ramp sits a little off the first frame's, so the range is widened to
        the first and last scan of every frame read, each frame's own last scan (``NumScans - 1``):
        the library extrapolates past a frame's ramp, to below zero at
        twice its length. 1/K0 is monotonic in the scan number, so the two
        ends bound the frame. The heatmap and the grid then bin no frame's
        points past their edge. Read once; three consumers ask.
        """
        cached: Optional[Tuple[float, float]] = getattr(
            self, "_mobility_value_range", None
        )
        if cached is not None:
            return cached
        span = super().get_mobility_value_range()
        if span is not None and self._mobility_calibrated_per_frame():
            span = self._per_frame_value_range(span)
        self._mobility_value_range = span
        return span

    def _per_frame_value_range(self, span: Tuple[float, float]) -> Tuple[float, float]:
        """``span`` widened to the first and last scan of every frame converted.

        The frames are the ones the conversion reads: the selected region's,
        else those ``MaldiFrameInfo`` places, else every frame. A frame the
        library cannot calibrate is left out of the range, as the frame
        iterators leave it out of the tables, rather than stopping the run.
        """
        sdk = getattr(self, "sdk", None)
        if sdk is None or not self.handle:
            return span
        rows = self._database().execute("SELECT Id, NumScans FROM Frames").fetchall()
        wanted: Optional[set] = self._region_frame_ids
        if wanted is None:
            placed = self._get_maldi_frame_ids()
            wanted = None if placed is None else set(placed)
        lower, upper = span
        tally = DropTally(logger, "frames whose 1/K0 range could not be read")
        n_seen = 0
        for frame_id, num_scans in rows:
            if num_scans is None or int(num_scans) < 1:
                continue
            if wanted is not None and int(frame_id) not in wanted:
                continue
            n_seen += 1
            ends = np.array([0.0, float(int(num_scans) - 1)], dtype=np.float64)
            try:
                edges = sdk.scannum_to_oneoverk0(self.handle, int(frame_id), ends)
            except SDKError as e:
                tally.drop(f"frame {frame_id}", e)
                continue
            lower = min(lower, float(np.min(edges)))
            upper = max(upper, float(np.max(edges)))
        tally.summarise(n_seen)
        return lower, upper

    # ------------------------------------------------------------------
    # Fragmentation
    #
    # ``Frames.MsMsType`` says whether a frame fragmented anything: 0 is a
    # survey scan, everything else is MS2 of some flavour. Which table
    # carries the precursor detail depends on the flavour -- PASEF frames
    # (type 8) list one row per isolation window in ``PasefFrameMsMsInfo``;
    # DIA frames (type 9: diaPASEF, and the MALDI iprm-PASEF runs measured,
    # D95) name a window group in ``DiaFrameMsMsInfo`` whose windows are listed
    # in ``DiaFrameMsMsWindows``; single-precursor frames (type 2) carry one
    # row per frame in ``FrameMsMsInfo``.
    # ------------------------------------------------------------------

    @property
    def has_precursor_spectra(self) -> bool:
        """True only when the schedule can be split by scan number.

        The same conditions :meth:`iter_precursor_spectra` checks before
        it will run, so the predicate and the iterator cannot disagree. An
        MS1 TDF reports a schedule with no windows, which is describable
        but not separable.
        """
        return self._separable_schedule() is not None

    def _separable_schedule(self) -> Optional[FragmentationSchedule]:
        """The schedule, when every frame can be split by its scan numbers.

        That needs mobility-resolved windows that do not overlap, and the
        same windows in every frame. A file that varies -- survey frames
        among the fragment ones, or DIA window groups that take turns --
        would have its frames cut by windows they never isolated: a survey
        frame's MS1 ions split into "precursors" by scan range. The
        converter refuses such a file before it asks (``demultiplex_
        refusal``); this keeps a direct caller from getting those spectra.
        """
        if self.file_type != "tdf":
            return None
        schedule = self.get_fragmentation()
        if schedule is None or not schedule.windows:
            return None
        if not all(w.is_mobility_resolved for w in schedule.windows):
            return None
        if not schedule.constant_across_pixels or windows_overlap(schedule.windows):
            return None
        if self._screened_scans:
            # A window the screen left out still occupies its scans (#498).
            return None
        return schedule

    def get_fragmentation(self) -> Optional[FragmentationSchedule]:
        """The precursor schedule of the acquisition, or ``None``.

        ``None`` for any file whose ``Frames`` table has no ``MsMsType``
        column: that is "cannot tell", not "MS1". Read once and cached --
        the schedule is a property of the method, and on every MALDI file
        measured so far it is identical at every pixel.

        Asked of TSF as well as TDF. ``MsMsType`` and ``FrameMsMsInfo``
        are TSF tables too, and a TSF acquisition that fragments
        something said so all along; gating the question on TDF meant a
        single-precursor TSF run reported no fragmentation at all, which
        reads as "MS1" to anyone who does not know the gate was there.
        What stays TDF-only is :attr:`has_precursor_spectra`, and with it
        the demultiplexed sibling table: separating precursors needs the
        mobility scan ranges, which only PASEF and DIA frames record.
        """
        if not self._fragmentation_read:
            self._fragmentation = self._build_fragmentation()
            self._fragmentation_read = True
        return self._fragmentation

    def _selected_frames(self, column: str) -> Tuple[str, Tuple[int, ...]]:
        """A ``WHERE`` clause keeping the frames of the selected region.

        Empty when every region is converted, so a file without
        ``MaldiFrameInfo`` is asked exactly what it was asked before.
        Under ``region=`` the schedule is judged on the frames the store
        holds, as the mixed-level check already was (issue #496).

        The queries that splice this clause in are marked ``nosec B608``:
        the clause names a column of Thyra's own choosing, and the region
        number is a bound parameter.

        Args:
            column: The frame id column of the table being filtered.

        Returns:
            The clause, with a leading space, and its parameters.
        """
        if self._selected_region is None:
            return "", ()
        return (
            f" WHERE {column} IN "  # nosec B608
            "(SELECT Frame FROM MaldiFrameInfo WHERE RegionNumber = ?)",
            (self._selected_region,),
        )

    def _build_fragmentation(self) -> Optional[FragmentationSchedule]:
        where, params = self._selected_frames("Id")
        try:
            conn = self._database()
            rows = conn.execute(
                f"SELECT MsMsType, COUNT(*) FROM Frames{where} GROUP BY MsMsType",  # nosec B608
                params,
            ).fetchall()
        except sqlite3.OperationalError as e:
            logger.debug(f"Frames has no MsMsType column: {e}")
            return None
        counts = {int(kind): int(n) for kind, n in rows if kind is not None}
        if not counts:
            return None

        source = f"bruker_{self.file_type}"
        msms_frames = sum(n for kind, n in counts.items() if kind != 0)
        if msms_frames == 0:
            return FragmentationSchedule(ms_level=1, source=source)

        # A file holding both survey and fragment frames has no single
        # schedule per pixel, whatever the precursor tables say. Kept that
        # way on purpose: the precursor split cuts every frame by the
        # windows' scan ranges, and a survey frame isolated nothing.
        mixed = counts.get(0, 0) > 0
        if mixed:
            logger.info(
                "The acquisition holds %d survey frames among %d fragment "
                "frames; the precursor schedule is recorded as varying.",
                counts[0],
                msms_frames,
            )
        windows = self._isolation_windows(msms_frames)
        return FragmentationSchedule(
            ms_level=2,
            windows=windows[0],
            constant_across_pixels=windows[1] and not mixed,
            dissociation_accession=(
                COLLISION_INDUCED_DISSOCIATION_ACCESSION if windows[0] else None
            ),
            source=source,
        )

    def _isolation_windows(
        self, msms_frames: int
    ) -> Tuple[Tuple[IsolationWindow, ...], bool]:
        """The distinct isolation windows, and whether every frame has them all.

        Grouped rather than read per frame: on the files measured so far a
        scheduled method repeats the same windows at every pixel, so the
        distinct set *is* the schedule, and its per-window frame count is
        what proves the repetition.

        Three sources, asked in this order: ``PasefFrameMsMsInfo`` (one
        row per window per frame), the DIA tables (each frame names a
        window group in ``DiaFrameMsMsInfo``; ``DiaFrameMsMsWindows`` lists
        the group's windows), and ``FrameMsMsInfo`` (one precursor per
        frame, no scan range). Acquisition software writes all of these
        tables and leaves the unused ones empty, so the first one with
        rows is the one the frames use. A DIA scan range is read like a
        PASEF one, ``[ScanNumBegin, ScanNumEnd)``: adjacent windows of one
        group share their boundary scan number, which only a half-open
        range allows.
        """

        def pasef_window(row: Tuple[Any, ...]) -> IsolationWindow:
            return IsolationWindow.from_full_width(
                float(row[0]),
                _optional_float(row[1]),
                collision_energy=_optional_float(row[2]),
                scan_begin=_optional_int(row[3]),
                scan_end=_optional_int(row[4]),
            )

        where, params = self._selected_frames("Frame")
        dia_where, _ = self._selected_frames("i.Frame")
        for query, build in (
            (
                "SELECT IsolationMz, IsolationWidth, CollisionEnergy, "  # nosec B608
                "ScanNumBegin, ScanNumEnd, COUNT(DISTINCT Frame) "
                f"FROM PasefFrameMsMsInfo{where} GROUP BY IsolationMz, "
                "IsolationWidth, CollisionEnergy, ScanNumBegin, ScanNumEnd "
                "ORDER BY IsolationMz, ScanNumBegin DESC",
                pasef_window,
            ),
            (
                "SELECT w.IsolationMz, w.IsolationWidth, w.CollisionEnergy, "  # nosec B608
                "w.ScanNumBegin, w.ScanNumEnd, COUNT(DISTINCT i.Frame) "
                "FROM DiaFrameMsMsWindows w JOIN DiaFrameMsMsInfo i "
                f"ON i.WindowGroup = w.WindowGroup{dia_where} "
                "GROUP BY w.IsolationMz, w.IsolationWidth, w.CollisionEnergy, "
                "w.ScanNumBegin, w.ScanNumEnd "
                "ORDER BY w.IsolationMz, w.ScanNumBegin DESC",
                pasef_window,
            ),
            (
                "SELECT TriggerMass, IsolationWidth, CollisionEnergy, "  # nosec B608
                f"COUNT(DISTINCT Frame) FROM FrameMsMsInfo{where} "
                "GROUP BY TriggerMass, IsolationWidth, CollisionEnergy "
                "ORDER BY TriggerMass",
                lambda row: IsolationWindow.from_full_width(
                    float(row[0]),
                    _optional_float(row[1]),
                    collision_energy=_optional_float(row[2]),
                ),
            ),
        ):
            try:
                conn = self._database()
                rows = conn.execute(query, params).fetchall()
            except sqlite3.OperationalError:
                continue
            if not rows:
                continue
            # The first table with rows is the one the frames use (D37),
            # whatever its rows hold; a NULL target is screened, and
            # counted, like any other target that is no m/z.
            usable = [row for row in rows if _usable_window_row(row)]
            if len(usable) < len(rows):
                logger.warning(
                    "%d of %d isolation windows hold a target that is not a "
                    "finite m/z above 0, a negative or non-finite width, a "
                    "non-finite collision energy, or a scan range that does "
                    "not ascend from 0; they are left out of the precursor "
                    "schedule",
                    len(rows) - len(usable),
                    len(rows),
                )
            self._screened_scans = [
                scans
                for scans in (_scan_range(row) for row in rows if row not in usable)
                if scans is not None
            ]
            if self._screened_scans:
                # Their scans still hold the ions they isolated. Splitting
                # by the windows that are left would leave those ions in no
                # precursor: an approximation, which D2 refuses.
                logger.warning(
                    "%d of the windows left out still occupy a mobility scan "
                    "range; the fragments are not split by precursor, so no "
                    "demultiplexed MS/MS table is written",
                    len(self._screened_scans),
                )
            if not usable:
                # This is the table the frames use, so the next one is not
                # asked: it is empty, and its emptiness would read as "no
                # table carries a precursor".
                return (), True
            rows = usable
            windows = tuple(build(row) for row in rows)
            everywhere = all(int(row[-1]) == msms_frames for row in rows)
            if not everywhere:
                logger.info(
                    "The isolation windows are not identical at every frame; "
                    "the precursor schedule is recorded as varying."
                )
            return windows, everywhere

        logger.info(
            "Frames are marked MS/MS but none of PasefFrameMsMsInfo, "
            "DiaFrameMsMsWindows and FrameMsMsInfo carries a precursor; "
            "recording the level only."
        )
        return (), True

    def iter_mobility_spectra(self) -> Generator[
        Tuple[
            Tuple[int, int, int],
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
        ],
        None,
        None,
    ]:
        """Every ``(m/z, 1/K0, intensity)`` point of each TDF frame, unbinned.

        One ``tims_read_scans_v2`` over the full ramp per frame (the frame
        id passed as-is), ``tims_index_to_mz`` on the frame's unique
        digitizer indices only, and the scan number of each pair turned
        into 1/K0 as the library gives it for that frame: ``values[scan]``
        of :meth:`get_mobility_axis` when the frames share one calibration
        row, the frame's own conversion when they do not. Points come out
        ordered by scan, then by index; the three arrays are parallel.
        Same frames, same order and same coordinates as
        :meth:`iter_spectra`, which keeps yielding the summed spectrum.

        Raises:
            NotImplementedError: On a TSF file, which has no mobility.
            SDKError: When the Bruker library is not loaded.
        """
        if self.file_type != "tdf":
            raise NotImplementedError(
                "Only a TDF (TIMS engaged) acquisition carries an ion mobility "
                "dimension; this is a TSF file"
            )
        self._library("Reading mobility spectra")
        values, n_axis = self._mobility_values()

        tally = DropTally(logger, "frames whose mobility scans could not be read")
        n_seen = 0
        for frame_id, coords in self._iter_frames():
            n_seen += 1
            try:
                frame = TdfFrameScans(self, frame_id, coords)
                points = self._mobility_points_from(frame, values, n_axis)
            except ConversionRefused:
                raise
            except Exception as e:
                tally.drop(f"frame {frame_id}", e)
                continue
            if points is not None:
                yield coords, points[0], points[1], points[2]
        tally.summarise(n_seen)

    def _mobility_values(self) -> Tuple[NDArray[np.float64], int]:
        """The per-scan 1/K0 values and their count, for the point cloud."""
        axis = self.get_mobility_axis()
        if axis is None or axis.values is None:
            raise SDKError("The per-scan 1/K0 axis is not available")
        return axis.values, int(axis.values.size)

    def _indexed_mobility_points_from(
        self,
        frame: "TdfFrameScans",
        values: NDArray[np.float64],
        n_axis: int,
    ) -> Optional[
        Tuple[
            NDArray[np.float64],
            NDArray[np.int64],
            NDArray[np.float64],
            NDArray[np.float64],
        ]
    ]:
        """One frame's points as ``(unique m/z, index of each point, 1/K0, intensity)``.

        The one derivation behind :meth:`iter_mobility_spectra`, the
        frame record's ``mobility_points`` and its indexed view:
        ``tims_index_to_mz`` on the frame's unique indices only, the scan
        number of each pair turned into the frame's 1/K0
        (:meth:`_frame_mobility_values`, which is ``values`` itself when
        the frames share one calibration row). The m/z of the
        points is left as ``unique_mz[inverse]`` rather than expanded,
        because a consumer that maps m/z onto an axis can map the unique
        values once and gather -- a TDF frame carries about three fifths
        as many unique indices as points. ``None`` when the frame holds
        no points (or none above the intensity threshold).
        """
        if frame.indices.size == 0:
            return None
        scans = frame.scans
        if int(scans.max()) >= n_axis and not self._mobility_scan_overflow_warned:
            self._mobility_scan_overflow_warned = True
            logger.warning(
                "Frame %d has scan numbers beyond the %d-scan mobility "
                "axis; they are clipped to the last scan's 1/K0",
                frame.frame_id,
                n_axis,
            )
        inverse = frame.inverse
        mobility = np.take(
            self._frame_mobility_values(frame.frame_id, values, n_axis),
            scans,
            mode="clip",
        )
        intensities = frame.intensities.astype(np.float64)
        kept = self._kept_indices(frame)
        if kept is not None:
            keep = kept[inverse]
            inverse, mobility, intensities = (
                inverse[keep],
                mobility[keep],
                intensities[keep],
            )
        if inverse.size == 0:
            return None
        return frame.unique_mz, inverse, mobility, intensities

    def _mobility_points_from(
        self,
        frame: "TdfFrameScans",
        values: NDArray[np.float64],
        n_axis: int,
    ) -> Optional[Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]]:
        """One frame's ``(m/z, 1/K0, intensity)`` points, the indexed view expanded.

        ``None`` when the frame holds no points (or none above the
        intensity threshold).
        """
        indexed = self._indexed_mobility_points_from(frame, values, n_axis)
        if indexed is None:
            return None
        unique_mz, inverse, mobility, intensities = indexed
        return unique_mz[inverse], mobility, intensities

    def _precursor_scan_map(
        self, windows: Tuple[IsolationWindow, ...]
    ) -> NDArray[np.int64]:
        """``scan -> window index``, ``-1`` where no window isolated anything.

        The whole demultiplexer, precomputed once: the windows own
        disjoint scan ranges, so which precursor a point belongs to is a
        lookup on its scan number rather than a search. Sized to cover
        the longest ramp in the file as well as the last window, so
        ``np.take(..., mode="clip")`` cannot fold a real scan onto a
        window it does not belong to.
        """
        n_scans = max(
            self._mobility_ramp()[0],
            max(int(w.scan_end or 0) for w in windows),
        )
        scan_map = np.full(n_scans, -1, dtype=np.int64)
        for index, window in enumerate(windows):
            begin, end = window.scan_begin, window.scan_end
            if begin is None or end is None:
                raise ValueError(
                    f"Isolation window {index} carries no mobility scan range"
                )
            scan_map[int(begin) : int(end)] = index
        return scan_map

    def iter_precursor_spectra(self) -> Generator[
        Tuple[
            Tuple[int, int, int],
            int,
            NDArray[np.float64],
            NDArray[np.float64],
        ],
        None,
        None,
    ]:
        """One fragment spectrum per (pixel, precursor), not per pixel.

        A PASEF or DIA frame isolates several precursors, each in its own slice
        of the mobility ramp, and :meth:`iter_spectra` sums the whole
        frame into one spectrum -- so that spectrum holds fragments of
        every precursor at once. This yields them apart: for each frame,
        one ``tims_read_scans_v2`` over the full ramp (the frame id
        passed as-is), then the points of each isolation window picked
        out by ``ScanNumBegin <= scan < ScanNumEnd`` and summed per
        digitizer index, exactly as the summed spectrum sums the whole
        ramp.

        The split is a filter, not an estimate: the windows are disjoint,
        so every point belongs to exactly one precursor or to none, and
        nothing is shared out or apportioned. A window with no points in
        a frame is not yielded.

        Yields ``((x, y, z), window_index, mzs, intensities)``, where
        ``window_index`` is the position of the precursor in
        ``get_fragmentation().windows`` and ``mzs`` is ascending.

        Raises:
            NotImplementedError: On a TSF file, or when the acquisition
                has no mobility-resolved precursor schedule to split on.
            SDKError: When the Bruker library is not loaded.
        """
        if self.file_type != "tdf":
            raise NotImplementedError(
                "Only a TDF (TIMS engaged) acquisition separates its "
                "precursors by mobility; this is a TSF file"
            )
        schedule = self.get_fragmentation()
        if schedule is None or not schedule.windows:
            raise NotImplementedError(
                "This acquisition reports no isolation windows; there is "
                "nothing to demultiplex"
            )
        if not all(w.is_mobility_resolved for w in schedule.windows):
            raise NotImplementedError(
                "The isolation windows carry no mobility scan range, so the "
                "precursors cannot be separated by scan number"
            )
        if not schedule.constant_across_pixels or windows_overlap(schedule.windows):
            raise NotImplementedError(
                "The isolation windows are not the same in every frame, or "
                "they overlap, so a frame cannot be split by scan number alone"
            )
        self._library("Splitting a frame by precursor")

        scan_map = self._precursor_scan_map(schedule.windows)
        n_windows = len(schedule.windows)
        tally = DropTally(logger, "frames whose precursor scans could not be read")
        n_seen = 0
        for frame_id, coords in self._iter_frames():
            n_seen += 1
            try:
                frame = TdfFrameScans(self, frame_id, coords)
            except ConversionRefused:
                raise
            except Exception as e:
                tally.drop(f"frame {frame_id}", e)
                continue
            for window_index, mzs, intensities in self._precursor_spectra_from(
                frame, scan_map, n_windows
            ):
                yield coords, window_index, mzs, intensities
        tally.summarise(n_seen)

    def _precursor_context(self) -> Optional[Tuple[NDArray[np.int64], int]]:
        """``(scan -> window map, window count)``, or ``None`` when not separable.

        The frame record's precursor view uses this where
        :meth:`iter_precursor_spectra` would have raised: a record of a
        frame that cannot be split simply has no precursor spectra.
        """
        schedule = self._separable_schedule()
        if schedule is None:
            return None
        if self._precursor_scan_map_cache is None:
            self._precursor_scan_map_cache = (
                self._precursor_scan_map(schedule.windows),
                len(schedule.windows),
            )
        return self._precursor_scan_map_cache

    def _precursor_spectra_from(
        self,
        frame: "TdfFrameScans",
        scan_map: NDArray[np.int64],
        n_windows: int,
    ) -> List[Tuple[int, NDArray[np.float64], NDArray[np.float64]]]:
        """One frame's fragment spectra, one per precursor with points.

        The one derivation behind :meth:`iter_precursor_spectra` and the
        frame record's ``precursor_spectra``. Sums over each window's
        scans per digitizer index, every window at once: the mobility
        dimension is collapsed inside the window, the way the summed
        spectrum collapses it over the whole ramp. One bincount over
        (window, index) keys instead of one pass over the frame per
        window.
        """
        if frame.indices.size == 0:
            return []
        unique_mz = frame.unique_mz
        inverse = frame.inverse
        intensities = frame.intensities.astype(np.float64)
        window_of_point = np.take(scan_map, frame.scans, mode="clip")
        isolated = window_of_point >= 0
        n_unique = int(frame.unique_indices.size)
        sums = np.bincount(
            window_of_point[isolated] * n_unique + inverse[isolated],
            weights=intensities[isolated],
            minlength=n_windows * n_unique,
        ).reshape(n_windows, n_unique)
        kept = self._kept_indices(frame)
        if kept is not None:
            sums[:, ~kept] = 0.0
        out: List[Tuple[int, NDArray[np.float64], NDArray[np.float64]]] = []
        for window_index in np.flatnonzero(sums.any(axis=1)).tolist():
            window_intensities = sums[window_index]
            nonzero = np.flatnonzero(window_intensities)
            out.append((window_index, unique_mz[nonzero], window_intensities[nonzero]))
        return out

    def _kept_indices(self, frame: "TdfFrameScans") -> Optional[NDArray[np.bool_]]:
        """Which of the frame's unique indices the intensity threshold keeps.

        ``None`` without a threshold. The one test every table applies
        (D34): an index is kept when its intensity summed over the whole
        ramp reaches the threshold, so a mobility point or a window sum is
        kept exactly when its peak in the scan-summed spectrum is. Under
        ``scan_sum`` the tables then add up to each other exactly; the
        vendor centroid is a different spectrum and never did.
        """
        if self._intensity_threshold is None:
            return None
        return frame.index_sums >= self._intensity_threshold

    # ------------------------------------------------------------------
    # One read per frame for every table (design decision D5)
    # ------------------------------------------------------------------

    @property
    def has_frame_scans(self) -> bool:
        """True for a TDF file read through the library: one raw read serves every table."""
        return (
            self.file_type == "tdf"
            and getattr(self, "sdk", None) is not None
            and bool(self.handle)
        )

    def iter_frame_scans(self) -> Generator["TdfFrameScans", None, None]:
        """Every frame as a :class:`TdfFrameScans`: one ``tims_read_scans_v2`` each.

        Same frames, same order and same coordinates as
        :meth:`iter_spectra`; a frame whose read fails is logged and
        skipped, as the iterators skip it. See
        :mod:`thyra.core.frames`.
        """
        if not self.has_frame_scans:
            raise NotImplementedError(
                "Frame records need a TDF file read through the Bruker library"
            )
        tally = DropTally(logger, "frames whose scans could not be read")
        n_seen = 0
        for frame_id, coords in self._iter_frames():
            n_seen += 1
            try:
                frame = TdfFrameScans(self, frame_id, coords)
            except Exception as e:
                tally.drop(f"frame {frame_id}", e)
                continue
            yield frame
        tally.summarise(n_seen)

    def _get_maldi_frame_ids(self) -> Optional[List[int]]:
        """Get sorted frame IDs from MaldiFrameInfo table.

        Returns actual frame IDs rather than assuming sequential 1..N,
        which is necessary for .d files with non-contiguous frame IDs
        (e.g., files split by region from a multi-region acquisition).

        Returns:
            Sorted list of frame IDs, or None if MaldiFrameInfo is unavailable.
        """
        try:
            cursor = self._database().cursor()
            cursor.execute("SELECT Frame FROM MaldiFrameInfo ORDER BY Frame")
            rows = cursor.fetchall()
            if rows:
                return [int(row[0]) for row in rows]
            return None
        except sqlite3.OperationalError:
            return None

    def _get_frame_count(self) -> int:
        """Get the total number of frames (respects region filtering)."""
        if self._frame_count is None:
            if self._region_frame_ids is not None:
                self._frame_count = len(self._region_frame_ids)
            else:
                self._frame_count = _get_frame_count(self.db_path)

        return self._frame_count

    def _get_coordinate_offsets(self) -> Optional[Tuple[int, int, int]]:
        """Get coordinate offsets from metadata for normalization."""
        if self._coordinate_offsets is None:
            essential_metadata = self.get_essential_metadata()
            self._coordinate_offsets = essential_metadata.coordinate_offsets

        return self._coordinate_offsets

    def _get_frame_coordinates_cached(
        self,
        frame_id: int,
        coordinate_offsets: Optional[Tuple[int, int, int]] = None,
    ) -> Optional[Tuple[int, int, int]]:
        """Get normalized coordinates for a specific frame using persistent connection.

        This avoids opening new SQLite connections for every frame.

        Args:
            frame_id: Frame ID to look up
            coordinate_offsets: Optional coordinate offsets for normalization

        Returns:
            Tuple of normalized (x, y, z) coordinates (0-based), or None if not
            found
        """
        try:
            cursor = self._database().cursor()

            # Check if this is MALDI data
            try:
                result = self._frame_position(cursor, frame_id)
                if result:
                    # A position or region number that is text, NULL or
                    # not a whole number places the frame nowhere: it is
                    # skipped and counted with the other frames without
                    # coordinates, where int() used to cut 100.9999999
                    # onto pixel 100 (#527). The same rule as _WHOLE, so
                    # the region map holds exactly these frames.
                    x, y = whole_number(result[0]), whole_number(result[1])
                    if x is None or y is None or whole_number(result[2]) is None:
                        return None
                    # Apply coordinate offsets if provided (Bruker-specific
                    # normalization)
                    if coordinate_offsets:
                        offset_x, offset_y, offset_z = coordinate_offsets
                        return (x - offset_x, y - offset_y, 0)
                    else:
                        return (x, y, 0)
            except sqlite3.OperationalError:
                # No MALDI table, use generated coordinates
                pass

            # For non-MALDI data, generate coordinates (simple sequential
            # mapping)
            return (frame_id - 1, 0, 0)

        except Exception as e:
            logger.warning(f"Error getting coordinates for frame {frame_id}: {e}")
            return None

    def _frame_position(
        self, cursor: sqlite3.Cursor, frame_id: int
    ) -> Optional[Tuple[Any, ...]]:
        """:func:`_frame_position_row`, fetched for a run of frames at a time.

        The frame loop asks in rising order, and one query for the next
        thousand frames costs little more than one for a single frame.
        """
        first, stop, rows = self._position_run
        if not first <= frame_id < stop:
            first, stop = frame_id, frame_id + _POSITIONS_AT_ONCE
            rows = _frame_position_rows(cursor, first, stop)
            self._position_run = (first, stop, rows)
        return rows.get(frame_id)

    def get_frame_id_by_coordinates(self, x: int, y: int, z: int = 0) -> Optional[int]:
        """Get frame ID for given coordinates.

        Args:
            x: X coordinate (0-based)
            y: Y coordinate (0-based)
            z: Z coordinate (0-based, default 0 for 2D data)

        Returns:
            Frame ID if found, None otherwise
        """
        try:
            # Adjust coordinates by offsets if needed
            offsets = self._get_coordinate_offsets()
            if offsets:
                x_offset, y_offset, z_offset = offsets
                x += x_offset
                y += y_offset
                z += z_offset

            with closing(open_read_only(self.db_path)) as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT Frame FROM MaldiFrameInfo WHERE "
                    "XIndexPos = ? AND YIndexPos = ?",
                    (x, y),
                )
                result = cursor.fetchone()
                if result:
                    return int(result[0])
                return None

        except Exception as e:
            logger.warning(
                f"Error getting frame ID for coordinates ({x}, {y}, {z}): {e}"
            )
            return None

    def get_spectrum_by_coordinates(
        self, x: int, y: int, z: int = 0
    ) -> Optional[Tuple[NDArray[np.float64], NDArray[np.float64]]]:
        """Get spectrum data for given coordinates.

        Args:
            x: X coordinate (0-based)
            y: Y coordinate (0-based)
            z: Z coordinate (0-based, default 0 for 2D data)

        Returns:
            Tuple of (mz_array, intensity_array) if found, None otherwise
        """
        frame_id = self.get_frame_id_by_coordinates(x, y, z)
        if frame_id is None:
            return None

        try:
            mzs, intensities = self._read_frame_spectrum(frame_id)

            # Apply intensity threshold filtering if configured
            mzs, intensities = self._apply_intensity_filter(mzs, intensities)

            if mzs.size > 0 and intensities.size > 0:
                return mzs, intensities
            return None

        except Exception as e:
            logger.warning(f"Error reading spectrum for frame {frame_id}: {e}")
            return None

    def _read_frame_spectrum(self, frame_id: int) -> Tuple[NDArray, NDArray]:
        """Read one frame, directly for a TSF or through the SDK.

        The frame id is the 1-based ``Frames.Id`` and is handed to the SDK
        unchanged. ``NumPeaks`` sizes the buffer; for TDF the frame's
        ``NumScans`` is required so the whole mobility ramp is read.
        """
        if getattr(self, "_tsf", None) is not None:
            return cast(TsfBlocks, self._tsf).read(frame_id)
        buffer_size_hint = self._num_peaks_cache.get(frame_id)
        num_scans = self._frame_num_scans(frame_id) if self.file_type == "tdf" else None
        sdk, handle = self._library()
        mzs, intensities = sdk.read_spectrum(
            handle,
            frame_id,
            buffer_size_hint=buffer_size_hint,
            num_scans=num_scans,
        )
        return mzs, intensities

    def _frame_num_scans(self, frame_id: int) -> int:
        """``Frames.NumScans`` for one frame, from the preload or the database."""
        cached = self._num_scans_cache.get(frame_id)
        if cached is not None:
            return cached
        conn = self._database()
        row = conn.execute(
            "SELECT NumScans FROM Frames WHERE Id = ?", (frame_id,)
        ).fetchone()
        if row is None or row[0] is None:
            raise DataError(
                f"Frame {frame_id} has no NumScans entry in the Frames table"
            )
        num_scans = int(row[0])
        self._num_scans_cache[frame_id] = num_scans
        return num_scans

    def _preload_frame_num_peaks(self) -> Dict[int, int]:
        """Preload per-frame NumPeaks (and NumScans for TDF) at initialization.

        NumPeaks gives the SDK an exact buffer size, which avoids the
        retry loop that used to pin a core. For TDF it counts the
        ``(index, scan)`` pairs across the whole mobility ramp -- on real
        imaging runs routinely above 65,535 per frame -- and is only an
        upper bound on the summed spectrum's length, so it must not be
        treated as a count of the peaks that reach the store.

        For TDF the same query also fills ``_num_scans_cache``: every
        frame read needs its ``NumScans`` to cover the full ramp.

        When region filtering is active, only frames in the selected
        region are cached.

        Returns:
            Dictionary mapping frame_id -> NumPeaks for frames with peaks.
        """
        is_tdf = self.file_type == "tdf"
        query = (
            "SELECT Id, NumPeaks, NumScans FROM Frames ORDER BY Id"
            if is_tdf
            else "SELECT Id, NumPeaks, NULL FROM Frames ORDER BY Id"
        )
        try:
            with closing(open_read_only(self.db_path)) as conn:
                cursor = conn.cursor()
                cursor.execute(query)

                num_peaks_cache: Dict[int, int] = {}
                empty_count = 0

                for frame_id, num_peaks, num_scans in cursor.fetchall():
                    # Skip frames not in selected region
                    if (
                        self._region_frame_ids is not None
                        and frame_id not in self._region_frame_ids
                    ):
                        continue

                    if is_tdf and num_scans is not None:
                        self._num_scans_cache[int(frame_id)] = int(num_scans)

                    if num_peaks is not None and num_peaks > 0:
                        num_peaks_cache[int(frame_id)] = int(num_peaks)
                    else:
                        empty_count += 1

                if empty_count:
                    logger.debug(
                        f"{empty_count} frames report no peaks; they are read "
                        "without a buffer hint"
                    )
                logger.debug(
                    f"Cached NumPeaks for {len(num_peaks_cache)} frames"
                    + (
                        f" and NumScans for {len(self._num_scans_cache)}"
                        if is_tdf
                        else ""
                    )
                )
                return num_peaks_cache

        except Exception as e:
            logger.warning(f"Failed to preload frame info: {e}")
            logger.info("Will use fallback retry logic for spectrum reading")
            return {}  # Empty cache triggers fallback behavior

    def close(self) -> None:
        """Close all resources and connections.

        This method is idempotent - safe to call multiple times.
        """
        # Skip if already closed
        if getattr(self, "_closed", False):
            logger.debug("Resources already closed, skipping")
            return

        logger.debug("Closing Bruker reader")

        self._tsf = None
        try:
            # Close SDK handle
            sdk = getattr(self, "sdk", None)
            handle = getattr(self, "handle", None)
            if handle and sdk is not None:
                sdk.close_file(handle)
                self.handle = None

            # Close database connection
            if hasattr(self, "conn") and self.conn:
                self.conn.close()
                self.conn = None

            # Mark as closed
            self._closed = True

            logger.info("Successfully closed all resources")

        except Exception as e:
            logger.error(f"Error during cleanup: {e}")
            # Even if there's an error, mark as closed to prevent repeated attempts
            self._closed = True

    @property
    def shape(self) -> Tuple[int, int, int]:
        """Get spatial dimensions (pixel grid) from metadata extractor.

        Note: This is the spatial pixel grid, not the mass axis
        dimensions.
        Mass axis interpolation to common m/z values is handled during
        conversion.

        Returns:
            Tuple of (x_pixels, y_pixels, z_pixels) spatial dimensions
        """
        essential_metadata = self.get_essential_metadata()
        return essential_metadata.dimensions

    @property
    def mass_range(self) -> Tuple[float, float]:
        """Get mass range from metadata extractor.

        Note: This is the acquisition mass range, not the final
        interpolated axis.
        The actual common mass axis for interpolation is built from all
        unique m/z values.

        Returns:
            Tuple of (min_mass, max_mass) in m/z units
        """
        essential_metadata = self.get_essential_metadata()
        return essential_metadata.mass_range

    def __repr__(self) -> str:
        """String representation of the reader.

        The frame count can refuse now (an unreadable database is no
        longer reported as zero frames), and a ``__repr__`` that raises
        replaces a useful traceback with a confusing one -- this is
        called from debuggers and from logging of other failures. So the
        refusal is shown here rather than propagated.
        """
        try:
            frames: object = self._get_frame_count()
        except ConversionRefused:
            frames = "unreadable"
        return (
            f"BrukerReader(path={self.data_path}, "
            f"type={self.file_type.upper()}, "
            f"frames={frames})"
        )

    @property
    def mis_metadata(self) -> Dict[str, Any]:
        """Get parsed .mis metadata for optical alignment."""
        return self._mis_metadata

    def _parse_mis_alignment(self) -> Dict[str, Any]:
        """Parse .mis file for optical alignment if available.

        Uses BrukerFolderStructure to find the .mis file in the parent
        folder hierarchy, then parses it for area definitions and
        teaching points.

        Returns:
            Dictionary of parsed .mis metadata, empty if no .mis found

        Raises:
            ConversionRefused: If the .mis found is a document defusedxml
                refuses. Deliberately not caught: this runs in ``__init__``
                before ``_select_region``, and the areas it would have
                filled are what resolves ``--region <name>``, so swallowing
                it turned a refused file into "no such region" naming a
                region list that was empty for a reason nobody was told.
        """
        self._mis_found = False
        try:
            mis_path = self.get_teaching_points_file()
        except (ValueError, OSError):
            # Folder structure analysis can fail for non-standard paths.
            # Scoped to this one call on purpose: ConversionRefused is a
            # ValueError, and parse_mis_file below must not land here.
            return {}

        if mis_path is None:
            return {}

        logger.info(f"Found .mis file for optical alignment: {mis_path.name}")
        metadata = parse_mis_file(mis_path)
        self._mis_found = True

        if metadata.get("areas"):
            logger.info(
                f"Parsed {len(metadata['areas'])} area definitions " f"from .mis file"
            )
        return metadata

    def _build_positions_from_db(self) -> List[Dict[str, Any]]:
        """Build position list from MaldiFrameInfo for alignment.

        Creates position dictionaries compatible with the alignment module
        by querying raster coordinates and region numbers from the database.

        For single-region .d files on multi-region slides, the RegionNumber
        column is often 0 regardless of which area on the slide was acquired.
        In this case, we parse the SpotName column (format R{nn}X{nnn}Y{nnn})
        to recover the true region number from the original acquisition.

        Returns:
            List of position dicts with region, raster_x, raster_y keys.
            Empty list if no .mis areas are available.
        """
        if not self._mis_metadata.get("areas"):
            return []

        n_areas = len(self._mis_metadata["areas"])
        positions = self._query_maldi_frame_positions()

        if positions:
            self._log_position_summary(positions, n_areas)

        return positions

    def _query_maldi_frame_positions(self) -> List[Dict[str, Any]]:
        """Query MaldiFrameInfo for raster positions with SpotName fallback."""
        positions: List[Dict[str, Any]] = []
        spot_region_re = re.compile(r"^R(\d+)")

        try:
            cursor = self._database().cursor()
            use_spotname = False
            try:
                cursor.execute(
                    "SELECT XIndexPos, YIndexPos, RegionNumber, SpotName "  # nosec B608
                    f"FROM MaldiFrameInfo WHERE {_WHOLE}"
                )
                use_spotname = True
            except sqlite3.OperationalError:
                cursor.execute(
                    "SELECT XIndexPos, YIndexPos, RegionNumber "  # nosec B608
                    f"FROM MaldiFrameInfo WHERE {_WHOLE}"
                )

            for row in cursor.fetchall():
                x, y, region = row[0], row[1], row[2]
                if use_spotname and row[3]:
                    m = spot_region_re.match(str(row[3]))
                    if m and int(m.group(1)) != int(region):
                        region = int(m.group(1))
                positions.append(
                    {"region": int(region), "raster_x": int(x), "raster_y": int(y)}
                )
        except sqlite3.OperationalError as e:
            logger.warning(f"Could not query positions for alignment: {e}")

        return positions

    def _log_position_summary(
        self, positions: List[Dict[str, Any]], n_areas: int
    ) -> None:
        """Log summary of queried positions and region-to-area mapping."""
        unique_regions = sorted(set(p["region"] for p in positions))
        logger.info(
            f"Built {len(positions)} positions from MaldiFrameInfo "
            f"for optical alignment "
            f"(regions: {unique_regions}, areas in .mis: {n_areas})"
        )
        if len(unique_regions) == 1 and n_areas > 1:
            rid = unique_regions[0]
            if rid < n_areas:
                area_name = self._mis_metadata["areas"][rid].get("name", f"Area {rid}")
                logger.info(f"Single region {rid} will align to Area '{area_name}'")
            else:
                logger.warning(
                    f"Region {rid} exceeds number of areas "
                    f"({n_areas}). Alignment may be incorrect."
                )

    @staticmethod
    def _planned_grid(cursor: Any) -> Optional[Tuple[int, int, int, int]]:
        """``(first X, first Y, width, height)`` of the raster the run planned.

        GlobalMetadata's ImagingArea bounds are the planned raster, not the
        acquired one: on runs that stopped early they span every row the
        Area holds, and their width times height is the spot count the
        FlexImaging info file planned. The lattice fit uses it to place a
        run that did not fill its Area (D59). Whole-run bounds, also when
        one region is selected: they cover every Area.
        """
        # Exact ints, and an empty or NULL value is no value (#520).
        bounds = imaging_area_bounds(cursor)
        try:
            min_x = bounds["ImagingAreaMinXIndexPos"]
            max_x = bounds["ImagingAreaMaxXIndexPos"]
            min_y = bounds["ImagingAreaMinYIndexPos"]
            max_y = bounds["ImagingAreaMaxYIndexPos"]
        except KeyError:
            return None
        if max_x < min_x or max_y < min_y:
            return None
        return min_x, min_y, max_x - min_x + 1, max_y - min_y + 1

    def _build_header_alignment(self) -> Dict[str, Any]:
        """Build header dict with first_raster offsets for alignment.

        The first_raster_x/y values must match the coordinate offsets used
        by BrukerMetadataExtractor so that transform_point() correctly
        de-normalizes 0-based raster coordinates back to originals.

        When a specific region is selected, uses per-region minimums from
        MaldiFrameInfo. Otherwise uses global ImagingArea from GlobalMetadata,
        key by key, and the smallest frame position for a key that is
        missing, empty or NULL -- the extractor's rule. Taking (0, 0) for a
        missing key put every polygon off the raster (#520).

        Returns:
            Dictionary with first_raster_x and first_raster_y keys.
            Empty dict if no .mis areas are available.
        """
        if not self._mis_metadata.get("areas"):
            return {}

        try:
            cursor = self._database().cursor()

            if self._selected_region is not None:
                # Per-region: use actual min from the selected region's frames
                # This matches BrukerMetadataExtractor's per-region offsets
                cursor.execute(
                    "SELECT MIN(XIndexPos), MIN(YIndexPos) "  # nosec B608
                    f"FROM MaldiFrameInfo WHERE RegionNumber = ? AND {_WHOLE}",
                    (self._selected_region,),
                )
                result = cursor.fetchone()
                if result and result[0] is not None and result[1] is not None:
                    header: Dict[str, Any] = {
                        "first_raster_x": int(result[0]),
                        "first_raster_y": int(result[1]),
                    }
                else:
                    return {}
            else:
                # Global: ImagingArea from GlobalMetadata, else the frames'.
                bounds = imaging_area_bounds(cursor)
                cursor.execute(
                    "SELECT MIN(XIndexPos), MIN(YIndexPos) FROM MaldiFrameInfo "  # nosec B608
                    f"WHERE {_WHOLE}"
                )
                frames = cursor.fetchone() or (None, None)
                first_x = bounds.get("ImagingAreaMinXIndexPos", frames[0])
                first_y = bounds.get("ImagingAreaMinYIndexPos", frames[1])
                if first_x is None or first_y is None:
                    return {}
                header = {
                    "first_raster_x": int(first_x),
                    "first_raster_y": int(first_y),
                }

            logger.info(
                f"Alignment offsets: first_raster=("
                f"{header['first_raster_x']}, "
                f"{header['first_raster_y']})"
            )
            planned = self._planned_grid(cursor)
            if planned is not None:
                header["planned_grid"] = planned
            return header
        except (sqlite3.OperationalError, TypeError) as e:
            logger.warning(f"Could not get alignment offsets: {e}")

        return {}

    @property
    def n_spectra(self) -> int:
        """Return the total number of spectra in the dataset.

        Returns:
            Total number of frames (efficient implementation using cached
            frame count)
        """
        return self._get_frame_count()

    def get_total_peak_count(self) -> int:
        """Get total number of peaks across all spectra from NumPeaks cache.

        This is very fast as NumPeaks data is cached from the database at
        initialization.

        Returns:
            Total number of peaks across all spectra
        """
        if not self._num_peaks_cache:
            logger.warning("NumPeaks cache not available, cannot get exact count")
            return 0

        total = sum(self._num_peaks_cache.values())
        if self.file_type == "tdf":
            logger.info(
                f"Total (index, scan) pairs from NumPeaks cache: {total:,}; an "
                "upper bound on the summed spectra, since TDF NumPeaks counts "
                "every mobility scan separately"
            )
        else:
            logger.info(f"Total peak count from NumPeaks cache: {total:,}")
        return total

    def __del__(self) -> None:
        """Destructor to ensure cleanup."""
        try:
            self.close()
        except Exception as e:
            logger.debug(
                f"Error during cleanup in destructor: {e}"
            )  # Log but don't raise during destruction

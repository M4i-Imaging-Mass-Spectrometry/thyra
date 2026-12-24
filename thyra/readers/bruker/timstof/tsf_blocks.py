"""Line spectra of a TSF file, read without Bruker's library.

A TSF acquisition is an SQLite database, ``analysis.tsf``, and a binary
file, ``analysis.tsf_bin``. ``Frames.TimsId`` is the byte offset of a
frame's block in the binary file. A block starts with two little-endian
32-bit numbers, the length of the whole block and that of its first part.
The first part follows them, a zstd frame holding the line spectrum:
``NumPeaks`` 64-bit digitiser indices, then ``NumPeaks`` 32-bit
intensities. The second part, the profile spectrum, is not read.

An index becomes an m/z through the constants the acquisition stores. For
calibration model 1::

    t   = index * DigitizerTimebase + DigitizerDelay
    t   = C0 + sqrt(1e12 / C1) * s + C2 * s**2 + C3 * s**3
    m/z = s**2 - C4

The analysis database holds one set of constants and the temperatures they
were determined at, so ``C1`` and ``C2`` are first corrected to the
frame's own temperatures. ``calibration.sqlite`` holds a set per frame,
which needs no correction.

Nothing here guesses: a file that departs from the above in any way that
is checked raises :class:`UnsupportedTsf` on opening, and the caller reads
it with Bruker's library instead. Model 2 is such a file. Model 1's
equation is about 1 ppm off on it, which is small enough to go unnoticed
and too much to store. D99 in ``docs/design-decisions.md`` has the
measurements.
"""

import logging
import os
import sqlite3
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from typing import Any, Deque, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import zstandard
from numpy.typing import NDArray

from ....utils.bruker_exceptions import DataError
from ..vendor_db import open_read_only

logger = logging.getLogger(__name__)

Spectrum = Tuple[NDArray[np.float64], NDArray[np.float32]]

#: Bytes of ``analysis.tsf_bin`` one task reads and unpacks.
BATCH_BYTES = 16 * 1024 * 1024
#: Spectra one task reads at most, however small they are.
BATCH_SPECTRA = 2048
#: Threads that read ahead. Unpacking releases the interpreter lock; past
#: four, measured, the threads mostly wait for each other.
READ_THREADS = max(1, min(4, os.cpu_count() or 1))

#: Spectra calibrated at once, so that the arrays stay in the CPU cache.
_CALIBRATED_AT_ONCE = 32
#: ``GlobalMetadata`` a file has to state for its blocks to be the ones
#: described above. The one compression type seen in a TSF is 3.
_EXPECTED_METADATA = {
    "TimsCompressionType": "3",
    "HasLineSpectra": "1",
    "HasLineSpectraPeakWidth": "0",
}
_HEADER_BYTES = 8
_BYTES_PER_PEAK = 12
#: Bytes after a line spectrum that are read along rather than skipped.
_READ_THROUGH = 64 * 1024


class UnsupportedTsf(Exception):
    """The file is not one this module can read exactly; says why."""


class TsfBlocks:
    """The line spectra of one ``.d`` folder, by ``Frames.Id``.

    Holds no open file, so it needs no closing and can be shared between
    threads.
    """

    def __init__(self, data_path: Path, state_id: Optional[int]):
        """Read where every spectrum is and how it is calibrated.

        Args:
            data_path: The ``.d`` folder.
            state_id: The ``CalibrationState.Id`` of ``calibration.sqlite``
                to apply, or ``None`` for the analysis database's own
                calibration.

        Raises:
            UnsupportedTsf: When the spectra cannot be read exactly.
        """
        self._bin_path = Path(data_path) / "analysis.tsf_bin"
        try:
            self._file_bytes = self._bin_path.stat().st_size
            with closing(open_read_only(Path(data_path) / "analysis.tsf")) as conn:
                _check_metadata(conn)
                frames = _frames(conn)
                constants = _analysis_constants(conn, frames)
        except (OSError, sqlite3.Error) as e:
            raise UnsupportedTsf(f"it could not be read ({e})") from e
        if state_id is not None:
            constants = _state_constants(
                Path(data_path) / "calibration.sqlite", state_id, frames[:, 0]
            )
        self._row_of: Dict[int, int] = {
            int(frame): row for row, frame in enumerate(frames[:, 0])
        }
        self._offsets = frames[:, 1].astype(np.int64)
        self._num_peaks = frames[:, 2].astype(np.int64)
        self._timebase = constants[:, 0]
        self._shift = constants[:, 1] - constants[:, 2]
        self._slope = np.sqrt(1e12 / constants[:, 3])
        self._curve = constants[:, 4:6]
        self._mass_offset = constants[:, 6]
        self._ends = self._block_ends()
        self._stops = self._read_stops()
        self._try_one()

    def _block_ends(self) -> NDArray[np.int64]:
        """Where each block can end at most: at the next one, or the file."""
        filled = np.flatnonzero(self._num_peaks)
        starts = np.unique(self._offsets[filled])
        if starts.size and (
            starts[0] < 0 or starts[-1] + _HEADER_BYTES > self._file_bytes
        ):
            raise UnsupportedTsf("a frame points outside analysis.tsf_bin")
        following = np.append(starts[1:], self._file_bytes)
        ends = np.zeros_like(self._offsets)
        ends[filled] = following[np.searchsorted(starts, self._offsets[filled])]
        return ends

    def _read_stops(self) -> NDArray[np.int64]:
        """Where to stop reading a block: after its line spectrum at the latest.

        The room up to the next block can hold a long profile spectrum, or
        frames the database does not list. Up to :data:`_READ_THROUGH` of
        it is read along, since that is quicker than skipping it.
        """
        # What zstd can make of so many bytes at worst (ZSTD_COMPRESSBOUND).
        raw = self._num_peaks * _BYTES_PER_PEAK
        longest = _HEADER_BYTES + raw + (raw >> 8) + 1024
        length = self._ends - self._offsets
        return self._offsets + np.where(
            length <= longest + _READ_THROUGH, length, longest
        )

    def _try_one(self) -> None:
        """Read the first filled spectrum, to see that the layout is as described."""
        filled = np.flatnonzero(self._num_peaks)
        if not filled.size:
            return
        try:
            mzs, _ = self._read_rows(filled[:1])[0]
        except DataError as e:
            raise UnsupportedTsf(str(e)) from e
        if not np.all(np.diff(mzs) > 0) or not np.all(np.isfinite(mzs)):
            raise UnsupportedTsf("its first spectrum does not decode to rising m/z")

    def read(self, frame_id: int) -> Spectrum:
        """One frame's m/z and intensities.

        Raises:
            DataError: When the frame does not exist or its block is damaged.
        """
        row = self._row_of.get(int(frame_id))
        if row is None:
            raise DataError(f"Frame {frame_id} is not in the Frames table")
        return self._read_rows(np.array([row]))[0]

    def stream(
        self, frame_ids: Sequence[int], threads: int = READ_THREADS
    ) -> Iterator[Tuple[int, Union[Spectrum, Exception]]]:
        """Every frame's spectrum in the order asked for, read ahead by threads.

        A frame that cannot be read comes with its exception instead of a
        spectrum, so that one damaged block costs one spectrum.
        """
        batches = self._batches(frame_ids)
        waiting: Deque[
            Tuple[Sequence[int], Future[List[Union[Spectrum, Exception]]]]
        ] = deque()
        pool = ThreadPoolExecutor(threads, thread_name_prefix="tsf")
        try:
            for batch in batches:
                waiting.append((batch, pool.submit(self._read_each, batch)))
                if len(waiting) > threads:
                    done, future = waiting.popleft()
                    yield from zip(done, future.result())
            while waiting:
                done, future = waiting.popleft()
                yield from zip(done, future.result())
        finally:
            # Also reached when the consumer stops early.
            pool.shutdown(wait=True, cancel_futures=True)

    def _batches(self, frame_ids: Sequence[int]) -> Iterator[List[int]]:
        """``frame_ids`` cut into tasks of a bounded size, order kept."""
        batch: List[int] = []
        size = 0
        for frame_id in frame_ids:
            row = self._row_of.get(int(frame_id))
            if row is not None:
                size += int(self._stops[row] - self._offsets[row])
            batch.append(int(frame_id))
            if size >= BATCH_BYTES or len(batch) >= BATCH_SPECTRA:
                yield batch
                batch, size = [], 0
        if batch:
            yield batch

    def _read_each(self, frame_ids: Sequence[int]) -> List[Union[Spectrum, Exception]]:
        """The spectra of one task; one by one when they fail together."""
        rows = [self._row_of.get(frame_id) for frame_id in frame_ids]
        if None not in rows:
            try:
                return list(self._read_rows(np.array(rows, dtype=np.int64)))
            except Exception as e:
                logger.debug(f"Reading {len(rows)} spectra one by one after: {e}")
        results: List[Union[Spectrum, Exception]] = []
        for frame_id in frame_ids:
            try:
                results.append(self.read(frame_id))
            except Exception as e:  # any of them, or the frames after it are lost
                results.append(e)
        return results

    def _read_rows(self, rows: NDArray[np.int64]) -> List[Spectrum]:
        """The spectra at these rows of the frame list."""
        counts = self._num_peaks[rows]
        at = np.concatenate(([0], np.cumsum(counts)))
        indices = np.empty(at[-1], dtype=np.float64)
        intensities = np.empty(at[-1], dtype=np.float32)
        filled = np.flatnonzero(counts)
        if filled.size:
            blocks = self._unpacked(rows[filled])
            for position, k in enumerate(filled.tolist()):
                block, n = blocks[position], int(counts[k])
                here = slice(at[k], at[k + 1])
                indices[here] = np.frombuffer(block, "<f8", n)
                intensities[here] = np.frombuffer(block, "<f4", n, 8 * n)
        for k in range(0, rows.size, _CALIBRATED_AT_ONCE):
            part = rows[k : k + _CALIBRATED_AT_ONCE]
            here = slice(at[k], at[k + part.size])
            indices[here] = self._to_mz(indices[here], part, counts[k : k + part.size])
        return [
            (indices[a:b], intensities[a:b])
            for a, b in zip(at[:-1].tolist(), at[1:].tolist())
        ]

    def _unpacked(self, rows: NDArray[np.int64]) -> Any:
        """The unpacked line spectra at these rows, none of them empty."""
        data, starts = self._raw(rows)
        head = data[starts[:, None] + np.arange(_HEADER_BYTES)]
        whole, line = np.ascontiguousarray(head).view("<u4").astype(np.int64).T
        if (
            np.any(line == 0)
            or np.any(_HEADER_BYTES + line > whole)
            or np.any(whole > self._ends[rows] - self._offsets[rows])
            or np.any(_HEADER_BYTES + line > self._stops[rows] - self._offsets[rows])
        ):
            raise DataError("a block of analysis.tsf_bin states an impossible length")
        segments = np.stack((starts + _HEADER_BYTES, line), axis=1)
        expected = self._num_peaks[rows] * _BYTES_PER_PEAK
        try:
            return zstandard.ZstdDecompressor().multi_decompress_to_buffer(
                zstandard.BufferWithSegments(
                    memoryview(data), segments.astype("=u8").tobytes()
                ),
                decompressed_sizes=expected.astype("=u8").tobytes(),
                threads=1,
            )
        except (zstandard.ZstdError, ValueError) as e:
            raise DataError(
                f"a block of analysis.tsf_bin does not unpack to its NumPeaks ({e})"
            ) from e

    def _raw(
        self, rows: NDArray[np.int64]
    ) -> Tuple[NDArray[np.uint8], NDArray[np.int64]]:
        """The rows' blocks in one array, and where each starts in it.

        Blocks that follow each other in the file are read in one go.
        """
        begin, end = self._offsets[rows], self._stops[rows]
        lengths = end - begin
        starts = np.concatenate(([0], np.cumsum(lengths)))
        data = np.empty(starts[-1], dtype=np.uint8)
        runs = np.flatnonzero(np.append(True, begin[1:] != end[:-1]))
        view = memoryview(data)
        try:
            with open(self._bin_path, "rb", buffering=0) as file:
                for first, stop in zip(runs, np.append(runs[1:], rows.size)):
                    file.seek(int(begin[first]))
                    _fill(file, view[int(starts[first]) : int(starts[stop])])
        except OSError as e:
            raise DataError(f"analysis.tsf_bin could not be read ({e})") from e
        return data, starts[:-1]

    def _to_mz(
        self,
        indices: NDArray[np.float64],
        rows: NDArray[np.int64],
        counts: NDArray[np.int64],
    ) -> NDArray[np.float64]:
        """Calibration model 1 for the peaks of a few spectra."""
        time = indices * np.repeat(self._timebase[rows], counts)
        time += np.repeat(self._shift[rows], counts)
        slope = np.repeat(self._slope[rows], counts)
        root = time / slope
        curve = self._curve[rows]
        if curve.any():
            square, cube = np.repeat(curve, counts, axis=0).T
            # Newton's method. The curve terms are a small correction to a
            # straight line, so it settles after two or three rounds.
            for _ in range(4):
                excess = root * (slope + root * (square + root * cube)) - time
                root -= excess / (slope + root * (2 * square + root * 3 * cube))
        mz: NDArray[np.float64] = root * root
        mz -= np.repeat(self._mass_offset[rows], counts)
        return mz


def _fill(file, view: memoryview) -> None:
    """Read exactly ``len(view)`` bytes; an unbuffered read may return fewer."""
    done = 0
    while done < len(view):
        got = file.readinto(view[done:])
        if not got:
            raise DataError("analysis.tsf_bin ends inside a spectrum")
        done += got


def _check_metadata(conn: sqlite3.Connection) -> None:
    """Refuse a file that does not state the block layout read here."""
    stated = dict(conn.execute("SELECT Key, Value FROM GlobalMetadata"))
    for key, value in _EXPECTED_METADATA.items():
        if str(stated.get(key)) != value:
            raise UnsupportedTsf(f"its {key} is {stated.get(key)}, not {value}")


def _numbers(rows: List[Tuple], columns: int, what: str) -> NDArray[np.float64]:
    """The rows as numbers, refusing NULL and text."""
    try:
        table = np.array(rows, dtype=np.float64).reshape(len(rows), columns)
    except (TypeError, ValueError) as e:
        raise UnsupportedTsf(f"{what} holds a value that is not a number") from e
    if not np.isfinite(table).all():
        raise UnsupportedTsf(f"{what} holds a value that is not a number")
    return table


def _frames(conn: sqlite3.Connection) -> NDArray[np.float64]:
    """``Id, TimsId, NumPeaks, T1, T2, MzCalibration`` of every frame.

    Offsets stay exact as 64-bit floats up to 2**53 bytes.
    """
    rows = conn.execute(
        "SELECT Id, TimsId, NumPeaks, T1, T2, MzCalibration FROM Frames ORDER BY Id"
    ).fetchall()
    if not rows:
        raise UnsupportedTsf("it has no frames")
    frames = _numbers(rows, 6, "the Frames table")
    if (frames[:, 1:3] < 0).any():
        raise UnsupportedTsf("the Frames table holds a negative offset or count")
    return frames


def _analysis_constants(
    conn: sqlite3.Connection, frames: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Each frame's timebase, delay and C0..C4 from the analysis database."""
    rows = conn.execute(
        "SELECT Id, ModelType, DigitizerTimebase, DigitizerDelay, T1, T2, dC1, dC2, "
        "C0, C1, C2, C3, C4 FROM MzCalibration ORDER BY Id"
    ).fetchall()
    used = set(frames[:, 5].astype(np.int64).tolist())
    rows = [row for row in rows if row[0] in used]
    if len(rows) != len(used):
        raise UnsupportedTsf("a frame names a calibration that is not there")
    _check_model({row[1] for row in rows})
    table = _numbers(rows, 13, "the MzCalibration table")
    own = table[np.searchsorted(table[:, 0], frames[:, 5])]
    drift = own[:, 6] * (own[:, 4] - frames[:, 3])
    drift += own[:, 7] * (own[:, 5] - frames[:, 4])
    factor = 1 + drift / 1e6
    constants = own[:, [2, 3, 8, 9, 10, 11, 12]]
    constants[:, 3] *= factor
    constants[:, 4] /= factor
    return _usable(constants)


def _state_constants(
    path: Path, state_id: int, frame_ids: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Each frame's timebase, delay and C0..C4 from ``calibration.sqlite``."""
    try:
        with closing(open_read_only(path)) as conn:
            rows = conn.execute(
                "SELECT p.FrameId, c.ModelType, d.DigitizerTimebase, "
                "d.DigitizerDelay, c.C0, c.C1, c.C2, c.C3, c.C4 "
                "FROM FrameMzCalibrationMapping p "
                "JOIN FrameMzCalibration c ON c.Id = p.FrameMzCalibrationId "
                "AND c.CalibrationState = p.CalibrationState "
                "JOIN DigitizerConstants d ON d.CalibrationState = p.CalibrationState "
                "WHERE p.CalibrationState = ? ORDER BY p.FrameId",
                (state_id,),
            ).fetchall()
    except sqlite3.Error as e:
        raise UnsupportedTsf(f"calibration.sqlite could not be read ({e})") from e
    _check_model({row[1] for row in rows})
    table = _numbers(rows, 9, "calibration.sqlite")
    if not np.array_equal(table[:, 0], frame_ids):
        raise UnsupportedTsf(
            f"calibration state {state_id} does not cover exactly its frames"
        )
    return _usable(table[:, 2:])


def _check_model(models: set) -> None:
    """Refuse any calibration model but 1."""
    others = sorted(str(model) for model in models if model != 1)
    if others:
        raise UnsupportedTsf(
            f"its m/z calibration is model {', '.join(others)}, and only model 1 "
            "has a published equation"
        )


def _usable(constants: NDArray[np.float64]) -> NDArray[np.float64]:
    """The constants, refused when the equation cannot be solved with them."""
    if np.any(constants[:, 0] <= 0) or np.any(constants[:, 3] <= 0):
        raise UnsupportedTsf("its m/z calibration has an impossible constant")
    return constants

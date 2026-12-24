"""A small TSF acquisition, written from the description in ``tsf_blocks``.

Every peak is planted at a known m/z, and its digitiser index is worked
out by running calibration model 1 forwards. A reader that is right gives
the planted m/z back.
"""

import sqlite3
import struct
from contextlib import closing
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import zstandard

TIMEBASE, DELAY = 0.2, 40577.0
#: C0..C4, with every term of the equation in use.
CONSTANTS = (310.0, 154380.0, -0.004, 1e-6, 0.002)
#: Temperatures of the calibration, and its ppm per degree.
T1_REF, T2_REF, DC1, DC2 = 25.0, 23.0, 30.0, -12.0

Spectra = List[Tuple[np.ndarray, np.ndarray]]


def index_of(mz: np.ndarray, constants, factor: float = 1.0) -> np.ndarray:
    """The digitiser index at which model 1 puts each m/z."""
    c0, c1, c2, c3, c4 = constants
    root = np.sqrt(mz + c4)
    time = c0 + np.sqrt(1e12 / (c1 * factor)) * root
    time += c2 / factor * root**2 + c3 * root**3
    return (time - DELAY) / TIMEBASE


def temperatures(frame: int) -> Tuple[float, float]:
    """The two temperatures frame ``frame`` was measured at."""
    return T1_REF + 0.1 * frame, T2_REF - 0.05 * frame


def factor_of(frame: int) -> float:
    """The correction of C1 for that frame's temperatures."""
    t1, t2 = temperatures(frame)
    return 1 + (DC1 * (T1_REF - t1) + DC2 * (T2_REF - t2)) / 1e6


def planted_spectra(n: int = 12, seed: int = 0) -> Spectra:
    """``n`` spectra of rising m/z; the fifth is empty."""
    rng = np.random.default_rng(seed)
    spectra = []
    for i in range(n):
        size = 0 if i == 4 else int(rng.integers(20, 200))
        mz = np.sort(rng.uniform(300, 1200, size))
        spectra.append((mz, rng.uniform(1, 1e5, size).astype(np.float32)))
    return spectra


def write_tsf(
    folder: Path,
    spectra: Spectra,
    *,
    width: int = 4,
    model: int = 1,
    metadata: Optional[Dict[str, str]] = None,
    state: Optional[Tuple[float, ...]] = None,
) -> Path:
    """Write ``analysis.tsf`` and ``analysis.tsf_bin`` into ``folder``.

    Args:
        folder: The ``.d`` folder to make.
        spectra: ``(mz, intensity)`` of each frame, frame 1 first.
        width: Pixels per raster line.
        model: ``MzCalibration.ModelType`` to state.
        metadata: ``GlobalMetadata`` entries to state differently.
        state: C0..C4 of a ``calibration.sqlite`` state for every frame. The
            peaks are then planted through it, not through the analysis
            database's constants.
    """
    folder.mkdir(parents=True)
    pack = zstandard.ZstdCompressor().compress
    frames, blob = [], b""
    for i, (mz, intensity) in enumerate(spectra, start=1):
        index = (
            index_of(mz, CONSTANTS, factor_of(i))
            if state is None
            else index_of(mz, state)
        )
        line = pack(index.astype("<f8").tobytes() + intensity.astype("<f4").tobytes())
        profile = pack(b"profile, which is not read")
        size = 8 + len(line) + len(profile)
        frames.append((i, len(blob), mz.size, *temperatures(i), 1))
        blob += struct.pack("<II", size, len(line)) + line + profile
        # Real files leave gaps between some blocks.
        blob += bytes(i % 3 * 5)
    (folder / "analysis.tsf_bin").write_bytes(blob)

    stated = {
        "SchemaType": "TSF",
        "TimsCompressionType": "3",
        "HasLineSpectra": "1",
        "HasLineSpectraPeakWidth": "0",
        "MaldiApplicationType": "Imaging",
        "MzAcqRangeLower": "300.0",
        "MzAcqRangeUpper": "1200.0",
        **(metadata or {}),
    }
    with closing(sqlite3.connect(folder / "analysis.tsf")) as conn:
        conn.executescript(
            "CREATE TABLE GlobalMetadata (Key TEXT PRIMARY KEY, Value TEXT);"
            "CREATE TABLE Frames (Id INTEGER PRIMARY KEY, TimsId INTEGER, "
            "NumPeaks INTEGER, T1 REAL, T2 REAL, MzCalibration INTEGER);"
            "CREATE TABLE MzCalibration (Id INTEGER PRIMARY KEY, ModelType INTEGER, "
            "DigitizerTimebase REAL, DigitizerDelay REAL, T1 REAL, T2 REAL, "
            "dC1 REAL, dC2 REAL, C0, C1, C2, C3, C4);"
            "CREATE TABLE MaldiFrameInfo (Frame INTEGER, XIndexPos INTEGER, "
            "YIndexPos INTEGER, RegionNumber INTEGER);"
            "CREATE TABLE MaldiFrameLaserInfo (Id INTEGER PRIMARY KEY, "
            "BeamScanSizeX REAL, BeamScanSizeY REAL, SpotSize REAL);"
            "INSERT INTO MaldiFrameLaserInfo VALUES (1, 20.0, 20.0, 20.0);"
        )
        conn.executemany("INSERT INTO GlobalMetadata VALUES (?, ?)", stated.items())
        conn.executemany("INSERT INTO Frames VALUES (?, ?, ?, ?, ?, ?)", frames)
        conn.execute(
            f"INSERT INTO MzCalibration VALUES ({', '.join('?' * 13)})",
            (1, model, TIMEBASE, DELAY, T1_REF, T2_REF, DC1, DC2, *CONSTANTS),
        )
        conn.executemany(
            "INSERT INTO MaldiFrameInfo VALUES (?, ?, ?, 0)",
            [(f[0], (f[0] - 1) % width, (f[0] - 1) // width) for f in frames],
        )
        conn.commit()
    if state is not None:
        _write_state(folder, len(spectra), model, state)
    return folder


def _write_state(folder: Path, n_frames: int, model: int, constants) -> None:
    with closing(sqlite3.connect(folder / "calibration.sqlite")) as conn:
        conn.executescript(
            "CREATE TABLE CalibrationState (Id INTEGER PRIMARY KEY, Key TEXT, "
            "DateTime TEXT, Source TEXT);"
            "INSERT INTO CalibrationState VALUES (1, 'a', '2026-01-01', 'test');"
            "CREATE TABLE DigitizerConstants (CalibrationState INTEGER PRIMARY KEY, "
            "DigitizerTimebase REAL, DigitizerDelay REAL);"
            "CREATE TABLE FrameMzCalibrationMapping (CalibrationState INTEGER, "
            "FrameId INTEGER, FrameMzCalibrationId INTEGER);"
            "CREATE TABLE FrameMzCalibration (CalibrationState INTEGER, Id INTEGER, "
            "ModelType INTEGER, C0, C1, C2, C3, C4);"
        )
        conn.execute("INSERT INTO DigitizerConstants VALUES (1, ?, ?)", (0.2, DELAY))
        for i in range(1, n_frames + 1):
            conn.execute(
                "INSERT INTO FrameMzCalibrationMapping VALUES (1, ?, ?)", (i, i)
            )
            conn.execute(
                "INSERT INTO FrameMzCalibration VALUES (1, ?, ?, ?, ?, ?, ?, ?)",
                (i, model, *constants),
            )
        conn.commit()

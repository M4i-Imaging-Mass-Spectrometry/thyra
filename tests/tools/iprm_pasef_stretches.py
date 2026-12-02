"""Where the ion current of an iprm-PASEF run lies, against its scheduled windows.

The measurement behind design decision D95. It reads one Bruker ``.d`` and
prints, per precursor, how the scheduled window sits in the stretch of the
mobility ramp the quadrupole holds that precursor's m/z, and what the
current in the rest of the stretch is. Given the imzML export of the same
run, it also says which part of the ramp that export holds.

The data
--------

MassIVE MSV000097837 (doi:10.25345/C5JH3DF50, licence CC0 1.0), from
Anal. Chem. 2025, 97, 18867-18872 (doi:10.1021/acs.analchem.5c02787). D95
was measured on its three iprm-PASEF runs, downloaded from the data set's
``raw`` folder and unzipped:

- ``250321_JB182_Pen12_iPRM_precursors1.d.zip``
- ``250321_JB182_Pen12_iPRM_precursors2.d.zip``
- ``250321_JB182_Pen12_iPRM_precursors3.d.zip``

and on their imzML exports, from the data set's ``other`` folder, each with
its ``.ibd``:

- ``250321_jb182_pen12_iprm_precursors1-root mean square.imzML``
- ``250321_jb182_pen12_iprm_precursors2.imzML``
- ``250321_jb182_pen12_iprm_precursors3.imzML``

The data set's MS1 run (``250321_JB182_Pen12.d.zip``) is not used.

Usage::

    python tests/tools/iprm_pasef_stretches.py RUN.d [--export RUN.imzML]
        [--every 5] [--pixels 300] [--seed 0]

``--every 5`` reads every fifth frame for the ramp profile, as D95 did.
``--pixels`` is the number of pixels drawn at random (``--seed``) for the
comparison with the export. Nothing is written; the vendor databases are
opened read-only.

What it prints
--------------

1. The schedule: the precursor m/z and switch scans from the frame
   properties ``MSMS_Pasef_Masses`` and ``MSMS_Pasef_Triggers``, the
   windows of ``DiaFrameMsMsWindows``, and, when the method folder carries
   it, the method's 1/K0 range for each precursor.
2. Per precursor: the share of the ramp's current in its stretch, the
   share of the stretch inside the window, before it and after it, and the
   centroid of the current within 0.25 of the target m/z before the
   window and inside it (the intact precursor), with its share.
3. The current outside the windows, fitted (non-negative least squares,
   spectra on 0.02 m/z bins summed over 7 neighbouring bins) with the
   windows' own spectra: the share that matches its own window, another
   window, and none of them. Per precursor and for the run.
4. Per switch: the current in the 20 scans after it, and the share of that
   which the previous window's spectrum explains.
5. With ``--export``: per sampled pixel, the export's total against the
   raw frame's whole-ramp total and its in-window total, and the cosine of
   the summed export spectrum with the whole ramp and with the windows.
"""

from __future__ import annotations

import argparse
import struct
import sys
from contextlib import closing
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import nnls

from thyra.readers.bruker.timstof.timstof_reader import BrukerReader, TdfFrameScans
from thyra.readers.bruker.vendor_db import open_read_only

DESCRIPTION = "Where the ion current of an iprm-PASEF run lies, against its windows."

#: Width of an m/z bin for every spectrum compared here.
MZ_STEP = 0.02
#: Neighbouring bins summed before two spectra are compared, so that a
#: peak whose centroid moves by a bin or two still meets itself.
SMOOTH = 7
#: Half-width (m/z) around a target looked at for the intact precursor.
INTACT = 0.25
#: Scans after a quadrupole switch that are looked at for the previous
#: precursor's fragments: longer than the 1.65 ms switching time.
AFTER_SWITCH = 20


class Schedule(NamedTuple):
    """The run's precursors, in the order the quadrupole visits them."""

    masses: List[float]
    widths: List[float]
    switches: List[int]
    windows: List[Tuple[int, int]]
    n_scans: int
    mz_range: Tuple[float, float]
    method_k0: Dict[float, Tuple[float, float]]

    def stretch(self, k: int) -> Tuple[int, int]:
        """Scans ``[begin, end)`` over which the quadrupole holds precursor ``k``."""
        end = self.switches[k + 1] if k + 1 < len(self.switches) else self.n_scans
        return self.switches[k], end


def _frame_property(conn, ids: Dict[str, int], name: str, kind: str) -> List:
    row = conn.execute(
        "SELECT Value FROM FrameProperties WHERE Property = ? LIMIT 1", (ids[name],)
    ).fetchone()
    if row is None:
        raise SystemExit(f"The run stores no frame property {name}")
    size = struct.calcsize(kind)
    return list(struct.unpack(f"<{len(row[0]) // size}{kind}", row[0]))


def _method_k0(run: Path) -> Dict[float, Tuple[float, float]]:
    found: Dict[float, Tuple[float, float]] = {}
    for settings in sorted(run.glob("*.m/maldiPrmSettings.maldisqlite")):
        with closing(open_read_only(settings)) as conn:
            for mz, lo, hi in conn.execute(
                "SELECT IsolationMz, OneOverK0Start, OneOverK0End FROM Precursors"
            ):
                found[round(float(mz), 4)] = (float(lo), float(hi))
    return found


def read_schedule(run: Path) -> Schedule:
    """The quadrupole schedule and the windows, from the run's own tables."""
    with closing(open_read_only(run / "analysis.tdf")) as conn:
        ids = dict(conn.execute("SELECT PermanentName, Id FROM PropertyDefinitions"))
        masses = _frame_property(conn, ids, "MSMS_Pasef_Masses", "d")
        widths = _frame_property(conn, ids, "MSMS_Pasef_Resolutions", "d")
        switches = _frame_property(conn, ids, "MSMS_Pasef_Triggers", "i")
        by_mz = {
            round(float(mz), 4): (int(b), int(e))
            for b, e, mz in conn.execute(
                "SELECT ScanNumBegin, ScanNumEnd, IsolationMz FROM DiaFrameMsMsWindows"
            )
        }
        n_scans = int(conn.execute("SELECT MAX(NumScans) FROM Frames").fetchone()[0])
        meta = dict(conn.execute("SELECT Key, Value FROM GlobalMetadata"))
    windows = [by_mz[round(m, 4)] for m in masses]
    mz_range = (float(meta["MzAcqRangeLower"]) - 1, float(meta["MzAcqRangeUpper"]) + 1)
    return Schedule(
        masses, widths, switches, windows, n_scans + 1, mz_range, _method_k0(run)
    )


class Profile(NamedTuple):
    """Spectra summed over the parts of the ramp, on one m/z grid."""

    mz: NDArray[np.float64]
    before: NDArray[np.float64]  # (precursor, bin): stretch before its window
    window: NDArray[np.float64]  # (precursor, bin): inside its window
    after: NDArray[np.float64]  # (precursor, bin): stretch after its window
    switch: NDArray[np.float64]  # (switch, bin): the scans just after it
    k0: NDArray[np.float64]  # 1/K0 of every scan
    n_frames: int


def _part_of_scan(schedule: Schedule) -> Tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Per scan: its part (3 per precursor), and the switch it follows (-1 if none)."""
    part = np.full(schedule.n_scans, -1, dtype=np.int64)
    after_switch = np.full(schedule.n_scans, -1, dtype=np.int64)
    for k in range(len(schedule.masses)):
        s0, s1 = schedule.stretch(k)
        b, e = schedule.windows[k]
        part[s0:b] = 3 * k
        part[b:e] = 3 * k + 1
        part[e:s1] = 3 * k + 2
        if k > 0:
            after_switch[s0 : s0 + AFTER_SWITCH] = k - 1
    return part, after_switch


def read_profile(run: Path, schedule: Schedule, every: int) -> Profile:
    """Sum every ``every``-th frame's points into the parts of the ramp."""
    lo, hi = schedule.mz_range
    n_bins = int(np.ceil((hi - lo) / MZ_STEP))
    n_prec = len(schedule.masses)
    part, after_switch = _part_of_scan(schedule)
    parts = np.zeros(3 * n_prec * n_bins)
    switch = np.zeros(max(n_prec - 1, 1) * n_bins)
    n_frames = 0
    with BrukerReader(run, tdf_spectrum="scan_sum") as reader:
        k0 = np.asarray(reader._mobility_values()[0], dtype=np.float64)
        for i, (frame_id, coords) in enumerate(reader._iter_frames()):
            if i % every:
                continue
            frame = TdfFrameScans(reader, frame_id, coords)
            if frame.indices.size == 0:
                continue
            n_frames += 1
            scans = np.asarray(frame.scans, dtype=np.int64)
            weight = np.asarray(frame.intensities, dtype=np.float64)
            col = np.floor((frame.unique_mz[frame.inverse] - lo) / MZ_STEP)
            col = np.clip(col.astype(np.int64), 0, n_bins - 1)
            p = part[scans]
            ok = p >= 0
            parts += np.bincount(
                p[ok] * n_bins + col[ok], weights=weight[ok], minlength=parts.size
            )
            s = after_switch[scans]
            ok = s >= 0
            switch += np.bincount(
                s[ok] * n_bins + col[ok], weights=weight[ok], minlength=switch.size
            )
    parts = parts.reshape(n_prec, 3, n_bins)
    mz = lo + (np.arange(n_bins) + 0.5) * MZ_STEP
    return Profile(
        mz,
        parts[:, 0],
        parts[:, 1],
        parts[:, 2],
        switch.reshape(-1, n_bins),
        k0,
        n_frames,
    )


def _smooth(v: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.convolve(v, np.ones(SMOOTH), mode="same")


def _cosine(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    a, b = _smooth(a), _smooth(b)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def _fit(
    target: NDArray[np.float64], templates: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Share of ``target``'s current that each template explains (NNLS)."""
    a = np.stack([_smooth(t) / t.sum() for t in templates], axis=1)
    y = _smooth(target)
    coef, _ = nnls(a, y)
    return np.asarray(coef / y.sum())


def _intact(profile: Profile, v: NDArray[np.float64], mz: float) -> str:
    """Centroid of the current within ``INTACT`` of the target m/z, and its share."""
    near = np.flatnonzero(np.abs(profile.mz - mz) <= INTACT)
    current = v[near].sum()
    if current == 0:
        return "none"
    centroid = float((profile.mz[near] * v[near]).sum() / current)
    return f"{centroid:.3f} ({current / v.sum():.1%})"


def report_schedule(schedule: Schedule, profile: Profile) -> None:
    """Section 1: the schedule as stored."""
    print("Schedule (frame properties MSMS_Pasef_Masses / _Triggers):")
    for k, mz in enumerate(schedule.masses):
        s0, s1 = schedule.stretch(k)
        b, e = schedule.windows[k]
        k0 = profile.k0
        method = schedule.method_k0.get(round(mz, 4))
        stated = f"; method 1/K0 {method[0]:.4f}-{method[1]:.4f}" if method else ""
        print(
            f"  {mz:.4f} (width {schedule.widths[k]:.2f}): stretch [{s0},{s1}), "
            f"window [{b},{e}) = 1/K0 {k0[e - 1]:.4f}-{k0[b]:.4f}{stated}"
        )


def report_precursors(schedule: Schedule, profile: Profile) -> NDArray[np.float64]:
    """Sections 2 and 3, per precursor; returns (none, own, other) current."""
    total = profile.before.sum() + profile.window.sum() + profile.after.sum()
    sums = np.zeros(3)
    for k, mz in enumerate(schedule.masses):
        before, window, after = profile.before[k], profile.window[k], profile.after[k]
        stretch = before.sum() + window.sum() + after.sum()
        print(
            f"  {mz:.4f}: stretch {stretch / total:.1%} of the ramp; window "
            f"{window.sum() / stretch:.1%}, before {before.sum() / stretch:.1%}, "
            f"after {after.sum() / stretch:.1%}"
        )
        print(
            f"    current within {INTACT} of {mz:.4f}: before the window "
            f"{_intact(profile, before, mz)}, inside {_intact(profile, window, mz)}"
        )
        outside = before + after
        if outside.sum() == 0:
            continue
        shares = _fit(outside, profile.window)
        own = shares[k]
        other = shares.sum() - own
        none = 1 - shares.sum()
        print(
            f"    outside its window: matches no window {none:.1%}, its own "
            f"{own:.1%}, another precursor's {other:.1%}"
        )
        sums += outside.sum() * np.array([none, own, other])
    return sums


def report_switches(schedule: Schedule, profile: Profile) -> None:
    """Section 4: the scans just after each quadrupole switch."""
    total = profile.before.sum() + profile.window.sum() + profile.after.sum()
    for k in range(1, len(schedule.masses)):
        spill = profile.switch[k - 1]
        if spill.sum() == 0:
            continue
        previous = profile.window[k - 1]
        share = _fit(spill, previous[np.newaxis])[0]
        explained = share * _smooth(spill).sum() / _smooth(previous).sum()
        print(
            f"  switch at scan {schedule.switches[k]} ({schedule.masses[k - 1]:.2f} -> "
            f"{schedule.masses[k]:.2f}): the next {AFTER_SWITCH} scans hold "
            f"{spill.sum() / total:.2%} of the ramp; the previous window's spectrum "
            f"explains {share:.0%} of it, {explained:.1%} of that window's current"
        )


def _export_spectra(export: Path) -> Dict[Tuple[int, int], Tuple[np.ndarray, ...]]:
    from thyra.readers.imzml.imzml_reader import ImzMLReader

    spectra = {}
    with ImzMLReader(export) as reader:
        for (x, y, _), mzs, intensities in reader.iter_spectra():
            spectra[(int(x), int(y))] = (np.asarray(mzs), np.asarray(intensities))
    return spectra


def report_export(
    run: Path, schedule: Schedule, export: Path, pixels: int, seed: int
) -> None:
    """Section 5: which part of the ramp the export of the same run holds."""
    spectra = _export_spectra(export)
    lo, hi = schedule.mz_range
    n_bins = int(np.ceil((hi - lo) / MZ_STEP))
    in_window = np.zeros(schedule.n_scans, dtype=bool)
    for b, e in schedule.windows:
        in_window[b:e] = True

    def binned(mz: np.ndarray, w: np.ndarray) -> np.ndarray:
        col = np.clip(np.floor((mz - lo) / MZ_STEP).astype(np.int64), 0, n_bins - 1)
        return np.bincount(col, weights=w, minlength=n_bins)

    rows: List[Tuple[float, float, float]] = []
    sums = np.zeros((3, n_bins))  # export, whole ramp, windows
    with BrukerReader(run, tdf_spectrum="scan_sum") as reader:
        frames = list(reader._iter_frames())
        rng = np.random.default_rng(seed)
        for i in sorted(rng.choice(len(frames), min(pixels, len(frames)), False)):
            frame_id, coords = frames[i]
            key = (int(coords[0]), int(coords[1]))
            if key not in spectra:
                continue
            frame = TdfFrameScans(reader, frame_id, coords)
            mz = frame.unique_mz[frame.inverse]
            w = np.asarray(frame.intensities, dtype=np.float64)
            inside = in_window[np.asarray(frame.scans, dtype=np.int64)]
            e_mz, e_w = spectra[key]
            rows.append((float(e_w.sum()), float(w.sum()), float(w[inside].sum())))
            sums += np.stack(
                [binned(e_mz, e_w), binned(mz, w), binned(mz[inside], w[inside])]
            )
    table = np.array(rows)
    print(
        f"  {len(spectra)} export spectra; {len(table)} sampled pixels matched by position"
    )
    ok = (table[:, 1] > 0) & (table[:, 2] > 0)
    for column, name in ((1, "whole ramp"), (2, "windows")):
        ratio = table[ok, 0] / table[ok, column]
        print(f"  export total / raw {name}: median {np.median(ratio):.3f}")
    print(
        f"  spectrum cosine: export vs whole ramp {_cosine(sums[0], sums[1]):.4f}, "
        f"vs windows {_cosine(sums[0], sums[2]):.4f}"
    )


def main(argv: Optional[List[str]] = None) -> int:
    """Run the measurement on one acquisition."""
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("run", type=Path, help="the iprm-PASEF .d directory")
    parser.add_argument("--export", type=Path, help="the imzML export of the same run")
    parser.add_argument("--every", type=int, default=5, help="read every n-th frame")
    parser.add_argument("--pixels", type=int, default=300, help="pixels to compare")
    parser.add_argument("--seed", type=int, default=0, help="seed for the pixel draw")
    args = parser.parse_args(argv)

    schedule = read_schedule(args.run)
    profile = read_profile(args.run, schedule, args.every)
    print(f"{args.run.name}: {profile.n_frames} frames read (every {args.every})")
    report_schedule(schedule, profile)
    print("Per precursor:")
    sums = report_precursors(schedule, profile)
    print(
        f"  all current outside the windows: matches no window "
        f"{sums[0] / sums.sum():.1%}, its own {sums[1] / sums.sum():.1%}, "
        f"another precursor's {sums[2] / sums.sum():.1%}"
    )
    print("After each switch:")
    report_switches(schedule, profile)
    if args.export:
        print("Export:")
        report_export(args.run, schedule, args.export, args.pixels, args.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())

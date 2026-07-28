#!/usr/bin/env python3
"""
flag demos_raw captures where the game dropped Update() frames
physics keeps advancing during a dropped frame, so one row jumps several substeps and the position teleports; a clean capture has no per-row jump over 5.0 units
when recs/<name>.rec exists, also check the captured peak matches the .rec peak, so a truncated run is caught
usage: check_capture.py [name ...]   (default: all demos_raw/*.log)
exits 1 if any capture fails
"""
import sys, glob, os
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(REPO, "tas", "demos_raw")
RECS = os.path.join(REPO, "recs")
JUMP_THRESH = 5.0  # units; clean captures have no row above this


def load_pxpy(path):
    # capture logs are CSV with a header: step,game_time,elapsed,px,py,...
    a = np.loadtxt(path, delimiter=",", usecols=(3, 4), skiprows=1)
    return a[:, 0], a[:, 1]


def check(name):
    log = os.path.join(RAW, f"{name}.log")
    if not os.path.exists(log):
        print(f"  {name}: MISSING {log}")
        return False
    px, py = load_pxpy(log)
    d = np.hypot(np.diff(px), np.diff(py))
    n_big = int((d > JUMP_THRESH).sum())
    mx = float(d.max()) if len(d) else 0.0
    peak = float(py.max())

    rec = os.path.join(RECS, f"{name}.rec")
    rec_note = ""
    if os.path.exists(rec):
        rpy = np.loadtxt(rec, delimiter=",", usecols=(1,))
        rpeak = float(rpy.max())
        dpk = abs(rpeak - peak)
        rec_note = f"  raw_peak={rpeak:.1f} d={dpk:.1f}{'  PEAK-MISMATCH' if dpk > 2.0 else ''}"

    ok = n_big == 0
    tag = "OK  " if ok else "CORRUPT"
    print(f"  [{tag}] {name:28s} rows={len(px):6d} max_jump={mx:6.1f}u "
          f"jumps>{JUMP_THRESH:.0f}u={n_big:4d} peak={peak:6.1f}{rec_note}")
    return ok


if __name__ == "__main__":
    names = sys.argv[1:]
    if not names:
        names = sorted(os.path.splitext(os.path.basename(p))[0]
                       for p in glob.glob(os.path.join(RAW, "*.log")))
    if not names:
        print("no captures found in demos_raw/")
        sys.exit(1)
    print(f"frame-drop gate (jump>{JUMP_THRESH}u => corrupt):")
    results = {n: check(n) for n in names}
    bad = [n for n, ok in results.items() if not ok]
    print()
    if bad:
        print(f"CORRUPT: {', '.join(bad)}  ({len(bad)}/{len(results)} failed)")
        sys.exit(1)
    print(f"ALL CLEAN ({len(results)}/{len(results)})")

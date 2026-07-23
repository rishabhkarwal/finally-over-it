#!/usr/bin/env python3
"""
reduce a recorded run to the path actually taken between checkpoints
a live recording is mostly missed hooks, falls and pauses, and cloning it teaches flailing rather than the route
within each segment between marked landmarks, keep a frame only when it beats the best progress so far in that segment
progress is measured from each segment's own start, so a dip inside a segment (down before up on a fling) is not taken for backtracking
usage:
    python3 tools/clean_run.py run_logs/expert_recording.csv \\
        --marks run_logs/expert_marks.txt --out run_logs/expert_clean.csv
"""
import argparse
import csv

import numpy as np


def load(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def load_marks(path):
    """game_time of each marked checkpoint, in order"""
    ts = []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2:
                try:
                    ts.append(float(parts[1]))
                except ValueError:
                    pass
    return sorted(ts)


def clean_segment(rows, prog):
    """keep frames that beat the best progress so far in this segment"""
    keep = []
    best = -1e9
    for i, p in enumerate(prog):
        if p > best + 0.02:  # advanced, so part of the forward line
            best = p
            keep.append(i)
    return keep


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    ap.add_argument("--marks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--px-weight", type=float, default=0.3,
                    help="How much rightward travel counts toward progress vs height.")
    args = ap.parse_args()

    rows = load(args.log)
    marks = load_marks(args.marks)
    t = np.array([float(r["game_time"]) for r in rows])
    px = np.array([float(r["px"]) for r in rows])
    py = np.array([float(r["py"]) for r in rows])

    # segment boundaries: recording start, each checkpoint, recording end
    bounds = [t[0]] + [m for m in marks if t[0] < m < t[-1]] + [t[-1] + 1e-6]
    print(f"{len(rows)} frames, {len(bounds) - 1} segments between checkpoints")

    kept_idx = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        seg = np.flatnonzero((t >= a) & (t < b))
        if len(seg) == 0:
            continue
        # progress within this segment, from its own start
        p0x, p0y = px[seg[0]], py[seg[0]]
        prog = (py[seg] - p0y) + args.px_weight * (px[seg] - p0x)
        local = clean_segment(rows, prog)
        kept_idx.extend(seg[j] for j in local)
        print(f"  segment {a:7.1f}..{b:7.1f}s: {len(seg):4d} -> {len(local):4d} kept "
              f"(px {px[seg[0]]:6.1f}->{px[seg[-1]]:6.1f}, py {py[seg[0]]:5.1f}->{py[seg[-1]]:5.1f})")

    kept_idx = sorted(set(kept_idx))
    out_rows = [rows[i] for i in kept_idx]
    print(f"\n{len(rows)} -> {len(out_rows)} frames "
          f"({100.0 * len(out_rows) / len(rows):.0f}% kept) — the threaded path only")

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(out_rows)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

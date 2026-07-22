#!/usr/bin/env python3
"""
build a dense route polyline from recorded human play
the reward knows 11 landmarks but says nothing between them, so the agent drifts sideways across the gaps; distance from a dense human path fills that in
points are resampled by arc length, not time, so pauses do not crowd points and fast sections are not left sparse
backtracking is removed so the line never rewards repeating a human's slips
usage: python3 tools/build_route.py play_log.csv --out route.npy
"""
import argparse
import csv

import numpy as np


def load_xy(path):
    xs, ys = [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            try:
                xs.append(float(row["px"]))
                ys.append(float(row["py"]))
            except (KeyError, ValueError):
                continue
    return np.asarray(xs), np.asarray(ys)


def forward_only(x, y, window=25):
    """keep a point only when it beats the best progress so far along the overall direction of travel, so slip-and-recover loops do not pull the line backwards"""
    keep_x, keep_y = [x[0]], [y[0]]
    best = -1e9
    for i in range(1, len(x)):
        # progress along the map: mostly upward, partly rightward
        prog = y[i] + 0.3 * x[i]
        if prog > best:
            best = prog
            keep_x.append(x[i])
            keep_y.append(y[i])
    return np.asarray(keep_x), np.asarray(keep_y)


def resample(x, y, spacing):
    """even spacing along the path, so no section is over- or under-represented"""
    d = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    total = d[-1]
    if total <= 0:
        return np.column_stack([x, y])
    n = max(2, int(total / spacing))
    t = np.linspace(0, total, n)
    return np.column_stack([np.interp(t, d, x), np.interp(t, d, y)])


def smooth(pts, window=5):
    if len(pts) < window or window < 3:
        return pts
    k = np.ones(window) / window
    sx = np.convolve(pts[:, 0], k, mode="same")
    sy = np.convolve(pts[:, 1], k, mode="same")
    # keep the endpoints exact, since convolution pulls them towards zero
    half = window // 2
    sx[:half], sx[-half:] = pts[:half, 0], pts[-half:, 0]
    sy[:half], sy[-half:] = pts[:half, 1], pts[-half:, 1]
    return np.column_stack([sx, sy])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", nargs="?", default="play_log.csv")
    ap.add_argument("--out", default="route.npy")
    ap.add_argument("--spacing", type=float, default=0.5,
                    help="World units between route points.")
    args = ap.parse_args()

    x, y = load_xy(args.log)
    print(f"{len(x)} recorded frames")
    fx, fy = forward_only(x, y)
    print(f"  {len(fx)} after removing backtracking")
    pts = smooth(resample(fx, fy, args.spacing))
    length = float(np.sum(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))))
    print(f"  {len(pts)} route points, {length:.1f} world units long, "
          f"spacing {args.spacing}")
    print(f"  start ({pts[0,0]:.2f}, {pts[0,1]:.2f})  end ({pts[-1,0]:.2f}, {pts[-1,1]:.2f})")
    np.save(args.out, pts.astype(np.float32))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

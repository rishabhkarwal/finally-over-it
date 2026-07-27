#!/usr/bin/env python3
"""
regenerate LANDMARKS by sampling the whole mainmap52 climb, spawn to summit, at a fixed arc spacing, with no hand-placed early waypoints
this replaces 11 hand-placed early landmarks plus 24 samples above py=65 with a dense ladder of checkpoints along the speedrun
spacing is in arc length (world units), not a landmark count, so STEP sets it directly
"""
import numpy as np
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
LOG = REPO / "tas" / "demos_raw" / "mainmap52.log"

# arc spacing between landmarks in world units; 786.6 total / 2.0 gives about 393 landmarks
STEP = 2.0


def read_pxpy(path):
    with open(path) as fh:
        header = fh.readline().strip().split(",")
    ix, iy = header.index("px"), header.index("py")
    rows = np.genfromtxt(path, delimiter=",", skip_header=1, usecols=(ix, iy))
    return rows[:, 0].astype(float), rows[:, 1].astype(float)


def main():
    px, py = read_pxpy(LOG)
    keep = np.ones(len(px), bool)
    keep[1:] = (np.abs(np.diff(px)) > 1e-9) | (np.abs(np.diff(py)) > 1e-9)
    px, py = px[keep], py[keep]
    seg = np.hypot(np.diff(px), np.diff(py))
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]

    n = max(2, int(round(total / STEP)))
    s_targets = np.linspace(0.0, total, n + 1)[1:]  # skip s=0, the spawn
    lx = np.interp(s_targets, cum, px)
    ly = np.interp(s_targets, cum, py)

    print(f"mainmap52: {len(px)} pts, arclen={total:.1f}, "
          f"py {py.min():.1f}->{py.max():.1f}")
    print(f"sampling every {STEP:.1f} units -> {len(s_targets)} landmarks\n")

    # equal bonus per landmark, keeping the old total of 1780 from the 35-landmark scheme, so route_potential's range and everything tuned against it (stall gate, reward clip) is unchanged with about 11x the landmarks
    OLD_TOTAL_BONUS = 1780.0
    bonus = OLD_TOTAL_BONUS / len(s_targets)

    print("LANDMARKS = [")
    for k, (px_, py_) in enumerate(zip(lx, ly)):
        print(f'    ("climb_{k:04d}", {py_:8.2f}, {px_:8.2f}, '
              f'{bonus:.3f} * ROUTE_LANDMARK_BONUS_SCALE),')
    print("]")
    print(f"\n# total landmarks = {len(s_targets)}, bonus total = "
          f"{bonus * len(s_targets):.0f} (old {OLD_TOTAL_BONUS:.0f})")

    # keep the old route density (5.7 points per py unit below py=65) so ROUTE_ADVANCE_SCALE stays calibrated
    OLD_PTS_PER_PY = 273.0 / 48.0
    i65 = int(np.argmax(py > 65.0))
    arc_to_65 = cum[i65]
    target_op_pts = OLD_PTS_PER_PY * (65.0 - py[0])
    step = arc_to_65 / max(target_op_pts, 1.0)
    n_route = max(2, int(round(total / step)))
    r_targets = np.linspace(0.0, total, n_route)
    rx = np.interp(r_targets, cum, px)
    ry = np.interp(r_targets, cum, py)
    route = np.column_stack([rx, ry]).astype(np.float32)
    np.save(REPO / "route.npy", route)
    below65 = int((ry <= 65).sum())
    print(f"\nwrote route.npy: {route.shape} py {ry.min():.1f}->{ry.max():.1f} "
          f"(py<=65: {below65} pts, old op-region was 273)")


if __name__ == "__main__":
    main()

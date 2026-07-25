#!/usr/bin/env python3
"""
regenerate LANDMARKS and route.npy from the full mainmap52 climb (py -2 to 539)
the old ones came from early personal recordings that stop at tunnel_base (py=65), so the reference did not span the climb
keep the 11 early landmarks as they are, since curriculum spawns use them, and append arc-uniform samples above py=65; route potential is arc_fraction * len(LANDMARKS), so landmark k lands at about potential k with no pinning
keep the old total bonus and spread the appended share so no single landmark dominates
"""
import numpy as np
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
LOG = REPO / "tas" / "demos_raw" / "mainmap52.log"

# the 11 early landmarks (name, py, px, base_bonus), unchanged
EARLY = [
    ("leave_start",    -2.00, -39.50,  10.0),
    ("approach_tree",  -1.50, -34.00,  15.0),
    ("tree_base",      -1.00, -28.00,  25.0),
    ("dead_tree",       0.07, -20.78,  40.0),
    ("top_first_rock",  7.81, -15.21,  60.0),
    ("oar_traverse",    1.86,  -0.90,  60.0),
    ("past_house",     17.99,   8.85,  80.0),
    ("pipe_hook",      21.52,  15.25, 100.0),
    ("cup",            32.95,  20.92, 120.0),
    ("zig_zag",        47.43,  24.78, 160.0),
    ("tunnel_base",    65.28,  26.88, 220.0),
]

# landmarks appended above py=65; the 11 early ones end at arc fraction f65, so N_APP fill the rest of the arc at the same density
N_APP = 24


def read_pxpy(path):
    with open(path) as fh:
        header = fh.readline().strip().split(",")
    ix, iy = header.index("px"), header.index("py")
    rows = np.genfromtxt(path, delimiter=",", skip_header=1, usecols=(ix, iy))
    return rows[:, 0].astype(float), rows[:, 1].astype(float)


def main():
    px, py = read_pxpy(LOG)
    # drop consecutive duplicates and build arc length
    keep = np.ones(len(px), bool)
    keep[1:] = (np.abs(np.diff(px)) > 1e-9) | (np.abs(np.diff(py)) > 1e-9)
    px, py = px[keep], py[keep]
    seg = np.hypot(np.diff(px), np.diff(py))
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]

    # arc position where the climb first passes py=65 (tunnel_base)
    i65 = int(np.argmax(py > 65.0))
    s65 = cum[i65]
    print(f"mainmap52: {len(px)} pts, arclen={total:.1f}, "
          f"py {py.min():.1f}->{py.max():.1f}, py=65 at arc-frac {s65/total:.3f}")

    # N_APP arc-uniform targets in (s65, total]
    targets = np.linspace(s65, total, N_APP + 1)[1:]
    appended = []
    for k, s in enumerate(targets):
        j = int(np.searchsorted(cum, s))
        j = min(j, len(px) - 1)
        appended.append((f"climb_{k:02d}", float(py[j]), float(px[j])))

    # the 11 base bonuses sum to 890; keep that and give the appended landmarks a share in line with the old post-tunnel escalation
    old_total = sum(b for _, _, _, b in EARLY)  # 890
    app_share = old_total  # about double the reward over the full climb
    app_bonus = app_share / N_APP

    print("\nLANDMARKS = [")
    for name, py_, px_, b in EARLY:
        tag = "EARLY_LANDMARK_BONUS_SCALE" if name in ("leave_start","approach_tree","tree_base") else "ROUTE_LANDMARK_BONUS_SCALE"
        print(f'    ("{name}", { py_:.2f}, {px_:.2f}, {b:.1f} * {tag}),')
    for name, py_, px_ in appended:
        print(f'    ("{name}", { py_:.2f}, {px_:.2f}, {app_bonus:.1f} * ROUTE_LANDMARK_BONUS_SCALE),')
    print("]")
    print(f"\n# total landmarks = {len(EARLY)+len(appended)}, "
          f"bonus total = {old_total + app_share:.0f} (old {old_total:.0f})")

    # the advance reward is ROUTE_ADVANCE_SCALE times the index gained, so it scales with point count; the old route had 273 points over about 48 units of climb (5.7 per unit), and the raw 6465-point line would inflate advance about 3.5x
    # resample the full climb at a step that gives about 273 points below py=65, so advance per unit of progress matches the old runs
    OLD_PTS_PER_PY = 273.0 / 48.0
    # arc length from spawn to py=65
    i65 = int(np.argmax(py > 65.0))
    arc_to_65 = cum[i65]
    target_op_pts = OLD_PTS_PER_PY * (65.0 - py[0])          # ~273
    step = arc_to_65 / max(target_op_pts, 1.0)  # arc per point below py=65
    n_route = max(2, int(round(total / step)))
    s_targets = np.linspace(0.0, total, n_route)
    rx = np.interp(s_targets, cum, px)
    ry = np.interp(s_targets, cum, py)
    route = np.column_stack([rx, ry]).astype(np.float32)
    np.save(REPO / "route.npy", route)
    below65 = int((ry <= 65).sum())
    print(f"\nwrote route.npy: {route.shape} py {ry.min():.1f}->{ry.max():.1f} "
          f"(py<=65: {below65} pts, old op-region was 273)")


if __name__ == "__main__":
    main()

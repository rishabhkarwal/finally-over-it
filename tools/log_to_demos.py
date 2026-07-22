#!/usr/bin/env python3
"""
BC demos from local recorded play (play_log.csv)
play_log.csv was recorded through the plugin, so unlike the video demos it has real world coordinates and velocities:
  body (9): px, py, vx, vy, sin/cos(angle), angvel, ext, ext_vel   real
  goal (4): direction and distance to the next landmark            computed from px, py
  terrain, normals, tip rays, contacts, tip xy                     not recorded, masked
the agent stalls at about px=-30 on the tree and first-rock ascent; this clones that climb from real play, goal-directed part included
usage: python3 tools/log_to_demos.py --region -40,-20 --out demos/climb_technique.npz
"""
import argparse
import csv
import os
import sys

import numpy as np

# human 95th-percentile hammer velocities, so recovered actions fill [-1, 1] instead of clipping to the corners
ANGVEL_P95 = 432.0
EXTVEL_P95 = 435.0

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from environment import (TERRAIN_RAYS, TIP_RAYS, LANDMARKS, COMPLETION_HEIGHT,  # noqa: E402
                         GOAL_DISTANCE_SCALE)

BODY = 9
OBS_DIM = BODY + 2 + 2 + 4 + TERRAIN_RAYS * 2 + TIP_RAYS
# body slots plus the goal vector: everything px, py and hammer state can give
KNOWN_SLOTS = list(range(9)) + [13, 14, 15, 16]


def goal_vector(px, py, reached):
    target = None
    for i, (_n, ty, tx, _b) in enumerate(LANDMARKS):
        if i not in reached:
            target = (tx, ty); break
    if target is None:
        target = (LANDMARKS[-1][2], COMPLETION_HEIGHT)
    dx, dy = target[0] - px, target[1] - py
    dist = float(np.hypot(dx, dy))
    if dist > 1e-6:
        dx, dy = dx / dist, dy / dist
    frac = len(reached) / len(LANDMARKS)
    return (float(np.clip(dx, -1, 1)), float(np.clip(dy, -1, 1)),
            float(np.clip(dist / GOAL_DISTANCE_SCALE, 0, 1)), float(frac))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", default="play_log.csv")
    ap.add_argument("--region", default=None,
                    help="px_lo,px_hi to keep only a section, e.g. the climb -40,-20")
    ap.add_argument("--out", default="demos/climb_technique.npz")
    ap.add_argument("--min-speed", type=float, default=0.02,
                    help="Drop near-still frames. On the [-1,1] action scale.")
    args = ap.parse_args()

    lo = hi = None
    if args.region:
        lo, hi = (float(v) for v in args.region.split(","))

    rows = list(csv.DictReader(open(args.log)))
    obs = np.zeros((len(rows), OBS_DIM), dtype=np.float32)
    act = np.zeros((len(rows), 2), dtype=np.float32)
    # neutral fills for the sensor slots that were not recorded
    obs[:, 17:17 + TERRAIN_RAYS] = 1.0
    obs[:, 17 + TERRAIN_RAYS:17 + 2 * TERRAIN_RAYS] = 0.5
    obs[:, 17 + 2 * TERRAIN_RAYS:] = 1.0

    has_sensors = bool(rows) and "terrain0" in rows[0]
    print(f"  log format: {'FULL (sensors present)' if has_sensors else 'legacy (sensors masked)'}")

    reached, keep = set(), []
    for i, r in enumerate(rows):
        px, py = float(r["px"]), float(r["py"])
        ang = np.radians(float(r["hammer_angle"]))
        obs[i, 0] = px; obs[i, 1] = py
        obs[i, 2] = float(r["vx"]); obs[i, 3] = float(r["vy"])
        obs[i, 4] = np.sin(ang); obs[i, 5] = np.cos(ang)
        obs[i, 6] = float(r["hammer_angvel"])
        obs[i, 7] = float(r["hammer_ext"]); obs[i, 8] = float(r["hammer_ext_vel"])
        # landmark bookkeeping so the goal vector points at the right next target
        for j, (_n, ty, tx, _b) in enumerate(LANDMARKS):
            if j not in reached and py >= ty - 0.5 and px >= tx - 1.0:
                reached.add(j)
        obs[i, 13:17] = goal_vector(px, py, reached)
        if has_sensors:
            # recordings from the current plugin carry the agent's own sensor values, so terrain is real, not masked
            obs[i, 9] = float(r.get("tip_x", 0.0)); obs[i, 10] = float(r.get("tip_y", 0.0))
            obs[i, 11] = float(r.get("hammer_touching", 0.0))
            obs[i, 12] = float(r.get("pot_grounded", 0.0))
            for k in range(TERRAIN_RAYS):
                obs[i, 17 + k] = float(r.get(f"terrain{k}", 1.0))
                obs[i, 17 + TERRAIN_RAYS + k] = float(r.get(f"normal{k}", 0.5))
            for k in range(TIP_RAYS):
                obs[i, 17 + 2 * TERRAIN_RAYS + k] = float(r.get(f"tip_ray{k}", 1.0))
        act[i, 0] = np.clip(float(r["hammer_angvel"]) / ANGVEL_P95, -1.0, 1.0)
        act[i, 1] = np.clip(float(r["hammer_ext_vel"]) / EXTVEL_P95, -1.0, 1.0)
        if lo is not None and not (lo <= px <= hi):
            continue
        keep.append(i)

    keep = np.array(keep)
    obs, act = obs[keep], act[keep]
    speed = np.abs(act).max(axis=1)
    moving = speed >= args.min_speed
    obs, act = obs[moving], act[moving]

    mask = np.zeros(OBS_DIM, dtype=np.float32)
    # a full recording unmasks every slot; a legacy one only body and goal
    mask[list(range(OBS_DIM)) if has_sensors else KNOWN_SLOTS] = 1.0

    region = f" in px {lo}..{hi}" if lo is not None else ""
    print(f"{len(rows)} frames -> {len(obs)} usable{region}")
    print(f"  {int(mask.sum())} of {OBS_DIM} obs slots real "
          f"(body + goal vector; sensors masked)")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, obs=obs, act=act, mask=mask)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

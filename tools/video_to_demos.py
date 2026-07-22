#!/usr/bin/env python3
"""
turn track_video.py CSVs into BC demos in the policy's obs shape, so pretrain.py can warm-start from expert technique
video gives hammer angle and extension, so actions come out as pretrain.py recovers them from state:
    dx = hammer_angvel  * 0.5
    dy = hammer_ext_vel * 30.0
it has no world position, terrain or goal vector, so those slots get neutral values and are masked out of the loss; the policy learns how to swing for a hammer state without a false link to made-up terrain
this is a technique prior, not a route prior, aimed at the agent flinging itself up and to the left
"""
import argparse
import csv
import glob
import os
import sys

import numpy as np

# human 95th-percentile hammer velocities, so recovered actions fill [-1, 1] instead of clipping to the corners
ANGVEL_P95 = 432.0
EXTVEL_P95 = 435.0

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from environment import TERRAIN_RAYS, TIP_RAYS  # noqa: E402

# obs layout, as in environment.py::_obs
BODY = 9
TIP_XY, CONTACTS, GOAL = 2, 2, 4
OBS_DIM = BODY + TIP_XY + CONTACTS + GOAL + TERRAIN_RAYS * 2 + TIP_RAYS

# slots video can fill: the hammer's own state
KNOWN_SLOTS = [4, 5, 6, 7, 8]        # sin/cos(angle), angvel, ext, ext_vel


def load(paths):
    rows = []
    for p in paths:
        with open(p) as f:
            got = list(csv.DictReader(f))
        rows.extend(got)
        print(f"  {os.path.basename(p)}: {len(got)} frames")
    return rows


def build(rows, action_clip=30.0):
    obs = np.zeros((len(rows), OBS_DIM), dtype=np.float32)
    act = np.zeros((len(rows), 2), dtype=np.float32)

    # neutral defaults for what video cannot see, so the vector is well formed though masked
    obs[:, 13:17] = np.array([1.0, 0.0, 0.5, 0.0], dtype=np.float32)   # goal vector
    obs[:, 17:17 + TERRAIN_RAYS] = 1.0                                 # terrain: open
    obs[:, 17 + TERRAIN_RAYS:17 + TERRAIN_RAYS * 2] = 0.5              # normals
    obs[:, 17 + TERRAIN_RAYS * 2:] = 1.0                               # tip rays

    for i, r in enumerate(rows):
        ang = np.radians(float(r["hammer_angle"]))
        obs[i, 4] = np.sin(ang)
        obs[i, 5] = np.cos(ang)
        obs[i, 6] = float(r["hammer_angvel"])
        obs[i, 7] = float(r["hammer_ext"])
        obs[i, 8] = float(r["hammer_ext_vel"])
        act[i, 0] = np.clip(float(r["hammer_angvel"]) / ANGVEL_P95, -1.0, 1.0)
        act[i, 1] = np.clip(float(r["hammer_ext_vel"]) / EXTVEL_P95, -1.0, 1.0)

    mask = np.zeros(OBS_DIM, dtype=np.float32)
    mask[KNOWN_SLOTS] = 1.0
    return obs, act, mask


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="CSVs from track_video.py, or globs")
    ap.add_argument("--out", default="demos/expert_technique.npz")
    ap.add_argument("--min-speed", type=float, default=1.0,
                    help="Drop frames where the hammer is essentially still; they "
                         "teach the policy to do nothing.")
    ap.add_argument("--max-angvel", type=float, default=900.0,
                    help="Reject frames implying a faster hammer than the game can "
                         "produce. Measured from the engine itself, |hammer_angvel| "
                         "never exceeds about 900 deg/s, so anything beyond that is a "
                         "tracking error rather than real play.")
    args = ap.parse_args()

    paths = []
    for pat in args.inputs:
        paths.extend(sorted(glob.glob(pat)) or [pat])
    print(f"loading {len(paths)} file(s)")
    rows = load(paths)
    if not rows:
        raise SystemExit("no rows loaded")

    obs, act, mask = build(rows)

    # the engine never reports |hammer_angvel| above about 900 deg/s, so faster frames are tracker jumps and would teach motions the game cannot do
    raw_angvel = np.abs(obs[:, 6])
    plausible = raw_angvel <= args.max_angvel
    n_impl = int((~plausible).sum())
    obs, act = obs[plausible], act[plausible]

    speed = np.abs(act).max(axis=1)
    keep = speed >= args.min_speed
    obs, act = obs[keep], act[keep]
    print(f"\n{len(rows)} frames -> {len(obs)} usable")
    print(f"  rejected {n_impl} as physically impossible (>{args.max_angvel:.0f} deg/s)")
    print(f"  rejected {int((~keep).sum())} as essentially still")
    print(f"observation width {OBS_DIM}, of which {int(mask.sum())} are learned from")
    print(f"action range: dx {act[:,0].min():.1f}..{act[:,0].max():.1f}  "
          f"dy {act[:,1].min():.1f}..{act[:,1].max():.1f}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, obs=obs, act=act, mask=mask)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

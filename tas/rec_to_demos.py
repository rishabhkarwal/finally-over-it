#!/usr/bin/env python3
"""
turn replayed .rec captures into BC demo npz files for pretrain.py
a .rec only holds body state, while the obs is mostly raycasts that need live geometry, so each .rec is replayed through the record copy with the plugin logging the full 89-dim obs
the obs comes from the real environment._obs() on a raw dict with the logged rays, since pretrain.load_demos() pads the rays with defaults
goal_vector depends on the reached-landmark set, which grows during a run, so the reach test is replayed frame by frame
runs are cut at their peak py so a descent tail does not teach climb-then-fall
actions match pretrain.py: dx = angvel_next/432, dy = ext_vel_next/435, clipped to [-30, 30] at ACTION_REPEAT spacing
"""

import csv
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import environment as env_mod
from environment import (
    LANDMARKS, LANDMARK_HEIGHT_TOLERANCE, LANDMARK_X_TOLERANCE,
    TERRAIN_RAYS, TIP_RAYS, ACTION_REPEAT,
)


class _ObsBuilder:
    """borrows env._obs and env._goal_vector without a full GoiEnv, which would open a socket to the game; it supplies only _landmarks_reached"""

    def __init__(self):
        self._landmarks_reached = set()

    _goal_vector = env_mod.GettingOverItEnv._goal_vector
    _obs = env_mod.GettingOverItEnv._obs

    def advance_landmarks(self, px, py):
        # the env's reach test without the reward side effects; landmarks are only ever added
        for idx, (_name, target_py, target_px, _bonus) in enumerate(LANDMARKS):
            if idx in self._landmarks_reached:
                continue
            if py >= target_py - LANDMARK_HEIGHT_TOLERANCE and px >= target_px - LANDMARK_X_TOLERANCE:
                self._landmarks_reached.add(idx)


def _flt(row, key, default=0.0):
    v = row.get(key)
    if v is None or v == "":
        return default
    return float(v)


def _raw_from_row(row):
    """record.log row as a raw dict shaped like the plugin's JSON, with the rays as the lists _fit() expects"""
    raw = {
        "px": _flt(row, "px"),
        "py": _flt(row, "py"),
        "vx": _flt(row, "vx"),
        "vy": _flt(row, "vy"),
        "hammer_angle": _flt(row, "hammer_angle"),
        "hammer_angvel": _flt(row, "hammer_angvel"),
        "hammer_ext": _flt(row, "hammer_ext"),
        "hammer_ext_vel": _flt(row, "hammer_ext_vel"),
        "tip_x": _flt(row, "tip_x"),
        "tip_y": _flt(row, "tip_y"),
        "hammer_touching": _flt(row, "hammer_touching") != 0.0,
        "pot_grounded": _flt(row, "pot_grounded") != 0.0,
        "terrain":        [_flt(row, f"terrain{i}", 1.0) for i in range(TERRAIN_RAYS)],
        "terrain_normal": [_flt(row, f"normal{i}",  0.5) for i in range(TERRAIN_RAYS)],
        "tip_rays":       [_flt(row, f"tip_ray{i}", 1.0) for i in range(TIP_RAYS)],
    }
    return raw


def load_capture(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path}: empty")

    # cut at peak py to drop any descent tail
    pys = [_flt(r, "py") for r in rows]
    peak_idx = int(np.argmax(pys))
    kept = rows[: peak_idx + 1]

    builder = _ObsBuilder()
    obs_list, act_list = [], []
    for i in range(len(kept) - ACTION_REPEAT):
        r = kept[i]
        r_next = kept[i + ACTION_REPEAT]

        px, py = _flt(r, "px"), _flt(r, "py")
        builder.advance_landmarks(px, py)  # update the landmarks before building this frame's obs

        obs = builder._obs(_raw_from_row(r))  # full 89-dim obs with real rays and the live goal_vector

        dx = _flt(r_next, "hammer_angvel") / 432.0
        dy = _flt(r_next, "hammer_ext_vel") / 435.0
        act = np.clip([dx, dy], -30.0, 30.0).astype(np.float32)

        obs_list.append(obs)
        act_list.append(act)

    return np.array(obs_list, dtype=np.float32), np.array(act_list, dtype=np.float32), peak_idx, len(rows)


def main(argv):
    raw_dir = REPO / "tas" / "demos_raw"
    out = REPO / "tas" / "demos.npz"
    inputs = [Path(a) for a in argv[1:]] or sorted(raw_dir.glob("*.log"))
    if not inputs:
        print(f"No captures found in {raw_dir}")
        return 1

    all_obs, all_act = [], []
    for p in inputs:
        obs, act, peak, total = load_capture(p)

        # a mid-climb frame must have terrain != 1.0 and normals != 0.5 somewhere; if every ray equals its default, a raw key name is wrong and the demo would be poisoned, so refuse
        mid = len(obs) // 2
        terrain = obs[mid, 17:17 + TERRAIN_RAYS]
        normals = obs[mid, 17 + TERRAIN_RAYS:17 + 2 * TERRAIN_RAYS]
        if np.allclose(terrain, 1.0) or np.allclose(normals, 0.5):
            raise SystemExit(
                f"GATE FAILED for {p.name}: mid-frame rays are all-default "
                f"(terrain all 1.0 or normals all 0.5). raw->_obs key mismatch — "
                f"geometry was blanked. Aborting; fix keys before generating demos."
            )
        print(f"{p.name}: {len(obs)} pairs  (peak row {peak}/{total}, "
              f"tail dropped: {total - peak - 1} rows)  rays OK "
              f"(terrain range {terrain.min():.3f}..{terrain.max():.3f})")
        all_obs.append(obs)
        all_act.append(act)

    obs = np.concatenate(all_obs)
    act = np.concatenate(all_act)
    # pretrain.py multiplies obs by a per-dim mask; the video demos masked all but 5 hammer dims because their rays were invented, but every dim here is real
    mask = np.ones(obs.shape[1], dtype=np.float32)
    np.savez_compressed(out, obs=obs, act=act, mask=mask)
    print(f"\nWrote {out}  obs{obs.shape} act{act.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

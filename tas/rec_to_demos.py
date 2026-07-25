#!/usr/bin/env python3
"""
turn replayed .rec captures (tas/demos_raw/*.log) into BC demo npz files for pretrain.py
a .rec only holds body state, while the obs is mostly raycasts that need live geometry, so each .rec is replayed through the record copy with the plugin logging the full 89-dim obs
pretrain.load_demos() pads the 76 ray dims with defaults, which blanks the geometry; this builds the full obs from the logged rays instead
goal_vector depends on the reached-landmark set, which grows during a run, so the reach test is replayed frame by frame
runs are cut at their peak py so a descent tail does not teach climb-then-fall, and captures that never climb are skipped with a reason
everything is whole-column numpy, checked against the per-row environment._obs by --check
"""

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import environment as env_mod
from environment import (
    LANDMARKS, LANDMARK_HEIGHT_TOLERANCE, LANDMARK_X_TOLERANCE,
    COMPLETION_HEIGHT, GOAL_DISTANCE_SCALE,
    TERRAIN_RAYS, TIP_RAYS, ACTION_REPEAT,
)

# landmark targets in route order, from the same source as the env
_LM_TY = np.array([ty for (_n, ty, _tx, _b) in LANDMARKS], dtype=np.float64)
_LM_TX = np.array([tx for (_n, _ty, tx, _b) in LANDMARKS], dtype=np.float64)
_N_LM = len(LANDMARKS)

# captures that rise less than this above their start are not climbs worth learning from, so they are skipped and logged
MIN_CLIMB_RISE = 3.0

# automated captures begin with about 130 frames parked at the last saved position before NewStartPlayback rewinds to frame 0 in one jump of over 100 units; reached landmarks never reset, so that preamble must go before the obs is built or a summit start poisons goal_vector for the whole run
TELEPORT_UNITS = 10.0


def _read_columns(path):
    """record.log CSV as {header: float64 array}, with blank cells filled by the env's defaults"""
    with open(path) as f:
        header = f.readline().strip().split(",")
    # genfromtxt reads empty cells as nan and tolerates ragged tails
    data = np.genfromtxt(path, delimiter=",", skip_header=1, dtype=np.float64,
                         invalid_raise=False)
    if data.ndim == 1:                      # single data row
        data = data[None, :]
    cols = {}
    for i, name in enumerate(header):
        cols[name] = data[:, i] if i < data.shape[1] else np.full(len(data), np.nan)
    return cols, len(data)


def _spawn_index(cols):
    """index of the first real replay frame, 1 past the largest jump if it is a teleport, else 0; also returns the number of teleport-sized jumps, since a clean run has 0 or 1"""
    px = _col(cols, "px", 0.0)
    py = _col(cols, "py", 0.0)
    if len(px) < 2:
        return 0, 0
    step = np.hypot(np.diff(px), np.diff(py))  # distance moved per frame
    big = np.where(step > TELEPORT_UNITS)[0]
    if len(big) == 0:
        return 0, 0  # no jump, so a manual capture
    return int(step.argmax()) + 1, len(big)


def _slice_cols(cols, start):
    return {k: v[start:] for k, v in cols.items()}


def _col(cols, name, default):
    """column as float64 with NaN replaced by `default`"""
    if name in cols:
        v = cols[name]
        return np.where(np.isnan(v), default, v)
    return np.full(next(iter(cols.values())).shape, float(default))


def _landmarks_reached_over_time(px, py):
    """(T, N_LM) bool array of reached landmarks per frame, monotonic and tested per index as environment.py does"""
    # whether each landmark's reach test holds on each frame
    hit = (py[:, None] >= _LM_TY[None, :] - LANDMARK_HEIGHT_TOLERANCE) & \
          (px[:, None] >= _LM_TX[None, :] - LANDMARK_X_TOLERANCE)
    # once reached, a landmark stays reached
    return np.maximum.accumulate(hit, axis=0)


def _goal_vector_matrix(px, py, reached):
    """
    vectorised environment._goal_vector as (T, 4): unit dx and dy, dist/scale and fraction reached
    aims at the first unreached landmark, or at (LANDMARKS[-1].tx, COMPLETION_HEIGHT) once all are reached
    """
    T = px.shape[0]
    # first unreached index per frame, or N for the summit
    unreached = ~reached                                   # (T,N)
    any_unreached = unreached.any(axis=1)
    first_idx = np.where(any_unreached, unreached.argmax(axis=1), _N_LM)  # (T,)

    tx = np.where(first_idx < _N_LM, _LM_TX[np.clip(first_idx, 0, _N_LM - 1)],
                  _LM_TX[-1])
    ty = np.where(first_idx < _N_LM, _LM_TY[np.clip(first_idx, 0, _N_LM - 1)],
                  COMPLETION_HEIGHT)

    dx = tx - px
    dy = ty - py
    dist = np.hypot(dx, dy)
    nz = dist > 1e-6
    dxu = np.where(nz, dx / np.where(nz, dist, 1.0), dx)
    dyu = np.where(nz, dy / np.where(nz, dist, 1.0), dy)

    frac = reached.sum(axis=1) / _N_LM
    out = np.empty((T, 4), dtype=np.float64)
    out[:, 0] = np.clip(dxu, -1.0, 1.0)
    out[:, 1] = np.clip(dyu, -1.0, 1.0)
    out[:, 2] = np.clip(dist / GOAL_DISTANCE_SCALE, 0.0, 1.0)
    out[:, 3] = frac
    return out


def _obs_matrix(cols):
    """
    full (T, 89) obs, ported column by column from environment._obs and checked by --check
    layout: 11 scalars + 2 flags + goal_vector 4 + terrain 32 + normals 32 + tip_rays 8 = 89
    """
    px = _col(cols, "px", 0.0)
    py = _col(cols, "py", 0.0)
    T = px.shape[0]

    angle_rad = np.deg2rad(_col(cols, "hammer_angle", 0.0))

    reached = _landmarks_reached_over_time(px, py)
    gv = _goal_vector_matrix(px, py, reached)

    terrain = np.stack([_col(cols, f"terrain{i}", 1.0) for i in range(TERRAIN_RAYS)], axis=1)
    normals = np.stack([_col(cols, f"normal{i}", 0.5) for i in range(TERRAIN_RAYS)], axis=1)
    tiprays = np.stack([_col(cols, f"tip_ray{i}", 1.0) for i in range(TIP_RAYS)], axis=1)

    obs = np.empty((T, 89), dtype=np.float32)
    obs[:, 0] = px
    obs[:, 1] = py
    obs[:, 2] = _col(cols, "vx", 0.0)
    obs[:, 3] = _col(cols, "vy", 0.0)
    obs[:, 4] = np.sin(angle_rad)
    obs[:, 5] = np.cos(angle_rad)
    obs[:, 6] = _col(cols, "hammer_angvel", 0.0)
    obs[:, 7] = _col(cols, "hammer_ext", 0.0)
    obs[:, 8] = _col(cols, "hammer_ext_vel", 0.0)
    obs[:, 9] = _col(cols, "tip_x", 0.0)
    obs[:, 10] = _col(cols, "tip_y", 0.0)
    obs[:, 11] = (_col(cols, "hammer_touching", 0.0) != 0.0).astype(np.float32)
    obs[:, 12] = (_col(cols, "pot_grounded", 0.0) != 0.0).astype(np.float32)
    obs[:, 13:17] = gv
    obs[:, 17:17 + TERRAIN_RAYS] = terrain
    obs[:, 17 + TERRAIN_RAYS:17 + 2 * TERRAIN_RAYS] = normals
    obs[:, 17 + 2 * TERRAIN_RAYS:17 + 2 * TERRAIN_RAYS + TIP_RAYS] = tiprays
    return obs, py


class SkipCapture(Exception):
    """a capture to skip with a logged reason rather than abort on"""


def load_capture(path):
    cols, total = _read_columns(path)
    if total < 2:
        raise SkipCapture(f"{path.name}: empty/too few rows ({total})")

    # this is a check, not a trimmer: a good capture starts at spawn with no teleport, so a jump means either the preamble bug is back or the .rec has savestate teleports; trimming would silently drop real climb data, so refuse and leave it to a person
    _, n_jumps = _spawn_index(cols)
    if n_jumps > 0:
        raise SkipCapture(
            f"{path.name}: {n_jumps} teleport-sized jump(s) — capture is NOT a clean "
            f"spawn->summit timeline (summit-preamble regression, or savestate rec needing "
            f"separate handling). Inspect; do not auto-trim.")
    preamble = 0

    obs_full, py = _obs_matrix(cols)

    # cut at peak py to drop any descent tail
    peak_idx = int(np.argmax(py))
    rise = float(py[peak_idx] - py[0])
    if rise < MIN_CLIMB_RISE:
        raise SkipCapture(
            f"{path.name}: not a climb (peak rise {rise:.2f} < {MIN_CLIMB_RISE} "
            f"world-units above start) — fall/sideways/fragment run")

    keep = peak_idx + 1
    n_pairs = keep - ACTION_REPEAT
    if n_pairs < 1:
        raise SkipCapture(f"{path.name}: climb too short ({keep} rows before peak)")

    obs = obs_full[:n_pairs]

    # actions as in pretrain.py, from next-frame hammer deltas
    angvel = _col(cols, "hammer_angvel", 0.0)
    extvel = _col(cols, "hammer_ext_vel", 0.0)
    dx = angvel[ACTION_REPEAT:ACTION_REPEAT + n_pairs] / 432.0
    dy = extvel[ACTION_REPEAT:ACTION_REPEAT + n_pairs] / 435.0
    act = np.clip(np.stack([dx, dy], axis=1), -30.0, 30.0).astype(np.float32)

    return obs, act, peak_idx, total, rise, preamble


def _check_against_env(path):
    """assert the vectorised obs matches the per-row environment._obs; run with --check"""
    import csv
    with open(path) as f:
        rows = list(csv.DictReader(f))

    class _B:
        _goal_vector = env_mod.GettingOverItEnv._goal_vector
        _obs = env_mod.GettingOverItEnv._obs

        def __init__(self):
            self._landmarks_reached = set()

        def adv(self, px, py):
            for idx, (_n, ty, tx, _b) in enumerate(LANDMARKS):
                if idx in self._landmarks_reached:
                    continue
                if py >= ty - LANDMARK_HEIGHT_TOLERANCE and px >= tx - LANDMARK_X_TOLERANCE:
                    self._landmarks_reached.add(idx)

    def flt(r, k, d=0.0):
        v = r.get(k)
        return d if v in (None, "") else float(v)

    b = _B()
    ref = []
    for r in rows:
        px, py = flt(r, "px"), flt(r, "py")
        b.adv(px, py)
        raw = {
            "px": px, "py": py, "vx": flt(r, "vx"), "vy": flt(r, "vy"),
            "hammer_angle": flt(r, "hammer_angle"),
            "hammer_angvel": flt(r, "hammer_angvel"),
            "hammer_ext": flt(r, "hammer_ext"),
            "hammer_ext_vel": flt(r, "hammer_ext_vel"),
            "tip_x": flt(r, "tip_x"), "tip_y": flt(r, "tip_y"),
            "hammer_touching": flt(r, "hammer_touching") != 0.0,
            "pot_grounded": flt(r, "pot_grounded") != 0.0,
            "terrain": [flt(r, f"terrain{i}", 1.0) for i in range(TERRAIN_RAYS)],
            "terrain_normal": [flt(r, f"normal{i}", 0.5) for i in range(TERRAIN_RAYS)],
            "tip_rays": [flt(r, f"tip_ray{i}", 1.0) for i in range(TIP_RAYS)],
        }
        ref.append(b._obs(raw))
    ref = np.array(ref, dtype=np.float32)

    cols, _ = _read_columns(path)
    vec, _ = _obs_matrix(cols)
    vec = vec[:len(ref)]

    if np.allclose(ref, vec, atol=1e-5, rtol=0):
        print(f"CHECK OK: vectorized obs == per-row env._obs on {path.name} "
              f"({len(ref)} rows, max abs diff {np.abs(ref - vec).max():.2e})")
        return 0
    bad = np.argwhere(~np.isclose(ref, vec, atol=1e-5, rtol=0))
    print(f"CHECK FAILED on {path.name}: {len(bad)} mismatched cells")
    for t, c in bad[:10]:
        print(f"  frame {t} dim {c}: ref={ref[t, c]:.6f} vec={vec[t, c]:.6f}")
    return 1


def main(argv):
    args = [a for a in argv[1:] if not a.startswith("--")]
    flags = {a for a in argv[1:] if a.startswith("--")}
    raw_dir = REPO / "tas" / "demos_raw"

    if "--check" in flags:
        target = Path(args[0]) if args else sorted(raw_dir.glob("*.log"))[0]
        return _check_against_env(target)

    out = REPO / "tas" / "demos.npz"
    inputs = [Path(a) for a in args] or sorted(raw_dir.glob("*.log"))
    if not inputs:
        print(f"No captures found in {raw_dir}")
        return 1

    all_obs, all_act, kept_names, skipped = [], [], [], []
    for p in inputs:
        try:
            obs, act, peak, total, rise, preamble = load_capture(p)
        except SkipCapture as e:
            print(f"SKIP  {e}")
            skipped.append(p.name)
            continue

        # a mid-climb frame must have terrain != 1.0 and normals != 0.5 somewhere; if every ray equals its default, a column name is wrong and the geometry was blanked
        mid = len(obs) // 2
        terrain = obs[mid, 17:17 + TERRAIN_RAYS]
        normals = obs[mid, 17 + TERRAIN_RAYS:17 + 2 * TERRAIN_RAYS]
        if np.allclose(terrain, 1.0) or np.allclose(normals, 0.5):
            raise SystemExit(
                f"GATE FAILED for {p.name}: mid-frame rays are all-default "
                f"(terrain all 1.0 or normals all 0.5). column-name mismatch — "
                f"geometry blanked. Aborting; fix columns before generating demos.")

        print(f"OK    {p.name}: {len(obs)} pairs  (preamble trimmed {preamble}, "
              f"peak row {peak}/{total - preamble}, rise {rise:.1f}u)  rays "
              f"{terrain.min():.3f}..{terrain.max():.3f}")
        all_obs.append(obs)
        all_act.append(act)
        kept_names.append(p.name)

    if not all_obs:
        print(f"\nNo usable climb captures ({len(skipped)} skipped). Nothing written.")
        return 1

    obs = np.concatenate(all_obs)
    act = np.concatenate(all_act)
    # pretrain.py multiplies obs by a per-dim mask; every dim here is real, rays included, so the mask is all ones
    mask = np.ones(obs.shape[1], dtype=np.float32)
    np.savez_compressed(out, obs=obs, act=act, mask=mask)
    print(f"\nWrote {out}  obs{obs.shape} act{act.shape}")
    print(f"  kept:    {', '.join(kept_names)}")
    if skipped:
        print(f"  skipped: {', '.join(skipped)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

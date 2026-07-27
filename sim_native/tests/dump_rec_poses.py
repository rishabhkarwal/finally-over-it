#!/usr/bin/env python3
"""
dump the placed rig state at each rec-gate pose, keyed by rig body name

runs SimBackend's own _place_rig and _place_rig_with_tip and reads the 7 rig bodies just before the settle; terrain doesn't move
the control state is fresh after the snap, so only transforms and the press vector are needed

output: [{frame, px, py, seed_tip, press_dir: [x, y] | null, rig: {name: {pos: [x, y], angle, vel: [x, y], av}}}, ...]
"""
import csv
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

from sim import backend as backend_mod  # noqa: E402
from sim.backend import SimBackend, SETTLE_FRAMES  # noqa: E402

RIG_NAMES = ("Player", "Hub", "Slider", "Handle", "PoleMiddle", "Tip", "Cursor")


def load_log(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))

    def col(k):
        out = np.empty(len(rows), dtype=np.float64)
        for i, r in enumerate(rows):
            try:
                out[i] = float(r[k])
            except (ValueError, KeyError, TypeError):
                out[i] = np.nan
        return out
    return {k: col(k) for k in ("px", "py", "vx", "vy", "hammer_touching",
                                "pot_grounded", "tip_x", "tip_y")}


def read_rig(w):
    out = {}
    for name in RIG_NAMES:
        b = w.rig_bodies[name]
        p, v = b.position, b.linearVelocity
        out[name] = {"pos": [p.x, p.y], "angle": b.angle,
                     "vel": [v.x, v.y], "av": b.angularVelocity}
    return out


def main():
    log = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "tas/demos_raw/mainmap52.log")
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    use_tip = "--tip" in sys.argv
    out_path = os.path.join(HERE, "..", "rec_poses.json")

    c = load_log(log)
    px, py, vx, vy = c["px"], c["py"], c["vx"], c["vy"]
    touch, grnd = c["hammer_touching"], c["pot_grounded"]
    speed = np.hypot(vx, vy)
    qs = (speed < 0.15) & ((touch > 0.5) | (grnd > 0.5)) & np.isfinite(px) & np.isfinite(py)
    idx = np.where(qs)[0]
    pick = np.unique(idx[np.linspace(0, len(idx) - 1, min(n, len(idx))).astype(int)])

    dump_path = os.path.join(ROOT, "sim", "world_dump.json")
    be = SimBackend(dump_path=dump_path)
    w = be._world

    poses = []
    for j in pick:
        ex_px, ex_py = float(px[j]), float(py[j])
        seed_tip = use_tip and math.isfinite(c["tip_x"][j]) and math.isfinite(c["tip_y"][j])
        press_dir = None
        if seed_tip:
            tx, ty = float(c["tip_x"][j]), float(c["tip_y"][j])
            be._place_rig_with_tip(ex_px, ex_py, tx, ty)
            ddx, ddy = tx - ex_px, ty - ex_py
            dn = math.hypot(ddx, ddy)
            if dn > 1e-6:
                press_dir = [ddx / dn, ddy / dn]
        else:
            be._place_rig(ex_px, ex_py)
        poses.append({"frame": int(j), "px": ex_px, "py": ex_py,
                      "seed_tip": bool(seed_tip), "press_dir": press_dir,
                      "rig": read_rig(w)})

    json.dump({"settle_frames": SETTLE_FRAMES, "press_mag": 3.0, "poses": poses},
              open(out_path, "w"), indent=1)
    print(f"dumped {len(poses)} placed rec-gate poses -> {out_path}")


if __name__ == "__main__":
    main()

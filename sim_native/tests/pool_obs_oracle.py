#!/usr/bin/env python3
"""
oracle for the pool obs: SimBackend's canonical reset, then the same 85 physics dims as fill_obs, compared with pool_obs_native.json

SimBackend builds in a different order from the spec, so this is an approximate check that no dim is misindexed or misscaled; the exact one is pool_obs_specdiff.py
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
from sim.backend import SimBackend, TERRAIN_RAYS, TIP_RAYS  # noqa: E402

CANON_PX, CANON_PY = -44.292595, -2.4218144


def obs85(raw):
    ang = math.radians(raw.get("hammer_angle", 0.0))

    def fit(key, n, fill):
        v = raw.get(key) or [fill] * n
        return (list(v) + [fill] * n)[:n]
    terrain = fit("terrain", TERRAIN_RAYS, 1.0)
    normals = fit("terrain_normal", TERRAIN_RAYS, 0.5)
    tiprays = fit("tip_rays", TIP_RAYS, 1.0)
    return [
        raw.get("px", 0.0), raw.get("py", 0.0), raw.get("vx", 0.0), raw.get("vy", 0.0),
        math.sin(ang), math.cos(ang), raw.get("hammer_angvel", 0.0),
        raw.get("hammer_ext", 0.0), raw.get("hammer_ext_vel", 0.0),
        raw.get("tip_x", 0.0), raw.get("tip_y", 0.0),
        1.0 if raw.get("hammer_touching") else 0.0,
        1.0 if raw.get("pot_grounded") else 0.0,
        *terrain, *normals, *tiprays,
    ]


def main():
    be = SimBackend()
    be.send({"cmd": "reset", "px": CANON_PX, "py": CANON_PY})
    raw = be.recv()
    o = obs85(raw)
    native = json.load(open(os.path.join(HERE, "..", "pool_obs_native.json")))
    assert len(o) == len(native) == 85, (len(o), len(native))
    labels = (["px", "py", "vx", "vy", "sin", "cos", "angvel", "ext", "extv",
               "tipx", "tipy", "touch", "grnd"]
              + [f"terr{i}" for i in range(32)] + [f"norm{i}" for i in range(32)]
              + [f"tip{i}" for i in range(8)])
    worst = 0.0; wl = None
    for lab, a, b in zip(labels, o, native):
        d = abs(a - b)
        if d > worst:
            worst = d; wl = lab
    print(f"worst |dobs| = {worst:.4e} @ {wl}")
    # show the 8 largest
    diffs = sorted(zip(labels, o, native), key=lambda t: -abs(t[1] - t[2]))[:8]
    for lab, a, b in diffs:
        print(f"  {lab:8s} oracle={a:+.5f} native={b:+.5f} d={abs(a-b):.3e}")


if __name__ == "__main__":
    main()

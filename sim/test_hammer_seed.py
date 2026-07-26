#!/usr/bin/env python3
"""
gate: does a tip-seeded reset hold the upper mountain?

above py~300 the expert is held by a braced hammer, and a px/py-only reset drops several units
each quasi-static contact frame is reset two ways and the settled drop compared:
  baseline  px and py only
  seeded    px, py, tip_x and tip_y
the tip comes from the log, so this is not a self-consistency check

    python -m sim.test_hammer_seed
    python -m sim.test_hammer_seed --n 60 --split-py 300
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np
from Box2D import b2PolygonShape, b2ChainShape, b2LoopShape

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim.backend import SimBackend  # noqa: E402


def _terrain_verts(world):
    pts = []
    for body in world.b2world.bodies:
        if body.type != 0:      # static only
            continue
        for f in body.fixtures:
            s = f.shape
            if isinstance(s, (b2ChainShape, b2LoopShape, b2PolygonShape)):
                for v in s.vertices:
                    pts.append(tuple(body.transform * v))
    return np.array(pts)


def _load(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))

    def col(k):
        out = np.full(len(rows), np.nan)
        for i, r in enumerate(rows):
            try:
                out[i] = float(r[k])
            except (ValueError, KeyError, TypeError):
                pass
        return out

    return {k: col(k) for k in
            ("px", "py", "vx", "vy", "tip_x", "tip_y",
             "hammer_touching", "pot_grounded")}


def _settle_drop(backend, reset_msg, ex_py):
    backend.send(reset_msg)
    obs = backend.recv()
    for _ in range(30):
        backend.send({"cmd": "step", "mouse_dx": 0.0, "mouse_dy": 0.0})
        obs = backend.recv()
    return ex_py - float(obs["py"])  # positive means the sim settled below the expert


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", default="tas/demos_raw/mainmap52.log")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--speed-thresh", type=float, default=0.15)
    ap.add_argument("--split-py", type=float, default=300.0,
                    help="report lower/upper band separately at this py")
    args = ap.parse_args()

    c = _load(args.log)
    px, py = c["px"], c["py"]
    tx, ty = c["tip_x"], c["tip_y"]
    speed = np.hypot(c["vx"], c["vy"])
    touch, grnd = c["hammer_touching"], c["pot_grounded"]

    qs = (speed < args.speed_thresh) & ((touch > 0.5) | (grnd > 0.5)) \
        & np.isfinite(px) & np.isfinite(py) & np.isfinite(tx) & np.isfinite(ty)
    idx = np.where(qs)[0]
    if len(idx) == 0:
        raise SystemExit("no quasi-static contact frames with tip data")
    pick = np.unique(idx[np.linspace(0, len(idx) - 1,
                                     min(args.n, len(idx))).astype(int)])

    print("=== hammer-pose seeding gate (baseline px/py vs +tip) ===")
    print(f"log: {args.log}   frames: {len(pick)} over "
          f"py [{py[pick].min():.1f}, {py[pick].max():.1f}]\n")

    backend = SimBackend()
    verts = _terrain_verts(backend._world)

    # a frame is seedable only if sim terrain lies within reach of the tip; otherwise the brace is on geometry the sim lacks and no reset can match it
    rows = []
    for j in pick:
        tip_terr = float(np.hypot(verts[:, 0] - tx[j], verts[:, 1] - ty[j]).min())
        base = {"cmd": "reset", "px": float(px[j]), "py": float(py[j])}
        seed = {**base, "tip_x": float(tx[j]), "tip_y": float(ty[j])}
        db = _settle_drop(backend, base, float(py[j]))
        ds = _settle_drop(backend, seed, float(py[j]))
        rows.append((float(py[j]), db, ds, tip_terr))

    rows = np.array(rows)
    upper = rows[:, 0] >= args.split_py
    seedable = rows[:, 3] <= 1.0  # sim terrain within 1 unit of the tip

    print(f"{'group':>22} {'n':>4} {'base|drop|':>12} {'seed|drop|':>12} {'improved%':>10}")
    for name, mask in (("lower band", ~upper),
                       ("upper band (all)", upper),
                       ("upper band (seedable)", upper & seedable)):
        if not mask.any():
            continue
        b = np.abs(rows[mask, 1]); s = np.abs(rows[mask, 2])
        imp = 100.0 * np.mean(s < b - 1e-3)
        print(f"{name:>22} {mask.sum():4d} {np.median(b):12.2f} "
              f"{np.median(s):12.2f} {imp:10.0f}")

    n_up = int(upper.sum()); n_seed = int((upper & seedable).sum())
    print(f"\nupper-band frames with sim terrain at the tip (seedable): "
          f"{n_seed}/{n_up}")
    print("the rest brace on geometry the sim's terrain mesh doesn't hold "
          "(open space) -> un-seedable by construction.")

    # gate: on seedable frames, seeding must cut the drop well below the px/py-only baseline
    m = upper & seedable
    if m.any():
        b = np.median(np.abs(rows[m, 1])); s = np.median(np.abs(rows[m, 2]))
        ok = s <= max(0.5 * b, 2.0)
        print(f"\nGATE (seedable upper median drop halved or <=2u): "
              f"{b:.2f} -> {s:.2f}  {'PASS' if ok else 'FAIL'}")
        sys.exit(0 if ok else 1)
    else:
        print("\n(no seedable upper-band frames in this log slice)")


if __name__ == "__main__":
    main()

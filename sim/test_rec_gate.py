#!/usr/bin/env python3
"""
gate: does the sim hold the rig where the expert rested on a real .rec climb?

the log is state-only, so instead of replaying actions each quasi-static contact frame is teleported to and settled
the sim must not fall through, must not fling, and must settle in contact
passing from py ~-2 to ~539 means terrain and contacts hold along the whole climb
reset places px and py only, so this tests support at rest points, not exact hammer pose

    python -m sim.test_rec_gate
    python -m sim.test_rec_gate --log tas/demos_raw/mainmap52.log --n 40
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim.backend import SimBackend  # noqa: E402


def _load_log(path):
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

    return {k: col(k) for k in
            ("px", "py", "vx", "vy", "hammer_angle", "hammer_ext",
             "hammer_touching", "pot_grounded")}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", default="tas/demos_raw/mainmap52.log")
    ap.add_argument("--n", type=int, default=40,
                    help="quasi-static contact frames to sample across the climb")
    ap.add_argument("--speed-thresh", type=float, default=0.15,
                    help="expert |v| below this = quasi-static")
    ap.add_argument("--fall-tol", type=float, default=1.5,
                    help="sim may settle at most this far BELOW expert py")
    ap.add_argument("--rest-speed", type=float, default=0.5,
                    help="sim settled |v| must be below this (no fling)")
    args = ap.parse_args()

    c = _load_log(args.log)
    px, py, vx, vy = c["px"], c["py"], c["vx"], c["vy"]
    touch, grnd = c["hammer_touching"], c["pot_grounded"]
    speed = np.hypot(vx, vy)

    qs = (speed < args.speed_thresh) & ((touch > 0.5) | (grnd > 0.5)) \
        & np.isfinite(px) & np.isfinite(py)
    idx = np.where(qs)[0]
    if len(idx) == 0:
        raise SystemExit("no quasi-static contact frames found")

    # spread evenly over the climb, not clustered at the start
    pick = idx[np.linspace(0, len(idx) - 1, min(args.n, len(idx))).astype(int)]
    pick = np.unique(pick)

    print(f"=== REC-vs-SIM stable-support gate ===")
    print(f"log: {args.log}   quasi-static contact frames: {len(idx)}/{len(px)}"
          f"   testing {len(pick)} spread over py [{py[idx].min():.1f},"
          f" {py[idx].max():.1f}]\n")

    backend = SimBackend()
    passes = 0
    rows = []
    for j in pick:
        ex_px, ex_py = float(px[j]), float(py[j])
        backend.send({"cmd": "reset", "px": ex_px, "py": ex_py})
        obs = backend.recv()
        # a few extra zero-input steps to reach rest
        for _ in range(30):
            backend.send({"cmd": "step", "mouse_dx": 0.0, "mouse_dy": 0.0})
            obs = backend.recv()

        sim_py = float(obs["py"])
        sim_spd = float(np.hypot(obs["vx"], obs["vy"]))
        sim_contact = bool(obs.get("hammer_touching")) or bool(obs.get("pot_grounded"))

        drop = ex_py - sim_py  # positive means the sim is below the expert
        ok_support = drop <= args.fall_tol
        ok_rest = sim_spd <= args.rest_speed
        ok_contact = sim_contact
        ok = ok_support and ok_rest and ok_contact
        passes += ok
        rows.append((j, ex_py, sim_py, drop, sim_spd, sim_contact, ok))

    # report the worst frames and the spread
    print(f"{'frame':>6} {'ex_py':>8} {'sim_py':>8} {'drop':>7} {'|v|':>6}"
          f" {'contact':>8} {'ok':>4}")
    for (j, epy, spy, drop, spd, con, ok) in rows[::max(1, len(rows) // 20)]:
        print(f"{j:6d} {epy:8.2f} {spy:8.2f} {drop:7.2f} {spd:6.2f}"
              f" {str(con):>8} {'PASS' if ok else 'FAIL':>4}")

    rate = passes / len(rows)
    print(f"\nsupport-stable at real rest-points: {passes}/{len(rows)}"
          f"  ({100*rate:.0f}%)")
    fails = [r for r in rows if not r[6]]
    if fails:
        print("worst failures (largest drop):")
        for (j, epy, spy, drop, spd, con, ok) in sorted(
                fails, key=lambda r: -r[3])[:5]:
            print(f"  frame {j}: expert py {epy:.1f} -> sim py {spy:.1f}"
                  f"  drop {drop:.2f}  |v| {spd:.2f}  contact {con}")
    # gate: the sim must hold the rig at nearly all real rest points
    GATE = 0.90
    verdict = "PASS" if rate >= GATE else "FAIL"
    print(f"\nGATE (>= {GATE:.0%}): {verdict}")
    sys.exit(0 if rate >= GATE else 1)


if __name__ == "__main__":
    main()

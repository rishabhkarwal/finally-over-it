#!/usr/bin/env python3
"""
gate: native and pybox2d settle dumps from the same world_spec.json must agree body by body

fails loudly with the worst bodies, since a diverging core mustn't reach the rec gate or training

usage: diff_trajectory.py [native.json] [oracle.json] [pos_tol] [ang_tol]
the defaults are 1e-4 world units and 1e-4 rad
"""
import json
import math
import sys

HERE = __file__.rsplit("/", 1)[0]
NAT = sys.argv[1] if len(sys.argv) > 1 else HERE + "/../settle_native.json"
ORC = sys.argv[2] if len(sys.argv) > 2 else HERE + "/../settle_oracle.json"
POS_TOL = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-4
ANG_TOL = float(sys.argv[4]) if len(sys.argv) > 4 else 1e-4

nat = {r["i"]: r for r in json.load(open(NAT))}
orc = {r["i"]: r for r in json.load(open(ORC))}

if set(nat) != set(orc):
    print(f"BODY SET MISMATCH: native {len(nat)} vs oracle {len(orc)}")
    sys.exit(2)

rows = []
for i in sorted(nat):
    a, b = nat[i], orc[i]
    dp = math.dist(a["pos"], b["pos"])
    da = abs(a["angle"] - b["angle"])
    # wrap the angle difference into [-pi, pi]
    da = abs((da + math.pi) % (2 * math.pi) - math.pi)
    dv = math.dist(a["vel"], b["vel"])
    dav = abs(a["av"] - b["av"])
    rows.append((i, dp, da, dv, dav))

rows.sort(key=lambda r: r[1], reverse=True)
worst_pos = rows[0][1]
worst_ang = max(r[2] for r in rows)
n_pos_fail = sum(1 for r in rows if r[1] > POS_TOL)
n_ang_fail = sum(1 for r in rows if r[2] > ANG_TOL)

print(f"bodies={len(rows)}  pos_tol={POS_TOL:g}  ang_tol={ANG_TOL:g}")
print(f"worst |dpos|={worst_pos:.3e}  worst |dangle|={worst_ang:.3e}")
print(f"pos over tol: {n_pos_fail}   angle over tol: {n_ang_fail}")
print("\ntop 12 by |dpos|  (i, dpos, dangle, dvel, dav):")
for r in rows[:12]:
    print(f"  body {r[0]:3d}  dpos={r[1]:.3e}  dang={r[2]:.3e}  dvel={r[3]:.3e}  dav={r[4]:.3e}")

if n_pos_fail == 0 and n_ang_fail == 0:
    print("\nFIDELITY PASS — native matches oracle within tolerance.")
    sys.exit(0)
else:
    print("\nFIDELITY FAIL — native diverges from oracle. Do NOT proceed to gate/training.")
    sys.exit(1)

#!/usr/bin/env python3
"""
write the dense expert TAS trace (px, py, elapsed) to expert_trace.csv in each instance's BepInEx dir for the pace HUD (SplitsHud.cs)
the HUD looks up the nearest trace point to read the expert's time at the agent's position, replacing 10 fixed autosplitter times; about 1300 points is enough and keeps the file small
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reference_path import load_reference_path

def main():
    rp = load_reference_path(potential_scale=35.0)
    step = max(1, rp.n // 1200)
    idx = np.arange(0, rp.n, step)
    out = np.column_stack([rp.px[idx], rp.py[idx], rp._ref_t[idx]])
    lines = ["px,py,t"] + [f"{r[0]:.4f},{r[1]:.4f},{r[2]:.4f}" for r in out]
    data = "\n".join(lines) + "\n"
    dests = [os.path.expanduser("~") + "/Library/Application Support/Steam/steamapps/common/Getting Over It/BepInEx"]
    for i in [1, 2, 3, 4, 5, 6, 8, 9]:
        dests.append(os.path.expanduser("~") + f"/goi_instances/instance_{i}/BepInEx")
    n = 0
    for d in dests:
        if os.path.isdir(d):
            open(os.path.join(d, "expert_trace.csv"), "w").write(data); n += 1
    print(f"wrote expert_trace.csv ({len(out)} pts, {out[-1,2]:.1f}s) to {n} dirs")

if __name__ == "__main__":
    main()

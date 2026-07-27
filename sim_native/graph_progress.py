#!/usr/bin/env python3
"""
graph the SB3 metrics in run_logs/sim_train.log against total_timesteps, independent of the native run

graphs ep_rew_mean, episode_landmarks_mean100, episode_landmarks_max100 and episode_max_progress_mean100

usage: python3 sim_native/graph_progress.py [logpath] [outpath]
"""
import re
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LOG = sys.argv[1] if len(sys.argv) > 1 else "run_logs/sim_train.log"
OUT = sys.argv[2] if len(sys.argv) > 2 else "run_logs/progress_overnight.png"

# SB3 prints blocks like: |    key            | value    |
ROW = re.compile(r"^\|\s*([A-Za-z0-9_/]+)\s*\|\s*([-+0-9.eE]+)\s*\|")

WANT = [
    "total_timesteps",
    "ep_rew_mean",
    "episode_landmarks_mean100",
    "episode_landmarks_max100",
    "episode_max_progress_mean100",
]

# one dict per block; a block ends at total_timesteps
rows = []
cur = {}
with open(LOG, "r", errors="ignore") as f:
    for line in f:
        m = ROW.match(line)
        if not m:
            continue
        k, v = m.group(1), m.group(2)
        if k not in WANT:
            continue
        try:
            cur[k] = float(v)
        except ValueError:
            continue
        if k == "total_timesteps":
            # block boundary: flush it if it has a timestep
            rows.append(cur)
            cur = {}

# keep blocks with a timestep and at least one metric
rows = [r for r in rows if "total_timesteps" in r]
if not rows:
    print(f"No metric blocks parsed from {LOG}")
    sys.exit(1)

ts = [r["total_timesteps"] for r in rows]

def series(key):
    xs, ys = [], []
    for r in rows:
        if key in r:
            xs.append(r["total_timesteps"])
            ys.append(r[key])
    return xs, ys

panels = [
    ("ep_rew_mean", "Reward (ep_rew_mean)", "tab:blue"),
    ("episode_landmarks_mean100", "Landmarks / ep (mean-100)", "tab:green"),
    ("episode_landmarks_max100", "Landmarks best (max-100)", "tab:orange"),
    ("episode_max_progress_mean100", "Climb height (mean-100)", "tab:red"),
]

fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True)
fig.suptitle(
    "GOI overnight training progress (pybox2d sim oracle)\n"
    f"{len(rows)} logged blocks · latest step {int(ts[-1]):,}",
    fontsize=13,
)
for ax, (key, title, color) in zip(axes.flat, panels):
    xs, ys = series(key)
    if xs:
        ax.plot(xs, ys, color=color, lw=1.2)
        ax.set_title(f"{title}   (last={ys[-1]:.3g})", fontsize=10)
    else:
        ax.set_title(f"{title} (no data)", fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("total_timesteps")

fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(OUT, dpi=110)
print(f"wrote {OUT}  ({len(rows)} blocks, steps {int(ts[0]):,}..{int(ts[-1]):,})")

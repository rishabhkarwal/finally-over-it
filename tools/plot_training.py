#!/usr/bin/env python3
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


DEFAULT_TAGS = {
    "reward": ["rollout/ep_rew_mean"],
    "episode_length": ["rollout/ep_len_mean"],
    "climb": [
        "env/episode_max_height_mean100",
        "env/episode_max_height_max100",
        "env/current_max_height_mean",
    ],
    "landmarks": [
        "env/episode_landmarks_mean100",
        "env/episode_landmarks_max100",
        "env/current_landmarks_mean",
    ],
    "route_potential": [
        "env/episode_route_mean100",
        "env/episode_route_max100",
        "env/current_route_mean",
        "env/episode_max_route_potential_mean100",
        "env/episode_max_route_potential_max100",
        "env/current_max_route_potential_mean",
    ],
    "throughput": ["time/fps"],
    "critic": ["train/explained_variance", "train/value_loss"],
    "policy": ["train/approx_kl", "train/clip_fraction", "train/std"],
}


def smooth(values, window):
    if window <= 1 or len(values) < window:
        return values
    kernel = np.ones(window) / window
    padded = np.pad(values, (window - 1, 0), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def load_scalars(event_path):
    acc = EventAccumulator(str(event_path), size_guidance={"scalars": 0})
    acc.Reload()
    out = {}
    for tag in acc.Tags().get("scalars", []):
        events = acc.Scalars(tag)
        out[tag] = (
            np.array([e.step for e in events], dtype=np.int64),
            np.array([e.value for e in events], dtype=np.float64),
        )
    return out


def latest_event(run_dir):
    events = sorted(Path(run_dir).glob("events.out.tfevents.*"), key=lambda p: p.stat().st_mtime)
    if not events:
        raise FileNotFoundError(f"No TensorBoard event files found in {run_dir}")
    return events[-1]


def plot_group(name, tags, scalars, out_dir, smooth_window):
    present = [tag for tag in tags if tag in scalars]
    if not present:
        return None

    fig, ax = plt.subplots(figsize=(11, 6), dpi=160)
    for tag in present:
        steps, values = scalars[tag]
        ax.plot(steps, values, alpha=0.25, linewidth=1.0)
        ax.plot(steps, smooth(values, smooth_window), linewidth=2.0, label=tag)

    ax.set_title(name.replace("_", " ").title())
    ax.set_xlabel("Timesteps")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    out_path = out_dir / f"{name}.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def write_summary(scalars, out_dir):
    rows = []
    for tag in sorted(scalars):
        steps, values = scalars[tag]
        if len(values) == 0:
            continue
        rows.append((tag, int(steps[-1]), float(values[-1]), float(np.nanmin(values)), float(np.nanmax(values))))

    path = out_dir / "summary.md"
    with path.open("w") as f:
        f.write("| tag | latest step | latest | min | max |\n")
        f.write("|---|---:|---:|---:|---:|\n")
        for tag, step, latest, min_v, max_v in rows:
            f.write(f"| `{tag}` | {step} | {latest:.6g} | {min_v:.6g} | {max_v:.6g} |\n")
    return path


def plot_dashboard(scalars, out_dir, smooth_window):
    panels = [
        ("Reward", ["rollout/ep_rew_mean"]),
        ("Max Height", ["env/episode_max_height_mean100", "env/episode_max_height_max100"]),
        ("Route", [
            "env/episode_route_mean100",
            "env/episode_route_max100",
            "env/episode_max_route_potential_mean100",
            "env/episode_max_route_potential_max100",
        ]),
        ("FPS", ["time/fps"]),
        ("Explained Variance", ["train/explained_variance"]),
        ("Landmarks", ["env/episode_landmarks_mean100", "env/episode_landmarks_max100"]),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(14, 12), dpi=160)
    for ax, (title, tags) in zip(axes.flat, panels):
        for tag in tags:
            if tag not in scalars:
                continue
            steps, values = scalars[tag]
            ax.plot(steps, values, alpha=0.2, linewidth=0.8)
            ax.plot(steps, smooth(values, smooth_window), linewidth=1.8, label=tag)
        ax.set_title(title)
        ax.set_xlabel("Timesteps")
        ax.grid(True, alpha=0.25)
        if ax.lines:
            ax.legend(fontsize=8)
    fig.tight_layout()
    out_path = out_dir / "dashboard.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def parse_args():
    parser = argparse.ArgumentParser(description="Plot SB3/TensorBoard training curves.")
    parser.add_argument("run_dir", nargs="?", default="logs/ppo_run_14")
    parser.add_argument("--out", default="plots/ppo_run_14")
    parser.add_argument("--smooth", type=int, default=25)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    event_path = latest_event(args.run_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    scalars = load_scalars(event_path)
    written = []
    for name, tags in DEFAULT_TAGS.items():
        path = plot_group(name, tags, scalars, out_dir, args.smooth)
        if path:
            written.append(path)
    dashboard = plot_dashboard(scalars, out_dir, args.smooth)
    written.append(dashboard)
    summary = write_summary(scalars, out_dir)

    print(f"event_file={event_path}")
    for path in written:
        print(path)
    print(summary)

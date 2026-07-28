"""progress CSV and live graph for sim training (train.py --sim), kept out of the shared trainer"""
from __future__ import annotations

import os
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3.common.callbacks import BaseCallback

FIELDS = ["steps", "landmarks_earned_mean", "landmarks_earned_max",
          "height_gained_mean", "reward_delta_mean", "reward_delta_max",
          "ep_len_mean", "completions"]


class SimProgressCallback(BaseCallback):
    """
    collect per-episode landmarks and height, append a CSV row and redraw the PNG each rollout

    `name` picks run_logs/<name>.csv and .png, so parallel runs don't overwrite each other
    """

    def __init__(self, plot_every_rollouts: int = 1, name: str = "sim_progress"):
        super().__init__()
        self._earned = []
        self._height = []
        self._rdelta = []
        self._eplen = []
        self._completed = 0
        self._rollouts = 0
        self._plot_every = plot_every_rollouts
        self.CSV = os.path.join("run_logs", f"{name}.csv")
        self.PNG = os.path.join("run_logs", f"{name}.png")
        os.makedirs("run_logs", exist_ok=True)
        if not os.path.exists(self.CSV):
            with open(self.CSV, "w", newline="") as f:
                csv.writer(f).writerow(FIELDS)

    def _on_step(self) -> bool:
        # the sim env has no Monitor wrapper, so track the per-episode peak from per-step info and dones
        dones = self.locals.get("dones", [])
        for k, info in enumerate(self.locals.get("infos", [])):
            if info.get("landmarks_earned") is not None:
                self._earned.append(float(info["landmarks_earned"]))
                self._height.append(float(info.get("height_gained", 0.0)))
            if k < len(dones) and dones[k]:
                self._eplen.append(0.0)  # length not tracked without Monitor
                # spawn-independent delta reward, only present on the done step
                if info.get("episode_reward") is not None:
                    self._rdelta.append(float(info["episode_reward"]))
                if info.get("completed"):
                    self._completed += 1
        return True

    def _on_rollout_end(self) -> None:
        self._rollouts += 1
        if not self._earned:
            return
        rd = self._rdelta if self._rdelta else [0.0]
        row = [int(self.num_timesteps),
               float(np.mean(self._earned)), float(np.max(self._earned)),
               float(np.mean(self._height)),
               float(np.mean(rd)), float(np.max(rd)),
               float(np.mean(self._eplen)) if self._eplen else 0.0,
               int(self._completed)]
        with open(self.CSV, "a", newline="") as f:
            csv.writer(f).writerow(row)
        self._earned.clear(); self._height.clear()
        self._rdelta.clear(); self._eplen.clear()
        if self._rollouts % self._plot_every == 0:
            self._render()

    def _render(self) -> None:
        try:
            rows = list(csv.DictReader(open(self.CSV)))
            if len(rows) < 2:
                return
            s = np.array([float(r["steps"]) for r in rows])
            lm = np.array([float(r["landmarks_earned_mean"]) for r in rows])
            lmx = np.array([float(r["landmarks_earned_max"]) for r in rows])
            hg = np.array([float(r["height_gained_mean"]) for r in rows])
            rd = np.array([float(r.get("reward_delta_mean", 0.0) or 0.0) for r in rows])
            comp = np.array([float(r["completions"]) for r in rows])
            # rolling mean
            w = max(1, len(lm) // 40)
            sm = np.convolve(lm, np.ones(w) / w, mode="valid")
            rdsm = np.convolve(rd, np.ones(w) / w, mode="valid")
            ss = s[w - 1:]

            fig, ax = plt.subplots(3, 1, figsize=(9, 11), sharex=True)
            ax[0].plot(s, lm, color="#9bc4ff", lw=0.8, alpha=0.6, label="landmarks (raw)")
            ax[0].plot(ss, sm, color="#1f6fe0", lw=2, label=f"landmarks (smoothed w={w})")
            ax[0].plot(s, lmx, color="#e0a020", lw=0.8, alpha=0.7, label="landmarks (max)")
            ax[0].set_ylabel("landmarks earned")
            ax[0].legend(loc="upper left", fontsize=8)
            ax[0].grid(alpha=0.2)
            ax[0].set_title(f"SIM training progress — {int(s[-1]):,} steps, "
                            f"best landmarks/mean {lm.max():.2f}, completions {int(comp[-1])}")

            ax[1].plot(s, hg, color="#3fa34d", lw=1.2, label="height gained (mean)")
            ax[1].set_ylabel("height gained")
            ax[1].legend(loc="upper left", fontsize=8)
            ax[1].grid(alpha=0.2)

            # reward_delta: total per-tick reward over an episode, comparable across stages and models
            ax[2].plot(s, rd, color="#c76ad6", lw=0.8, alpha=0.5, label="reward_delta (raw)")
            ax[2].plot(ss, rdsm, color="#8e24aa", lw=2, label=f"reward_delta (smoothed w={w})")
            ax[2].set_ylabel("reward_delta")
            ax[2].set_xlabel("timesteps")
            ax[2].legend(loc="upper left", fontsize=8)
            ax[2].grid(alpha=0.2)
            ax[2].set_title(f"reward_delta — latest mean {rd[-1]:.2f}, "
                            f"best {rd.max():.2f} (spawn-independent)")
            plt.tight_layout()
            plt.savefig(self.PNG, dpi=90)
            plt.close(fig)
        except Exception as e:  # never let plotting kill training
            print(f"[sim-progress] plot skipped: {e}")

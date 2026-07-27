"""
OpenAI-ES trainer on the same native env, policy and obs as PPO, so any difference is the algorithm

PPO plateaued, and the task is deceptive (the backward fling trap, long dead ends), where population methods can escape
each generation samples `pop` antithetic eps ~ N(0, I), evaluates F(theta + sigma * eps), rank-normalises and steps theta with Adam on
    g = 1/(pop*sigma) * sum_i F_i * eps_i
fitness is the mean episode return over a fixed rollout across all envs, with PPO's reward
an SB3 PPO object provides the identical MlpPolicy and its flattening; ES never calls learn
logs go to run_logs/es_progress.{csv,png} on the same axes as the PPO graph

usage:
    python sim_native/es_train.py --n-envs 32 --pop 64 --sigma 0.02 --rollout-steps 512 --generations 100000
"""
import argparse
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sim_native"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# flatten and unflatten the SB3 MlpPolicy itself, so the network matches PPO exactly
def get_flat_params(policy):
    return torch.cat([p.data.reshape(-1) for p in policy.parameters()]).cpu().numpy()


def set_flat_params(policy, flat):
    flat_t = torch.as_tensor(flat, dtype=torch.float32)
    i = 0
    for p in policy.parameters():
        n = p.numel()
        p.data.copy_(flat_t[i:i + n].view_as(p))
        i += n


@torch.no_grad()
def act_batch(policy, obs):
    """deterministic actions for obs [N, 356], as [N, 2] in [-1, 1]"""
    obs_t = torch.as_tensor(obs, dtype=torch.float32)
    actions, _, _ = policy(obs_t, deterministic=True)
    return actions.cpu().numpy().astype(np.float32)


# rollout and fitness
def evaluate(policy, flat, env, steps):
    """load `flat`, run `steps` across all envs and return (mean return, mean height gained, mean landmarks); returns sum across auto-resets, so a longer climb scores higher"""
    set_flat_params(policy, flat)
    obs = env.reset()
    n = env.num_envs
    total = np.zeros(n, np.float64)
    heights, landmarks = [], []
    for _ in range(steps):
        acts = act_batch(policy, obs)
        obs, rewards, dones, infos = env.step(acts)
        total += rewards
        for d, info in zip(dones, infos):
            if d:
                # SB3 stashes the terminal info here on reset
                ep = info.get("episode") or info
                if "height_gained" in ep:
                    heights.append(float(ep["height_gained"]))
                if "landmarks_earned" in ep:
                    landmarks.append(float(ep["landmarks_earned"]))
    hg = float(np.mean(heights)) if heights else 0.0
    lm = float(np.mean(landmarks)) if landmarks else 0.0
    return float(np.mean(total)), hg, lm


def rank_normalize(x):
    """map fitness to centred ranks in [-0.5, 0.5], the usual OpenAI-ES shaping, robust to outliers and scale"""
    ranks = np.empty(len(x), dtype=np.float64)
    ranks[np.argsort(x)] = np.arange(len(x))
    ranks /= (len(x) - 1)
    return ranks - 0.5


# logging, on the same axes as the PPO graph
class ESLogger:
    FIELDS = ["steps", "generation", "best_return", "mean_return",
              "height_gained_mean", "landmarks_earned_mean", "sigma"]

    def __init__(self, name="es_progress"):
        os.makedirs("run_logs", exist_ok=True)
        self.CSV = os.path.join("run_logs", f"{name}.csv")
        self.PNG = os.path.join("run_logs", f"{name}.png")
        if not os.path.exists(self.CSV):
            with open(self.CSV, "w", newline="") as f:
                csv.writer(f).writerow(self.FIELDS)

    def log(self, row):
        with open(self.CSV, "a", newline="") as f:
            csv.writer(f).writerow([row[k] for k in self.FIELDS])
        self._plot()

    def _plot(self):
        try:
            import numpy as _np
            data = _np.genfromtxt(self.CSV, delimiter=",", names=True)
            if data.size < 2:
                return
            steps = data["steps"]
            fig, ax = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
            ax[0].plot(steps, data["height_gained_mean"], color="tab:green")
            ax[0].set_ylabel("height gained (mean)")
            ax[0].set_title("OpenAI-ES on native GOI (same env/obs/net as PPO)")
            ax[0].grid(alpha=0.3)
            ax[1].plot(steps, data["landmarks_earned_mean"], color="tab:blue",
                       label="landmarks")
            ax[1].plot(steps, data["mean_return"] / max(1.0,
                       _np.nanmax(_np.abs(data["mean_return"]))) *
                       _np.nanmax(data["landmarks_earned_mean"] + 1e-9),
                       color="tab:orange", alpha=0.5, label="mean return (scaled)")
            ax[1].set_ylabel("landmarks earned (mean)")
            ax[1].set_xlabel("env steps")
            ax[1].grid(alpha=0.3)
            ax[1].legend(loc="upper left")
            fig.tight_layout()
            fig.savefig(self.PNG, dpi=90)
            plt.close(fig)
        except Exception as e:  # never let plotting kill the run
            print(f"[es] plot skipped: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-envs", type=int, default=32)
    ap.add_argument("--pop", type=int, default=64,
                    help="population size (antithetic, so this many PAIRS/2 dirs)")
    ap.add_argument("--sigma", type=float, default=0.02, help="perturbation std")
    ap.add_argument("--lr", type=float, default=0.01, help="Adam step size")
    ap.add_argument("--rollout-steps", type=int, default=512,
                    help="env steps per fitness evaluation")
    ap.add_argument("--generations", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--vecnorm", default=None,
                    help="optional VecNormalize .pkl to warm obs stats")
    ap.add_argument("--init-from", default=None,
                    help="optional PPO .zip to seed theta (else random init)")
    ap.add_argument("--save-dir", default="checkpoints_es")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)

    # same env pipeline as PPO: stacked, normalised, obs 356
    from train import build_native_vec_env, make_model
    env = build_native_vec_env(args.n_envs, vecnorm_path=args.vecnorm)

    # a PPO object only for its identical MlpPolicy
    class _A:  # minimal args make_model expects
        pass
    ma = _A()
    ma.lr = 3e-4; ma.n_steps = args.rollout_steps; ma.batch_size = args.n_envs
    ma.n_epochs = 4; ma.gamma = 0.99; ma.seed = args.seed
    # make_model reads many fields, so build PPO directly
    from stable_baselines3 import PPO
    model = PPO("MlpPolicy", env, device="cpu",
                policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
                seed=args.seed, n_steps=args.rollout_steps)
    policy = model.policy
    policy.set_training_mode(False)

    if args.init_from and Path(args.init_from).exists():
        seed_model = PPO.load(args.init_from, device="cpu")
        theta = get_flat_params(seed_model.policy)
        print(f"[es] seeded theta from {args.init_from}")
    else:
        theta = get_flat_params(policy)
    dim = theta.size
    print(f"[es] policy params={dim}  pop={args.pop}  sigma={args.sigma}  "
          f"rollout={args.rollout_steps} steps x {args.n_envs} envs")

    # Adam state
    m = np.zeros(dim); v = np.zeros(dim)
    b1, b2, eps = 0.9, 0.999, 1e-8

    logger = ESLogger()
    total_env_steps = 0
    half = args.pop // 2  # antithetic pairs

    for gen in range(args.generations):
        # antithetic noise: eps and -eps halve the gradient variance
        noise = rng.standard_normal((half, dim)).astype(np.float32)
        fits = np.zeros(args.pop, np.float64)
        hgs, lms = [], []
        for j in range(half):
            for sgn, idx in ((+1.0, 2 * j), (-1.0, 2 * j + 1)):
                cand = theta + sgn * args.sigma * noise[j]
                f, hg, lm = evaluate(policy, cand, env, args.rollout_steps)
                fits[idx] = f
                hgs.append(hg); lms.append(lm)
                total_env_steps += args.rollout_steps * args.n_envs

        # rank-normalise, then estimate the gradient over antithetic pairs
        shaped = rank_normalize(fits)
        g = np.zeros(dim, np.float64)
        for j in range(half):
            g += (shaped[2 * j] - shaped[2 * j + 1]) * noise[j]
        g /= (args.pop * args.sigma)
        # ascend: theta += lr * Adam(g)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * (g * g)
        t = gen + 1
        mhat = m / (1 - b1 ** t)
        vhat = v / (1 - b2 ** t)
        theta = theta + args.lr * mhat / (np.sqrt(vhat) + eps)

        best = float(np.max(fits)); mean = float(np.mean(fits))
        hg_mean = float(np.mean(hgs)) if hgs else 0.0
        lm_mean = float(np.mean(lms)) if lms else 0.0
        logger.log(dict(steps=total_env_steps, generation=gen,
                        best_return=best, mean_return=mean,
                        height_gained_mean=hg_mean,
                        landmarks_earned_mean=lm_mean, sigma=args.sigma))
        print(f"[es] gen {gen:4d}  steps {total_env_steps:>10d}  "
              f"best {best:8.2f}  mean {mean:8.2f}  "
              f"height {hg_mean:6.2f}  landmarks {lm_mean:5.2f}")

        if gen % 20 == 0:
            set_flat_params(policy, theta)
            model.save(os.path.join(args.save_dir, f"goi_es_gen{gen}"))

    env.close()


if __name__ == "__main__":
    main()

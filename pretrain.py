#!/usr/bin/env python3
"""
behaviour cloning warm start: train on demos and save weights for train.py

demos/expert_technique.npz comes from video, so only hammer slots are real and the rest are masked out of the loss
play_log.csv is a local recording, so every slot is real, but it is one non-expert run

usage:
    python3 pretrain.py                        # expert video demos
    python3 pretrain.py --demos play_log.csv   # the old local recording
"""
import argparse
import csv
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from environment import ACTION_REPEAT
from train import FRAME_STACK

LOG_FILE   = "demos/expert_technique.npz"
OUT_FILE   = "bc_policy.pth"
OBS_STATS_FILE = "bc_obs_stats.npz"
EPOCHS     = 200
BATCH_SIZE = 256
LR         = 1e-3
CLIP_OBS   = 10.0
# std floors, so a slot that barely varies in the demos isn't blown up into noise; sensors are already in [0, 1]
MIN_OBS_STD_BODY = np.array([1.0, 1.0, 3.0, 3.0, 0.05, 0.05, 50.0, 0.05, 25.0],
                            dtype=np.float64)


def load_npz(path):
    """expert demos plus the mask of which slots are real"""
    d = np.load(path)
    obs, act = d["obs"].astype(np.float32), d["act"].astype(np.float32)
    mask = d["mask"].astype(np.float32) if "mask" in d else np.ones(obs.shape[1], np.float32)
    print(f"  {len(obs)} demonstration frames, {obs.shape[1]} obs dims, "
          f"{int(mask.sum())} of them real")
    return obs, act, mask


def load_demos(path):
    rows = []
    with open(path) as f:
        for row in csv.DictReader(f):
            rows.append(row)

    # (obs, action) pairs; with no raw mouse input, the action is approximated from the hammer velocities
    obs_list, act_list = [], []
    for i in range(len(rows) - ACTION_REPEAT):
        r = rows[i]
        r_next = rows[i + ACTION_REPEAT]

        angle_rad = np.deg2rad(float(r["hammer_angle"]))
        obs = np.array([
            float(r["px"]),
            float(r["py"]),
            float(r.get("vx", 0)),
            float(r.get("vy", 0)),
            np.sin(angle_rad),
            np.cos(angle_rad),
            float(r["hammer_angvel"]),
            float(r["hammer_ext"]),
            float(r.get("hammer_ext_vel", 0)),
        ], dtype=np.float32)

        # hammer_angvel follows mouse_dx and hammer_ext_vel follows mouse_dy; scale to [-30, 30]
        dx = float(r_next["hammer_angvel"]) / 432.0
        dy = float(r_next["hammer_ext_vel"]) / 435.0
        action = np.clip([dx, dy], -30.0, 30.0).astype(np.float32)

        obs_list.append(obs)
        act_list.append(action)

    return np.array(obs_list), np.array(act_list)


def normalise_obs(obs):
    n = obs.shape[1]
    floor = np.ones(n, dtype=np.float64) * 0.05
    floor[:len(MIN_OBS_STD_BODY)] = MIN_OBS_STD_BODY
    mean = obs.mean(axis=0).astype(np.float64)
    std = np.maximum(obs.std(axis=0).astype(np.float64), floor)
    var = std * std
    obs_norm = np.clip((obs - mean) / np.sqrt(var), -CLIP_OBS, CLIP_OBS)
    return obs_norm.astype(np.float32), mean, var


def build_policy_net(obs_dim, act_dim=2, hidden=256):
    return nn.Sequential(
        nn.Linear(obs_dim, hidden), nn.Tanh(),
        nn.Linear(hidden, hidden),  nn.Tanh(),
        nn.Linear(hidden, act_dim), nn.Tanh(),
    )


def train_bc(obs, acts):
    obs_t  = torch.tensor(obs)
    acts_t = torch.tensor(acts) / 30.0  # normalise to [-1, 1] for the tanh output

    dataset = TensorDataset(obs_t, acts_t)
    loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    net  = build_policy_net(obs.shape[1])
    opt  = torch.optim.Adam(net.parameters(), lr=LR)
    loss_fn = nn.MSELoss()

    for epoch in range(EPOCHS):
        total = 0.0
        for xb, yb in loader:
            pred = net(xb)
            loss = loss_fn(pred, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        if (epoch + 1) % 20 == 0:
            print(f"  epoch {epoch+1}/{EPOCHS}  loss={total/len(loader):.5f}")

    return net


def inject_weights(bc_net, ppo_model):
    """copy BC weights into the PPO policy (mlp_extractor and action_net)"""
    ppo_params = dict(ppo_model.policy.named_parameters())
    bc_params  = dict(bc_net.named_parameters())

    # SB3 MlpPolicy layout: mlp_extractor.policy_net.{0,2}.{weight,bias} and action_net.{weight,bias}
    mapping = {
        "0.weight": "mlp_extractor.policy_net.0.weight",
        "0.bias":   "mlp_extractor.policy_net.0.bias",
        "2.weight": "mlp_extractor.policy_net.2.weight",
        "2.bias":   "mlp_extractor.policy_net.2.bias",
        "4.weight": "action_net.weight",
        "4.bias":   "action_net.bias",
    }
    with torch.no_grad():
        for bc_key, ppo_key in mapping.items():
            if bc_key in bc_params and ppo_key in ppo_params:
                if bc_params[bc_key].shape == ppo_params[ppo_key].shape:
                    # the BC head is in [-1, 1], while PPO's Gaussian mean is in the env action scale
                    scale = 30.0 if bc_key.startswith("4.") else 1.0
                    ppo_params[ppo_key].copy_(bc_params[bc_key] * scale)
                    print(f"  copied {bc_key} → {ppo_key}")
                else:
                    print(f"  [skip] shape mismatch {bc_key}: "
                          f"{bc_params[bc_key].shape} vs {ppo_params[ppo_key].shape}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--demos", default=LOG_FILE,
                    help="Expert .npz from tools/video_to_demos.py, or play_log.csv")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    args = ap.parse_args()
    EPOCHS = args.epochs

    print(f"Loading demonstrations from {args.demos}...")
    if args.demos.endswith(".npz"):
        obs, acts, mask = load_npz(args.demos)
    else:
        obs, acts = load_demos(args.demos)
        mask = np.ones(obs.shape[1], dtype=np.float32)
        print(f"  {len(obs)} transitions loaded")

    # repeat each demo frame across FRAME_STACK, since video has no frame history; PPO learns the motion part
    if FRAME_STACK > 1:
        obs = np.tile(obs, (1, FRAME_STACK))
        mask = np.tile(mask, FRAME_STACK)
        print(f"  tiled across {FRAME_STACK} stacked frames -> {obs.shape[1]} dims")

    obs, obs_mean, obs_var = normalise_obs(obs)

    # zero the unobserved slots after normalising, so invented values can't influence the network
    obs = obs * mask[None, :]

    print("\nTraining behavioural cloning policy...")
    bc_net = train_bc(obs, acts)
    torch.save(bc_net.state_dict(), OUT_FILE)
    np.savez(
        OBS_STATS_FILE,
        mean=obs_mean,
        var=obs_var,
        mask=mask,
        count=np.array([len(obs)], dtype=np.float64),
        clip_obs=np.array([CLIP_OBS], dtype=np.float64),
    )
    print(f"\nSaved BC weights to {OUT_FILE}")
    print(f"Saved BC observation stats to {OBS_STATS_FILE}")
    print("Run train.py — it will load these weights automatically.")

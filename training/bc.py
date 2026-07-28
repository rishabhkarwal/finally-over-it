"""behavioural-cloning warm start: obs stats, weight transplant and noise"""
from pathlib import Path

import numpy as np
import torch

MIN_BC_OBS_STD = np.array([1.0, 1.0, 3.0, 3.0, 0.05, 0.05, 50.0, 0.05, 25.0], dtype=np.float64)


def load_bc_obs_stats(vec_env, path):
    path = Path(path)
    if not path.exists():
        print(f"[warn] BC observation stats not found: {path}")
        return False

    stats = np.load(path)
    mean = stats["mean"].astype(np.float64)
    var = stats["var"].astype(np.float64)
    # the floor was written for the original 9-dim obs; pad it to the demos' width so the sensor slots get a small floor instead of crashing the load
    floor = np.full(var.shape, 0.05, dtype=np.float64)
    n = min(len(MIN_BC_OBS_STD), len(floor))
    floor[:n] = MIN_BC_OBS_STD[:n]
    var = np.maximum(var, floor * floor)
    count = float(stats["count"][0]) if "count" in stats.files else 1.0

    # stats are saved at the stacked width to match the BC net, but VecNormalize sits under the stack and sees one frame, so take the first frame's slice; the full width breaks the first reset with a broadcast error
    target = vec_env.obs_rms.mean.shape[0]
    if mean.shape[0] != target:
        if mean.shape[0] % target == 0:
            mean, var = mean[:target], var[:target]
        else:
            print(f"[warn] BC obs stats width {mean.shape[0]} is not compatible "
                  f"with the env's {target}")
            return False

    vec_env.obs_rms.mean = mean
    vec_env.obs_rms.var = var
    vec_env.obs_rms.count = count
    print(f"Loaded BC observation stats from {path}")
    return True


def load_bc_policy(model, path):
    path = Path(path)
    if not path.exists():
        print(f"[warn] BC policy not found: {path}; starting PPO from scratch")
        return

    bc_params = torch.load(path, map_location="cpu")
    ppo_params = dict(model.policy.named_parameters())
    mapping = {
        "0.weight": "mlp_extractor.policy_net.0.weight",
        "0.bias":   "mlp_extractor.policy_net.0.bias",
        "2.weight": "mlp_extractor.policy_net.2.weight",
        "2.bias":   "mlp_extractor.policy_net.2.bias",
        "4.weight": "action_net.weight",
        "4.bias":   "action_net.bias",
    }

    copied = 0
    with torch.no_grad():
        for bc_key, ppo_key in mapping.items():
            bc_tensor = bc_params.get(bc_key)
            ppo_tensor = ppo_params.get(ppo_key)
            if bc_tensor is None or ppo_tensor is None:
                print(f"  [skip] missing BC mapping {bc_key} -> {ppo_key}")
                continue
            if bc_tensor.shape != ppo_tensor.shape:
                print(f"  [skip] shape mismatch {bc_key}: {bc_tensor.shape} vs {ppo_tensor.shape}")
                continue
            # the BC net's tanh-normalised actions in [-1, 1] match the env's Box([-1, -1], [1, 1]), so copy them unscaled
            scale = 1.0
            ppo_tensor.copy_(bc_tensor.to(ppo_tensor.device) * scale)
            copied += 1
            print(f"  copied {bc_key} -> {ppo_key}")

    print(f"Loaded {copied}/{len(mapping)} BC tensors from {path}")


def perturb_policy(model, std):
    if std <= 0:
        return

    with torch.no_grad():
        for name, param in model.policy.named_parameters():
            if "value_net" in name or ".vf_" in name or "vf_net" in name:
                continue
            param.add_(torch.randn_like(param) * std)
    print(f"Applied offspring policy noise std={std:g}")

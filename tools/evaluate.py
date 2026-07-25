#!/usr/bin/env python3
"""
evaluate a policy from the real start position, with no curriculum teleports
training metrics seed max_height with the spawn height and landmark_count with every landmark the spawn already meets, so a stage-4 episode reports 47.43 height and 10 landmarks before acting
this forces GOI_MAX_CURRICULUM_STAGE=0 and reports height gained and landmarks earned after spawn; --random gives the do-nothing baseline
"""
import argparse
import os
import sys

# must be set before the env subprocesses import environment.py
os.environ.setdefault("GOI_MAX_CURRICULUM_STAGE", "0")

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import (
    DummyVecEnv, SubprocVecEnv, VecFrameStack, VecNormalize)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from environment import GettingOverItEnv, CURRICULUM_SPAWNS  # noqa: E402
from train import FRAME_STACK  # noqa: E402  keep the wrapper chain identical

SPAWN_PY = CURRICULUM_SPAWNS[0][0]
SPAWN_PX = CURRICULUM_SPAWNS[0][1]


def _wrap(vec, training):
    """same wrapper chain as train.py, which normalises and then stacks frames; without the stack the policy gets one frame and fails the shape check, or mis-scales when the widths happen to match"""
    vec.training = training
    vec.norm_reward = False
    if FRAME_STACK > 1:
        vec = VecFrameStack(vec, n_stack=FRAME_STACK)
    return vec


def make_env(port):
    def _init():
        return GettingOverItEnv(port=port)
    return _init


def make_sim_env():
    """transfer test: the same env on the Box2D SimBackend instead of a live game, with the same wrappers, policy and VecNormalize stats"""
    def _init():
        from sim.backend import SimBackend
        return GettingOverItEnv(backend=SimBackend())
    return _init


def evaluate(model, vec, episodes, deterministic, random_policy=False):
    obs = vec.reset()
    n = vec.num_envs
    results = []
    live = [dict(max_py=SPAWN_PY, max_px=SPAWN_PX, marks=0, steps=0) for _ in range(n)]

    while len(results) < episodes:
        if random_policy:
            action = np.array([vec.action_space.sample() for _ in range(n)])
        else:
            action, _ = model.predict(obs, deterministic=deterministic)
        obs, _reward, dones, infos = vec.step(action)

        for i, info in enumerate(infos):
            live[i]["max_py"] = max(live[i]["max_py"], info.get("max_height", SPAWN_PY))
            live[i]["max_px"] = max(live[i]["max_px"], info.get("max_px", SPAWN_PX))
            live[i]["marks"] = max(live[i]["marks"], info.get("landmark_count", 0))
            live[i]["steps"] += 1
            if dones[i]:
                live[i]["completed"] = bool(info.get("completed", False))
                results.append(live[i])
                live[i] = dict(max_py=SPAWN_PY, max_px=SPAWN_PX, marks=0, steps=0)
    return results[:episodes]


def report(label, results):
    gained = np.array([r["max_py"] - SPAWN_PY for r in results])
    px_adv = np.array([r["max_px"] - SPAWN_PX for r in results])
    marks = np.array([r["marks"] for r in results])
    steps = np.array([r["steps"] for r in results])
    wins = sum(1 for r in results if r.get("completed"))

    print(f"\n=== {label}  ({len(results)} episodes from the start platform) ===")
    print(f"  height gained above spawn : mean {gained.mean():7.2f}   "
          f"median {np.median(gained):7.2f}   best {gained.max():7.2f}")
    print(f"  rightward progress (px)   : mean {px_adv.mean():7.2f}   best {px_adv.max():7.2f}")
    print(f"  landmarks earned          : mean {marks.mean():7.2f}   best {marks.max():4d}")
    print(f"  episode length            : mean {steps.mean():7.0f}")
    print(f"  completions               : {wins}")
    return dict(mean_gain=gained.mean(), best_gain=gained.max(),
                mean_marks=marks.mean(), best_marks=int(marks.max()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model")
    ap.add_argument("--vecnorm")
    ap.add_argument("--ports", default="9999,10000,10001")
    ap.add_argument("--episodes", type=int, default=12)
    ap.add_argument("--stochastic", action="store_true",
                    help="Sample actions instead of taking the mean.")
    ap.add_argument("--random", action="store_true",
                    help="Ignore the model and act randomly, as a floor baseline.")
    ap.add_argument("--label", default=None)
    ap.add_argument("--sim", action="store_true",
                    help="Phase 5: drive the env with the Box2D SimBackend "
                         "(in-process) instead of live game sockets.")
    args = ap.parse_args()

    if args.sim:
        # in-process Box2D worlds; --ports sets how many
        n = len(args.ports.split(","))
        env = DummyVecEnv([make_sim_env() for _ in range(n)])
    else:
        ports = [int(p) for p in args.ports.split(",")]
        env = SubprocVecEnv([make_env(p) for p in ports])

    model = None
    if args.random:
        vec = _wrap(VecNormalize(env, norm_obs=True, norm_reward=False, clip_obs=10.0),
                    training=False)
    else:
        if args.vecnorm and os.path.exists(args.vecnorm):
            vec = VecNormalize.load(args.vecnorm, env)
        else:
            print("[warn] no VecNormalize stats — observations will be mis-scaled "
                  "and the result will understate the policy")
            vec = VecNormalize(env, norm_obs=True, norm_reward=False, clip_obs=10.0)
        vec = _wrap(vec, training=False)
        model = PPO.load(args.model, device="cpu")
        exp = model.observation_space.shape[0]
        got = vec.observation_space.shape[0]
        if exp != got:
            raise SystemExit(
                f"observation mismatch: policy expects {exp}, env provides {got}. "
                f"The evaluation wrapper chain must match training exactly.")

    label = args.label or ("random policy" if args.random else os.path.basename(args.model))
    try:
        results = evaluate(model, vec, args.episodes,
                           deterministic=not args.stochastic,
                           random_policy=args.random)
        report(label, results)
    finally:
        vec.close()


if __name__ == "__main__":
    main()

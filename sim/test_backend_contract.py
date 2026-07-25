"""
check that GettingOverItEnv(backend=SimBackend(...)) works as a drop-in for the TCP game

  schema    obs shape, finiteness and bounds, reward finiteness, info keys
  dynamics  extension input raises hammer_ext, null input keeps the pot still, steps/s over 2000 random steps

    python3 -m sim.test_backend_contract
"""
from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("GOI_MAX_CURRICULUM_STAGE", "0")

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from environment import GettingOverItEnv  # noqa: E402
from sim.backend import SimBackend  # noqa: E402


def make_env():
    backend = SimBackend()
    env = GettingOverItEnv(backend=backend)
    return env


def test_schema():
    print("=== Part (a): SCHEMA gate ===")
    env = make_env()
    obs, info = env.reset()

    assert obs.shape == (89,), f"expected shape (89,), got {obs.shape}"
    assert np.all(np.isfinite(obs)), "reset obs contains non-finite values"

    low = env.observation_space.low
    high = env.observation_space.high
    below = np.where(obs < low)[0]
    above = np.where(obs > high)[0]
    if len(below) or len(above):
        print(f"  [WARN] reset obs out of bounds -- below idx={below.tolist()} "
              f"vals={obs[below].tolist()}; above idx={above.tolist()} "
              f"vals={obs[above].tolist()}")

    rng = np.random.default_rng(0)
    min_obs = obs.copy()
    max_obs = obs.copy()
    n_steps = 100
    for i in range(n_steps):
        action = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
        obs, reward, terminated, truncated, info = env.step(action)
        assert np.all(np.isfinite(obs)), f"step {i}: obs contains non-finite values"
        assert np.isfinite(reward), f"step {i}: reward non-finite ({reward})"
        min_obs = np.minimum(min_obs, obs)
        max_obs = np.maximum(max_obs, obs)
        if terminated or truncated:
            obs, info = env.reset()

    for key in ("height", "landmarks_earned", "curriculum_stage"):
        assert key in info, f"info missing key {key!r}: {sorted(info.keys())}"

    below = np.where(min_obs < low)[0]
    above = np.where(max_obs > high)[0]
    if len(below) or len(above):
        print(f"  [WARN] over {n_steps} steps, obs exceeded observation_space bounds:")
        for idx in below:
            print(f"    dim {idx}: min={min_obs[idx]:.4f} < low={low[idx]:.4f}")
        for idx in above:
            print(f"    dim {idx}: max={max_obs[idx]:.4f} > high={high[idx]:.4f}")
    else:
        print(f"  obs stayed within observation_space bounds over {n_steps} steps.")

    print(f"  obs shape={obs.shape}, all finite, {n_steps} random steps OK.")
    print(f"  info keys: {sorted(info.keys())}")
    env.close()
    return min_obs, max_obs


def test_dynamics():
    print("=== Part (b): SANITY DYNAMICS gate ===")
    env = make_env()
    obs, info = env.reset()

    # extension direction
    ext_idx = 7  # index 7 is hammer_ext in the obs layout
    ext0 = obs[ext_idx]
    # push mouse_dy positive for 60 steps, as in dy_p05
    for _ in range(60):
        obs, reward, terminated, truncated, info = env.step(
            np.array([0.0, 0.5], dtype=np.float32))
        if terminated or truncated:
            break
    ext1 = obs[ext_idx]
    ext_moved_positive = ext1 > ext0
    print(f"  hammer_ext: {ext0:.5f} -> {ext1:.5f} "
          f"(moved +: {ext_moved_positive})")

    # null input rest
    obs, info = env.reset()
    py0 = obs[1]
    max_drift = 0.0
    for _ in range(120):
        obs, reward, terminated, truncated, info = env.step(
            np.array([0.0, 0.0], dtype=np.float32))
        max_drift = max(max_drift, abs(obs[1] - py0))
        if terminated or truncated:
            break
    print(f"  null-input py drift over 120 steps: max={max_drift:.5f} "
          f"(threshold 0.05)")
    rest_ok = max_drift < 0.05

    # steps/s battery, also checking obs bounds under aggressive actions
    obs, info = env.reset()
    rng = np.random.default_rng(1)
    n = 2000
    low = env.observation_space.low
    high = env.observation_space.high
    min_obs = obs.copy()
    max_obs = obs.copy()
    t0 = time.perf_counter()
    for _ in range(n):
        action = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
        obs, reward, terminated, truncated, info = env.step(action)
        min_obs = np.minimum(min_obs, obs)
        max_obs = np.maximum(max_obs, obs)
        if terminated or truncated:
            obs, info = env.reset()
    dt = time.perf_counter() - t0
    sps = n / dt
    print(f"  {n} random-action steps in {dt:.3f}s -> {sps:.1f} steps/sec "
          f"(single env, pure python)")

    below = np.where(min_obs < low)[0]
    above = np.where(max_obs > high)[0]
    if len(below) or len(above):
        print(f"  [WARN] over {n} aggressive-action steps, obs exceeded bounds:")
        for idx in below:
            print(f"    dim {idx}: min={min_obs[idx]:.4f} < low={low[idx]:.4f}")
        for idx in above:
            print(f"    dim {idx}: max={max_obs[idx]:.4f} > high={high[idx]:.4f}")
    else:
        print(f"  obs stayed within observation_space bounds over {n} aggressive steps.")

    env.close()
    return ext_moved_positive, rest_ok, sps


if __name__ == "__main__":
    min_obs, max_obs = test_schema()
    ext_ok, rest_ok, sps = test_dynamics()
    print("=== Summary ===")
    print(f"  extension direction OK: {ext_ok}")
    print(f"  rest-drift OK (<0.05): {rest_ok}")
    print(f"  steps/sec: {sps:.1f}")

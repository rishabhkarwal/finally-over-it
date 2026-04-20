#!/usr/bin/env python3
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from environment import GettingOverItEnv

PORTS = [9999, 10000]


def make_env(port):
    def _init():
        return Monitor(
            GettingOverItEnv(port=port),
            info_keywords=("height", "max_height", "game_time", "completed"),
        )
    return _init


if __name__ == "__main__":
    vec_env = SubprocVecEnv([make_env(p) for p in PORTS])

    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=dict(
            net_arch=dict(pi=[256, 256], vf=[256, 256]),
            activation_fn=torch.nn.Tanh,
        ),
        device="cpu",  # MPS does not help MLP policies
        tensorboard_log="./logs/",
        verbose=1,
    )

    checkpoint_cb = CheckpointCallback(
        save_freq=100_000,
        save_path="./checkpoints/",
        name_prefix="goi_ppo",
    )

    model.learn(
        total_timesteps=50_000_000,
        callback=checkpoint_cb,
        tb_log_name="ppo_run_1",
    )
    model.save("goi_ppo_final")

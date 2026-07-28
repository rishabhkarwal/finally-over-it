"""PPO model construction"""
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.utils import LinearSchedule


def make_model(vec_env, args):
    return PPO(
        policy="MlpPolicy",
        env=vec_env,
        # linear LR decay from 3e-4 to 1e-5 over the run
        learning_rate=LinearSchedule(args.learning_rate_start, args.learning_rate_end, 1.0),
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        gamma=0.99,
        gae_lambda=0.90,
        clip_range=0.2,
        ent_coef=args.ent_coef,
        vf_coef=0.5,
        max_grad_norm=0.5,
        # gSDE explores in smooth sweeps instead of per-step jitter
        use_sde=True,
        sde_sample_freq=4,
        policy_kwargs=dict(
            net_arch=dict(pi=[256, 256], vf=[256, 256]),
            activation_fn=torch.nn.Tanh,
        ),
        device=args.device,
        tensorboard_log="./logs/",
        verbose=1,
    )

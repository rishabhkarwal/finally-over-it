"""argument parsing and the training entry point"""
import argparse

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
from stable_baselines3.common.utils import LinearSchedule

from training.bc import load_bc_obs_stats, load_bc_policy, perturb_policy
from training.callbacks import (
    BestEpisodeCallback,
    MetricsCallback,
    NativeStageZeroEval,
    StageZeroEval,
)
from training.env_factory import build_native_vec_env, build_sim_vec_env, build_vec_env
from training.model import make_model

DEFAULT_PORTS = [9999, 10000]
DEFAULT_TIMESTEPS = 50_000_000
DEFAULT_CHECKPOINT_STEPS = 300_000
DEFAULT_BC_PATH = "bc_policy.pth"
DEFAULT_BC_STATS_PATH = "bc_obs_stats.npz"


def parse_ports(value):
    return [int(p.strip()) for p in value.split(",") if p.strip()]


def parse_args():
    parser = argparse.ArgumentParser(description="Train the Getting Over It PPO agent.")
    parser.add_argument("--sim", action="store_true",
                        help="Train in the in-process Box2D sim (headless, no "
                             "game sockets). Lower-mountain validated band.")
    parser.add_argument("--native", action="store_true",
                        help="Train on the native-Box2D WorldPool (sim_native/): "
                             "N worlds in ONE C++ process, multithreaded, no per-env "
                             "subprocess. Physics bit-identical to the pybox2d oracle.")
    parser.add_argument("--sim-envs", type=int, default=8,
                        help="Number of parallel in-process sim/native envs.")
    parser.add_argument("--ports", default=",".join(map(str, DEFAULT_PORTS)))
    parser.add_argument("--eval-port", type=int, default=None,
                        help="Dedicated game instance for stage-0 evaluation. Must not "
                             "be one of --ports.")
    parser.add_argument("--eval-freq", type=int, default=50000,
                        help="Environment steps between stage-0 evaluations.")
    parser.add_argument("--timesteps", type=int, default=DEFAULT_TIMESTEPS)
    parser.add_argument("--resume", default=None, help="Path to a PPO .zip checkpoint")
    parser.add_argument("--vecnorm", default=None, help="Path to VecNormalize stats when resuming")
    parser.add_argument("--bc", default=DEFAULT_BC_PATH, help="Behavioural cloning weights for a fresh run")
    parser.add_argument("--bc-stats", default=DEFAULT_BC_STATS_PATH,
                        help="Observation normalisation stats saved by pretrain.py")
    parser.add_argument("--no-bc", action="store_true", help="Disable BC warm-start for fresh runs")
    parser.add_argument("--force-bc", action="store_true",
                        help="Load BC weights even when matching observation stats are missing")
    parser.add_argument("--checkpoint-dir", default="./checkpoints/")
    parser.add_argument("--checkpoint-freq", type=int, default=DEFAULT_CHECKPOINT_STEPS,
                        help="Approximate environment timesteps between checkpoints")
    parser.add_argument("--log-name", default="ppo_run")
    parser.add_argument("--output-model", default="goi_ppo_final")
    parser.add_argument("--output-vecnorm", default="goi_vecnorm.pkl")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--learning-rate-start", type=float, default=3e-4)
    parser.add_argument("--learning-rate-end", type=float, default=1e-5)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--n-steps", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--n-epochs", type=int, default=3)
    parser.add_argument("--policy-noise-std", type=float, default=0.0,
                        help="Add small Gaussian noise to policy weights after loading/resume.")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.native:
        ports = list(range(args.sim_envs))
        vec_env = build_native_vec_env(args.sim_envs, args.vecnorm)
        print(f"[native] training on {args.sim_envs}-world native-Box2D pool "
              f"(sim_native/, physics bit-identical to pybox2d oracle)")
    elif args.sim:
        # headless Box2D sim: n_envs stands in for len(ports) in the callback denominators
        ports = list(range(args.sim_envs))
        vec_env = build_sim_vec_env(args.sim_envs, args.vecnorm)
        print(f"[sim] training in {args.sim_envs} in-process Box2D envs "
              f"(lower-mountain validated band)")
    else:
        ports = parse_ports(args.ports)
        vec_env = build_vec_env(ports, args.vecnorm)

    if args.resume:
        if not args.vecnorm:
            print("[warn] Resuming without VecNormalize stats; observations will use fresh normalisation.")
        print(f"Loading PPO checkpoint from {args.resume}")
        resume_lr = LinearSchedule(args.learning_rate_start, args.learning_rate_end, 1.0)
        model = PPO.load(
            args.resume,
            env=vec_env,
            device=args.device,
            tensorboard_log="./logs/",
            learning_rate=resume_lr,
            ent_coef=args.ent_coef,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
        )
        print(
            "Resume overrides: "
            f"learning_rate={args.learning_rate_start:g}->{args.learning_rate_end:g}, "
            f"ent_coef={args.ent_coef:g}, "
            f"n_steps={args.n_steps}, batch_size={args.batch_size}, n_epochs={args.n_epochs}"
        )
        perturb_policy(model, args.policy_noise_std)
        reset_num_timesteps = False
    else:
        bc_stats_loaded = False
        if not args.no_bc:
            bc_stats_loaded = load_bc_obs_stats(vec_env, args.bc_stats)
        model = make_model(vec_env, args)
        if not args.no_bc and (bc_stats_loaded or args.force_bc):
            load_bc_policy(model, args.bc)
        elif not args.no_bc:
            print("[warn] Skipping BC warm-start. Run pretrain.py to create matching bc_obs_stats.npz.")
        perturb_policy(model, args.policy_noise_std)
        reset_num_timesteps = True

    checkpoint_cb = CheckpointCallback(
        save_freq=max(args.checkpoint_freq // len(ports), 1),
        save_path=args.checkpoint_dir,
        name_prefix="goi_ppo",
        save_vecnormalize=True,
    )
    metrics_cb = MetricsCallback(log_freq=max(1000 // len(ports), 1))
    best_episode_cb = BestEpisodeCallback(args.checkpoint_dir)

    cbs = [checkpoint_cb, best_episode_cb, metrics_cb]
    if args.sim or args.native:
        from sim.progress_plot import SimProgressCallback
        name = "native_progress" if args.native else "sim_progress"
        cbs.append(SimProgressCallback(name=name))
        tag = "native" if args.native else "sim"
        print(f"[{tag}] logging progress to run_logs/{name}.csv + .png")
    if args.eval_port:
        cbs.append(StageZeroEval(args.eval_port, every_steps=args.eval_freq))
        print(f"Stage-0 evaluation every {args.eval_freq} steps on port {args.eval_port}")
    elif args.native:
        # native runs measure climb from the real start, since StageZeroEval needs a game instance
        cbs.append(NativeStageZeroEval(every_steps=args.eval_freq))
        print(f"Native stage-0 (climb-from-start) eval every {args.eval_freq} steps")

    model.learn(
        total_timesteps=args.timesteps,
        callback=CallbackList(cbs),
        tb_log_name=args.log_name,
        reset_num_timesteps=reset_num_timesteps,
    )
    model.save(args.output_model)
    vec_env.save(args.output_vecnorm)

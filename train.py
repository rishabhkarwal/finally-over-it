#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import LinearSchedule
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack, VecNormalize

from environment import GettingOverItEnv, _int_env

DEFAULT_PORTS = [9999, 10000]
DEFAULT_TIMESTEPS = 50_000_000
DEFAULT_CHECKPOINT_STEPS = 300_000
DEFAULT_BC_PATH = "bc_policy.pth"
DEFAULT_BC_STATS_PATH = "bc_obs_stats.npz"
MIN_BC_OBS_STD = np.array([1.0, 1.0, 3.0, 3.0, 0.05, 0.05, 50.0, 0.05, 25.0], dtype=np.float64)


class MetricsCallback(BaseCallback):
    def __init__(self, log_freq=1000):
        super().__init__()
        self.log_freq = log_freq
        self._last_log = 0
        self._episode_heights = []
        self._episode_progress = []
        self._episode_route_potential = []
        self._episode_landmarks = []
        self._episode_stages = []
        self._episode_gained = []
        self._episode_earned = []
        self._completed = 0

    def _on_step(self):
        infos = self.locals.get("infos", [])
        current_heights = []
        current_progress = []
        current_route_potential = []
        current_landmarks = []
        current_stages = []
        current_gained = []
        current_earned = []

        for info in infos:
            if "max_height" in info:
                current_heights.append(float(info["max_height"]))
            if "max_progress" in info:
                current_progress.append(float(info["max_progress"]))
            if "max_route_potential" in info:
                current_route_potential.append(float(info["max_route_potential"]))
            if "landmark_count" in info:
                current_landmarks.append(float(info["landmark_count"]))
            if "curriculum_stage" in info:
                current_stages.append(float(info["curriculum_stage"]))
            if "height_gained" in info:
                current_gained.append(float(info["height_gained"]))
            if "landmarks_earned" in info:
                current_earned.append(float(info["landmarks_earned"]))

            ep = info.get("episode")
            if not ep:
                continue
            if "max_height" in ep:
                self._episode_heights.append(float(ep["max_height"]))
            if "max_progress" in ep:
                self._episode_progress.append(float(ep["max_progress"]))
            if "max_route_potential" in ep:
                self._episode_route_potential.append(float(ep["max_route_potential"]))
            if "landmark_count" in ep:
                self._episode_landmarks.append(float(ep["landmark_count"]))
            if "curriculum_stage" in ep:
                self._episode_stages.append(float(ep["curriculum_stage"]))
            if "height_gained" in ep:
                self._episode_gained.append(float(ep["height_gained"]))
            if "landmarks_earned" in ep:
                self._episode_earned.append(float(ep["landmarks_earned"]))
            if ep.get("completed"):
                self._completed += 1

        if self.n_calls - self._last_log < self.log_freq:
            return True

        self._last_log = self.n_calls
        self._record_current("env/current_max_height", current_heights)
        self._record_current("env/current_max_progress", current_progress)
        self._record_current("env/current_route", current_route_potential)
        self._record_current("env/current_landmarks", current_landmarks)
        self._record_current("env/current_curriculum_stage", current_stages)
        # independent of spawn, so the only progress numbers comparable across stages
        self._record_current("env/current_height_gained", current_gained)
        self._record_current("env/current_landmarks_earned", current_earned)
        self._record_episode("env/episode_height_gained", self._episode_gained)
        self._record_episode("env/episode_landmarks_earned", self._episode_earned)
        self._record_episode("env/episode_max_height", self._episode_heights)
        self._record_episode("env/episode_max_progress", self._episode_progress)
        self._record_episode("env/episode_route", self._episode_route_potential)
        self._record_episode("env/episode_landmarks", self._episode_landmarks)
        self._record_episode("env/episode_curriculum_stage", self._episode_stages)
        self.logger.record("env/completions", self._completed)
        return True

    def _record_current(self, prefix, values):
        if not values:
            return
        arr = np.asarray(values, dtype=np.float64)
        self.logger.record(f"{prefix}_mean", float(np.mean(arr)))
        self.logger.record(f"{prefix}_max", float(np.max(arr)))

    def _record_episode(self, prefix, values):
        if not values:
            return
        window = values[-100:]
        arr = np.asarray(window, dtype=np.float64)
        self.logger.record(f"{prefix}_mean100", float(np.mean(arr)))
        self.logger.record(f"{prefix}_max100", float(np.max(arr)))


class BestEpisodeCallback(BaseCallback):
    def __init__(self, save_dir, model_name="goi_ppo_best_episode.zip", vecnorm_name="goi_ppo_best_episode_vecnormalize.pkl"):
        super().__init__()
        self.save_dir = Path(save_dir)
        self.model_path = self.save_dir / model_name
        self.vecnorm_path = self.save_dir / vecnorm_name
        self.best_score = float("-inf")

    def _on_step(self):
        for info in self.locals.get("infos", []):
            ep = info.get("episode")
            if not ep:
                continue

            score = self._score(ep)
            if score <= self.best_score:
                continue

            self.best_score = score
            self.save_dir.mkdir(parents=True, exist_ok=True)
            self.model.save(str(self.model_path))
            vecnorm = self.model.get_vec_normalize_env()
            if vecnorm is not None:
                vecnorm.save(str(self.vecnorm_path))
            self.logger.record("env/best_episode_score", self.best_score)
            print(
                "Saved best episode checkpoint "
                f"score={score:.3f} route={float(ep.get('max_route_potential', 0)):.3f} "
                f"landmarks={float(ep.get('landmark_count', 0)):.0f} "
                f"height={float(ep.get('max_height', 0)):.3f}",
                flush=True,
            )
        return True

    @staticmethod
    def _score(ep):
        completed = 1.0 if ep.get("completed") else 0.0
        landmarks = float(ep.get("landmark_count", 0.0))
        route = float(ep.get("max_route_potential", 0.0))
        height = float(ep.get("max_height", -10.0))
        progress = float(ep.get("max_progress", -100.0))
        reward = float(ep.get("r", 0.0))
        return (
            completed * 1_000_000.0
            + landmarks * 10_000.0
            + route * 1_000.0
            + height * 10.0
            + progress
            + reward * 0.01
        )


def parse_ports(value):
    return [int(p.strip()) for p in value.split(",") if p.strip()]


def make_env(port):
    def _init():
        return Monitor(
            GettingOverItEnv(port=port),
            info_keywords=(
                "height",
                "max_height",
                "max_px",
                "max_progress",
                "route_potential",
                "max_route_potential",
                "landmark_count",
                "height_gained",
                "landmarks_earned",
                "curriculum_stage",
                "game_time",
                "completed",
            ),
        )
    return _init


# past observations the policy sees at once; one frame cannot show motion, so rising, falling and slipping back look the same
FRAME_STACK = _int_env("GOI_FRAME_STACK", 4)


def make_sim_env():
    """GettingOverItEnv on the in-process Box2D SimBackend (sim/backend.py) instead of a game socket, with the same reward, obs and curriculum; used by `train.py --sim` for the lower-mountain run (validated below py=300)"""
    def _init():
        from sim.backend import SimBackend
        return GettingOverItEnv(backend=SimBackend())
    return _init


def build_sim_vec_env(n_envs, vecnorm_path=None):
    # SubprocVecEnv so each sim env steps its own Box2D world in parallel; DummyVecEnv ran them in one process at about 400 fps total
    # make_sim_env's _init imports sim.backend lazily and captures no args, so cloudpickle can ship it and the unpicklable world is built in the child; workers inherit GOI_MAX_CURRICULUM_STAGE and other env vars
    from stable_baselines3.common.vec_env import DummyVecEnv
    if n_envs == 1:
        # one env gains nothing from a subprocess and pays a pickle and IPC hop, so keep it in-process
        env = DummyVecEnv([make_sim_env()])
    else:
        env = SubprocVecEnv([make_sim_env() for _ in range(n_envs)])
    if vecnorm_path and Path(vecnorm_path).exists():
        vec_env = VecNormalize.load(str(vecnorm_path), env)
        vec_env.training = True
        vec_env.norm_reward = False
        print(f"Loaded VecNormalize stats from {vecnorm_path}")
        return _stack(vec_env)
    return _stack(VecNormalize(env, norm_obs=True, norm_reward=False,
                               clip_obs=10.0, gamma=0.99))


def build_native_vec_env(n_envs, vecnorm_path=None):
    """NativeVecEnv: one in-process WorldPool stepping n_envs worlds on a C++ thread pool, a drop-in for SubprocVecEnv with the same env, reward and obs and physics bit-identical to the oracle; shares the VecNormalize, frame-stack and progress-graph pipeline"""
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).parent / "sim_native"))
    from native_vec_env import NativeVecEnv
    env = NativeVecEnv(n_envs)
    if vecnorm_path and Path(vecnorm_path).exists():
        vec_env = VecNormalize.load(str(vecnorm_path), env)
        vec_env.training = True
        vec_env.norm_reward = False
        print(f"Loaded VecNormalize stats from {vecnorm_path}")
        return _stack(vec_env)
    return _stack(VecNormalize(env, norm_obs=True, norm_reward=False,
                               clip_obs=10.0, gamma=0.99))


def build_vec_env(ports, vecnorm_path=None):
    env = SubprocVecEnv([make_env(p) for p in ports])
    if vecnorm_path:
        path = Path(vecnorm_path)
        if path.exists():
            vec_env = VecNormalize.load(str(path), env)
            vec_env.training = True
            vec_env.norm_reward = False
            print(f"Loaded VecNormalize stats from {path}")
            return _stack(vec_env)
        print(f"[warn] VecNormalize stats not found: {path}; starting fresh stats")

    return _stack(VecNormalize(
        env,
        norm_obs=True,
        norm_reward=False,
        clip_obs=10.0,
        gamma=0.99,
    ))


def _stack(vec_env):
    """stack frames outside VecNormalize, so every frame is scaled by the same stats; stacking first would fit one set of stats across the concatenated frames"""
    if FRAME_STACK <= 1:
        return vec_env
    print(f"Stacking {FRAME_STACK} frames for motion perception")
    return VecFrameStack(vec_env, n_stack=FRAME_STACK)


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


class StageZeroEval(BaseCallback):
    """
    roll the policy out from the start platform now and then and log real progress
    training metrics mix curriculum stages and seed max_height and landmark_count from the spawn, so this pins its own env to stage 0 and logs landmarks earned and height gained
    """

    def __init__(self, port, every_steps=50000, episodes=4, verbose=0):
        super().__init__(verbose)
        self.port = port
        self.every = every_steps
        self.episodes = episodes
        self._next = every_steps
        self._env = None

    def _build(self):
        import os as _os
        prev = _os.environ.get("GOI_MAX_CURRICULUM_STAGE")
        _os.environ["GOI_MAX_CURRICULUM_STAGE"] = "0"     # never teleport during eval
        env = SubprocVecEnv([make_env(self.port)])
        if prev is None:
            _os.environ.pop("GOI_MAX_CURRICULUM_STAGE", None)
        else:
            _os.environ["GOI_MAX_CURRICULUM_STAGE"] = prev
        env = VecNormalize(env, norm_obs=True, norm_reward=False, clip_obs=10.0)
        env.training = False
        return _stack(env)

    def _on_step(self) -> bool:
        if self.num_timesteps < self._next:
            return True
        self._next = self.num_timesteps + self.every
        try:
            # rebuild the env for every eval: a kept SubprocVecEnv holds a socket to an instance the watchdog may have replaced, so its worker dies and every later eval fails with a bare EOFError; a fresh build costs a few seconds per --eval-freq steps
            if self._env is not None:
                try:
                    self._env.close()
                except Exception:
                    pass
                self._env = None
            self._env = self._build()
            # carry the live normalisation statistics over to the eval env
            src = self.model.get_vec_normalize_env()
            dst = self._env.venv if hasattr(self._env, "venv") else self._env
            if src is not None and hasattr(dst, "obs_rms"):
                dst.obs_rms = src.obs_rms

            gained, earned, done = [], [], 0
            obs = self._env.reset()
            while done < self.episodes:
                act, _ = self.model.predict(obs, deterministic=True)
                obs, _r, dns, infos = self._env.step(act)
                for i, info in enumerate(infos):
                    if dns[i]:
                        gained.append(float(info.get("height_gained", 0.0)))
                        earned.append(float(info.get("landmarks_earned", 0.0)))
                        done += 1
            if gained:
                self.logger.record("eval/height_gained", float(np.mean(gained)))
                self.logger.record("eval/landmarks_earned", float(np.mean(earned)))
                print(f"[eval @ {self.num_timesteps}] from start: "
                      f"landmarks_earned={np.mean(earned):.2f} "
                      f"height_gained={np.mean(gained):.2f}", flush=True)
            try:
                self._env.close()
            except Exception:
                pass
            self._env = None
        except Exception as exc:                     # never let eval kill a run
            print(f"[warn] stage-0 eval skipped: {type(exc).__name__}: {exc}",
                  flush=True)
            try:
                if self._env is not None:
                    self._env.close()
            except Exception:
                pass
            self._env = None
        return True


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
            # the BC net was trained on tanh-normalised actions in [-1, 1], while SB3's Gaussian mean is in the env's action scale
            scale = 30.0 if bc_key.startswith("4.") else 1.0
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


if __name__ == "__main__":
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

    model.learn(
        total_timesteps=args.timesteps,
        callback=CallbackList(cbs),
        tb_log_name=args.log_name,
        reset_num_timesteps=reset_num_timesteps,
    )
    model.save(args.output_model)
    vec_env.save(args.output_vecnorm)

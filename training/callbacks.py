"""SB3 training callbacks: rollout metrics, best-episode checkpoints and stage-0 eval"""
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from training.env_factory import make_env, _stack, build_native_vec_env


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
        self._episode_reward = []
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
            # total per-tick reward over the episode, which does not depend on spawn; only present on an episode's last step
            if "episode_reward" in info:
                self._episode_reward.append(float(info["episode_reward"]))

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
        self._record_episode("env/episode_reward_delta", self._episode_reward)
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


class NativeStageZeroEval(BaseCallback):
    """
    climb-from-start eval for the native run, where StageZeroEval has no game socket and every training metric is seeded by the curriculum spawn
    builds a small in-process NativeVecEnv with force_stage0=True, so resets and respawns all use the real start, copies the live obs stats, rolls out deterministically and logs landmarks earned and height gained
    """

    def __init__(self, every_steps=100000, n_envs=8, episodes=8, verbose=0):
        super().__init__(verbose)
        self.every = every_steps
        self.n_envs = n_envs
        self.episodes = episodes
        self._next = every_steps

    @staticmethod
    def _base_native(env):
        """unwrap VecFrameStack and VecNormalize down to the raw NativeVecEnv"""
        cur = env
        for _ in range(6):
            if type(cur).__name__ == "NativeVecEnv":
                return cur
            cur = getattr(cur, "venv", None)
            if cur is None:
                break
        return None

    def _on_step(self) -> bool:
        if self.num_timesteps < self._next:
            return True
        self._next = self.num_timesteps + self.every
        env = None
        try:
            env = build_native_vec_env(self.n_envs, None)
            base = self._base_native(env)
            if base is None:
                print("[warn] native stage-0 eval: could not locate NativeVecEnv", flush=True)
                return True
            base.force_stage0 = True                 # pin all spawns to the real start

            env.training = False
            src = self.model.get_vec_normalize_env()
            dst = env.venv if hasattr(env, "venv") else env
            if src is not None and hasattr(dst, "obs_rms"):
                dst.obs_rms = src.obs_rms

            gained, earned, rew, done = [], [], [], 0
            obs = env.reset()
            # bail after a generous step budget so a stuck eval cannot stall training as the reset-spin bug did
            for _ in range(self.episodes * 4000):
                if done >= self.episodes:
                    break
                act, _ = self.model.predict(obs, deterministic=True)
                obs, _r, dns, infos = env.step(act)
                for i, info in enumerate(infos):
                    if dns[i]:
                        gained.append(float(info.get("height_gained", 0.0)))
                        earned.append(float(info.get("landmarks_earned", 0.0)))
                        rew.append(float(info.get("episode_reward", 0.0)))
                        done += 1
            if gained:
                self.logger.record("eval/native_height_gained", float(np.mean(gained)))
                self.logger.record("eval/native_landmarks_earned", float(np.mean(earned)))
                self.logger.record("eval/native_reward_delta", float(np.mean(rew)))
                print(f"[native eval @ {self.num_timesteps}] from real start: "
                      f"landmarks_earned={np.mean(earned):.2f} "
                      f"height_gained={np.mean(gained):.2f} "
                      f"reward_delta={np.mean(rew):.2f} "
                      f"(n={len(gained)})", flush=True)
        except Exception as exc:                     # never let eval kill a run
            print(f"[warn] native stage-0 eval skipped: {type(exc).__name__}: {exc}", flush=True)
        finally:
            if env is not None:
                try:
                    env.close()
                except Exception:
                    pass
        return True

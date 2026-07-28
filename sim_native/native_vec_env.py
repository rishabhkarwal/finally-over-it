"""
SB3 VecEnv backed by one in-process goi_native.WorldPool, replacing SubprocVecEnv: N worlds step in one call without the GIL

each sub-env is a GettingOverItEnv used only for its per-env logic (_obs, _goal_vector, _reward, truncation, curriculum)
the `raw` dict is rebuilt from the pool's 85-dim physics vector, so every reward and obs path runs unchanged
reset places px and py only
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import goi_native  # noqa: E402
from stable_baselines3.common.vec_env import VecEnv  # noqa: E402
import environment as E  # noqa: E402
from sim_native.vec_glue import VecGlue  # noqa: E402

# vectorised glue is the default and matches the per-env loop (obs and reward within 4e-7, info exact, 400 steps x 32 envs); GOI_VEC_GLUE=0 falls back to the loop
USE_VEC_GLUE = os.environ.get("GOI_VEC_GLUE", "1") != "0"

SPEC = os.path.join(HERE, "world_spec.json")
# canonical calibration constants from backend.py
CANON_ANGLE_DEG = -1109.8397
CANON_EXT = -0.7706918
# stage-0 start spawn, CURRICULUM_SPAWNS[0]
START_PY, START_PX = E.CURRICULUM_SPAWNS[0][:2]

RAD2DEG = 180.0 / np.pi

# dense per-landmark curriculum: spawn partway up to practise terrain not yet reachable, and advance a shared frontier as it is cleared
#
# spawns are the speedrun landmarks the reward credits, not the 6 hand-picked CURRICULUM_SPAWNS
# stage 0 is the real start, so parity holds at frontier 0; stage K spawns at landmark K-1 and settles onto terrain
# the settle drop is at most 0.995 units down and 0.32 across, under the ~2 unit spacing
_N_LM = len(E._LM_PX)                         # 393 landmarks
# default to the full ladder; E.MAX_CURRICULUM_STAGE caps at 5 for the old 6 spawns; GOI_MAX_CURRICULUM_STAGE=0 disables it
_MAX_STAGE = min(_N_LM, int(os.environ.get("GOI_MAX_CURRICULUM_STAGE", str(_N_LM))))
# episodes that must reach frontier + 1 before it advances
_ADVANCE_EPISODES = int(os.environ.get("GOI_CURRICULUM_ADVANCE_EPISODES", "5"))
# share of spawns drawn from the whole ladder, so upper terrain is practised before the frontier gets there; 0 gives the pure frontier curriculum
_EXPLORE_SHARE = float(os.environ.get("GOI_CURRICULUM_EXPLORE_SHARE", "0.20"))
_STAGE_FILE = os.path.join(ROOT, "run_logs", "curriculum_stage_native.txt")


# per-landmark +y spawn lifts from run_logs/curriculum_spawn_lifts.json
#
# ~48 landmarks embed the rig in terrain, and the 40-200+ contacts made each reset's TOI solve 130-213 ms against a 4 ms median
# lifting clears the embed to the healthy ~8 contacts; landmarks 76 and 296 can't be cleared within 8 units, so they stay reward targets but not spawns
_LIFTS_FILE = os.path.join(os.path.dirname(__file__), "curriculum_spawn_lifts.json")
try:
    with open(_LIFTS_FILE) as _lf:
        _SPAWN_LIFTS = [float(x) for x in json.load(_lf)]
    if len(_SPAWN_LIFTS) != _N_LM:
        _SPAWN_LIFTS = [0.0] * _N_LM
except (OSError, ValueError):
    _SPAWN_LIFTS = [0.0] * _N_LM
_UNSOLVABLE_SPAWN = {k for k, v in enumerate(_SPAWN_LIFTS) if v >= 8.0}


def _lm_spawn(k):
    """(px, py) for landmark k with its lift; unsolvable landmarks map to the nearest lower solvable one"""
    k = max(0, min(k, _N_LM - 1))
    while k in _UNSOLVABLE_SPAWN and k > 0:
        k -= 1
    return float(E._LM_PX[k]), float(E._LM_PY[k]) + _SPAWN_LIFTS[k]


def _stage_spawn(stage):
    """(px, py) for a stage: 0 is the real start, K is landmark K-1"""
    if stage <= 0:
        return float(START_PX), float(START_PY)
    return _lm_spawn(min(stage, _N_LM) - 1)


class NativeCurriculum:
    """
    shared curriculum frontier for all worlds of one pool

    one process, so the frontier is one int in one file with no locking
    it advances once _ADVANCE_EPISODES episodes reach the next stage's landmark
    """

    def __init__(self, rng):
        self.rng = rng
        self.frontier = self._load()
        self._advance_count = 0

    def _load(self):
        try:
            with open(_STAGE_FILE) as f:
                return max(0, min(int(f.read().strip()), _MAX_STAGE))
        except (OSError, ValueError):
            return 0

    def _save(self):
        try:
            os.makedirs(os.path.dirname(_STAGE_FILE), exist_ok=True)
            with open(_STAGE_FILE, "w") as f:
                f.write(str(self.frontier))
        except OSError:
            pass

    def sample_stage(self):
        """
        hybrid curriculum: the frontier gates the reachable region, but a fixed share spawns across the whole route so one hard move can't block the mountain
          START_SHARE     the real start, which must always work
          FRONTIER_SHARE  the current frontier stage
          EXPLORE_SHARE   any landmark in 1.._MAX_STAGE
          remainder       uniform over [0, frontier]
        """
        if _MAX_STAGE <= 0:
            return 0
        top = self.frontier
        if top <= 0 and _EXPLORE_SHARE <= 0:
            return 0
        r = self.rng.random()
        if r < E.CURRICULUM_START_SHARE:
            return 0
        if top > 0 and r < E.CURRICULUM_START_SHARE + E.CURRICULUM_FRONTIER_SHARE:
            return top
        if r < E.CURRICULUM_START_SHARE + E.CURRICULUM_FRONTIER_SHARE + _EXPLORE_SHARE:
            # full-route exploration: any landmark on the mountain
            return int(self.rng.integers(1, _MAX_STAGE + 1))
        if top <= 0:
            return 0
        return int(self.rng.integers(0, top + 1))

    def on_episode_end(self, reached_next_stage):
        """
        call once per finished episode; advance after _ADVANCE_EPISODES episodes reach landmark `frontier`, the next stage's spawn

        this matches on landmark index, not count: the route doubles back, so a frontier env seeds ~16 fewer landmarks than its stage
        """
        if self.frontier >= _MAX_STAGE:
            return
        if reached_next_stage:
            self._advance_count += 1
            if self._advance_count >= _ADVANCE_EPISODES:
                self.frontier = min(self.frontier + 1, _MAX_STAGE)
                self._advance_count = 0
                self._save()
                px, py = _stage_spawn(self.frontier)
                print(f"[curriculum] frontier -> stage {self.frontier} "
                      f"(landmark {self.frontier - 1}, spawn px={px:.2f} py={py:.2f})",
                      flush=True)


def _raw_from_obs(o):
    """rebuild environment.py's `raw` dict from one world's 85-dim pool obs; indices follow sensors.hpp fill_obs"""
    ang_deg = float(np.degrees(np.arctan2(o[4], o[5])))
    return {
        "px": float(o[0]), "py": float(o[1]),
        "vx": float(o[2]), "vy": float(o[3]),
        "hammer_angle": ang_deg,
        "hammer_angvel": float(o[6]),
        "hammer_ext": float(o[7]),
        "hammer_ext_vel": float(o[8]),
        "tip_x": float(o[9]), "tip_y": float(o[10]),
        "hammer_touching": bool(o[11] > 0.5),
        "pot_grounded": bool(o[12] > 0.5),
        "hammer_stuck": False,  # always False on this build
        "terrain": list(map(float, o[13:45])),
        "terrain_normal": list(map(float, o[45:77])),
        "tip_rays": list(map(float, o[77:85])),
        "done": False,  # the OpenGift trigger isn't modelled
        "game_time": 0.0,  # filled by the vec env's per-world clock
    }


class NativeVecEnv(VecEnv):
    def __init__(self, n_envs, threads=-1):
        self.pool = goi_native.WorldPool(SPEC, n_envs, threads)
        # per-env logic holders with no socket; their _send and _recv are never called
        self.envs = [E.GettingOverItEnv(backend=_InertBackend()) for _ in range(n_envs)]
        e0 = self.envs[0]
        super().__init__(n_envs, e0.observation_space, e0.action_space)
        self._game_time = np.zeros(n_envs, np.float64)
        self._actions = np.zeros((n_envs, 2), np.float32)
        self._calibrated = False
        # the glue shares the per-env reference path and landmark tables, as all envs are identical at stage 0
        self._vg = VecGlue(n_envs, e0._reference_path,
                           e0._lm_fracs_xp, e0._lm_fp) if USE_VEC_GLUE else None
        self._curriculum = NativeCurriculum(np.random.default_rng())
        # set only by the stage-0 eval: every reset spawns at the real start
        self.force_stage0 = False
        # per-env episode reward; reward is per-tick deltas, so the total is spawn-independent; logged as episode_reward
        self._ep_reward = np.zeros(n_envs, np.float32)

    def _obs_batch(self, pool_obs):
        """pool_obs[N, 85] to (obs[N, 89] through each env's _obs, raws)"""
        out = np.empty((self.num_envs, self.envs[0].observation_space.shape[0]),
                       dtype=np.float32)
        raws = []
        for i, env in enumerate(self.envs):
            raw = _raw_from_obs(pool_obs[i])
            raw["game_time"] = float(self._game_time[i])
            out[i] = env._obs(raw)
            raws.append(raw)
        return out, raws

    def _reset_world(self, i):
        """stage-0 reset bookkeeping for env i, as at the end of GOIEnv.reset"""
        env = self.envs[i]
        env._curriculum_stage = getattr(env, "_curriculum_stage", 0)

    def _sample_stages(self, n):
        """per-env stages and their spawn arrays; all zeros with the curriculum off, identical to the start-only path"""
        if self.force_stage0:
            stages = np.zeros(n, np.int64)      # pin every env to the real start
        else:
            stages = np.array([self._curriculum.sample_stage() for _ in range(n)],
                              np.int64)
        px = np.empty(n, np.float32)
        py = np.empty(n, np.float32)
        for i in range(n):
            px[i], py[i] = _stage_spawn(int(stages[i]))
        return stages, px, py

    def reset(self):
        n = self.num_envs
        self._ep_reward[:] = 0.0
        stages, px, py = self._sample_stages(n)
        self.pool.reset_place(px, py)
        # outer 30-tick zero-input settle, as SimBackend does before the first obs
        z = np.zeros((n, 2), np.float32)
        for _ in range(30):
            self.pool.step(z)
        if not self._calibrated:
            self.pool.calibrate(CANON_ANGLE_DEG, CANON_EXT)
            self._calibrated = True
        self._game_time[:] = 0.0
        pool_obs = self.pool.observe()
        if self._vg is not None:
            po = np.asarray(pool_obs, np.float32).reshape(n, 85)
            self._vg.game_time[:] = 0.0
            self._vg.init_episode(np.arange(n), po)
            # curriculum: seed landmarks the spawn already satisfies and record the stage, from the settled pose
            self._vg.seed_curriculum(np.arange(n), po, stages)
            return self._vg.obs_batch(po)
        obs, raws = self._obs_batch(pool_obs)
        # start each env's episode from its first raw
        for i, env in enumerate(self.envs):
            _init_episode_state(env, raws[i])
        return obs

    def step_async(self, actions):
        self._actions = np.asarray(actions, dtype=np.float32).reshape(self.num_envs, 2)

    def step_wait(self):
        n = self.num_envs
        # action clip, smoothing and mouse mapping, as environment.step
        acts = np.clip(self._actions, self.action_space.low, self.action_space.high)
        if self._vg is not None:
            return self._step_wait_vec(acts)

        mouse = np.empty((n, 2), np.float32)
        for i, env in enumerate(self.envs):
            env._smooth_action = (E.ACTION_SMOOTHING * acts[i]
                                  + (1.0 - E.ACTION_SMOOTHING) * env._smooth_action)
            mouse[i] = env._smooth_action * E.ACTION_DELTA_SCALE

        rewards = np.zeros(n, np.float32)
        term = np.zeros(n, bool)
        trunc = np.zeros(n, bool)
        pool_obs = None
        raws = None
        # run the full ACTION_REPEAT for the whole batch; a done env's later ticks are ignored, as its reward stops once term or trunc latches
        active = np.ones(n, bool)
        for _rep in range(E.ACTION_REPEAT):
            pool_obs = self.pool.step(mouse)
            self._game_time += (1.0 / 120.0)
            _, raws = self._obs_batch(pool_obs)
            for i, env in enumerate(self.envs):
                if not active[i]:
                    continue
                r = env._reward(raws[i])  # real reward, with stall and landmark side effects
                r -= E.ACTION_COST * float(np.mean(env._smooth_action ** 2))
                rewards[i] += r
                tm, tr = _episode_end(env, raws[i], self._game_time[i])
                if tm or tr:
                    term[i], trunc[i] = tm, tr
                    active[i] = False

        obs, raws = self._obs_batch(pool_obs)
        # a joint blow-up can put NaN or inf in an obs, and one such row NaNs the whole forward pass (crashed twice, at n_updates 32 and 72); truncate, reset and sanitise it
        bad = ~np.isfinite(obs).all(axis=1)
        if bad.any():
            trunc |= bad
            obs = np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)
            rewards = np.nan_to_num(rewards, nan=0.0, posinf=0.0, neginf=0.0)
        dones = term | trunc
        # full info dict every step: SimProgressCallback and MetricsCallback read per-step keys, not info["episode"]
        infos = [_info_dict(self.envs[i], raws[i]) for i in range(n)]
        for i in range(n):
            if trunc[i] and not term[i]:
                infos[i]["TimeLimit.truncated"] = True

        # auto-reset done envs to the start, as the VecEnv contract needs
        reset_idx = np.nonzero(dones)[0]
        if len(reset_idx):
            for i in reset_idx:
                infos[i]["terminal_observation"] = obs[i].copy()
            self._reset_dones(reset_idx)
            pool_obs = self.pool.observe()
            obs2, _ = self._obs_batch(pool_obs)
            obs2 = np.nan_to_num(obs2, nan=0.0, posinf=0.0, neginf=0.0)
            for i in reset_idx:
                obs[i] = obs2[i]
        return obs, rewards, dones, infos

    def _step_wait_vec(self, acts):
        """vectorised step: VecGlue does obs, reward, episode and info for the whole batch; parity_check matches the per-env path"""
        n = self.num_envs
        vg = self._vg
        vg.smooth_action = (E.ACTION_SMOOTHING * acts
                            + (1.0 - E.ACTION_SMOOTHING) * vg.smooth_action).astype(np.float32)
        mouse = (vg.smooth_action * E.ACTION_DELTA_SCALE).astype(np.float32)
        smooth_sq = np.mean(vg.smooth_action ** 2, axis=1)

        rewards = np.zeros(n, np.float32)
        term = np.zeros(n, bool)
        trunc = np.zeros(n, bool)
        active = np.ones(n, bool)
        po = None
        for _rep in range(E.ACTION_REPEAT):
            po = np.asarray(self.pool.step(mouse), np.float32).reshape(n, 85)
            self._game_time += (1.0 / 120.0)
            vg.game_time = self._game_time
            rr = vg.reward_tick(po, active, smooth_sq)
            rewards += np.where(active, rr, 0.0).astype(np.float32)
            tm, tr = vg.episode_end(po)
            newly = active & (tm | tr)
            term[newly] = tm[newly]
            trunc[newly] = tr[newly]
            active &= ~(tm | tr)

        obs = vg.obs_batch(po)
        bad = ~np.isfinite(obs).all(axis=1)
        if bad.any():
            trunc |= bad
            obs = np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)
            rewards = np.nan_to_num(rewards, nan=0.0, posinf=0.0, neginf=0.0)
        dones = term | trunc
        infos = vg.info_dicts(po, term, trunc)
        # spawn-independent delta reward: add this step, and report and zero it for episodes that just ended
        self._ep_reward += rewards
        for i in range(n):
            if trunc[i] and not term[i]:
                infos[i]["TimeLimit.truncated"] = True
            if dones[i]:
                infos[i]["episode_reward"] = float(self._ep_reward[i])
                self._ep_reward[i] = 0.0

        reset_idx = np.nonzero(dones)[0]
        if len(reset_idx):
            for i in reset_idx:
                infos[i]["terminal_observation"] = obs[i].copy()
            # curriculum: feed each finished episode to the frontier before init_episode wipes vg.landmarks, then sample and spawn a new stage per done row
            # it advances when an episode reaches landmark `frontier`, with the same tolerance as _reached_stage
            fr = self._curriculum.frontier
            if fr < _N_LM:
                reached_next = vg.landmarks[:, fr].astype(bool)
            else:
                reached_next = np.zeros(n, bool)
            new_stages = {}
            for i in reset_idx:
                self._curriculum.on_episode_end(bool(reached_next[i]))
                # the eval env pins every respawn to the real start
                st = 0 if self.force_stage0 else self._curriculum.sample_stage()
                new_stages[int(i)] = st
                spx, spy = _stage_spawn(st)
                self.pool.reset_place_one(int(i), spx, spy)
                self._game_time[i] = 0.0
            po2 = np.asarray(self.pool.observe(), np.float32).reshape(n, 85)
            vg.game_time = self._game_time
            vg.init_episode(reset_idx, po2[reset_idx])
            vg.seed_curriculum(reset_idx, po2[reset_idx],
                               [new_stages[int(i)] for i in reset_idx])
            obs2 = vg.obs_batch(po2)
            obs2 = np.nan_to_num(obs2, nan=0.0, posinf=0.0, neginf=0.0)
            obs[reset_idx] = obs2[reset_idx]
        return obs, rewards, dones, infos

    def _reset_dones(self, idx):
        for i in idx:
            self.pool.reset_place_one(int(i), float(START_PX), float(START_PY))
            self._game_time[i] = 0.0
        pool_obs = self.pool.observe()
        for i in idx:
            _init_episode_state(self.envs[i], _raw_from_obs(pool_obs[i]))

    def close(self):
        pass

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs

    def get_attr(self, attr_name, indices=None):
        idx = range(self.num_envs) if indices is None else indices
        return [getattr(self.envs[i], attr_name) for i in idx]

    def set_attr(self, attr_name, value, indices=None):
        idx = range(self.num_envs) if indices is None else indices
        for i in idx:
            setattr(self.envs[i], attr_name, value)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        idx = range(self.num_envs) if indices is None else indices
        return [getattr(self.envs[i], method_name)(*args, **kwargs) for i in idx]

    def seed(self, seed=None):
        return [None] * self.num_envs


class _InertBackend:
    """placeholder so GettingOverItEnv.__init__ takes the backend path; physics goes through the pool"""
    def send(self, msg):
        raise RuntimeError("NativeVecEnv drives physics via the pool, not send()")

    def recv(self):
        raise RuntimeError("NativeVecEnv drives physics via the pool, not recv()")


def _init_episode_state(env, raw):
    """set the per-episode state GOIEnv.reset sets, without a socket"""
    spawn_py = raw.get("py", START_PY)
    env._spawn_py = spawn_py
    env._max_height = spawn_py
    env._max_px = raw.get("px", START_PX)
    env._prev_progress = raw.get("py", 0.0) + raw.get("px", 0.0) * E.PX_WEIGHT
    env._max_progress = env._prev_progress
    env._episode_start = raw.get("game_time", 0.0)
    env._stall_steps = 0
    env._worst_backtrack = 0.0
    env._landmarks_reached = set()
    env._seeded_landmarks = 0
    env._smooth_action = np.zeros(2, np.float32)
    rp = env._route_potential(raw.get("px", 0.0), raw.get("py", 0.0)) \
        if hasattr(env, "_route_potential") else 0.0
    env._prev_route_potential = rp
    env._max_route_potential = rp
    env._arc_hint = None   # force a global projection on first tick
    env._episode_stage = 0
    env._pace_t0 = 0.0


def _episode_end(env, raw, game_time):
    elapsed = game_time - env._episode_start
    climbed = max(0.0, env._max_height - env._spawn_py)
    timeout = E.EPISODE_BASE_S + climbed * E.EPISODE_PER_UNIT
    stall_cap = E.STALL_BASE + int(climbed * E.STALL_PER_UNIT)
    terminated = bool(raw.get("done", False))
    truncated = (elapsed > timeout or env._stall_steps > stall_cap
                 or raw.get("py", 0.0) < env._spawn_py - E.FALL_TRUNCATE_MARGIN)
    return terminated, truncated


def _info_dict(env, raw):
    """the same info dict as environment.step, so the callbacks read the same keys"""
    px = raw.get("px", 0.0)
    py = raw.get("py", 0.0)
    return {
        "height": py,
        "max_height": env._max_height,
        "max_px": env._max_px,
        "progress": py + px * E.PX_WEIGHT,
        "max_progress": env._max_progress,
        # reuse the projection _reward already made this tick rather than a second arc scan; this is logging only
        "route_potential": getattr(env, "_prev_route_potential", 0.0),
        "max_route_potential": env._max_route_potential,
        "landmark_count": len(env._landmarks_reached),
        "height_gained": env._max_height - env._spawn_py,
        "landmarks_earned": len(env._landmarks_reached) - env._seeded_landmarks,
        "curriculum_stage": env._episode_stage,
        "game_time": raw.get("game_time", 0),
        "completed": bool(raw.get("done", False)) and py > E.COMPLETION_HEIGHT,
    }

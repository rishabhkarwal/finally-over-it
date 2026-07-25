#!/usr/bin/env python3
import json
import socket
import time
import os

import gymnasium as gym
import numpy as np

from reference_path import load_reference_path

_DIAG = os.environ.get("GOI_DIAG") == "1"

def _ts():
    return time.monotonic()


def _float_env(name, default):
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return float(default)


def _int_env(name, default):
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return int(default)

HOST = "127.0.0.1"
PORT = 9999

ACTION_SMOOTHING  = _float_env("GOI_ACTION_SMOOTHING", 0.15)  # low = more committed sweeps
ACTION_REPEAT     = _int_env("GOI_ACTION_REPEAT", 3)           # physics steps per agent decision
# the hammer responds linearly only for dx in [0, 0.2] and is flat beyond, so +-30 wasted 99% of the range
ACTION_DELTA_SCALE = _float_env("GOI_ACTION_DELTA_SCALE", 1.0)
COMPLETION_HEIGHT = 85.0
PX_WEIGHT         = _float_env("GOI_PX_WEIGHT", 0.3)  # map is mostly vertical; px matters less than py
RECORD_REWARD_SCALE = _float_env("GOI_RECORD_REWARD_SCALE", 4.0)
DELTA_REWARD_SCALE  = _float_env("GOI_DELTA_REWARD_SCALE", 0.08)
DELTA_REWARD_CLIP   = _float_env("GOI_DELTA_REWARD_CLIP", 2.0)
STEP_COST           = _float_env("GOI_STEP_COST", 0.005)
ACTION_COST         = _float_env("GOI_ACTION_COST", 0.001)
# the lake floor is at py about -7.6, so a 5.0 margin from -2.42 ended episodes already under water
FALL_TRUNCATE_MARGIN = _float_env("GOI_FALL_TRUNCATE_MARGIN", 3.0)
VY_REWARD_SCALE     = _float_env("GOI_VY_REWARD_SCALE", 0.006)
VX_REWARD_SCALE     = _float_env("GOI_VX_REWARD_SCALE", 0.002)
VELOCITY_REWARD_CLIP = _float_env("GOI_VELOCITY_REWARD_CLIP", 0.12)
HAMMER_MOVEMENT_REWARD_SCALE = _float_env("GOI_HAMMER_MOVEMENT_REWARD_SCALE", 0.0001)
HAMMER_MOVEMENT_REWARD_CLIP  = _float_env("GOI_HAMMER_MOVEMENT_REWARD_CLIP", 0.03)
EARLY_LANDMARK_BONUS_SCALE = _float_env("GOI_EARLY_LANDMARK_BONUS_SCALE", 1.0)
ROUTE_LANDMARK_BONUS_SCALE = _float_env("GOI_ROUTE_LANDMARK_BONUS_SCALE", 1.0)
ROUTE_POTENTIAL_SCALE      = _float_env("GOI_ROUTE_POTENTIAL_SCALE", 0.0)
ROUTE_DELTA_REWARD_SCALE   = _float_env("GOI_ROUTE_DELTA_SCALE", 0.0)
ROUTE_DELTA_REWARD_CLIP    = _float_env("GOI_ROUTE_DELTA_CLIP", 0.25)
ROUTE_PROGRESS_THRESHOLD   = _float_env("GOI_ROUTE_PROGRESS_THRESHOLD", 0.005)

# off by default; GOI_ROUTE_POTENTIAL_SCALE enables path following, and the pace bonus stays a capped extra
PACE_BONUS_SCALE = _float_env("GOI_PACE_BONUS_SCALE", 0.0)
PACE_BONUS_CLIP  = _float_env("GOI_PACE_BONUS_CLIP", 0.05)

EPISODE_BASE_S   = _float_env("GOI_EPISODE_BASE_S", 300.0)  # 5 min base per episode
EPISODE_PER_UNIT = _float_env("GOI_EPISODE_PER_UNIT", 10.0)  # +10 s per unit of max height reached
STALL_BASE       = _int_env("GOI_STALL_BASE", 500)           # physics steps without progress
STALL_PER_UNIT   = _int_env("GOI_STALL_PER_UNIT", 20)
PROGRESS_THRESHOLD = _float_env("GOI_PROGRESS_THRESHOLD", 0.05)
STALL_ON_ROUTE_ONLY = _int_env("GOI_STALL_ON_ROUTE_ONLY", 0) != 0
# how far the pot may slip back and still earn height, so rocking is free but flinging back is not
BACKTRACK_TOLERANCE = _float_env("GOI_BACKTRACK_TOLERANCE", 1.5)
# cost per unit lost behind the furthest x, clipped so falls don't make the policy afraid to climb
BACKTRACK_PENALTY      = _float_env("GOI_BACKTRACK_PENALTY", 0.75)
BACKTRACK_PENALTY_CLIP = _float_env("GOI_BACKTRACK_PENALTY_CLIP", 8.0)
RESET_ATTEMPTS      = 8    # reset tries before falling back to the start spawn
RESET_SETTLE_STEPS  = 20   # frames to let a transient post-reset wedge clear itself
RESET_REPAIR_STEPS  = 50
RESET_DAMP_STEPS    = 80
RESET_REPAIR_ACTION = (0.0, 30.0)
SOCKET_TIMEOUT      = _float_env("GOI_SOCKET_TIMEOUT", 300.0)

# terrain rays from the plugin, anticlockwise from +x; must match TERRAIN_RAYS in HarmonyPatches.cs
GOAL_DISTANCE_SCALE = 40.0

# dense route polyline from human play, built by tools/build_route.py
ROUTE_FILE = os.environ.get("GOI_ROUTE_FILE", "route.npy")
ROUTE_DEVIATION_SCALE = _float_env("GOI_ROUTE_DEVIATION_SCALE", 0.15)
ROUTE_CORRIDOR        = _float_env("GOI_ROUTE_CORRIDOR", 3.0)
ROUTE_DEVIATION_CLIP  = _float_env("GOI_ROUTE_DEVIATION_CLIP", 20.0)
# pay per route point advanced; after the grace period, charge per step without advance
ROUTE_ADVANCE_SCALE = _float_env("GOI_ROUTE_ADVANCE_SCALE", 2.0)
IDLE_PENALTY        = _float_env("GOI_IDLE_PENALTY", 0.08)
IDLE_GRACE_STEPS    = _int_env("GOI_IDLE_GRACE_STEPS", 60)
try:
    _rp = os.path.join(os.path.dirname(os.path.abspath(__file__)), ROUTE_FILE)
    ROUTE_POINTS = np.load(_rp).astype(np.float32) if os.path.exists(_rp) else None
except Exception:
    ROUTE_POINTS = None
TERRAIN_RAYS = 32
# the tip is the part that hooks geometry
TIP_RAYS = 8

# only spawns where the human rested on terrain; a teleport can't reproduce hammer contact, so hanging poses fall or wedge
CURRICULUM_SPAWNS = [
    (-2.42, -44.28,      0.00,   0.00, -0.357,   0.00),  # start
    # spawns through the first climb, from rest frames only: stage 0 and 1 were 23 units apart and nothing practised the wall
    ( -2.16, -38.43,   -709.82,  -20.76,  0.704,   0.05),  # approaching the tree
    ( -2.46, -33.06,   -978.50,  -39.99,  0.705,   0.16),  # below the first rock
    # no spawn on the first rock: every candidate drops over 3 units, as the human was hanging there
    ( 0.07, -20.78,  -3472.00, -76.75,  0.622, -41.10),  # dead tree hook
    ( 7.81, -15.21,  -4260.00, -28.70, -0.891, -20.41),  # top of first rock
    (17.99,   8.85,  -5674.00,   0.43,  0.686,  64.64),  # past the house
    # the zig-zag spawn wedges the hammer and lies past the recording, so it is left out
]
# set GOI_MAX_CURRICULUM_STAGE=0 to evaluate from the real start, since higher stages hand out free height and landmarks
MAX_CURRICULUM_STAGE = _int_env("GOI_MAX_CURRICULUM_STAGE", len(CURRICULUM_SPAWNS) - 1)
# the start and the frontier get fixed shares so neither is forgotten
CURRICULUM_START_SHARE    = _float_env("GOI_CURRICULUM_START_SHARE", 0.35)
CURRICULUM_FRONTIER_SHARE = _float_env("GOI_CURRICULUM_FRONTIER_SHARE", 0.35)
CURRICULUM_ADVANCE_EPISODES = 5
CURRICULUM_HEIGHT_TOLERANCE = 0.5
CURRICULUM_X_TOLERANCE      = 1.0

# 35 landmarks: the 11 early ones plus 24 arc-uniform samples from py=65 to the summit (tools/regen_landmarks.py)
LANDMARKS = [
    ("leave_start",    -2.00, -39.50,  10.0 * EARLY_LANDMARK_BONUS_SCALE),
    ("approach_tree",  -1.50, -34.00,  15.0 * EARLY_LANDMARK_BONUS_SCALE),
    ("tree_base",      -1.00, -28.00,  25.0 * EARLY_LANDMARK_BONUS_SCALE),
    ("dead_tree",      0.07, -20.78,  40.0 * ROUTE_LANDMARK_BONUS_SCALE),
    ("top_first_rock", 7.81, -15.21,  60.0 * ROUTE_LANDMARK_BONUS_SCALE),
    ("oar_traverse",   1.86,  -0.90,  60.0 * ROUTE_LANDMARK_BONUS_SCALE),
    ("past_house",    17.99,   8.85,  80.0 * ROUTE_LANDMARK_BONUS_SCALE),
    ("pipe_hook",     21.52,  15.25, 100.0 * ROUTE_LANDMARK_BONUS_SCALE),
    ("cup",           32.95,  20.92, 120.0 * ROUTE_LANDMARK_BONUS_SCALE),
    ("zig_zag",       47.43,  24.78, 160.0 * ROUTE_LANDMARK_BONUS_SCALE),
    ("tunnel_base",   65.28,  26.88, 220.0 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_00",      83.32,  33.39,  37.1 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_01",     104.89,  42.15,  37.1 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_02",     111.51,  17.18,  37.1 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_03",     126.52,   8.88,  37.1 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_04",     147.69,   4.71,  37.1 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_05",     164.30,  -1.56,  37.1 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_06",     189.03,   4.22,  37.1 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_07",     214.23,  14.20,  37.1 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_08",     229.03,  36.92,  37.1 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_09",     241.33,  58.26,  37.1 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_10",     255.42,  75.32,  37.1 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_11",     261.93,  58.56,  37.1 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_12",     263.54,  31.52,  37.1 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_13",     280.44,  16.68,  37.1 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_14",     301.78,  33.70,  37.1 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_15",     323.25,  50.13,  37.1 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_16",     346.92,  60.13,  37.1 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_17",     374.37,  63.18,  37.1 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_18",     401.90,  67.95,  37.1 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_19",     429.09,  73.51,  37.1 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_20",     456.23,  79.32,  37.1 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_21",     483.92,  83.11,  37.1 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_22",     511.59,  86.20,  37.1 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_23",     539.40,  88.51,  37.1 * ROUTE_LANDMARK_BONUS_SCALE),
]
LANDMARK_HEIGHT_TOLERANCE = _float_env("GOI_LANDMARK_HEIGHT_TOLERANCE", 0.5)
LANDMARK_X_TOLERANCE      = _float_env("GOI_LANDMARK_X_TOLERANCE", 1.0)


class GettingOverItEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, host=HOST, port=PORT, backend=None):
        super().__init__()
        self.host = host
        self.port = port
        self.sock = None
        self.file = None
        self._initial_raw = None
        # with a backend, I/O goes to the in-process sim instead of the game socket
        self._backend = backend

        # scaled to len(LANDMARKS) so the stall gate, delta clip and scale keep their calibration; None falls back to landmarks
        try:
            self._reference_path = load_reference_path(potential_scale=float(len(LANDMARKS)))
        except ValueError as e:
            # a wrong-map reference is an error, but it must not crash training
            print(f"[env] reference path rejected: {e}", flush=True)
            self._reference_path = None
        # pin landmark k to potential k so the early constants stay calibrated; snap first so np.interp gets increasing x
        self._lm_fracs_xp = None
        self._lm_fp = None
        if self._reference_path is not None:
            ref = self._reference_path
            fr = np.array([ref.arc_fraction(px, py) for (_n, py, px, _b) in LANDMARKS])
            if not np.all(np.diff(fr) > 0):
                # sort by arc fraction so the potential stays monotone
                order = np.argsort(fr)
                fr = fr[order]
                print("[env] WARNING: landmark arc-fractions non-monotonic, sorted",
                      flush=True)
            self._lm_fracs_xp = np.concatenate([[0.0], fr])
            self._lm_fp = np.arange(len(LANDMARKS) + 1, dtype=np.float64)
            print(f"[env] path-following reference loaded "
                  f"({ref.n} vertices, arclen={ref.total:.0f}); "
                  f"pinned {len(LANDMARKS)} landmarks, py=65->pot "
                  f"{float(np.interp(ref.arc_fraction(26.88,65.28), self._lm_fracs_xp, self._lm_fp)):.1f}",
                  flush=True)
        # episode clock for the pace bonus
        self._pace_t0 = 0.0

        # obs: body (9), terrain rays, tip position (2), contact flags (2), goal vector (4); angle as sin/cos so it never wraps
        body_low  = [-50,  -5,  -30,  -30, -1.0, -1.0, -900, -1.0, -100.0, -50,  -5, 0.0, 0.0,
                     -1.0, -1.0, 0.0, 0.0]
        body_high = [ 30,  90,   30,   30,  1.0,  1.0,  900,  0.8,  100.0,  30,  90, 1.0, 1.0,
                      1.0,  1.0, 1.0, 1.0]
        # terrain distance (32) + surface normal (32) + tip rays (8)
        sensor_n  = TERRAIN_RAYS * 2 + TIP_RAYS
        self.observation_space = gym.spaces.Box(
            low=np.array( body_low  + [0.0] * sensor_n, dtype=np.float32),
            high=np.array(body_high + [1.0] * sensor_n, dtype=np.float32),
        )
        # the plugin's mouse delta saturates near 5, so the policy acts in [-1, 1] and step() maps it onto the useful band
        self.action_space = gym.spaces.Box(
            low=np.array( [-1.0, -1.0], dtype=np.float32),
            high=np.array([ 1.0,  1.0], dtype=np.float32),
        )

        self._max_progress  = 0.0
        self._prev_progress = 0.0
        self._max_route_potential  = 0.0
        self._prev_route_potential = 0.0
        self._max_height    = 0.0
        self._max_px        = -44.28  # rightmost x reached this episode
        self._landmarks_reached = set()
        self._stall_steps   = 0
        self._smooth_action = np.zeros(2, dtype=np.float32)
        self._episode_start = 0.0
        self._spawn_py      = -2.4  # updated each reset; lake = below this
        # keep the stage across restarts, or relaunched runs never build up curriculum progress
        self._stage_file = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "run_logs", f"curriculum_stage_{port}.txt")
        self._curriculum_stage = self._load_stage()
        self._advance_count    = 0
        self._seeded_landmarks = 0
        self._episode_stage    = 0
        self._worst_backtrack  = 0.0
        self._max_route_index  = 0.0
        self._idle_steps       = 0

        self._connect()

    def _sample_stage(self):
        """pick an unlocked stage, favouring the start and the frontier"""
        top = self._curriculum_stage
        if top <= 0:
            return 0
        r = self.np_random.random()
        if r < CURRICULUM_START_SHARE:
            return 0                      # keep the real start position fresh
        if r < CURRICULUM_START_SHARE + CURRICULUM_FRONTIER_SHARE:
            return top                    # keep pushing the furthest stage
        return int(self.np_random.integers(0, top + 1))   # revisit anything unlocked

    def _load_stage(self):
        try:
            with open(self._stage_file) as f:
                return max(0, min(int(f.read().strip()),
                                  len(CURRICULUM_SPAWNS) - 1, MAX_CURRICULUM_STAGE))
        except (OSError, ValueError):
            return 0

    def _save_stage(self):
        try:
            os.makedirs(os.path.dirname(self._stage_file), exist_ok=True)
            with open(self._stage_file, "w") as f:
                f.write(str(self._curriculum_stage))
        except OSError:
            pass

    def _connect(self, retries=40, delay=2.0):
        if self._backend is not None:
            return
        for i in range(1, retries + 1):
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.connect((self.host, self.port))
                s.settimeout(SOCKET_TIMEOUT)
                self.sock = s
                self.file = s.makefile("r", encoding="utf-8-sig")
                print(f"Connected to game on {self.host}:{self.port}")
                return
            except ConnectionRefusedError:
                print(f"Waiting for game ({i}/{retries})...")
                time.sleep(delay)
        raise RuntimeError("Could not connect — is the game running with BepInEx?")

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # advance on reaching the next stage's height and region, not on a combined score
        top_stage  = min(MAX_CURRICULUM_STAGE, len(CURRICULUM_SPAWNS) - 1)
        next_stage = min(self._curriculum_stage + 1, top_stage)
        if (self._reached_stage(next_stage)
                and self._curriculum_stage < top_stage):
            self._advance_count += 1
            if self._advance_count >= CURRICULUM_ADVANCE_EPISODES:
                self._curriculum_stage += 1
                self._advance_count     = 0
                adv_py, adv_px = CURRICULUM_SPAWNS[self._curriculum_stage][:2]
                self._save_stage()
                print(f"[curriculum] stage {self._curriculum_stage} "
                      f"— spawn py={adv_py}, px={adv_px}")

        # sample a stage: always spawning at the furthest one made the policy forget the start (landmarks 1.50 to 0.00)
        stage = self._sample_stage()
        spawn_py, spawn_px = CURRICULUM_SPAWNS[stage][:2]
        self._episode_stage = stage

        # send the full hammer pose, or the joints keep the last episode's state and the hammer sinks into the ground
        spawn_angle, spawn_angvel, spawn_ext, spawn_ext_vel = \
            CURRICULUM_SPAWNS[stage][2:6]

        raw = {}
        reset_ok = False
        for attempt in range(RESET_ATTEMPTS):
            # fall back to the start rather than kill the worker and the vec env with it
            if attempt == RESET_ATTEMPTS - 1 and stage != 0:
                spawn_py, spawn_px = CURRICULUM_SPAWNS[0][:2]
                spawn_angle, spawn_angvel, spawn_ext, spawn_ext_vel = CURRICULUM_SPAWNS[0][2:6]
                print(f"[warn] port {self.port}: falling back to start spawn", flush=True)
            # validate against this attempt's spawn, not the stage's threshold
            floor = spawn_py - 5.0

            t0 = _ts()
            self._send({
                "cmd": "reset",
                "px": spawn_px, "py": spawn_py,
                "angle": spawn_angle, "angvel": spawn_angvel,
                "ext": spawn_ext, "ext_vel": spawn_ext_vel,
            })
            raw = self._recv()
            # a first-frame wedge often clears within a few frames, so settle before judging
            if raw.get("py", 0.0) > floor and self._bad_reset_hammer(raw):
                raw = self._settle_reset(raw)
            if raw.get("py", 0.0) > floor and self._bad_reset_hammer(raw):
                raw = self._repair_reset_hammer(raw)
            t1 = _ts()
            if _DIAG:
                print(f"[diag port={self.port}] reset took {t1-t0:.3f}s py={raw.get('py',0):.2f}", flush=True)
            if raw.get("py", 0.0) > floor and not self._bad_reset_hammer(raw):
                reset_ok = True
                break
            # name the failed check and by how much; position and wedge failures have different causes
            reason = ("below floor" if raw.get("py", 0.0) <= floor
                      else f"wedged {raw.get('wedge_depth', 0.0):.3f}")
            print(f"[warn] bad reset py={raw.get('py', 0):.2f} "
                  f"tip_y={raw.get('tip_y', 0):.2f} target={spawn_py:.2f} "
                  f"({reason}), retrying ({attempt+1}/{RESET_ATTEMPTS})")
        if not reset_ok:
            raise RuntimeError(
                f"bad reset on port {self.port}: py={raw.get('py', 0):.2f}, "
                f"tip_y={raw.get('tip_y', 0):.2f}, "
                f"expected above {spawn_py - 5.0:.2f}"
            )

        self._spawn_py      = raw.get("py", spawn_py)
        self._max_height    = self._spawn_py
        self._max_progress  = self._max_height + raw.get("px", spawn_px) * PX_WEIGHT
        self._prev_progress = self._max_progress
        route_potential = self._route_potential(raw.get("px", spawn_px), self._spawn_py)
        self._max_route_potential  = route_potential
        self._prev_route_potential = route_potential
        self._max_px        = raw.get("px", spawn_px)
        # pre-seed landmarks the spawn already satisfies, so teleports earn no free bonuses
        self._landmarks_reached = {
            i for i, (_name, target_py, target_px, _bonus) in enumerate(LANDMARKS)
            if (
                self._spawn_py >= target_py - LANDMARK_HEIGHT_TOLERANCE
                and raw.get("px", spawn_px) >= target_px - LANDMARK_X_TOLERANCE
            )
        }
        # record what the spawn gave for free, so progress is reported net of it
        self._seeded_landmarks = len(self._landmarks_reached)
        self._worst_backtrack  = 0.0
        self._max_route_index  = self._route_index(raw.get("px", spawn_px),
                                                   raw.get("py", spawn_py))
        self._idle_steps       = 0
        self._stall_steps   = 0
        self._smooth_action = np.zeros(2, dtype=np.float32)
        self._episode_start = raw.get("game_time", 0.0)
        # start the pace clock at the expert's time for this spawn, or mid-route spawns read as behind
        if self._reference_path is not None:
            spawn_frac = self._reference_path.arc_fraction(
                raw.get("px", spawn_px), self._spawn_py)
            self._pace_t0 = self._reference_path.time_at_fraction(spawn_frac)
        else:
            self._pace_t0 = 0.0
        return self._obs(raw), {}

    def step(self, action):
        action = np.clip(action, self.action_space.low, self.action_space.high)
        self._smooth_action = (ACTION_SMOOTHING * action
                               + (1.0 - ACTION_SMOOTHING) * self._smooth_action)
        # map the smoothed action onto the band the hammer responds to
        mouse = self._smooth_action * ACTION_DELTA_SCALE

        reward     = 0.0
        terminated = False
        truncated  = False
        raw        = {}

        for _ in range(ACTION_REPEAT):
            t0 = _ts()
            self._send({"cmd": "step",
                        "mouse_dx": float(mouse[0]),
                        "mouse_dy": float(mouse[1])})
            t1 = _ts()
            raw        = self._recv()
            t2 = _ts()
            if _DIAG and (t1-t0 > 0.1 or t2-t1 > 0.1):
                print(f"[diag port={self.port}] send={t1-t0:.3f}s recv={t2-t1:.3f}s", flush=True)
            elapsed    = float(raw.get("game_time", 0)) - self._episode_start
            # budgets scale with height climbed, not height spawned, or high stages get up to 3.2x the budget for free
            climbed    = max(0.0, self._max_height - self._spawn_py)
            timeout    = EPISODE_BASE_S + climbed * EPISODE_PER_UNIT
            stall_cap  = STALL_BASE + int(climbed * STALL_PER_UNIT)
            terminated = bool(raw.get("done", False))
            truncated  = (
                elapsed > timeout
                or self._stall_steps > stall_cap
                or raw.get("py", 0.0) < self._spawn_py - FALL_TRUNCATE_MARGIN
                or (elapsed < 2.0 and self._bad_reset_hammer(raw))
            )
            reward    += self._reward(raw)
            action_mag = float(np.mean(self._smooth_action ** 2))
            reward    -= ACTION_COST * action_mag
            if terminated or truncated:
                break

        info = {
            "height":     raw.get("py", 0),
            "max_height": self._max_height,
            "max_px":     self._max_px,
            "progress":   raw.get("py", 0.0) + raw.get("px", 0.0) * PX_WEIGHT,
            "max_progress": self._max_progress,
            "route_potential": self._route_potential(raw.get("px", 0.0), raw.get("py", 0.0)),
            "max_route_potential": self._max_route_potential,
            "landmark_count": len(self._landmarks_reached),
            # the only spawn-independent progress figures; height and landmarks start seeded from the spawn
            "height_gained": self._max_height - self._spawn_py,
            "landmarks_earned": len(self._landmarks_reached) - self._seeded_landmarks,
            "curriculum_stage": self._episode_stage,
            "game_time":  raw.get("game_time", 0),
            "completed":  bool(raw.get("done", False)) and raw.get("py", 0) > COMPLETION_HEIGHT,
        }
        return self._obs(raw), reward, terminated, truncated, info

    def close(self):
        if self.sock:
            self.sock.close()
            self.sock = None
            self.file = None

    def _reward(self, raw):
        py       = raw.get("py", 0.0)
        px       = raw.get("px", 0.0)
        progress = py + px * PX_WEIGHT
        route_potential = self._route_potential(px, py)
        self._max_height = max(self._max_height, py)
        self._max_px     = max(self._max_px, px)

        # a small signed delta tells the critic the direction without making falls too costly
        record_gain = max(0.0, progress - self._max_progress)
        delta_gain  = progress - self._prev_progress
        self._prev_progress = progress
        route_gain = max(0.0, route_potential - self._max_route_potential)
        route_delta = route_potential - self._prev_route_potential
        self._prev_route_potential = route_potential

        r = 0.0
        r += ROUTE_POTENTIAL_SCALE * route_gain
        r += ROUTE_DELTA_REWARD_SCALE * float(np.clip(
            route_delta,
            -ROUTE_DELTA_REWARD_CLIP,
            ROUTE_DELTA_REWARD_CLIP,
        ))

        # capped so arc progress stays the main term; a lead pays, being behind costs nothing
        if self._reference_path is not None and PACE_BONUS_SCALE > 0.0:
            elapsed = float(raw.get("game_time", 0.0)) - self._episode_start
            agent_frac = self._reference_path.arc_fraction(px, py)
            expert_frac = self._reference_path.pace_fraction(self._pace_t0 + elapsed)
            lead = agent_frac - expert_frac
            if lead > 0.0:
                r += float(np.clip(PACE_BONUS_SCALE * lead,
                                   0.0, PACE_BONUS_CLIP))
        # pay height only while holding route ground, or flinging up and left scored as well as climbing
        if px >= self._max_px - BACKTRACK_TOLERANCE:
            r += RECORD_REWARD_SCALE * record_gain

        # charge newly lost ground once; billing the whole deficit each step drove ep_rew_mean to -2800
        deficit = max(0.0, self._max_px - BACKTRACK_TOLERANCE - px)
        newly_lost = max(0.0, deficit - self._worst_backtrack)
        self._worst_backtrack = max(self._worst_backtrack, deficit)
        if newly_lost > 0.0:
            r -= BACKTRACK_PENALTY * float(min(newly_lost, BACKTRACK_PENALTY_CLIP))
        r += DELTA_REWARD_SCALE * float(np.clip(
            delta_gain,
            -DELTA_REWARD_CLIP,
            DELTA_REWARD_CLIP,
        ))

        progress_made = route_gain > ROUTE_PROGRESS_THRESHOLD
        if not STALL_ON_ROUTE_ONLY:
            progress_made = progress_made or record_gain > PROGRESS_THRESHOLD

        if progress_made:
            self._max_progress = progress
            self._max_route_potential = max(self._max_route_potential, route_potential)
            self._stall_steps  = 0
        else:
            self._stall_steps += 1
            self._max_progress = max(self._max_progress, progress)
            self._max_route_potential = max(self._max_route_potential, route_potential)

        # landmarks are x/y gated so hops near the start don't pay
        for idx, (_name, target_py, target_px, bonus) in enumerate(LANDMARKS):
            if idx in self._landmarks_reached:
                continue
            reached_y = py >= target_py - LANDMARK_HEIGHT_TOLERANCE
            reached_x = px >= target_px - LANDMARK_X_TOLERANCE
            if reached_y and reached_x:
                r += bonus
                self._landmarks_reached.add(idx)

        # clipped hard so it can't explode
        vy = raw.get("vy", 0.0)
        vx = raw.get("vx", 0.0)
        r += float(np.clip(
            VY_REWARD_SCALE * vy + VX_REWARD_SCALE * vx,
            -VELOCITY_REWARD_CLIP,
            VELOCITY_REWARD_CLIP,
        ))

        # a tiny movement bonus, kept below the step cost so flailing still loses
        angvel = abs(raw.get("hammer_angvel", 0.0))
        r += float(np.clip(
            HAMMER_MOVEMENT_REWARD_SCALE * angvel,
            0.0,
            HAMMER_MOVEMENT_REWARD_CLIP,
        ))

        # pay for advancing; proximity alone made sitting at spawn (-1.0) safer than exploring (+81.5)
        idx = self._route_index(px, py)
        gain = idx - self._max_route_index
        if gain > 0:
            r += ROUTE_ADVANCE_SCALE * float(gain)
            self._max_route_index = idx
            self._idle_steps = 0
        else:
            self._idle_steps += 1
            if self._idle_steps > IDLE_GRACE_STEPS:
                r -= IDLE_PENALTY

        # cost for straying past a corridor, clipped so being lost doesn't stop the policy moving
        if ROUTE_POINTS is not None and ROUTE_DEVIATION_SCALE > 0.0:
            dev = self._route_deviation(px, py) - ROUTE_CORRIDOR
            if dev > 0.0:
                r -= ROUTE_DEVIATION_SCALE * float(min(dev, ROUTE_DEVIATION_CLIP))

        r -= STEP_COST

        # truncate big falls from the spawn quickly, rather than wasting minutes below
        if py < self._spawn_py - FALL_TRUNCATE_MARGIN:
            r -= 30.0

        # completion bonus
        if raw.get("done", False) and py > COMPLETION_HEIGHT:
            elapsed = raw.get("game_time", 0) - self._episode_start
            r += 1000.0 + max(0.0, 300.0 - elapsed) * 5.0

        return float(r)

    def _goal_vector(self, px, py):
        """unit direction and distance to the next unreached landmark, as (dx, dy, distance, route_fraction) in [0, 1]"""
        target = None
        for idx, (_name, ty, tx, _b) in enumerate(LANDMARKS):
            if idx not in self._landmarks_reached:
                target = (tx, ty)
                break
        if target is None:  # route complete, so aim at the summit
            target = (LANDMARKS[-1][2], COMPLETION_HEIGHT)

        dx, dy = target[0] - px, target[1] - py
        dist = float(np.hypot(dx, dy))
        if dist > 1e-6:
            dx, dy = dx / dist, dy / dist
        return (
            float(np.clip(dx, -1.0, 1.0)),
            float(np.clip(dy, -1.0, 1.0)),
            float(np.clip(dist / GOAL_DISTANCE_SCALE, 0.0, 1.0)),
            float(len(self._landmarks_reached) / len(LANDMARKS)),
        )

    def _route_index(self, px, py):
        """route progress as a point index, since distance from the line alone lets the policy sit at spawn"""
        if ROUTE_POINTS is None:
            return 0.0
        d2 = (ROUTE_POINTS[:, 0] - px) ** 2 + (ROUTE_POINTS[:, 1] - py) ** 2
        return float(d2.argmin())

    def _route_deviation(self, px, py):
        """distance from the route polyline, giving a signal between the sparse landmarks"""
        if ROUTE_POINTS is None:
            return 0.0
        d2 = (ROUTE_POINTS[:, 0] - px) ** 2 + (ROUTE_POINTS[:, 1] - py) ** 2
        return float(np.sqrt(d2.min()))

    def _route_potential(self, px, py):
        # with a TAS reference, progress is the projection onto the expert's polyline, scaled to [0, len(LANDMARKS)]
        if self._reference_path is not None:
            # landmark k maps to k, linear between, to keep the early density the constants assume
            frac = self._reference_path.arc_fraction(px, py)
            return float(np.interp(frac, self._lm_fracs_xp, self._lm_fp))

        # fallback: a segment advances only on moving toward the next waypoint, so height alone far left scores nothing
        points = [("start", CURRICULUM_SPAWNS[0][0], CURRICULUM_SPAWNS[0][1])]
        points.extend((name, target_py, target_px) for name, target_py, target_px, _bonus in LANDMARKS)

        potential = 0.0
        eps = 1e-6
        for idx in range(1, len(points)):
            _prev_name, prev_py, prev_px = points[idx - 1]
            _name, target_py, target_px = points[idx]

            if px >= target_px - LANDMARK_X_TOLERANCE and py >= target_py - LANDMARK_HEIGHT_TOLERANCE:
                potential = max(potential, float(idx))
                continue

            x_span = target_px - prev_px
            if abs(x_span) < eps:
                x_frac = 1.0
            else:
                x_frac = (px - prev_px) / x_span

            y_span = target_py - prev_py
            if y_span <= eps:
                y_frac = 1.0 if py >= target_py - LANDMARK_HEIGHT_TOLERANCE else 0.0
            else:
                y_frac = (py - prev_py) / y_span

            frac = float(np.clip(min(x_frac, y_frac), 0.0, 1.0))
            if frac > 0.0:
                potential = max(potential, float(idx - 1) + frac)

        return float(potential)

    def _reached_stage(self, stage):
        target_py, target_px = CURRICULUM_SPAWNS[stage][:2]
        return (
            self._max_height >= target_py - CURRICULUM_HEIGHT_TOLERANCE
            and self._max_px >= target_px - CURRICULUM_X_TOLERANCE
        )

    def _bad_reset_hammer(self, raw):
        # trust the plugin's penetration query; a tip_y check flagged the canonical start pose and cut episodes to ~21 steps
        if raw.get("hammer_stuck"):
            return True
        return False

    def _settle_reset(self, raw, steps=RESET_SETTLE_STEPS):
        """hold neutral for a few frames so a transient wedge can clear"""
        for _ in range(steps):
            self._send({"cmd": "step", "mouse_dx": 0.0, "mouse_dy": 0.0})
            raw = self._recv()
            if not self._bad_reset_hammer(raw):
                return raw
        return raw

    def _repair_reset_hammer(self, raw):
        best = raw
        for _ in range(RESET_REPAIR_STEPS):
            self._send({
                "cmd": "step",
                "mouse_dx": RESET_REPAIR_ACTION[0],
                "mouse_dy": RESET_REPAIR_ACTION[1],
            })
            raw = self._recv()
            if raw.get("tip_y", -999.0) > best.get("tip_y", -999.0):
                best = raw
            if not self._bad_reset_hammer(raw):
                return self._damp_reset_hammer(raw)
        return best

    def _damp_reset_hammer(self, raw):
        best = raw
        best_score = self._reset_stability_score(raw)
        for _ in range(RESET_DAMP_STEPS):
            self._send({"cmd": "step", "mouse_dx": 0.0, "mouse_dy": 0.0})
            raw = self._recv()
            score = self._reset_stability_score(raw)
            if not self._bad_reset_hammer(raw) and score < best_score:
                best = raw
                best_score = score
            if score < 25.0 and not self._bad_reset_hammer(raw):
                return raw
        return best

    def _reset_stability_score(self, raw):
        return (
            abs(raw.get("hammer_ext_vel", 0.0))
            + 0.1 * abs(raw.get("hammer_angvel", 0.0))
            + 0.1 * abs(raw.get("vy", 0.0))
            + 0.05 * abs(raw.get("vx", 0.0))
        )

    def _obs(self, raw):
        angle_rad = np.deg2rad(raw.get("hammer_angle", 0.0))
        # older plugins send no terrain, so pad with "open" to keep the obs width
        def _fit(key, n, fill):
            v = raw.get(key) or [fill] * n
            if len(v) != n:
                v = (list(v) + [fill] * n)[:n]
            return v
        terrain = _fit("terrain", TERRAIN_RAYS, 1.0)
        normals = _fit("terrain_normal", TERRAIN_RAYS, 0.5)
        tiprays = _fit("tip_rays", TIP_RAYS, 1.0)
        return np.array([
            raw.get("px",             0.0),
            raw.get("py",             0.0),
            raw.get("vx",             0.0),
            raw.get("vy",             0.0),
            np.sin(angle_rad),
            np.cos(angle_rad),
            raw.get("hammer_angvel",  0.0),
            raw.get("hammer_ext",     0.0),
            raw.get("hammer_ext_vel", 0.0),
            raw.get("tip_x", 0.0),
            raw.get("tip_y", 0.0),
            1.0 if raw.get("hammer_touching") else 0.0,
            1.0 if raw.get("pot_grounded") else 0.0,
            *self._goal_vector(raw.get("px", 0.0), raw.get("py", 0.0)),
            *terrain,
            *normals,
            *tiprays,
        ], dtype=np.float32)

    def _send(self, msg):
        if self._backend is not None:
            self._backend.send(msg)
            return
        self.sock.sendall((json.dumps(msg) + "\n").encode("utf-8"))

    def _recv(self):
        if self._backend is not None:
            return self._backend.recv()
        line = self.file.readline()
        if not line:
            raise RuntimeError("Game closed the connection")
        return json.loads(line.strip())

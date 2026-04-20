#!/usr/bin/env python3
import json
import socket
import time

import gymnasium as gym
import numpy as np

HOST = "127.0.0.1"
PORT = 9999

EPISODE_TIMEOUT    = 600.0
COMPLETION_HEIGHT  = 85.0
CHECKPOINT_HEIGHTS = [
    3.3,   # dead tree top
    8.8,   # rock top
    16.0,  # house top
    22.0,  # pipe
    32.5,  # barrels
    47.2,  # zig zag
    54.3,  # trash can
    62.3,  # red bar
    66.7,  # tunnel base
    75.4,  # second light top
]

class GettingOverItEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, host=HOST, port=PORT):
        super().__init__()
        self.host = host
        self.port = port
        self.sock = None
        self.file = None

        # bounds from recorded play; angle accumulates without bound, so leave headroom
        self.observation_space = gym.spaces.Box(
            low=np.array( [ -60,  -10, -20000, -800, -1.2,    0,  -10, 0], dtype=np.float32),
            high=np.array([  30,  100,   1000,  800,  0.8, 7200,  100, 1], dtype=np.float32),
        )
        # obs: px, py, hammer_angle, hammer_angvel, hammer_ext, game_time, max_height, done
        self.action_space = gym.spaces.Box(
            low=np.array( [-30.0, -30.0], dtype=np.float32),
            high=np.array([ 30.0,  30.0], dtype=np.float32),
        )

        self._prev_height = 0.0
        self._max_height  = 0.0
        self._checkpoints = set()
        self._stall_steps  = 0

        self._connect()

    def _connect(self, retries=40, delay=2.0):
        for i in range(1, retries + 1):
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.connect((self.host, self.port))
                s.settimeout(30.0)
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
        # a reset sets ActionReady in the plugin, which releases one obs through DoReset
        self._send({"cmd": "reset"})
        raw = self._recv()
        self._prev_height = raw.get("py", 0.0)
        self._max_height  = self._prev_height
        self._checkpoints = set()
        self._stall_steps  = 0
        return self._obs(raw), {}

    def step(self, action):
        action = np.clip(action, self.action_space.low, self.action_space.high)
        self._send({"cmd": "step", "mouse_dx": float(action[0]), "mouse_dy": float(action[1])})
        raw = self._recv()
        terminated = bool(raw.get("done", False))
        truncated  = float(raw.get("game_time", 0)) > EPISODE_TIMEOUT
        info = {
            "height":     raw.get("py", 0),
            "max_height": self._max_height,
            "game_time":  raw.get("game_time", 0),
            "completed":  raw.get("py", 0) > COMPLETION_HEIGHT,
        }
        reward = self._reward(raw)
        self._prev_height = raw.get("py", 0.0)
        return self._obs(raw), reward, terminated, truncated, info

    def close(self):
        if self.sock:
            self.sock.close()
            self.sock = None
            self.file = None

    def _reward(self, raw):
        h     = raw.get("py", 0.0)
        delta = h - self._prev_height
        r     = delta * 10.0
        if delta < 0:
            r += delta * 10.0  # falling penalised 20x in total

        if h > self._max_height:
            r += (h - self._max_height) * 5.0
            self._max_height = h
            self._stall_steps = 0
        else:
            self._stall_steps += 1

        for cp in CHECKPOINT_HEIGHTS:
            if cp not in self._checkpoints and h > cp:
                r += 50.0
                self._checkpoints.add(cp)

        if self._stall_steps > 500:
            r -= 0.5

        r -= 0.005

        if raw.get("done", False) and h > COMPLETION_HEIGHT:
            elapsed = raw.get("game_time", EPISODE_TIMEOUT)
            r += 1000.0 + max(0.0, 300.0 - elapsed) * 5.0

        return float(r)

    def _obs(self, raw):
        return np.array([
            raw.get("px",            0.0),
            raw.get("py",            0.0),
            raw.get("hammer_angle",  0.0),
            raw.get("hammer_angvel", 0.0),
            raw.get("hammer_ext",    0.0),
            raw.get("game_time",     0.0),
            raw.get("max_height",    self._max_height),
            float(raw.get("done",    False)),
        ], dtype=np.float32)

    def _send(self, msg):
        self.sock.sendall((json.dumps(msg) + "\n").encode("utf-8"))

    def _recv(self):
        line = self.file.readline()
        if not line:
            raise RuntimeError("Game closed the connection")
        return json.loads(line.strip())

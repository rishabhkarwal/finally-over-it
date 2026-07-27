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

# 393 landmarks sampled every 2.0 arc units along the whole TAS climb (tools/regen_landmarks.py)
LANDMARKS = [
    ("climb_0000",    -1.98,   -42.44, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0001",    -1.80,   -40.46, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0002",    -2.14,   -38.50, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0003",    -1.07,   -36.89, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0004",     0.45,   -35.59, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0005",     1.75,   -34.09, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0006",     2.83,   -32.43, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0007",     4.06,   -30.86, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0008",     5.40,   -29.42, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0009",     6.31,   -27.76, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0010",     6.99,   -25.88, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0011",     6.99,   -23.90, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0012",     6.79,   -21.91, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0013",     6.74,   -19.91, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0014",     7.42,   -18.07, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0015",     8.17,   -16.24, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0016",     8.72,   -14.32, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0017",     9.60,   -12.54, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0018",    10.83,   -10.97, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0019",    11.69,    -9.18, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0020",    12.47,    -7.35, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0021",    12.78,    -5.37, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0022",    12.50,    -3.40, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0023",    11.91,    -1.48, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0024",    11.07,     0.32, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0025",    11.76,     2.05, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0026",    13.45,     3.11, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0027",    14.84,     4.53, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0028",    16.31,     5.87, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0029",    18.01,     6.91, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0030",    19.59,     8.11, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0031",    21.08,     9.45, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0032",    22.46,    10.88, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0033",    23.42,    12.62, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0034",    24.18,    14.42, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0035",    25.53,    15.72, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0036",    27.51,    16.03, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0037",    29.34,    16.82, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0038",    31.19,    17.08, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0039",    32.86,    18.16, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0040",    34.31,    19.52, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0041",    36.14,    20.16, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0042",    38.12,    20.39, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0043",    40.10,    20.71, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0044",    42.01,    21.26, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0045",    43.93,    21.34, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0046",    45.68,    22.30, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0047",    47.39,    23.31, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0048",    49.24,    24.01, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0049",    51.15,    23.47, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0050",    53.04,    22.82, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0051",    54.81,    21.91, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0052",    56.56,    20.96, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0053",    58.04,    19.62, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0054",    59.18,    17.99, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0055",    60.63,    17.02, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0056",    62.62,    16.98, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0057",    64.60,    17.27, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0058",    66.56,    17.67, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0059",    68.46,    18.27, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0060",    70.40,    18.30, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0061",    72.36,    18.68, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0062",    74.32,    19.00, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0063",    76.04,    20.02, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0064",    77.63,    21.22, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0065",    79.18,    22.46, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0066",    80.63,    23.83, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0067",    82.07,    25.22, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0068",    82.84,    27.04, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0069",    83.15,    29.01, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0070",    83.40,    30.99, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0071",    83.29,    32.98, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0072",    83.88,    34.84, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0073",    84.88,    36.56, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0074",    85.45,    38.47, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0075",    86.34,    40.22, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0076",    88.10,    41.10, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0077",    89.83,    41.67, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0078",    91.45,    40.69, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0079",    93.38,    41.21, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0080",    95.34,    41.54, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0081",    97.30,    41.84, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0082",    99.07,    41.14, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0083",   100.91,    40.72, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0084",   102.84,    41.16, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0085",   104.65,    42.02, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0086",   106.28,    42.37, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0087",   107.34,    40.73, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0088",   107.73,    38.77, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0089",   108.33,    36.87, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0090",   108.56,    34.89, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0091",   109.13,    33.02, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0092",   109.87,    31.16, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0093",   110.16,    29.18, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0094",   110.55,    27.22, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0095",   110.54,    25.22, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0096",   111.01,    23.29, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0097",   111.33,    21.32, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0098",   111.35,    19.32, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0099",   111.47,    17.32, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0100",   112.12,    15.50, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0101",   111.53,    13.59, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0102",   111.93,    11.88, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0103",   113.88,    11.96, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0104",   115.67,    12.86, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0105",   117.51,    13.64, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0106",   119.23,    14.62, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0107",   120.92,    15.70, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0108",   122.29,    17.07, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0109",   123.91,    16.14, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0110",   125.20,    14.66, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0111",   126.12,    12.92, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0112",   126.39,    10.97, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0113",   126.48,     8.99, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0114",   126.46,     7.02, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0115",   126.86,     5.12, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0116",   128.31,     3.76, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0117",   129.63,     2.73, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0118",   131.60,     3.03, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0119",   133.59,     3.16, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0120",   135.55,     3.57, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0121",   137.49,     4.05, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0122",   139.39,     4.67, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0123",   141.33,     4.73, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0124",   141.85,     3.61, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0125",   143.80,     3.85, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0126",   145.70,     4.47, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0127",   147.69,     4.71, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0128",   149.67,     4.96, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0129",   151.65,     5.19, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0130",   153.29,     6.07, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0131",   154.77,     7.23, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0132",   156.74,     7.56, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0133",   158.70,     7.98, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0134",   160.69,     8.03, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0135",   162.63,     7.84, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0136",   164.18,     6.60, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0137",   165.33,     4.98, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0138",   165.26,     3.03, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0139",   164.56,     1.21, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0140",   163.33,    -0.37, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0141",   164.45,    -1.66, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0142",   165.91,    -2.98, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0143",   167.28,    -4.22, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0144",   169.10,    -3.48, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0145",   170.92,    -2.68, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0146",   172.59,    -1.58, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0147",   174.43,    -0.84, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0148",   176.15,     0.14, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0149",   177.90,     1.07, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0150",   179.89,     1.24, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0151",   181.82,     1.74, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0152",   183.82,     1.77, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0153",   185.62,     2.57, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0154",   187.31,     3.63, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0155",   189.20,     4.29, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0156",   190.92,     5.30, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0157",   192.73,     6.15, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0158",   194.32,     7.35, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0159",   195.87,     8.42, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0160",   197.84,     8.78, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0161",   199.76,     9.33, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0162",   201.73,     9.66, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0163",   203.54,     9.85, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0164",   205.44,    10.28, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0165",   207.26,    11.11, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0166",   209.16,    11.71, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0167",   210.97,    12.57, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0168",   212.80,    13.37, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0169",   214.47,    14.44, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0170",   215.26,    16.24, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0171",   215.49,    18.15, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0172",   216.43,    19.82, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0173",   217.93,    21.15, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0174",   219.24,    22.65, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0175",   220.38,    24.29, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0176",   221.59,    25.87, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0177",   222.85,    27.39, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0178",   224.14,    28.91, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0179",   225.16,    30.63, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0180",   225.75,    32.53, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0181",   226.79,    34.20, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0182",   228.23,    35.53, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0183",   229.10,    37.28, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0184",   229.31,    39.24, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0185",   229.36,    41.21, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0186",   229.34,    43.20, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0187",   230.16,    44.99, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0188",   231.45,    46.51, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0189",   232.49,    48.22, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0190",   233.14,    50.11, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0191",   233.55,    52.06, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0192",   233.53,    54.05, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0193",   234.35,    55.62, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0194",   236.28,    56.13, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0195",   238.13,    56.87, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0196",   239.97,    57.58, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0197",   241.77,    58.44, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0198",   243.51,    59.40, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0199",   244.18,    61.08, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0200",   243.61,    62.82, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0201",   244.30,    64.65, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0202",   245.32,    66.34, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0203",   246.73,    67.75, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0204",   247.90,    69.37, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0205",   248.55,    71.26, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0206",   248.89,    73.23, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0207",   248.73,    73.43, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0208",   250.58,    73.17, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0209",   252.34,    74.12, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0210",   254.20,    74.82, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0211",   256.02,    75.65, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0212",   257.69,    76.75, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0213",   259.50,    77.55, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0214",   261.34,    77.13, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0215",   262.88,    75.86, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0216",   264.27,    74.42, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0217",   265.29,    72.72, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0218",   266.15,    70.97, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0219",   266.08,    69.00, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0220",   265.47,    67.10, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0221",   265.08,    65.15, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0222",   264.47,    63.26, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0223",   263.52,    61.50, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0224",   262.51,    59.78, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0225",   261.68,    57.96, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0226",   261.64,    55.97, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0227",   262.10,    54.04, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0228",   262.12,    52.04, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0229",   261.89,    50.06, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0230",   261.61,    48.08, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0231",   261.87,    46.10, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0232",   262.33,    44.16, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0233",   262.56,    42.18, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0234",   262.41,    40.19, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0235",   262.14,    38.21, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0236",   261.80,    36.24, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0237",   262.10,    34.28, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0238",   262.96,    32.51, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0239",   263.98,    30.78, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0240",   264.39,    28.83, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0241",   264.72,    26.86, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0242",   264.70,    24.86, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0243",   264.46,    22.87, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0244",   265.28,    21.14, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0245",   267.08,    20.29, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0246",   268.43,    18.83, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0247",   270.06,    17.76, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0248",   272.00,    17.32, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0249",   273.97,    16.98, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0250",   275.96,    16.74, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0251",   277.80,    15.99, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0252",   279.56,    15.89, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0253",   281.02,    17.27, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0254",   282.31,    18.79, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0255",   283.54,    20.36, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0256",   285.03,    21.69, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0257",   286.24,    23.26, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0258",   287.86,    24.40, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0259",   289.57,    25.42, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0260",   291.18,    26.60, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0261",   292.93,    27.55, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0262",   294.48,    28.72, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0263",   296.10,    29.85, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0264",   297.53,    31.23, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0265",   299.40,    31.88, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0266",   300.96,    33.14, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0267",   302.70,    34.11, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0268",   304.42,    35.09, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0269",   306.26,    35.87, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0270",   308.07,    36.71, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0271",   309.93,    37.44, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0272",   311.59,    38.53, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0273",   313.19,    39.69, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0274",   314.84,    40.81, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0275",   316.36,    42.09, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0276",   317.47,    43.62, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0277",   318.89,    45.02, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0278",   319.87,    46.76, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0279",   320.91,    48.41, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0280",   322.40,    49.70, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0281",   324.08,    50.77, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0282",   325.45,    52.23, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0283",   326.83,    53.63, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0284",   327.35,    55.53, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0285",   329.28,    55.85, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0286",   331.14,    56.56, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0287",   333.09,    56.99, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0288",   334.93,    57.78, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0289",   336.85,    58.32, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0290",   338.75,    58.90, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0291",   340.35,    60.10, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0292",   342.29,    60.45, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0293",   344.28,    60.64, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0294",   346.26,    60.46, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0295",   348.14,    59.97, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0296",   350.08,    60.42, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0297",   352.07,    60.60, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0298",   354.06,    60.82, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0299",   356.02,    60.56, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0300",   357.96,    60.48, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0301",   359.91,    60.86, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0302",   361.88,    61.20, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0303",   363.86,    61.52, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0304",   365.84,    61.83, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0305",   367.81,    62.14, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0306",   369.79,    62.46, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0307",   371.77,    62.77, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0308",   373.74,    63.08, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0309",   375.72,    63.40, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0310",   377.70,    63.70, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0311",   379.68,    64.01, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0312",   381.65,    64.32, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0313",   383.63,    64.67, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0314",   385.58,    65.11, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0315",   387.53,    65.54, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0316",   389.53,    65.56, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0317",   391.50,    65.86, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0318",   393.45,    66.31, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0319",   395.43,    66.65, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0320",   397.40,    66.96, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0321",   399.37,    67.32, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0322",   401.29,    67.86, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0323",   403.28,    68.11, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0324",   405.27,    68.34, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0325",   407.23,    68.70, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0326",   409.19,    69.10, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0327",   411.16,    69.48, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0328",   413.12,    69.87, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0329",   415.07,    70.30, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0330",   417.05,    70.57, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0331",   419.04,    70.74, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0332",   420.99,    71.17, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0333",   422.95,    71.57, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0334",   424.81,    72.30, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0335",   426.74,    72.83, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0336",   428.66,    73.39, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0337",   430.56,    73.99, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0338",   432.43,    74.67, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0339",   434.31,    75.35, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0340",   436.23,    75.92, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0341",   438.15,    76.49, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0342",   440.07,    77.06, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0343",   442.03,    77.44, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0344",   444.01,    77.51, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0345",   445.99,    77.80, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0346",   447.97,    78.07, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0347",   449.95,    78.39, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0348",   451.93,    78.59, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0349",   453.92,    78.83, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0350",   455.87,    79.26, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0351",   457.84,    79.59, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0352",   459.82,    79.91, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0353",   461.80,    80.21, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0354",   463.78,    80.49, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0355",   465.76,    80.75, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0356",   467.75,    81.02, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0357",   469.73,    81.28, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0358",   471.72,    81.55, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0359",   473.70,    81.81, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0360",   475.68,    82.07, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0361",   477.67,    82.33, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0362",   479.66,    82.58, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0363",   481.64,    82.83, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0364",   483.63,    83.08, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0365",   485.62,    83.30, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0366",   487.61,    83.48, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0367",   489.60,    83.73, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0368",   491.58,    84.01, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0369",   493.57,    84.21, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0370",   495.55,    84.46, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0371",   497.54,    84.69, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0372",   499.53,    84.92, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0373",   501.52,    85.15, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0374",   503.51,    85.37, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0375",   505.50,    85.58, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0376",   507.49,    85.79, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0377",   509.48,    85.99, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0378",   511.47,    86.19, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0379",   513.47,    86.38, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0380",   515.46,    86.57, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0381",   517.45,    86.76, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0382",   519.44,    86.94, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0383",   521.44,    87.12, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0384",   523.43,    87.29, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0385",   525.43,    87.46, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0386",   527.42,    87.62, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0387",   529.42,    87.78, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0388",   531.41,    87.94, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0389",   533.41,    88.09, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0390",   535.40,    88.23, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0391",   537.40,    88.38, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
    ("climb_0392",   539.40,    88.51, 4.529 * ROUTE_LANDMARK_BONUS_SCALE),
]
LANDMARK_HEIGHT_TOLERANCE = _float_env("GOI_LANDMARK_HEIGHT_TOLERANCE", 0.5)
LANDMARK_X_TOLERANCE      = _float_env("GOI_LANDMARK_X_TOLERANCE", 1.0)

# arrays, since a Python loop over 393 landmarks dominated the reward step
_LM_PY    = np.array([l[1] for l in LANDMARKS], dtype=np.float64)
_LM_PX    = np.array([l[2] for l in LANDMARKS], dtype=np.float64)
_LM_BONUS = np.array([l[3] for l in LANDMARKS], dtype=np.float64)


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
        _spawn_px = raw.get("px", spawn_px)
        _seed_mask = (
            (self._spawn_py >= _LM_PY - LANDMARK_HEIGHT_TOLERANCE)
            & (_spawn_px >= _LM_PX - LANDMARK_X_TOLERANCE)
        )
        self._landmarks_reached = set(np.nonzero(_seed_mask)[0].tolist())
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
        _newly = np.nonzero(
            (py >= _LM_PY - LANDMARK_HEIGHT_TOLERANCE)
            & (px >= _LM_PX - LANDMARK_X_TOLERANCE)
        )[0]
        for idx in _newly:
            idx = int(idx)
            if idx not in self._landmarks_reached:
                r += float(_LM_BONUS[idx])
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

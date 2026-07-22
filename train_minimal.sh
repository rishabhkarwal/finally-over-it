#!/usr/bin/env bash
# baseline: the fixed action interface and the smallest reward that says "go up the route"
# about a million steps of added machinery (terrain sensors, foveation, goal vector, deviation, idle and backtrack penalties, BC) reached about one landmark, no better than the start, and brought its own failures; none of it was ablated
# so this keeps route progress only, and each piece comes back only if eval shows it earns more landmarks from the start
# the obs is still the full 89-dim vector, which needs code changes to cut, but the reward no longer reads the sensors
set -euo pipefail
cd "$(dirname "$0")"

# dense route progress along the recorded human line, with its landmark bonuses
export GOI_ROUTE_POTENTIAL_SCALE=45.0
export GOI_ROUTE_DELTA_SCALE=2.0
export GOI_ROUTE_ADVANCE_SCALE=2.0
export GOI_ROUTE_LANDMARK_BONUS_SCALE=1.4
export GOI_STALL_ON_ROUTE_ONLY=1

# height and launch terms off, since they caused the up-and-left launching
export GOI_VY_REWARD_SCALE=0.0
export GOI_VX_REWARD_SCALE=0.0
export GOI_PX_WEIGHT=0.05
export GOI_RECORD_REWARD_SCALE=0.25
export GOI_DELTA_REWARD_SCALE=0.01

# every optional penalty off; each comes back only with evidence
export GOI_ROUTE_DEVIATION_SCALE=0.0
export GOI_BACKTRACK_PENALTY=0.0
export GOI_IDLE_PENALTY=0.0

exec venv/bin/python train.py "$@"

#!/usr/bin/env bash
# train on the route reward instead of the height-chasing defaults
# the defaults pay for height: VY_REWARD_SCALE pays upward velocity, progress = py + 0.3*px makes height worth 3.3x rightward travel, RECORD_REWARD_SCALE=4.0 pays new records, and ROUTE_POTENTIAL_SCALE=0 turns the route off, which is why a random policy out-climbed a trained one in tools/evaluate.py
# values come from the resume_best_route profile behind the survivor checkpoint (run_logs/overnight_supervisor_20260518_185912.log)
# GOI_FALL_TRUNCATE_MARGIN=8.0 is not copied: it puts the fall cutoff at -10.4, below the lake floor at -7.6, so resets came from underwater and the retry storms killed instances; keep the 3.0 default
set -euo pipefail
cd "$(dirname "$0")"

# route progress dominates
export GOI_ROUTE_POTENTIAL_SCALE=45.0
export GOI_ROUTE_DELTA_SCALE=2.0
export GOI_ROUTE_DELTA_CLIP=0.25
export GOI_ROUTE_PROGRESS_THRESHOLD=0.003
export GOI_ROUTE_LANDMARK_BONUS_SCALE=1.4

# stop paying for launching; these two drive the upward flailing
export GOI_VY_REWARD_SCALE=0.0
export GOI_VX_REWARD_SCALE=0.0

# height-based progress cut hard: px counts almost as much as py, and height records pay 16x less
export GOI_PX_WEIGHT=0.05
export GOI_RECORD_REWARD_SCALE=0.25
export GOI_DELTA_REWARD_SCALE=0.01

# only route progress resets the stall counter, so hovering and launching in place runs the episode out instead of farming reward
export GOI_STALL_ON_ROUTE_ONLY=1
export GOI_STALL_BASE=1000

exec venv/bin/python train.py "$@"

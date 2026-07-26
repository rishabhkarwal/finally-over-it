#!/usr/bin/env bash
# overnight headless PPO in the Box2D sim on stage-0 spawns, restarting on any crash
#
# it never touches the game stack on ports 9999-10003; LR runs 3e-4 to 1e-5
#
# watch: tail -f run_logs/sim_train.log
# eval:  python tools/evaluate.py --sim --model checkpoints_sim/<newest>.zip \
#            --vecnorm checkpoints_sim/<matching_vecnorm>.pkl
# stop:  touch sim/STOP_SIM_TRAIN, or kill the process group

set -u
cd "$(dirname "$0")/.."
mkdir -p checkpoints_sim run_logs

export GOI_MAX_CURRICULUM_STAGE=0  # lower-mountain band only, the one the rec gate validated
LOG=run_logs/sim_train.log
STOP=sim/STOP_SIM_TRAIN
rm -f "$STOP"

echo "=== sim overnight training started $(date) ===" | tee -a "$LOG"

while true; do
  if [ -f "$STOP" ]; then
    echo "=== STOP marker found, exiting $(date) ===" | tee -a "$LOG"
    break
  fi

  # resume from the newest checkpoint with its matching vecnorm, as the game watchdog does
  NEWEST=$(ls -t checkpoints_sim/goi_ppo_*_steps.zip 2>/dev/null | head -1)
  RESUME_ARGS=""
  if [ -n "${NEWEST:-}" ]; then
    STEPS=$(echo "$NEWEST" | grep -o '[0-9]\+_steps' | grep -o '^[0-9]\+')
    VN="checkpoints_sim/goi_ppo_vecnormalize_${STEPS}_steps.pkl"
    if [ -f "$VN" ]; then
      RESUME_ARGS="--resume $NEWEST --vecnorm $VN"
      echo "--- resuming from $NEWEST (+ $VN) $(date) ---" | tee -a "$LOG"
    fi
  fi

  # 6 SubprocVecEnv workers: 12 saturate this box at ~2100 steps/s, but the game stack already loads it, so 6 (~1700 steps/s) leaves it room; use 12 when the game is idle
  python train.py \
    --sim --sim-envs 6 \
    --no-bc \
    --timesteps 20000000 \
    --checkpoint-dir ./checkpoints_sim/ \
    --checkpoint-freq 100000 \
    --log-name sim_run \
    --output-model checkpoints_sim/goi_ppo_sim_final \
    --output-vecnorm checkpoints_sim/goi_ppo_sim_final_vecnorm.pkl \
    --learning-rate-start 3e-4 \
    --learning-rate-end 1e-5 \
    --n-steps 512 --batch-size 128 --n-epochs 5 \
    $RESUME_ARGS \
    >> "$LOG" 2>&1

  CODE=$?
  echo "--- train.py exited ($CODE) at $(date); restarting in 10s ---" | tee -a "$LOG"
  sleep 10
done

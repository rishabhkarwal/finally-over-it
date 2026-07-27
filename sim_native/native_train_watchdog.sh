#!/usr/bin/env bash
# keep the native PPO run alive overnight: poll every 60 s and resume a dead run from the newest checkpoint, never from scratch
cd "$(dirname "$0")/.."
CKPT_DIR="./checkpoints_native"
LOGDIR="run_logs"
PY="$HOME/Projects/goi/venv/bin/python"

is_running() { pgrep -f "train.py --native" >/dev/null 2>&1; }

launch() {
  local ts; ts=$(date +%Y%m%d_%H%M%S)
  local log="$LOGDIR/native_train_${ts}.log"
  # newest checkpoint (goi_ppo_*_steps.zip) and its vecnormalize, if any
  local ckpt vn resume_args=""
  ckpt=$(ls -t "$CKPT_DIR"/goi_ppo_*_steps.zip 2>/dev/null | head -1)
  if [ -n "$ckpt" ]; then
    vn=$(ls -t "$CKPT_DIR"/goi_ppo_vecnormalize_*_steps.pkl 2>/dev/null | head -1)
    resume_args="--resume $ckpt"
    [ -n "$vn" ] && resume_args="$resume_args --vecnorm $vn"
    echo "[watchdog $(date)] resuming from $ckpt" >> "$LOGDIR/native_watchdog.log"
  else
    echo "[watchdog $(date)] no checkpoint; fresh launch" >> "$LOGDIR/native_watchdog.log"
  fi
  GOI_MAX_CURRICULUM_STAGE=0 nohup "$PY" train.py --native --sim-envs 32 --no-bc \
    --n-steps 512 --batch-size 512 --n-epochs 4 --timesteps 40000000 \
    --log-name native_overnight --checkpoint-dir "$CKPT_DIR" \
    --output-model goi_ppo_native_final --output-vecnorm goi_native_vecnorm.pkl \
    $resume_args > "$log" 2>&1 &
  echo "[watchdog $(date)] launched pid $! -> $log" >> "$LOGDIR/native_watchdog.log"
}

echo "[watchdog $(date)] started" >> "$LOGDIR/native_watchdog.log"
while true; do
  if ! is_running; then
    echo "[watchdog $(date)] training not running; relaunching" >> "$LOGDIR/native_watchdog.log"
    launch
    sleep 30
  fi
  sleep 60
done

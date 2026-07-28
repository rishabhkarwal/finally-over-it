#!/usr/bin/env bash
# keep the native PPO run alive overnight: poll every 60 s and resume a dead run from the newest checkpoint, never from scratch
cd "$(dirname "$0")/.."
CKPT_DIR="./checkpoints_native"
LOGDIR="run_logs"
PY="$HOME/Projects/goi/venv/bin/python"

# match only the Python process: a health check or this script's launch line also contains "train.py --native" and made a dead run look alive
is_running() { pgrep -f "Python train.py --native" >/dev/null 2>&1; }

launch() {
  local ts; ts=$(date +%Y%m%d_%H%M%S)
  local log="$LOGDIR/native_train_${ts}.log"
  # newest checkpoint and its vecnormalize; build the args as an array so paths never word-split
  local ckpt vn steps; local -a resume=()
  ckpt=$(ls -t "$CKPT_DIR"/goi_ppo_*_steps.zip 2>/dev/null | head -1)
  if [ -n "$ckpt" ]; then
    # pair by step number, not mtime: an interrupted save could pair a VecNormalize from another step; fall back to mtime only with no match
    steps=$(basename -- "$ckpt" | sed -n 's/^goi_ppo_\([0-9][0-9]*\)_steps\.zip$/\1/p')
    vn=""
    if [ -n "$steps" ]; then
      vn=$(ls -t "$CKPT_DIR"/goi_ppo_vecnormalize_"${steps}"_steps.pkl 2>/dev/null | head -1)
    fi
    if [ -z "$vn" ]; then
      vn=$(ls -t "$CKPT_DIR"/goi_ppo_vecnormalize_*_steps.pkl 2>/dev/null | head -1)
      if [ -n "$vn" ]; then
        echo "[watchdog $(date)] WARNING: no exact-step vecnormalize match for $ckpt (steps=$steps); falling back to newest-by-mtime $vn" >> "$LOGDIR/native_watchdog.log"
      fi
    fi
    resume=(--resume "$ckpt")
    [ -n "$vn" ] && resume+=(--vecnorm "$vn")
    echo "[watchdog $(date)] resuming from $ckpt" >> "$LOGDIR/native_watchdog.log"
  else
    echo "[watchdog $(date)] no checkpoint; fresh launch" >> "$LOGDIR/native_watchdog.log"
  fi
  # curriculum back on: SolveTOI now caps its outer passes with GOI_MAX_TOI_PASSES=16, a compile-time constant in b2World.cpp, not an env var
  # the cap never fires on healthy states (bit-identical over all 393 landmark resets) and gave 0 hangs over 393 dirtied spawns
  nohup "$PY" train.py --native --sim-envs 64 --force-bc \
    --n-steps 512 --batch-size 1024 --n-epochs 4 --timesteps 40000000 \
    --log-name native_overnight --checkpoint-dir "$CKPT_DIR" \
    --output-model goi_ppo_native_final --output-vecnorm goi_native_vecnorm.pkl \
    "${resume[@]}" > "$log" 2>&1 &
  echo "[watchdog $(date)] launched pid $! -> $log" >> "$LOGDIR/native_watchdog.log"
}

echo "[watchdog $(date)] started" >> "$LOGDIR/native_watchdog.log"
hb=0
while true; do
  if ! is_running; then
    echo "[watchdog $(date)] training not running; relaunching" >> "$LOGDIR/native_watchdog.log"
    launch
    sleep 30
  fi
  hb=$((hb + 1))
  # heartbeat every ~30 min so a stalled watchdog shows in the log
  if [ $((hb % 30)) -eq 0 ]; then
    echo "[watchdog $(date)] heartbeat; train up=$(is_running && echo yes || echo no)" >> "$LOGDIR/native_watchdog.log"
  fi
  sleep 60
done

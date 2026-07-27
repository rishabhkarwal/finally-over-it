#!/usr/bin/env bash
# keep the ES run alive overnight: poll every 60 s and relaunch from the newest ES checkpoint, never from scratch
#
# runs instead of PPO to use all 10 cores; the PPO baseline is checkpoints_native/goi_ppo_10200000_steps.zip
cd "$(dirname "$0")/.."
SAVE_DIR="./checkpoints_es"
LOGDIR="run_logs"
PY="$HOME/Projects/goi/venv/bin/python"

is_running() { pgrep -f "es_train.py" >/dev/null 2>&1; }

launch() {
  local ts; ts=$(date +%Y%m%d_%H%M%S)
  local log="$LOGDIR/es_train_${ts}.log"
  local -a seed=()
  local ckpt
  ckpt=$(ls -t "$SAVE_DIR"/goi_es_gen*.zip 2>/dev/null | head -1)
  if [ -n "$ckpt" ]; then
    seed=(--init-from "$ckpt")
    echo "[es-watchdog $(date)] resuming from $ckpt" >> "$LOGDIR/es_watchdog.log"
  else
    echo "[es-watchdog $(date)] no checkpoint; fresh init" >> "$LOGDIR/es_watchdog.log"
  fi
  # shorter rollouts and a smaller pop give ~1.5 min per generation at ~1385 steps/s, so a learning curve shows by morning; raise both on a GPU box
  GOI_MAX_CURRICULUM_STAGE=0 nohup "$PY" sim_native/es_train.py \
    --n-envs 32 --pop 24 --sigma 0.02 --lr 0.02 \
    --rollout-steps 200 --generations 100000 \
    --save-dir "$SAVE_DIR" "${seed[@]}" > "$log" 2>&1 &
  echo "[es-watchdog $(date)] launched pid $! -> $log" >> "$LOGDIR/es_watchdog.log"
}

echo "[es-watchdog $(date)] started" >> "$LOGDIR/es_watchdog.log"
hb=0
while true; do
  if ! is_running; then
    echo "[es-watchdog $(date)] es not running; relaunching" >> "$LOGDIR/es_watchdog.log"
    launch
    sleep 30
  fi
  hb=$((hb + 1))
  if [ $((hb % 30)) -eq 0 ]; then
    echo "[es-watchdog $(date)] heartbeat; es up=$(is_running && echo yes || echo no)" >> "$LOGDIR/es_watchdog.log"
  fi
  sleep 60
done

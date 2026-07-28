#!/usr/bin/env bash
# monitor for the native run: restart training that hangs while alive
#
# the watchdog only restarts a dead process, but a reset TOI spin once kept it alive at 99% of a core with no checkpoint for ~2 hours
# no new checkpoint within STALL_SECS kills the run so the watchdog resumes it; a dead watchdog is relaunched too
# run: nohup bash sim_native/native_train_monitor.sh > run_logs/native_monitor.log 2>&1 &

set -u
cd "$(dirname "$0")/.." || exit 1

CKPT_DIR="./checkpoints_native"
WATCHDOG="sim_native/native_train_watchdog.sh"
POLL_SECS=120          # how often to check
STALL_SECS=900  # 15 min alive with no new checkpoint means hung
WATCHDOG_LOG="run_logs/native_watchdog.log"

log() { echo "[monitor $(date '+%H:%M:%S')] $*"; }

newest_ckpt_mtime() {
  # epoch mtime of the newest checkpoint, or 0 if none
  local f
  f=$(ls -t "$CKPT_DIR"/goi_ppo_*_steps.zip 2>/dev/null | head -1)
  [ -n "$f" ] && stat -f %m "$f" 2>/dev/null || echo 0
}

# match only the Python process running train.py: pgrep -f also matched health checks and the watchdog's launch line, so a stalled run looked alive
train_pid()    { pgrep -f "Python train.py --native"; }
watchdog_pid() { pgrep -f "native_train_watchdog.sh"; }

start_watchdog() {
  log "starting watchdog"
  nohup bash "$WATCHDOG" > "$WATCHDOG_LOG" 2>&1 &
  sleep 10
}

log "monitor up (poll=${POLL_SECS}s stall=${STALL_SECS}s)"
[ -z "$(watchdog_pid)" ] && start_watchdog

while true; do
  sleep "$POLL_SECS"

  # 1. watchdog alive?
  if [ -z "$(watchdog_pid)" ]; then
    log "watchdog dead -> relaunching"
    start_watchdog
    continue
  fi

  # 2. training alive?
  tp="$(train_pid)"
  if [ -z "$tp" ]; then
    log "training process down (watchdog should relaunch shortly)"
    continue
  fi

  # 3. stall check: time since the later of the newest checkpoint and process start, so a fresh restart doesn't fire it
  last=$(newest_ckpt_mtime)
  pstart=$(ps -o lstart= -p "$tp" >/dev/null 2>&1 && date -j -f "%c" "$(ps -o lstart= -p "$tp")" +%s 2>/dev/null || echo 0)
  # fall back to etime if lstart failed to parse
  if [ "${pstart:-0}" -eq 0 ]; then
    et=$(ps -o etimes= -p "$tp" 2>/dev/null | tr -d ' ')
    [ -n "$et" ] && pstart=$(( $(date +%s) - et )) || pstart=0
  fi
  ref=$last; [ "$pstart" -gt "$ref" ] && ref=$pstart
  now=$(date +%s)
  age=$(( now - ref ))
  if [ "$ref" -gt 0 ] && [ "$age" -gt "$STALL_SECS" ]; then
    log "HUNG: no checkpoint progress for ${age}s (>${STALL_SECS}s) while pid $tp alive -> killing to force resume"
    kill -9 $tp 2>/dev/null
    # the watchdog sees the dead process and resumes from the latest checkpoint
  fi
done

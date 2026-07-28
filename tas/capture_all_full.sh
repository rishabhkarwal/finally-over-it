#!/usr/bin/env bash
# capture each remaining full-summit .rec once, keep only those check_capture.py passes, and print a clean or corrupt summary
# corrupt or hung captures are skipped, not retried
# run it on a quiet machine with no PPO, since frame drops come from load
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

RUNS=(golfingoverit74 -30degreesidewayssexy56 -30degreesideways54 47touches hardmap2_57)
CLEAN=(); CORRUPT=()

for n in "${RUNS[@]}"; do
  echo "======== capturing $n ========"
  # capture_rec.sh stops itself at its 900 s deadline or PLAYBACK_DONE, and macOS has no timeout or gtimeout anyway
  if bash tas/capture_rec.sh "$n" >"/tmp/cap_${n}.log" 2>&1; then
    if ./venv/bin/python tas/check_capture.py "$n" >/dev/null 2>&1; then
      echo "  CLEAN: $n"; CLEAN+=("$n")
    else
      echo "  CORRUPT (frame drops) — discarding $n"
      ./venv/bin/python tas/check_capture.py "$n" 2>&1 | grep -E 'CORRUPT|OK' || true
      rm -f "tas/demos_raw/${n}.log"; CORRUPT+=("$n")
    fi
  else
    echo "  FAILED/TIMEOUT capture — skipping $n (see /tmp/cap_${n}.log)"
    rm -f "tas/demos_raw/${n}.log"; CORRUPT+=("$n")
  fi
done

echo "======== capture summary ========"
echo "CLEAN (${#CLEAN[@]}): ${CLEAN[*]:-none}"
echo "CORRUPT/SKIPPED (${#CORRUPT[@]}): ${CORRUPT[*]:-none}"
echo "======== all demos_raw gate ========"
./venv/bin/python tas/check_capture.py 2>&1
echo "CAPTURE_ALL_DONE"

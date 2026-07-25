#!/usr/bin/env bash
# replay one .rec through the record copy and log the full 89-dim obs, with real raycasts, to tas/demos_raw/<name>.log
# the plugin's AutoPlay driver (autoplay.txt marker) calls RewindController.NewStartPlayback() and logs AUTOPLAY_STARTED and PLAYBACK_DONE, which this script tails
# usage:
#   capture_rec.sh mainmap52
#   capture_rec.sh mainmap50 --windowed   visible, for debugging
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RECORD="${HOME}/Library/Application Support/Steam/steamapps/common/Getting Over It RECORD"
NAME="${1:?usage: capture_rec.sh <rec-name> [--windowed]}"
MODE="${2:-}"

REC_SRC="$REPO/recs/${NAME}.rec"
[[ -f "$REC_SRC" ]] || { echo "no such rec: $REC_SRC"; exit 1; }

GOI_REC="$RECORD/GOI.rec"
RECORD_LOG="$RECORD/BepInEx/record.log"
BEPINEX_LOG="$RECORD/BepInEx/LogOutput.log"
OUT="$REPO/tas/demos_raw/${NAME}.log"

# the record copy is a separate install that build_and_install.sh does not touch; a stale plugin there hangs in Awake() before runInBackground is set, so the capture freezes with 0 rows, hence the dll sync first
BUILT_DLL="$REPO/plugin/GOIRLPlugin/bin/Release/net35/GOIRLPlugin.dll"
if [[ -f "$BUILT_DLL" ]]; then
    cp "$BUILT_DLL" "$RECORD/BepInEx/plugins/GOIRLPlugin.dll"
    echo "[capture] synced plugin dll to RECORD ($(md5 -q "$BUILT_DLL"))"
else
    echo "[capture] WARN: no built dll at $BUILT_DLL — using whatever RECORD already has"
fi

echo "[capture] staging $NAME -> GOI.rec"
cp "$REC_SRC" "$GOI_REC"  # one clean timeline with no appending
: > "$RECORD_LOG"                              # fresh capture
touch "$RECORD/BepInEx/human.txt"  # MouseLockout off keeps the logging path active
touch "$RECORD/BepInEx/autoplay.txt"  # arm the AutoPlay driver
[[ -f "$BEPINEX_LOG" ]] && : > "$BEPINEX_LOG" || true

cd "$RECORD"
# windowed, because -batchmode and -nographics are untrusted on this macOS build; runInBackground keeps the loop ticking without focus
echo "[capture] launching WINDOWED (runInBackground keeps it live unfocused)"
./run_bepinex.sh >/tmp/goi_capture_stdout.log 2>&1 &
GAME_PID=$!
cd "$REPO"
echo "[capture] pid=$GAME_PID  waiting for AUTOPLAY_STARTED then PLAYBACK_DONE..."
FOCUS_PID=""

# 11k-frame runs take a few minutes, so the timeout is generous; record.log growing is the sign of life
DEADLINE=$(( $(date +%s) + 900 ))
STARTED=0
while kill -0 "$GAME_PID" 2>/dev/null; do
    if [[ $(date +%s) -ge $DEADLINE ]]; then
        echo "[capture] TIMEOUT — killing"; break
    fi
    if grep -q "AUTOPLAY_STARTED" "$BEPINEX_LOG" 2>/dev/null && [[ $STARTED -eq 0 ]]; then
        STARTED=1; echo "[capture] playback started ($(wc -l <"$RECORD_LOG") rows so far)"
    fi
    if grep -q "PLAYBACK_DONE" "$BEPINEX_LOG" 2>/dev/null; then
        echo "[capture] PLAYBACK_DONE seen — giving flush a moment"
        sleep 2
        break
    fi
    sleep 3
done

[[ -n "$FOCUS_PID" ]] && kill "$FOCUS_PID" 2>/dev/null || true
echo "[capture] stopping game pid=$GAME_PID"
kill "$GAME_PID" 2>/dev/null || true
sleep 1
pkill -f "Getting Over It RECORD/GettingOverIt.app" 2>/dev/null || true

rm -f "$RECORD/BepInEx/autoplay.txt"  # disarm so a later manual launch behaves normally

ROWS=$(wc -l <"$RECORD_LOG" 2>/dev/null || echo 0)
echo "[capture] record.log rows: $ROWS"
if [[ "$ROWS" -lt 100 ]]; then
    echo "[capture] FAILED: too few rows — did it reach the level / start playback?"
    echo "[capture] --- last 30 lines of BepInEx log ---"
    tail -30 "$BEPINEX_LOG" 2>/dev/null || true
    exit 2
fi

cp "$RECORD_LOG" "$OUT"
echo "[capture] wrote $OUT ($ROWS rows)"

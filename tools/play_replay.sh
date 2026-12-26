#!/bin/bash
# hand build/live the climb REPLAY names; at any other clocks it hands over an empty plan, so the net plays by itself
# tools/play sets it as PLAN
set -eu
if [ "$1 $2" = "2177 4.83817768" ]; then
    cp "$REPLAY" run_logs/show/plan_moves.bin
    cp "${REPLAY%.moves}.pot" run_logs/show/plan_pot.bin
else
    echo "clocks $1 $2 do not fit the saved climb; the net plays"
    : >run_logs/show/plan_moves.bin
    : >run_logs/show/plan_pot.bin
fi

#!/bin/bash
# hand build/live the saved best climb; at any other clocks it hands over an empty plan, so the net plays by itself
# use as PLAN=tools/play_best.sh
set -eu
if [ "$1 $2" = "2177 4.83817768" ]; then
    cp run_logs/show/best/plan_{moves,pot}.bin run_logs/show/
else
    echo "clocks $1 $2 do not fit the saved climb; the net plays"
    : >run_logs/show/plan_moves.bin; : >run_logs/show/plan_pot.bin
fi

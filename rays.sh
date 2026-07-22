#!/usr/bin/env bash
# show or hide the terrain-ray overlay on a running training instance
#   ./rays.sh on  [idx]   draw the rays and bring that instance on screen
#   ./rays.sh off [idx]   hide the rays and park it off screen again
# the plugin re-reads the marker about once a second, so nothing restarts
set -euo pipefail
cd "$(dirname "$0")"

MODE="${1:-on}"
IDX="${2:-0}"

if [ "$IDX" = "0" ]; then
  BEP="$HOME/Library/Application Support/Steam/steamapps/common/Getting Over It/BepInEx"
else
  BEP="$HOME/goi_instances/instance_${IDX}/BepInEx"
fi

if [ ! -d "$BEP" ]; then
  echo "no such instance: $IDX ($BEP)" >&2
  exit 1
fi

case "$MODE" in
  on)
    touch "$BEP/show_rays.txt"
    venv/bin/python launch_games.py --peek "$IDX" >/dev/null 2>&1 || true
    echo "rays ON for instance $IDX — window brought on screen"
    echo "green = open space, red = surface close, magenta cross = sensor origin"
    echo "hide again with: ./rays.sh off $IDX"
    ;;
  off)
    rm -f "$BEP/show_rays.txt"
    venv/bin/python launch_games.py --unpeek "$IDX" >/dev/null 2>&1 || true
    echo "rays OFF for instance $IDX — window parked off screen"
    ;;
  *)
    echo "usage: ./rays.sh [on|off] [instance_index]" >&2
    exit 1
    ;;
esac

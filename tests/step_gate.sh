#!/usr/bin/env bash
# gate: every recorded segment steps bit for bit like the game; skipped when no local dumps exist
set -euo pipefail
dirs=("$2"/seg*)
[ -d "${dirs[0]}" ] || { echo "no dumps in $2: record them with tools/dump"; exit 77; }
for d in "${dirs[@]}"; do
    out=$("$1" "$d") || { printf "%s failed:\n%s\n" "${d##*/}" "$out"; exit 1; }
    echo "${d##*/}: ${out##*$'\n'}"
done

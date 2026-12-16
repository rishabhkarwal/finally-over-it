#!/usr/bin/env bash
# gate: no fused multiply-add in a physics binary, since the game rounds every multiply and add apart
set -euo pipefail
if objdump -d --no-show-raw-insn "$1" | grep -Eiw 'f(n)?m(add|sub)|fml[as]|vfn?m(add|sub)[0-9a-z]*'; then
    echo "fused multiply-add found in $1" >&2
    exit 1
fi
echo "no fused multiply-add in $1"

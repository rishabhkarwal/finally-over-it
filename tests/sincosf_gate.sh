#!/usr/bin/env bash
# gate: the port's hashes over all 2^32 inputs equal x86_64 libm's, block for block
set -euo pipefail
ref="$(mktemp)"
port="$(mktemp)"
trap 'rm -f "$ref" "$port"' EXIT
arch -x86_64 "$1" > "$ref"
"$2" > "$port"
if ! diff -q "$ref" "$port" > /dev/null; then
    echo "sincosf port differs from libm in $(diff "$ref" "$port" | grep -c '^<') of 4096 blocks; first: $(diff "$ref" "$port" | grep -m1 '^<')" >&2
    exit 1
fi
echo "sincosf port matches libm on all 4096 blocks"

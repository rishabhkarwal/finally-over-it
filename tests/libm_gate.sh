#!/usr/bin/env bash
# gate: a libm port's block hashes equal x86_64 libm's, block for block; args: name, reference binary, port binary
set -euo pipefail
ref="$(mktemp)"
port="$(mktemp)"
trap 'rm -f "$ref" "$port"' EXIT
arch -x86_64 "$2" > "$ref"
"$3" > "$port"
if ! diff -q "$ref" "$port" > /dev/null; then
    echo "$1 port differs from libm in $(diff "$ref" "$port" | grep -c '^<') of 4096 blocks; first: $(diff "$ref" "$port" | grep -m1 '^<')" >&2
    exit 1
fi
echo "$1 port matches libm on all 4096 blocks"

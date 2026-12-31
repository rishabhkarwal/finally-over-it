#!/bin/bash
# tools/run's jump to twice the actions a second, with stand-ins for the two trainers
# usage: tests/run_gate.sh <tools/run>
set -euo pipefail
run=$1
all=$(mktemp -d)
trap 'rm -rf "$all"' EXIT

# <name> <best> <verdict>: tests once, or each time for `fast`, then waits for STOP
trainer() {
    cat >"$work/$1" <<END
#!/bin/bash
echo "$1 \$(basename "\$1") \$(awk '\$1 == "LAMBDA" {print \$2}' "\$SETTINGS")" >>"$work/calls"
[ -f "\$1/settings.txt" ] || printf 'HOLD_FRAMES 2\nLAMBDA 0.975\n' >"\$1/settings.txt"
if [ "$1" = fast ] || [ ! -f "\$1/ppo.bin" ]; then
    echo "$1" | tee "\$1/ppo.bin" >"\$1/best.bin"
    echo "BEST $2" >"\$1/state.txt"
    echo "1,1,1,1,1,$3" >>"\$1/tests.csv"
fi
for _ in \$(seq 40); do [ -e "\$1/STOP" ] && exit 0; sleep 0.5; done
exit 1
END
    chmod +x "$work/$1"
}

# <best at first> <best at twice the actions> <net expected> <file expected>
check() {
    local work=$all/$4
    mkdir "$work"
    trainer slow "$1" vary
    trainer fast "$2" best
    printf 'LAMBDA 0.975\n' >"$work/set"
    PROGRAM=$work/slow FASTER=$work/fast "$run" "$work/run" "$work/set" 1 x 2>"$work/err" &
    local pid=$!
    for _ in $(seq 60); do [ -e "$work/run/$4" ] && [ ! -d "$work/run/faster" ] && break; sleep 0.5; done
    sleep 1
    touch "$work/run/STOP"
    wait $pid || { cat "$work/err"; exit 1; }
    [ "$(cat "$work/run/ppo.bin")" = "$3" ] && [ -e "$work/run/$4" ] && [ "$(cat "$work/run/before_faster/ppo.bin")" = slow ] &&
        grep -qx "fast faster 0.9875" "$work/calls" && [ "$(tail -n 1 "$work/calls" | cut -d' ' -f1,2)" = "$3 run" ] ||
        { echo "$1 against $2: wrong" >&2; cat "$work/calls" "$work/run/out.txt" >&2; exit 1; }
}
check 57.0 56.0 fast jumped &
better=$!
check 57.0 56.8 slow tried
wait $better
echo "the jump to twice the actions a second is kept only when it is better"

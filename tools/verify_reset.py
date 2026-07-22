#!/usr/bin/env python3
"""check that resets settle to a clean hammer pose; a snap-through into terrain happens in the frames after the first obs, so each reset is held open for idle steps and the worst state is reported"""
import argparse
import json
import socket
import sys

SETTLE_WATCH_STEPS = 40


def send(sock, payload):
    sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))


def probe(port, resets, watch_steps):
    sock = socket.create_connection(("127.0.0.1", port), timeout=30)
    sock.settimeout(60)
    f = sock.makefile("r", encoding="utf-8-sig")

    def recv():
        while True:
            line = f.readline().strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "px" in msg:
                return msg

    recv()  # drain the initial observation the plugin pushes on connect

    failures = 0
    for i in range(resets):
        send(sock, {"cmd": "reset"})
        raw = recv()

        stuck_frames = 0
        min_tip_delta = raw.get("tip_y", 0.0) - raw.get("py", 0.0)
        if raw.get("hammer_stuck"):
            stuck_frames += 1

        # hold the pose with neutral actions and watch for a late snap-through
        for _ in range(watch_steps):
            send(sock, {"cmd": "step", "mouse_dx": 0.0, "mouse_dy": 0.0})
            raw = recv()
            if raw.get("hammer_stuck"):
                stuck_frames += 1
            min_tip_delta = min(min_tip_delta, raw.get("tip_y", 0.0) - raw.get("py", 0.0))

        ok = stuck_frames == 0
        failures += 0 if ok else 1
        status = "ok  " if ok else "STUCK"
        print(f"  [{port}] reset {i+1:2d}/{resets}  {status} "
              f"py={raw.get('py', 0):7.3f}  min_tip_delta={min_tip_delta:6.3f}  "
              f"stuck_frames={stuck_frames}/{watch_steps + 1}")

    sock.close()
    return failures


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ports", default="9999")
    ap.add_argument("--resets", type=int, default=10)
    ap.add_argument("--watch-steps", type=int, default=SETTLE_WATCH_STEPS)
    args = ap.parse_args()

    total = 0
    for port in [int(p) for p in args.ports.split(",")]:
        print(f"port {port}: {args.resets} resets, watching {args.watch_steps} frames each")
        total += probe(port, args.resets, args.watch_steps)

    if total:
        print(f"\nFAIL: {total} reset(s) left the hammer wedged in terrain.")
        return 1
    print("\nPASS: every reset produced a clean hammer pose.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

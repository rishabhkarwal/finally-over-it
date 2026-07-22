#!/usr/bin/env python3
"""
physics steps per second per instance, to check hidden windows keep full speed
macOS throttles minimised windows; parking one off screen should not
"""
import argparse
import json
import socket
import time


def bench(port, steps):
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

    recv()
    sock.sendall((json.dumps({"cmd": "reset"}) + "\n").encode())
    recv()

    t0 = time.monotonic()
    for _ in range(steps):
        sock.sendall((json.dumps({"cmd": "step", "mouse_dx": 5.0, "mouse_dy": 0.0}) + "\n").encode())
        recv()
    elapsed = time.monotonic() - t0
    sock.close()
    return steps / elapsed


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ports", default="9999")
    ap.add_argument("--steps", type=int, default=300)
    args = ap.parse_args()

    for port in [int(p) for p in args.ports.split(",")]:
        fps = bench(port, args.steps)
        print(f"  [{port}] {fps:6.1f} steps/s over {args.steps} steps")


if __name__ == "__main__":
    main()

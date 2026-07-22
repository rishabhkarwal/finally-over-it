#!/usr/bin/env python3
"""
log manual play: pass real mouse input through and log every physics step to play_log.csv

usage: start a game instance, run python harness.py, play, then Ctrl+C
"""

import csv
import json
import socket
import time

HOST = "127.0.0.1"
PORT = 9999
LOG_FILE = "play_log.csv"

FIELDS = [
    "step", "game_time", "elapsed",
    "px", "py", "vx", "vy",
    "hammer_angle", "hammer_angvel", "hammer_ext", "hammer_ext_vel",
    "max_height", "delta_py", "delta_px", "done",
]


def connect(retries=40, delay=2.0):
    for i in range(1, retries + 1):
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.connect((HOST, PORT))
            s.settimeout(30.0)
            print(f"Connected on {HOST}:{PORT}")
            return s
        except ConnectionRefusedError:
            print(f"Waiting ({i}/{retries})...")
            time.sleep(delay)
    raise RuntimeError("Could not connect")


def main():
    sock = connect()
    f = sock.makefile("r", encoding="utf-8-sig")

    # send passthrough so the plugin applies the real mouse while the step lock keeps ticking

    with open(LOG_FILE, "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=FIELDS)
        writer.writeheader()

        step = 0
        prev_py = None
        prev_px = None
        start_time = None

        print(f"Logging to {LOG_FILE} — play normally, Ctrl+C to stop\n")
        print(f"{'step':>6}  {'py':>7}  {'px':>7}  {'angle':>8}  {'ext':>7}  {'max_h':>7}")
        print("-" * 55)

        try:
            while True:
                # passthrough: the plugin lets the real mouse through and only sends obs back
                sock.sendall((json.dumps({"cmd": "passthrough"}) + "\n").encode())
                line = f.readline()
                if not line:
                    break
                obs = json.loads(line.strip())

                py = obs.get("py", 0.0)
                px = obs.get("px", 0.0)
                t  = obs.get("game_time", 0.0)

                if start_time is None:
                    start_time = t
                if prev_py is None:
                    prev_py = py
                if prev_px is None:
                    prev_px = px

                row = {
                    "step":          step,
                    "game_time":     round(t, 3),
                    "elapsed":       round(t - start_time, 3),
                    "px":            round(px, 3),
                    "py":            round(py, 3),
                    "vx":            round(obs.get("vx", 0.0), 3),
                    "vy":            round(obs.get("vy", 0.0), 3),
                    "hammer_angle":  round(obs.get("hammer_angle", 0.0), 2),
                    "hammer_angvel": round(obs.get("hammer_angvel", 0.0), 2),
                    "hammer_ext":    round(obs.get("hammer_ext", 0.0), 4),
                    "hammer_ext_vel":round(obs.get("hammer_ext_vel", 0.0), 4),
                    "max_height":    round(obs.get("max_height", py), 3),
                    "delta_py":      round(py - prev_py, 4),
                    "delta_px":      round(px - prev_px, 4),
                    "done":          int(obs.get("done", False)),
                }
                writer.writerow(row)

                if step % 30 == 0:
                    print(f"{step:>6}  {py:>7.2f}  {px:>7.2f}  {obs.get('hammer_angle', 0):>8.1f}  {obs.get('hammer_ext', 0):>7.4f}  {obs.get('max_height', py):>7.2f}")

                prev_py = py
                prev_px = px
                step += 1

                if obs.get("done"):
                    print(f"\n  *** reached the top at step {step} ***\n")

        except KeyboardInterrupt:
            pass

    print(f"\nSaved {step} steps to {LOG_FILE}")
    sock.close()


if __name__ == "__main__":
    main()

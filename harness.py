#!/usr/bin/env python3
"""usage: start the game with run_bepinex.sh, then python harness.py"""

import json
import random
import socket
import time

HOST = "127.0.0.1"
PORT = 9999

# 8 directions x 2 magnitudes (50%, 100% of 30) + no-op = 17 actions
_D = 30.0
_H = _D * 0.5               # half magnitude
_X = _D * 0.707  # diagonal full (30 x 1/sqrt(2))
_Y = _H * 0.707             # diagonal half
ACTIONS = [
    # no-op
    (  0.0,   0.0),
    # cardinal, half
    ( _H,    0.0), (-_H,   0.0), (  0.0,  _H), (  0.0, -_H),
    # cardinal, full
    ( _D,    0.0), (-_D,   0.0), (  0.0,  _D), (  0.0, -_D),
    # diagonal, half
    ( _Y,   _Y), (-_Y,  _Y), ( _Y, -_Y), (-_Y, -_Y),
    # diagonal, full
    ( _X,   _X), (-_X,  _X), ( _X, -_X), (-_X, -_X),
]

# hold each action this many frames, about 0.2 s at 50 Hz, for slow deliberate moves
HOLD_FRAMES = 10


def connect(retries: int = 40, delay: float = 2.0) -> socket.socket:
    for attempt in range(1, retries + 1):
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.connect((HOST, PORT))
            s.settimeout(30.0)
            print(f"Connected to plugin on {HOST}:{PORT}")
            return s
        except ConnectionRefusedError:
            print(f"Waiting for plugin ({attempt}/{retries})...")
            time.sleep(delay)
    raise RuntimeError("Could not connect — is the game running with BepInEx?")


def send(sock: socket.socket, msg: dict) -> None:
    sock.sendall((json.dumps(msg) + "\n").encode("utf-8"))

def recv(f) -> dict:
    line = f.readline()
    if not line:
        raise RuntimeError("Game closed the connection")
    return json.loads(line.strip())

def fmt(obs: dict) -> str:
    return (
        f"py={obs['py']:+.2f}  "
        f"angle={obs['hammer_angle']:+.1f}  "
        f"angvel={obs['hammer_angvel']:+.1f}  "
        f"ext={obs['hammer_ext']:+.3f}  "
        f"t={obs['game_time']:.1f}s"
    )

def main() -> None:
    sock = connect()
    f = sock.makefile("r", encoding="utf-8-sig")

    step = 0
    action = random.choice(ACTIONS)
    hold_remaining = HOLD_FRAMES

    try:
        while True:
            if hold_remaining <= 0:
                action = random.choice(ACTIONS)
                hold_remaining = HOLD_FRAMES

            send(sock, {"cmd": "step", "mouse_dx": action[0], "mouse_dy": action[1]})
            obs = recv(f)
            step += 1
            hold_remaining -= 1

            print(f"[{step:>5}] dx={action[0]:+5.1f}  dy={action[1]:+5.1f}  |  {fmt(obs)}")

            if obs.get("done"):
                print("Episode complete — resetting")
                send(sock, {"cmd": "reset"})
                obs = recv(f)
                step = 0
                action = random.choice(ACTIONS)
                hold_remaining = HOLD_FRAMES

    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        sock.close()

if __name__ == "__main__":
    main()

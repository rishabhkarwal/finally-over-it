#!/usr/bin/env python3
"""
check the collider-off-during-settle reset fix on a spare instance
launches instance_6 on port 10004 with the new plugin, away from training on 9999-10003, and tears it down at the end
forces N resets at the default start and at each curriculum spawn, recording settled py, hammer_stuck and wedge_depth; the fix holds when every reset ends hammer_stuck=false with wedge_depth about 0
"""
import json
import os
import socket
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import launch_games as L
from environment import CURRICULUM_SPAWNS

PORT = 10004
IDX = 6
REPEATS = 8  # resets per spawn


def send_recv(sock, f, msg, timeout=10.0):
    sock.settimeout(timeout)
    sock.sendall((json.dumps(msg) + "\n").encode("utf-8"))
    line = f.readline().strip()
    return json.loads(line) if line else {}


def main():
    L.kill_port_processes([PORT])
    sh_path, bep_log = L.setup_instance(IDX, PORT)
    print(f"[verify] launching instance_{IDX} on port {PORT} with fresh dll")
    proc = L.launch_instance(sh_path, headless=False)
    try:
        L.send_start_and_wait(PORT)
        sock = socket.create_connection(("127.0.0.1", PORT), timeout=5)
        f = sock.makefile("r", encoding="utf-8-sig")

        spawns = [("start", (-2.42, -44.28, 0.0, 0.0, -0.357, 0.0))]
        for i, s in enumerate(CURRICULUM_SPAWNS[1:], 1):
            spawns.append((f"stage{i}", s))

        worst = {}
        for name, (py, px, angle, angvel, ext, ext_vel) in spawns:
            stuck_ct = 0
            depths = []
            pys = []
            for _ in range(REPEATS):
                raw = send_recv(sock, f, {
                    "cmd": "reset", "px": px, "py": py,
                    "angle": angle, "angvel": angvel,
                    "ext": ext, "ext_vel": ext_vel,
                }, timeout=15.0)
                # one step so the post-settle physics state shows
                raw = send_recv(sock, f, {"cmd": "step", "mouse_dx": 0.0, "mouse_dy": 0.0})
                if raw.get("hammer_stuck"):
                    stuck_ct += 1
                depths.append(float(raw.get("wedge_depth", 0.0)))
                pys.append(float(raw.get("py", 0.0)))
            worst[name] = (stuck_ct, min(depths) if depths else 0.0,
                           sum(pys) / len(pys), py)
            print(f"[verify] {name:8s} target_py={py:7.2f} | stuck {stuck_ct}/{REPEATS} "
                  f"| worst_depth {min(depths):.3f} | mean_py {sum(pys)/len(pys):7.2f}")

        sock.close()
        bad = [n for n, (sc, d, mp, tgt) in worst.items() if sc > 0 or d < -0.05]
        print("\n[verify] VERDICT:",
              "CLEAN — no wedged starts" if not bad
              else f"*** WEDGED at: {bad} ***")
        return 0 if not bad else 2
    finally:
        L.stop_proc(proc)
        L.kill_port_processes([PORT])


if __name__ == "__main__":
    sys.exit(main())

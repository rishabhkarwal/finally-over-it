#!/usr/bin/env python3
"""
capture game step responses for fitting the oracle's control layer
launches instance_6 on port 10004, away from training on 9999-10003, resets to the flat spawn, and for each case sends 180 raw step ticks at a fixed (mouse_dx, mouse_dy), logging hammer_angle (degrees, multi-turn), hammer_ext, px and py
it talks raw TCP and bypasses environment.py, so there is no smoothing or ACTION_REPEAT; one step is one 120 Hz tick, and mouse_dx is the raw GetAxis("mouseX") sample before the game's own sensitivity and smoothing, which the oracle must reproduce
writes sim/game_traces.json as {case: {mouse_dx, mouse_dy_expr, steps: [{angle, ext, px, py}, ...]}}
"""
import json
import math
import os
import socket
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import launch_games as L

PORT = 10004
IDX = 6
N_STEPS = 180
OUT_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sim", "game_traces.json")

# flat start spawn, the same as CURRICULUM_SPAWNS[0]
START_SPAWN = dict(py=-2.42, px=-44.28, angle=0.0, angvel=0.0, ext=-0.357, ext_vel=0.0)

# (name, dx or None, dy or None, sinusoid flag)
BATTERY = [
    ("null", 0.0, 0.0),
    ("dx_p05", 0.5, 0.0),
    ("dx_m05", -0.5, 0.0),
    ("dy_p05", 0.0, 0.5),
    ("dy_m05", 0.0, -0.5),
    ("dx_p15", 1.5, 0.0),
    ("dy_p15", 0.0, 1.5),
    ("diag_035", 0.35, 0.35),
]


def send_recv(sock, f, msg, timeout=10.0):
    sock.settimeout(timeout)
    sock.sendall((json.dumps(msg) + "\n").encode("utf-8"))
    line = f.readline().strip()
    return json.loads(line) if line else {}


def do_reset(sock, f):
    raw = send_recv(sock, f, {
        "cmd": "reset",
        "px": START_SPAWN["px"], "py": START_SPAWN["py"],
        "angle": START_SPAWN["angle"], "angvel": START_SPAWN["angvel"],
        "ext": START_SPAWN["ext"], "ext_vel": START_SPAWN["ext_vel"],
    }, timeout=15.0)
    print(f"[capture] reset -> {raw}")
    return raw


MAX_SETTLE_STEPS = 200
SETTLE_ANGVEL_TOL = 1.0     # deg/s
SETTLE_EXTVEL_TOL = 0.01    # units/s
SETTLE_SUSTAIN = 5  # consecutive steps under tolerance needed

CANONICAL_EXT_LO = -0.40
CANONICAL_EXT_HI = -0.30


def null_settle(sock, f, raw):
    """
    send null steps from `raw` until angvel and ext_vel stay under tolerance for SETTLE_SUSTAIN steps or MAX_SETTLE_STEPS runs out; returns (settled_obs, steps used)
    only call it from a clean lineage (fresh process or reset): settling after a previous case's high-energy end landed ext anywhere in [0.27, 0.70], while a clean reset settles at -0.353
    """
    quiet_run = 0
    for i in range(MAX_SETTLE_STEPS):
        angvel = abs(raw.get("hammer_angvel", 1e9))
        extvel = abs(raw.get("hammer_ext_vel", 1e9))
        if angvel < SETTLE_ANGVEL_TOL and extvel < SETTLE_EXTVEL_TOL:
            quiet_run += 1
            if quiet_run >= SETTLE_SUSTAIN:
                return raw, i
        else:
            quiet_run = 0
        raw = send_recv(sock, f, {"cmd": "step", "mouse_dx": 0.0, "mouse_dy": 0.0})
    return raw, MAX_SETTLE_STEPS


def get_canonical_t0(sock, f):
    """
    canonical t0 that survives the startup race and dirty state; returns (t0_obs, boot_settle_steps, post_reset_settle_steps)
    settle whatever the game booted into, since the pot can be mid-flight (max_height 9-19) when reset first goes out
    reset to the flat spawn
    settle again, since the reset response still carries ext_vel and angvel; the null case settles at ext about -0.353
    """
    boot_raw = send_recv(sock, f, {"cmd": "step", "mouse_dx": 0.0, "mouse_dy": 0.0})
    _, n_boot = null_settle(sock, f, boot_raw)
    raw = do_reset(sock, f)
    t0, n_post = null_settle(sock, f, raw)
    return t0, n_boot, n_post


def run_case(sock, f, name, dx_fn, dy_fn, t0):
    """dx_fn and dy_fn map a step index to the mouse axis value for that tick; t0 is the settled rest obs from get_canonical_t0, recorded as step 0"""
    steps = []
    first = dict(angle=t0.get("hammer_angle", 0.0), ext=t0.get("hammer_ext", 0.0),
                 px=t0.get("px", 0.0), py=t0.get("py", 0.0))
    steps.append(first)
    for i in range(N_STEPS - 1):
        dx = dx_fn(i)
        dy = dy_fn(i)
        raw = send_recv(sock, f, {"cmd": "step", "mouse_dx": dx, "mouse_dy": dy})
        steps.append(dict(angle=raw.get("hammer_angle", 0.0), ext=raw.get("hammer_ext", 0.0),
                           px=raw.get("px", 0.0), py=raw.get("py", 0.0)))
    print(f"[capture] {name:12s} "
          f"t0 angle={first['angle']:9.3f} ext={first['ext']:7.4f} -> "
          f"final angle={steps[-1]['angle']:9.3f} ext={steps[-1]['ext']:7.4f}")
    return steps


def sin_dx(i):
    t = i / 120.0
    return math.sin(2 * math.pi * t * 1.0) * 0.8


ALL_CASES = BATTERY + [("sinusoid", None, None)]


MAX_RETRIES = 3


def run_one_case_fresh_process(name, dx, dy):
    """
    run one case on a fresh instance_6: settle, reset and settle to a canonical t0, run, then tear the process down; retries up to MAX_RETRIES when t0 ext is outside [CANONICAL_EXT_LO, CANONICAL_EXT_HI]
    a fresh process per case is needed because resetting after a violent case (ext 0.70, angvel up to 1360 deg/s) does not return to rest: the 30-frame HoldResetPose pins position but keeps the energy
    a fresh process can boot mid-flight (max_height 9-19 before the first command lands), hence the settle before reset in get_canonical_t0
    """
    for attempt in range(MAX_RETRIES):
        L.kill_port_processes([PORT])
        sh_path, bep_log = L.setup_instance(IDX, PORT)
        print(f"[capture] launching instance_{IDX} on port {PORT} for case {name!r} (attempt {attempt+1})")
        proc = L.launch_instance(sh_path, headless=False)
        try:
            L.send_start_and_wait(PORT)
            sock = socket.create_connection(("127.0.0.1", PORT), timeout=5)
            f = sock.makefile("r", encoding="utf-8-sig")

            # HandleClient pushes one obs as soon as the connection is accepted, before reading any command, since ObsReady is still true from PlayerControl.Start(); drain it
            stale = f.readline()
            print(f"[capture] drained stale pre-command obs: {stale.strip()[:100]}")

            t0, n_boot, n_post = get_canonical_t0(sock, f)
            ext0 = t0.get("hammer_ext", 0.0)
            print(f"[capture] {name:12s} boot_settle={n_boot:3d} post_settle={n_post:3d} "
                  f"t0 angle={t0.get('hammer_angle', 0.0):9.3f} ext={ext0:7.4f} "
                  f"angvel={t0.get('hammer_angvel', 0.0):8.3f} ext_vel={t0.get('hammer_ext_vel', 0.0):8.3f}")

            if not (CANONICAL_EXT_LO <= ext0 <= CANONICAL_EXT_HI):
                print(f"[capture] {name:12s} t0 NOT canonical (ext={ext0:.4f}), retrying...")
                sock.close()
                continue

            if name == "sinusoid":
                steps = run_case(sock, f, name, sin_dx, (lambda i: 0.0), t0)
            else:
                steps = run_case(sock, f, name, (lambda i, dx=dx: dx), (lambda i, dy=dy: dy), t0)

            sock.close()
            return steps
        finally:
            L.stop_proc(proc)
            L.kill_port_processes([PORT])

    raise RuntimeError(f"case {name!r}: failed to reach canonical t0 after {MAX_RETRIES} attempts")


def main():
    traces = {}
    for name, dx, dy in ALL_CASES:
        if name == "sinusoid":
            steps = run_one_case_fresh_process(name, None, None)
            traces[name] = dict(mouse_dx=None, mouse_dy=0.0, kind="sinusoid",
                                 freq_hz=1.0, amp=0.8, steps=steps)
        else:
            steps = run_one_case_fresh_process(name, dx, dy)
            traces[name] = dict(mouse_dx=dx, mouse_dy=dy, kind="constant", steps=steps)

        t0 = steps[0]
        print(f"[capture] {name:12s} VALIDITY t0 angle={t0['angle']:9.3f} ext={t0['ext']:7.4f}")

    with open(OUT_PATH, "w") as fh:
        json.dump(traces, fh, indent=1)
    print(f"[capture] wrote {OUT_PATH} ({len(traces)} cases)")

    # fresh-process resets rest at ext -0.34 to -0.365, so flag any case whose t0 is well outside that as dirty
    print("\n[capture] --- t0 validity check across cases ---")
    for name in traces:
        t0 = traces[name]["steps"][0]
        flag = "" if -0.40 <= t0["ext"] <= -0.30 else "  <<< SUSPECT (not canonical rest)"
        print(f"  {name:12s} t0 angle={t0['angle']:9.3f} ext={t0['ext']:7.4f}{flag}")


if __name__ == "__main__":
    main()

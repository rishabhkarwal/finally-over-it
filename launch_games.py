#!/usr/bin/env python3
import json
import os
import shutil
import socket
import subprocess
import sys
import time

PORTS         = [9999, 10000, 10001, 10002, 10003]
WINDOW_W      = 640
WINDOW_H      = 400
STEAM_ROOT    = os.path.expanduser("~/Library/Application Support/Steam/steamapps/common")
GAME_SRC      = os.path.join(STEAM_ROOT, "Getting Over It")
INSTANCES_DIR = os.path.expanduser("~/goi_instances")
BUNDLE_ID     = "net.Foddy.GettingOverIt"
CONNECT_TIMEOUT = 60
START_TIMEOUT   = 90


def force_resolution():
    keys = {
        "ResolutionWidth": WINDOW_W, "ResolutionHeight": WINDOW_H,
        "NativeWidth": WINDOW_W, "NativeHeight": WINDOW_H,
        "Fullscreen": 0,
        "Screenmanager Resolution Width": WINDOW_W,
        "Screenmanager Resolution Height": WINDOW_H,
        "Screenmanager Is Fullscreen mode": 0,
        "Screenmanager Fullscreen mode": 3,
    }
    for key, val in keys.items():
        subprocess.run(["defaults", "write", BUNDLE_ID, key, "-int", str(val)], check=True)
    print(f"  resolution locked to {WINDOW_W}x{WINDOW_H}")


def bepinex_log(game_dir):
    return os.path.join(game_dir, "BepInEx", "LogOutput.log")


def write_port(game_dir, port):
    path = os.path.join(game_dir, "BepInEx", "port.txt")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(str(port))


def setup_instance(idx, port):
    if idx == 0:
        write_port(GAME_SRC, port)
        return os.path.join(GAME_SRC, "run_bepinex.sh"), bepinex_log(GAME_SRC)

    inst_dir = os.path.join(INSTANCES_DIR, f"instance_{idx}")
    os.makedirs(inst_dir, exist_ok=True)

    for name in ("GettingOverIt.app", "libdoorstop.dylib", "changelog.txt"):
        dst = os.path.join(inst_dir, name)
        if not os.path.exists(dst):
            os.symlink(os.path.join(GAME_SRC, name), dst)

    sh_dst = os.path.join(inst_dir, "run_bepinex.sh")
    if not os.path.exists(sh_dst):
        shutil.copy2(os.path.join(GAME_SRC, "run_bepinex.sh"), sh_dst)
        os.chmod(sh_dst, 0o755)

    bep_dst = os.path.join(inst_dir, "BepInEx")
    if not os.path.exists(bep_dst):
        shutil.copytree(
            os.path.join(GAME_SRC, "BepInEx"), bep_dst,
            symlinks=False,
            ignore=shutil.ignore_patterns("cache", "LogOutput.log", "record.log"),
        )

    write_port(inst_dir, port)
    return sh_dst, bepinex_log(inst_dir)


def launch_instance(sh_path):
    return subprocess.Popen(
        ["bash", sh_path],
        cwd=os.path.dirname(sh_path),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def send_start_and_wait(port):
    deadline = time.time() + CONNECT_TIMEOUT
    sock = None
    while time.time() < deadline:
        try:
            sock = socket.create_connection(("127.0.0.1", port), timeout=2)
            break
        except OSError:
            time.sleep(1)
    if not sock:
        raise RuntimeError(f"port {port}: could not connect after {CONNECT_TIMEOUT}s")

    sock.settimeout(START_TIMEOUT)
    f = sock.makefile("r", encoding="utf-8-sig")
    sock.sendall((json.dumps({"cmd": "start"}) + "\n").encode("utf-8"))
    print(f"  [{port}] waiting for in_game...")

    deadline = time.time() + START_TIMEOUT
    while time.time() < deadline:
        try:
            line = f.readline().strip()
        except socket.timeout:
            break
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if msg.get("status") == "in_game":
            print(f"  [{port}] in game ✓")
            sock.close()
            return
        if msg.get("status") == "start_timeout":
            sock.close()
            raise RuntimeError(f"port {port}: start timeout")

    sock.close()
    raise RuntimeError(f"port {port}: never reached in_game")


def unminimise_game_window(idx, app_name="GettingOverIt"):
    subprocess.run(["osascript", "-e", f'''
        tell application "System Events"
            set procs to (every process whose name contains "{app_name}")
            if (count of procs) >= {idx + 1} then
                set proc to item {idx + 1} of procs
                set miniaturized of window 1 of proc to false
                perform action "AXRaise" of window 1 of proc
                set frontmost of proc to true
            end if
        end tell
    '''], capture_output=True)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else len(PORTS)
    ports = PORTS[:n]
    print(f"Launching {n} instance(s) on ports {ports}")
    force_resolution()

    procs = []
    for idx, port in enumerate(ports):
        print(f"\n[{idx}] port {port}")
        sh, _ = setup_instance(idx, port)
        p = launch_instance(sh)
        procs.append(p)
        send_start_and_wait(port)

    print(f"\nAll {n} ready. PIDs: {[p.pid for p in procs]}")
    print("Run train.py, then minimise_games.py to tile the windows.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import time

PORTS         = [9999, 10000, 10001, 10002, 10003, 10004]
DEFAULT_N     = 2
WINDOW_W      = 640
WINDOW_H      = 400
WINDOW_GAP    = 8
# park hidden windows just below the desktop; macOS clamps sideways offsets back on screen, and speed is the same either way
OFFSCREEN_MARGIN = 60
STEAM_ROOT    = os.path.expanduser("~/Library/Application Support/Steam/steamapps/common")
GAME_SRC      = os.path.join(STEAM_ROOT, "Getting Over It")
INSTANCES_DIR = os.path.expanduser("~/goi_instances")
BUNDLE_ID     = "net.Foddy.GettingOverIt"
CONNECT_TIMEOUT = int(os.environ.get("GOI_LAUNCH_CONNECT_TIMEOUT", "90"))
START_TIMEOUT   = int(os.environ.get("GOI_LAUNCH_START_TIMEOUT", "180"))
INSTANCE_START_RETRIES = int(os.environ.get("GOI_LAUNCH_INSTANCE_RETRIES", "3"))
PLUGIN_NAME = "GOIRLPlugin.dll"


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


def arrange_windows(count, app_name="GettingOverIt"):
    script = f'''
tell application "System Events"
    set procs to (every process whose name contains "{app_name}")
    set n to count of procs
    if n > {count} then set n to {count}
    repeat with i from 1 to n
        set proc to item i of procs
        if (count of windows of proc) > 0 then
            set win to window 1 of proc
            set miniaturized of win to false
            set size of win to {{{WINDOW_W}, {WINDOW_H}}}
            set position of win to {{{WINDOW_GAP} + ((i - 1) * ({WINDOW_W} + {WINDOW_GAP})), {WINDOW_GAP}}}
        end if
    end repeat
end tell'''
    subprocess.run(["osascript", "-e", script], capture_output=True)


def bepinex_log(game_dir):
    return os.path.join(game_dir, "BepInEx", "LogOutput.log")


def write_port(game_dir, port):
    path = os.path.join(game_dir, "BepInEx", "port.txt")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(str(port))


def sync_plugin(game_dir):
    src = os.path.join(GAME_SRC, "BepInEx", "plugins", PLUGIN_NAME)
    dst_dir = os.path.join(game_dir, "BepInEx", "plugins")
    dst = os.path.join(dst_dir, PLUGIN_NAME)
    if os.path.exists(src):
        os.makedirs(dst_dir, exist_ok=True)
        if os.path.abspath(src) == os.path.abspath(dst):
            return
        shutil.copy2(src, dst)


def setup_instance(idx, port):
    if idx == 0:
        write_port(GAME_SRC, port)
        sync_plugin(GAME_SRC)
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
    sync_plugin(inst_dir)
    return sh_dst, bepinex_log(inst_dir)


def launch_instance(sh_path, headless=False):
    game_args = [
        "-screen-width", str(WINDOW_W),
        "-screen-height", str(WINDOW_H),
        "-screen-fullscreen", "0",
        "-silent-crashes",
    ]
    if headless:
        game_args.extend(["-batchmode", "-nographics"])

    return subprocess.Popen(
        ["bash", sh_path, *game_args],
        cwd=os.path.dirname(sh_path),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def stop_proc(proc, grace=8):
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.time() + grace
    while time.time() < deadline:
        if proc.poll() is not None:
            return
        time.sleep(0.25)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def pids_on_ports(ports):
    pids = set()
    own_pid = os.getpid()
    for port in ports:
        res = subprocess.run(["lsof", "-tiTCP:" + str(port)], capture_output=True, text=True)
        for line in res.stdout.splitlines():
            line = line.strip()
            if line.isdigit() and int(line) != own_pid:
                pids.add(int(line))
    return sorted(pids)


def kill_port_processes(ports):
    pids = pids_on_ports(ports)
    if not pids:
        return
    subprocess.run(["kill", *[str(pid) for pid in pids]], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(2)
    remaining = pids_on_ports(ports)
    if remaining:
        subprocess.run(["kill", "-9", *[str(pid) for pid in remaining]], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(1)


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


def desktop_bottom(default=1600):
    """bottom edge of the desktop, for parking windows out of view"""
    res = subprocess.run(
        ["osascript", "-e", "tell application \"Finder\" to get bounds of window of desktop"],
        capture_output=True, text=True)
    try:
        return int(res.stdout.strip().split(",")[3])
    except (IndexError, ValueError):
        return default


def hide_windows(count, app_name="GettingOverIt"):
    """park windows just below the desktop; they keep running and peek_window brings one back"""
    y = desktop_bottom() - OFFSCREEN_MARGIN
    script = f'''
tell application "System Events"
    set procs to (every process whose name contains "{app_name}")
    set n to count of procs
    if n > {count} then set n to {count}
    repeat with i from 1 to n
        set proc to item i of procs
        if (count of windows of proc) > 0 then
            set win to window 1 of proc
            set miniaturized of win to false
            set size of win to {{{WINDOW_W}, {WINDOW_H}}}
            set position of win to {{((i - 1) * 30), {y}}}
        end if
    end repeat
end tell'''
    subprocess.run(["osascript", "-e", script], capture_output=True)


def peek_window(idx, app_name="GettingOverIt"):
    """bring one hidden instance on screen and focus it"""
    subprocess.run(["osascript", "-e", f'''
tell application "System Events"
    set procs to (every process whose name contains "{app_name}")
    if (count of procs) >= {idx + 1} then
        set proc to item {idx + 1} of procs
        if (count of windows of proc) > 0 then
            set win to window 1 of proc
            set miniaturized of win to false
            set size of win to {{{WINDOW_W}, {WINDOW_H}}}
            set position of win to {{{WINDOW_GAP}, {WINDOW_GAP}}}
            perform action "AXRaise" of win
            set frontmost of proc to true
        end if
    end if
end tell'''], capture_output=True)


def unpeek_window(idx, app_name="GettingOverIt"):
    """send a peeked instance back off screen"""
    y = desktop_bottom() - OFFSCREEN_MARGIN
    subprocess.run(["osascript", "-e", f'''
tell application "System Events"
    set procs to (every process whose name contains "{app_name}")
    if (count of procs) >= {idx + 1} then
        set proc to item {idx + 1} of procs
        if (count of windows of proc) > 0 then
            set position of window 1 of proc to {{{idx * 30}, {y}}}
        end if
    end if
end tell'''], capture_output=True)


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


def minimise_windows(count, app_name="GettingOverIt"):
    script = f'''
tell application "System Events"
    set procs to (every process whose name contains "{app_name}")
    set n to count of procs
    if n > {count} then set n to {count}
    repeat with i from 1 to n
        set proc to item i of procs
        if (count of windows of proc) > 0 then
            set miniaturized of window 1 of proc to true
        end if
    end repeat
end tell'''
    subprocess.run(["osascript", "-e", script], capture_output=True)


def parse_args():
    parser = argparse.ArgumentParser(description="Launch GOI instances for RL training.")
    parser.add_argument("count", nargs="?", type=int, default=DEFAULT_N)
    parser.add_argument("--visible", action="store_true",
                        help="Leave windows on screen and tiled instead of hiding them.")
    parser.add_argument("--minimise", action="store_true",
                        help="Minimise windows instead of parking them off-screen. "
                             "Same throughput; harder to peek at.")
    parser.add_argument("--headless", action="store_true",
                        help="Experimental: pass Unity -batchmode -nographics to the standalone player.")
    parser.add_argument("--visible-worker", action="store_true",
                        help="Run all instances headless EXCEPT worker 0, which stays a real "
                             "on-screen window so you can watch it play. Best throughput/visibility "
                             "trade: 4 headless workers + 1 you can eyeball for sane behaviour.")
    parser.add_argument("--peek", type=int, metavar="IDX",
                        help="Bring an already-running hidden instance on screen, then exit. "
                             "Does not disturb training.")
    parser.add_argument("--unpeek", type=int, metavar="IDX",
                        help="Send a peeked instance back off-screen, then exit.")
    parser.add_argument("--hide-all", action="store_true",
                        help="Park all running instances off-screen, then exit.")
    return parser.parse_args()


def main():
    args = parse_args()
    n = args.count

    # window-only modes act on running instances and exit
    if args.peek is not None:
        peek_window(args.peek)
        print(f"Instance {args.peek} is on screen. Hide it again with --unpeek {args.peek}")
        return
    if args.unpeek is not None:
        unpeek_window(args.unpeek)
        print(f"Instance {args.unpeek} parked off-screen.")
        return
    if args.hide_all:
        hide_windows(n)
        print(f"Parked up to {n} instance(s) off-screen.")
        return

    ports = PORTS[:n]
    if args.visible_worker:
        mode = "visible-worker (worker 0 on screen, rest headless)"
    elif args.headless:
        mode = "true headless"
    elif args.visible:
        mode = "visible"
    elif args.minimise:
        mode = "minimised window"
    else:
        mode = "hidden off-screen"
    print(f"Launching {n} instance(s) on ports {ports} ({mode} mode)")
    force_resolution()

    procs = []
    try:
        for idx, port in enumerate(ports):
            print(f"\n[{idx}] port {port}")
            sh, _ = setup_instance(idx, port)
            last_error = None
            # in visible-worker mode only worker 0 keeps a window
            inst_headless = args.headless or (args.visible_worker and idx != 0)
            inst_visible = not inst_headless
            for attempt in range(1, INSTANCE_START_RETRIES + 1):
                if attempt > 1:
                    print(f"  [{port}] retrying instance launch ({attempt}/{INSTANCE_START_RETRIES})")
                p = launch_instance(sh, headless=inst_headless)
                try:
                    send_start_and_wait(port)
                    procs.append(p)
                    if inst_visible:
                        arrange_windows(idx + 1)
                    break
                except Exception as exc:
                    last_error = exc
                    print(f"  [{port}] launch failed: {exc}")
                    stop_proc(p)
                    kill_port_processes([port])
                    time.sleep(3)
            else:
                raise RuntimeError(f"port {port}: failed after {INSTANCE_START_RETRIES} launches: {last_error}")
    except Exception:
        for proc in procs:
            stop_proc(proc)
        kill_port_processes(ports)
        raise

    print(f"\nAll {n} ready. PIDs: {[p.pid for p in procs]}")
    if args.visible_worker:
        # only worker 0 has a window, so leave it on screen
        arrange_windows(1)
        print("Worker 0 left visible on screen; workers 1+ are headless. Watch worker 0 to sanity-check behaviour.")
    elif not args.headless:
        arrange_windows(n)
        if args.visible:
            print("Windows left visible.")
        elif args.minimise:
            minimise_windows(n)
            print("Windows minimised. Training will keep running in the background.")
        else:
            hide_windows(n)
            print(f"Windows parked off-screen and still rendering at full speed.")
            print(f"Peek at one with:  python3 launch_games.py --peek <0-{n-1}>")
    print("Run train.py when ready.")


if __name__ == "__main__":
    main()

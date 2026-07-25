#!/usr/bin/env python3
"""
keep an overnight training run alive and log its progress
appends a one-line summary to run_logs/progress.md on an interval, relaunches training when it dies or the log stalls, and relaunches game instances whose ports go quiet, since one dead instance takes the vec env down
"""
import argparse
import os
import re
import socket
import subprocess
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROGRESS = os.path.join(ROOT, "run_logs", "progress.md")
CURRENT = os.path.join(ROOT, "run_logs", "CURRENT_RUN")
PY = os.path.join(ROOT, "venv", "bin", "python")
BASE_TRAIN_CMD = None
# relaunch through this wrapper so the reward environment variables survive
TRAIN_SCRIPT = os.environ.get("GOI_TRAIN_SCRIPT", "train_route.sh")
# relaunched game and eval instances run -batchmode -nographics, measured at about 1.4x steps per second each; off by default so a windowed run is never switched mid-flight
HEADLESS = os.environ.get("GOI_HEADLESS", "0") == "1"
# keep worker 0 visible and the rest headless, so a relaunch never hides the window being watched
VISIBLE_WORKER = os.environ.get("GOI_VISIBLE_WORKER", "0") == "1"
EVAL_PORT = None


def tail_metric(text, key):
    hits = re.findall(rf"\|\s+{re.escape(key)}\s+\|\s+([-\d.e+]+)\s+\|", text)
    return hits[-1] if hits else "-"


def training_alive():
    res = subprocess.run(["pgrep", "-f", "train.py --ports"], capture_output=True, text=True)
    return bool(res.stdout.strip())


def ports_alive(ports):
    dead = []
    for port in ports:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=3).close()
        except OSError:
            dead.append(port)
    return dead


def note(line):
    os.makedirs(os.path.dirname(PROGRESS), exist_ok=True)
    with open(PROGRESS, "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def free_mb():
    """reclaimable memory in MB, free plus inactive; macOS keeps free pages near zero for cache, so free alone warns constantly, while inactive pages can be reclaimed at once"""
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
        page = 16384
        free = inactive = 0
        for line in out.splitlines():
            if "page size of" in line:
                page = int(re.search(r"page size of (\d+)", line).group(1))
            elif line.startswith("Pages free"):
                free = int(re.search(r"(\d+)", line).group(1))
            elif line.startswith("Pages inactive"):
                inactive = int(re.search(r"(\d+)", line).group(1))
        return (free + inactive) * page / 1048576
    except Exception:
        return -1.0


def swap_mb():
    """swap in use; growth here, unlike low free pages, is a real warning"""
    try:
        out = subprocess.run(["sysctl", "-n", "vm.swapusage"],
                             capture_output=True, text=True).stdout
        return float(re.search(r"used\s*=\s*([0-9.]+)M", out).group(1))
    except Exception:
        return -1.0


def capture_train_cmd():
    """the running trainer's command line, so a relaunch keeps its checkpoint dir and step budget instead of hardcoded ones"""
    res = subprocess.run(["pgrep", "-f", "train.py --ports"], capture_output=True, text=True)
    pids = res.stdout.split()
    if not pids:
        return None
    out = subprocess.run(["ps", "-o", "command=", "-p", pids[0]],
                         capture_output=True, text=True).stdout.strip()
    return out.split() if out else None


def stray_instances(ports):
    """
    game instances not serving one of our training ports
    a leftover probe is about 1.4 GB; enough of them push macOS into swap and it kills training instances with nothing in the BepInEx logs
    opt-in only, since a stray probe looks the same as a game someone opened to play
    """
    res = subprocess.run(["pgrep", "-f", "GettingOverIt"], capture_output=True, text=True)
    running = {int(p) for p in res.stdout.split()}
    ours = set()
    # eval port counts as ours too; it is not in --ports, so it was reaped every cycle in an endless kill and relaunch loop
    guard_ports = list(ports) + ([EVAL_PORT] if EVAL_PORT else [])
    for port in guard_ports:
        r = subprocess.run(["lsof", "-tiTCP:" + str(port), "-sTCP:LISTEN"],
                           capture_output=True, text=True)
        ours |= {int(p) for p in r.stdout.split()}
    return running - ours


def port_has_listener(port):
    """true if something listens on the port, checked without connecting"""
    r = subprocess.run(["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN"],
                       capture_output=True, text=True)
    return bool(r.stdout.strip())


def relaunch_eval(port, train_count):
    """relaunch only the eval instance, in a subprocess so a failure cannot take the watchdog down"""
    subprocess.run(["pkill", "-f", f"instance_{train_count}/GettingOverIt"],
                   capture_output=True)
    time.sleep(3)
    helper = (
        "import sys; sys.path.insert(0, %r);"
        "import launch_games as L;"
        "sh,_=L.setup_instance(%d,%d);"
        "L.launch_instance(sh, headless=%r);"
        "L.send_start_and_wait(%d)"
        # the eval instance is never the watched worker, so it is headless in either headless mode
        % (ROOT, train_count, port, HEADLESS or VISIBLE_WORKER, port)
    )
    subprocess.run([PY, "-c", helper], cwd=ROOT, capture_output=True, timeout=300)


def relaunch(ports, resume, vecnorm):
    note(f"| {time.strftime('%H:%M:%S')} | RELAUNCHING training |")
    # kill the old trainer first; the plugin serves one client at a time, so two trainers would fight over the ports
    subprocess.run(["pkill", "-f", "train.py --ports"], capture_output=True)
    time.sleep(3)
    subprocess.run(["pkill", "-f", "GettingOverIt"], capture_output=True)
    time.sleep(5)
    # launch one extra instance when an eval port is in use; relaunching only len(ports) games killed eval, and its callback fails safe, so the run silently lost its only real progress measure
    n_games = len(ports) + (1 if EVAL_PORT else 0)
    launch_cmd = [PY, os.path.join(ROOT, "launch_games.py"), str(n_games)]
    if VISIBLE_WORKER:
        launch_cmd.append("--visible-worker")
    elif HEADLESS:
        launch_cmd.append("--headless")
    subprocess.run(launch_cmd, cwd=ROOT, capture_output=True, timeout=900)

    ts = time.strftime("%Y%m%d_%H%M%S")
    log = os.path.join(ROOT, "run_logs", f"train_overnight_{ts}.log")

    # relaunch through train_route.sh, never the captured python argv, which drops the GOI_* reward variables (reverting to height-chasing defaults) and the venv interpreter ("No module named torch" while the watchdog thought it had recovered)
    script = os.path.join(ROOT, TRAIN_SCRIPT)
    args_only = []
    if BASE_TRAIN_CMD:
        seen_py = False
        for tok in BASE_TRAIN_CMD:
            if not seen_py:
                if tok.endswith("train.py"):
                    seen_py = True
                continue
            args_only.append(tok)
    if not args_only:
        args_only = ["--ports", ",".join(str(p) for p in ports),
                     "--timesteps", "8000000",
                     "--checkpoint-dir", os.path.join(ROOT, "checkpoints_final"),
                     "--checkpoint-freq", "25000"]
    base = [script] + args_only

    # drop the captured resume and log name; both are set below
    cmd, skip = [], 0
    for i, tok in enumerate(base):
        if skip:
            skip = 0
            continue
        if tok in ("--resume", "--vecnorm", "--log-name"):
            skip = 1
            continue
        cmd.append(tok)
    cmd += ["--log-name", f"overnight_{ts}"]
    if resume and os.path.exists(resume):
        cmd += ["--resume", resume]
        if vecnorm and os.path.exists(vecnorm):
            cmd += ["--vecnorm", vecnorm]

    with open(log, "w") as fh:
        subprocess.Popen(["bash"] + cmd, cwd=ROOT, stdout=fh,
                         stderr=subprocess.STDOUT, start_new_session=True)
    with open(CURRENT, "w") as fh:
        fh.write(log)
    note(f"| {time.strftime('%H:%M:%S')} | new log {os.path.basename(log)} |")


def latest_checkpoint(directory):
    """
    newest step-numbered checkpoint and its VecNormalize stats
    goi_ppo_best_episode.zip is often the newest file, but its stats name does not match the (\\d+)_steps regex, so resuming from it drops VecNormalize and rescales the obs on every relaunch
    step checkpoints always ship vecnormalize_<steps>_steps.pkl, so the pair cannot race; a crash is a continuation, so resuming the latest state rather than the best is right
    """
    if not os.path.isdir(directory):
        return None, None
    step_zips = [f for f in os.listdir(directory)
                 if f.endswith(".zip") and re.search(r"(\d+)_steps", f)]
    if not step_zips:
        return None, None
    newest = max(step_zips, key=lambda f: os.path.getmtime(os.path.join(directory, f)))
    steps = re.search(r"(\d+)_steps", newest)
    cand = os.path.join(directory, f"goi_ppo_vecnormalize_{steps.group(1)}_steps.pkl")
    vec = cand if os.path.exists(cand) else None
    return os.path.join(directory, newest), vec


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ports", default="9999,10000,10001,10002")
    ap.add_argument("--interval", type=int, default=600)
    ap.add_argument("--checkpoints", default=os.path.join(ROOT, "checkpoints_overnight_fixed"))
    ap.add_argument("--reap-strays", action="store_true",
                    help="Kill game processes not serving a training port. Off by "
                         "default: it cannot tell a stray probe from a game you "
                         "launched yourself.")
    ap.add_argument("--train-script", default=None,
                    help="Shell script to relaunch training through, so the reward "
                         "environment it exports is preserved. Overrides GOI_TRAIN_SCRIPT.")
    ap.add_argument("--eval-port", type=int, default=None,
                    help="Evaluation instance port, so relaunches recreate it too and "
                         "its health is reported.")
    ap.add_argument("--min-free-mb", type=int, default=1500,
                    help="Warn when reclaimable memory (free+inactive) drops below "
                         "this. Running out is what silently kills game instances.")
    ap.add_argument("--target", type=int, default=8000000,
                    help="Stop relaunching once checkpoints reach this step count.")
    args = ap.parse_args()
    ports = [int(p) for p in args.ports.split(",")]

    global BASE_TRAIN_CMD, EVAL_PORT, TRAIN_SCRIPT
    BASE_TRAIN_CMD = capture_train_cmd()
    EVAL_PORT = args.eval_port
    if args.train_script:
        TRAIN_SCRIPT = args.train_script
    note(f"| relaunch script: {TRAIN_SCRIPT} |")
    note(f"\n## watchdog started {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    if BASE_TRAIN_CMD:
        note(f"| tracking: {' '.join(BASE_TRAIN_CMD[1:])[:150]} |")
    note("| time | steps | fps | ep_len | ep_rew | height | landmarks | note |")
    note("|---|---|---|---|---|---|---|---|")

    last_steps = None
    stall_count = 0
    swap_baseline = [-1.0]
    while True:
        time.sleep(args.interval)
        try:
            with open(CURRENT) as f:
                log = f.read().strip()
            if not os.path.isabs(log):
                log = os.path.join(ROOT, log)
            with open(log) as f:
                text = f.read()[-200000:]
        except OSError:
            note(f"| {time.strftime('%H:%M:%S')} | log unreadable |")
            continue

        steps = tail_metric(text, "total_timesteps")
        row = (f"| {time.strftime('%H:%M:%S')} | {steps} "
               f"| {tail_metric(text, 'fps')} "
               f"| {tail_metric(text, 'ep_len_mean')} "
               f"| {tail_metric(text, 'ep_rew_mean')} "
               f"| {tail_metric(text, 'episode_max_height_max100')} "
               f"| {tail_metric(text, 'episode_landmarks_max100')} |")

        dead = ports_alive(ports)
        # check the eval port for a listener with lsof, never by connecting, which would take the plugin's one client slot from the eval callback
        # an instance can be alive at 0% CPU with its server thread dead, so a process check is not enough; log scanning missed it too, since skip warnings only appear every eval-freq steps
        # training does not notice a dead eval instance, so no full relaunch recreates it and it is relaunched on its own here
        if EVAL_PORT and not port_has_listener(EVAL_PORT):
            note(f"| {time.strftime('%H:%M:%S')} | eval instance {EVAL_PORT} not "
                 f"listening — relaunching it alone |")
            relaunch_eval(EVAL_PORT, len(ports))
        if steps == last_steps and steps != "-":
            stall_count += 1
        else:
            stall_count = 0
        # need two flat samples in a row, so one buffered or unlucky read cannot kill a healthy run
        stalled = stall_count >= 2

        if not training_alive() or dead or stalled:
            # resuming keeps the step counter, so past the target a relaunch would train for zero steps, exit and spin
            ckpt, vec = latest_checkpoint(args.checkpoints)
            done = re.search(r"(\d+)_steps", os.path.basename(ckpt)) if ckpt else None
            if done and int(done.group(1)) >= args.target:
                note(row + f" target {args.target} reached, watchdog stopping |")
                return

            why = ("process gone" if not training_alive()
                   else f"ports down {dead}" if dead else "no step progress")
            note(row + f" {why} |")
            relaunch(ports, ckpt, vec)
            last_steps = None
            stall_count = 0
            continue

        # out of memory, macOS kills the game instances with no crash report and nothing in the BepInEx log, just every port down after a burst of rejected resets; log it so that is diagnosable
        mb = free_mb()
        sw = swap_mb()
        if swap_baseline[0] < 0 and sw >= 0:
            swap_baseline[0] = sw
        swap_growth = (sw - swap_baseline[0]) if sw >= 0 and swap_baseline[0] >= 0 else 0.0
        if (0 <= mb < args.min_free_mb) or swap_growth > 512:
            note(row + f" LOW MEMORY {mb:.0f}MB reclaimable, swap +{swap_growth:.0f}MB — "
                       f"instances are at risk of being killed; reduce --ports |")

        stray = stray_instances(ports) if args.reap_strays else set()
        if stray:
            for pid in stray:
                subprocess.run(["kill", str(pid)], capture_output=True)
            note(row + f" killed {len(stray)} stray instance(s) {sorted(stray)} |")
        else:
            note(row + " ok |")
        last_steps = steps


if __name__ == "__main__":
    main()

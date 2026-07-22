#!/usr/bin/env python3
import argparse
import datetime as dt
import os
import re
import subprocess
import time
from pathlib import Path


ERROR_RE = re.compile(r"Traceback|RuntimeError|Game closed|Connection|start_timeout|bad reset", re.I)
METRIC_PATTERNS = {
    "steps": r"total_timesteps\s+\|\s+([0-9]+)",
    "fps": r"fps\s+\|\s+([0-9.]+)",
    "reward": r"ep_rew_mean\s+\|\s+([-+0-9.eE]+)",
    "height": r"episode_max_height_max100\s+\|\s+([-+0-9.eE]+)",
    "landmarks": r"episode_landmarks_max100\s+\|\s+([-+0-9.eE]+)",
    "explained_var": r"explained_variance\s+\|\s+([-+0-9.eE]+)",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Periodic health check for GOI training.")
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--log", required=True)
    parser.add_argument("--ports", default="9999,10000")
    parser.add_argument("--interval-min", type=float, default=10.0)
    parser.add_argument("--once", action="store_true")
    return parser.parse_args()


def process_alive(pid):
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def ps_line(pid):
    res = subprocess.run(
        ["ps", "-p", str(pid), "-o", "pid,etime,pcpu,pmem,command"],
        capture_output=True,
        text=True,
    )
    lines = [line.strip() for line in res.stdout.splitlines() if line.strip()]
    return " | ".join(lines[1:]) if len(lines) > 1 else "missing"


def socket_summary(ports):
    args = ["lsof", "-nP"]
    for port in ports:
        args.append(f"-iTCP:{port}")
    res = subprocess.run(args, capture_output=True, text=True)
    text = res.stdout
    out = []
    for port in ports:
        listen = f":{port} (LISTEN)" in text
        established = f":{port}->" in text and "(ESTABLISHED)" in text
        out.append(f"{port}:listen={int(listen)},established={int(established)}")
    return "; ".join(out)


def latest_metrics(log_path):
    path = Path(log_path)
    if not path.exists():
        return {}, ["log missing"], None
    text = path.read_text(errors="replace")
    metrics = {}
    for key, pattern in METRIC_PATTERNS.items():
        matches = re.findall(pattern, text)
        if matches:
            metrics[key] = matches[-1]
    errors = ERROR_RE.findall(text[-20000:])
    return metrics, errors, path.stat().st_mtime


def fmt_metrics(metrics):
    if not metrics:
        return "metrics=none-yet"
    ordered = ["steps", "fps", "reward", "height", "landmarks", "explained_var"]
    return " ".join(f"{key}={metrics[key]}" for key in ordered if key in metrics)


def main():
    args = parse_args()
    ports = [p.strip() for p in args.ports.split(",") if p.strip()]
    interval = max(args.interval_min * 60.0, 5.0)
    print(
        f"[watch] pid={args.pid} log={args.log} ports={ports} "
        f"interval={args.interval_min:g}m",
        flush=True,
    )

    while True:
        now = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        alive = process_alive(args.pid)
        metrics, errors, mtime = latest_metrics(args.log)
        stale = ""
        if mtime is not None:
            age = time.time() - mtime
            if age > interval * 1.5:
                stale = f" stale_log_age_s={age:.0f}"
        status = "OK" if alive and not errors and not stale else "WARN"
        print(
            f"[{now}] {status} alive={int(alive)} {fmt_metrics(metrics)} "
            f"sockets=({socket_summary(ports)}) ps=({ps_line(args.pid)})"
            f"errors={len(errors)}{stale}",
            flush=True,
        )
        if args.once:
            break
        time.sleep(interval)


if __name__ == "__main__":
    main()

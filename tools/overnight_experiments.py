#!/usr/bin/env python3
import argparse
import copy
import datetime as dt
import json
import math
import os
import random
import re
import shutil
import signal
import subprocess
import time
from pathlib import Path


PORTS = [9999, 10000, 10001, 10002, 10003, 10004]
ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / "venv" / "bin" / "python"
BEST_ROUTE_MODEL = ROOT / "checkpoints_overnight" / "005_route_bonus" / "goi_ppo_780000_steps.zip"
BEST_ROUTE_VECNORM = ROOT / "checkpoints_overnight" / "005_route_bonus" / "goi_ppo_vecnormalize_780000_steps.pkl"
EVOLUTION_DIR = ROOT / "checkpoints_overnight" / "_evolution"
EVOLUTION_STATE = EVOLUTION_DIR / "state.json"
SURVIVOR_MODEL = EVOLUTION_DIR / "survivor_model.zip"
SURVIVOR_VECNORM = EVOLUTION_DIR / "survivor_vecnormalize.pkl"
HALL_OF_FAME_DIR = EVOLUTION_DIR / "hall_of_fame"

ERROR_RE = re.compile(r"Traceback|RuntimeError|Game closed|Connection|start_timeout|bad reset", re.I)
PATTERNS = {
    "steps": r"total_timesteps\s+\|\s+([0-9]+)",
    "fps": r"fps\s+\|\s+([0-9.]+)",
    "reward": r"ep_rew_mean\s+\|\s+([-+0-9.eE]+)",
    "height": r"episode_max_height_max100\s+\|\s+([-+0-9.eE]+)",
    "height_mean": r"episode_max_height_mean100\s+\|\s+([-+0-9.eE]+)",
    "progress": r"episode_max_progress_max100\s+\|\s+([-+0-9.eE]+)",
    "route": r"episode_route_max100\s+\|\s+([-+0-9.eE]+)",
    "landmarks": r"episode_landmarks_max100\s+\|\s+([-+0-9.eE]+)",
    "completions": r"completions\s+\|\s+([-+0-9.eE]+)",
    "explained_var": r"explained_variance\s+\|\s+([-+0-9.eE]+)",
}

PROFILES = [
    {
        "name": "resume_route_guarded",
        "env": {
            "GOI_PX_WEIGHT": "0.02",
            "GOI_RECORD_REWARD_SCALE": "0.05",
            "GOI_DELTA_REWARD_SCALE": "0.0",
            "GOI_ROUTE_POTENTIAL_SCALE": "70.0",
            "GOI_ROUTE_DELTA_SCALE": "3.0",
            "GOI_ROUTE_DELTA_CLIP": "0.20",
            "GOI_ROUTE_PROGRESS_THRESHOLD": "0.002",
            "GOI_STALL_ON_ROUTE_ONLY": "1",
            "GOI_STEP_COST": "0.0025",
            "GOI_ACTION_COST": "0.0002",
            "GOI_VY_REWARD_SCALE": "0.0",
            "GOI_VX_REWARD_SCALE": "0.0",
            "GOI_HAMMER_MOVEMENT_REWARD_SCALE": "0.0",
            "GOI_EARLY_LANDMARK_BONUS_SCALE": "4.0",
            "GOI_ROUTE_LANDMARK_BONUS_SCALE": "1.6",
            "GOI_PROGRESS_THRESHOLD": "999.0",
            "GOI_FALL_TRUNCATE_MARGIN": "8.0",
            "GOI_STALL_BASE": "700",
            "GOI_SOCKET_TIMEOUT": "90",
        },
        "args": [
            "--resume", str(BEST_ROUTE_MODEL),
            "--vecnorm", str(BEST_ROUTE_VECNORM),
            "--ent-coef", "0.003",
            "--learning-rate-start", "0.00002",
            "--learning-rate-end", "0.000003",
            "--n-steps", "128",
            "--batch-size", "128",
            "--n-epochs", "1",
        ],
    },
    {
        "name": "resume_route_sticky",
        "env": {
            "GOI_PX_WEIGHT": "0.0",
            "GOI_RECORD_REWARD_SCALE": "0.0",
            "GOI_DELTA_REWARD_SCALE": "0.0",
            "GOI_ROUTE_POTENTIAL_SCALE": "95.0",
            "GOI_ROUTE_DELTA_SCALE": "1.8",
            "GOI_ROUTE_DELTA_CLIP": "0.18",
            "GOI_ROUTE_PROGRESS_THRESHOLD": "0.002",
            "GOI_STALL_ON_ROUTE_ONLY": "1",
            "GOI_STEP_COST": "0.002",
            "GOI_ACTION_COST": "0.00015",
            "GOI_VY_REWARD_SCALE": "0.0",
            "GOI_VX_REWARD_SCALE": "0.0",
            "GOI_HAMMER_MOVEMENT_REWARD_SCALE": "0.0",
            "GOI_EARLY_LANDMARK_BONUS_SCALE": "5.0",
            "GOI_ROUTE_LANDMARK_BONUS_SCALE": "1.8",
            "GOI_PROGRESS_THRESHOLD": "999.0",
            "GOI_FALL_TRUNCATE_MARGIN": "8.0",
            "GOI_STALL_BASE": "850",
            "GOI_SOCKET_TIMEOUT": "90",
        },
        "args": [
            "--resume", str(BEST_ROUTE_MODEL),
            "--vecnorm", str(BEST_ROUTE_VECNORM),
            "--ent-coef", "0.0015",
            "--learning-rate-start", "0.00001",
            "--learning-rate-end", "0.000002",
            "--n-steps", "128",
            "--batch-size", "128",
            "--n-epochs", "1",
        ],
    },
    {
        "name": "route_strict_start",
        "env": {
            "GOI_PX_WEIGHT": "0.0",
            "GOI_RECORD_REWARD_SCALE": "0.0",
            "GOI_DELTA_REWARD_SCALE": "0.0",
            "GOI_ROUTE_POTENTIAL_SCALE": "80.0",
            "GOI_ROUTE_DELTA_SCALE": "4.0",
            "GOI_ROUTE_DELTA_CLIP": "0.25",
            "GOI_ROUTE_PROGRESS_THRESHOLD": "0.003",
            "GOI_STALL_ON_ROUTE_ONLY": "1",
            "GOI_STEP_COST": "0.0015",
            "GOI_ACTION_COST": "0.00015",
            "GOI_VY_REWARD_SCALE": "0.0",
            "GOI_VX_REWARD_SCALE": "0.0",
            "GOI_HAMMER_MOVEMENT_REWARD_SCALE": "0.0",
            "GOI_EARLY_LANDMARK_BONUS_SCALE": "6.0",
            "GOI_ROUTE_LANDMARK_BONUS_SCALE": "1.4",
            "GOI_PROGRESS_THRESHOLD": "999.0",
            "GOI_FALL_TRUNCATE_MARGIN": "7.0",
            "GOI_STALL_BASE": "700",
            "GOI_SOCKET_TIMEOUT": "90",
        },
        "args": ["--ent-coef", "0.035", "--learning-rate-start", "0.00025"],
    },
    {
        "name": "route_potential",
        "env": {
            "GOI_PX_WEIGHT": "0.05",
            "GOI_RECORD_REWARD_SCALE": "0.25",
            "GOI_DELTA_REWARD_SCALE": "0.01",
            "GOI_ROUTE_POTENTIAL_SCALE": "50.0",
            "GOI_ROUTE_DELTA_SCALE": "2.5",
            "GOI_ROUTE_DELTA_CLIP": "0.25",
            "GOI_ROUTE_PROGRESS_THRESHOLD": "0.003",
            "GOI_STALL_ON_ROUTE_ONLY": "1",
            "GOI_STEP_COST": "0.001",
            "GOI_ACTION_COST": "0.0001",
            "GOI_VY_REWARD_SCALE": "0.0",
            "GOI_VX_REWARD_SCALE": "0.0",
            "GOI_HAMMER_MOVEMENT_REWARD_SCALE": "0.00003",
            "GOI_EARLY_LANDMARK_BONUS_SCALE": "4.0",
            "GOI_ROUTE_LANDMARK_BONUS_SCALE": "1.4",
            "GOI_PROGRESS_THRESHOLD": "0.2",
            "GOI_FALL_TRUNCATE_MARGIN": "7.0",
            "GOI_STALL_BASE": "900",
            "GOI_SOCKET_TIMEOUT": "90",
        },
        "args": ["--ent-coef", "0.025", "--learning-rate-start", "0.00025"],
    },
    {
        "name": "route_bonus_refined",
        "env": {
            "GOI_PX_WEIGHT": "0.25",
            "GOI_RECORD_REWARD_SCALE": "2.0",
            "GOI_DELTA_REWARD_SCALE": "0.04",
            "GOI_ROUTE_POTENTIAL_SCALE": "18.0",
            "GOI_ROUTE_DELTA_SCALE": "0.75",
            "GOI_ROUTE_DELTA_CLIP": "0.25",
            "GOI_ROUTE_PROGRESS_THRESHOLD": "0.004",
            "GOI_STEP_COST": "0.0015",
            "GOI_ACTION_COST": "0.0001",
            "GOI_EARLY_LANDMARK_BONUS_SCALE": "3.0",
            "GOI_ROUTE_LANDMARK_BONUS_SCALE": "1.5",
            "GOI_PROGRESS_THRESHOLD": "0.02",
            "GOI_STALL_BASE": "1200",
            "GOI_SOCKET_TIMEOUT": "90",
        },
        "args": ["--ent-coef", "0.018"],
    },
    {
        "name": "free_explore",
        "env": {
            "GOI_PX_WEIGHT": "0.50",
            "GOI_RECORD_REWARD_SCALE": "2.0",
            "GOI_DELTA_REWARD_SCALE": "0.12",
            "GOI_ROUTE_POTENTIAL_SCALE": "6.0",
            "GOI_ROUTE_DELTA_SCALE": "0.4",
            "GOI_ROUTE_DELTA_CLIP": "0.25",
            "GOI_STEP_COST": "0.0",
            "GOI_ACTION_COST": "0.0",
            "GOI_EARLY_LANDMARK_BONUS_SCALE": "2.0",
            "GOI_ROUTE_LANDMARK_BONUS_SCALE": "1.0",
            "GOI_PROGRESS_THRESHOLD": "0.01",
            "GOI_FALL_TRUNCATE_MARGIN": "8.0",
            "GOI_STALL_BASE": "1400",
            "GOI_SOCKET_TIMEOUT": "90",
        },
        "args": ["--ent-coef", "0.03", "--learning-rate-start", "0.0002"],
    },
]

ENV_MUTATION_RANGES = {
    "GOI_PX_WEIGHT": (0.0, 0.08),
    "GOI_RECORD_REWARD_SCALE": (0.0, 0.35),
    "GOI_ROUTE_POTENTIAL_SCALE": (45.0, 130.0),
    "GOI_ROUTE_DELTA_SCALE": (1.0, 5.0),
    "GOI_ROUTE_DELTA_CLIP": (0.12, 0.30),
    "GOI_STEP_COST": (0.001, 0.006),
    "GOI_ACTION_COST": (0.00005, 0.00035),
    "GOI_EARLY_LANDMARK_BONUS_SCALE": (3.0, 7.0),
    "GOI_ROUTE_LANDMARK_BONUS_SCALE": (1.2, 2.4),
    "GOI_STALL_BASE": (500.0, 1200.0),
}

ARG_MUTATION_RANGES = {
    "--ent-coef": (0.0005, 0.008),
    "--learning-rate-start": (0.000005, 0.00005),
    "--learning-rate-end": (0.000001, 0.00001),
    "--policy-noise-std": (0.0, 0.0015),
}


def parse_args():
    parser = argparse.ArgumentParser(description="Run overnight GOI reward experiments indefinitely.")
    parser.add_argument("--processes", type=int, default=6)
    parser.add_argument("--check-min", type=float, default=10.0)
    parser.add_argument("--trial-min", type=float, default=45.0)
    parser.add_argument("--good-trial-min", type=float, default=180.0)
    parser.add_argument("--min-steps", type=int, default=25_000)
    parser.add_argument("--no-metric-min", type=float, default=12.0)
    parser.add_argument("--stale-metric-min", type=float, default=12.0)
    parser.add_argument("--checkpoint-freq", type=int, default=300_000)
    parser.add_argument("--height-threshold", type=float, default=0.0)
    parser.add_argument("--landmark-threshold", type=float, default=2.0)
    parser.add_argument("--route-threshold", type=float, default=2.0)
    parser.add_argument("--max-relaunch-failures", type=int, default=3)
    parser.add_argument("--no-evolution", action="store_true",
                        help="Disable survivor/offspring mode and run profiles as written.")
    parser.add_argument("--evolution-state", default=str(EVOLUTION_STATE))
    parser.add_argument("--elite-keep", type=int, default=12)
    return parser.parse_args()


def stamp():
    return dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def log_line(msg):
    print(f"[{dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def run(cmd, log_path, env=None, wait=False):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    f = log_path.open("ab")
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        stdout=f,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
    )
    if wait:
        code = proc.wait()
        f.close()
        return code
    return proc


def stop_process(proc, grace=10):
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
        time.sleep(0.5)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def pids_on_ports(ports):
    pids = set()
    for port in ports:
        res = subprocess.run(["lsof", "-tiTCP:" + str(port)], capture_output=True, text=True)
        for line in res.stdout.splitlines():
            line = line.strip()
            if line.isdigit():
                pids.add(int(line))
    return sorted(pids)


def kill_port_processes(ports):
    pids = pids_on_ports(ports)
    if not pids:
        return
    log_line(f"killing port processes: {pids}")
    subprocess.run(["kill", *[str(pid) for pid in pids]], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(5)
    remaining = pids_on_ports(ports)
    if remaining:
        subprocess.run(["kill", "-9", *[str(pid) for pid in remaining]], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(2)


def launch_games(count, trial_id):
    launch_log = ROOT / "run_logs" / f"overnight_launch_{trial_id}_{stamp()}.log"
    cmd = [str(PYTHON), "-u", "launch_games.py", str(count), "--visible"]
    log_line(f"launching {count} games; log={launch_log}")
    code = run(cmd, launch_log, wait=True)
    if code != 0:
        raise RuntimeError(f"launch_games.py failed with code {code}; see {launch_log}")
    return launch_log


def sockets_ok(ports):
    args = ["lsof", "-nP"]
    for port in ports:
        args.append(f"-iTCP:{port}")
    res = subprocess.run(args, capture_output=True, text=True)
    text = res.stdout
    out = {}
    for port in ports:
        out[port] = f":{port} (LISTEN)" in text and f":{port}->" in text and "(ESTABLISHED)" in text
    return out


def parse_metrics(log_path):
    if not log_path.exists():
        return {"errors": ["missing log"]}
    text = log_path.read_text(errors="replace")
    out = {"errors": ERROR_RE.findall(text[-30000:])}
    for key, pattern in PATTERNS.items():
        vals = [float(x) for x in re.findall(pattern, text)]
        if vals:
            out[key] = vals[-1]
            out[f"best_{key}"] = max(vals)
    return out


def metric_str(metrics):
    keys = [
        "steps",
        "fps",
        "reward",
        "height",
        "best_height",
        "route",
        "best_route",
        "landmarks",
        "best_landmarks",
        "explained_var",
    ]
    return " ".join(f"{k}={metrics[k]:.4g}" for k in keys if k in metrics)


def load_evolution_state(path):
    state_path = Path(path)
    if state_path.exists():
        with state_path.open("r") as f:
            state = json.load(f)
    else:
        state = {
            "generation": 0,
            "best_score": 33000.0,
            "survivor_model": str(SURVIVOR_MODEL),
            "survivor_vecnorm": str(SURVIVOR_VECNORM),
            "baseline_model": str(BEST_ROUTE_MODEL),
            "baseline_vecnorm": str(BEST_ROUTE_VECNORM),
            "lineage": [],
        }

    state_path.parent.mkdir(parents=True, exist_ok=True)
    survivor_model = Path(state.get("survivor_model", SURVIVOR_MODEL))
    survivor_vecnorm = Path(state.get("survivor_vecnorm", SURVIVOR_VECNORM))
    if not survivor_model.exists() and BEST_ROUTE_MODEL.exists():
        survivor_model.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(BEST_ROUTE_MODEL, survivor_model)
    if not survivor_vecnorm.exists() and BEST_ROUTE_VECNORM.exists():
        survivor_vecnorm.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(BEST_ROUTE_VECNORM, survivor_vecnorm)

    state["survivor_model"] = str(survivor_model)
    state["survivor_vecnorm"] = str(survivor_vecnorm)
    save_evolution_state(state, state_path)
    return state


def save_evolution_state(state, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        json.dump(state, f, indent=2, sort_keys=True)
    tmp.replace(path)


def strip_arg_pair(args, option):
    out = []
    skip = False
    for item in args:
        if skip:
            skip = False
            continue
        if item == option:
            skip = True
            continue
        out.append(item)
    return out


def get_arg(args, option, default):
    for idx, item in enumerate(args):
        if item == option and idx + 1 < len(args):
            return args[idx + 1]
    return default


def set_arg(args, option, value):
    args = strip_arg_pair(args, option)
    return [*args, option, str(value)]


def clamp(value, lo, hi):
    return max(lo, min(hi, value))


def mutate_float(rng, value, lo, hi, sigma=0.22):
    if value <= 0:
        return rng.uniform(lo, min(hi, lo + (hi - lo) * 0.25))
    factor = math.exp(rng.gauss(0.0, sigma))
    return clamp(value * factor, lo, hi)


def format_float(value):
    if abs(value) < 0.001 and value != 0:
        return f"{value:.8f}".rstrip("0").rstrip(".")
    return f"{value:.6f}".rstrip("0").rstrip(".")


def make_offspring_profile(base_profile, state, trial, profile_idx, evolution_enabled):
    profile = copy.deepcopy(base_profile)
    profile.setdefault("args", [])
    if not evolution_enabled:
        return profile

    generation = int(state.get("generation", 0))
    rng = random.Random(f"goi-gen-{generation}-trial-{trial}-profile-{profile_idx}-{profile['name']}")
    parent_model = state.get("survivor_model", str(BEST_ROUTE_MODEL))
    parent_vecnorm = state.get("survivor_vecnorm", str(BEST_ROUTE_VECNORM))

    args = list(profile.get("args", []))
    for option in ("--resume", "--vecnorm"):
        args = strip_arg_pair(args, option)
    args = ["--resume", parent_model, "--vecnorm", parent_vecnorm, *args]

    env = profile.setdefault("env", {})
    mutated = {}
    for key, (lo, hi) in ENV_MUTATION_RANGES.items():
        if key not in env or rng.random() > 0.65:
            continue
        old = float(env[key])
        new = mutate_float(rng, old, lo, hi)
        env[key] = format_float(new)
        mutated[key] = env[key]

    for option, (lo, hi) in ARG_MUTATION_RANGES.items():
        force_noise = option == "--policy-noise-std" and "--policy-noise-std" not in args
        if not force_noise and rng.random() > 0.70:
            continue
        old = float(get_arg(args, option, str((lo + hi) / 2.0)))
        if option == "--policy-noise-std":
            new = rng.uniform(max(lo, 0.00002), min(hi, 0.0007))
        else:
            new = mutate_float(rng, old, lo, hi, sigma=0.18)
        args = set_arg(args, option, format_float(new))
        mutated[option] = format_float(new)

    profile["args"] = args
    profile["base_name"] = base_profile["name"]
    profile["name"] = f"gen{generation:03d}_{base_profile['name']}"
    profile["parent_model"] = parent_model
    profile["parent_vecnorm"] = parent_vecnorm
    profile["mutations"] = mutated
    return profile


def score_metrics(metrics):
    completed = metrics.get("completions", 0.0)
    landmarks = metrics.get("best_landmarks", metrics.get("landmarks", 0.0))
    route = metrics.get("best_route", metrics.get("route", 0.0))
    height = metrics.get("best_height", metrics.get("height", -10.0))
    progress = metrics.get("best_progress", metrics.get("progress", -100.0))
    reward = metrics.get("reward", 0.0)
    recent_route = metrics.get("route", 0.0)
    recent_landmarks = metrics.get("landmarks", 0.0)
    return (
        completed * 1_000_000.0
        + landmarks * 10_000.0
        + route * 1_000.0
        + height * 10.0
        + progress
        + reward * 0.01
        + recent_landmarks * 200.0
        + recent_route * 50.0
    )


def checkpoint_pair_for_trial(ckpt_dir):
    best_model = ckpt_dir / "goi_ppo_best_episode.zip"
    best_vecnorm = ckpt_dir / "goi_ppo_best_episode_vecnormalize.pkl"
    if best_model.exists() and best_vecnorm.exists():
        return best_model, best_vecnorm, "best_episode"

    pairs = []
    for model in ckpt_dir.glob("goi_ppo_*_steps.zip"):
        match = re.search(r"goi_ppo_([0-9]+)_steps\.zip$", model.name)
        if not match:
            continue
        steps = int(match.group(1))
        vecnorm = ckpt_dir / f"goi_ppo_vecnormalize_{steps}_steps.pkl"
        if vecnorm.exists():
            pairs.append((steps, model, vecnorm))
    if not pairs:
        return None, None, "none"
    steps, model, vecnorm = max(pairs, key=lambda item: item[0])
    return model, vecnorm, f"{steps}_steps"


def trim_hall_of_fame(keep):
    entries = sorted(
        HALL_OF_FAME_DIR.glob("gen_*"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for stale in entries[keep:]:
        if stale.is_dir():
            shutil.rmtree(stale, ignore_errors=True)


def update_survivor(state, state_path, profile, trial_id, ckpt_dir, metrics, elite_keep):
    model, vecnorm, source = checkpoint_pair_for_trial(ckpt_dir)
    score = score_metrics(metrics)
    generation = int(state.get("generation", 0)) + 1
    entry = {
        "time": dt.datetime.now().isoformat(timespec="seconds"),
        "generation": generation,
        "trial": trial_id,
        "profile": profile.get("name"),
        "base_profile": profile.get("base_name", profile.get("name")),
        "score": score,
        "source": source,
        "metrics": {k: v for k, v in metrics.items() if k != "errors"},
        "mutations": profile.get("mutations", {}),
        "parent_model": profile.get("parent_model"),
    }
    state.setdefault("lineage", []).append(entry)
    state["lineage"] = state["lineage"][-200:]
    state["generation"] = generation

    if model is None or vecnorm is None:
        log_line(f"generation trial={trial_id} had no checkpoint pair; survivor unchanged score={score:.3f}")
        save_evolution_state(state, state_path)
        return False

    if score <= float(state.get("best_score", -1e18)):
        log_line(
            f"generation trial={trial_id} score={score:.3f} did not beat "
            f"survivor={float(state.get('best_score', -1e18)):.3f}; survivor unchanged"
        )
        save_evolution_state(state, state_path)
        return False

    archive_dir = HALL_OF_FAME_DIR / f"gen_{generation:04d}_{profile.get('base_name', profile.get('name'))}"
    archive_dir.mkdir(parents=True, exist_ok=True)
    archive_model = archive_dir / "model.zip"
    archive_vecnorm = archive_dir / "vecnormalize.pkl"
    archive_meta = archive_dir / "metadata.json"
    shutil.copy2(model, archive_model)
    shutil.copy2(vecnorm, archive_vecnorm)
    shutil.copy2(model, SURVIVOR_MODEL)
    shutil.copy2(vecnorm, SURVIVOR_VECNORM)

    state["best_score"] = score
    state["survivor_model"] = str(SURVIVOR_MODEL)
    state["survivor_vecnorm"] = str(SURVIVOR_VECNORM)
    state["best_archive"] = str(archive_dir)
    state["best_metrics"] = entry["metrics"]
    with archive_meta.open("w") as f:
        json.dump(entry, f, indent=2, sort_keys=True)
    trim_hall_of_fame(elite_keep)
    save_evolution_state(state, state_path)
    log_line(
        f"new survivor generation={generation} score={score:.3f} "
        f"route={metrics.get('best_route', 0):.3g} landmarks={metrics.get('best_landmarks', 0):.3g} "
        f"source={source} archive={archive_dir}"
    )
    return True


def profile_env(profile):
    env = os.environ.copy()
    env.update(profile["env"])
    return env


def start_training(profile, ports, trial_id, args):
    run_id = f"{trial_id}_{profile['name']}_{stamp()}"
    train_log = ROOT / "run_logs" / f"overnight_train_{run_id}.log"
    ckpt_dir = ROOT / "checkpoints_overnight" / run_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(PYTHON), "-u", "train.py",
        "--ports", ",".join(str(p) for p in ports),
        "--log-name", f"overnight_{run_id}",
        "--checkpoint-dir", str(ckpt_dir) + "/",
        "--checkpoint-freq", str(args.checkpoint_freq),
        "--output-model", f"goi_overnight_{run_id}_final",
        "--output-vecnorm", f"goi_overnight_{run_id}_vecnorm.pkl",
        *profile.get("args", []),
    ]
    log_line(f"starting trial={trial_id} profile={profile['name']} log={train_log}")
    log_line(f"profile env={profile['env']} args={profile.get('args', [])}")
    return run(cmd, train_log, env=profile_env(profile)), train_log, ckpt_dir


def trial_is_bad(metrics, args):
    steps = metrics.get("steps", 0)
    if steps < args.min_steps:
        return False
    best_landmarks = metrics.get("best_landmarks", 0)
    best_route = metrics.get("best_route", 0)
    return (
        best_landmarks < args.landmark_threshold
        and best_route < args.route_threshold
    )


def trial_is_promising(metrics, args):
    return (
        metrics.get("best_landmarks", 0) >= args.landmark_threshold
        or metrics.get("best_route", 0) >= args.route_threshold
    )


def trial_collapsed(metrics, args):
    if not trial_is_promising(metrics, args):
        return False
    return (
        metrics.get("route", 0) < 0.5
        and metrics.get("landmarks", 0) < 1.0
    )


def main():
    args = parse_args()
    ports = PORTS[:args.processes]
    check_s = max(args.check_min * 60.0, 30.0)
    trial_s = max(args.trial_min * 60.0, check_s)
    good_trial_s = max(args.good_trial_min * 60.0, trial_s)
    evolution_enabled = not args.no_evolution
    evolution_state_path = Path(args.evolution_state)
    evolution_state = load_evolution_state(evolution_state_path) if evolution_enabled else None
    trial = 0
    profile_idx = 0
    relaunch_failures = 0

    log_line(
        f"overnight loop starting processes={args.processes} ports={ports} "
        f"check={args.check_min:g}m trial={args.trial_min:g}m"
    )
    if evolution_enabled:
        log_line(
            "evolution enabled "
            f"generation={int(evolution_state.get('generation', 0))} "
            f"best_score={float(evolution_state.get('best_score', 0.0)):.3f} "
            f"survivor={evolution_state.get('survivor_model')}"
        )

    while True:
        base_profile = PROFILES[profile_idx % len(PROFILES)]
        profile = make_offspring_profile(
            base_profile,
            evolution_state,
            trial,
            profile_idx,
            evolution_enabled,
        )
        trial_id = f"{trial:03d}"
        train_proc = None
        train_log = None
        ckpt_dir = None
        final_metrics = {}
        trial_started = False
        try:
            kill_port_processes(ports)
            launch_games(args.processes, trial_id)
            relaunch_failures = 0
            train_proc, train_log, ckpt_dir = start_training(profile, ports, trial_id, args)
            trial_started = True
            start = time.time()
            best_height_seen = -999.0
            best_landmarks_seen = 0.0
            last_steps_seen = None
            last_metric_update = time.time()
            first_check = True

            while True:
                sleep_s = min(check_s, 60.0) if first_check else check_s
                first_check = False
                time.sleep(sleep_s)
                elapsed = time.time() - start
                metrics = parse_metrics(train_log)
                final_metrics = metrics
                sock = sockets_ok(ports)
                alive = train_proc.poll() is None
                best_height_seen = max(best_height_seen, metrics.get("best_height", -999.0))
                best_landmarks_seen = max(best_landmarks_seen, metrics.get("best_landmarks", 0.0))
                if "steps" in metrics and metrics["steps"] != last_steps_seen:
                    last_steps_seen = metrics["steps"]
                    last_metric_update = time.time()
                log_line(
                    f"trial={trial_id} profile={profile['name']} alive={int(alive)} "
                    f"sockets={sock} {metric_str(metrics)} errors={len(metrics.get('errors', []))}"
                )

                if not alive:
                    log_line("trainer exited; rotating profile after relaunch")
                    break
                if elapsed >= args.no_metric_min * 60.0 and "steps" not in metrics:
                    log_line("no rollout metrics within timeout; rotating profile after relaunch")
                    break
                if (
                    "steps" in metrics
                    and elapsed >= args.stale_metric_min * 60.0
                    and time.time() - last_metric_update >= args.stale_metric_min * 60.0
                ):
                    log_line(
                        "rollout metrics stale: "
                        f"last_steps={last_steps_seen:.0f}, "
                        f"stale_for={(time.time() - last_metric_update) / 60.0:.1f}m; rotating profile"
                    )
                    break
                if metrics.get("errors"):
                    log_line(f"errors detected {metrics['errors'][:3]}; rotating profile after relaunch")
                    break
                if not all(sock.values()):
                    log_line("one or more sockets disconnected; rotating profile after relaunch")
                    break

                if elapsed >= trial_s and trial_is_bad(metrics, args):
                    log_line(
                        "trial underperformed: "
                        f"best_height={best_height_seen:.3g}, "
                        f"best_route={metrics.get('best_route', 0):.3g}, "
                        f"best_landmarks={best_landmarks_seen:.3g}; rotating profile"
                    )
                    break

                if elapsed >= trial_s and trial_collapsed(metrics, args):
                    log_line(
                        "trial collapsed after early route progress: "
                        f"recent_route={metrics.get('route', 0):.3g}, "
                        f"best_route={metrics.get('best_route', 0):.3g}, "
                        f"recent_landmarks={metrics.get('landmarks', 0):.3g}, "
                        f"best_landmarks={metrics.get('best_landmarks', 0):.3g}; rotating profile"
                    )
                    break

                if elapsed >= good_trial_s and trial_is_promising(metrics, args):
                    log_line("promising trial reached long window; checkpointing by rotating to next profile")
                    break

        except Exception as exc:
            relaunch_failures += 1
            log_line(f"trial setup/monitor failure: {exc!r}")
            if relaunch_failures >= args.max_relaunch_failures:
                sleep_s = 15 * 60
                log_line(f"too many launch failures; cooling down for {sleep_s}s")
                time.sleep(sleep_s)
                relaunch_failures = 0
        finally:
            stop_process(train_proc)
            if trial_started:
                if evolution_enabled and ckpt_dir is not None:
                    promoted = update_survivor(
                        evolution_state,
                        evolution_state_path,
                        profile,
                        trial_id,
                        ckpt_dir,
                        final_metrics,
                        args.elite_keep,
                    )
                    if promoted:
                        evolution_state = load_evolution_state(evolution_state_path)
                profile_idx += 1
                trial += 1


if __name__ == "__main__":
    main()

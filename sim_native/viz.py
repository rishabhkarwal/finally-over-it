"""
single-screen viewer overlaying all agents of a native pool

terrain is drawn once and the camera follows the agents, zooming to keep the leader in frame
it runs its own pool and optional policy in a separate process, importing goi_native_viz.so so it never touches the training run's .so

usage:
    python sim_native/viz.py                       # random actions, 32 agents
    python sim_native/viz.py --model checkpoints_native/goi_ppo_9300000_steps.zip --vecnorm checkpoints_native/goi_ppo_vecnormalize_9300000_steps.pkl --n 48
"""
import argparse
import importlib.util
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

SPEC = os.path.join(HERE, "world_spec.json")
CANON_ANGLE_DEG = -1109.8397
CANON_EXT = -0.7706918


def _load_viz_module():
    """import the viewer's own .so under a private name, never the module training has mapped"""
    # the .so's init symbol is PyInit_goi_native, so import it under that name; only the filename differs, and this is a separate process
    so = os.path.join(HERE, "goi_native_viz.so")
    spec = importlib.util.spec_from_file_location("goi_native", so)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_terrain(spec_path):
    """world polylines for every static terrain fixture"""
    s = json.load(open(spec_path))
    polys = []
    for bd in s["bodies"]:
        bx, by = bd["position"]
        a = bd["angle"]
        ca, sa = math.cos(a), math.sin(a)
        for fx in bd.get("fixtures") or []:
            if fx.get("isSensor"):
                continue
            verts = fx.get("vertices")
            if not verts or len(verts) < 2:
                continue  # skip circles (shape_type 0): tiny props
            world = []
            for vx, vy in verts:
                world.append((bx + vx * ca - vy * sa, by + vx * sa + vy * ca))
            polys.append((world, bool(fx.get("is_loop", False))))
    return polys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--model", default=None, help="PPO .zip checkpoint (optional)")
    ap.add_argument("--vecnorm", default=None, help="VecNormalize .pkl (optional)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=800)
    ap.add_argument("--explore", type=float, default=0.35,
                    help="Per-agent action-noise std so the swarm fans out into "
                         "visibly distinct climbs (0 = all agents identical).")
    args = ap.parse_args()

    from pyray import (init_window, close_window, window_should_close,
                       begin_drawing, end_drawing, clear_background, draw_line,
                       draw_circle, draw_text, draw_rectangle, Color)

    gnv = _load_viz_module()
    pool = gnv.WorldPool(SPEC, args.n, -1)

    # place all at the start and settle, as the vec env does
    from native_vec_env import START_PX, START_PY
    px = np.full(args.n, START_PX, np.float32)
    py = np.full(args.n, START_PY, np.float32)
    pool.reset_place(px, py)
    z = np.zeros((args.n, 2), np.float32)
    for _ in range(30):
        pool.step(z)
    pool.calibrate(CANON_ANGLE_DEG, CANON_EXT)

    # optional policy: the viewer drives its own pool and only needs actions
    policy = None
    vecnorm = None
    if args.model:
        from stable_baselines3 import PPO
        policy = PPO.load(args.model, device="cpu")
        if args.vecnorm and os.path.exists(args.vecnorm):
            from stable_baselines3.common.vec_env import VecNormalize
            import pickle
            with open(args.vecnorm, "rb") as f:
                vecnorm = pickle.load(f)
        print(f"[viz] loaded policy {args.model}")

    terrain = load_terrain(SPEC)
    # flatten all segments into endpoint arrays so numpy transforms 4400+ of them per frame; a Python loop dragged fps down
    seg_a, seg_b = [], []
    for verts, is_loop in terrain:
        m = len(verts) if is_loop else len(verts) - 1
        for i in range(m):
            seg_a.append(verts[i]); seg_b.append(verts[(i + 1) % len(verts)])
    seg_a = np.asarray(seg_a, np.float64); seg_b = np.asarray(seg_b, np.float64)
    print(f"[viz] {len(terrain)} terrain polylines ({len(seg_a)} segments), {args.n} agents")

    init_window(args.width, args.height, b"GOI native pool - layered")

    # eased camera state in world units: centre and pixels per unit
    cx, cy = START_PX, START_PY
    scale = 12.0
    BG = Color(18, 20, 28, 255)
    TERR = Color(70, 78, 96, 255)
    POT = Color(80, 170, 255, 200)
    TIP = Color(240, 180, 60, 220)
    LEADER = Color(120, 255, 140, 255)

    def w2s(wx, wy):
        return (int(args.width / 2 + (wx - cx) * scale),
                int(args.height / 2 - (wy - cy) * scale))

    rng = np.random.default_rng(0)
    smooth = np.zeros((args.n, 2), np.float32)
    frame = 0
    while not window_should_close():
        # actions
        if policy is not None:
            obs = _assemble_obs(pool, vecnorm)
            act, _ = policy.predict(obs, deterministic=True)
            # every agent sees the same obs at spawn, so a deterministic policy moves them as one; add per-agent noise so they fan out
            act = act + rng.normal(0.0, args.explore, act.shape).astype(np.float32)
            act = np.clip(act, -1.0, 1.0)
        else:
            act = np.random.uniform(-1, 1, (args.n, 2)).astype(np.float32)
        smooth = 0.5 * act + 0.5 * smooth
        mouse = (smooth * 30.0).astype(np.float32)
        for _ in range(3):  # ACTION_REPEAT
            pool.step(mouse)

        rs = pool.render_state().reshape(args.n, 5)  # pot_x,pot_y,ang,tip_x,tip_y
        # centre on the pots' mean and zoom to keep the leader in frame
        com_x = float(np.mean(rs[:, 0]))
        com_y = float(np.mean(rs[:, 1]))
        leader_i = int(np.argmax(rs[:, 1]))
        # fit the vertical spread from leader to lowest agent, with margin
        spread_y = float(np.max(rs[:, 1]) - np.min(rs[:, 1])) + 8.0
        spread_x = float(np.max(rs[:, 0]) - np.min(rs[:, 0])) + 8.0
        want_scale = min(args.height / (spread_y * 1.6 + 1e-3),
                         args.width / (spread_x * 1.6 + 1e-3))
        want_scale = float(np.clip(want_scale, 3.0, 40.0))
        cx += (com_x - cx) * 0.08
        cy += (com_y - cy) * 0.08
        scale += (want_scale - scale) * 0.05

        begin_drawing()
        clear_background(BG)
        # transform every segment endpoint in one numpy call and loop only over draw_line; per-segment w2s tuples were what cost the fps at 4400 segments
        hw, hh = args.width / 2, args.height / 2
        ax = (hw + (seg_a[:, 0] - cx) * scale).astype(np.int32)
        ay = (hh - (seg_a[:, 1] - cy) * scale).astype(np.int32)
        bx = (hw + (seg_b[:, 0] - cx) * scale).astype(np.int32)
        by = (hh - (seg_b[:, 1] - cy) * scale).astype(np.int32)
        # cull segments fully off screen
        on = ~(((ax < -50) & (bx < -50)) | ((ax > args.width + 50) & (bx > args.width + 50)) |
               ((ay < -50) & (by < -50)) | ((ay > args.height + 50) & (by > args.height + 50)))
        axi, ayi, bxi, byi = ax[on], ay[on], bx[on], by[on]
        for j in range(len(axi)):
            draw_line(int(axi[j]), int(ayi[j]), int(bxi[j]), int(byi[j]), TERR)
        for i in range(args.n):
            potx, poty = w2s(rs[i, 0], rs[i, 1])
            tipx, tipy = w2s(rs[i, 3], rs[i, 4])
            col = LEADER if i == leader_i else POT
            draw_line(potx, poty, tipx, tipy, TIP)  # hammer pole
            draw_circle(potx, poty, 5.0 if i == leader_i else 3.0, col)
        draw_rectangle(0, 0, 300, 74, Color(0, 0, 0, 140))
        draw_text(f"agents: {args.n}".encode(), 12, 10, 18, Color(220, 220, 220, 255))
        draw_text(f"leader py: {rs[leader_i,1]:.1f}".encode(), 12, 32, 18, LEADER)
        draw_text(f"zoom: {scale:.1f}px/u".encode(), 12, 54, 16, Color(160, 160, 160, 255))
        end_drawing()
        frame += 1

    close_window()


def _assemble_obs(pool, vecnorm, n_stack=4):
    """policy input per agent: the 89-dim obs, VecNormalised, then frame-stacked as in train.py (VecFrameStack outside VecNormalize, so n_stack*89 = 356); keeps a per-agent history between calls and stitches the goal as NativeVecEnv does"""
    from native_vec_env import _raw_from_obs
    import environment as E
    po = pool.observe()
    n = po.shape[0]
    if not hasattr(_assemble_obs, "_env"):
        _assemble_obs._env = E.GettingOverItEnv(backend=type("B", (), {})())
    env = _assemble_obs._env
    dim = env.observation_space.shape[0]  # 89
    cur = np.empty((n, dim), np.float32)
    for i in range(n):
        raw = _raw_from_obs(po[i]); raw["game_time"] = 0.0
        cur[i] = env._obs(raw)
    if vecnorm is not None:
        cur = vecnorm.normalize_obs(cur).astype(np.float32)
    # SB3 VecFrameStack appends the newest frame on the right, so keep that order; the first call fills the history with the first frame
    hist = getattr(_assemble_obs, "_hist", None)
    if hist is None or hist.shape[0] != n:
        hist = np.repeat(cur[:, None, :], n_stack, axis=1)  # (n, n_stack, dim)
    else:
        hist = np.concatenate([hist[:, 1:, :], cur[:, None, :]], axis=1)
    _assemble_obs._hist = hist
    return hist.reshape(n, n_stack * dim)


if __name__ == "__main__":
    main()

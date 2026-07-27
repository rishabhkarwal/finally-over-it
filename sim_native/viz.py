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
    ap.add_argument("--n", type=int, default=96,
                    help="agents to display (viewer-only; NOT a training/algo "
                         "limit — bounded only by render fps + legibility)")
    ap.add_argument("--model", default=None, help="PPO .zip checkpoint (optional)")
    ap.add_argument("--vecnorm", default=None, help="VecNormalize .pkl (optional)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=800)
    ap.add_argument("--explore", type=float, default=0.35,
                    help="Per-agent action-noise std so the swarm fans out into "
                         "visibly distinct climbs (0 = all agents identical).")
    ap.add_argument("--speed", type=float, default=1.0,
                    help="Physics speed multiplier (like the TAS tool's timeScale): "
                         "0.25 = quarter-speed slow-mo, 1 = normal, 4 = fast. "
                         "Press [ and ] in the window to slow/speed live.")
    args = ap.parse_args()

    from pyray import (init_window, close_window, window_should_close,
                       begin_drawing, end_drawing, clear_background, draw_line,
                       draw_line_ex, draw_circle, draw_circle_lines, draw_text,
                       draw_rectangle, draw_poly, draw_line_strip,
                       draw_triangle_fan, Color, Vector2)
    import goi_art as ART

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

    # lead by arc fraction along the reward's reference path, not by py, since the route goes sideways and back
    from reference_path import load_reference_path
    try:
        REF = load_reference_path()
    except Exception as e:
        print(f"[viz] reference path unavailable ({e}); leader = height")
        REF = None

    def route_frac(px, py):
        return REF.arc_fraction(px, py) if REF is not None else py

    terrain = load_terrain(SPEC)
    # flatten all segments into endpoint arrays so numpy transforms 4400+ of them per frame; a Python loop dragged fps down
    seg_a, seg_b = [], []
    for verts, is_loop in terrain:
        m = len(verts) if is_loop else len(verts) - 1
        for i in range(m):
            seg_a.append(verts[i]); seg_b.append(verts[(i + 1) % len(verts)])
    seg_a = np.asarray(seg_a, np.float64); seg_b = np.asarray(seg_b, np.float64)
    print(f"[viz] {len(terrain)} terrain polylines ({len(seg_a)} segments), {args.n} agents")

    # rich terminal status panel
    from rich.console import Console
    from rich.live import Live
    from rich.table import Table
    from rich.panel import Panel
    from rich.text import Text
    console = Console()

    def status_panel(n, leader_py, spread_y, grounded, sc, fps, mode, respawns=0,
                     lfrac=0.0):
        t = Table.grid(padding=(0, 2))
        t.add_column(justify="right", style="dim")
        t.add_column(style="bold")
        t.add_row("agents", str(n))
        t.add_row("mode", mode)
        t.add_row("leader route", f"[green]{lfrac * 100:.1f}%[/] of run")
        t.add_row("leader height", f"{leader_py - START_PY:+.1f} u")
        t.add_row("vertical spread", f"{spread_y:.1f} u")
        t.add_row("grounded", f"{grounded}/{n}")
        t.add_row("respawns", str(respawns))
        t.add_row("zoom", f"{sc:.1f} px/u")
        t.add_row("fps", f"{fps:.0f}")
        return Panel(t, title="[bold cyan]GOI native pool[/]",
                     subtitle="close the raylib window to quit",
                     border_style="cyan")

    mode = "trained policy" if policy is not None else "random actions"
    import time as _time
    _t0 = _time.time()
    _fps = 0.0

    init_window(args.width, args.height, b"GOI native pool - layered")

    # eased camera state in world units: centre and pixels per unit
    cx, cy = START_PX, START_PY
    scale = 12.0
    # line-art palette: near-black canvas, thin grey strokes and one warm accent for the leader
    BG = Color(12, 13, 17, 255)
    # terrain gets a clear light stroke, as the most legible thing on screen
    TERR = Color(150, 160, 180, 255)
    # the swarm: soft blue, low alpha, outlines only
    SWARM = Color(120, 150, 210, 70)
    SWARM_SHAFT = Color(150, 170, 210, 55)
    # leader: warm yellow accent
    LEADER = Color(255, 209, 102, 255)
    LEADER_SHAFT = Color(230, 190, 120, 235)
    # fills for the leader's pot and hammer, from the game art
    POT_FILL = Color(196, 158, 60, 235)  # gold cauldron
    POT_EDGE = Color(240, 210, 120, 255)
    WOOD = Color(214, 150, 70, 245)         # orange wooden shaft
    GRIP = Color(206, 200, 150, 245)  # lighter grip
    STEEL = Color(200, 202, 205, 245)       # steel head
    STEEL_EDGE = Color(150, 152, 158, 255)

    # build local silhouettes once, preferring the traced hammer in hammer_outline.json over the parametric one
    POT_LOCAL = ART.pot_outline()
    _traced = ART.hammer_traced_outline()
    if _traced is not None:
        HAM_OUTLINE, HAM_SPLIT = _traced
        print(f"[viz] using traced hammer ({len(HAM_OUTLINE)} pts, "
              f"head_split={HAM_SPLIT:.2f})")
    else:
        HAM_OUTLINE, HAM_SPLIT = None, None
        HAM_SHAFT = ART.hammer_shaft_quad()
        HAM_GRIP = ART.hammer_grip_quad()
        HAM_HEAD = ART.hammer_head_outline()
        HAM_EYE = ART.hammer_eye()

    def w2s(wx, wy):
        return (int(args.width / 2 + (wx - cx) * scale),
                int(args.height / 2 - (wy - cy) * scale))

    rng = np.random.default_rng(0)
    smooth = np.zeros((args.n, 2), np.float32)
    frame = 0
    # physics speed: 1 runs ACTION_REPEAT (3) steps a frame; a fractional accumulator allows slow motion below 1
    speed = max(0.05, float(args.speed))
    step_budget = 0.0
    from pyray import is_key_pressed, KeyboardKey
    # respawn fallen or stalled agents like the vec env: fell is py < spawn - 3, stalled is ~500 steps with no new max height
    FALL_MARGIN = 3.0
    STALL_STEPS = 500
    max_h = np.full(args.n, START_PY, np.float64)  # best py this episode
    stall = np.zeros(args.n, np.int32)  # physics steps without progress
    respawned_total = 0
    # low-pass the camera targets before easing toward them, since respawns make the raw median jump; one filter alone still jerked
    tgt_x, tgt_y, tgt_scale = START_PX, START_PY, scale
    _cam_init = False
    live = Live(status_panel(args.n, START_PY, 0.0, 0, scale, 0.0, mode),
                console=console, refresh_per_second=8, transient=False)
    live.start()
    while not window_should_close():
        # live speed: [ halves, ] doubles, \ resets to 1
        if is_key_pressed(KeyboardKey.KEY_LEFT_BRACKET):
            speed = max(0.05, speed * 0.5)
        if is_key_pressed(KeyboardKey.KEY_RIGHT_BRACKET):
            speed = min(16.0, speed * 2.0)
        if is_key_pressed(KeyboardKey.KEY_BACKSLASH):
            speed = 1.0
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
        # fractional steps: speed 1 gives 3 a frame, 0.25 one every ~1.3 frames, 4 gives 12
        step_budget += speed * 3.0
        nsteps = int(step_budget)
        step_budget -= nsteps
        for _ in range(nsteps):
            pool.step(mouse)

        # cols: 0 potx 1 poty 2 potang 3 tipx 4 tipy 5 handx 6 handy
        #       7 midx 8 midy 9 midang 10 grounded
        rs = pool.render_state().reshape(args.n, 11)

        # respawn agents that fell or stalled
        cur_h = rs[:, 1].astype(np.float64)
        gained = cur_h > max_h + 1e-3
        max_h = np.where(gained, cur_h, max_h)
        stall = np.where(gained, 0, stall + 3)  # ACTION_REPEAT physics steps
        fell = cur_h < (START_PY - FALL_MARGIN)
        stalled = stall >= STALL_STEPS
        dead = np.nonzero(fell | stalled)[0]
        for i in dead:
            pool.reset_place_one(int(i), float(START_PX), float(START_PY))
            max_h[i] = START_PY
            stall[i] = 0
            smooth[i] = 0.0
            respawned_total += 1
        if len(dead):
            rs = pool.render_state().reshape(args.n, 11)  # refresh after respawn

        # leader is the agent furthest along the route (arc fraction of the mainmap52 reference), as the reward measures it, not the highest; it only changes when another agent leads by a clear margin, so the highlight does not flicker, and resets when the leader respawns
        fracs = np.array([route_frac(float(rs[k, 0]), float(rs[k, 1]))
                          for k in range(args.n)])
        top_i = int(np.argmax(fracs))
        if not hasattr(main, "_leader"):
            main._leader = top_i
        cur = main._leader
        # route fraction spans [0, 1], so 0.01 is about 1% of the whole run
        LEAD_MARGIN = 0.01 if REF is not None else 1.5
        if cur in dead or fracs[top_i] > fracs[cur] + LEAD_MARGIN:
            main._leader = top_i
        leader_i = main._leader
        leader_frac = float(fracs[leader_i])
        # frame on the median and the 10-90 percentile band, so a fallen or respawned agent cannot drag the centre or blow up the zoom
        xs, ys = rs[:, 0], rs[:, 1]
        com_x = float(np.median(xs))
        com_y = float(np.median(ys))
        px10, px90 = np.percentile(xs, [10, 90])
        py10, py90 = np.percentile(ys, [10, 90])
        spread_x = float(px90 - px10) + 10.0
        spread_y = float(py90 - py10) + 10.0
        want_scale = min(args.height / (spread_y * 1.7 + 1e-3),
                         args.width / (spread_x * 1.7 + 1e-3))
        want_scale = float(np.clip(want_scale, 3.0, 30.0))

        # frame-rate-independent smoothing, so the glide feels the same at any fps; clamp dt so the first frame does not jump
        cam_now = _time.time()
        cam_dt = min(0.1, max(1e-3, cam_now - getattr(main, "_cam_t", cam_now)))
        main._cam_t = cam_now
        if not _cam_init:
            cx, cy, scale = com_x, com_y, want_scale
            tgt_x, tgt_y, tgt_scale = com_x, com_y, want_scale
            _cam_init = True

        # low-pass the target first (time constant about 0.5 s) to drop jitter from respawns and leader changes
        aT = 1.0 - math.exp(-cam_dt / 0.5)
        tgt_x += (com_x - tgt_x) * aT
        tgt_y += (com_y - tgt_y) * aT
        tgt_scale = math.exp(math.log(tgt_scale) +
                             (math.log(want_scale) - math.log(tgt_scale)) * aT)
        # then ease the camera towards it; zoom is slower (about 1.2 s) than pan (about 0.7 s) because zoom jitter reads worst
        aP = 1.0 - math.exp(-cam_dt / 0.7)
        aZ = 1.0 - math.exp(-cam_dt / 1.2)
        cx += (tgt_x - cx) * aP
        cy += (tgt_y - cy) * aP
        scale = math.exp(math.log(scale) +
                         (math.log(tgt_scale) - math.log(scale)) * aZ)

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
        # draw the real pot and hammer silhouettes from goi_art on each agent's bodies: thin outlines for the swarm, a filled and coloured figure for the leader on top
        thin = max(1.0, 0.05 * scale)
        bold = max(1.5, 0.09 * scale)
        pot_r = 0.62 * scale  # world pot radius to screen px

        def _screen(poly_world):
            """world [K, 2] to a list of screen-space Vector2"""
            sx = (hw + (poly_world[:, 0] - cx) * scale)
            sy = (hh - (poly_world[:, 1] - cy) * scale)
            return [Vector2(float(x), float(y)) for x, y in zip(sx, sy)]

        def _strip(vs, col):
            draw_line_strip(vs + [vs[0]], len(vs) + 1, col)

        def draw_agent(i, filled):
            potx, poty = float(rs[i, 0]), float(rs[i, 1])
            ang = float(rs[i, 2])
            hx, hy = float(rs[i, 5]), float(rs[i, 6])   # handle
            tx, ty = float(rs[i, 3]), float(rs[i, 4])   # tip

            pot_w = ART.place_pot(POT_LOCAL, potx, poty, ang, 0.62)
            pv = _screen(pot_w)

            if HAM_OUTLINE is not None:
                ham_w = ART.place_hammer(HAM_OUTLINE, hx, hy, tx, ty)
                hv = _screen(ham_w)
                if filled:
                    # fill the whole hammer as wood and the tip fraction (x >= split) as steel, then draw the exact outline on top; the head loop is the outline points past the split, in order
                    draw_triangle_fan(hv, len(hv), WOOD)
                    head_idx = np.nonzero(HAM_OUTLINE[:, 0] >= HAM_SPLIT)[0]
                    if len(head_idx) >= 3:
                        steel_w = ART.place_hammer(HAM_OUTLINE[head_idx.min():
                                                               head_idx.max() + 1],
                                                   hx, hy, tx, ty)
                        if len(steel_w) >= 3:
                            draw_triangle_fan(_screen(steel_w), len(steel_w), STEEL)
                    _strip(hv, STEEL_EDGE)
                    draw_triangle_fan(pv, len(pv), POT_FILL)
                    _strip(pv, POT_EDGE)
                else:
                    _strip(hv, SWARM_SHAFT)
                    _strip(pv, SWARM)
                return

            # fallback when the silhouettes are missing
            sv = _screen(ART.place_hammer(HAM_SHAFT, hx, hy, tx, ty))
            gv = _screen(ART.place_hammer(HAM_GRIP, hx, hy, tx, ty))
            hv = _screen(ART.place_hammer(HAM_HEAD, hx, hy, tx, ty))
            if filled:
                draw_triangle_fan(sv, len(sv), WOOD)
                draw_triangle_fan(gv, len(gv), GRIP)
                draw_triangle_fan(hv, len(hv), STEEL)
                _strip(hv, STEEL_EDGE)
                draw_triangle_fan(pv, len(pv), POT_FILL)
                _strip(pv, POT_EDGE)
            else:
                _strip(sv, SWARM_SHAFT); _strip(hv, SWARM_SHAFT); _strip(pv, SWARM)

        for i in range(args.n):
            if i == leader_i:
                continue
            draw_agent(i, filled=False)
        draw_agent(leader_i, filled=True)
        # minimal on-window HUD, since the terminal panel carries the detail
        draw_rectangle(0, 0, 300, 52, Color(0, 0, 0, 140))
        draw_text(f"agents: {args.n}".encode(), 12, 10, 18, Color(220, 220, 220, 255))
        _lt = (f"leader route {leader_frac*100:.1f}%" if REF is not None
               else f"leader +{rs[leader_i,1]-START_PY:.1f}u")
        draw_text(_lt.encode(), 12, 30, 18, LEADER)
        draw_text(f"speed x{speed:.2f}  ([ ] to change)".encode(), 310, 10, 16,
                  Color(160, 160, 160, 255))
        end_drawing()
        frame += 1

        # refresh_per_second throttles the terminal panel
        now = _time.time()
        dt = now - _t0
        if dt > 0:
            _fps = 0.9 * _fps + 0.1 * (1.0 / dt) if _fps else 1.0 / dt
        _t0 = now
        grounded = int(np.sum(rs[:, 10] > 0.5))
        live.update(status_panel(args.n, float(rs[leader_i, 1]), spread_y - 10.0,
                                 grounded, scale, _fps, mode, respawned_total,
                                 leader_frac))

    live.stop()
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

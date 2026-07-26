#!/usr/bin/env python3
"""
watch a real .rec climb against the sim's physics

a .rec log is state-only with no inputs, so it can't drive the controller; instead:
  red ghost  the real climb, pot puppeted to each logged frame
  blue live  a sim rig teleported to the ghost's (px, py) each frame and left to settle
where blue slides below red, the state needs a braced hammer that a px/py-only reset can't seed

    python -m sim.play_rec
    python -m sim.play_rec --log tas/demos_raw/mainmap52.log --speed 4 --settle 8

controls: Space pause, [ and ] scrub, R restart, Esc quit
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np
import pygame
from Box2D import b2PolygonShape, b2CircleShape, b2ChainShape, b2LoopShape

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim.backend import SimBackend  # noqa: E402

W, H = 1000, 900
BG = (18, 18, 22)
TERRAIN = (120, 120, 128)
GHOST = (232, 72, 72)  # real game
LIVE = (70, 150, 230)       # sim physics


def _load(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))

    def col(k):
        out = np.full(len(rows), np.nan)
        for i, r in enumerate(rows):
            try:
                out[i] = float(r[k])
            except (ValueError, KeyError, TypeError):
                pass
        return out

    keys = ("px", "py", "hammer_angle", "hammer_ext", "tip_x", "tip_y",
            "pot_grounded", "hammer_touching")
    d = {k: col(k) for k in keys}
    # first real frame, past the teleport jump, as in rec_to_demos
    px, py = d["px"], d["py"]
    step = np.hypot(np.diff(px), np.diff(py))
    big = np.where(step > 30)[0]
    start = int(step.argmax()) + 1 if len(big) else 0
    return {k: v[start:] for k, v in d.items()}


def _terrain_segments(world):
    segs = []
    for b in world.b2world.bodies:
        for f in b.fixtures:
            s = f.shape
            if isinstance(s, (b2ChainShape, b2LoopShape)):
                pts = [tuple(b.transform * v) for v in s.vertices]
                loop = pts + [pts[0]]
                for i in range(len(loop) - 1):
                    segs.append((loop[i], loop[i + 1]))
            elif isinstance(s, b2PolygonShape):
                # dynamic rig polygons are drawn separately
                if b.type == 0:  # static
                    pts = [tuple(b.transform * v) for v in s.vertices]
                    loop = pts + [pts[0]]
                    for i in range(len(loop) - 1):
                        segs.append((loop[i], loop[i + 1]))
    return segs


class Cam:
    def __init__(self, ppu=14.0):
        self.ppu, self.cx, self.cy = ppu, 0.0, 0.0

    def s(self, wx, wy):
        return int(W * 0.5 + (wx - self.cx) * self.ppu), int(H * 0.5 - (wy - self.cy) * self.ppu)


def _rig_polys(world):
    """(name, world points) for each live rig body"""
    out = []
    iid = {id(b): i for i, b in world.bodies.items()}
    for b in world.b2world.bodies:
        rbd = world.body_defs.get(iid.get(id(b)))
        if b.type == 0:
            continue
        for f in b.fixtures:
            s = f.shape
            if isinstance(s, b2PolygonShape):
                out.append([tuple(b.transform * v) for v in s.vertices])
            elif isinstance(s, b2CircleShape):
                c = tuple(b.transform * s.pos)
                out.append(("circ", c, s.radius))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", default="tas/demos_raw/mainmap52.log")
    ap.add_argument("--speed", type=int, default=4, help="ghost frames advanced per tick")
    ap.add_argument("--settle", type=int, default=6,
                    help="sim physics steps per tick (blue rig settling)")
    ap.add_argument("--ppu", type=float, default=14.0)
    ap.add_argument("--physics", action="store_true",
                    help="also show the sim settling under its OWN physics "
                         "(blue) beside the puppeted ghost — the fidelity view. "
                         "Default is pure puppet replay, like the game's own "
                         ".rec playback.")
    args = ap.parse_args()

    d = _load(args.log)
    px, py = d["px"], d["py"]
    ang, ext = d["hammer_angle"], d["hammer_ext"]
    tipx, tipy = d["tip_x"], d["tip_y"]
    grnd = d["pot_grounded"]
    N = len(px)

    backend = SimBackend()
    world = backend._world
    terrain = _terrain_segments(world)

    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("real .rec (red) vs sim physics (blue)")
    font = pygame.font.SysFont("menlo,consolas,monospace", 15)
    clock = pygame.time.Clock()
    cam = Cam(args.ppu)

    frame = 0
    last_seed = -1
    paused = False

    # the 4 telescoping pole bodies, pot to tip
    POLE = ["Hub", "Slider", "Handle", "PoleMiddle"]

    def puppet_rig(i):
        """write a logged frame onto the sim rig like the game's .rec replay; pole bodies are interpolated along the straight pot to tip line"""
        pot = (float(px[i]), float(py[i]))
        tip = (float(tipx[i]), float(tipy[i])) if np.isfinite(tipx[i]) else pot
        a = float(ang[i]) if np.isfinite(ang[i]) else 0.0
        pose = {"Player": (pot[0], pot[1], 0.0),
                "Tip": (tip[0], tip[1], a)}
        for k, name in enumerate(POLE):
            t = (k + 1) / (len(POLE) + 1)
            pose[name] = (pot[0] + (tip[0] - pot[0]) * t,
                          pot[1] + (tip[1] - pot[1]) * t, a)
        world.set_rig_state(pose)
        world.set_all_motors_off()

    def seed_sim(i):
        backend.send({"cmd": "reset", "px": float(px[i]), "py": float(py[i])})
        backend.recv()

    if args.physics:
        seed_sim(0)
    else:
        puppet_rig(0)
    running = True
    while running:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    running = False
                elif e.key == pygame.K_SPACE:
                    paused = not paused
                elif e.key == pygame.K_r:
                    frame = 0; seed_sim(0); last_seed = 0
                elif e.key == pygame.K_LEFTBRACKET:
                    frame = max(0, frame - args.speed * 10)
                elif e.key == pygame.K_RIGHTBRACKET:
                    frame = min(N - 1, frame + args.speed * 10)

        if not paused:
            frame = min(N - 1, frame + args.speed)

        if args.physics:
            # fidelity view: teleport to the ghost, then let the sim settle to show where terrain holds
            if frame != last_seed:
                seed_sim(frame)
                last_seed = frame
            for _ in range(args.settle):
                backend.send({"cmd": "step", "mouse_dx": 0.0, "mouse_dy": 0.0})
                obs = backend.recv()
            sim_py = obs["py"]
        else:
            # pure replay: puppet the whole rig onto the logged frame
            puppet_rig(frame)
            sim_py = py[frame]

        # camera follows the ghost
        cam.cx += (px[frame] - cam.cx) * 0.2
        cam.cy += (py[frame] - cam.cy) * 0.2

        screen.fill(BG)
        for a, b in terrain:
            pygame.draw.line(screen, TERRAIN, cam.s(*a), cam.s(*b), 1)

        # red ghost: real pot and hammer tip line
        gp = cam.s(px[frame], py[frame])
        pygame.draw.circle(screen, GHOST, gp, 9, 2)
        if np.isfinite(tipx[frame]):
            pygame.draw.line(screen, GHOST, gp, cam.s(tipx[frame], tipy[frame]), 3)
            pygame.draw.circle(screen, GHOST, cam.s(tipx[frame], tipy[frame]), 5)

        # blue live: the sim rig under its own physics
        for poly in _rig_polys(world):
            if poly and poly[0] == "circ":
                _, c, r = poly
                pygame.draw.circle(screen, LIVE, cam.s(*c), max(2, int(r * cam.ppu)), 1)
            elif len(poly) >= 3:
                pygame.draw.polygon(screen, LIVE, [cam.s(*p) for p in poly], 1)

        if args.physics:
            drop = py[frame] - sim_py
            hud = [
                f"frame {frame}/{N-1}   ghost py {py[frame]:7.1f}   sim py {sim_py:7.1f}",
                f"drop {drop:+6.2f}u   {'TRACKING' if abs(drop) < 2 else 'SIM SLIPS (hammer-brace gap)'}",
                "SPACE pause   [ ] scrub   R restart   ESC quit",
            ]
            cols = [(230, 230, 230),
                    (120, 230, 120) if abs(drop) < 2 else (240, 150, 90),
                    (230, 230, 230)]
            legend = ("RED = real .rec climb", "BLUE = sim under its own physics")
        else:
            hud = [
                f".rec REPLAY in the sim   frame {frame}/{N-1}"
                f"   py {py[frame]:7.1f}",
                "full rig puppeted to the recorded climb, in the sim's own world",
                "SPACE pause   [ ] scrub   R restart   ESC quit",
            ]
            cols = [(230, 230, 230), (150, 200, 150), (200, 200, 200)]
            legend = ("RED = recorded pot + hammer tip",
                      "BLUE = sim rig at the recorded pose")
        for k, ln in enumerate(hud):
            screen.blit(font.render(ln, True, cols[k]), (10, 8 + k * 20))
        screen.blit(font.render(legend[0], True, GHOST), (10, H - 46))
        screen.blit(font.render(legend[1], True, LIVE), (10, H - 26))

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


if __name__ == "__main__":
    main()

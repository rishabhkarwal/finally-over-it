#!/usr/bin/env python3
"""
play the Box2D sim with your own mouse, through SimBackend and the agent's control layer

    python -m sim.play                  # canonical spawn
    python -m sim.play --px -20 --py 5  # any spawn
    python -m sim.play --scale 0.6      # heavier or lighter mouse

controls: move the mouse to swing, R to reset, Esc or close to quit
the window grabs the mouse in relative mode until Esc
"""
from __future__ import annotations

import argparse
import os
import sys

import pygame
from Box2D import b2PolygonShape, b2CircleShape, b2ChainShape, b2LoopShape

# backend.py uses package-relative imports, so put the repo root on the path for any working directory
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim.backend import SimBackend  # noqa: E402

W, H = 1000, 900
PPU_DEFAULT = 26.0          # pixels per world unit (zoom)
BG = (18, 18, 22)
TERRAIN = (150, 150, 150)
PROP = (90, 90, 100)
BODY_COLORS = {
    "Player": (59, 125, 216),
    "Hub": (224, 123, 57),
    "Slider": (63, 163, 77),
    "Handle": (201, 64, 64),
    "PoleMiddle": (136, 89, 179),
    "Tip": (214, 179, 46),
    "Cursor": (47, 176, 176),
}


def _fixture_world_points(fixture, body):
    shape = fixture.shape
    xf = body.transform
    if isinstance(shape, (b2ChainShape, b2LoopShape, b2PolygonShape)):
        return [tuple(xf * v) for v in shape.vertices]
    return None


class Camera:
    """world to screen, following the pot; world y is up, screen y is down"""
    def __init__(self, ppu):
        self.ppu = ppu
        self.cx = 0.0
        self.cy = 0.0

    def follow(self, wx, wy):
        self.cx, self.cy = wx, wy

    def to_screen(self, wx, wy):
        sx = W * 0.5 + (wx - self.cx) * self.ppu
        sy = H * 0.5 - (wy - self.cy) * self.ppu
        return int(sx), int(sy)


def draw_world(screen, world, cam):
    screen.fill(BG)
    iid_by_body = {id(b): iid for iid, b in world.bodies.items()}
    for body in world.b2world.bodies:
        rbd = world.body_defs.get(iid_by_body.get(id(body)))
        name = rbd.name if rbd else None
        for fixture in body.fixtures:
            shape = fixture.shape
            if isinstance(shape, (b2ChainShape, b2LoopShape)):
                pts = _fixture_world_points(fixture, body)
                if pts and len(pts) >= 2:
                    spts = [cam.to_screen(x, y) for x, y in pts]
                    pygame.draw.lines(screen, TERRAIN, False, spts, 2)
            elif isinstance(shape, b2PolygonShape):
                pts = _fixture_world_points(fixture, body)
                if pts and len(pts) >= 3:
                    color = BODY_COLORS.get(name, PROP)
                    spts = [cam.to_screen(x, y) for x, y in pts]
                    pygame.draw.polygon(screen, color, spts)
                    pygame.draw.polygon(screen, (0, 0, 0), spts, 1)
            elif isinstance(shape, b2CircleShape):
                c = tuple(body.transform * shape.pos)
                r = max(2, int(shape.radius * cam.ppu))
                color = BODY_COLORS.get(name, PROP)
                pygame.draw.circle(screen, color, cam.to_screen(*c), r)


def draw_hud(screen, font, obs, mdx, mdy):
    lines = [
        f"pot  ({obs['px']:7.2f}, {obs['py']:7.2f})   v ({obs['vx']:5.2f},{obs['vy']:5.2f})",
        f"hammer angle {obs.get('hammer_angle', 0):7.2f}   ext {obs.get('hammer_ext', 0):6.3f}",
        f"touching {obs.get('hammer_touching', False)}   grounded {obs.get('pot_grounded', False)}",
        f"mouse d ({mdx:+5.2f},{mdy:+5.2f})    [R]eset  [ESC]quit",
    ]
    y = 8
    for ln in lines:
        surf = font.render(ln, True, (230, 230, 230))
        screen.blit(surf, (10, y))
        y += 20


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--px", type=float, default=-44.292595)
    ap.add_argument("--py", type=float, default=-2.4218144)
    ap.add_argument("--scale", type=float, default=1.0,
                    help="mouse delta multiplier (feel/sensitivity)")
    ap.add_argument("--ppu", type=float, default=PPU_DEFAULT,
                    help="pixels per world unit (zoom)")
    args = ap.parse_args()

    backend = SimBackend()

    def reset():
        backend.send({"cmd": "reset", "px": args.px, "py": args.py})
        return backend.recv()

    obs = reset()

    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("GOI custom sim — play")
    font = pygame.font.SysFont("menlo,consolas,monospace", 15)
    clock = pygame.time.Clock()
    pygame.event.set_grab(True)
    pygame.mouse.set_visible(False)
    pygame.mouse.get_rel()  # flush the initial jump

    cam = Camera(args.ppu)
    cam.follow(obs["px"], obs["py"])

    running = True
    while running:
        mdx = mdy = 0.0
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    obs = reset()
                    cam.follow(obs["px"], obs["py"])

        # screen y is down and game mouse y is up, so negate dy; --scale tunes the feel
        rx, ry = pygame.mouse.get_rel()
        mdx = rx * 0.05 * args.scale
        mdy = -ry * 0.05 * args.scale

        backend.send({"cmd": "step", "mouse_dx": mdx, "mouse_dy": mdy})
        obs = backend.recv()

        # smooth the camera so it doesn't jitter
        cam.cx += (obs["px"] - cam.cx) * 0.15
        cam.cy += (obs["py"] - cam.cy) * 0.15

        draw_world(screen, backend._world, cam)
        draw_hud(screen, font, obs, mdx, mdy)
        pygame.display.flip()
        clock.tick(120)  # match the sim's 120 Hz

    pygame.quit()


if __name__ == "__main__":
    main()

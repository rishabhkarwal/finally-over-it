"""
gate: rest parity and a drop test for the Box2D world

  rest  spawn at the canonical reset pose with motors off and step 600 ticks at 1/120 s; the pot must settle near y -2.42 with no NaN and no body flung over 5 units
  drop  lift the rig 2 units and drop it; it must land on terrain without tunnelling
pybox2d can't set joint angles, so the dump's live rest poses are translated so the pot sits on the spawn point, which reproduces the joints implicitly

    venv/bin/python sim/test_rest_parity.py

exits nonzero on failure
"""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import world
from world import RIG_BODY_NAMES, RAD2DEG
import render

SPAWN_POS = (-44.292595, -2.4218144)
KNOWN_REST_PY = -2.42
REST_PY_TOL = 0.1
EXPLODE_DIST = 5.0
N_STEPS = 600  # 5 s at 1/120 s


def make_world():
    return world.build_world(os.path.join(os.path.dirname(__file__), "world_dump.json"))


def set_rig_to_spawn(w: "world.GOIWorld"):
    """translate the dumped rig pose so the pot sits at SPAWN_POS, keeping relative offsets and angles; zero velocities and disable motors"""
    dump = w.dump
    pot_dumped = dump.rigidbodies_by_name["Player"].position
    dx = SPAWN_POS[0] - pot_dumped[0]
    dy = SPAWN_POS[1] - pot_dumped[1]

    pose = {}
    for name in RIG_BODY_NAMES:
        rbd = dump.rigidbodies_by_name[name]
        pose[name] = (rbd.position[0] + dx, rbd.position[1] + dy, rbd.rotation_deg)
    w.set_rig_state(pose)
    w.set_all_motors_off()
    return dx, dy


def check_no_explosion(w, spawn_pos, label):
    problems = []
    for name in ("Player", "Hub", "Slider", "Handle", "PoleMiddle", "Tip"):
        body = w.rig_bodies[name]
        p = body.position
        if not (math.isfinite(p[0]) and math.isfinite(p[1]) and math.isfinite(body.angle)):
            problems.append(f"{label}: {name} has NaN/inf state: pos={tuple(p)}, angle={body.angle}")
            continue
        dist = math.hypot(p[0] - spawn_pos[0], p[1] - spawn_pos[1])
        if dist > EXPLODE_DIST:
            problems.append(f"{label}: {name} flung {dist:.3f} units from spawn (pos={tuple(p)})")
    return problems


def run_rest_parity():
    print("=" * 70)
    print("TEST 1: Rest parity")
    print("=" * 70)
    w = make_world()
    dx, dy = set_rig_to_spawn(w)
    print(f"Rig translated by (dx={dx:.6f}, dy={dy:.6f}) from dumped live-rest pose to spawn pose.")

    pot = w.pot_body()
    tip = w.tip_body()

    print(f"Initial pot pose: pos={tuple(pot.position)}, angle={pot.angle * RAD2DEG:.4f} deg")
    print(f"Initial tip pose: pos={tuple(tip.position)}, angle={tip.angle * RAD2DEG:.4f} deg")
    print(f"Initial pot velocity: {tuple(pot.linearVelocity)}, angular={pot.angularVelocity:.6f}")

    for step in range(N_STEPS):
        w.step()
        if step in (59, 119, 299, 599):  # checkpoints at 0.5, 1, 2.5 and 5 s
            t = (step + 1) / 120.0
            print(f"  t={t:5.2f}s  pot=({pot.position[0]:.4f},{pot.position[1]:.4f}) "
                  f"angle={pot.angle * RAD2DEG:8.3f} "
                  f"v=({pot.linearVelocity[0]:+.4f},{pot.linearVelocity[1]:+.4f}) "
                  f"w={pot.angularVelocity:+.4f}")

    final_px, final_py = pot.position
    final_angle_deg = pot.angle * RAD2DEG
    tip_pos = tuple(tip.position)
    tip_angle_deg = tip.angle * RAD2DEG

    print()
    print(f"FINAL pot pose after {N_STEPS} steps ({N_STEPS/120.0:.2f}s):")
    print(f"  position = ({final_px:.6f}, {final_py:.6f})")
    print(f"  angle    = {final_angle_deg:.4f} deg")
    print(f"  velocity = ({pot.linearVelocity[0]:.6f}, {pot.linearVelocity[1]:.6f})")
    print(f"  ang.vel  = {pot.angularVelocity:.6f} rad/s")
    print(f"  tip pos  = ({tip_pos[0]:.6f}, {tip_pos[1]:.6f}), tip angle = {tip_angle_deg:.4f} deg")

    problems = check_no_explosion(w, SPAWN_POS, "rest_parity")

    py_ok = math.isfinite(final_py) and abs(final_py - KNOWN_REST_PY) < REST_PY_TOL
    vel_mag = math.hypot(pot.linearVelocity[0], pot.linearVelocity[1])
    at_rest = vel_mag < 0.05 and abs(pot.angularVelocity) < 0.5

    print()
    print(f"  |final_py - {KNOWN_REST_PY}| = {abs(final_py - KNOWN_REST_PY):.6f}  "
          f"(tol {REST_PY_TOL}) -> {'PASS' if py_ok else 'FAIL'}")
    print(f"  final linear speed = {vel_mag:.6f}, angular speed = {abs(pot.angularVelocity):.6f} "
          f"(at-rest check: {'PASS' if at_rest else 'FAIL'})")
    print(f"  no-explosion check: {'PASS' if not problems else 'FAIL'}")
    for p in problems:
        print("    -", p)

    png_path = os.path.join(os.path.dirname(__file__), "rest_pose.png")
    render.render_world(w, png_path, title="Rest parity: final pose (t=5s)")
    print(f"  Saved rest-pose PNG -> {png_path}")

    passed = py_ok and at_rest and not problems
    print()
    print(f"REST PARITY: {'PASS' if passed else 'FAIL'}")
    return passed


def run_drop_test():
    print()
    print("=" * 70)
    print("TEST 2: Drop test (rig lifted +2 units, dropped)")
    print("=" * 70)
    w = make_world()
    set_rig_to_spawn(w)

    lift = 2.0
    for name in RIG_BODY_NAMES:
        body = w.rig_bodies[name]
        p = body.position
        body.position = (p[0], p[1] + lift)

    pot = w.pot_body()
    print(f"Lifted pot start: {tuple(pot.position)}")

    max_speed_seen = 0.0
    for step in range(N_STEPS):
        w.step()
        v = pot.linearVelocity
        speed = math.hypot(v[0], v[1])
        max_speed_seen = max(max_speed_seen, speed)

    final_px, final_py = pot.position
    print(f"FINAL pot pose after drop + {N_STEPS/120.0:.2f}s: ({final_px:.6f}, {final_py:.6f})")
    print(f"  max speed observed during fall: {max_speed_seen:.4f}")

    problems = check_no_explosion(w, (SPAWN_POS[0], SPAWN_POS[1] + lift), "drop_test")

    # tunnelling check: the settled pot y must stay close to the rest y, not far below it
    tunneled = final_py < (KNOWN_REST_PY - 0.5)
    settled_ok = abs(final_py - KNOWN_REST_PY) < 0.5 and not tunneled

    print(f"  tunneling check (final_py not << rest_py): {'PASS' if not tunneled else 'FAIL'} "
          f"(final_py={final_py:.4f} vs rest_py={KNOWN_REST_PY})")
    print(f"  settle-near-rest check (loose, |dy|<0.5): {'PASS' if settled_ok else 'FAIL'}")
    print(f"  no-explosion check: {'PASS' if not problems else 'FAIL'}")
    for p in problems:
        print("    -", p)

    passed = settled_ok and not problems
    print()
    print(f"DROP TEST: {'PASS' if passed else 'FAIL'}")
    return passed


if __name__ == "__main__":
    rest_ok = run_rest_parity()
    drop_ok = run_drop_test()

    print()
    print("=" * 70)
    print(f"SUMMARY: rest_parity={'PASS' if rest_ok else 'FAIL'}  drop_test={'PASS' if drop_ok else 'FAIL'}")
    print("=" * 70)

    sys.exit(0 if (rest_ok and drop_ok) else 1)

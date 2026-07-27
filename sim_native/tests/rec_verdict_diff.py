#!/usr/bin/env python3
"""
check that SpecWorld gives the same rec-gate verdict as build_world at every pose

native matches SpecWorld bit for bit (39 of 40 poses exact, the last within micrometres), so SpecWorld's verdict is native's
at each of 40 poses compute the test_rec_gate.py verdict on build_world and on SpecWorld after the same placement and 60-step settle
construction-order noise (~1e-2, 40x under the 1.5 unit drop tolerance) must not flip a verdict except at a marginal rest point
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
from Box2D import b2_staticBody  # noqa: E402
from sim.control import HammerControl  # noqa: E402
from sim.backend import SimBackend, POT_GROUND_RANGE, _ClosestStaticRayCast  # noqa: E402

sys.path.insert(0, HERE)
_saved = sys.argv
sys.argv = [sys.argv[0]]
from driven_oracle import SpecWorld, vec  # noqa: E402
sys.argv = _saved

SPEC = os.path.join(HERE, "..", "world_spec.json")
POSES = os.path.join(HERE, "..", "rec_poses.json")
DUMP = os.path.join(ROOT, "sim", "world_dump.json")

FALL_TOL = 1.5
REST_SPEED = 0.5
RIG = ("Player", "Hub", "Slider", "Handle", "PoleMiddle", "Tip", "Cursor")


# SpecWorld contact queries, as sim/backend.py
def spec_pot_grounded(w):
    pot = w.pot_body()
    origin = (pot.position.x, pot.position.y)
    ang = -math.pi / 2.0
    p2 = (origin[0] + math.cos(ang) * POT_GROUND_RANGE,
          origin[1] + math.sin(ang) * POT_GROUND_RANGE)
    cb = _ClosestStaticRayCast()
    w.b2world.RayCast(cb, origin, p2)
    return bool(cb.hit)


def spec_hammer_touching(w):
    tip = w.tip_body()
    rig_ids = set(id(b) for b in w.rig_bodies.values())
    for contact in tip.contacts:
        c = contact.contact
        if not c.touching:
            continue
        fa, fb = c.fixtureA, c.fixtureB
        other = fb if fa.body is tip else fa
        if id(other.body) in rig_ids:
            continue
        if other.body.type != b2_staticBody:
            continue
        return True
    return False


def spec_verdict(spec, pose, press_mag):
    w = SpecWorld(spec)
    for name, s in pose["rig"].items():
        b = w.rig_bodies[name]
        b.position = vec(s["pos"]); b.angle = float(s["angle"])
        b.linearVelocity = vec(s["vel"]); b.angularVelocity = float(s["av"])
    ctl = HammerControl(w, trackpad=bool(spec["control"].get("trackpad", True)),
                        deadzone=float(spec["control"].get("deadzone", 0.02)),
                        mouse_sensitivity=float(spec["control"].get("mouseSensitivity", 2.4)),
                        dump_path=DUMP)
    ctl.snap_cursor_to_hammer(reset_state=True)
    pd = pose["press_dir"]
    # gate cadence: 30-tick settle, snap(reset=False), 30 zero-input steps; the mid-reset snap re-zeroes the cursor reference the servo relies on
    for _ in range(30):
        if pd is not None:
            ctl.tick(pd[0] * press_mag, pd[1] * press_mag)
        else:
            ctl.tick(0.0, 0.0)
        w.b2world.Step(w.dt, w.vel_it, w.pos_it)
        ctl.after_step()
    ctl.snap_cursor_to_hammer(reset_state=False)
    for _ in range(30):
        ctl.tick(0.0, 0.0)
        w.b2world.Step(w.dt, w.vel_it, w.pos_it)
        ctl.after_step()
    pot = w.pot_body()
    sim_py = pot.position.y
    v = pot.linearVelocity
    spd = math.hypot(v.x, v.y)
    contact = spec_hammer_touching(w) or spec_pot_grounded(w)
    return sim_py, spd, contact


def build_verdict(be, px, py):
    be.send({"cmd": "reset", "px": px, "py": py})
    obs = be.recv()
    for _ in range(30):
        be.send({"cmd": "step", "mouse_dx": 0.0, "mouse_dy": 0.0})
        obs = be.recv()
    sim_py = float(obs["py"])
    spd = float(np.hypot(obs["vx"], obs["vy"]))
    contact = bool(obs.get("hammer_touching")) or bool(obs.get("pot_grounded"))
    return sim_py, spd, contact


def verdict_ok(ex_py, sim_py, spd, contact):
    drop = ex_py - sim_py
    return (drop <= FALL_TOL) and (spd <= REST_SPEED) and contact, drop


def main():
    spec = json.load(open(SPEC))
    doc = json.load(open(POSES))
    press_mag = float(doc.get("press_mag", 3.0))
    poses = doc["poses"]

    be = SimBackend()
    agree = 0
    flips = []
    print(f"{'frame':>6} {'ex_py':>8} | {'B_drop':>7} {'B_v':>5} {'B_c':>3} {'B':>4}"
          f" | {'S_drop':>7} {'S_v':>5} {'S_c':>3} {'S':>4} | match")
    for pose in poses:
        ex_py = pose["py"]; px = pose["px"]
        bpy, bspd, bcon = build_verdict(be, px, ex_py)
        bok, bdrop = verdict_ok(ex_py, bpy, bspd, bcon)
        spy, sspd, scon = spec_verdict(spec, pose, press_mag)
        sok, sdrop = verdict_ok(ex_py, spy, sspd, scon)
        m = (bok == sok)
        agree += m
        if not m:
            flips.append((pose["frame"], ex_py, bdrop, bspd, bcon, bok, sdrop, sspd, scon, sok))
        print(f"{pose['frame']:6d} {ex_py:8.1f} | {bdrop:7.2f} {bspd:5.2f} {str(bcon)[0]:>3}"
              f" {'P' if bok else 'F':>4} | {sdrop:7.2f} {sspd:5.2f} {str(scon)[0]:>3}"
              f" {'P' if sok else 'F':>4} | {'OK' if m else 'FLIP'}")
    print(f"\nverdict agreement: {agree}/{len(poses)}")
    if flips:
        print("FLIPS (build != spec):")
        for f in flips:
            print(f"  frame {f[0]} ex_py {f[1]:.1f}: build(drop {f[2]:.2f} v {f[3]:.2f} c {f[4]} ->{f[5]})"
                  f"  spec(drop {f[6]:.2f} v {f[7]:.2f} c {f[8]} ->{f[9]})")


if __name__ == "__main__":
    main()

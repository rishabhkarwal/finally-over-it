#!/usr/bin/env python3
"""
exact sensor check: native fill_obs against a SpecWorld obs at the same settled state

both are in spec order, so they must be bit-identical; diffs against pool_obs_native.json
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

from Box2D import b2_staticBody  # noqa: E402
from sim.control import HammerControl  # noqa: E402
from sim.backend import (_ClosestStaticRayCast, _ray_offset, TERRAIN_RAYS,  # noqa: E402
                         TERRAIN_RANGE, TIP_RAYS, TIP_RANGE, POT_GROUND_RANGE)

sys.path.insert(0, HERE)
_s = sys.argv; sys.argv = [_s[0]]
from driven_oracle import SpecWorld, vec  # noqa: E402
sys.argv = _s

SPEC = os.path.join(HERE, "..", "world_spec.json")
DUMP = os.path.join(ROOT, "sim", "world_dump.json")
DEG2RAD = math.pi / 180.0
RAD2DEG = 180.0 / math.pi
CANON_ANGLE_DEG = -1109.8397
CANON_EXT = -0.7706918


def cast(w, origin, ang, rng):
    cb = _ClosestStaticRayCast()
    p2 = (origin[0] + math.cos(ang) * rng, origin[1] + math.sin(ang) * rng)
    w.b2world.RayCast(cb, origin, p2)
    return cb


def touching(w):
    tip = w.tip_body()
    for ce in tip.contacts:
        c = ce.contact
        if not c.touching:
            continue
        fa, fb = c.fixtureA, c.fixtureB
        other = fb if fa.body is tip else fa
        if other.body.type != b2_staticBody:
            continue
        return True
    return False


def obs85(w, ctl):
    hj = w.joints_by_role["hj"]; sj = w.joints_by_role["sj"]
    pot = w.pot_body(); pp = pot.position; pv = pot.linearVelocity
    base_deg = hj.angle * RAD2DEG + ctl.angle_offset_deg
    base = base_deg * DEG2RAD
    ext = sj.translation + ctl.ext_offset
    extv = sj.speed
    angvel = hj.speed * RAD2DEG
    tp = w.tip_body().position
    grnd = cast(w, (pp.x, pp.y), -math.pi / 2, POT_GROUND_RANGE).hit
    o = [pp.x, pp.y, pv.x, pv.y, math.sin(base), math.cos(base), angvel,
         ext, extv, tp.x, tp.y, 1.0 if touching(w) else 0.0, 1.0 if grnd else 0.0]
    terr = []; norm = []
    for i in range(TERRAIN_RAYS):
        cb = cast(w, (pp.x, pp.y), base + _ray_offset(i), TERRAIN_RANGE)
        terr.append(cb.fraction if cb.hit else 1.0)
        norm.append((cb.normal[1] + 1.0) * 0.5 if cb.hit else 0.5)
    tip = []
    for i in range(TIP_RAYS):
        cb = cast(w, (tp.x, tp.y), base + (2 * math.pi * i) / TIP_RAYS, TIP_RANGE)
        tip.append(cb.fraction if cb.hit else 1.0)
    return o + terr + norm + tip


def main():
    spec = json.load(open(SPEC))
    w = SpecWorld(spec)
    ctl = HammerControl(w, trackpad=bool(spec["control"].get("trackpad", True)),
                        deadzone=float(spec["control"].get("deadzone", 0.02)),
                        mouse_sensitivity=float(spec["control"].get("mouseSensitivity", 2.4)),
                        dump_path=DUMP)
    ctl.snap_cursor_to_hammer(reset_state=True)
    for _ in range(30):
        ctl.tick(0.0, 0.0); w.b2world.Step(w.dt, w.vel_it, w.pos_it); ctl.after_step()
    ctl.snap_cursor_to_hammer(reset_state=False)
    for _ in range(30):
        ctl.tick(0.0, 0.0); w.b2world.Step(w.dt, w.vel_it, w.pos_it); ctl.after_step()
    ctl.calibrate_offsets(CANON_ANGLE_DEG, CANON_EXT)
    o = obs85(w, ctl)
    native = json.load(open(os.path.join(HERE, "..", "pool_obs_native.json")))
    labels = (["px", "py", "vx", "vy", "sin", "cos", "angvel", "ext", "extv",
               "tipx", "tipy", "touch", "grnd"]
              + [f"terr{i}" for i in range(32)] + [f"norm{i}" for i in range(32)]
              + [f"tip{i}" for i in range(8)])
    worst = 0.0; wl = None
    for lab, a, b in zip(labels, o, native):
        d = abs(a - b)
        if d > worst:
            worst = d; wl = lab
    print(f"native-vs-SpecWorld  worst |dobs| = {worst:.4e} @ {wl}")
    for lab, a, b in sorted(zip(labels, o, native), key=lambda t: -abs(t[1] - t[2]))[:6]:
        print(f"  {lab:8s} spec={a:+.6f} native={b:+.6f} d={abs(a-b):.3e}")


if __name__ == "__main__":
    main()

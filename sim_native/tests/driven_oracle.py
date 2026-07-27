#!/usr/bin/env python3
"""
oracle side of the driven diff: build world_spec.json in pybox2d and drive it with sim/control.py over the sequence in tests/driven_dump.cpp

a thin adapter gives HammerControl the interface it reads (dt, tip_body(), pot_body(), rig_bodies, joints_by_role), so the real control.py runs unchanged
building from the spec, not build_world, keeps construction identical to C++, so a diff is the engine or the law
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import Box2D as b2  # noqa: E402
from sim.control import HammerControl  # noqa: E402

HERE = os.path.dirname(__file__)
SPEC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "world_spec.json")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "..", "driven_oracle.json")
STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 360
DUMP = os.path.join(HERE, "..", "..", "sim", "world_dump.json")  # curves for control.py


def vec(a):
    return b2.b2Vec2(float(a[0]), float(a[1]))


# same sequence as driven_dump.cpp; keep them byte for byte identical
def mouse_at(t):
    if t < 60:
        return 0.03, 0.00
    if t < 120:
        return 0.00, 0.04
    if t < 180:
        return -0.05, -0.02
    if t < 240:
        return 0.02 * math.sin(t * 0.3), 0.02 * math.cos(t * 0.2)
    if t < 300:
        return 0.12, -0.08
    return 0.00, 0.00


class SpecWorld:
    """adapter over a spec-built pybox2d world with the interface HammerControl reads"""
    def __init__(self, spec):
        g = spec["globals"]
        self.dt = float(g["dt"])
        self.b2world = b2.b2World(gravity=vec(g["gravity"]))
        self.vel_it = int(g["velocityIterations"])
        self.pos_it = int(g["positionIterations"])
        self.rig_bodies = {}
        self.joints_by_role = {}
        bodies = []
        for bj in spec["bodies"]:
            bd = b2.b2BodyDef()
            bd.type = int(bj["type"])
            bd.position = vec(bj["position"])
            bd.angle = float(bj["angle"])
            bd.linearDamping = float(bj["linearDamping"])
            bd.angularDamping = float(bj["angularDamping"])
            bd.fixedRotation = bool(bj["fixedRotation"])
            bd.gravityScale = float(bj.get("gravityScale", 1.0))
            body = self.b2world.CreateBody(bd)
            for fj in bj["fixtures"]:
                st = int(fj["shape_type"])
                filt = dict(categoryBits=int(fj["categoryBits"]),
                            maskBits=int(fj["maskBits"]),
                            groupIndex=int(fj["groupIndex"]))
                if st == 0:
                    body.CreateFixture(b2.b2FixtureDef(
                        shape=b2.b2CircleShape(radius=float(fj["radius"]),
                                               pos=vec(fj["center"])),
                        friction=float(fj["friction"]),
                        restitution=float(fj["restitution"]),
                        isSensor=bool(fj["isSensor"]), **filt))
                else:
                    pts = [vec(v) for v in fj["vertices"]]
                    if fj.get("is_loop") or st == 3:
                        body.CreateLoopFixture(
                            vertices=pts, friction=float(fj["friction"]),
                            restitution=float(fj["restitution"]), **filt)
                    else:
                        body.CreateFixture(b2.b2FixtureDef(
                            shape=b2.b2PolygonShape(vertices=pts),
                            friction=float(fj["friction"]),
                            restitution=float(fj["restitution"]),
                            isSensor=bool(fj["isSensor"]), **filt))
            if int(bj["type"]) == 2:
                md = b2.b2MassData()
                md.mass = float(bj["mass"])
                md.I = float(bj["I"])
                md.center = vec(bj["com"])
                body.massData = md
            bodies.append(body)
        self.bodies_list = bodies

        # rig_bodies by canonical name from spec rig_roles
        for name, idx in spec.get("rig_roles", {}).items():
            self.rig_bodies[name] = bodies[int(idx)]

        roles = spec.get("roles", {})
        for jj in spec["joints"]:
            t = int(jj["type"])
            A, B = bodies[int(jj["bodyA"])], bodies[int(jj["bodyB"])]
            la, lb = vec(jj["localAnchorA"]), vec(jj["localAnchorB"])
            cc = bool(jj.get("collideConnected", False))
            ref = float(jj["referenceAngle"])
            j = None
            if t == 1:
                j = self.b2world.CreateJoint(b2.b2RevoluteJointDef(
                    bodyA=A, bodyB=B, localAnchorA=la, localAnchorB=lb,
                    referenceAngle=ref, collideConnected=cc,
                    enableLimit=bool(jj.get("enableLimit", True)),
                    lowerAngle=float(jj["lowerLimit"]),
                    upperAngle=float(jj["upperLimit"]),
                    enableMotor=bool(jj.get("enableMotor", True)),
                    motorSpeed=float(jj["motorSpeed"]),
                    maxMotorTorque=float(jj["maxMotorTorque"])))
            elif t == 2:
                j = self.b2world.CreateJoint(b2.b2PrismaticJointDef(
                    bodyA=A, bodyB=B, localAnchorA=la, localAnchorB=lb,
                    localAxisA=vec(jj["localAxisA"]), referenceAngle=ref,
                    collideConnected=cc,
                    enableLimit=bool(jj.get("enableLimit", True)),
                    lowerTranslation=float(jj["lowerTranslation"]),
                    upperTranslation=float(jj["upperTranslation"]),
                    enableMotor=bool(jj.get("enableMotor", True)),
                    motorSpeed=float(jj["motorSpeed"]),
                    maxMotorForce=float(jj["maxMotorForce"])))
            elif t == 8:
                j = self.b2world.CreateJoint(b2.b2WeldJointDef(
                    bodyA=A, bodyB=B, localAnchorA=la, localAnchorB=lb,
                    referenceAngle=ref, collideConnected=cc))
            if jj["name"] == roles.get("hj"):
                self.joints_by_role["hj"] = j
            if jj["name"] == roles.get("sj"):
                self.joints_by_role["sj"] = j

    def tip_body(self):
        return self.rig_bodies["Tip"]

    def pot_body(self):
        return self.rig_bodies["Player"]


def main():
    spec = json.load(open(SPEC))
    w = SpecWorld(spec)
    ctl = HammerControl(w, trackpad=bool(spec["control"].get("trackpad", True)),
                        deadzone=float(spec["control"].get("deadzone", 0.02)),
                        mouse_sensitivity=float(spec["control"].get("mouseSensitivity", 2.4)),
                        dump_path=DUMP)
    ctl.snap_cursor_to_hammer(reset_state=True)

    _tp = os.environ.get("GOI_TRACE")
    if _tp:
        ctl._trace_fh = open(_tp, "w")
        ctl._trace_t = 0

    for t in range(STEPS):
        dx, dy = mouse_at(t)
        ctl.tick(dx, dy)
        w.b2world.Step(w.dt, w.vel_it, w.pos_it)
        ctl.after_step()

    arr = []
    for i, b in enumerate(w.bodies_list):
        p = b.position
        v = b.linearVelocity
        arr.append({"i": i, "pos": [p.x, p.y], "angle": b.angle,
                    "vel": [v.x, v.y], "av": b.angularVelocity})
    json.dump(arr, open(OUT, "w"))
    print(f"driven_oracle: {len(w.bodies_list)} bodies, {STEPS} steps -> {OUT}")


if __name__ == "__main__":
    main()

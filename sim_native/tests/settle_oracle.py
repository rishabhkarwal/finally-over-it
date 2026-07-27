#!/usr/bin/env python3
"""
oracle side of the settle diff: build world_spec.json in pybox2d, turn motors off, settle N steps and dump in settle_dump.cpp's schema

GOI settings: dt 1/120, 300 velocity and 30 position iterations, gravity (0, -30)
build from the spec, not build_world(), so only the engine differs between the sides
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import Box2D as b2  # noqa: E402

HERE = os.path.dirname(__file__)
SPEC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "world_spec.json")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "..", "settle_oracle.json")
STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 600


def vec(a):
    return b2.b2Vec2(float(a[0]), float(a[1]))


def main():
    spec = json.load(open(SPEC))
    g = spec["globals"]
    world = b2.b2World(gravity=vec(g["gravity"]))
    dt = float(g["dt"])
    vel_it = int(g["velocityIterations"])
    pos_it = int(g["positionIterations"])

    bodies = []  # index-aligned with spec["bodies"]
    for bj in spec["bodies"]:
        bd = b2.b2BodyDef()
        bd.type = int(bj["type"])  # 0 static, 1 kinematic, 2 dynamic
        bd.position = vec(bj["position"])
        bd.angle = float(bj["angle"])
        bd.linearDamping = float(bj["linearDamping"])
        bd.angularDamping = float(bj["angularDamping"])
        bd.fixedRotation = bool(bj["fixedRotation"])
        bd.gravityScale = float(bj.get("gravityScale", 1.0))
        body = world.CreateBody(bd)

        for fj in bj["fixtures"]:
            st = int(fj["shape_type"])
            filt = dict(
                categoryBits=int(fj["categoryBits"]),
                maskBits=int(fj["maskBits"]),
                groupIndex=int(fj["groupIndex"]),
            )
            if st == 0:  # circle
                body.CreateFixture(b2.b2FixtureDef(
                    shape=b2.b2CircleShape(radius=float(fj["radius"]), pos=vec(fj["center"])),
                    friction=float(fj["friction"]), restitution=float(fj["restitution"]),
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
                        friction=float(fj["friction"]), restitution=float(fj["restitution"]),
                        isSensor=bool(fj["isSensor"]), **filt))

        if int(bj["type"]) == 2:  # dynamic: stamp the resolved mass
            md = b2.b2MassData()
            md.mass = float(bj["mass"])
            md.I = float(bj["I"])
            md.center = vec(bj["com"])
            body.massData = md
        bodies.append(body)

    # joints; find hj and sj to disable their motors, as the C++ settle does
    roles = spec.get("roles", {})
    for jj in spec["joints"]:
        t = int(jj["type"])
        A, B = bodies[int(jj["bodyA"])], bodies[int(jj["bodyB"])]
        la, lb = vec(jj["localAnchorA"]), vec(jj["localAnchorB"])
        cc = bool(jj.get("collideConnected", False))
        ref = float(jj["referenceAngle"])
        is_hj = jj["name"] == roles.get("hj")
        is_sj = jj["name"] == roles.get("sj")
        if t == 1:  # revolute
            world.CreateJoint(b2.b2RevoluteJointDef(
                bodyA=A, bodyB=B, localAnchorA=la, localAnchorB=lb, referenceAngle=ref,
                collideConnected=cc,
                enableLimit=bool(jj.get("enableLimit", True)),
                lowerAngle=float(jj["lowerLimit"]), upperAngle=float(jj["upperLimit"]),
                enableMotor=False if is_hj else bool(jj.get("enableMotor", True)),
                motorSpeed=float(jj["motorSpeed"]), maxMotorTorque=float(jj["maxMotorTorque"])))
        elif t == 2:  # prismatic
            world.CreateJoint(b2.b2PrismaticJointDef(
                bodyA=A, bodyB=B, localAnchorA=la, localAnchorB=lb,
                localAxisA=vec(jj["localAxisA"]), referenceAngle=ref, collideConnected=cc,
                enableLimit=bool(jj.get("enableLimit", True)),
                lowerTranslation=float(jj["lowerTranslation"]),
                upperTranslation=float(jj["upperTranslation"]),
                enableMotor=False if is_sj else bool(jj.get("enableMotor", True)),
                motorSpeed=float(jj["motorSpeed"]), maxMotorForce=float(jj["maxMotorForce"])))
        elif t == 8:  # weld
            world.CreateJoint(b2.b2WeldJointDef(
                bodyA=A, bodyB=B, localAnchorA=la, localAnchorB=lb,
                referenceAngle=ref, collideConnected=cc))

    for _ in range(STEPS):
        world.Step(dt, vel_it, pos_it)

    arr = []
    for i, b in enumerate(bodies):
        p = b.position
        v = b.linearVelocity
        arr.append({"i": i, "pos": [p.x, p.y], "angle": b.angle,
                    "vel": [v.x, v.y], "av": b.angularVelocity})
    json.dump(arr, open(OUT, "w"))
    print(f"settle_oracle: {len(bodies)} bodies, {STEPS} steps -> {OUT}")


if __name__ == "__main__":
    main()

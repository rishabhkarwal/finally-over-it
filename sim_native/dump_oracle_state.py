#!/usr/bin/env python3
"""
write a fully resolved world spec from the pybox2d oracle to sim_native/world_spec.json

the oracle resolves every calibration (inertia floor, parallel axis, mass overrides, joint 64924 skip, fan triangulation) into flat values, so the C++ side only replays them and can't drift
it adds the fields a naive dump misses: local anchors, the prismatic axis, referenceAngle, filter bits and isSensor
bodies carry a stable index shared by C++ and the joint refs
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sim.world import build_world  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "world_spec.json")

# Box2D enums, as pybox2d ints:
#   shape  0 circle, 1 edge, 2 polygon, 3 chain
#   body   0 static, 1 kinematic, 2 dynamic
#   joint  1 revolute, 2 prismatic, 8 weld


def fixture_record(fx):
    sh = fx.shape
    fd = fx.filterData
    rec = {
        "shape_type": int(sh.type),
        "friction": fx.friction,
        "restitution": fx.restitution,
        "isSensor": bool(fx.sensor),
        "categoryBits": int(fd.categoryBits),
        "maskBits": int(fd.maskBits),
        "groupIndex": int(fd.groupIndex),
    }
    if int(sh.type) == 0:  # circle
        rec["radius"] = sh.radius
        rec["center"] = [sh.pos.x, sh.pos.y] if hasattr(sh, "pos") else [0.0, 0.0]
    else:  # polygon, edge or chain: vertices
        rec["radius"] = getattr(sh, "radius", 0.0)
        verts = [[v[0], v[1]] for v in sh.vertices]
        is_loop = int(sh.type) == 3
        # pybox2d's b2Loop repeats vertex[0] at the end, but b2ChainShape::CreateLoop closes the ring itself, so store the open ring or it asserts on a zero-length edge
        if is_loop and len(verts) >= 2 and verts[0] == verts[-1]:
            verts = verts[:-1]
        rec["vertices"] = verts
        rec["is_loop"] = is_loop
    return rec


def body_record(body, index):
    md = body.massData
    return {
        "index": index,
        "type": int(body.type),
        "position": [body.position.x, body.position.y],
        "angle": body.angle,
        # resolved mass data after SetMassData; C++ stamps it as is, so density doesn't matter
        "mass": md.mass,
        "I": md.I,                      # inertia about body origin
        "com": [md.center.x, md.center.y],
        "linearDamping": body.linearDamping,
        "angularDamping": body.angularDamping,
        "fixedRotation": bool(body.fixedRotation),
        "gravityScale": float(getattr(body, "gravityScale", 1.0)),
        "fixtures": [fixture_record(fx) for fx in body.fixtures],
    }


def joint_record(name, j, ordered_bodies):
    t = int(j.type)
    # pybox2d wraps the same body in a new proxy on every access, so only b2Body.__eq__ is reliable; a linear scan is fine for a few joints
    def find(b):
        for i, wb in enumerate(ordered_bodies):
            if wb == b:
                return i
        raise KeyError("joint body not found in world body list")
    a_idx = find(j.bodyA)
    b_idx = find(j.bodyB)
    la = j.GetLocalAnchorA()
    lb = j.GetLocalAnchorB()
    rec = {
        "name": name,
        "type": t,
        "bodyA": a_idx,
        "bodyB": b_idx,
        "localAnchorA": [la[0], la[1]],
        "localAnchorB": [lb[0], lb[1]],
        "collideConnected": bool(j.collideConnected),
    }
    # referenceAngle from the getter, else bodyB.angle - bodyA.angle
    if hasattr(j, "GetReferenceAngle"):
        rec["referenceAngle"] = j.GetReferenceAngle()
    else:
        rec["referenceAngle"] = j.bodyB.angle - j.bodyA.angle
    if t == 1:  # revolute
        rec["enableLimit"] = bool(j.limitEnabled) if hasattr(j, "limitEnabled") else True
        rec["lowerLimit"] = j.lowerLimit
        rec["upperLimit"] = j.upperLimit
        rec["enableMotor"] = bool(j.motorEnabled) if hasattr(j, "motorEnabled") else True
        rec["motorSpeed"] = j.motorSpeed
        rec["maxMotorTorque"] = j.GetMaxMotorTorque()
    elif t == 2:  # prismatic
        ax = j.GetLocalAxisA()
        rec["localAxisA"] = [ax[0], ax[1]]
        rec["enableLimit"] = bool(j.limitEnabled) if hasattr(j, "limitEnabled") else True
        rec["lowerTranslation"] = j.lowerLimit
        rec["upperTranslation"] = j.upperLimit
        rec["enableMotor"] = bool(j.motorEnabled) if hasattr(j, "motorEnabled") else True
        rec["motorSpeed"] = j.motorSpeed
        rec["maxMotorForce"] = j.maxMotorForce
    # weld (t == 8): anchors and referenceAngle are already captured
    return rec


def main():
    w = build_world()
    globs = {
        "gravity": [w.b2world.gravity.x, w.b2world.gravity.y],
        "velocityIterations": 300,
        "positionIterations": 30,
        "dt": 1.0 / 120.0,
    }
    # rigidbody bodies first so indices match w.bodies, then the rest; index every body before joints, since a joint can attach to terrain
    iid_to_index = {}
    bodies = []
    ordered_bodies = []  # b2Body proxies, index-aligned with `bodies`
    seen = []  # dedupe terrain bodies by equality
    for iid, body in w.bodies.items():
        idx = len(bodies)
        iid_to_index[str(iid)] = idx
        bodies.append({"instanceId": str(iid), **body_record(body, idx)})
        ordered_bodies.append(body)
        seen.append(body)
    # world.py gives the 289 rigidbody-less terrain colliders their own static bodies outside w.bodies, so capture every remaining body
    for b in w.b2world.bodies:
        if any(b == s for s in seen):
            continue
        idx = len(bodies)
        bodies.append({"instanceId": None, **body_record(b, idx)})
        ordered_bodies.append(b)
        seen.append(b)

    # canonical rig name to body index, so the C++ control port reads the same bodies as w.rig_bodies without guessing names
    rig_roles = {}
    for name, b in w.rig_bodies.items():
        for i, wb in enumerate(ordered_bodies):
            if wb == b:
                rig_roles[name] = i
                break

    joints = []
    roles = {}
    for nm, j in w.joints.items():
        joints.append(joint_record(nm, j, ordered_bodies))
    for role, j in w.joints_by_role.items():
        for nm, jj in w.joints.items():
            if jj is j:
                roles[role] = nm
                break

    # curve tables and control params from world_dump.json, so the native core needs no Python at step time
    control = {}
    try:
        dump = json.load(open(os.path.join(os.path.dirname(__file__), "..", "sim", "world_dump.json")))
        pc = dump["playerControl"]
        control["curves"] = {n: list(pc["curves"][n]["samples"])
                             for n in ("mouseCurve", "trackpadCurve", "stickCurve")}
        pf = pc.get("primitiveFields", {})
        control["deadzone"] = float(pf.get("deadzone", 0.02))
        control["mouseSensitivity"] = float(pf.get("mouseSensitivity", 2.4))
        control["trackpad"] = bool(pf.get("trackpad", True))
    except Exception as e:
        print(f"WARN: could not embed control curves/params: {e}")

    spec = {
        "globals": globs,
        "control": control,
        "bodies": bodies,
        "joints": joints,
        "roles": roles,
        "rig_roles": rig_roles,
        "iid_to_index": iid_to_index,
    }
    with open(OUT, "w") as f:
        json.dump(spec, f)
    n_terrain = sum(1 for b in bodies if b["instanceId"] is None)
    print(f"wrote {OUT}: {len(bodies)} bodies ({n_terrain} terrain/static), "
          f"{len(joints)} joints, roles={roles}")


if __name__ == "__main__":
    main()

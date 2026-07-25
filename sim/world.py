"""
Box2D rebuild of the game's physics world from sim/world_dump.json

pybox2d 2.3.10: static terrain as chain shapes, the 7-body rig with 9 joints and the dynamic props, on the dump's collision matrix reduced to the layers in use
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Optional

from Box2D import (
    b2World,
    b2Vec2,
    b2RevoluteJointDef,
    b2PrismaticJointDef,
    b2WeldJointDef,
)

DEG2RAD = math.pi / 180.0
RAD2DEG = 180.0 / math.pi

# Unity Physics2D defaults when sharedMaterial is null
DEFAULT_FRICTION = 0.4
DEFAULT_BOUNCINESS = 0.0

# ground-truth globals, asserted against the dump and never overridden
EXPECT_GRAVITY = (0.0, -30.0)
EXPECT_DT = 1.0 / 120.0
EXPECT_VEL_ITERS = 300
EXPECT_POS_ITERS = 30

# rig body names in dump order
RIG_BODY_NAMES = ["Player", "Hub", "Slider", "Handle", "PoleMiddle", "Tip", "Cursor"]

# merge vertices closer than this before building a chain: b2ChainShape asserts on near-duplicates, and some dumped edges are ~0.0017 units
MIN_CHAIN_EDGE = 0.01



@dataclass
class RigidBodyDef:
    name: str
    instance_id: int
    path: str
    body_type: str  # "Dynamic", "Kinematic" or "Static"
    mass: float
    inertia: float
    center_of_mass: tuple
    drag: float
    angular_drag: float
    gravity_scale: float
    position: tuple
    rotation_deg: float
    constraints: str = "None"


@dataclass
class ColliderDef:
    name: str
    instance_id: int
    path: str
    type: str  # PolygonCollider2D, BoxCollider2D or CircleCollider2D
    layer: int
    is_trigger: bool
    enabled: bool
    attached_rigidbody_id: Optional[int]
    offset: tuple
    density: float
    friction: float
    bounciness: float
    transform_position: tuple
    transform_rotation_deg: float
    transform_scale: tuple
    paths: list = field(default_factory=list)  # PolygonCollider2D: list[list[(x, y)]]
    size: Optional[tuple] = None                 # BoxCollider2D
    radius: Optional[float] = None                # CircleCollider2D


@dataclass
class JointDef:
    name: str
    instance_id: int
    type: str  # HingeJoint2D, SliderJoint2D or FixedJoint2D
    owner_body_id: int
    connected_body_id: int
    enable_collision: bool
    anchor: tuple
    connected_anchor: tuple
    use_limits: bool = False
    limits_min: float = 0.0
    limits_max: float = 0.0
    use_motor: bool = False
    motor_speed: float = 0.0
    max_motor_torque: float = 0.0   # hinge
    max_motor_force: float = 0.0    # slider
    joint_angle: float = 0.0  # hinge, degrees, dump snapshot only
    joint_translation: float = 0.0  # slider, dump snapshot only
    slider_angle: float = 0.0  # slider's local axis angle in degrees
    is_other: bool = False  # dumper's "_other" flag for a second joint component on the same pair


@dataclass
class WorldDump:
    gravity: tuple
    velocity_iterations: int
    position_iterations: int
    fixed_dt: float
    layer_names: list
    ignored_layer_pairs: list
    rigidbodies: dict  # instance_id to RigidBodyDef
    rigidbodies_by_name: dict  # name to RigidBodyDef; names are unique in this dump
    colliders: list
    joints: list
    raw: dict


def load_world_dump(path: str = None) -> WorldDump:
    if path is None:
        import os
        path = os.path.join(os.path.dirname(__file__), "world_dump.json")
    with open(path, encoding="utf-8-sig") as f:
        d = json.load(f)

    g = d["globals"]
    gravity = (g["gravity"]["x"], g["gravity"]["y"])
    assert abs(gravity[0] - EXPECT_GRAVITY[0]) < 1e-6 and abs(gravity[1] - EXPECT_GRAVITY[1]) < 1e-6, \
        f"gravity mismatch: dump={gravity} expected={EXPECT_GRAVITY}"
    assert abs(g["fixedDeltaTime"] - EXPECT_DT) < 1e-6, \
        f"dt mismatch: dump={g['fixedDeltaTime']} expected={EXPECT_DT}"
    assert g["velocityIterations"] == EXPECT_VEL_ITERS
    assert g["positionIterations"] == EXPECT_POS_ITERS

    rigidbodies = {}
    rigidbodies_by_name = {}
    for rb in d["rigidbodies"]:
        rbd = RigidBodyDef(
            name=rb["name"],
            instance_id=rb["instanceId"],
            path=rb["path"],
            body_type=rb["bodyType"],
            mass=rb["mass"],
            inertia=rb["inertia"],
            center_of_mass=(rb["centerOfMass"]["x"], rb["centerOfMass"]["y"]) if rb.get("centerOfMass") else (0.0, 0.0),
            drag=rb["drag"],
            angular_drag=rb["angularDrag"],
            gravity_scale=rb["gravityScale"],
            position=(rb["position"]["x"], rb["position"]["y"]),
            rotation_deg=rb["rotation"],
            constraints=rb.get("constraints", "None"),
        )
        rigidbodies[rbd.instance_id] = rbd
        rigidbodies_by_name[rbd.name] = rbd

    colliders = []
    for c in d["colliders"]:
        mat = c.get("sharedMaterial")
        friction = mat["friction"] if mat else DEFAULT_FRICTION
        bounciness = mat["bounciness"] if mat else DEFAULT_BOUNCINESS
        tf = c["transform"]
        cd = ColliderDef(
            name=c["name"],
            instance_id=c["instanceId"],
            path=c["path"],
            type=c["type"],
            layer=c["layer"],
            is_trigger=c["isTrigger"],
            enabled=c["enabled"],
            attached_rigidbody_id=c.get("attachedRigidbodyId"),
            offset=(c["offset"]["x"], c["offset"]["y"]),
            density=c.get("density", 1.0),
            friction=friction,
            bounciness=bounciness,
            transform_position=(tf["position"]["x"], tf["position"]["y"]),
            transform_rotation_deg=tf["rotation"],
            transform_scale=(tf["lossyScale"]["x"], tf["lossyScale"]["y"]),
        )
        if c["type"] == "PolygonCollider2D":
            cd.paths = [[(p[0], p[1]) for p in path] for path in c["paths"]]
        elif c["type"] == "BoxCollider2D":
            cd.size = (c["size"]["x"], c["size"]["y"])
        elif c["type"] == "CircleCollider2D":
            cd.radius = c["radius"]
        colliders.append(cd)

    joints = []
    for j in d["joints"]:
        jd = JointDef(
            name=j["name"],
            instance_id=j["instanceId"],
            type=j["type"],
            owner_body_id=j["ownerBodyId"],
            connected_body_id=j["connectedBodyId"],
            enable_collision=j["enableCollision"],
            anchor=(j["anchor"]["x"], j["anchor"]["y"]),
            connected_anchor=(j["connectedAnchor"]["x"], j["connectedAnchor"]["y"]),
            is_other=j.get("_other", False),
        )
        if j["type"] == "HingeJoint2D":
            jd.use_limits = j["useLimits"]
            jd.limits_min = j["limitsMin"]
            jd.limits_max = j["limitsMax"]
            jd.use_motor = j["useMotor"]
            jd.motor_speed = j["motorSpeed"]
            jd.max_motor_torque = j["maxMotorTorque"]
            jd.joint_angle = j["jointAngle"]
        elif j["type"] == "SliderJoint2D":
            jd.use_limits = j["useLimits"]
            jd.limits_min = j["limitsMin"]
            jd.limits_max = j["limitsMax"]
            jd.use_motor = j["useMotor"]
            jd.motor_speed = j["motorSpeed"]
            jd.max_motor_force = j["maxMotorForce"]
            jd.joint_translation = j["jointTranslation"]
            jd.slider_angle = j.get("angle", 0.0)
        joints.append(jd)

    return WorldDump(
        gravity=gravity,
        velocity_iterations=g["velocityIterations"],
        position_iterations=g["positionIterations"],
        fixed_dt=g["fixedDeltaTime"],
        layer_names=g["layerNames"],
        ignored_layer_pairs=[tuple(p) for p in g["ignoredLayerPairs"]],
        rigidbodies=rigidbodies,
        rigidbodies_by_name=rigidbodies_by_name,
        colliders=colliders,
        joints=joints,
        raw=d,
    )



def dedup_loop(points, min_edge=MIN_CHAIN_EDGE):
    """remove near-duplicate vertices, wraparound included, so b2ChainShape doesn't choke on tiny edges"""
    if not points:
        return points
    out = [points[0]]
    for p in points[1:]:
        dx = p[0] - out[-1][0]
        dy = p[1] - out[-1][1]
        if (dx * dx + dy * dy) ** 0.5 >= min_edge:
            out.append(p)
    while len(out) > 3:
        dx = out[0][0] - out[-1][0]
        dy = out[0][1] - out[-1][1]
        if (dx * dx + dy * dy) ** 0.5 < min_edge:
            out.pop()
        else:
            break
    return out



class LayerFilter:
    """Box2D filter bits are 16-bit and Unity has 32 layers, so map only layers with a non-trigger collider ({0, 8, 10, 18}) to bits 0..3; masks come from ignoredLayerPairs"""

    def __init__(self, ignored_pairs, used_layers=(0, 8, 10, 18)):
        self.used_layers = list(used_layers)
        self.bit_of = {layer: (1 << i) for i, layer in enumerate(self.used_layers)}
        ignored = set()
        for a, b in ignored_pairs:
            if a in self.bit_of and b in self.bit_of:
                ignored.add((a, b))
                ignored.add((b, a))
        self.ignored = ignored

    def category(self, layer):
        return self.bit_of.get(layer, 0)

    def mask(self, layer):
        if layer not in self.bit_of:
            return 0
        m = 0
        for other in self.used_layers:
            if (layer, other) not in self.ignored:
                m |= self.bit_of[other]
        return m


# pybox2d wraps Box2D 2.3, which has no per-body gravityScale; every body here is 1.0, so this is a no-op kept for the spec

def apply_gravity_scale_correction(body, gravity, gravity_scale: float):
    """apply a corrective force so net gravity is gravity * gravity_scale; call once per step before World.Step()"""
    from Box2D import b2_dynamicBody
    if gravity_scale == 1.0 or body.type != b2_dynamicBody:
        return
    gx, gy = gravity[0], gravity[1]
    scale = (gravity_scale - 1.0)
    correction = (body.mass * gx * scale, body.mass * gy * scale)
    body.ApplyForceToCenter(correction, wake=False)



class GOIWorld:
    def __init__(self, dump: WorldDump):
        self.dump = dump
        self.layer_filter = LayerFilter(dump.ignored_layer_pairs)
        self.b2world = b2World(gravity=dump.gravity, doSleep=True)
        self.vel_iters = dump.velocity_iterations
        self.pos_iters = dump.position_iterations
        self.dt = dump.fixed_dt

        self.bodies = {}  # instance_id to b2Body, dump rigidbodies only
        self.body_defs = {}  # instance_id to RigidBodyDef
        self.rig_bodies = {}  # name to b2Body for the 7 rig bodies
        self.static_bodies = []  # one static body per terrain collider
        self.joints = {}  # dump joint name to b2Joint
        self.joints_by_role = {}  # "hj" and "sj" to b2Joint, found by body-name pair
        self._cursor_target = None

        self._build_bodies()
        self._build_colliders()
        self._apply_mass_overrides()
        self._build_joints()


    def _b2_body_type(self, unity_type):
        from Box2D import b2_staticBody, b2_kinematicBody, b2_dynamicBody
        return {
            "Static": b2_staticBody,
            "Kinematic": b2_kinematicBody,
            "Dynamic": b2_dynamicBody,
        }[unity_type]

    def _build_bodies(self):
        for iid, rbd in self.dump.rigidbodies.items():
            body = self.b2world.CreateBody(
                type=self._b2_body_type(rbd.body_type),
                position=rbd.position,
                angle=rbd.rotation_deg * DEG2RAD,
                linearDamping=rbd.drag,
                angularDamping=rbd.angular_drag,
                fixedRotation=(rbd.constraints == "FreezeRotation"),
                bullet=False,
            )
            self.bodies[iid] = body
            self.body_defs[iid] = rbd
            if rbd.name in RIG_BODY_NAMES:
                self.rig_bodies[rbd.name] = body

    def _apply_mass_overrides(self):
        """stamp Unity's mass, inertia and centre of mass after fixtures are built, since CreateFixture recomputes mass from density"""
        from Box2D import b2_dynamicBody
        for iid, body in self.bodies.items():
            rbd = self.body_defs[iid]
            if body.type != b2_dynamicBody:
                continue
            md = body.massData
            md.mass = rbd.mass
            md.center = rbd.center_of_mass
            # Box2D's I is about the body origin and Unity's about the centre of mass, so apply the parallel axis theorem
            inertia = rbd.inertia
            # Hub, Cursor and other collider-less links dump inertia 0; Box2D treats I <= 0 as rotation locked, the opposite of Unity, which stalled the hj motor, so use a small positive value
            if inertia <= 0.0:
                inertia = 0.01
            # the integer inertia 1 on Slider, Handle and PoleMiddle is real: shrinking it to 0.01 broke the null settle (angle RMSE 0.026 to 7.227)
            md.I = inertia + rbd.mass * (rbd.center_of_mass[0] ** 2 + rbd.center_of_mass[1] ** 2)
            body.massData = md


    def _fixture_filter_kwargs(self, layer):
        cat = self.layer_filter.category(layer)
        mask = self.layer_filter.mask(layer)
        return dict(categoryBits=cat if cat else 0x0001, maskBits=mask)

    def _build_colliders(self):
        n_static_terrain = 0
        n_dynamic_fixtures = 0
        for c in self.dump.colliders:
            if not c.enabled:
                continue
            if c.is_trigger:
                # trigger volumes (ZeroGrav, Splashes, Teleporters, BatSpawner, GiftSpawn, hiker) are gameplay, not physics, so skip them
                continue

            filt = self._fixture_filter_kwargs(c.layer)

            if c.attached_rigidbody_id is not None:
                body = self.bodies.get(c.attached_rigidbody_id)
                if body is None:
                    continue
                self._add_fixture_to_body(body, c, filt)
                n_dynamic_fixtures += 1
            else:
                # static terrain: one static body per collider at its transform, like Unity's rigidbody-less colliders
                body = self.b2world.CreateStaticBody(
                    position=c.transform_position,
                    angle=c.transform_rotation_deg * DEG2RAD,
                )
                body.userData = c.name
                self.static_bodies.append(body)
                self._add_fixture_to_body(body, c, filt)
                n_static_terrain += 1
        self._n_static_terrain = n_static_terrain
        self._n_dynamic_fixtures = n_dynamic_fixtures

    def _add_fixture_to_body(self, body, c: ColliderDef, filt):
        from Box2D import b2_staticBody
        friction = c.friction
        restitution = c.bounciness

        if c.type == "PolygonCollider2D":
            for path in c.paths:
                pts = [((p[0] + c.offset[0]) * c.transform_scale[0],
                        (p[1] + c.offset[1]) * c.transform_scale[1]) for p in path]
                pts = dedup_loop(pts)
                if len(pts) < 3:
                    continue
                if body.type == b2_staticBody:
                    # hollow chain loops: the player only touches terrain from outside, and it avoids decomposing 100+ vertex polygons
                    body.CreateLoopFixture(vertices=pts, friction=friction,
                                           restitution=restitution, **filt)
                else:
                    if len(pts) > 8:
                        # Box2D 2.3 solid polygons allow 8 vertices, so fan-triangulate around the centroid; each triangle is convex and the outline is kept exactly
                        self._add_fan_triangulated(body, pts, friction, restitution, filt)
                    else:
                        body.CreatePolygonFixture(vertices=pts, density=c.density,
                                                  friction=friction, restitution=restitution, **filt)
        elif c.type == "BoxCollider2D":
            hx = (c.size[0] * c.transform_scale[0]) / 2.0
            hy = (c.size[1] * c.transform_scale[1]) / 2.0
            cx = c.offset[0] * c.transform_scale[0]
            cy = c.offset[1] * c.transform_scale[1]
            if body.type == b2_staticBody:
                loop = [(cx - hx, cy - hy), (cx + hx, cy - hy), (cx + hx, cy + hy), (cx - hx, cy + hy)]
                body.CreateLoopFixture(vertices=loop, friction=friction, restitution=restitution, **filt)
            else:
                body.CreatePolygonFixture(box=(hx, hy, (cx, cy), 0), density=c.density,
                                          friction=friction, restitution=restitution, **filt)
        elif c.type == "CircleCollider2D":
            r = c.radius * max(c.transform_scale)
            cx = c.offset[0] * c.transform_scale[0]
            cy = c.offset[1] * c.transform_scale[1]
            body.CreateCircleFixture(radius=r, pos=(cx, cy), density=c.density,
                                     friction=friction, restitution=restitution, **filt)

    def _add_fan_triangulated(self, body, pts, friction, restitution, filt):
        cx = sum(p[0] for p in pts) / len(pts)
        cy = sum(p[1] for p in pts) / len(pts)
        n = len(pts)
        for i in range(n):
            a, b = pts[i], pts[(i + 1) % n]
            tri = [(cx, cy), a, b]
            try:
                body.CreatePolygonFixture(vertices=tri, density=1.0,
                                          friction=friction, restitution=restitution, **filt)
            except Exception:
                continue


    def _build_joints(self):
        for j in self.dump.joints:
            bodyA = self.bodies.get(j.owner_body_id)
            bodyB = self.bodies.get(j.connected_body_id)
            if bodyA is None or bodyB is None:
                continue

            # skip only instanceId 64924, the FixedJoint2D double-locking Handle<->PoleMiddle on top of hinge 64918
            #
            # building both made Box2D fight itself (~54000 N reaction against 100-1000 elsewhere) and pinned hj at its 10000 cap
            # 64926 is also flagged _other but is the only joint holding Tip, so skipping by flag orphaned Tip and broke the servo's feedback
            if j.instance_id == 64924:
                continue

            if j.type == "HingeJoint2D":
                jd = b2RevoluteJointDef()
                jd.bodyA = bodyA
                jd.bodyB = bodyB
                jd.localAnchorA = j.anchor
                jd.localAnchorB = j.connected_anchor
                jd.collideConnected = j.enable_collision
                # referenceAngle makes this joint's zero match the dumped rest poses, since pybox2d can't set jointAngle and Saviour.Load sets body poses too
                jd.referenceAngle = (bodyB.angle - bodyA.angle)
                # hj is the Hub<->Slider hinge, so Player<->Hub keeps its dumped +-15 deg limits
                #
                # hj resets to -1109.8 deg and sweeps 100-140 deg, impossible under +-15 deg limits
                # only Hub<->Slider has the 10000 torque needed to swing the 52-mass pot
                jd.enableLimit = j.use_limits
                jd.lowerAngle = j.limits_min * DEG2RAD
                jd.upperAngle = j.limits_max * DEG2RAD
                jd.enableMotor = j.use_motor
                jd.motorSpeed = j.motor_speed * DEG2RAD  # deg/s to rad/s
                jd.maxMotorTorque = j.max_motor_torque
                joint = self.b2world.CreateJoint(jd)

            elif j.type == "SliderJoint2D":
                jd = b2PrismaticJointDef()
                jd.bodyA = bodyA
                jd.bodyB = bodyB
                jd.localAnchorA = j.anchor
                jd.localAnchorB = j.connected_anchor
                jd.collideConnected = j.enable_collision
                axis_angle = j.slider_angle * DEG2RAD
                jd.localAxisA = (math.cos(axis_angle), math.sin(axis_angle))
                jd.referenceAngle = (bodyB.angle - bodyA.angle)
                jd.enableLimit = j.use_limits
                jd.lowerTranslation = j.limits_min
                jd.upperTranslation = j.limits_max
                jd.enableMotor = j.use_motor
                jd.motorSpeed = j.motor_speed
                jd.maxMotorForce = j.max_motor_force
                joint = self.b2world.CreateJoint(jd)

            elif j.type == "FixedJoint2D":
                jd = b2WeldJointDef()
                jd.bodyA = bodyA
                jd.bodyB = bodyB
                jd.localAnchorA = j.anchor
                jd.localAnchorB = j.connected_anchor
                jd.collideConnected = j.enable_collision
                jd.referenceAngle = (bodyB.angle - bodyA.angle)
                joint = self.b2world.CreateJoint(jd)
            else:
                continue

            self.joints[j.name + f"_{j.instance_id}"] = joint
            # hj is the Hub<->Slider hinge the servo drives and sj the Slider<->Handle extension; Player<->Hub is a passive wobble brake left as dumped
            owner_name = self.body_defs.get(j.owner_body_id) and self.body_defs[j.owner_body_id].name
            conn_name = self.body_defs.get(j.connected_body_id) and self.body_defs[j.connected_body_id].name
            if j.type == "HingeJoint2D" and {owner_name, conn_name} == {"Hub", "Slider"}:
                self.joints_by_role["hj"] = joint
            elif j.type == "SliderJoint2D" and {owner_name, conn_name} == {"Slider", "Handle"}:
                self.joints_by_role["sj"] = joint


    def step(self):
        for iid, body in self.bodies.items():
            rbd = self.body_defs[iid]
            apply_gravity_scale_correction(body, self.b2world.gravity, rbd.gravity_scale)
        self.b2world.Step(self.dt, self.vel_iters, self.pos_iters)
        self.b2world.ClearForces()


    def set_rig_state(self, name_to_pose: dict):
        """name_to_pose maps body_name to (x, y, angle_deg); zeroes velocities"""
        for name, (x, y, angle_deg) in name_to_pose.items():
            body = self.rig_bodies.get(name)
            if body is None:
                continue
            body.position = (x, y)
            body.angle = angle_deg * DEG2RAD
            body.linearVelocity = (0, 0)
            body.angularVelocity = 0

    def set_all_motors_off(self):
        from Box2D import b2RevoluteJoint, b2PrismaticJoint
        for joint in self.joints.values():
            if isinstance(joint, b2RevoluteJoint):
                joint.motorEnabled = False
                joint.motorSpeed = 0
            elif isinstance(joint, b2PrismaticJoint):
                joint.motorEnabled = False
                joint.motorSpeed = 0

    def pot_body(self):
        return self.rig_bodies["Player"]

    def tip_body(self):
        return self.rig_bodies["Tip"]

    def set_cursor_target(self, x: float, y: float):
        """store the cursor target and snap the kinematic body there, without interpolation"""
        self._cursor_target = (x, y)
        cursor = self.rig_bodies.get("Cursor")
        if cursor is not None:
            cursor.position = (x, y)

    def set_spawn_state(self):
        """
        set the rig to the canonical spawn pose of Saviour.Load

            pot (-44.292595, -2.4218144), rotation 359.9106 deg
            tip offset (1.5641, -0.7729) from the pot, rotation 143.691 deg
            velocities zeroed, motors off
        Box2D can't set the -1109.8 deg multi-turn hinge reading, so the middle bodies use the dump's offsets from the pot instead
        """
        pot_pos = (-44.292595, -2.4218144)
        # use -0.0894 deg, not 359.9106: Box2D doesn't wrap body angles, and the extra turn made hj read ~-359.6 deg and slam the motor at zero input
        pot_rot_deg = 359.9106 - 360.0
        hammer_offset = (1.5641, -0.7729)
        hammer_rot_deg = 143.691

        dump_pot = self.dump.rigidbodies_by_name["Player"]
        delta = (pot_pos[0] - dump_pot.position[0], pot_pos[1] - dump_pot.position[1])

        pose = {
            "Player": (pot_pos[0], pot_pos[1], pot_rot_deg),
            "Tip": (pot_pos[0] + hammer_offset[0], pot_pos[1] + hammer_offset[1], hammer_rot_deg),
        }
        for name in ("Hub", "Slider", "Handle", "PoleMiddle"):
            rbd = self.dump.rigidbodies_by_name[name]
            pose[name] = (rbd.position[0] + delta[0], rbd.position[1] + delta[1], rbd.rotation_deg)

        self.set_rig_state(pose)

        # the cursor snaps to the tip on every reset, as in the game
        cursor = self.rig_bodies.get("Cursor")
        if cursor is not None:
            cursor.position = pose["Tip"][:2]
            cursor.linearVelocity = (0, 0)

        self.set_all_motors_off()

    def rig_snapshot(self):
        out = {}
        for name in RIG_BODY_NAMES:
            b = self.rig_bodies.get(name)
            if b is None:
                continue
            out[name] = {
                "position": (b.position.x, b.position.y),
                "angle_deg": b.angle * RAD2DEG,
                "linear_velocity": (b.linearVelocity.x, b.linearVelocity.y),
                "angular_velocity": b.angularVelocity,
            }
        return out


def build_world(dump_path: str = None) -> GOIWorld:
    dump = load_world_dump(dump_path)
    return GOIWorld(dump)

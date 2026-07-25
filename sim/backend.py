"""
in-process stand-in for the game socket, backed by the Box2D world and control layer

speaks the plugin's wire contract (HarmonyPatches.cs): send() for step and reset, recv() for the obs dict
the sim's joint readings get one additive offset, measured after the first reset, to match the game's absolute values
`done` is always False: trigger colliders like GiftSpawn are not built into the world
"""
from __future__ import annotations

import math

from Box2D import b2RayCastCallback, b2Vec2

from . import world as world_mod
from . import control as control_mod

DEG2RAD = math.pi / 180.0
RAD2DEG = 180.0 / math.pi

# plugin wire-contract constants (HarmonyPatches.cs)
TERRAIN_RAYS = 32
TERRAIN_RANGE = 12.0
FOVEA_HALF_DEG = 45.0
FOVEA_RAYS = 22
TIP_RAYS = 8
TIP_RANGE = 3.0
WEDGE_DEPTH = -0.05
POT_GROUND_RANGE = 1.4

# the plugin's SETTLE_FRAMES, not the 200-tick protocol in test_step_response.py
SETTLE_FRAMES = 30

# values the game reports at the canonical spawn pose
CANONICAL_HAMMER_ANGLE_DEG = -1109.8397
CANONICAL_HAMMER_EXT = -0.7706918


def _ray_offset(i: int) -> float:
    """port of HarmonyPatches.cs RayOffset(i), in radians relative to the terrain heading"""
    half = FOVEA_HALF_DEG * DEG2RAD
    if i < FOVEA_RAYS:
        return -half + (2.0 * half * i) / (FOVEA_RAYS - 1)
    rear = TERRAIN_RAYS - FOVEA_RAYS
    j = i - FOVEA_RAYS
    sweep = (2.0 * math.pi) - (2.0 * half)
    return half + sweep * ((j + 0.5) / rear)


class _ClosestStaticRayCast(b2RayCastCallback):
    """closest static fixture hit along a ray; skipping dynamic bodies also skips the rig, like the plugin"""

    def __init__(self):
        b2RayCastCallback.__init__(self)
        self.hit = False
        self.fraction = 1.0
        self.normal = (0.0, 1.0)

    def ReportFixture(self, fixture, point, normal, fraction):
        from Box2D import b2_staticBody
        if fixture.body.type != b2_staticBody:
            # skip dynamic fixtures without clipping, so a static surface behind still reports
            return -1.0
        if fraction < self.fraction or not self.hit:
            self.hit = True
            self.fraction = fraction
            nx, ny = (normal.x, normal.y) if hasattr(normal, "x") else (normal[0], normal[1])
            self.normal = (nx, ny)
        return fraction  # clip the search to the closest static hit so far


class SimBackend:
    """stand-in for environment.py's TCP transport, owning one GOIWorld and one HammerControl"""

    def __init__(self, dump_path: str = None, trackpad: bool = True):
        self._dump_path = dump_path
        self._world = world_mod.build_world(dump_path)
        self._control = control_mod.HammerControl(self._world, trackpad=trackpad,
                                                    dump_path=dump_path)
        self._game_time = 0.0
        self._max_height = -1e9
        self._pending_obs = None
        self._calibrated = False
        self._last_wedge_depth = 0.0


    def send(self, msg: dict):
        cmd = msg.get("cmd")
        if cmd == "reset":
            self._pending_obs = self._do_reset(msg)
        elif cmd == "step":
            self._pending_obs = self._do_step(
                float(msg.get("mouse_dx", 0.0)), float(msg.get("mouse_dy", 0.0)))
        else:
            raise ValueError(f"SimBackend: unknown cmd {cmd!r}")

    def recv(self) -> dict:
        if self._pending_obs is None:
            raise RuntimeError("SimBackend.recv() called with no pending obs "
                               "(call send() first)")
        obs = self._pending_obs
        self._pending_obs = None
        return obs


    def _place_rig(self, target_px: float, target_py: float):
        """move the canonical rest rig pose to (px, py), since world.py hardcodes the canonical position"""
        w = self._world
        pot_pos = (-44.292595, -2.4218144)
        pot_rot_deg = 359.9106 - 360.0
        hammer_offset = (1.5641, -0.7729)
        hammer_rot_deg = 143.691

        dump_pot = w.dump.rigidbodies_by_name["Player"]
        # shift the rig from the dump's rest pose to canonical, then on to the target
        canonical_delta = (pot_pos[0] - dump_pot.position[0], pot_pos[1] - dump_pot.position[1])
        target_delta = (target_px - dump_pot.position[0], target_py - dump_pot.position[1])
        shift = (target_delta[0] - canonical_delta[0], target_delta[1] - canonical_delta[1])

        pose = {
            "Player": (target_px, target_py, pot_rot_deg),
            "Tip": (target_px + hammer_offset[0], target_py + hammer_offset[1], hammer_rot_deg),
        }
        for name in ("Hub", "Slider", "Handle", "PoleMiddle"):
            rbd = w.dump.rigidbodies_by_name[name]
            cx = rbd.position[0] + canonical_delta[0] + shift[0]
            cy = rbd.position[1] + canonical_delta[1] + shift[1]
            pose[name] = (cx, cy, rbd.rotation_deg)

        w.set_rig_state(pose)
        cursor = w.rig_bodies.get("Cursor")
        if cursor is not None:
            cursor.position = pose["Tip"][:2]
            cursor.linearVelocity = (0, 0)
        w.set_all_motors_off()

    def _do_reset(self, msg: dict) -> dict:
        target_px = float(msg.get("px", -44.292595))
        target_py = float(msg.get("py", -2.4218144))
        # place px and py only, like the game's DoReset; pybox2d has no direct joint setter, so angle and ext are ignored
        self._place_rig(target_px, target_py)

        # fresh HammerControl each reset, like the game's reset, so stale state doesn't cross teleports
        self._control = control_mod.HammerControl(
            self._world, trackpad=self._control.trackpad,
            deadzone=self._control.deadzone,
            mouse_sensitivity=self._control.mouse_sensitivity,
            dump_path=self._dump_path)
        self._control.snap_cursor_to_hammer(reset_state=True)

        # SETTLE_FRAMES zero-input settle, as in the plugin
        for _ in range(SETTLE_FRAMES):
            self._control.tick(0.0, 0.0)
            self._world.step()
            self._control.after_step()
            self._game_time += self._world.dt

        self._control.snap_cursor_to_hammer(reset_state=False)

        # calibrate the angle and ext offsets once, after the first settle, like the game's fixed referenceAngle
        if not self._calibrated:
            self._control.calibrate_offsets(CANONICAL_HAMMER_ANGLE_DEG, CANONICAL_HAMMER_EXT)
            self._calibrated = True

        self._max_height = self._world.pot_body().position.y
        return self._serialise()


    def _do_step(self, mouse_dx: float, mouse_dy: float) -> dict:
        self._control.tick(mouse_dx, mouse_dy)
        self._world.step()
        self._control.after_step()
        self._game_time += self._world.dt
        pot_y = self._world.pot_body().position.y
        if pot_y > self._max_height:
            self._max_height = pot_y
        return self._serialise()


    def _raycast_closest_static(self, origin, angle_rad, max_range):
        p1 = b2Vec2(origin)
        p2 = b2Vec2((origin[0] + max_range * math.cos(angle_rad),
                      origin[1] + max_range * math.sin(angle_rad)))
        cb = _ClosestStaticRayCast()
        self._world.b2world.RayCast(cb, p1, p2)
        return cb

    def _sample_terrain(self):
        w = self._world
        hj = w.joints_by_role["hj"]
        pot = w.pot_body()
        origin = (pot.position.x, pot.position.y)
        # use the calibrated heading, as the plugin does, or the fan is rotated ~30 deg from the game's
        base_ang_deg = hj.angle * RAD2DEG + self._control.angle_offset_deg
        base_ang = base_ang_deg * DEG2RAD
        terrain = [1.0] * TERRAIN_RAYS
        normals = [0.5] * TERRAIN_RAYS
        for i in range(TERRAIN_RAYS):
            ang = base_ang + _ray_offset(i)
            cb = self._raycast_closest_static(origin, ang, TERRAIN_RANGE)
            if cb.hit:
                terrain[i] = cb.fraction
                nx, ny = cb.normal
                normals[i] = (ny + 1.0) * 0.5
        return terrain, normals, base_ang_deg

    def _sample_tip(self, base_ang_deg):
        w = self._world
        tip = w.tip_body()
        origin = (tip.position.x, tip.position.y)
        base_ang = base_ang_deg * DEG2RAD
        rays = [1.0] * TIP_RAYS
        for i in range(TIP_RAYS):
            ang = base_ang + (2.0 * math.pi * i) / TIP_RAYS
            cb = self._raycast_closest_static(origin, ang, TIP_RANGE)
            if cb.hit:
                rays[i] = cb.fraction
        return rays

    def _pot_grounded(self):
        w = self._world
        pot = w.pot_body()
        origin = (pot.position.x, pot.position.y)
        cb = self._raycast_closest_static(origin, -math.pi / 2.0, POT_GROUND_RANGE)
        return bool(cb.hit)


    def _hammer_wedge_and_touch(self):
        """
        port of IsHammerWedged that only detects touching: pybox2d exposes no penetration depth

        wedge_depth is 0.0 on any tip contact, so hammer_stuck never fires; hammer_touching is exact
        """
        w = self._world
        tip = w.tip_body()
        rig_bodies = set(id(b) for b in w.rig_bodies.values())
        touching = False
        from Box2D import b2_staticBody
        for contact in tip.contacts:
            c = contact.contact
            if not c.touching:
                continue
            fa, fb = c.fixtureA, c.fixtureB
            other = fb if fa.body is tip else fa
            if id(other.body) in rig_bodies:
                continue
            if other.body.type != b2_staticBody:
                continue
            touching = True
        wedge_depth = 0.0 if touching else 0.0
        stuck = wedge_depth < WEDGE_DEPTH
        return stuck, wedge_depth, touching


    def _serialise(self) -> dict:
        w = self._world
        pot = w.pot_body()
        tip = w.tip_body()
        hj = w.joints_by_role["hj"]
        sj = w.joints_by_role["sj"]

        hammer_angle = hj.angle * RAD2DEG + self._control.angle_offset_deg
        hammer_angvel = hj.speed * RAD2DEG
        hammer_ext = sj.translation + self._control.ext_offset
        hammer_ext_vel = sj.speed

        terrain, normals, base_ang_deg = self._sample_terrain()
        tip_rays = self._sample_tip(base_ang_deg)
        pot_grounded = self._pot_grounded()
        stuck, wedge_depth, touching = self._hammer_wedge_and_touch()
        self._last_wedge_depth = wedge_depth

        return {
            "px": pot.position.x,
            "py": pot.position.y,
            "vx": pot.linearVelocity.x,
            "vy": pot.linearVelocity.y,
            "tip_x": tip.position.x,
            "tip_y": tip.position.y,
            "hammer_angle": hammer_angle,
            "hammer_angvel": hammer_angvel,
            "hammer_ext": hammer_ext,
            "hammer_ext_vel": hammer_ext_vel,
            "game_time": self._game_time,
            "max_height": self._max_height,
            # GiftSpawn is not built into the world, so completion can't be checked here
            "done": False,
            "hammer_stuck": stuck,
            "wedge_depth": wedge_depth,
            "hammer_touching": touching,
            "pot_grounded": pot_grounded,
            "terrain": terrain,
            "terrain_normal": normals,
            "tip_rays": tip_rays,
        }

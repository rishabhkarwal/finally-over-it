"""
hammer control layer on the Box2D world, a port of PlayerControl.FixedUpdate at 1/120 s

per tick: raw axis, sensitivity, curve, 0.5 lerp smoothing, mouseVelocityAverage, cursor target, 3.5 unit reach clamp, extrapolation bias, kinematic cursor move, hinge error, motor speeds
the hinge law is in degrees and converts to rad/s once, where motorSpeed is written; the slider law is in world units
reactionTorque is read at the start of a tick from the last Step, the same timing as Unity's sj.reactionTorque; it stays under the 5000 floor in these tests, so its exact fidelity doesn't matter here
snap_cursor_to_hammer() must run on every reset before the first tick, or the first cursor error is bogus
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

DEG2RAD = math.pi / 180.0
RAD2DEG = 180.0 / math.pi

MOUSE_LERP = 0.5
MVA_SCALE = 0.1
MVA_FLOOR = 0.001
MVA_LERP = 0.05
MVA_BIAS = 0.005
CURSOR_REACH = 3.5              # units, from the pot (PlayerControl.transform.position)
EXTRAP_NET_SCALE = 0.05 * 10.0  # 0.5
EXTRAP_MVA_THRESH = 0.2
HINGE_RESHAPE_BREAK = 2.0  # |num4| breakpoint between num4/2 and num4**2
ANGLE_EPSILON = 1.0
HINGE_GAIN = 3.0
HINGE_CLAMP = 800.0              # deg/s
DEADZONE_EXPONENT = 2.0
SLIDER_GAIN_CONST = 16.0
SLIDER_GAIN_TORQUE_SCALE = 0.001
SLIDER_GAIN_FLOOR = 5.0
SLIDER_COSINE_EXPONENT = 4
SLIDER_CLAMP = 50.0

# dumped primitive fields: deadzone=0.02, mouseSensitivity=2.4, trackpad=true, angleEpsilon=1; posEpsilon=0.01 is unused
DEFAULT_DEADZONE = 0.02
DEFAULT_SENSITIVITY = 2.4


def _delta_angle_deg(current, target):
    """Unity Mathf.DeltaAngle: shortest signed target - current, wrapped to (-180, 180]"""
    diff = (target - current) % 360.0
    if diff > 180.0:
        diff -= 360.0
    return diff


def _load_curve_samples(dump_path=None):
    if dump_path is None:
        dump_path = os.path.join(os.path.dirname(__file__), "world_dump.json")
    with open(dump_path, encoding="utf-8-sig") as f:
        d = json.load(f)
    pc = d["playerControl"]
    curves = {}
    for name in ("mouseCurve", "trackpadCurve", "stickCurve"):
        c = pc["curves"][name]
        curves[name] = list(c["samples"])  # 301 dense samples, Evaluate(0.00..3.00) in steps of 0.01
    return curves


class Curve:
    """evaluate a dumped 301-sample table over [0, 3] in steps of 0.01, clamped outside; keyframe tangents are ignored as the samples are ground truth"""

    def __init__(self, samples):
        self.samples = samples
        self.n = len(samples)
        self.step = 0.01
        self.domain_max = self.step * (self.n - 1)

    def evaluate(self, x):
        if x <= 0.0:
            return self.samples[0]
        if x >= self.domain_max:
            return self.samples[-1]
        f = x / self.step
        i0 = int(f)
        i1 = min(i0 + 1, self.n - 1)
        frac = f - i0
        return self.samples[i0] * (1.0 - frac) + self.samples[i1] * frac


@dataclass
class ControlState:
    """per-instance control state, mirroring PlayerControl's FixedUpdate fields"""
    mouse_input: tuple = (0.0, 0.0)  # this step's processed mouse axis
    old_mouse: tuple = (0.0, 0.0)  # previous step's mouse_input
    mouse_velocity_average: float = 0.0
    old_angle: float = 0.0                # feeds only the dead D-term
    prev_reaction_torque: float = 0.0     # previous tick's slider joint reaction torque


class HammerControl:
    """
    per-tick control law for the cursor body and the hinge and slider motors of a GOIWorld

    constructor args mirror the dumped PlayerControl.primitiveFields, with `trackpad` exposed rather than fixed to the capture's value
    """

    def __init__(self, world, trackpad: bool = True,
                 deadzone: float = DEFAULT_DEADZONE,
                 mouse_sensitivity: float = DEFAULT_SENSITIVITY,
                 dump_path: str = None):
        self.world = world
        self.deadzone = deadzone
        self.mouse_sensitivity = mouse_sensitivity
        self.dt = world.dt
        self.inv_dt = 1.0 / world.dt

        curves = _load_curve_samples(dump_path)
        self.trackpad = trackpad
        self.curve = Curve(curves["trackpadCurve"] if trackpad else curves["mouseCurve"])

        self.state = ControlState()

        # reporting offset only: Box2D derives joint.angle from body angles, so it can't carry Unity's -1109.8 deg multi-turn reading; 0 means compare relative motion only
        self.angle_offset_deg = 0.0
        self.ext_offset = 0.0

        # bearing offset for the servo law, so current_deg - hinge_angle_deg is 0 at the snapped rest pose like the game's referenceAngle
        #
        # without it the frames sat ~26 deg apart at spawn and the reshape pinned the motor at the +-800 deg/s clamp with zero input
        self.bearing_ref_offset_deg = 0.0


    def snap_cursor_to_hammer(self, reset_state: bool = True):
        """
        set cursor.position to the hammer tip; must run before the first tick after a reset

        reset_state=True zeroes the control state, as a real reset does
        pass False when re-snapping after a null settle: the game carries the settled mva (~0.101) into the first input tick, and zeroing it gave a slow start for ~20 ticks
        """
        world = self.world
        tip = world.tip_body()
        pot = world.pot_body()
        cursor = world.rig_bodies.get("Cursor")
        if cursor is not None:
            cursor.position = (tip.position.x, tip.position.y)
            cursor.linearVelocity = (0.0, 0.0)
        if reset_state:
            self.state = ControlState()  # zero mouseInput, oldMouse, MVA, oldAngle and reactionTorque

        # calibrate the bearing reference here: with the cursor on the tip, num4 must be 0 by construction
        hub = world.rig_bodies["Hub"]
        hj = world.joints_by_role["hj"]
        # hj is the Hub<->Slider hinge, owned by Hub, so this is Hub's position rather than the pot's or the anchor's
        hinge_pos = (hub.position.x, hub.position.y)
        mw = (cursor.position.x, cursor.position.y) if cursor is not None else hinge_pos
        vector7 = (hinge_pos[0] - mw[0], hinge_pos[1] - mw[1])
        raw_bearing_deg = RAD2DEG * math.atan2(vector7[1], vector7[0]) - 180.0
        hinge_angle_deg = hj.angle * RAD2DEG
        self.bearing_ref_offset_deg = raw_bearing_deg - hinge_angle_deg

    def calibrate_offsets(self, game_angle_deg: float, game_ext: float):
        """
        measure the constant angle and ext offset to the game's readings at a matched rest state

        reporting only: call once after a reset and settle, never per case, so a real transient isn't masked
        """
        hj = self.world.joints_by_role["hj"]
        sj = self.world.joints_by_role["sj"]
        self.angle_offset_deg = game_angle_deg - hj.angle * RAD2DEG
        self.ext_offset = game_ext - sj.translation


    def tick(self, mouse_dx: float, mouse_dy: float):
        """run one 1/120 s control step; call before world.step() so the motors are set for that solve, as FixedUpdate does"""
        world = self.world
        hj = world.joints_by_role["hj"]
        sj = world.joints_by_role["sj"]
        cursor = world.rig_bodies["Cursor"]
        tip = world.tip_body()
        pot = world.pot_body()
        hub = world.rig_bodies["Hub"]
        st = self.state

        # step 1: raw axis, sensitivity, curve, 0.5 lerp smoothing
        raw = (mouse_dx * self.mouse_sensitivity, mouse_dy * self.mouse_sensitivity)
        mag = math.hypot(raw[0], raw[1])
        curve_val = self.curve.evaluate(mag)
        shaped = (raw[0] * curve_val, raw[1] * curve_val)
        mouse_input = (
            st.old_mouse[0] + (shaped[0] - st.old_mouse[0]) * MOUSE_LERP,
            st.old_mouse[1] + (shaped[1] - st.old_mouse[1]) * MOUSE_LERP,
        )
        # stick input and pause or skip gating are not used: this harness is mouse-only with live input
        mw = (cursor.position.x, cursor.position.y)

        # step 3: mouseVelocityAverage recurrence
        mva_sample = max(MVA_SCALE * math.hypot(*mouse_input), MVA_FLOOR)
        mva = st.mouse_velocity_average + (mva_sample - st.mouse_velocity_average) * MVA_LERP
        mva += MVA_BIAS

        target = (mw[0] + mouse_input[0] * mva, mw[1] + mouse_input[1] * mva)

        # step 3b: reach clamp from the pot
        anchor = (pot.position.x, pot.position.y)
        dx, dy = target[0] - anchor[0], target[1] - anchor[1]
        dist = math.hypot(dx, dy)
        if dist > CURSOR_REACH:
            scale = CURSOR_REACH / dist
            target = (anchor[0] + dx * scale, anchor[1] + dy * scale)

        # step 3c: extrapolation bias and shared num and num2
        tip_pos = (tip.position.x, tip.position.y)
        vector5 = (tip_pos[0] - mw[0], tip_pos[1] - mw[1])
        # Unity's hj.transform.position is the Hub, not the pot; only the 3.5 unit reach clamp above measures from the pot
        hinge_pos = (hub.position.x, hub.position.y)
        lhs_raw = (tip_pos[0] - hinge_pos[0], tip_pos[1] - hinge_pos[1])
        lhs_mag = math.hypot(*lhs_raw) or 1e-9
        lhs = (lhs_raw[0] / lhs_mag, lhs_raw[1] / lhs_mag)
        v5_mag = math.hypot(*vector5)
        if v5_mag > 1e-9:
            v5n = (vector5[0] / v5_mag, vector5[1] / v5_mag)
            num2 = lhs[0] * v5n[0] + lhs[1] * v5n[1]
        else:
            num2 = 0.0
        num = v5_mag * num2  # signed extension error, shared with the slider law below

        bias_gate = min(max(EXTRAP_MVA_THRESH - min(mva, EXTRAP_MVA_THRESH), 0.0), EXTRAP_MVA_THRESH)
        target = (
            target[0] + EXTRAP_NET_SCALE * vector5[0] * bias_gate,
            target[1] + EXTRAP_NET_SCALE * vector5[1] * bias_gate,
        )

        # step 3d: set the cursor velocity to (target - pos) / dt so Step() lands it on target, like MovePosition on a kinematic body; teleporting skips contacts
        pre_move_pos = cursor.position
        cursor.linearVelocity = ((target[0] - pre_move_pos[0]) / self.dt,
                                  (target[1] - pre_move_pos[1]) / self.dt)

        st.old_mouse = mouse_input
        st.mouse_input = mouse_input
        st.mouse_velocity_average = mva

        # servo law for hinge and slider, every tick
        vector7 = (hinge_pos[0] - mw[0], hinge_pos[1] - mw[1])
        current_deg = (RAD2DEG * math.atan2(vector7[1], vector7[0]) - 180.0
                       - self.bearing_ref_offset_deg)
        hinge_angle_deg = hj.angle * RAD2DEG
        num4 = -_delta_angle_deg(current_deg, hinge_angle_deg)
        # nonlinear reshape: sign(x) * max(|x/2|, x^2)
        ax = abs(num4)
        reshaped_mag = max(ax / 2.0, ax * ax)
        num4 = math.copysign(reshaped_mag, num4) if num4 != 0.0 else 0.0
        # angleEpsilon soft-gate
        gate = min(max(abs(num4) / ANGLE_EPSILON, 0.0), 1.0)
        num4 *= gate

        vector7_mag = math.hypot(*vector7)
        deadzone_gate = min(max(vector7_mag / self.deadzone, 0.0), 1.0) ** DEADZONE_EXPONENT
        hinge_motor_speed_deg = max(-HINGE_CLAMP, min(HINGE_CLAMP, num4 * HINGE_GAIN * deadzone_gate))

        # reactionTorque from the previous Step, stashed by after_step(); inv_dt is 120
        reaction_torque = st.prev_reaction_torque
        num5 = SLIDER_GAIN_CONST - max(reaction_torque * SLIDER_GAIN_TORQUE_SCALE, SLIDER_GAIN_FLOOR)
        num6 = num2 ** SLIDER_COSINE_EXPONENT  # even power, so always in [0, 1]
        slider_motor_speed = max(-SLIDER_CLAMP, min(SLIDER_CLAMP, -num * abs(num) * num5 * num6))

        hj.motorEnabled = True
        # hj is the Hub<->Slider hinge (maxMotorTorque 10000); Player<->Hub keeps its 100 torque as a passive wobble brake
        hj.maxMotorTorque = 10000.0
        hj.motorSpeed = hinge_motor_speed_deg * DEG2RAD  # deg/s to rad/s, once

        sj.motorEnabled = True
        sj.maxMotorForce = 10000.0
        sj.motorSpeed = slider_motor_speed  # already world units/s, no conversion

        st.old_angle = num4

        _tr = getattr(self, "_trace_fh", None)
        if _tr is not None:
            _tr.write("%d %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g\n" % (
                self._trace_t, mag, v5_mag, vector7_mag, dist, lhs_mag, current_deg,
                num, num2, num4,
                hinge_motor_speed_deg * DEG2RAD, slider_motor_speed))
            self._trace_t += 1

    def after_step(self):
        """call after world.step(); stash the slider reaction torque so the next tick reads it as previous-step data, like Unity"""
        sj = self.world.joints_by_role["sj"]
        self.state.prev_reaction_torque = sj.GetReactionTorque(self.inv_dt)

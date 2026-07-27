// line-for-line port of sim/control.py's HammerControl: tick() sets the motors before GOIWorld::step(), after_step() stashes the reaction torque
//
// Python runs the law in float64 and Box2D stores float32, so every intermediate is double and casts to float only at the Box2D writes
// float math would drift from Python at the ULP level, and the stiff solver amplifies that over a climb
#pragma once
#include "goi_world.hpp"
#include "../third_party/json.hpp"
#include <cmath>
#include <fstream>
#include <vector>

namespace goi {

// constants from sim/control.py
static const double DEG2RAD = M_PI / 180.0;
static const double RAD2DEG = 180.0 / M_PI;
static const double MOUSE_LERP = 0.5;
static const double MVA_SCALE = 0.1;
static const double MVA_FLOOR = 0.001;
static const double MVA_LERP = 0.05;
static const double MVA_BIAS = 0.005;
static const double CURSOR_REACH = 3.5;
static const double EXTRAP_NET_SCALE = 0.05 * 10.0;  // = 0.5
static const double EXTRAP_MVA_THRESH = 0.2;
static const double ANGLE_EPSILON = 1.0;
static const double HINGE_GAIN = 3.0;
static const double HINGE_CLAMP = 800.0;   // deg/s
static const double DEADZONE_EXPONENT = 2.0;
static const double SLIDER_GAIN_CONST = 16.0;
static const double SLIDER_GAIN_TORQUE_SCALE = 0.001;
static const double SLIDER_GAIN_FLOOR = 5.0;
static const int    SLIDER_COSINE_EXPONENT = 4;
static const double SLIDER_CLAMP = 50.0;
static const double DEFAULT_DEADZONE = 0.02;
static const double DEFAULT_SENSITIVITY = 2.4;

// Unity Mathf.DeltaAngle: shortest signed target - current, wrapped to (-180, 180]; Python's % 360.0 is floored, always >= 0
static inline double delta_angle_deg(double current, double target) {
    double diff = std::fmod(target - current, 360.0);
    if (diff < 0.0) diff += 360.0;  // match Python's floored modulo
    if (diff > 180.0) diff -= 360.0;
    return diff;
}

// dense 301-sample curve over [0, 3] in steps of 0.01, clamped outside, as control.py's Curve.evaluate
struct Curve {
    std::vector<double> samples;
    int n = 0;
    void set(const std::vector<double>& s) { samples = s; n = (int)s.size(); }
    double evaluate(double x) const {
        // index = x / 0.01
        double fidx = x / 0.01;
        if (fidx <= 0.0) return samples[0];
        if (fidx >= (double)(n - 1)) return samples[n - 1];
        int i0 = (int)fidx;
        int i1 = i0 + 1;
        double frac = fidx - (double)i0;
        return samples[i0] * (1.0 - frac) + samples[i1] * frac;
    }
};

struct ControlState {
    double mouse_input_x = 0.0, mouse_input_y = 0.0;
    double old_mouse_x = 0.0, old_mouse_y = 0.0;
    double mouse_velocity_average = 0.0;
    double old_angle = 0.0;
    double prev_reaction_torque = 0.0;
};

class HammerControl {
public:
    GOIWorld* w;
    double deadzone, mouse_sensitivity, dt, inv_dt;
    Curve curve;
    ControlState state;
    double bearing_ref_offset_deg = 0.0;
    // reporting offsets added to the raw joint readings so hammer_angle, ext and the ray fan match the game; set once per install
    double angle_offset_deg = 0.0;
    double ext_offset = 0.0;

    // measure the offset to the game's joint readings at a matched rest state; call once after the first reset and settle
    void calibrate_offsets(double game_angle_deg, double game_ext) {
        angle_offset_deg = game_angle_deg - (double)w->hj->GetJointAngle() * RAD2DEG;
        ext_offset = game_ext - (double)w->sj->GetJointTranslation();
    }

    // trackpad picks trackpadCurve over mouseCurve
    HammerControl(GOIWorld* world, const std::string& spec_path)
        : w(world) {
        dt = (double)w->dt;
        inv_dt = 1.0 / dt;
        std::ifstream f(spec_path);
        nlohmann::json spec; f >> spec;
        const auto& c = spec["control"];
        deadzone = c.value("deadzone", DEFAULT_DEADZONE);
        mouse_sensitivity = c.value("mouseSensitivity", DEFAULT_SENSITIVITY);
        bool trackpad = c.value("trackpad", true);
        const auto& tbl = c["curves"][trackpad ? "trackpadCurve" : "mouseCurve"];
        std::vector<double> s;
        for (const auto& v : tbl) s.push_back((double)v);
        curve.set(s);
    }

    // snap the cursor onto the tip and calibrate bearing_ref_offset_deg at rest
    void snap_cursor_to_hammer(bool reset_state = true) {
        b2Vec2 tp = w->tip->GetPosition();
        w->cursor->SetTransform(tp, w->cursor->GetAngle());
        w->cursor->SetLinearVelocity(b2Vec2(0.0f, 0.0f));
        if (reset_state) state = ControlState();

        // num4 is 0 here by construction, with the cursor on the tip
        b2Vec2 hubp = w->hub->GetPosition();
        b2Vec2 cp = w->cursor->GetPosition();
        double v7x = (double)hubp.x - (double)cp.x;
        double v7y = (double)hubp.y - (double)cp.y;
        double raw_bearing_deg = RAD2DEG * std::atan2(v7y, v7x) - 180.0;
        double hinge_angle_deg = (double)w->hj->GetJointAngle() * RAD2DEG;
        bearing_ref_offset_deg = raw_bearing_deg - hinge_angle_deg;
    }

    // one 1/120 s control step; call before GOIWorld::step()
    void tick(double mouse_dx, double mouse_dy) {
        ControlState& st = state;
        b2RevoluteJoint* hj = w->hj;
        b2PrismaticJoint* sj = w->sj;

        // step 1: raw axis, sensitivity, curve, 0.5 lerp smoothing
        double raw_x = mouse_dx * mouse_sensitivity;
        double raw_y = mouse_dy * mouse_sensitivity;
        double mag = std::hypot(raw_x, raw_y);
        double curve_val = curve.evaluate(mag);
        double shaped_x = raw_x * curve_val;
        double shaped_y = raw_y * curve_val;
        double mi_x = st.old_mouse_x + (shaped_x - st.old_mouse_x) * MOUSE_LERP;
        double mi_y = st.old_mouse_y + (shaped_y - st.old_mouse_y) * MOUSE_LERP;

        // step 2: mw = cursor.position
        b2Vec2 cpos = w->cursor->GetPosition();
        double mw_x = (double)cpos.x, mw_y = (double)cpos.y;

        // step 3: mouseVelocityAverage recurrence
        double mva_sample = std::max(MVA_SCALE * std::hypot(mi_x, mi_y), MVA_FLOOR);
        double mva = st.mouse_velocity_average
                   + (mva_sample - st.mouse_velocity_average) * MVA_LERP;
        mva += MVA_BIAS;

        double target_x = mw_x + mi_x * mva;
        double target_y = mw_y + mi_y * mva;

        // step 3b: reach clamp from the pot
        b2Vec2 ppos = w->pot->GetPosition();
        double anchor_x = (double)ppos.x, anchor_y = (double)ppos.y;
        double dx = target_x - anchor_x, dy = target_y - anchor_y;
        double dist = std::hypot(dx, dy);
        if (dist > CURSOR_REACH) {
            double scale = CURSOR_REACH / dist;
            target_x = anchor_x + dx * scale;
            target_y = anchor_y + dy * scale;
        }

        // step 3c: extrapolation bias and shared num and num2
        b2Vec2 tpos = w->tip->GetPosition();
        double tip_x = (double)tpos.x, tip_y = (double)tpos.y;
        double v5_x = tip_x - mw_x, v5_y = tip_y - mw_y;
        b2Vec2 hubp = w->hub->GetPosition();
        double hinge_x = (double)hubp.x, hinge_y = (double)hubp.y;
        double lhs_rx = tip_x - hinge_x, lhs_ry = tip_y - hinge_y;
        double lhs_mag = std::hypot(lhs_rx, lhs_ry);
        if (lhs_mag == 0.0) lhs_mag = 1e-9;
        double lhs_x = lhs_rx / lhs_mag, lhs_y = lhs_ry / lhs_mag;
        double v5_mag = std::hypot(v5_x, v5_y);
        double num2;
        if (v5_mag > 1e-9) {
            double v5n_x = v5_x / v5_mag, v5n_y = v5_y / v5_mag;
            num2 = lhs_x * v5n_x + lhs_y * v5n_y;
        } else {
            num2 = 0.0;
        }
        double num = v5_mag * num2;  // signed extension error, shared with the slider

        double bias_gate = std::min(
            std::max(EXTRAP_MVA_THRESH - std::min(mva, EXTRAP_MVA_THRESH), 0.0),
            EXTRAP_MVA_THRESH);
        target_x += EXTRAP_NET_SCALE * v5_x * bias_gate;
        target_y += EXTRAP_NET_SCALE * v5_y * bias_gate;

        // step 3d: kinematic drive like MovePosition, v = (target - pos) / dt with pos before the move
        double vx = (target_x - mw_x) / dt;
        double vy = (target_y - mw_y) / dt;
        w->cursor->SetLinearVelocity(b2Vec2((float)vx, (float)vy));

        st.old_mouse_x = mi_x; st.old_mouse_y = mi_y;
        st.mouse_input_x = mi_x; st.mouse_input_y = mi_y;
        st.mouse_velocity_average = mva;

        // servo law for hinge and slider, every tick
        double v7_x = hinge_x - mw_x, v7_y = hinge_y - mw_y;
        double current_deg = RAD2DEG * std::atan2(v7_y, v7_x) - 180.0
                           - bearing_ref_offset_deg;
        double hinge_angle_deg = (double)hj->GetJointAngle() * RAD2DEG;
        double num4 = -delta_angle_deg(current_deg, hinge_angle_deg);
        // nonlinear reshape: sign(x) * max(|x/2|, x^2)
        double ax = std::fabs(num4);
        double reshaped_mag = std::max(ax / 2.0, ax * ax);
        num4 = (num4 != 0.0) ? std::copysign(reshaped_mag, num4) : 0.0;
        // angleEpsilon soft-gate
        double gate = std::min(std::max(std::fabs(num4) / ANGLE_EPSILON, 0.0), 1.0);
        num4 *= gate;

        double v7_mag = std::hypot(v7_x, v7_y);
        double dz = std::min(std::max(v7_mag / deadzone, 0.0), 1.0);
        double deadzone_gate = std::pow(dz, DEADZONE_EXPONENT);
        double hinge_motor_speed_deg = std::max(-HINGE_CLAMP,
            std::min(HINGE_CLAMP, num4 * HINGE_GAIN * deadzone_gate));

        // reactionTorque from the previous step, stashed by after_step
        double reaction_torque = st.prev_reaction_torque;
        double num5 = SLIDER_GAIN_CONST
                    - std::max(reaction_torque * SLIDER_GAIN_TORQUE_SCALE, SLIDER_GAIN_FLOOR);
        double num6 = std::pow(num2, SLIDER_COSINE_EXPONENT);  // even power, so in [0, 1]
        double slider_motor_speed = std::max(-SLIDER_CLAMP,
            std::min(SLIDER_CLAMP, -num * std::fabs(num) * num5 * num6));

        hj->EnableMotor(true);
        hj->SetMaxMotorTorque(10000.0f);
        hj->SetMotorSpeed((float)(hinge_motor_speed_deg * DEG2RAD));  // deg/s to rad/s, once

        sj->EnableMotor(true);
        sj->SetMaxMotorForce(10000.0f);
        sj->SetMotorSpeed((float)slider_motor_speed);  // already world units/s

        st.old_angle = num4;

#ifdef GOI_CTL_TRACE
        if (trace) {
            fprintf(trace,
                "%d %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g\n",
                trace_t++, mag, v5_mag, v7_mag, dist, lhs_mag, current_deg,
                num, num2, num4,
                hinge_motor_speed_deg * DEG2RAD, slider_motor_speed);
        }
#endif
    }
    FILE* trace = nullptr;
    int trace_t = 0;

    // call after GOIWorld::step(): stash the slider reaction torque for the next tick
    void after_step() {
        state.prev_reaction_torque = (double)w->sj->GetReactionTorque((float)inv_dt);
    }
};

}  // namespace goi

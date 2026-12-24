#pragma once

#include "curve.hpp"

#include <cmath>
#include <cstdint>

// PlayerControl.FixedUpdate as the game's Mono JIT runs it: the IL stack holds doubles, and a value rounds to float32
// only where IL stores it (stloc, stfld, starg) or passes it to a float32 parameter
namespace goi {

struct Vec2 {
    float x;
    float y;
};

struct Vec3 {
    float x;
    float y;
    float z;
};

namespace mono {

inline float r4(double x) {
    return static_cast<float>(x);
}

inline Vec2 mul(Vec2 a, float d) {
    return {r4(double(a.x) * d), r4(double(a.y) * d)};
}

inline Vec2 div(Vec2 a, float d) {
    return {r4(double(a.x) / d), r4(double(a.y) / d)};
}

inline Vec2 add(Vec2 a, Vec2 b) {
    return {r4(double(a.x) + b.x), r4(double(a.y) + b.y)};
}

inline Vec2 sub(Vec2 a, Vec2 b) {
    return {r4(double(a.x) - b.x), r4(double(a.y) - b.y)};
}

inline Vec2 xy(Vec3 v) {
    return {v.x, v.y};
}

inline float sqrt(float f) {
    return r4(std::sqrt(double(f)));
}

inline float sqr_magnitude(Vec2 v) {
    return r4(double(v.x) * v.x + double(v.y) * v.y);
}

inline float magnitude(Vec2 v) {
    return mono::sqrt(sqr_magnitude(v));
}

inline Vec2 normalized(Vec2 v) {
    const float m = magnitude(v);
    return m > 1e-5f ? div(v, m) : Vec2{0.0f, 0.0f};
}

// Vector3.normalized taken back to Vector2 by the implicit conversion
inline Vec2 normalized_xy(Vec3 v) {
    const float m = mono::sqrt(r4(double(v.x) * v.x + double(v.y) * v.y + double(v.z) * v.z));
    return m > 1e-5f ? Vec2{r4(double(v.x) / m), r4(double(v.y) / m)} : Vec2{0.0f, 0.0f};
}

inline float clamp(float v, float lo, float hi) {
    if (v < lo) {
        return lo;
    }
    return v > hi ? hi : v;
}

inline float clamp01(float v) {
    return clamp(v, 0.0f, 1.0f);
}

inline float max(float a, float b) {
    return !(a > b) ? b : a;
}

inline float min(float a, float b) {
    return !(a < b) ? b : a;
}

inline float sign(float f) {
    return !(f >= 0.0f) ? -1.0f : 1.0f;
}

inline float lerp(float a, float b, float t) {
    return r4(double(a) + (double(b) - a) * clamp01(t));
}

inline Vec2 lerp(Vec2 a, Vec2 b, float t) {
    t = clamp01(t);
    return {r4(double(a.x) + (double(b.x) - a.x) * t), r4(double(a.y) + (double(b.y) - a.y) * t)};
}

inline float repeat(float t, float length) {
    const float fl = r4(std::floor(double(r4(double(t) / length))));
    return clamp(r4(double(t) - double(fl) * length), 0.0f, length);
}

inline float delta_angle(float current, float target) {
    float n = repeat(r4(double(target) - current), 360.0f);
    if (n > 180.0f) {
        n = r4(double(n) - 360.0f);
    }
    return n;
}

inline float atan2(float y, float x) {
    return r4(std::atan2(double(y), double(x)));
}

// Mathf.Pow(f, 2) and Mathf.Pow(f, 4): the same bits as std::pow for every float32 in [-2, 2] on ARM and x86_64
inline float square(float f) {
    return r4(double(f) * f);
}

inline float fourth(float f) {
    return r4((double(f) * f) * (double(f) * f));
}

} // namespace mono

struct PlayerControl {
    bool mouse_snap;
    bool trackpad;
    int32_t inputs_to_skip;
    float mouse_sensitivity;
    float pause_input_timer;
    float mouse_velocity_average;
    float old_angle;
    float deadzone;
    float angle_epsilon;
    Vec2 mouse_input;
    Vec2 old_mouse;
    Vec2 mw;
    Curve mouse_curve;
    Curve trackpad_curve;
};

// what FixedUpdate reads from the world: Transform and Rigidbody2D positions and the joints' state
struct PlayerView {
    float fixed_delta_time;
    Vec3 tip;
    Vec3 hinge;
    Vec3 body;
    Vec2 cursor;
    float reference_angle;
    float joint_angle;
    float slider_reaction_torque;
};

// a tip snap comes first and its velocity wakes the cursor; moved is false on a mouse-snap step
struct PlayerCommand {
    bool snapped;
    Vec2 snap_target;
    bool moved;
    Vec2 move_target;
    Vec2 velocity;
    float hinge_speed;
    float slider_speed;
};

// the sticks read 0 in our action space, so their branch never replaces mouseInput and is left out
inline PlayerCommand fixed_update(PlayerControl &pc, const PlayerView &w, float mouse_x, float mouse_y) {
    using namespace mono;
    PlayerCommand cmd{};
    float num = 0.0f;
    float num2 = 0.0f;
    if (pc.mouse_snap) {
        pc.mouse_snap = false;
    } else {
        pc.old_mouse = pc.mouse_input;
        pc.mouse_input = mul(Vec2{mouse_x, mouse_y}, pc.mouse_sensitivity);
        Curve &curve = pc.trackpad ? pc.trackpad_curve : pc.mouse_curve;
        pc.mouse_input = mul(pc.mouse_input, evaluate(curve, magnitude(pc.mouse_input)));
        pc.mouse_input = lerp(pc.old_mouse, pc.mouse_input, 0.5f);
        const auto snap_to_tip = [&] {
            cmd.snapped = true;
            cmd.snap_target = xy(w.tip);
            pc.mouse_velocity_average = 0.0f;
            pc.mw = xy(w.tip);
        };
        if (pc.pause_input_timer > 0.0f) {
            pc.pause_input_timer = r4(double(pc.pause_input_timer) - double(w.fixed_delta_time) * 2.0f);
            if (pc.pause_input_timer < 0.0f) {
                pc.pause_input_timer = 0.0f;
            }
            const float num3 = clamp01(r4(2.0f * (1.0f - double(pc.pause_input_timer)) - 1.0f));
            pc.old_mouse = mul(pc.old_mouse, num3);
            pc.mouse_input = mul(pc.mouse_input, num3);
            snap_to_tip();
        } else if (pc.pause_input_timer < 0.0f) {
            pc.mouse_input = mul(pc.mouse_input, 0.0f);
            snap_to_tip();
        } else if (pc.inputs_to_skip > 0 && sqr_magnitude(pc.mouse_input) > 0.0f) {
            pc.mouse_input = mul(pc.mouse_input, 0.0f);
            pc.old_mouse = Vec2{0.0f, 0.0f};
            snap_to_tip();
            pc.inputs_to_skip--;
        } else {
            pc.mw = w.cursor;
        }
        pc.mouse_velocity_average = r4(
            double(lerp(pc.mouse_velocity_average, max(r4(0.1f * double(magnitude(pc.mouse_input))), 0.001f), 0.05f)) +
            0.005f);
        Vec2 v4 = add(w.cursor, mul(pc.mouse_input, pc.mouse_velocity_average));
        if (magnitude(sub(xy(w.body), v4)) > 3.5f) {
            v4 = add(xy(w.body), mul(normalized(sub(v4, xy(w.body))), 3.5f));
        }
        const Vec2 v5 = sub(xy(w.tip), pc.mw);
        const Vec2 lhs = normalized_xy(
            Vec3{r4(double(w.tip.x) - w.hinge.x), r4(double(w.tip.y) - w.hinge.y), r4(double(w.tip.z) - w.hinge.z)});
        const Vec2 n5 = normalized(v5);
        num2 = r4(double(lhs.x) * n5.x + double(lhs.y) * n5.y);
        num = r4(double(magnitude(v5)) * num2);
        const float pull = clamp(r4(0.2f - double(min(pc.mouse_velocity_average, 0.2f))), 0.0f, 0.2f);
        v4 = add(v4, mul(mul(mul(v5, 0.05f), 10.0f), pull));
        cmd.moved = true;
        cmd.move_target = v4;
        cmd.velocity = sub(v4, w.cursor);
    }
    const Vec2 v7 = sub(xy(w.hinge), pc.mw);
    const float current = r4(57.29578f * double(atan2(v7.y, v7.x)) - 180.0f - w.reference_angle);
    float num4 = r4(-double(delta_angle(current, w.joint_angle)));
    num4 = r4(double(sign(num4)) * max(std::fabs(r4(double(num4) / 2.0f)), std::fabs(r4(double(num4) * num4))));
    num4 = r4(double(num4) * clamp01(r4(double(std::fabs(num4)) / pc.angle_epsilon)));
    const float reach = square(clamp01(r4(double(magnitude(v7)) / pc.deadzone)));
    cmd.hinge_speed = clamp(r4((double(num4) * 3.0f + (double(num4) - pc.old_angle) * 0.0f) * reach), -800.0f, 800.0f);
    const float num5 = r4(16.0f - double(max(r4(double(w.slider_reaction_torque) * 0.001f), 5.0f)));
    const float num6 = fourth(num2);
    cmd.slider_speed = clamp(r4(-double(num) * std::fabs(num) * num5 * num6), -50.0f, 50.0f);
    pc.old_angle = num4;
    return cmd;
}

} // namespace goi

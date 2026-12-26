#pragma once

#include "curve.hpp"

#include <cmath>
#include <cstdint>

// the hammer control: intermediate values are doubles, and a value rounds to float32 only where it is stored or passed
// to a float32 parameter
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
    bool tip_snapped; // the cursor was just put on the tip, so the mouse is ignored for one step
    bool trackpad;
    int32_t moves_to_skip;
    float mouse_sensitivity;
    float wait; // time left before the player may move, below 0 for no end
    float hand_speed;
    float last_drive;
    float deadzone;
    float small_drive;
    Vec2 mouse;
    Vec2 last_mouse;
    Vec2 anchor; // where the hammer is pulled to: the cursor, or the tip while held still
    Curve mouse_curve;
    Curve trackpad_curve;
};

// what the control reads from the world: positions and the joints' state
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

// the mouse through its response curve, then averaged with the last step's to smooth it
inline void read_mouse(PlayerControl &pc, float x, float y) {
    using namespace mono;
    const Vec2 scaled = mul(Vec2{x, y}, pc.mouse_sensitivity);
    Curve &response = pc.trackpad ? pc.trackpad_curve : pc.mouse_curve;
    const Vec2 shaped = mul(scaled, evaluate(response, magnitude(scaled)));
    pc.last_mouse = pc.mouse;
    pc.mouse = lerp(pc.last_mouse, shaped, 0.5f);
}

// true while the hammer must stay put: a wait that fades the mouse in as it ends, then the first moves after it
inline bool hold_still(PlayerControl &pc, float dt) {
    using namespace mono;
    if (pc.wait > 0.0f) {
        pc.wait = max(r4(double(pc.wait) - double(dt) * 2.0f), 0.0f);
        const float fade = clamp01(r4(2.0f * (1.0f - double(pc.wait)) - 1.0f));
        pc.last_mouse = mul(pc.last_mouse, fade);
        pc.mouse = mul(pc.mouse, fade);
        return true;
    }
    const bool endless = pc.wait < 0.0f;
    if (!endless && !(pc.moves_to_skip > 0 && sqr_magnitude(pc.mouse) > 0.0f)) {
        return false;
    }
    pc.mouse = mul(pc.mouse, 0.0f);
    if (!endless) {
        pc.last_mouse = Vec2{0.0f, 0.0f};
        pc.moves_to_skip--;
    }
    return true;
}

// how far the tip lags the cursor, taken along the shaft, and how well that lag lines up with the shaft
struct Lag {
    float along;
    float alignment;
};

constexpr float ARM_REACH = 3.5f;

// sends the cursor after the mouse, within arm's reach of the body and pulled back towards the tip when the hand is slow
inline Lag move_cursor(PlayerControl &pc, const PlayerView &w, PlayerCommand &cmd) {
    using namespace mono;
    const float pace = max(r4(0.1f * double(magnitude(pc.mouse))), 0.001f);
    pc.hand_speed = r4(double(lerp(pc.hand_speed, pace, 0.05f)) + 0.005f);

    Vec2 target = add(w.cursor, mul(pc.mouse, pc.hand_speed));
    const Vec2 arm = sub(target, xy(w.body));
    if (magnitude(arm) > ARM_REACH) {
        target = add(xy(w.body), mul(normalized(arm), ARM_REACH));
    }

    const Vec2 lag = sub(xy(w.tip), pc.anchor);
    const Vec2 shaft = normalized_xy(
        Vec3{r4(double(w.tip.x) - w.hinge.x), r4(double(w.tip.y) - w.hinge.y), r4(double(w.tip.z) - w.hinge.z)});
    const Vec2 toward = normalized(lag);
    const float alignment = r4(double(shaft.x) * toward.x + double(shaft.y) * toward.y);

    const float slack = clamp(r4(0.2f - double(min(pc.hand_speed, 0.2f))), 0.0f, 0.2f);
    target = add(target, mul(mul(mul(lag, 0.05f), 10.0f), slack));
    cmd.moved = true;
    cmd.move_target = target;
    cmd.velocity = sub(target, w.cursor);
    return {r4(double(magnitude(lag)) * alignment), alignment};
}

// turns the shaft to point at the cursor: the drive grows with the square of the error and fades near the hinge
inline float hinge_drive(PlayerControl &pc, const PlayerView &w) {
    using namespace mono;
    const Vec2 arm = sub(xy(w.hinge), pc.anchor);
    const float wanted = r4(57.29578f * double(atan2(arm.y, arm.x)) - 180.0f - w.reference_angle);
    const float error = r4(-double(delta_angle(wanted, w.joint_angle)));
    const float half = std::fabs(r4(double(error) / 2.0f));
    const float squared = std::fabs(r4(double(error) * error));
    float drive = r4(double(sign(error)) * max(half, squared));
    drive = r4(double(drive) * clamp01(r4(double(std::fabs(drive)) / pc.small_drive)));
    const float fade = square(clamp01(r4(double(magnitude(arm)) / pc.deadzone)));
    // the damping gain is 0, but its term still decides the sign of a zero
    const float speed = r4((double(drive) * 3.0f + (double(drive) - pc.last_drive) * 0.0f) * fade);
    pc.last_drive = drive;
    return clamp(speed, -800.0f, 800.0f);
}

// slides the hammer in or out to close the lag, less eagerly under load or off the shaft's line
inline float slider_drive(const PlayerView &w, Lag lag) {
    using namespace mono;
    const float gain = r4(16.0f - double(max(r4(double(w.slider_reaction_torque) * 0.001f), 5.0f)));
    const float aligned = fourth(lag.alignment);
    return clamp(r4(-double(lag.along) * std::fabs(lag.along) * gain * aligned), -50.0f, 50.0f);
}

// one physics step of the hammer control; the sticks read 0 in our action space, so they are left out
inline PlayerCommand fixed_update(PlayerControl &pc, const PlayerView &w, float mouse_x, float mouse_y) {
    PlayerCommand cmd{};
    Lag lag{0.0f, 0.0f};
    if (pc.tip_snapped) {
        pc.tip_snapped = false;
    } else {
        read_mouse(pc, mouse_x, mouse_y);
        cmd.snapped = hold_still(pc, w.fixed_delta_time);
        pc.anchor = cmd.snapped ? mono::xy(w.tip) : w.cursor;
        if (cmd.snapped) {
            cmd.snap_target = pc.anchor;
            pc.hand_speed = 0.0f;
        }
        lag = move_cursor(pc, w, cmd);
    }
    cmd.hinge_speed = hinge_drive(pc, w);
    cmd.slider_speed = slider_drive(w, lag);
    return cmd;
}

} // namespace goi

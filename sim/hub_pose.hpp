#pragma once

// PoseControl.LateUpdate's world z for the Hub: the character's right hand, posed by the Animator, in single precision
// as Unity computes it

#include "atan2f.hpp"
#include "player_control.hpp"
#include "transform.hpp"

#include <bit>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace goi {

// read from the game: Breathe's normalised time as the climb starts, and the frames until the opening's animation ends
constexpr float BREATH = 4.83817768F;
constexpr int OPENING = 80;

constexpr int HUB_CLIPS = 30, HUB_BONES = 7, HUB_CURVES = 9, HUB_KEYS = 8, HUB_SPLINE = 119;

// the controller's data; bones run RightHand, RightForeArm, RightArm, RightShoulder, Spine2, Spine1, Spine
struct HubAnimation {
    float place[HUB_CLIPS][2], pair[HUB_CLIPS * HUB_CLIPS][2], inverse[HUB_CLIPS * HUB_CLIPS];
    int32_t neighbours[HUB_CLIPS], neighbour[HUB_CLIPS][HUB_CLIPS];
    F4 turn[HUB_CLIPS][HUB_BONES];
    // Breathe's streamed curves: RightShoulder position, Spine1 scale, Spine2 scale; a key is time and cubic
    float length, first[HUB_CURVES], key[HUB_CURVES][HUB_KEYS][5];
    int32_t keys[HUB_CURVES];
    float spline[HUB_SPLINE][3];
    Local rest[HUB_BONES + 2]; // the scene's own poses, which the Animator takes as defaults; Hips and dude follow
};

// what Breathe adds at one time; nothing the player does changes it
struct Breath {
    float v[HUB_CURVES];
};

// a level's hand: no animation leaves the Hub's z fixed, as do the frames before `from`, while the opening's animation
// fades out
struct Hand {
    const HubAnimation *animation;
    const Breath *breath; // by frame
    long from;
};

namespace hub_detail {

// rsqrtps as Rosetta answers it, for a positive normal x: 1 / sqrt of the middle of x's 12-bit cell, to 13 bits
inline float rsqrt(float x) {
    const auto bits = std::bit_cast<uint32_t>(x);
    const int e = static_cast<int>(bits >> 23U) - 127;
    const int odd = (bits >> 23U & 1U) == 0U ? 1 : 0; // the bias is odd
    const double cell = (1.0 + ((bits >> 11U & 4095U) + 0.5) / 4096.0) * (odd != 0 ? 2.0 : 1.0);
    const uint32_t scale = static_cast<uint32_t>(127 - (e - odd) / 2) << 23U;
    return static_cast<float>(std::floor(8192.0 / std::sqrt(cell) + 0.5) / 8192.0) * std::bit_cast<float>(scale);
}

inline float dot(F4 a, F4 b) {
    return (a.x * b.x + a.y * b.y) + (a.z * b.z + a.w * b.w);
}

// ValueArrayBlendNode for one quaternion: add it on the side of the sum it is nearer to
inline F4 blend(F4 sum, F4 q, float w) {
    const float s = std::signbit(dot(sum, q)) ? -w : w;
    return {q.x * s + sum.x, q.y * s + sum.y, q.z * s + sum.z, q.w * s + sum.w};
}

// ValueArrayBlendEnd's normalise
inline F4 normalise(F4 q) {
    const float n = dot(q, q);
    const float y = rsqrt(n) * 0.99999982F;
    const float k = (3.0000002F - (n * y) * y) * (y * 0.5F);
    return {q.x * k, q.y * k, q.z * k, q.w * k};
}

// the one in Transform::SetLocalRotation
inline F4 unit(F4 q) {
    const float l = std::sqrt(dot(q, q));
    return {q.x / l, q.y / l, q.z / l, q.w / l};
}

} // namespace hub_detail

// the state's normalised time goes to seconds and back before the clip is sampled
inline Breath breathe(const HubAnimation &a, float normalised) {
    const float n = normalised * a.length / a.length;
    const float t = (n - std::floor(n)) * a.length;
    Breath b{};
    for (int c = 0; c < HUB_CURVES; ++c) {
        int i = 0;
        while (i + 1 < a.keys[c] && a.key[c][i + 1][0] <= t) {
            ++i;
        }
        const float *k = a.key[c][i];
        const float d = t - k[0];
        b.v[c] = (((k[1] * d + k[2]) * d + k[3]) * d + k[4]) - a.first[c];
    }
    return b;
}

// one physics step moves Breathe by two Animator updates: the engine's own and LateUpdate's
inline float next_breath(const HubAnimation &a, float normalised, float dt) {
    const float step = dt / a.length;
    return (normalised + step) + step;
}

// PoseControl.GetNearestSplineZ
inline float nearest_spline_z(const HubAnimation &a, Vec2 at) {
    using namespace mono;
    const auto cp = [&](int i) { return Vec2{a.spline[i][0], a.spline[i][1]}; };
    const auto dot2 = [](Vec2 p, Vec2 q) { return r4(double(p.x) * q.x + double(p.y) * q.y); };
    int nearest = 0;
    int second = 0;
    float second_d = 1E+09F;
    float nearest_d = 9999999.0F;
    for (int i = 0; i < HUB_SPLINE; ++i) {
        const Vec2 gap = sub(cp(i), at);
        const float d = dot2(gap, gap);
        if (d < nearest_d) {
            second = nearest;
            second_d = nearest_d;
            nearest_d = d;
            nearest = i;
        } else if (d < second_d) {
            second = i;
            second_d = d;
        }
    }
    const Vec2 along = sub(cp(second), cp(nearest));
    const Vec2 back = sub(cp(nearest), at);
    const float t = r4(-1.0 * r4(double(dot2(back, along)) / dot2(along, along)));
    const float k = t < 0.0F ? 0.0F : (t > 1.0F ? 1.0F : t);
    const float z0 = a.spline[nearest][2];
    return r4(double(r4(z0 + (double(a.spline[second][2]) - z0) * k)) - 0.5);
}

// the joints as LateUpdate reads them, in Unity's degrees; hammer is the Hub's own rotation, about z only
inline Vec2 hand_place(float joint_angle, float reference_angle, float translation, float lower, float upper,
                       F4 hammer) {
    using namespace mono;
    const F4 q = hub_detail::unit(hammer); // Unity normalises before the Euler angles
    const float turn = goi::atan2f(2.0F * (q.z * q.w), q.w * q.w - q.z * q.z);
    float euler = turn * 57.29578F;
    if (euler < -0.005729578F) {
        euler = r4(double(euler) + 360.0);
    }
    const float slide = translation >= 0.0F ? r4(-double(translation) / upper) : r4(double(translation) / lower);
    const float angle = repeat(r4(0.0 - joint_angle + 90.0 - reference_angle - euler), 360.0F);
    return {r4(double(angle) / 180.0 - 1.0), r4((0.0 - slide) * 0.25)};
}

// the freeform blend tree at (Angle, Extension), then the grip's world z up the bones to the dude at dude_z
inline float hand_z(const HubAnimation &a, const Breath &breath, Vec2 place, float dude_z) {
    using namespace hub_detail;
    float w[HUB_CLIPS];
    float sum = 0.0F;
    for (int i = 0; i < HUB_CLIPS; ++i) {
        const float x = place.x - a.place[i][0];
        const float y = place.y - a.place[i][1];
        w[i] = 1.0F;
        for (int n = 0; n < a.neighbours[i] && w[i] > 0.0F; ++n) {
            const int k = i + HUB_CLIPS * a.neighbour[i][n];
            const float r = 1.0F - (a.pair[k][0] * x + a.pair[k][1] * y) * a.inverse[k];
            w[i] = 0.0F > r ? 0.0F : (w[i] > r ? r : w[i]);
        }
        sum += w[i];
    }
    const float scale = 1.0F / sum;
    float total = 0.0F;
    F4 turn[HUB_BONES] = {};
    int used = 0;
    int last = 0;
    for (int i = 0; i < HUB_CLIPS; ++i) {
        w[i] *= scale;
        if (!(w[i] > 0.0F)) {
            continue;
        }
        total += w[i];
        ++used;
        last = i;
        for (int b = 0; b < HUB_BONES; ++b) {
            turn[b] = blend(turn[b], a.turn[i][b], w[i]);
        }
    }
    const bool alone = used == 1 && w[last] == 1.0F;
    F4 v{0.0F, 0.171F, 0.063F, 0.0F};
    for (int b = 0; b < HUB_BONES + 2; ++b) {
        Local bone = a.rest[b];
        if (b < HUB_BONES) {
            if (total < 1.0F) {
                turn[b] = blend(turn[b], bone.rot, 1.0F - total);
            }
            bone.rot = unit(alone ? turn[b] : normalise(turn[b]));
        }
        if (b == 3) {
            bone.pos = {breath.v[0] + bone.pos.x, breath.v[1] + bone.pos.y, breath.v[2] + bone.pos.z, 0.0F};
        }
        if (b == 4 || b == 5) {
            const float *s = breath.v + (b == 4 ? 6 : 3);
            bone.scale = {s[0] + 1.0F, s[1] + 1.0F, s[2] + 1.0F, 0.0F};
        }
        const F4 r =
            transform_detail::rotate(bone.rot, {v.x * bone.scale.x, v.y * bone.scale.y, v.z * bone.scale.z, 0.0F});
        v = {r.x + bone.pos.x, r.y + bone.pos.y, r.z + (b == HUB_BONES + 1 ? dude_z : bone.pos.z), 0.0F};
    }
    return v.z;
}

inline std::vector<HubAnimation> load_animation(const std::string &path) {
    std::vector<HubAnimation> a(1);
    // clang cannot build std::ifstream inside a CUDA source
    std::FILE *f = std::fopen(path.c_str(), "rb");
    const bool whole = f != nullptr && std::fread(a.data(), sizeof(HubAnimation), 1, f) == 1 && std::fgetc(f) == EOF;
    if (f != nullptr) {
        std::fclose(f);
    }
    if (!whole) {
        throw std::runtime_error(path + ": missing or another size");
    }
    return a;
}

// Breathe by frame, from its normalised time at frame `start`
inline std::vector<Breath> breath_table(const HubAnimation &a, long start, float normalised, long frames, float dt) {
    std::vector<Breath> table(static_cast<size_t>(frames));
    for (long f = start; f < frames; ++f, normalised = next_breath(a, normalised, dt)) {
        table[static_cast<size_t>(f)] = breathe(a, normalised);
    }
    return table;
}

} // namespace goi

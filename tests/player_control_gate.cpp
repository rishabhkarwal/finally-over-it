// replays every logged PlayerControl.FixedUpdate from its logged inputs and compares the outputs bit for bit
#include "dump_reader.hpp"
#include "player_control.hpp"

#include <bit>
#include <cstdio>
#include <string>

namespace {

goi::Vec2 vec2(DumpReader &r) {
    const float x = r.get<float>();
    return {x, r.get<float>()};
}

goi::Vec3 vec3(DumpReader &r) {
    const float x = r.get<float>();
    const float y = r.get<float>();
    return {x, y, r.get<float>()};
}

struct Checker {
    int step = 0;
    int bad = 0;
    void same(const char *what, float want, float got) {
        if (std::bit_cast<uint32_t>(want) != std::bit_cast<uint32_t>(got) && bad++ < 20) {
            std::printf("step %d %s: want %a got %a\n", step, what, static_cast<double>(want),
                        static_cast<double>(got));
        }
    }
    void same(const char *what, goi::Vec2 want, goi::Vec2 got) {
        same((std::string(what) + ".x").c_str(), want.x, got.x);
        same((std::string(what) + ".y").c_str(), want.y, got.y);
    }
};

} // namespace

int main(int argc, char **argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s curves.bin player_control.bin\n", argv[0]);
        return 2;
    }
    DumpReader cr;
    DumpReader r;
    if (!open_dump(argv[1], cr) || !open_dump(argv[2], r)) {
        std::printf("no %s or %s: record them with the curve and FixedUpdate probes\n", argv[1], argv[2]);
        return 77;
    }
    const goi::Curve mouse = read_curve(cr).curve;
    const goi::Curve trackpad = read_curve(cr).curve;
    Checker c;
    int skipped = 0;
    for (; !r.done(); ++c.step) {
        const bool load_finished = r.get<bool>();
        goi::PlayerControl pc{};
        pc.mouse_snap = r.get<bool>();
        pc.trackpad = r.get<bool>();
        pc.inputs_to_skip = r.get<int32_t>();
        pc.mouse_sensitivity = r.get<float>();
        pc.pause_input_timer = r.get<float>();
        pc.mouse_velocity_average = r.get<float>();
        pc.old_angle = r.get<float>();
        pc.deadzone = r.get<float>();
        pc.angle_epsilon = r.get<float>();
        pc.mouse_input = vec2(r);
        pc.old_mouse = vec2(r);
        pc.mw = vec2(r);
        pc.mouse_curve = mouse;
        pc.trackpad_curve = trackpad;
        goi::PlayerView w{};
        w.fixed_delta_time = r.get<float>();
        const float mouse_x = r.get<float>();
        const float mouse_y = r.get<float>();
        w.tip = vec3(r);
        w.hinge = vec3(r);
        w.body = vec3(r);
        w.cursor = vec2(r);
        w.reference_angle = r.get<float>();
        w.joint_angle = r.get<float>();
        w.slider_reaction_torque = r.get<float>();
        goi::PlayerCommand want{};
        for (char tag = r.get<char>(); tag != 'E'; tag = r.get<char>()) {
            if (tag == 'M') {
                want.moved = true;
                want.move_target = vec2(r);
            } else if (tag == 'V') {
                want.velocity = vec2(r);
            } else if (tag == 'H') {
                want.hinge_speed = r.get<float>();
                r.get<float>();
            } else if (tag == 'S') {
                want.slider_speed = r.get<float>();
                r.get<float>();
            } else {
                std::fprintf(stderr, "step %d: unknown tag %d\n", c.step, tag);
                return 1;
            }
        }
        const bool snap = r.get<bool>();
        const auto skip = r.get<int32_t>();
        const float timer = r.get<float>();
        const float average = r.get<float>();
        const float angle = r.get<float>();
        const goi::Vec2 input = vec2(r);
        const goi::Vec2 old = vec2(r);
        const goi::Vec2 mw = vec2(r);
        if (!load_finished) {
            ++skipped;
            continue;
        }
        const goi::PlayerCommand got = goi::fixed_update(pc, w, mouse_x, mouse_y);
        if (got.moved != want.moved || pc.mouse_snap != snap || pc.inputs_to_skip != skip) {
            if (c.bad++ < 20) {
                std::printf("step %d: moved/snap/skip differ\n", c.step);
            }
        }
        c.same("move_target", want.move_target, got.move_target);
        c.same("velocity", want.velocity, got.velocity);
        c.same("hinge_speed", want.hinge_speed, got.hinge_speed);
        c.same("slider_speed", want.slider_speed, got.slider_speed);
        c.same("pause_input_timer", timer, pc.pause_input_timer);
        c.same("mouse_velocity_average", average, pc.mouse_velocity_average);
        c.same("old_angle", angle, pc.old_angle);
        c.same("mouse_input", input, pc.mouse_input);
        c.same("old_mouse", old, pc.old_mouse);
        c.same("mw", mw, pc.mw);
    }
    std::printf("%d steps, %d before loadFinished, %d values differ\n", c.step, skipped, c.bad);
    return c.bad == 0 ? 0 : 1;
}

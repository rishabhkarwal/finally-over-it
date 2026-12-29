#pragma once

// the level as the agent starts it: tools/extract's scene.bin, or a recorded segment's f0, run through the opening clip

#include <array>
#include <bit>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "dump_reader.hpp"
#include "frame.hpp"
#include "scene.hpp"

namespace goi {

inline Vec2 read_vec2(DumpReader &r) {
    const float x = r.get<float>();
    return {x, r.get<float>()};
}

// PlayerControl's fields as a FrameLog record stores them before FixedUpdate, after its loadFinished flag
inline PlayerControl read_player_control(DumpReader &r) {
    PlayerControl pc{};
    pc.tip_snapped = r.get<bool>();
    pc.trackpad = r.get<bool>();
    pc.moves_to_skip = r.get<int32_t>();
    pc.mouse_sensitivity = r.get<float>();
    pc.wait = r.get<float>();
    pc.hand_speed = r.get<float>();
    pc.last_drive = r.get<float>();
    pc.deadzone = r.get<float>();
    pc.small_drive = r.get<float>();
    pc.mouse = read_vec2(r);
    pc.last_mouse = read_vec2(r);
    pc.anchor = read_vec2(r);
    return pc;
}

// only Hub z's change flag reaches physics, so the opening replays the game's flags; ends after the last hold
inline std::unique_ptr<Game> start_level(const std::string &dir, const std::string &curves) {
    if (std::filesystem::is_regular_file(dir)) {
        // the clock our own recording of the level started on, so both give the same capture
        std::unique_ptr<Game> built = load_scene(dir, curves, 922);
        play_opening(*built, std::vector<Vec2>(656));
        return built;
    }
    std::unique_ptr<Game> g = load_game(dir);
    DumpReader c = open_or_throw(curves);
    DumpReader log = open_or_throw(dir + "/log.bin");
    DumpReader act = open_or_throw(dir + "/actions.bin");
    DumpReader x = open_or_throw(dir + "/x.bin");
    if (!log.get<bool>()) {
        throw std::runtime_error(dir + "/log.bin starts before loadFinished");
    }
    g->pc = read_player_control(log);
    g->pc.mouse_curve = read_curve(c).curve;
    g->pc.trackpad_curve = read_curve(c).curve;
    const auto frames = x.get<int32_t>();
    const auto n = x.get<int32_t>();
    std::vector<std::uint32_t> hub_z(frames);
    for (auto &z : hub_z) {
        for (int i = 0; i < n; i++) {
            std::array<float, 26> v{};
            x.take(v.data(), sizeof v);
            z = i == 2 ? std::bit_cast<std::uint32_t>(v[4]) : z;
        }
    }
    int opening_end = 0;
    for (int j = 1; j < frames; j++) {
        opening_end = hub_z[j] == hub_z[j - 1] ? j : opening_end;
    }
    for (int k = 0; k < opening_end; k++) {
        const float mouse_x = act.get<float>();
        fixed_update(*g, mouse_x, act.get<float>());
        physics_step(*g);
        contact_callbacks(*g, nullptr);
        late_update(*g, hub_z[k + 1] != hub_z[k]);
    }
    return g;
}

// the hand's animation for games that begin at the level start; they share it, and none may outlast its frames
struct LevelHand {
    std::vector<HubAnimation> animation;
    std::vector<Breath> breath;
    long from;
    Hand hand() const { return {animation.data(), breath.data(), from}; }
};

inline LevelHand level_hand(const std::string &path, const Game &start, long frames) {
    LevelHand h{load_animation(path), {}, start.frame + OPENING};
    h.breath = breath_table(h.animation[0], start.frame, BREATH, start.frame + frames + 1, start.dt);
    return h;
}

} // namespace goi

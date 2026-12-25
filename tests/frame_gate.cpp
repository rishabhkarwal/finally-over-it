// gate: whole game frames from a recorded snapshot, with the logged script calls, bit for bit
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "../recs/native.hpp"
#include "level_start.hpp"

namespace {

struct XBody {
    std::uint64_t rb;
    goi::Local now, after;
};

bool same(float a, float b) {
    return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b);
}

bool same(const goi::Local &a, const goi::Local &b, bool with_z = true) {
    return same(a.pos.x, b.pos.x) && same(a.pos.y, b.pos.y) && (!with_z || same(a.pos.z, b.pos.z)) &&
           same(a.rot.x, b.rot.x) && same(a.rot.y, b.rot.y) && same(a.rot.z, b.rot.z) && same(a.rot.w, b.rot.w);
}

struct Command {
    char tag;
    float a, b;
};

// one FrameLog record: what PlayerControl.FixedUpdate read, the calls it made, and its state after
struct LoggedUpdate {
    bool load_finished;
    goi::PlayerControl in;
    goi::PlayerView view;
    float mouse_x, mouse_y;
    std::vector<Command> calls;
    goi::PlayerControl out;
};

goi::Vec3 vec3(DumpReader &r) {
    const float x = r.get<float>();
    const float y = r.get<float>();
    return {x, y, r.get<float>()};
}

LoggedUpdate read_log_record(DumpReader &r) {
    LoggedUpdate u{};
    u.load_finished = r.get<bool>();
    u.in = goi::read_player_control(r);
    u.view.fixed_delta_time = r.get<float>();
    u.mouse_x = r.get<float>();
    u.mouse_y = r.get<float>();
    u.view.tip = vec3(r);
    u.view.hinge = vec3(r);
    u.view.body = vec3(r);
    u.view.cursor = goi::read_vec2(r);
    u.view.reference_angle = r.get<float>();
    u.view.joint_angle = r.get<float>();
    u.view.slider_reaction_torque = r.get<float>();
    for (char tag = r.get<char>(); tag != 'E'; tag = r.get<char>()) {
        const float a = r.get<float>();
        u.calls.push_back({tag, a, r.get<float>()});
    }
    u.out = u.in;
    u.out.mouse_snap = r.get<bool>();
    u.out.inputs_to_skip = r.get<int32_t>();
    u.out.pause_input_timer = r.get<float>();
    u.out.mouse_velocity_average = r.get<float>();
    u.out.old_angle = r.get<float>();
    u.out.mouse_input = goi::read_vec2(r);
    u.out.old_mouse = goi::read_vec2(r);
    u.out.mw = goi::read_vec2(r);
    return u;
}

// the first field where the sim's FixedUpdate input differs from the game's, empty if none
std::string compare_view(const goi::PlayerView &want, const goi::PlayerView &got) {
    const std::array<std::pair<const char *, std::array<float, 2>>, 12> f = {{
        {"fixedDeltaTime", {want.fixed_delta_time, got.fixed_delta_time}},
        {"tip.x", {want.tip.x, got.tip.x}},
        {"tip.y", {want.tip.y, got.tip.y}},
        {"hinge.x", {want.hinge.x, got.hinge.x}},
        {"hinge.y", {want.hinge.y, got.hinge.y}},
        {"body.x", {want.body.x, got.body.x}},
        {"body.y", {want.body.y, got.body.y}},
        {"body.z", {want.body.z, got.body.z}},
        {"cursor.x", {want.cursor.x, got.cursor.x}},
        {"cursor.y", {want.cursor.y, got.cursor.y}},
        {"referenceAngle", {want.reference_angle, got.reference_angle}},
        {"jointAngle", {want.joint_angle, got.joint_angle}},
    }};
    for (const auto &[name, v] : f) {
        if (std::bit_cast<uint32_t>(v[0]) != std::bit_cast<uint32_t>(v[1])) {
            char buf[128];
            std::snprintf(buf, sizeof buf, "view %s is %.9g, the sim %.9g", name, static_cast<double>(v[0]),
                          static_cast<double>(v[1]));
            return buf;
        }
    }
    if (std::bit_cast<uint32_t>(want.slider_reaction_torque) != std::bit_cast<uint32_t>(got.slider_reaction_torque)) {
        return "view reactionTorque is " + std::to_string(want.slider_reaction_torque) + ", the sim " +
               std::to_string(got.slider_reaction_torque);
    }
    return {};
}

// the first difference between the game's FixedUpdate calls and state after and the sim's, empty if none
std::string compare_update(const LoggedUpdate &want, const std::vector<Command> &calls, const goi::PlayerControl &pc) {
    if (want.calls.size() != calls.size()) {
        return std::to_string(want.calls.size()) + " calls, the sim " + std::to_string(calls.size());
    }
    for (std::size_t i = 0; i < calls.size(); ++i) {
        const Command &w = want.calls[i];
        if (w.tag != calls[i].tag || !same(w.a, calls[i].a) || !same(w.b, calls[i].b)) {
            return std::string("call ") + w.tag + " " + std::to_string(w.a) + " " + std::to_string(w.b) + ", the sim " +
                   calls[i].tag + " " + std::to_string(calls[i].a) + " " + std::to_string(calls[i].b);
        }
    }
    const goi::PlayerControl &o = want.out;
    const bool ok = o.mouse_snap == pc.mouse_snap && o.inputs_to_skip == pc.inputs_to_skip &&
                    same(o.pause_input_timer, pc.pause_input_timer) &&
                    same(o.mouse_velocity_average, pc.mouse_velocity_average) && same(o.old_angle, pc.old_angle) &&
                    same(o.mouse_input.x, pc.mouse_input.x) && same(o.mouse_input.y, pc.mouse_input.y) &&
                    same(o.old_mouse.x, pc.old_mouse.x) && same(o.old_mouse.y, pc.old_mouse.y) &&
                    same(o.mw.x, pc.mw.x) && same(o.mw.y, pc.mw.y);
    return ok ? std::string() : "PlayerControl state after FixedUpdate differs";
}

// what one frame's side stream holds: FixedUpdate material sets, crane moves, then the scripts' collision messages
struct SideRecord {
    char tag;
    std::uint64_t ptr;
    float a, b;
};

struct LoggedCall {
    char script, kind;
    std::uint64_t collider, other;
    std::array<float, 2> rel;
    std::vector<std::array<float, 9>> contacts;
};

void read_side_block(DumpReader &side, std::vector<SideRecord> &records, std::vector<LoggedCall> &calls) {
    records.clear();
    calls.clear();
    for (char tag = 'F'; !side.done() && (tag = side.get<char>()) != 'F';) {
        if (tag == 'C') {
            LoggedCall c{};
            c.script = side.get<char>();
            c.kind = side.get<char>();
            c.collider = side.get<std::uint64_t>();
            c.other = side.get<std::uint64_t>();
            side.take(c.rel.data(), sizeof c.rel);
            c.contacts.resize(static_cast<std::size_t>(side.get<int32_t>()));
            side.take(c.contacts.data(), sizeof(c.contacts[0]) * c.contacts.size());
            calls.push_back(std::move(c));
            continue;
        }
        const auto ptr = side.get<std::uint64_t>();
        const float a = side.get<float>();
        records.push_back({tag, ptr, a, side.get<float>()});
    }
}

// the first difference between the messages the scripts got in the game and in the sim, empty if none
std::string compare_calls(const std::vector<LoggedCall> &want,
                          const std::vector<std::pair<char, goi::Collision>> &got) {
    for (std::size_t i = 0; i < want.size() || i < got.size(); ++i) {
        if (i >= want.size() || i >= got.size()) {
            return "the game sent " + std::to_string(want.size()) + " messages, the sim " + std::to_string(got.size());
        }
        const LoggedCall &w = want[i];
        const goi::Collision &c = got[i].second;
        const std::string at = "message " + std::to_string(i) + " (" + w.script + w.kind + "): ";
        if (w.script != got[i].first || w.kind != c.kind || w.collider != c.collider->ptr || w.other != c.self->ptr) {
            return at + "the sim sent " + got[i].first + c.kind + " to other pair";
        }
        if (!same(w.rel[0], c.relative_velocity.x) || !same(w.rel[1], c.relative_velocity.y)) {
            return at + "relativeVelocity " + std::to_string(w.rel[0]) + " " + std::to_string(w.rel[1]) + ", the sim " +
                   std::to_string(c.relative_velocity.x) + " " + std::to_string(c.relative_velocity.y);
        }
        if (w.contacts.size() != c.contacts.size()) {
            return at + std::to_string(w.contacts.size()) + " contacts, the sim " + std::to_string(c.contacts.size());
        }
        for (std::size_t k = 0; k < c.contacts.size(); ++k) {
            const goi::ContactPoint &p = c.contacts[k];
            const std::array<float, 9> v = {p.point.x,   p.point.y,    p.normal.x,       p.normal.y,       p.rel_vel.x,
                                            p.rel_vel.y, p.separation, p.normal_impulse, p.tangent_impulse};
            for (std::size_t j = 0; j < v.size(); ++j) {
                if (!same(w.contacts[k][j], v[j])) {
                    char buf[128];
                    std::snprintf(buf, sizeof buf, "contact %zu field %zu is %.9g, the sim %.9g", k, j,
                                  static_cast<double>(w.contacts[k][j]), static_cast<double>(v[j]));
                    return at + buf;
                }
            }
        }
    }
    return {};
}

// the game fills a point the block solver dropped with stack bytes left by rendering, audio and AppKit, so give such
// points the impulses the game logged at the same place in the message; returns how many it set
int replay_stale_impulses(const std::vector<LoggedCall> &calls, goi::ContactMap &m) {
    int n = 0;
    for (goi::ContactBucket &b : m.buckets) {
        if (b.hash >= goi::ContactMap::GONE) {
            continue;
        }
        // two records can share a point, so its coordinates alone do not name it
        std::size_t first = 0;
        for (goi::ContactRecord &r : b.value.records) {
            for (int i = r.solved_count; i < r.point_count; ++i) {
                const goi::Vec2 p = r.point.at(i);
                const std::size_t at = first + static_cast<std::size_t>(i);
                for (const LoggedCall &c : calls) {
                    if (at < c.contacts.size() && same(c.contacts[at][0], p.x) && same(c.contacts[at][1], p.y)) {
                        r.normal_impulse.at(i) = c.contacts[at][7];
                        r.tangent_impulse.at(i) = c.contacts[at][8];
                        ++n;
                    }
                }
            }
            first += static_cast<std::size_t>(r.point_count);
        }
    }
    return n;
}

} // namespace

int main(int argc, char **argv) {
    if (argc != 3 || !std::filesystem::exists(std::string(argv[1]) + "/f0.bin")) {
        std::fprintf(stderr, "usage: frame_gate recs/frames/seg0 recs/curves.bin (record with tools/dump --frames)\n");
        return 77;
    }
    const std::string dir = argv[1];
    try {
        DumpReader cr;
        if (!open_dump(argv[2], cr)) {
            std::fprintf(stderr, "frame_gate: no %s\n", argv[2]);
            return 1;
        }
        const goi::Curve mouse_curve = read_curve(cr).curve;
        const goi::Curve trackpad_curve = read_curve(cr).curve;
        const std::unique_ptr<goi::Game> game = goi::load_game(dir);
        goi::Game &g = *game;
        DumpReader x;
        DumpReader log;
        DumpReader side;
        DumpReader act;
        DumpReader c;
        if (!open_dump((dir + "/x.bin").c_str(), x) || !open_dump((dir + "/log.bin").c_str(), log) ||
            !open_dump((dir + "/side.bin").c_str(), side) || side.done() || side.get<char>() != 'F' ||
            !open_dump((dir + "/actions.bin").c_str(), act) || !open_dump((dir + "/crane.bin").c_str(), c)) {
            std::fprintf(stderr, "frame_gate: %s lacks x.bin, log.bin, side.bin, actions.bin or crane.bin\n",
                         dir.c_str());
            return 1;
        }
        const auto frames = x.get<int32_t>();
        const auto n = x.get<int32_t>();
        std::vector<std::vector<XBody>> xs(frames, std::vector<XBody>(n));
        for (auto &f : xs) {
            for (XBody &xb : f) {
                float v[24];
                xb.rb = x.get<std::uint64_t>();
                x.take(v, sizeof v);
                xb.now = goi::x_local(v);
                xb.after = goi::x_local(v + 10);
            }
        }
        c.get<int32_t>();
        if (c.get<int32_t>() != frames) {
            std::fprintf(stderr, "frame_gate: %s/crane.bin should hold a time per frame\n", dir.c_str());
            return 1;
        }
        c.get<std::uint64_t>();
        c.get<float>();
        c.get<float>();
        std::vector<float> time(frames);
        c.take(time.data(), sizeof(float) * time.size());
        bool pc_started = false;
        int unmodelled = 0;
        int messages = 0;
        int replayed = 0;
        int snaps = 0;
        // Mecanim is not ported, so Hub z comes from the game; it moves every frame after the opening's holds
        int opening_end = 0;
        for (int j = 1; j < frames; j++) {
            opening_end = same(xs[j][2].now.pos.z, xs[j - 1][2].now.pos.z) ? j : opening_end;
        }
        std::vector<SideRecord> records;
        std::vector<LoggedCall> calls;
        std::vector<std::pair<char, goi::Collision>> got;
        int k = 0;
        for (; k + 1 < frames; k++) {
            const LoggedUpdate logged = read_log_record(log);
            if (!logged.load_finished || logged.calls.empty()) {
                std::fprintf(stderr, "frame %d: FixedUpdate before loadFinished, which is not ported\n", k);
                return 1;
            }
            if (!pc_started) {
                g.pc = logged.in;
                g.pc.mouse_curve = mouse_curve;
                g.pc.trackpad_curve = trackpad_curve;
                pc_started = true;
            }
            if (const std::string d = compare_view(logged.view, goi::player_view(g)); !d.empty()) {
                std::printf("frame %d: %s\n", k, d.c_str());
                break;
            }
            const float mouse_x = act.get<float>();
            const float mouse_y = act.get<float>();
            if (!same(mouse_x, logged.mouse_x) || !same(mouse_y, logged.mouse_y)) {
                std::printf("frame %d: GetAxis gave %g %g, not the action %g %g\n", k,
                            static_cast<double>(logged.mouse_x), static_cast<double>(logged.mouse_y),
                            static_cast<double>(mouse_x), static_cast<double>(mouse_y));
                return 1;
            }
            const goi::PlayerCommand cmd = goi::fixed_update(g, mouse_x, mouse_y);
            std::vector<Command> sim_calls;
            if (cmd.snapped) {
                sim_calls.push_back({'M', cmd.snap_target.x, cmd.snap_target.y});
            }
            if (cmd.moved) {
                sim_calls.push_back({'M', cmd.move_target.x, cmd.move_target.y});
                sim_calls.push_back({'V', cmd.velocity.x, cmd.velocity.y});
            }
            sim_calls.push_back({'H', cmd.hinge_speed, g.hinge->at(native::hinge2d::max_motor)});
            sim_calls.push_back({'S', cmd.slider_speed, g.slider->at(native::slider2d::max_motor)});
            if (const std::string d = compare_update(logged, sim_calls, g.pc); !d.empty()) {
                std::printf("frame %d: FixedUpdate %s\n", k, d.c_str());
                break;
            }
            read_side_block(side, records, calls);
            std::vector<b2Vec2> snaps_want;
            for (const SideRecord &r : records) {
                const auto s =
                    std::find_if(g.scripts.begin(), g.scripts.end(), [&](const auto &s) { return s.own == r.ptr; });
                if (r.tag == 'A' && s != g.scripts.end()) {
                    // FixedUpdate's choice from slide, which the sim's callbacks set, must be what the game set
                    const auto m = s->material();
                    if (!same(m[0], r.a) || !same(m[1], r.b)) {
                        std::printf("frame %d: %c set friction %g, the sim chose %g\n", k, s->kind,
                                    static_cast<double>(r.a), static_cast<double>(m[0]));
                        return 1;
                    }
                } else if (r.tag == 'm' && g.by_rb.at(r.ptr) == g.body[0]) {
                    snaps_want.push_back({r.a, r.b});
                } else if (r.tag != 'm' || g.by_rb.at(r.ptr) != g.crane) {
                    std::fprintf(stderr, "frame %d: side record %c on %llu is not ported\n", k, r.tag,
                                 static_cast<unsigned long long>(r.ptr));
                    return 1;
                }
            }
            goi::physics_step(g);
            replayed += replay_stale_impulses(calls, g.listener.map);
            got.clear();
            goi::contact_callbacks(g, &got);
            messages += static_cast<int>(got.size());
            if (const std::string d = compare_calls(calls, got); !d.empty()) {
                std::printf("frame %d: %s\n", k, d.c_str());
                break;
            }
            const bool hub_z_moved = k + 1 > opening_end || !same(xs[k + 1][2].now.pos.z, xs[k][2].now.pos.z);
            const int snaps_before = g.hammer_snaps;
            goi::Hierarchy want = g.h;
            want.local[1] = xs[k + 1][1].now;
            want.local[2] = xs[k + 1][2].now;
            g.hub_z = goi::world_position(want, 2).z;
            goi::late_update(g, hub_z_moved);
            if (g.hammer_snaps - snaps_before != static_cast<int>(snaps_want.size()) ||
                std::any_of(snaps_want.begin(), snaps_want.end(),
                            [&](b2Vec2 v) { return !same(v.x, g.snap_target.x) || !same(v.y, g.snap_target.y); })) {
                std::printf("frame %d: the game snapped the cursor %zu times, the sim %d\n", k, snaps_want.size(),
                            g.hammer_snaps - snaps_before);
                return 1;
            }
            snaps += static_cast<int>(snaps_want.size());
            if (const float now = goi::time_at(g.frame); !same(now, time[k + 1])) {
                std::printf("frame %d: Time.time %a, the sim %a\n", k + 1, static_cast<double>(time[k + 1]),
                            static_cast<double>(now));
                return 1;
            }
            for (int i = 0; i < goi::CHAIN; i++) {
                // the cursor's z follows the tip
                if (!same(g.h.local[i], xs[k + 1][i].now, i != 0)) {
                    const goi::Local &a = g.h.local[i];
                    const goi::Local &w = xs[k + 1][i].now;
                    std::printf(
                        "frame %d: chain transform %d pos %a %a %a rot %a %a %a %a, game %a %a %a rot %a %a %a %a\n",
                        k + 1, i, a.pos.x, a.pos.y, a.pos.z, a.rot.x, a.rot.y, a.rot.z, a.rot.w, w.pos.x, w.pos.y,
                        w.pos.z, w.rot.x, w.rot.y, w.rot.z, w.rot.w);
                    return 1;
                }
            }
            for (int i = goi::CHAIN; i < n; i++) {
                unmodelled += same(xs[k + 1][i].now, xs[k + 1][i].after) ? 0 : 1;
            }
            const auto d = GoiImport::diff(g.w, read_snapshot(dir + "/f" + std::to_string(k + 1) + ".bin"));
            if (!d.empty()) {
                std::printf("frame %d: %zu fields differ\n", k + 1, d.size());
                for (std::size_t i = 0; i < d.size() && i < 30; ++i) {
                    std::printf("  %s\n", d[i].c_str());
                }
                break;
            }
        }
        std::printf(
            "%d of %d frames match, %d script messages, %d stale impulse points replayed; %d non-chain transform "
            "changes not modelled; Hub z change flags from the game on %d opening frames; %d HammerReturn snaps\n",
            k, frames - 1, messages, replayed, unmodelled, opening_end, snaps);
        return k + 1 == frames ? 0 : 1;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "frame_gate: %s\n", e.what());
        return 1;
    }
}

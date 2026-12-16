// gate: whole game frames from a recorded snapshot, with the logged script calls, bit for bit
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "../recs/native.hpp"
#include "dump_reader.hpp"
#include "import.hpp"
#include "rigidbody.hpp"
#include "transform.hpp"

namespace {

// the Player chain in hello order: Cursor, Player, Hub, Slider, Handle, PoleMiddle, Tip; PlayerControl's hj joins Hub
// and Slider
constexpr int CHAIN = 7;
constexpr std::array<int32_t, CHAIN> CHAIN_PARENT = {-1, -1, 1, 2, 3, 4, 5};

struct XBody {
    std::uint64_t rb;
    goi::Local now, after;
};

goi::Local local(const float *v) {
    return {{v[0], v[1], v[2], 0.0F}, {v[3], v[4], v[5], v[6]}, {v[7], v[8], v[9], 0.0F}};
}

bool same(float a, float b) {
    return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b);
}

bool same(const goi::Local &a, const goi::Local &b) {
    return same(a.pos.x, b.pos.x) && same(a.pos.y, b.pos.y) && same(a.pos.z, b.pos.z) && same(a.rot.x, b.rot.x) &&
           same(a.rot.y, b.rot.y) && same(a.rot.z, b.rot.z) && same(a.rot.w, b.rot.w);
}

struct Command {
    char tag;
    float a, b;
};

// one FrameLog record: the fixed delta time and the calls PlayerControl.FixedUpdate made
std::vector<Command> read_log_record(DumpReader &r, float &fixed_delta_time) {
    char skip[1 + 1 + 1 + 4 + 6 * 4 + 6 * 4];
    r.take(skip, sizeof skip);
    fixed_delta_time = r.get<float>();
    float rest[2 + 9 + 2 + 3];
    r.take(rest, sizeof rest);
    std::vector<Command> out;
    for (char tag = r.get<char>(); tag != 'E'; tag = r.get<char>()) {
        const float a = r.get<float>();
        out.push_back({tag, a, r.get<float>()});
    }
    char after[1 + 4 + 3 * 4 + 6 * 4];
    r.take(after, sizeof after);
    return out;
}

} // namespace

int main(int argc, char **argv) {
    if (argc != 2 || !std::filesystem::exists(std::string(argv[1]) + "/f0.bin")) {
        std::fprintf(stderr, "usage: frame_gate recs/frames/seg0 (record it with tools/dump --frames)\n");
        return 77;
    }
    const std::string dir = argv[1];
    try {
        const Snapshot s0 = read_snapshot(dir + "/f0.bin");
        GoiImport::World w = GoiImport::load(s0);
        std::map<std::uint64_t, b2Body *> by_rb;
        for (const auto &[addr, b] : w.maps.body) {
            by_rb[rd<std::uint64_t>(s0.at('B', addr), native::body::component)] = b;
        }
        DumpReader x;
        DumpReader log;
        DumpReader side;
        if (!open_dump((dir + "/x.bin").c_str(), x) || !open_dump((dir + "/log.bin").c_str(), log) ||
            !open_dump((dir + "/side.bin").c_str(), side) || side.done() || side.get<char>() != 'F') {
            std::fprintf(stderr, "frame_gate: %s lacks x.bin, log.bin or side.bin\n", dir.c_str());
            return 1;
        }
        std::map<std::uint64_t, std::vector<b2Fixture *>> fixtures_of;
        for (const auto &[addr, U] : s0.recs.at('U')) {
            fixtures_of[rd<std::uint64_t>(U, 0)].push_back(w.maps.fixture.at(addr));
        }
        const auto frames = x.get<int32_t>();
        const auto n = x.get<int32_t>();
        std::vector<std::vector<XBody>> xs(frames, std::vector<XBody>(n));
        for (auto &f : xs) {
            for (XBody &xb : f) {
                float v[24];
                xb.rb = x.get<std::uint64_t>();
                x.take(v, sizeof v);
                xb.now = local(v);
                xb.after = local(v + 10);
            }
        }
        std::vector<b2Body *> body(n);
        for (int i = 0; i < n; i++) {
            body[i] = by_rb.contains(xs[0][i].rb) ? by_rb.at(xs[0][i].rb) : nullptr;
        }
        // each chain joint with its Joint2D component, in world list order; hj (Hub to Slider) and the slider take
        // motor calls
        std::vector<goi::Joint2D> joints;
        goi::Joint2D *hinge = nullptr;
        goi::Joint2D *slider = nullptr;
        const auto addrs =
            GoiImport::chain(s0, 'J', rd<std::uint64_t>(s0.world(), native::tail::joints), native::joint::next);
        std::size_t ji = 0;
        for (b2Joint *j = w.world->GetJointList(); j != nullptr; j = j->GetNext(), ++ji) {
            goi::Joint2D u;
            u.joint = j;
            for (int i = 0; i < CHAIN; i++) {
                u.own = body[i] == j->GetBodyA() ? i : u.own;
                u.connected = body[i] == j->GetBodyB() ? i : u.connected;
            }
            if (u.own < 0 || u.connected < 0) {
                continue;
            }
            const auto &K = s0.at('K', addrs.at(ji));
            if (K.at(0) != 0) {
                std::fprintf(stderr, "frame_gate: a chain joint swaps its bodies, which is not ported\n");
                return 1;
            }
            std::copy(K.begin() + 1, K.end(), u.comp.begin());
            joints.push_back(u);
        }
        for (goi::Joint2D &u : joints) {
            const b2JointType t = u.joint->GetType();
            hinge = t == e_revoluteJoint && u.own == 2 && u.connected == 3 ? &u : hinge;
            slider = t == e_prismaticJoint ? &u : slider;
        }
        if (hinge == nullptr || slider == nullptr || body[0] == nullptr) {
            std::fprintf(stderr, "frame_gate: no hinge motor, slider or cursor body in f0\n");
            return 1;
        }
        goi::MoveState cursor;
        cursor.drag = body[0]->GetLinearDamping();
        // CraneMove.Update: MovePosition to initialPos + (sin(Time.time) * 0.01, 0); f0 already holds frame 0's move
        DumpReader c;
        if (!open_dump((dir + "/crane.bin").c_str(), c) || c.get<int32_t>() != 1 || c.get<int32_t>() != frames) {
            std::fprintf(stderr, "frame_gate: %s/crane.bin should hold one crane and a time per frame\n", dir.c_str());
            return 1;
        }
        b2Body *crane = by_rb.at(c.get<std::uint64_t>());
        const float crane_x = c.get<float>();
        const float crane_y = c.get<float>();
        std::vector<float> time(frames);
        c.take(time.data(), sizeof(float) * time.size());
        goi::MoveState crane_move;
        crane_move.pending = true;
        crane_move.drag = crane->GetLinearDamping();
        goi::Hierarchy h;
        h.parent.assign(CHAIN_PARENT.begin(), CHAIN_PARENT.end());
        h.local.resize(CHAIN);
        int unmodelled = 0;
        int k = 0;
        for (; k + 1 < frames; k++) {
            float dt = 0.0F;
            for (const Command &c : read_log_record(log, dt)) {
                if (c.tag == 'M') {
                    goi::move_position(body[0], cursor, {c.a, c.b}, dt);
                } else if (c.tag == 'V') {
                    goi::set_velocity(body[0], cursor, {c.a, c.b});
                } else if (c.tag == 'H') {
                    goi::set_hinge_motor(*hinge, c.a, c.b);
                } else if (c.tag == 'S') {
                    goi::set_slider_motor(*slider, c.a, c.b);
                } else {
                    std::fprintf(stderr, "frame %d: unknown log tag %d\n", k, c.tag);
                    return 1;
                }
            }
            for (char tag = 'F'; !side.done() && (tag = side.get<char>()) != 'F';) {
                const auto ptr = side.get<std::uint64_t>();
                const float a = side.get<float>();
                const float b = side.get<float>();
                if (tag == 'A') {
                    goi::set_material(fixtures_of.at(ptr), a, b);
                } else if (tag != 'm' || by_rb.at(ptr) != crane) {
                    std::fprintf(stderr, "frame %d: side record %c on %llu is not ported\n", k, tag,
                                 static_cast<unsigned long long>(ptr));
                    return 1;
                }
            }
            w.world->Step(s0.dt, 300, 30);
            goi::reset_move(body[0], cursor);
            goi::reset_move(crane, crane_move);
            const double sine = static_cast<float>(std::sin(static_cast<double>(time[k + 1])));
            goi::move_position(crane, crane_move, {static_cast<float>(crane_x + sine * 0.01F), crane_y}, dt);
            // SyncTransforms, already in the next snapshot: a body a script moved, or one under it, takes its world xy
            for (int i = 0; i < CHAIN; i++) {
                h.local[i] = xs[k + 1][i].now;
            }
            for (int i = 1; i < CHAIN; i++) {
                bool moved = false;
                for (int32_t a = i; a >= 0 && !moved; a = h.parent[a]) {
                    moved = !same(xs[k + 1][a].now, xs[k + 1][a].after);
                }
                if (moved) {
                    const goi::F4 p = goi::world_position(h, i);
                    goi::sync_position(body[i], {p.x, p.y});
                    // RecreateJoints walks the body's joint edges, reading each next edge first
                    for (b2JointEdge *e = body[i]->GetJointList(); e != nullptr;) {
                        b2Joint *j = e->joint;
                        e = e->next;
                        for (goi::Joint2D &u : joints) {
                            if (u.joint == j) {
                                goi::recreate_joint(w.world.get(), u, h);
                            }
                        }
                    }
                }
            }
            for (int i = CHAIN; i < n; i++) {
                unmodelled += same(xs[k + 1][i].now, xs[k + 1][i].after) ? 0 : 1;
            }
            const auto d = GoiImport::diff(w, read_snapshot(dir + "/f" + std::to_string(k + 1) + ".bin"));
            if (!d.empty()) {
                std::printf("frame %d: %zu fields differ\n", k + 1, d.size());
                for (std::size_t i = 0; i < d.size() && i < 30; ++i) {
                    std::printf("  %s\n", d[i].c_str());
                }
                break;
            }
        }
        std::printf("%d of %d frames match; %d non-chain transform changes not modelled\n", k, frames - 1, unmodelled);
        return k + 1 == frames ? 0 : 1;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "frame_gate: %s\n", e.what());
        return 1;
    }
}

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
#include "contacts.hpp"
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
// points the impulses the game logged at the same contact point; returns how many it set
int replay_stale_impulses(const std::vector<LoggedCall> &calls, goi::ContactMap &m) {
    int n = 0;
    for (goi::ContactBucket &b : m.buckets) {
        if (b.hash >= goi::ContactMap::GONE) {
            continue;
        }
        for (goi::ContactRecord &r : b.value.records) {
            for (int i = r.solved_count; i < r.point_count; ++i) {
                const goi::Vec2 p = r.point.at(i);
                for (const LoggedCall &c : calls) {
                    for (const std::array<float, 9> &v : c.contacts) {
                        if (same(v[0], p.x) && same(v[1], p.y)) {
                            r.normal_impulse.at(i) = v[7];
                            r.tangent_impulse.at(i) = v[8];
                            ++n;
                        }
                    }
                }
            }
        }
    }
    return n;
}

// the f0 contact map from its H (header and buckets) and R (records per bucket) records
void import_contact_map(const Snapshot &s0, const GoiImport::World &w,
                        const std::map<std::uint64_t, goi::ContactCollider> &colliders, goi::ContactMap &m) {
    const auto &[base, H] = *s0.recs.at('H').begin();
    m.mask = rd<std::uint32_t>(H, native::map::mask);
    m.count = rd<std::uint32_t>(H, native::map::count);
    m.free = rd<std::uint32_t>(H, native::map::free);
    m.buckets.assign(m.mask / 16 + 1, {});
    for (std::size_t i = 0; i < m.buckets.size(); ++i) {
        const std::size_t o = native::map::end + i * native::bucket::end;
        goi::ContactBucket &b = m.buckets[i];
        b.hash = rd<std::uint32_t>(H, o);
        if (b.hash >= goi::ContactMap::GONE) {
            continue;
        }
        b.lo = &colliders.at(rd<std::uint64_t>(H, o + native::bucket::collider_lo));
        b.hi = &colliders.at(rd<std::uint64_t>(H, o + native::bucket::collider_hi));
        goi::ContactEntry &e = b.value;
        e.state = rd<std::uint32_t>(H, o + native::bucket::state);
        e.live = rd<int32_t>(H, o + native::bucket::live);
        e.col_a = &colliders.at(rd<std::uint64_t>(H, o + native::bucket::collider_a));
        e.col_b = &colliders.at(rd<std::uint64_t>(H, o + native::bucket::collider_b));
        e.enabled = H.at(o + native::bucket::enabled) != 0;
        e.trigger = H.at(o + native::bucket::trigger) != 0;
        e.pending = H.at(o + native::bucket::pending) != 0;
        if (rd<std::uint64_t>(H, o + native::bucket::rigidbody_a) != e.col_a->rb ||
            rd<std::uint64_t>(H, o + native::bucket::rigidbody_b) != e.col_b->rb) {
            throw std::runtime_error("a contact entry's rigidbodies are not its colliders' attached ones");
        }
        const auto n = rd<std::uint64_t>(H, o + native::bucket::record_count);
        const auto &R = n != 0 ? s0.at('R', base + i * native::bucket::end) : H;
        for (std::size_t k = 0; k < n; ++k) {
            const std::size_t r = k * native::record::end;
            goi::ContactRecord &c = e.records.emplace_back();
            const auto v2 = [&](std::size_t off) {
                return goi::Vec2{rd<float>(R, r + off), rd<float>(R, r + off + 4)};
            };
            c.drop = R.at(r) != 0;
            c.enabled = R.at(r + 1) != 0;
            c.fix_lo = w.maps.fixture.at(rd<std::uint64_t>(R, r + native::record::fixture_lo));
            c.fix_hi = w.maps.fixture.at(rd<std::uint64_t>(R, r + native::record::fixture_hi));
            c.child_lo = rd<int32_t>(R, r + native::record::child_lo);
            c.child_hi = rd<int32_t>(R, r + native::record::child_hi);
            c.point_count = rd<int32_t>(R, r + native::record::point_count);
            c.normal = v2(native::record::normal);
            for (std::size_t j = 0; j < 2; ++j) {
                c.point.at(j) = v2(native::record::points + j * 8);
                c.rel_vel.at(j) = v2(native::record::relative_velocities + j * 8);
                c.separation.at(j) = rd<float>(R, r + native::record::separations + j * 4);
                c.normal_impulse.at(j) = rd<float>(R, r + native::record::normal_impulses + j * 4);
                c.tangent_impulse.at(j) = rd<float>(R, r + native::record::tangent_impulses + j * 4);
            }
        }
    }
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
        // the contact callbacks: one ContactCollider per Collider2D from the U records, the f0 map, the scripts
        std::map<const b2Body *, std::uint64_t> rb_of;
        for (const auto &[rb, b] : by_rb) {
            rb_of[b] = rb;
        }
        std::map<std::uint64_t, goi::ContactCollider> colliders;
        goi::ContactListener listener;
        for (const auto &[addr, U] : s0.recs.at('U')) {
            b2Fixture *f = w.maps.fixture.at(addr);
            goi::ContactCollider &c = colliders[rd<std::uint64_t>(U, 0)];
            c.ptr = rd<std::uint64_t>(U, 0);
            c.id = rd<int32_t>(U, 8);
            c.go = rd<std::uint64_t>(U, 19);
            c.rb = rb_of.at(f->GetBody());
            c.rb_go = rd<std::uint64_t>(U, 27);
            c.rb_body = c.rb != 0 ? f->GetBody() : nullptr;
            c.seen_layer = c.rb != 0 ? rd<int32_t>(U, 35) : rd<int32_t>(U, 12);
            const auto index = reinterpret_cast<std::size_t>(f->GetUserData());
            listener.fixture_collider.resize(std::max(listener.fixture_collider.size(), index + 1));
            listener.fixture_collider[index] = &c;
        }
        import_contact_map(s0, w, colliders, listener.map);
        w.world->SetContactListener(&listener);
        DumpReader sc;
        if (!open_dump((dir + "/scripts.bin").c_str(), sc)) {
            std::fprintf(stderr, "frame_gate: %s lacks scripts.bin\n", dir.c_str());
            return 1;
        }
        std::vector<goi::ContactScript> scripts;
        for (const char kind : {'P', 'H'}) {
            goi::ContactScript s{};
            s.kind = kind;
            s.go = sc.get<std::uint64_t>();
            s.own = sc.get<std::uint64_t>();
            s.slide = sc.get<std::uint8_t>() != 0;
            sc.take(s.still.data(), sizeof s.still);
            sc.take(s.sliding.data(), sizeof s.sliding);
            s.rb = by_rb.at(sc.get<std::uint64_t>());
            for (auto entries = sc.get<int32_t>(); entries > 0; --entries) {
                const goi::ContactCollider *key = &colliders.at(sc.get<std::uint64_t>());
                std::vector<goi::Vec2> points(static_cast<std::size_t>(sc.get<int32_t>()));
                sc.take(points.data(), sizeof(goi::Vec2) * points.size());
                s.points[key] = std::move(points);
            }
            scripts.push_back(std::move(s));
        }
        const auto terrain = sc.get<int32_t>();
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
        int messages = 0;
        int replayed = 0;
        std::vector<SideRecord> records;
        std::vector<LoggedCall> calls;
        std::vector<std::pair<char, goi::Collision>> got;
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
            read_side_block(side, records, calls);
            for (const SideRecord &r : records) {
                const auto s =
                    std::find_if(scripts.begin(), scripts.end(), [&](const auto &s) { return s.own == r.ptr; });
                if (r.tag == 'A' && s != scripts.end()) {
                    // FixedUpdate's choice from slide, which the sim's callbacks set, must be what the game set
                    const auto m = s->material();
                    if (!same(m[0], r.a) || !same(m[1], r.b)) {
                        std::printf("frame %d: %c set friction %g, the sim chose %g\n", k, s->kind,
                                    static_cast<double>(r.a), static_cast<double>(m[0]));
                        return 1;
                    }
                    goi::set_material(fixtures_of.at(r.ptr), m[0], m[1]);
                } else if (r.tag != 'm' || by_rb.at(r.ptr) != crane) {
                    std::fprintf(stderr, "frame %d: side record %c on %llu is not ported\n", k, r.tag,
                                 static_cast<unsigned long long>(r.ptr));
                    return 1;
                }
            }
            w.world->Step(s0.dt, 300, 30);
            goi::reset_move(body[0], cursor);
            goi::reset_move(crane, crane_move);
            replayed += replay_stale_impulses(calls, listener.map);
            got.clear();
            goi::send_contact_callbacks(goi::process_contacts(listener.map), listener.map, scripts, terrain, &got);
            messages += static_cast<int>(got.size());
            if (const std::string d = compare_calls(calls, got); !d.empty()) {
                std::printf("frame %d: %s\n", k, d.c_str());
                break;
            }
            for (goi::ContactScript &s : scripts) {
                // HammerReturn moves the cursor only when the tip is not 0.4 below the Player, whose transform the
                // write-back has set to its body
                const double tip_y = s.rb->GetPosition().y;
                if (s.hammer_returns != 0 && !(tip_y - 0.4F < body[1]->GetPosition().y)) {
                    std::fprintf(stderr, "frame %d: HammerReturn snaps the cursor, which is not ported\n", k);
                    return 1;
                }
                s.hammer_returns = 0;
            }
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
        std::printf(
            "%d of %d frames match, %d script messages, %d stale impulse points replayed; %d non-chain transform "
            "changes not modelled\n",
            k, frames - 1, messages, replayed, unmodelled);
        return k + 1 == frames ? 0 : 1;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "frame_gate: %s\n", e.what());
        return 1;
    }
}

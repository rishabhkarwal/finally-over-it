#pragma once

// one game frame at one physics step: FixedUpdate, Step, contact callbacks, write-back, Update, LateUpdate

#include <Box2D/Box2D.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../recs/native.hpp"
#include "contacts.hpp"
#include "dump_reader.hpp"
#include "ending.hpp"
#include "hub_pose.hpp"
#include "import.hpp"
#include "player_control.hpp"
#include "rigidbody.hpp"
#include "transform.hpp"

namespace goi {

// the Player chain: Cursor, Player, Hub, Slider, Handle, PoleMiddle, Tip; PlayerControl's hj joins Hub and Slider
constexpr int CHAIN = 7;
constexpr std::array<int32_t, CHAIN> CHAIN_PARENT = {-1, -1, 1, 2, 3, 4, 5};

// a local transform as the plugin's 'X' record stores it: position, rotation, scale
inline Local x_local(const float *v) {
    return {{v[0], v[1], v[2], 0.0F}, {v[3], v[4], v[5], v[6]}, {v[7], v[8], v[9], 0.0F}};
}

// everything one game frame reads and writes; it stays put, since the world holds pointers into it
struct Game {
    GoiImport::World w;
    std::map<std::uint64_t, b2Body *> by_rb;
    std::array<b2Body *, CHAIN> body{};
    std::vector<Joint2D> joints;
    Joint2D *hinge = nullptr;
    Joint2D *slider = nullptr;
    MoveState cursor;
    b2Body *crane = nullptr;
    MoveState crane_move;
    float crane_x = 0.0F, crane_y = 0.0F;
    Hierarchy h;
    // the Hub's z while there is no hand to give it
    float hub_z = 0.0F;
    Hand hand{};
    PlayerControl pc{};
    std::map<std::uint64_t, ContactCollider> colliders;
    ContactListener listener;
    std::vector<ContactScript> scripts;
    std::vector<std::vector<b2Fixture *>> script_fixtures;
    int terrain = 0;
    Ending ending;
    long frame = 0;
    int hammer_snaps = 0;
    b2Vec2 snap_target{};
    float dt = 0.0F;
    b2Vec2 cursor_before{};

    explicit Game(GoiImport::World world) : w(std::move(world)) {}
    Game(const Game &) = delete;
    Game &operator=(const Game &) = delete;
};

// the f0 contact map from its H (header and buckets) and R (records per bucket) records
inline void import_contact_map(const Snapshot &s0, const GoiImport::World &w,
                               const std::map<std::uint64_t, ContactCollider> &colliders, ContactMap &m) {
    const auto &[base, H] = *s0.recs.at('H').begin();
    m.mask = rd<std::uint32_t>(H, native::map::mask);
    m.count = rd<std::uint32_t>(H, native::map::count);
    m.free = rd<std::uint32_t>(H, native::map::free);
    m.buckets.assign(m.mask / 16 + 1, {});
    for (std::size_t i = 0; i < m.buckets.size(); ++i) {
        const std::size_t o = native::map::end + i * native::bucket::end;
        ContactBucket &b = m.buckets[i];
        b.hash = rd<std::uint32_t>(H, o);
        if (b.hash >= ContactMap::GONE) {
            continue;
        }
        b.lo = &colliders.at(rd<std::uint64_t>(H, o + native::bucket::collider_lo));
        b.hi = &colliders.at(rd<std::uint64_t>(H, o + native::bucket::collider_hi));
        ContactEntry &e = b.value;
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
            ContactRecord &c = e.records.emplace_back();
            const auto v2 = [&](std::size_t off) { return Vec2{rd<float>(R, r + off), rd<float>(R, r + off + 4)}; };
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

inline DumpReader open_or_throw(const std::string &path) {
    DumpReader r;
    if (!open_dump(path.c_str(), r)) {
        throw std::runtime_error("no " + path + "; record it with tools/dump --frames");
    }
    return r;
}

// a game from a segment's f0, scripts.bin, x.bin and crane.bin; no snapshot holds pc's fields, so the caller sets them
inline std::unique_ptr<Game> load_game(const std::string &dir) {
    const Snapshot s0 = read_snapshot(dir + "/f0.bin");
    auto g = std::make_unique<Game>(GoiImport::load(s0));
    GoiImport::World &w = g->w;
    g->dt = s0.dt;
    for (const auto &[addr, b] : w.maps.body) {
        g->by_rb[rd<std::uint64_t>(s0.at('B', addr), native::body::component)] = b;
    }
    std::map<const b2Body *, std::uint64_t> rb_of;
    for (const auto &[rb, b] : g->by_rb) {
        rb_of[b] = rb;
    }
    std::map<std::uint64_t, std::vector<b2Fixture *>> fixtures_of;
    // the contact callbacks: one ContactCollider per Collider2D from the U records, the f0 map, the scripts
    for (const auto &[addr, U] : s0.recs.at('U')) {
        b2Fixture *f = w.maps.fixture.at(addr);
        fixtures_of[rd<std::uint64_t>(U, 0)].push_back(f);
        ContactCollider &c = g->colliders[rd<std::uint64_t>(U, 0)];
        c.ptr = rd<std::uint64_t>(U, 0);
        c.id = rd<int32_t>(U, 8);
        c.go = rd<std::uint64_t>(U, 19);
        c.rb = rb_of.at(f->GetBody());
        c.rb_go = rd<std::uint64_t>(U, 27);
        c.rb_body = c.rb != 0 ? f->GetBody() : nullptr;
        c.seen_layer = c.rb != 0 ? rd<int32_t>(U, 35) : rd<int32_t>(U, 12);
        const auto index = reinterpret_cast<std::size_t>(f->GetUserData());
        g->listener.fixture_collider.resize(std::max(g->listener.fixture_collider.size(), index + 1));
        g->listener.fixture_collider[index] = &c;
    }
    import_contact_map(s0, w, g->colliders, g->listener.map);
    w.world->SetContactListener(&g->listener);
    g->ending = find_ending(*w.world, g->listener);
    DumpReader sc = open_or_throw(dir + "/scripts.bin");
    for (const char kind : {'P', 'H'}) {
        ContactScript s{};
        s.kind = kind;
        s.go = sc.get<std::uint64_t>();
        s.own = sc.get<std::uint64_t>();
        s.slide = sc.get<std::uint8_t>() != 0;
        sc.take(s.still.data(), sizeof s.still);
        sc.take(s.sliding.data(), sizeof s.sliding);
        s.rb = g->by_rb.at(sc.get<std::uint64_t>());
        for (auto entries = sc.get<int32_t>(); entries > 0; --entries) {
            const ContactCollider *key = &g->colliders.at(sc.get<std::uint64_t>());
            std::vector<Vec2> points(static_cast<std::size_t>(sc.get<int32_t>()));
            sc.take(points.data(), sizeof(Vec2) * points.size());
            s.points[key] = std::move(points);
        }
        g->script_fixtures.push_back(fixtures_of.at(s.own));
        g->scripts.push_back(std::move(s));
    }
    g->terrain = sc.get<int32_t>();
    DumpReader x = open_or_throw(dir + "/x.bin");
    x.get<int32_t>();
    if (x.get<int32_t>() < CHAIN) {
        throw std::runtime_error(dir + "/x.bin holds fewer bodies than the Player chain");
    }
    g->h.parent.assign(CHAIN_PARENT.begin(), CHAIN_PARENT.end());
    for (int i = 0; i < CHAIN; i++) {
        const auto rb = x.get<std::uint64_t>();
        float v[24];
        x.take(v, sizeof v);
        g->body.at(i) = g->by_rb.contains(rb) ? g->by_rb.at(rb) : nullptr;
        g->h.local.push_back(x_local(v));
    }
    g->hub_z = g->h.local[2].pos.z;
    // each chain joint with its Joint2D component, in world list order; hj and the slider take motor calls
    const auto addrs =
        GoiImport::chain(s0, 'J', rd<std::uint64_t>(s0.world(), native::tail::joints), native::joint::next);
    std::size_t ji = 0;
    for (b2Joint *j = w.world->GetJointList(); j != nullptr; j = j->GetNext(), ++ji) {
        Joint2D u;
        u.joint = j;
        for (int i = 0; i < CHAIN; i++) {
            u.own = g->body.at(i) == j->GetBodyA() ? i : u.own;
            u.connected = g->body.at(i) == j->GetBodyB() ? i : u.connected;
        }
        if (u.own < 0 || u.connected < 0) {
            continue;
        }
        const auto &K = s0.at('K', addrs.at(ji));
        if (K.at(0) != 0) {
            throw std::runtime_error("a chain joint swaps its bodies, which is not ported");
        }
        std::copy(K.begin() + 1, K.end(), u.comp.begin());
        g->joints.push_back(u);
    }
    for (Joint2D &u : g->joints) {
        const b2JointType t = u.joint->GetType();
        g->hinge = t == e_revoluteJoint && u.own == 2 && u.connected == 3 ? &u : g->hinge;
        g->slider = t == e_prismaticJoint ? &u : g->slider;
    }
    if (g->hinge == nullptr || g->slider == nullptr || g->body[0] == nullptr) {
        throw std::runtime_error("no hinge motor, slider or cursor body in " + dir + "/f0.bin");
    }
    g->cursor.drag = g->body[0]->GetLinearDamping();
    // CraneMove.Update: MovePosition to initialPos + (sin(Time.time) * 0.01, 0); f0 already holds frame 0's move
    DumpReader c = open_or_throw(dir + "/crane.bin");
    if (c.get<int32_t>() != 1) {
        throw std::runtime_error(dir + "/crane.bin should hold one crane");
    }
    const auto times = c.get<int32_t>();
    g->crane = g->by_rb.at(c.get<std::uint64_t>());
    g->crane_x = c.get<float>();
    g->crane_y = c.get<float>();
    if (times < 1) {
        throw std::runtime_error(dir + "/crane.bin has no times");
    }
    g->frame = std::lround(static_cast<double>(c.get<float>()) / static_cast<double>(1.0F / 120.0F));
    g->crane_move.pending = true;
    g->crane_move.drag = g->crane->GetLinearDamping();
    return g;
}

// Time.time under captureFramerate: a double clock advanced by the float32 capture delta each frame
inline float time_at(long frame) {
    return static_cast<float>(static_cast<double>(frame) * static_cast<double>(1.0F / 120.0F));
}

// what PlayerControl.FixedUpdate reads before the step
inline PlayerView player_view(const Game &g) {
    const auto v3 = [](F4 v) { return Vec3{v.x, v.y, v.z}; };
    return {g.dt,
            v3(world_position(g.h, 6)),
            v3(world_position(g.h, 2)),
            v3(world_position(g.h, 1)),
            {g.body[0]->GetPosition().x, g.body[0]->GetPosition().y},
            hinge_reference_angle(*g.hinge),
            hinge_joint_angle(*g.hinge),
            reaction_torque_fixed(*g.slider, g.dt)};
}

// the FixedUpdate scripts: PlayerControl's calls, then PotSounds and HammerCollisions setting their material
inline PlayerCommand fixed_update(Game &g, float mouse_x, float mouse_y) {
    const PlayerCommand cmd = fixed_update(g.pc, player_view(g), mouse_x, mouse_y);
    if (cmd.snapped) {
        move_position(g.body[0], g.cursor, {cmd.snap_target.x, cmd.snap_target.y}, g.dt);
    }
    if (cmd.moved) {
        move_position(g.body[0], g.cursor, {cmd.move_target.x, cmd.move_target.y}, g.dt);
        set_velocity(g.body[0], g.cursor, {cmd.velocity.x, cmd.velocity.y});
    }
    set_hinge_motor(*g.hinge, cmd.hinge_speed, g.hinge->at(native::hinge2d::max_motor));
    set_slider_motor(*g.slider, cmd.slider_speed, g.slider->at(native::slider2d::max_motor));
    for (std::size_t i = 0; i < g.scripts.size(); ++i) {
        const auto m = g.scripts[i].material();
        set_material(g.script_fixtures[i], m[0], m[1]);
    }
    g.cursor_before = g.body[0]->GetPosition();
    return cmd;
}

inline void physics_step(Game &g) {
    g.w.world->Step(g.dt, 300, 30);
    reset_move(g.body[0], g.cursor);
    reset_move(g.crane, g.crane_move);
}

// ProcessContacts and SendContactCallbacks; `log`, if given, gets every Collision a script received
inline void contact_callbacks(Game &g, std::vector<std::pair<char, Collision>> *log) {
    const std::vector<ContactEvent> events = process_contacts(g.listener.map);
    send_contact_callbacks(events, g.listener.map, g.scripts, g.terrain, log);
    send_trigger_callbacks(events, g.ending, *g.w.world, g.body[1]);
}

// Simulate's write-back, Update (CraneMove, cursor), LateUpdate (Teleporter, Hub); Mecanim moves Hub z after the
// opening
inline void late_update(Game &g, bool hub_z_moved = true) {
    ++g.frame;
    const double sine = static_cast<float>(std::sin(static_cast<double>(time_at(g.frame))));
    move_position(g.crane, g.crane_move, {static_cast<float>(g.crane_x + sine * 0.01F), g.crane_y}, g.dt);
    // Simulate's write-back: a body with a parent always, a root only while awake
    for (int i = 0; i < CHAIN; i++) {
        b2Body *b = g.body.at(i);
        if (g.h.parent[i] >= 0 || b->IsAwake()) {
            write_back(g.h, i, b->GetPosition().x, b->GetPosition().y, b->GetAngle());
        }
    }
    // HammerReturn reads written-back transforms; the move reset undoes its MovePosition, so only mouseSnap stays
    for (ContactScript &s : g.scripts) {
        const F4 tip = world_position(g.h, 6);
        for (; s.hammer_returns > 0; --s.hammer_returns) {
            if (!(static_cast<double>(tip.y) - 0.4F < world_position(g.h, 1).y)) {
                g.pc.tip_snapped = true;
                g.snap_target = {tip.x, tip.y};
                ++g.hammer_snaps;
            }
        }
    }
    // the cursor interpolates at t = 0, so Update shows its pre-step pose; Update puts it 1 in front of the tip
    set_position(g.h, 0, {g.cursor_before.x, g.cursor_before.y, world_position(g.h, 6).z - 1.0F, 0.0F});
    const bool teleported = teleport(g.ending, g.h);
    if (teleported) {
        sync_position(g.body[0], {g.h.local[0].pos.x, g.h.local[0].pos.y});
    }
    const F4 hub_at = world_position(g.h, 2);
    float hub_z = g.hub_z;
    if (g.hand.animation != nullptr && g.frame >= g.hand.from) {
        const HubAnimation &a = *g.hand.animation;
        const auto *slider = static_cast<const b2PrismaticJoint *>(g.slider->joint);
        const Vec2 place =
            hand_place(hinge_joint_angle(*g.hinge), hinge_reference_angle(*g.hinge), slider->GetJointTranslation(),
                       slider->GetLowerLimit(), slider->GetUpperLimit(), g.h.local[2].rot);
        hub_z = hand_z(a, g.hand.breath[g.frame], place, nearest_spline_z(a, {hub_at.x, hub_at.y}));
    }
    const bool hub_moved = set_position(g.h, 2, {hub_at.x, hub_at.y, hub_z, 0.0F}) || hub_z_moved;
    // SyncTransforms: the bodies under the transform LateUpdate moved take their world xy
    for (int i = teleported ? 1 : 2; i < CHAIN && (teleported || hub_moved); i++) {
        const F4 p = world_position(g.h, i);
        sync_position(g.body.at(i), {p.x, p.y});
        // RecreateJoints walks the body's joint edges, reading each next edge first
        for (b2JointEdge *e = g.body.at(i)->GetJointList(); e != nullptr;) {
            b2Joint *j = e->joint;
            e = e->next;
            for (Joint2D &u : g.joints) {
                if (u.joint == j) {
                    recreate_joint(g.w.world.get(), u, g.h);
                }
            }
        }
    }
}

} // namespace goi

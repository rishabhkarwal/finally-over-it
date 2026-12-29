#pragma once

// the level as the game builds it on load, from the scene.bin that tools/extract reads out of the game's own files

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cut.hpp"
#include "frame.hpp"

namespace goi {

namespace scene_detail {

struct Matrix {
    float c[4][4]; // c[column][row]
};

// Transform::GetLocalToWorldMatrix
inline Matrix local_to_world(const Hierarchy &h, int i) {
    using namespace transform_detail;
    Rows m = scaled(h.local[i]);
    F4 t = h.local[i].pos;
    for (int p = h.parent[i]; p >= 0; p = h.parent[p]) {
        const Rows s = scaled(h.local[p]);
        m = times(m, s);
        t = add(row_times(t, s), h.local[p].pos);
    }
    return {{{m.r0.x, m.r0.y, m.r0.z, 0.0F},
             {m.r1.x, m.r1.y, m.r1.z, 0.0F},
             {m.r2.x, m.r2.y, m.r2.z, 0.0F},
             {t.x, t.y, t.z, 1.0F}}};
}

// Matrix4x4f::SetTR
inline Matrix translate_rotate(F4 t, F4 q) {
    const float x2 = q.x + q.x, y2 = q.y + q.y, z2 = q.z + q.z;
    const float xx = q.x * x2, yy = q.y * y2, zz = q.z * z2, xy = q.x * y2, xz = q.x * z2, yz = q.y * z2;
    const float wx = x2 * q.w, wy = y2 * q.w, wz = z2 * q.w;
    return {{{1.0F - (yy + zz), xy + wz, xz - wy, 0.0F},
             {xy - wz, 1.0F - (zz + xx), yz + wx, 0.0F},
             {wy + xz, yz - wx, 1.0F - (yy + xx), 0.0F},
             {t.x, t.y, t.z, 1.0F}}};
}

inline Matrix product(const Matrix &a, const Matrix &b) {
    Matrix o{};
    for (int c = 0; c < 4; c++) {
        for (int r = 0; r < 4; r++) {
            o.c[c][r] =
                ((a.c[0][r] * b.c[c][0] + a.c[1][r] * b.c[c][1]) + a.c[2][r] * b.c[c][2]) + a.c[3][r] * b.c[c][3];
        }
    }
    return o;
}

// a Rigidbody2D's angle from its transform: the z turn of the world rotation
inline float body_angle(const Hierarchy &h, int body) {
    F4 q = world_rotation(h, body);
    if (q.w < 0.0F) {
        q.z = -q.z;
        q.w = -q.w;
    }
    const float half = atan2f(q.z, q.w);
    return half + half;
}

// from a collider's own space to its body's; `body` is -1 for level geometry, which has none
inline Matrix collider_matrix(const Hierarchy &h, int collider, int body) {
    Matrix m = local_to_world(h, collider);
    if (body < 0) {
        return m;
    }
    const SinCos turn = sincosf(body_angle(h, body) * 0.5F);
    const F4 back{-0.0F, -0.0F, -turn.sin, turn.cos};
    F4 t{};
    if (body == collider) {
        m.c[3][0] = m.c[3][1] = m.c[3][2] = 0.0F;
    } else {
        const F4 p = world_position(h, body);
        t = transform_detail::rotate(back, {-p.x, -p.y, -p.z, 0.0F});
    }
    return product(translate_rotate(t, back), m);
}

inline b2Vec2 apply(const Matrix &m, b2Vec2 p) {
    return {((m.c[0][0] * p.x + m.c[1][0] * p.y) + m.c[2][0] * 0.0F) + m.c[3][0],
            ((m.c[0][1] * p.x + m.c[1][1] * p.y) + m.c[2][1] * 0.0F) + m.c[3][1]};
}

// what the game does to an outline before it cuts it: drops points on top of the last one kept, flushes near zeros
inline std::vector<b2Vec2> clean(const std::vector<b2Vec2> &points) {
    constexpr float TOLERANCE = 0.0025F;
    std::vector<b2Vec2> kept;
    for (const b2Vec2 p : points) {
        if (kept.empty() || b2DistanceSquared(p, kept.back()) > TOLERANCE * TOLERANCE) {
            kept.push_back(p);
        }
    }
    for (b2Vec2 &p : kept) {
        p.x = std::abs(p.x) < FLT_EPSILON * 10.0F ? 0.0F : p.x;
        p.y = std::abs(p.y) < FLT_EPSILON * 10.0F ? 0.0F : p.y;
    }
    return kept;
}

// the game drops pieces that Box2D would refuse: under three separate corners, or almost no area
inline bool usable(const std::vector<b2Vec2> &piece) {
    std::vector<b2Vec2> corners;
    for (const b2Vec2 p : piece) {
        if (std::ranges::all_of(corners, [&](b2Vec2 q) { return b2DistanceSquared(p, q) >= 6.25e-6F; })) {
            corners.push_back(p);
        }
    }
    double twice = 0.0;
    for (std::size_t i = 0; i < corners.size(); i++) {
        const b2Vec2 p = corners[i], q = corners[(i + 1) % corners.size()];
        twice += static_cast<double>(p.x) * q.y - static_cast<double>(q.x) * p.y;
    }
    return corners.size() >= 3 && std::abs(twice) * 0.5 > 1.2e-7;
}

struct Body {
    int transform, layer, type;
    float mass, linear_drag, angular_drag, gravity_scale;
    int sleeping, detection, constraints;
};

struct Collider {
    int rank, transform, body, layer;
    float friction, bounciness, density, offset_x, offset_y;
    int sensor, shape, points;
};

struct Joint {
    int own, connected, type;
    JointSettings set;
};

inline b2Body *create_body(b2World &w, const Hierarchy &h, const Body &b) {
    constexpr std::array<b2BodyType, 3> TYPES = {b2_dynamicBody, b2_kinematicBody, b2_staticBody};
    const F4 at = world_position(h, b.transform);
    b2BodyDef d;
    d.type = TYPES.at(b.type);
    d.position = {at.x, at.y};
    d.angle = body_angle(h, b.transform);
    d.linearDamping = b.linear_drag;
    d.angularDamping = b.angular_drag;
    d.gravityScale = b.gravity_scale;
    d.allowSleep = b.sleeping != 0;
    d.awake = b.sleeping != 2;
    d.bullet = b.detection == 1;
    d.fixedRotation = (static_cast<unsigned>(b.constraints) & 4U) != 0;
    return w.CreateBody(&d);
}

inline std::vector<b2Fixture *> create_fixtures(b2Body *body, const Matrix &m, const Collider &c,
                                                const std::vector<b2Vec2> &points) {
    b2FixtureDef d;
    d.friction = c.friction;
    d.restitution = c.bounciness;
    d.density = c.density;
    d.isSensor = c.sensor != 0;
    const auto at = [&](b2Vec2 p) { return apply(m, {p.x + c.offset_x, p.y + c.offset_y}); };
    if (c.shape == 2) {
        const auto column = [&](int i) {
            return std::sqrt((m.c[i][0] * m.c[i][0] + m.c[i][1] * m.c[i][1]) + m.c[i][2] * m.c[i][2]);
        };
        b2CircleShape circle;
        circle.m_p = at(b2Vec2_zero);
        circle.m_radius = points.at(0).x * std::max(column(0), column(1));
        d.shape = &circle;
        return {body->CreateFixture(&d)};
    }
    std::vector<b2Vec2> outline;
    if (c.shape == 1) {
        const float x = points.at(0).x * 0.5F, y = points.at(0).y * 0.5F, ox = c.offset_x, oy = c.offset_y;
        outline = {apply(m, {ox - x, oy - y}), apply(m, {ox + x, oy - y}), apply(m, {ox + x, oy + y}),
                   apply(m, {ox - x, oy + y})};
    } else {
        std::ranges::transform(points, std::back_inserter(outline), at);
    }
    using Pieces = std::vector<std::vector<b2Vec2>>;
    std::vector<b2Fixture *> made;
    for (const auto &piece : c.shape == 1 ? Pieces{outline} : cut(clean(outline))) {
        if (c.shape == 0 && !usable(piece)) {
            continue;
        }
        b2PolygonShape polygon;
        polygon.Set(piece.data(), static_cast<int>(piece.size()));
        d.shape = &polygon;
        made.push_back(body->CreateFixture(&d));
    }
    return made;
}

template <class T> std::vector<T> read_all(DumpReader &r) {
    std::vector<T> v(static_cast<std::size_t>(r.get<int32_t>()));
    r.take(v.data(), sizeof(T) * v.size());
    return v;
}

} // namespace scene_detail

// a game whose level has just loaded, before its first FixedUpdate; `clock` is the number of frames already shown
inline std::unique_ptr<Game> load_scene(const std::string &path, const std::string &curves, long clock) {
    using namespace scene_detail;
    DumpReader r = open_or_throw(path);
    auto filter = std::make_unique<GameFilter>();
    auto world = std::make_unique<b2World>(r.get<b2Vec2>());
    auto g = std::make_unique<Game>(GoiImport::World{std::move(filter), std::move(world), {}});
    b2World &w = *g->w.world;
    g->dt = r.get<float>();
    g->frame = clock;
    g->pc.deadzone = r.get<float>();
    g->pc.mouse_sensitivity = 1.0F;
    g->pc.small_drive = 1.0F;
    g->pc.wait = 12.0F;
    DumpReader c = open_or_throw(curves);
    g->pc.mouse_curve = read_curve(c).curve;
    g->pc.trackpad_curve = read_curve(c).curve;
    r.take(g->w.filter->layer_mask.data(), sizeof g->w.filter->layer_mask);
    g->terrain = r.get<int32_t>();
    const auto chain = r.get<std::array<int32_t, CHAIN>>();
    const auto crane = r.get<int32_t>();

    Hierarchy h;
    for (auto n = r.get<int32_t>(); n > 0; n--) {
        h.parent.push_back(r.get<int32_t>());
        h.local.push_back(x_local(r.get<std::array<float, 10>>().data()));
    }
    const auto seen = read_all<Body>(r);
    const b2BodyDef ground;
    b2Body *level = w.CreateBody(&ground);
    std::vector<b2Body *> bodies;
    bodies.reserve(seen.size());
    for (const Body &b : seen) {
        bodies.push_back(create_body(w, h, b));
    }

    std::vector<std::uint64_t> id_of;
    for (auto n = r.get<int32_t>(); n > 0; n--) {
        const auto k = r.get<Collider>();
        std::vector<b2Vec2> points(static_cast<std::size_t>(k.points));
        r.take(points.data(), sizeof(b2Vec2) * points.size());
        const bool rigid = k.body >= 0;
        b2Body *body = rigid ? bodies.at(k.body) : level;
        // Unity numbers the level's colliders in file order, two apart; contacts are kept by these numbers
        const int id = 63272 + 2 * k.rank;
        id_of.push_back(id);
        g->colliders[id] = {.ptr = id_of.back(),
                            .id = id,
                            .go = static_cast<std::uint64_t>(k.transform) + 1,
                            .rb = rigid ? static_cast<std::uint64_t>(k.body) + 1 : 0,
                            .rb_go = rigid ? static_cast<std::uint64_t>(seen.at(k.body).transform) + 1 : 0,
                            .rb_body = rigid ? body : nullptr,
                            .seen_layer = rigid ? seen.at(k.body).layer : k.layer};
        for (b2Fixture *f : create_fixtures(
                 body, collider_matrix(h, k.transform, rigid ? seen.at(k.body).transform : -1), k, points)) {
            GameFilter::bind(f, g->w.filter->colliders.size());
            g->w.filter->colliders.push_back({.id = id, .layer = k.layer});
            g->listener.fixture_collider.push_back(&g->colliders.at(id));
        }
    }
    for (std::size_t i = 0; i < bodies.size(); i++) {
        GoiImport::set_mass(bodies[i], seen[i].mass);
        g->by_rb[i + 1] = bodies[i];
    }

    for (int i = 0; i < CHAIN; i++) {
        const int t = seen.at(chain.at(i)).transform, above = CHAIN_PARENT.at(i);
        if (h.parent.at(t) != (above < 0 ? -1 : seen.at(chain.at(above)).transform)) {
            throw std::runtime_error(path + ": the player's bodies hang together in another way than the simulator's");
        }
        g->body.at(i) = bodies.at(chain.at(i));
        g->h.local.push_back(h.local.at(t));
    }
    g->h.parent.assign(CHAIN_PARENT.begin(), CHAIN_PARENT.end());
    g->hub_z = g->h.local[2].pos.z;
    for (const Joint &j : read_all<Joint>(r)) {
        b2Body *a = bodies.at(j.own), *b = bodies.at(j.connected);
        Joint2D u{.joint = nullptr,
                  .own = seen.at(j.own).transform,
                  .connected = seen.at(j.connected).transform,
                  .set = j.set};
        create_joint(&w, u, h, static_cast<b2JointType>(j.type), a, b, b->GetAngle() - a->GetAngle());
        u.own = static_cast<int>(std::ranges::find(g->body, a) - g->body.begin());
        u.connected = static_cast<int>(std::ranges::find(g->body, b) - g->body.begin());
        if (u.own < CHAIN && u.connected < CHAIN) {
            g->joints.push_back(u);
        }
    }
    Joint2D *hub = nullptr;
    for (Joint2D &u : g->joints) {
        hub = u.joint->GetType() == e_revoluteJoint && u.own == 1 ? &u : hub;
        g->hinge = u.joint->GetType() == e_revoluteJoint && u.own == 2 ? &u : g->hinge;
        g->slider = u.joint->GetType() == e_prismaticJoint ? &u : g->slider;
    }

    for (const char kind : {'P', 'H'}) {
        ContactScript s{};
        s.kind = kind;
        s.slide = true;
        s.go = static_cast<std::uint64_t>(r.get<int32_t>()) + 1;
        s.own = id_of.at(r.get<int32_t>());
        r.take(s.still.data(), sizeof s.still);
        r.take(s.sliding.data(), sizeof s.sliding);
        s.rb = g->colliders.at(s.own).rb_body;
        auto &own = g->script_fixtures.emplace_back();
        for (b2Fixture *f = g->colliders.at(s.own).rb_body->GetFixtureList(); f != nullptr; f = f->GetNext()) {
            if (g->listener.of(f)->ptr == s.own) {
                own.push_back(f);
            }
        }
        g->scripts.push_back(std::move(s));
    }
    if (!r.done()) {
        throw std::runtime_error(path + " is longer than its level; run tools/extract again");
    }
    w.SetContactFilter(g->w.filter.get());
    w.SetContactListener(&g->listener);
    g->ending = find_ending(w, g->listener);
    g->cursor.drag = g->body[0]->GetLinearDamping();
    // Saviour.Start puts the cursor on the hammer's tip, gives the slider the hinge's motor and brakes the pot's hub
    g->body[0]->SetTransform(g->body[CHAIN - 1]->GetPosition(), g->body[0]->GetAngle());
    set_slider_motor(*g->slider, 0, g->hinge->set.max_motor);
    set_hinge_motor(*g->hinge, 0, g->hinge->set.max_motor);
    set_hinge_motor(*hub, 0, 100);
    // PoseControl.Start sets the Hub by its world position, whose rounding moves its local xy before the first step
    const F4 hub_at = world_position(g->h, 2);
    set_position(g->h, 2, {hub_at.x, hub_at.y, g->hub_z, 0.0F});
    sync_transforms(*g, 2);
    g->crane = bodies.at(crane);
    g->crane_x = g->crane->GetPosition().x;
    g->crane_y = g->crane->GetPosition().y;
    g->crane_move.drag = g->crane->GetLinearDamping();
    return g;
}

// plays the first `moves` of the opening clip: the player cannot move yet, but the bodies settle
inline void play_opening(Game &g, std::span<const Vec2> moves) {
    for (std::size_t i = 0; i < moves.size(); i++) {
        if (i == 0) {
            // loadFinished is still false, so PlayerControl returns early and only the contact scripts run
            for (std::size_t s = 0; s < g.scripts.size(); s++) {
                const auto m = g.scripts[s].material();
                set_material(g.script_fixtures[s], m[0], m[1]);
            }
            g.cursor_before = g.body[0]->GetPosition();
        } else {
            fixed_update(g, moves[i].x, moves[i].y);
        }
        physics_step(g);
        contact_callbacks(g, nullptr);
        // the frames in which the opening's animation moves the Hub's z
        late_update(g, i < 2 || (i >= 536 && i < 645));
    }
}

} // namespace goi

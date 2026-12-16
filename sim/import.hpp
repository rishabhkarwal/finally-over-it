#pragma once

#include "../recs/native.hpp"
#include "filter.hpp"

#include <Box2D/Box2D.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

// A snapshot of the game's b2World: raw objects as they sit in game memory, keyed by their game address.
// Layouts are the ones measured in docs/reverse_engineering.md (Unity 2017.4.9f1, macOS 1.5861).
struct Snapshot {
    float dt = 0;
    std::map<char, std::map<std::uint64_t, std::vector<std::uint8_t>>> recs;

    const std::vector<std::uint8_t> &at(char tag, std::uint64_t addr) const {
        auto t = recs.find(tag);
        if (t == recs.end() || !t->second.contains(addr)) {
            throw std::runtime_error(std::string("snapshot has no '") + tag + "' record at " + std::to_string(addr));
        }
        return t->second.at(addr);
    }
    const std::vector<std::uint8_t> &world() const { return recs.at('W').begin()->second; }
};

inline Snapshot read_snapshot(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot open snapshot " + path);
    }
    char magic[4];
    std::uint32_t n = 0;
    Snapshot s;
    in.read(magic, 4).read(reinterpret_cast<char *>(&s.dt), 4).read(reinterpret_cast<char *>(&n), 4);
    if (!in || std::memcmp(magic, "GOIW", 4) != 0) {
        throw std::runtime_error(path + " is not a GOIW snapshot");
    }
    for (std::uint32_t i = 0; i < n; ++i) {
        char tag;
        std::uint64_t addr;
        std::uint32_t len;
        in.read(&tag, 1).read(reinterpret_cast<char *>(&addr), 8).read(reinterpret_cast<char *>(&len), 4);
        std::vector<std::uint8_t> data(len);
        in.read(reinterpret_cast<char *>(data.data()), len);
        if (!in) {
            throw std::runtime_error(path + " is truncated at record " + std::to_string(i));
        }
        s.recs[tag][addr] = std::move(data);
    }
    return s;
}

template <class T> T rd(const std::vector<std::uint8_t> &b, std::size_t off) {
    if (off + sizeof(T) > b.size()) {
        throw std::runtime_error("read past the end of a snapshot record");
    }
    T v;
    std::memcpy(&v, b.data() + off, sizeof(T));
    return v;
}

struct GoiImport {
    struct Maps {
        std::map<std::uint64_t, b2Body *> body;
        std::map<std::uint64_t, b2Fixture *> fixture;
        std::map<std::uint64_t, b2FixtureProxy *> proxy;
    };

    static std::vector<std::uint64_t> chain(const Snapshot &s, char tag, std::uint64_t head, std::size_t next) {
        std::vector<std::uint64_t> out;
        for (std::uint64_t a = head; a != 0; a = rd<std::uint64_t>(s.at(tag, a), next)) {
            out.push_back(a);
        }
        return out;
    }

    static b2Shape *make_shape(const std::vector<std::uint8_t> &sh, b2PolygonShape &poly, b2CircleShape &circle) {
        int type = rd<int>(sh, native::shape::type);
        if (type == b2Shape::e_polygon) {
            poly.m_radius = rd<float>(sh, native::shape::radius);
            poly.m_centroid = rd<b2Vec2>(sh, native::shape::centre);
            std::memcpy(poly.m_vertices, sh.data() + native::shape::vertices, sizeof poly.m_vertices);
            std::memcpy(poly.m_normals, sh.data() + native::shape::normals, sizeof poly.m_normals);
            poly.m_count = rd<int>(sh, native::shape::count);
            return &poly;
        }
        if (type == b2Shape::e_circle) {
            circle.m_radius = rd<float>(sh, native::shape::radius);
            circle.m_p = rd<b2Vec2>(sh, native::shape::centre);
            return &circle;
        }
        throw std::runtime_error("snapshot shape type " + std::to_string(type) + " is not imported");
    }

    static void set_body(b2Body *b, const std::vector<std::uint8_t> &B) {
        b->m_flags = rd<std::uint16_t>(B, native::body::flags);
        b->m_xf = rd<b2Transform>(B, native::body::transform);
        b->m_sweep = rd<b2Sweep>(B, native::body::sweep);
        b->m_linearVelocity = rd<b2Vec2>(B, native::body::velocity);
        b->m_angularVelocity = rd<float>(B, native::body::angular_velocity);
        b->m_force = rd<b2Vec2>(B, native::body::force);
        b->m_torque = rd<float>(B, native::body::torque);
        b->m_mass = rd<float>(B, native::body::mass);
        b->m_invMass = rd<float>(B, native::body::inv_mass);
        b->m_I = rd<float>(B, native::body::inertia);
        b->m_invI = rd<float>(B, native::body::inv_inertia);
        b->m_linearDamping = rd<float>(B, native::body::linear_damping);
        b->m_angularDamping = rd<float>(B, native::body::angular_damping);
        b->m_gravityScale = rd<float>(B, native::body::gravity_scale);
        b->m_sleepTime = rd<float>(B, native::body::sleep_time);
    }

    static void add_joint(b2World &w, const Snapshot &s, std::uint64_t addr, const Maps &m) {
        const auto &J = s.at('J', addr);
        int type = rd<int>(J, native::joint::type);
        b2Body *a = m.body.at(rd<std::uint64_t>(J, native::joint::body_a)),
               *b = m.body.at(rd<std::uint64_t>(J, native::joint::body_b));
        b2RevoluteJointDef rev;
        b2PrismaticJointDef pri;
        b2WeldJointDef weld;
        b2JointDef *def = type == e_revoluteJoint    ? static_cast<b2JointDef *>(&rev)
                          : type == e_prismaticJoint ? static_cast<b2JointDef *>(&pri)
                          : type == e_weldJoint      ? static_cast<b2JointDef *>(&weld)
                                                     : nullptr;
        if (def == nullptr) {
            throw std::runtime_error("snapshot joint type " + std::to_string(type) + " is not imported");
        }
        def->bodyA = a;
        def->bodyB = b;
        def->collideConnected = rd<bool>(J, native::joint::collide_connected);
        b2Joint *j = w.CreateJoint(def);
        std::size_t size = type == e_revoluteJoint    ? sizeof(b2RevoluteJoint)
                           : type == e_prismaticJoint ? sizeof(b2PrismaticJoint)
                                                      : sizeof(b2WeldJoint);
        if (J.size() != size) {
            throw std::runtime_error("snapshot joint size differs from this build's");
        }
        // every field past the b2Joint base is a plain scalar with the game's layout
        std::memcpy(reinterpret_cast<std::uint8_t *>(j) + sizeof(b2Joint), J.data() + sizeof(b2Joint),
                    size - sizeof(b2Joint));
    }

    static void add_contact(b2World &w, const Snapshot &s, std::uint64_t addr, const Maps &m) {
        const auto &C = s.at('C', addr);
        b2Fixture *fa = m.fixture.at(rd<std::uint64_t>(C, native::contact::fixture_a)),
                  *fb = m.fixture.at(rd<std::uint64_t>(C, native::contact::fixture_b));
        b2Contact *c = b2Contact::Create(fa, rd<int>(C, native::contact::index_a), fb,
                                         rd<int>(C, native::contact::index_b), &w.m_blockAllocator);
        if (c == nullptr) {
            throw std::runtime_error("b2Contact::Create refused a snapshot contact");
        }
        b2ContactManager &cm = w.m_contactManager;
        // same insertion as b2ContactManager::AddPair, so lists keep the game's order
        c->m_prev = nullptr;
        c->m_next = cm.m_contactList;
        if (cm.m_contactList != nullptr) {
            cm.m_contactList->m_prev = c;
        }
        cm.m_contactList = c;
        b2Body *ba = fa->GetBody(), *bb = fb->GetBody();
        c->m_nodeA = {bb, c, nullptr, ba->m_contactList};
        if (ba->m_contactList != nullptr) {
            ba->m_contactList->prev = &c->m_nodeA;
        }
        ba->m_contactList = &c->m_nodeA;
        c->m_nodeB = {ba, c, nullptr, bb->m_contactList};
        if (bb->m_contactList != nullptr) {
            bb->m_contactList->prev = &c->m_nodeB;
        }
        bb->m_contactList = &c->m_nodeB;
        ++cm.m_contactCount;
        c->m_flags = rd<std::uint32_t>(C, native::contact::flags);
        c->m_manifold = rd<b2Manifold>(C, native::contact::manifold);
        c->m_toiCount = rd<int>(C, native::contact::toi_count);
        c->m_toi = rd<float>(C, native::contact::toi);
        c->m_friction = rd<float>(C, native::contact::friction);
        c->m_restitution = rd<float>(C, native::contact::restitution);
        c->m_tangentSpeed = rd<float>(C, native::contact::tangent_speed);
    }

    static void set_tree(b2World &w, const Snapshot &s, const Maps &m) {
        const auto &W = s.world();
        b2BroadPhase &bp = w.m_contactManager.m_broadPhase;
        b2DynamicTree &t = bp.m_tree;
        const auto &N = s.recs.at('N').begin()->second;
        int capacity = rd<int>(W, native::tail::tree_capacity);
        b2Free(t.m_nodes);
        t.m_nodes = static_cast<b2TreeNode *>(b2Alloc(capacity * static_cast<int>(sizeof(b2TreeNode))));
        for (int i = 0; i < capacity; ++i) {
            std::size_t o = static_cast<std::size_t>(i) * native::node::end;
            b2TreeNode &n = t.m_nodes[i];
            n.aabb = rd<b2AABB>(N, o);
            n.parent = rd<int>(N, o + native::node::parent);
            n.child1 = rd<int>(N, o + native::node::child1);
            n.child2 = rd<int>(N, o + native::node::child2);
            n.height = rd<int>(N, o + native::node::height);
            // free nodes (height -1) keep stale userData in the game; only live leaves point at a proxy
            n.userData = n.height >= 0 && n.child1 == b2_nullNode
                             ? m.proxy.at(rd<std::uint64_t>(N, o + native::node::proxy))
                             : nullptr;
        }
        t.m_root = rd<int>(W, native::tail::tree);
        t.m_nodeCount = rd<int>(W, native::tail::tree_node_count);
        t.m_nodeCapacity = capacity;
        t.m_freeList = rd<int>(W, native::tail::tree_free_list);
        t.m_path = rd<std::uint32_t>(W, native::tail::tree_path);
        t.m_insertionCount = rd<int>(W, native::tail::tree_insertions);
        bp.m_proxyCount = rd<int>(W, native::tail::proxy_count);
        bp.m_moveCount = 0;
        int moves = rd<int>(W, native::tail::move_count);
        if (moves > 0) {
            const auto &M = s.recs.at('M').begin()->second;
            for (int k = 0; k < moves; ++k) {
                bp.BufferMove(rd<int>(M, static_cast<std::size_t>(k) * 4));
            }
        }
    }

    struct World {
        std::unique_ptr<GameFilter> filter;
        std::unique_ptr<b2World> world;
        Maps maps;
    };

    // the inputs of Unity's contact filter: U records per fixture, the L layer matrix, the I IgnoreCollision table
    static std::unique_ptr<GameFilter> make_filter(const Snapshot &s, const Maps &m) {
        if (!s.recs.contains('U') || !s.recs.contains('L') || !s.recs.contains('I')) {
            throw std::runtime_error("snapshot has no contact filter records (U, L, I); dump it again");
        }
        auto f = std::make_unique<GameFilter>();
        std::map<std::uint64_t, int> id;
        for (const auto &[addr, fx] : m.fixture) {
            const auto &U = s.at('U', addr);
            id[rd<std::uint64_t>(U, 0)] = rd<int>(U, 8);
            if (rd<std::uint8_t>(U, 17) != 0) {
                throw std::runtime_error("snapshot fixture uses an effector, which the filter does not model");
            }
            GameFilter::bind(fx, f->colliders.size());
            f->colliders.push_back(
                {rd<int>(U, 8), rd<int>(U, 12), rd<std::uint8_t>(U, 16) != 0, rd<std::uint8_t>(U, 18) != 0});
        }
        const auto &L = s.recs.at('L').begin()->second;
        for (std::size_t i = 0; i < 32; ++i) {
            f->layer_mask.at(i) = rd<std::uint32_t>(L, i * 4);
        }
        const auto &I = s.recs.at('I').begin()->second;
        for (std::size_t o = 0; o + native::ignored::end <= I.size(); o += native::ignored::end) {
            if (rd<std::uint32_t>(I, o) < 0xfffffffeU) {
                f->ignored.insert(std::minmax(id.at(rd<std::uint64_t>(I, o + native::ignored::collider_lo)),
                                              id.at(rd<std::uint64_t>(I, o + native::ignored::collider_hi))));
            }
        }
        return f;
    }

    static World load(const Snapshot &s) {
        const auto &W = s.world();
        auto w = std::make_unique<b2World>(rd<b2Vec2>(W, native::tail::gravity));
        Maps m;
        auto bodies = chain(s, 'B', rd<std::uint64_t>(W, native::tail::bodies), native::body::next);
        // creation prepends, so build in reverse to keep the game's list order
        for (auto it = bodies.rbegin(); it != bodies.rend(); ++it) {
            const auto &B = s.at('B', *it);
            b2BodyDef d;
            d.type = static_cast<b2BodyType>(rd<int>(B, native::body::type));
            b2Body *b = w->CreateBody(&d);
            m.body[*it] = b;
            auto fixtures = chain(s, 'F', rd<std::uint64_t>(B, native::body::fixtures), native::fixture::next);
            for (auto f = fixtures.rbegin(); f != fixtures.rend(); ++f) {
                const auto &F = s.at('F', *f);
                b2PolygonShape poly;
                b2CircleShape circle;
                b2FixtureDef fd;
                fd.shape = make_shape(s.at('S', rd<std::uint64_t>(F, native::fixture::shape)), poly, circle);
                fd.density = rd<float>(F, native::fixture::density);
                fd.friction = rd<float>(F, native::fixture::friction);
                fd.restitution = rd<float>(F, native::fixture::restitution);
                fd.filter = rd<b2Filter>(F, native::fixture::filter);
                fd.isSensor = rd<bool>(F, native::fixture::sensor);
                b2Fixture *fx = b->CreateFixture(&fd);
                m.fixture[*f] = fx;
                int count = rd<int>(F, native::fixture::proxy_count);
                if (count != fx->m_proxyCount) {
                    throw std::runtime_error("fixture proxy count differs from the snapshot");
                }
                auto pa = rd<std::uint64_t>(F, native::fixture::proxies);
                for (int i = 0; i < count; ++i) {
                    const auto &P = s.at('P', pa);
                    fx->m_proxies[i].aabb = rd<b2AABB>(P, static_cast<std::size_t>(i) * native::proxy::end);
                    fx->m_proxies[i].proxyId =
                        rd<int>(P, static_cast<std::size_t>(i) * native::proxy::end + native::proxy::id);
                    m.proxy[pa + static_cast<std::uint64_t>(i) * native::proxy::end] = &fx->m_proxies[i];
                }
            }
        }
        for (auto &[addr, b] : m.body) {
            set_body(b, s.at('B', addr));
        }
        auto joints = chain(s, 'J', rd<std::uint64_t>(W, native::tail::joints), native::joint::next);
        for (auto it = joints.rbegin(); it != joints.rend(); ++it) {
            add_joint(*w, s, *it, m);
        }
        auto contacts = chain(s, 'C', rd<std::uint64_t>(W, native::tail::contacts), native::contact::next);
        for (auto it = contacts.rbegin(); it != contacts.rend(); ++it) {
            add_contact(*w, s, *it, m);
        }
        set_tree(*w, s, m);
        w->m_flags = rd<int>(W, native::tail::flags);
        w->m_allowSleep = rd<bool>(W, native::tail::allow_sleep);
        w->m_inv_dt0 = rd<float>(W, native::tail::inv_dt0);
        w->m_warmStarting = rd<bool>(W, native::tail::warm_starting);
        w->m_continuousPhysics = rd<bool>(W, native::tail::continuous);
        w->m_subStepping = rd<bool>(W, native::tail::sub_stepping);
        w->m_stepComplete = rd<bool>(W, native::tail::step_complete);
        check_edges(s, m);
        auto filter = make_filter(s, m);
        w->SetContactFilter(filter.get());
        return {std::move(filter), std::move(w), std::move(m)};
    }

    // the first words of a field read as floats, so a diff shows its size
    static std::string floats(const void *p, std::size_t n) {
        std::string r;
        for (std::size_t k = 0; k + 4 <= n && k < 32; k += 4) {
            float f = 0.0F;
            std::memcpy(&f, static_cast<const std::uint8_t *>(p) + k, 4);
            char b[24];
            std::snprintf(b, sizeof b, " %.9g", static_cast<double>(f));
            r += b;
        }
        return r;
    }

    template <class T>
    static void same(std::vector<std::string> &out, const std::string &what, const T &ours,
                     const std::vector<std::uint8_t> &rec, std::size_t off) {
        // NOLINTNEXTLINE(bugprone-suspicious-memory-comparison): bit identity is the test; these types have no padding
        if (std::memcmp(&ours, rec.data() + off, sizeof(T)) != 0) {
            out.push_back(what + ":" + floats(&ours, sizeof(T)) + " vs game" + floats(rec.data() + off, sizeof(T)));
        }
    }

    // every field of `w` that differs bit for bit from the snapshot `s` of the game, named
    static std::vector<std::string> diff(const World &w, const Snapshot &s) {
        std::vector<std::string> out;
        const auto &W = s.world();
        auto bodies = chain(s, 'B', rd<std::uint64_t>(W, native::tail::bodies), native::body::next);
        int i = 0;
        for (b2Body *b = w.world->m_bodyList; b != nullptr; b = b->m_next, ++i) {
            const auto &B = s.at('B', bodies.at(static_cast<std::size_t>(i)));
            std::string n = "body " + std::to_string(i) + " ";
            same(out, n + "flags", b->m_flags, B, native::body::flags);
            same(out, n + "xf", b->m_xf, B, native::body::transform);
            same(out, n + "sweep", b->m_sweep, B, native::body::sweep);
            same(out, n + "v", b->m_linearVelocity, B, native::body::velocity);
            same(out, n + "w", b->m_angularVelocity, B, native::body::angular_velocity);
            same(out, n + "force", b->m_force, B, native::body::force);
            same(out, n + "torque", b->m_torque, B, native::body::torque);
            same(out, n + "sleepTime", b->m_sleepTime, B, native::body::sleep_time);
        }
        if (i != static_cast<int>(bodies.size())) {
            out.push_back("body count " + std::to_string(i) + " vs game " + std::to_string(bodies.size()));
        }
        for (auto &[addr, fx] : w.maps.fixture) {
            const auto &F = s.at('F', addr);
            const auto &P = s.at('P', rd<std::uint64_t>(F, native::fixture::proxies));
            same(out, "friction of fixture " + std::to_string(addr), fx->m_friction, F, native::fixture::friction);
            same(out, "restitution of fixture " + std::to_string(addr), fx->m_restitution, F,
                 native::fixture::restitution);
            for (int k = 0; k < fx->m_proxyCount; ++k) {
                std::size_t o = static_cast<std::size_t>(k) * native::proxy::end;
                same(out, "proxy aabb of fixture " + std::to_string(addr), fx->m_proxies[k].aabb, P, o);
                same(out, "proxy id of fixture " + std::to_string(addr), fx->m_proxies[k].proxyId, P,
                     o + native::proxy::id);
            }
        }
        const b2DynamicTree &t = w.world->m_contactManager.m_broadPhase.m_tree;
        const auto &N = s.recs.at('N').begin()->second;
        same(out, "tree root", t.m_root, W, native::tail::tree);
        if (static_cast<std::size_t>(t.m_nodeCapacity) * native::node::end != N.size()) {
            out.push_back("tree capacity");
        } else {
            for (int k = 0; k < t.m_nodeCapacity; ++k) {
                const b2TreeNode &n = t.m_nodes[k];
                std::size_t o = static_cast<std::size_t>(k) * native::node::end;
                std::string nn = "tree node " + std::to_string(k) + " ";
                same(out, nn + "aabb", n.aabb, N, o);
                same(out, nn + "parent", n.parent, N, o + native::node::parent);
                same(out, nn + "children", n.child1, N, o + native::node::child1);
                same(out, nn + "children", n.child2, N, o + native::node::child2);
                same(out, nn + "height", n.height, N, o + native::node::height);
            }
        }
        auto joints = chain(s, 'J', rd<std::uint64_t>(W, native::tail::joints), native::joint::next);
        i = 0;
        for (b2Joint *j = w.world->GetJointList(); j != nullptr; j = j->GetNext(), ++i) {
            const auto &J = s.at('J', joints.at(static_cast<std::size_t>(i)));
            if (std::memcmp(reinterpret_cast<const std::uint8_t *>(j) + sizeof(b2Joint), J.data() + sizeof(b2Joint),
                            J.size() - sizeof(b2Joint)) != 0) {
                out.push_back("joint " + std::to_string(i) + " state");
            }
        }
        auto contacts = chain(s, 'C', rd<std::uint64_t>(W, native::tail::contacts), native::contact::next);
        if (static_cast<int>(contacts.size()) != w.world->m_contactManager.m_contactCount) {
            out.push_back("contact count " + std::to_string(w.world->m_contactManager.m_contactCount) + " vs game " +
                          std::to_string(contacts.size()));
        }
        i = 0;
        for (b2Contact *c = w.world->m_contactManager.m_contactList;
             c != nullptr && i < static_cast<int>(contacts.size()); c = c->m_next, ++i) {
            const auto &C = s.at('C', contacts[static_cast<std::size_t>(i)]);
            std::string n = "contact " + std::to_string(i) + " ";
            if (w.maps.fixture.at(rd<std::uint64_t>(C, native::contact::fixture_a)) != c->m_fixtureA ||
                w.maps.fixture.at(rd<std::uint64_t>(C, native::contact::fixture_b)) != c->m_fixtureB) {
                out.push_back(n + "pair (list order differs; later contacts not compared)");
                pair_sets(out, w, s, contacts);
                break;
            }
            same(out, n + "flags", c->m_flags, C, native::contact::flags);
            same_manifold(out, n + "manifold", c->m_manifold, C);
            same(out, n + "toiCount", c->m_toiCount, C, native::contact::toi_count);
            same(out, n + "toi", c->m_toi, C, native::contact::toi);
            same(out, n + "friction", c->m_friction, C, native::contact::friction);
            same(out, n + "restitution", c->m_restitution, C, native::contact::restitution);
            same(out, n + "tangentSpeed", c->m_tangentSpeed, C, native::contact::tangent_speed);
        }
        return out;
    }

    // a new contact sets only pointCount, so the rest of a 0-point manifold is stale block-allocator memory
    static void same_manifold(std::vector<std::string> &out, const std::string &what, const b2Manifold &m,
                              const std::vector<std::uint8_t> &C) {
        same(out, what + " pointCount", m.pointCount, C, native::contact::point_count);
        if (m.pointCount == 0 || m.pointCount != rd<std::int32_t>(C, native::contact::point_count)) {
            return;
        }
        same(out, what + " type", m.type, C, native::contact::manifold_type);
        same(out, what + " localNormal", m.localNormal, C, native::contact::local_normal);
        same(out, what + " localPoint", m.localPoint, C, native::contact::local_point);
        for (int k = 0; k < m.pointCount; ++k) {
            same(out, what + " point " + std::to_string(k), m.points[k], C,
                 native::contact::manifold + native::manifold_point::end * static_cast<std::size_t>(k));
        }
    }

    // names the contacts only one side has, by game fixture address and body index
    static void pair_sets(std::vector<std::string> &out, const World &w, const Snapshot &s,
                          const std::vector<std::uint64_t> &contacts) {
        std::map<const b2Fixture *, std::uint64_t> addr;
        for (const auto &[a, f] : w.maps.fixture) {
            addr[f] = a;
        }
        std::map<const b2Body *, int> index;
        int i = 0;
        for (const b2Body *b = w.world->m_bodyList; b != nullptr; b = b->m_next) {
            index[b] = i++;
        }
        auto name = [&](std::uint64_t fa, std::uint64_t fb) {
            const b2Fixture *a = w.maps.fixture.at(fa), *b = w.maps.fixture.at(fb);
            return std::to_string(fa) + " (body " + std::to_string(index.at(a->m_body)) +
                   (a->m_isSensor ? " sensor" : "") + ") / " + std::to_string(fb) + " (body " +
                   std::to_string(index.at(b->m_body)) + (b->m_isSensor ? " sensor" : "") + ")";
        };
        std::set<std::pair<std::uint64_t, std::uint64_t>> game, ours;
        for (std::uint64_t c : contacts) {
            const auto &C = s.at('C', c);
            game.insert(
                {rd<std::uint64_t>(C, native::contact::fixture_a), rd<std::uint64_t>(C, native::contact::fixture_b)});
        }
        for (const b2Contact *c = w.world->m_contactManager.m_contactList; c != nullptr; c = c->m_next) {
            ours.insert({addr.at(c->m_fixtureA), addr.at(c->m_fixtureB)});
        }
        for (const auto &p : ours) {
            if (!game.contains(p)) {
                out.push_back("only ours: " + name(p.first, p.second));
            }
        }
        for (const auto &p : game) {
            if (!ours.contains(p)) {
                out.push_back("only the game's: " + name(p.first, p.second));
            }
        }
    }

    // body contact edge lists must come out in the game's order, since island search walks them
    static void check_edges(const Snapshot &s, const Maps &m) {
        for (auto &[addr, b] : m.body) {
            const auto &B = s.at('B', addr);
            b2ContactEdge *e = b->m_contactList;
            for (std::uint64_t ge = rd<std::uint64_t>(B, native::body::contact_edges); ge != 0; e = e->next) {
                std::uint64_t gc = 0;
                for (auto &[ca, C] : s.recs.at('C')) {
                    if (ge == ca + native::contact::node_a || ge == ca + native::contact::node_b) {
                        gc = ca;
                    }
                }
                if (e == nullptr || gc == 0) {
                    throw std::runtime_error("body contact edge list is shorter than the snapshot's");
                }
                const auto &C = s.at('C', gc);
                if (m.fixture.at(rd<std::uint64_t>(C, native::contact::fixture_a)) != e->contact->m_fixtureA ||
                    m.fixture.at(rd<std::uint64_t>(C, native::contact::fixture_b)) != e->contact->m_fixtureB) {
                    throw std::runtime_error("body contact edge order differs from the snapshot");
                }
                ge = rd<std::uint64_t>(C, ge - gc + native::contact_edge::next);
            }
            if (e != nullptr) {
                throw std::runtime_error("body contact edge list is longer than the snapshot's");
            }
        }
    }
};

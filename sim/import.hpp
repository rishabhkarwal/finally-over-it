#pragma once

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
#include <type_traits>
#include <vector>

// A snapshot of the game's b2World: raw objects as they sit in game memory, keyed by their game address.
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
    std::memcpy(static_cast<void *>(&v), b.data() + off, sizeof(T));
    return v;
}

struct GoiImport {
    // a recorded object seen as this Box2D's own type, whose fields sit where the game's do; `skip` bytes come first
    template <class T> static const T &as(const std::vector<std::uint8_t> &rec, std::size_t skip = 0) {
        if (skip + sizeof(T) > rec.size()) {
            throw std::runtime_error("a snapshot record is shorter than its Box2D object");
        }
        return *reinterpret_cast<const T *>(rec.data() + skip);
    }
    // the game puts its own words before a fixture's fields and before a contact's TOI fields
    static const b2Fixture &fixture(const std::vector<std::uint8_t> &F) {
        return as<b2Fixture>(F, F.size() - sizeof(b2Fixture));
    }
    static const b2Contact &contact_tail(const std::vector<std::uint8_t> &C) {
        return as<b2Contact>(C, C.size() - sizeof(b2Contact));
    }
    // density is the one fixture field the game keeps a word later
    static float density(const std::vector<std::uint8_t> &F) {
        return rd<float>(F, F.size() - sizeof(b2Fixture) + sizeof(float));
    }
    // a field of the recorded b2World, found by where `ours` holds it; the record starts 8 bytes before m_flags
    template <class T> static T world_field(const Snapshot &s, const b2World &ours, const T &field) {
        const auto from = reinterpret_cast<const char *>(&field) - reinterpret_cast<const char *>(&ours.m_flags);
        return rd<T>(s.world(), static_cast<std::size_t>(from + 8));
    }
    static std::uint64_t address(const void *game) { return reinterpret_cast<std::uint64_t>(game); }

    struct Maps {
        std::map<std::uint64_t, b2Body *> body;
        std::map<std::uint64_t, b2Fixture *> fixture;
        std::map<std::uint64_t, b2FixtureProxy *> proxy;
    };

    // the addresses of a linked list in the game, first to last
    template <class T> static std::vector<std::uint64_t> chain(const Snapshot &s, char tag, const T *head) {
        std::vector<std::uint64_t> out;
        while (head != nullptr) {
            out.push_back(address(head));
            const auto &rec = s.at(tag, out.back());
            if constexpr (std::is_same_v<T, b2Fixture>) {
                head = fixture(rec).m_next;
            } else {
                head = as<T>(rec).m_next;
            }
        }
        return out;
    }
    static std::vector<std::uint64_t> joints(const Snapshot &s, const b2World &ours) {
        return chain(s, 'J', world_field(s, ours, ours.m_jointList));
    }

    static b2Shape *make_shape(const std::vector<std::uint8_t> &sh, b2PolygonShape &poly, b2CircleShape &circle) {
        const int type = as<b2Shape>(sh).m_type;
        if (type == b2Shape::e_polygon) {
            poly = as<b2PolygonShape>(sh);
            return &poly;
        }
        if (type == b2Shape::e_circle) {
            circle = as<b2CircleShape>(sh);
            return &circle;
        }
        throw std::runtime_error("snapshot shape type " + std::to_string(type) + " is not imported");
    }

    static void set_body(b2Body *b, const b2Body &game) {
        b->m_flags = game.m_flags;
        b->m_xf = game.m_xf;
        b->m_sweep = game.m_sweep;
        b->m_linearVelocity = game.m_linearVelocity;
        b->m_angularVelocity = game.m_angularVelocity;
        b->m_force = game.m_force;
        b->m_torque = game.m_torque;
        b->m_mass = game.m_mass;
        b->m_invMass = game.m_invMass;
        b->m_I = game.m_I;
        b->m_invI = game.m_invI;
        b->m_linearDamping = game.m_linearDamping;
        b->m_angularDamping = game.m_angularDamping;
        b->m_gravityScale = game.m_gravityScale;
        b->m_sleepTime = game.m_sleepTime;
    }

    static void add_joint(b2World &w, const Snapshot &s, std::uint64_t addr, const Maps &m) {
        const auto &J = s.at('J', addr);
        const auto &game = as<b2Joint>(J);
        const int type = game.m_type;
        b2Body *a = m.body.at(address(game.m_bodyA)), *b = m.body.at(address(game.m_bodyB));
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
        def->collideConnected = game.m_collideConnected;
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
        const auto &game = as<b2Contact>(C);
        b2Fixture *fa = m.fixture.at(address(game.m_fixtureA)), *fb = m.fixture.at(address(game.m_fixtureB));
        b2Contact *c = b2Contact::Create(fa, game.m_indexA, fb, game.m_indexB, &w.m_blockAllocator);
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
        c->m_flags = game.m_flags;
        c->m_manifold = game.m_manifold;
        const b2Contact &tail = contact_tail(C);
        c->m_toiCount = tail.m_toiCount;
        c->m_toi = tail.m_toi;
        c->m_friction = tail.m_friction;
        c->m_restitution = tail.m_restitution;
        c->m_tangentSpeed = tail.m_tangentSpeed;
    }

    static void set_tree(b2World &w, const Snapshot &s, const Maps &m) {
        b2BroadPhase &bp = w.m_contactManager.m_broadPhase;
        b2DynamicTree &t = bp.m_tree;
        const auto field = [&](const auto &ours) { return world_field(s, w, ours); };
        const auto &N = s.recs.at('N').begin()->second;
        const int capacity = field(t.m_nodeCapacity);
        b2Free(t.m_nodes);
        t.m_nodes = static_cast<b2TreeNode *>(b2Alloc(capacity * static_cast<int>(sizeof(b2TreeNode))));
        for (int i = 0; i < capacity; ++i) {
            b2TreeNode &n = t.m_nodes[i];
            n = as<b2TreeNode>(N, static_cast<std::size_t>(i) * sizeof(b2TreeNode));
            // free nodes (height -1) keep stale userData in the game; only live leaves point at a proxy
            n.userData = n.height >= 0 && n.child1 == b2_nullNode ? m.proxy.at(address(n.userData)) : nullptr;
        }
        t.m_root = field(t.m_root);
        t.m_nodeCount = field(t.m_nodeCount);
        t.m_nodeCapacity = capacity;
        t.m_freeList = field(t.m_freeList);
        t.m_path = field(t.m_path);
        t.m_insertionCount = field(t.m_insertionCount);
        bp.m_proxyCount = field(bp.m_proxyCount);
        const int moves = field(bp.m_moveCount);
        bp.m_moveCount = 0;
        if (moves > 0) {
            const auto &M = s.recs.at('M').begin()->second;
            for (int k = 0; k < moves; ++k) {
                bp.BufferMove(rd<int>(M, static_cast<std::size_t>(k) * sizeof(int)));
            }
        }
    }

    struct World {
        std::unique_ptr<GameFilter> filter;
        std::unique_ptr<b2World> world;
        Maps maps;
    };

    // the game's b2Body::ResetMassData: the shapes give the centre and the inertia's shape, the Rigidbody2D its mass
    static void set_mass(b2Body *b, float mass) {
        b->m_mass = b->m_invMass = b->m_I = b->m_invI = 0.0F;
        b->m_sweep.localCenter.SetZero();
        if (b->m_type == b2_dynamicBody) {
            float shapes = 0.0F;
            b2Vec2 centre = b2Vec2_zero;
            for (const b2Fixture *f = b->m_fixtureList; f != nullptr; f = f->m_next) {
                if (f->m_density == 0.0F || f->m_isSensor) {
                    continue;
                }
                b2MassData d;
                f->GetMassData(&d);
                shapes += d.mass;
                centre += d.mass * d.center;
                b->m_I += d.I;
            }
            shapes = shapes > 0.0F ? shapes : 1.0F;
            centre *= 1.0F / shapes;
            b->m_mass = b2Clamp(mass, 1e-4F, 1e6F);
            b->m_invMass = 1.0F / b->m_mass;
            if (b->IsFixedRotation()) {
                b->m_I = 0.0F;
            } else {
                b->m_I = b->m_I > 0.0F ? (b->m_mass / shapes) * (b->m_I - shapes * b2Dot(centre, centre)) : 1.0F;
                b->m_invI = 1.0F / b->m_I;
            }
            b->m_sweep.localCenter = centre;
        }
        b->m_sweep.c0 = b->m_sweep.c = b2Mul(b->m_xf, b->m_sweep.localCenter);
        b->m_linearVelocity.SetZero();
    }

    // Unity's contact filter: a U record per fixture, the L layer matrix, the I pairs of colliders that ignore each other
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
        for (std::size_t o = 0; o < I.size(); o += 2 * sizeof(std::uint64_t)) {
            f->ignored.insert(std::minmax(id.at(rd<std::uint64_t>(I, o)), id.at(rd<std::uint64_t>(I, o + 8))));
        }
        return f;
    }

    static World load(const Snapshot &s) {
        auto w = std::make_unique<b2World>(b2Vec2_zero);
        const auto field = [&](const auto &ours) { return world_field(s, *w, ours); };
        w->m_gravity = field(w->m_gravity);
        Maps m;
        auto bodies = chain(s, 'B', field(w->m_bodyList));
        // creation prepends, so build in reverse to keep the game's list order
        for (auto it = bodies.rbegin(); it != bodies.rend(); ++it) {
            const auto &game = as<b2Body>(s.at('B', *it));
            b2BodyDef d;
            d.type = game.m_type;
            b2Body *b = w->CreateBody(&d);
            m.body[*it] = b;
            auto fixtures = chain(s, 'F', static_cast<const b2Fixture *>(game.m_fixtureList));
            for (auto f = fixtures.rbegin(); f != fixtures.rend(); ++f) {
                const auto &F = s.at('F', *f);
                const b2Fixture &from = fixture(F);
                b2PolygonShape poly;
                b2CircleShape circle;
                b2FixtureDef fd;
                fd.shape = make_shape(s.at('S', address(from.m_shape)), poly, circle);
                fd.density = density(F);
                fd.friction = from.m_friction;
                fd.restitution = from.m_restitution;
                fd.filter = from.m_filter;
                fd.isSensor = from.m_isSensor;
                b2Fixture *fx = b->CreateFixture(&fd);
                m.fixture[*f] = fx;
                if (from.m_proxyCount != fx->m_proxyCount) {
                    throw std::runtime_error("fixture proxy count differs from the snapshot");
                }
                for (int i = 0; i < fx->m_proxyCount; ++i) {
                    const auto &proxy = as<b2FixtureProxy>(s.at('P', address(from.m_proxies)),
                                                           static_cast<std::size_t>(i) * sizeof(b2FixtureProxy));
                    fx->m_proxies[i].aabb = proxy.aabb;
                    fx->m_proxies[i].proxyId = proxy.proxyId;
                    m.proxy[address(from.m_proxies + i)] = &fx->m_proxies[i];
                }
            }
        }
        for (auto &[addr, b] : m.body) {
            set_body(b, as<b2Body>(s.at('B', addr)));
        }
        const auto game_joints = joints(s, *w);
        for (auto it = game_joints.rbegin(); it != game_joints.rend(); ++it) {
            add_joint(*w, s, *it, m);
        }
        auto contacts = chain(s, 'C', field(w->m_contactManager.m_contactList));
        for (auto it = contacts.rbegin(); it != contacts.rend(); ++it) {
            add_contact(*w, s, *it, m);
        }
        set_tree(*w, s, m);
        w->m_flags = field(w->m_flags);
        w->m_allowSleep = field(w->m_allowSleep);
        w->m_inv_dt0 = field(w->m_inv_dt0);
        w->m_warmStarting = field(w->m_warmStarting);
        w->m_continuousPhysics = field(w->m_continuousPhysics);
        w->m_subStepping = field(w->m_subStepping);
        w->m_stepComplete = field(w->m_stepComplete);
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
    static void same(std::vector<std::string> &out, const std::string &what, const T &ours, const T &game) {
        // NOLINTNEXTLINE(bugprone-suspicious-memory-comparison): bit identity is the test; these types have no padding
        if (std::memcmp(&ours, &game, sizeof(T)) != 0) {
            out.push_back(what + ":" + floats(&ours, sizeof(T)) + " vs game" + floats(&game, sizeof(T)));
        }
    }

    // a world we built ourselves knows no game addresses: its bodies and fixtures take them by place in the lists
    static void name_by_place(World &w, const Snapshot &s) {
        b2Body *b = w.world->m_bodyList;
        for (const std::uint64_t body : chain(s, 'B', world_field(s, *w.world, w.world->m_bodyList))) {
            if (b == nullptr) {
                throw std::runtime_error("the built world has fewer bodies than the recorded one");
            }
            w.maps.body[body] = b;
            b2Fixture *f = b->m_fixtureList;
            const b2Fixture *first = as<b2Body>(s.at('B', body)).m_fixtureList;
            for (const std::uint64_t fixture : chain(s, 'F', first)) {
                if (f == nullptr) {
                    throw std::runtime_error("a built body has fewer fixtures than the recorded one");
                }
                w.maps.fixture[fixture] = f;
                f = f->m_next;
            }
            b = b->m_next;
        }
    }

    // a joint's own fields as bytes, laid out like `j`, with the padding the compiler leaves unset made zero
    static std::vector<std::uint8_t> joint_state(const b2Joint &j, const std::uint8_t *from, std::size_t size) {
        std::vector<std::uint8_t> bytes(from + sizeof(b2Joint), from + size);
        const auto *start = reinterpret_cast<const std::uint8_t *>(&j) + sizeof(b2Joint);
        const std::uint8_t *stop = start - sizeof(b2Joint) + size;
        const auto clear = [&](const void *begin, const void *end) {
            std::fill(bytes.begin() + (static_cast<const std::uint8_t *>(begin) - start),
                      bytes.begin() + (static_cast<const std::uint8_t *>(end) - start), std::uint8_t{0});
        };
        if (j.GetType() == e_revoluteJoint) {
            const auto &r = static_cast<const b2RevoluteJoint &>(j);
            clear(&r.m_enableMotor + 1, &r.m_maxMotorTorque);
            clear(&r.m_enableLimit + 1, &r.m_referenceAngle);
        } else if (j.GetType() == e_prismaticJoint) {
            const auto &p = static_cast<const b2PrismaticJoint &>(j);
            clear(&p.m_enableMotor + 1, &p.m_limitState);
            clear(&p.m_motorMass + 1, stop);
        } else if (j.GetType() == e_weldJoint) {
            const auto &w = static_cast<const b2WeldJoint &>(j);
            clear(&w.m_mass + 1, stop);
        }
        return bytes;
    }

    // every field of `w` that differs bit for bit from the snapshot `s` of the game, named
    static std::vector<std::string> diff(const World &w, const Snapshot &s) {
        std::vector<std::string> out;
        const auto field = [&](const auto &ours) { return world_field(s, *w.world, ours); };
        auto bodies = chain(s, 'B', field(w.world->m_bodyList));
        int i = 0;
        for (b2Body *b = w.world->m_bodyList; b != nullptr; b = b->m_next, ++i) {
            const auto &game = as<b2Body>(s.at('B', bodies.at(static_cast<std::size_t>(i))));
            std::string n = "body " + std::to_string(i) + " ";
            same(out, n + "flags", b->m_flags, game.m_flags);
            same(out, n + "xf", b->m_xf, game.m_xf);
            same(out, n + "sweep", b->m_sweep, game.m_sweep);
            same(out, n + "v", b->m_linearVelocity, game.m_linearVelocity);
            same(out, n + "w", b->m_angularVelocity, game.m_angularVelocity);
            same(out, n + "force", b->m_force, game.m_force);
            same(out, n + "torque", b->m_torque, game.m_torque);
            same(out, n + "sleepTime", b->m_sleepTime, game.m_sleepTime);
        }
        if (i != static_cast<int>(bodies.size())) {
            out.push_back("body count " + std::to_string(i) + " vs game " + std::to_string(bodies.size()));
        }
        for (auto &[addr, fx] : w.maps.fixture) {
            const b2Fixture &game = fixture(s.at('F', addr));
            const auto &P = s.at('P', address(game.m_proxies));
            same(out, "friction of fixture " + std::to_string(addr), fx->m_friction, game.m_friction);
            same(out, "restitution of fixture " + std::to_string(addr), fx->m_restitution, game.m_restitution);
            for (int k = 0; k < fx->m_proxyCount; ++k) {
                const auto &proxy = as<b2FixtureProxy>(P, static_cast<std::size_t>(k) * sizeof(b2FixtureProxy));
                same(out, "proxy aabb of fixture " + std::to_string(addr), fx->m_proxies[k].aabb, proxy.aabb);
                same(out, "proxy id of fixture " + std::to_string(addr), fx->m_proxies[k].proxyId, proxy.proxyId);
            }
        }
        const b2DynamicTree &t = w.world->m_contactManager.m_broadPhase.m_tree;
        const auto &N = s.recs.at('N').begin()->second;
        same(out, "tree root", t.m_root, field(t.m_root));
        if (static_cast<std::size_t>(t.m_nodeCapacity) * sizeof(b2TreeNode) != N.size()) {
            out.push_back("tree capacity");
        } else {
            for (int k = 0; k < t.m_nodeCapacity; ++k) {
                const b2TreeNode &n = t.m_nodes[k];
                const auto &game = as<b2TreeNode>(N, static_cast<std::size_t>(k) * sizeof(b2TreeNode));
                std::string nn = "tree node " + std::to_string(k) + " ";
                same(out, nn + "parent", n.parent, game.parent);
                same(out, nn + "height", n.height, game.height);
                // a free node holds only its place in the free list, which `parent` shares; the rest is leftover memory
                if (n.height == -1 && game.height == -1) {
                    continue;
                }
                same(out, nn + "aabb", n.aabb, game.aabb);
                same(out, nn + "children", n.child1, game.child1);
                same(out, nn + "children", n.child2, game.child2);
            }
        }
        const auto game_joints = joints(s, *w.world);
        i = 0;
        for (b2Joint *j = w.world->GetJointList(); j != nullptr; j = j->GetNext(), ++i) {
            const auto &J = s.at('J', game_joints.at(static_cast<std::size_t>(i)));
            if (joint_state(*j, reinterpret_cast<const std::uint8_t *>(j), J.size()) !=
                joint_state(*j, J.data(), J.size())) {
                out.push_back("joint " + std::to_string(i) + " state");
            }
        }
        auto contacts = chain(s, 'C', field(w.world->m_contactManager.m_contactList));
        if (static_cast<int>(contacts.size()) != w.world->m_contactManager.m_contactCount) {
            out.push_back("contact count " + std::to_string(w.world->m_contactManager.m_contactCount) + " vs game " +
                          std::to_string(contacts.size()));
        }
        i = 0;
        for (b2Contact *c = w.world->m_contactManager.m_contactList;
             c != nullptr && i < static_cast<int>(contacts.size()); c = c->m_next, ++i) {
            const auto &C = s.at('C', contacts[static_cast<std::size_t>(i)]);
            const auto &game = as<b2Contact>(C);
            std::string n = "contact " + std::to_string(i) + " ";
            if (w.maps.fixture.at(address(game.m_fixtureA)) != c->m_fixtureA ||
                w.maps.fixture.at(address(game.m_fixtureB)) != c->m_fixtureB) {
                out.push_back(n + "pair (list order differs; later contacts not compared)");
                pair_sets(out, w, s, contacts);
                break;
            }
            same(out, n + "flags", c->m_flags, game.m_flags);
            same_manifold(out, n + "manifold", c->m_manifold, game.m_manifold);
            const b2Contact &tail = contact_tail(C);
            same(out, n + "toiCount", c->m_toiCount, tail.m_toiCount);
            same(out, n + "toi", c->m_toi, tail.m_toi);
            same(out, n + "friction", c->m_friction, tail.m_friction);
            same(out, n + "restitution", c->m_restitution, tail.m_restitution);
            same(out, n + "tangentSpeed", c->m_tangentSpeed, tail.m_tangentSpeed);
        }
        return out;
    }

    // a new contact sets only pointCount, so the rest of a 0-point manifold is stale block-allocator memory
    static void same_manifold(std::vector<std::string> &out, const std::string &what, const b2Manifold &m,
                              const b2Manifold &game) {
        same(out, what + " pointCount", m.pointCount, game.pointCount);
        if (m.pointCount == 0 || m.pointCount != game.pointCount) {
            return;
        }
        same(out, what + " type", m.type, game.type);
        same(out, what + " localNormal", m.localNormal, game.localNormal);
        same(out, what + " localPoint", m.localPoint, game.localPoint);
        for (int k = 0; k < m.pointCount; ++k) {
            same(out, what + " point " + std::to_string(k), m.points[k], game.points[k]);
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
            const auto &C = as<b2Contact>(s.at('C', c));
            game.insert({address(C.m_fixtureA), address(C.m_fixtureB)});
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
            b2ContactEdge *e = b->m_contactList;
            for (const b2ContactEdge *ge = as<b2Body>(s.at('B', addr)).m_contactList; ge != nullptr; e = e->next) {
                const b2Contact *game = nullptr;
                const b2ContactEdge *edge = nullptr;
                for (auto &[ca, C] : s.recs.at('C')) {
                    const auto &c = as<b2Contact>(C);
                    for (const b2ContactEdge *n : {&c.m_nodeA, &c.m_nodeB}) {
                        // where the node sat in the game: the contact's address and the node's place in it
                        if (address(ge) == ca + (address(n) - address(&c))) {
                            game = &c, edge = n;
                        }
                    }
                }
                if (e == nullptr || game == nullptr) {
                    throw std::runtime_error("body contact edge list is shorter than the snapshot's");
                }
                if (m.fixture.at(address(game->m_fixtureA)) != e->contact->m_fixtureA ||
                    m.fixture.at(address(game->m_fixtureB)) != e->contact->m_fixtureB) {
                    throw std::runtime_error("body contact edge order differs from the snapshot");
                }
                ge = edge->next;
            }
            if (e != nullptr) {
                throw std::runtime_error("body contact edge list is longer than the snapshot's");
            }
        }
    }
};

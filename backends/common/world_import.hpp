// fills a Level and a World from a live b2World; built with -fno-access-control
#pragma once
#include <Box2D/Box2D.h>
#include <Box2D/Dynamics/Contacts/b2Contact.h>
#include <Box2D/Dynamics/Joints/b2PrismaticJoint.h>
#include <Box2D/Dynamics/Joints/b2RevoluteJoint.h>
#include <Box2D/Dynamics/Joints/b2WeldJoint.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "terrain_tree.hpp"
#include "world_compare.hpp"

[[noreturn]] inline void refuse(const char *what, int id) {
    std::fprintf(stderr, "world import: %s (%d)\n", what, id);
    std::exit(1);
}

struct LevelStore {
    std::vector<char> shapes;
    std::vector<ProxyInfo> proxy;
    std::vector<uint32> collide;
    std::vector<TerrainNode> nodes;
    std::vector<b2Fixture *> fixture; // by proxy id
    Level lv;
    void link() {
        lv.shapes = shapes.data(), lv.proxy = proxy.data(), lv.collide = collide.data(), lv.nodes = nodes.data(),
        lv.nodeCount = int(nodes.size());
    }
};

inline int body_index(const b2World &w, const b2Body *b) {
    int k = 0;
    for (const b2Body *q = w.m_bodyList; q; q = q->m_next, ++k) {
        if (q == b) {
            return k;
        }
    }
    refuse("unknown body", 0);
}

inline void import_level(b2World &w, LevelStore &s) {
    Level &lv = s.lv;
    lv.gravity = w.m_gravity;
    if (w.m_bodyCount != WB || w.m_jointCount != WJ) {
        refuse("body or joint count", w.m_bodyCount);
    }
    if (!w.m_allowSleep || !w.m_warmStarting || !w.m_continuousPhysics || w.m_subStepping) {
        refuse("world settings", 0);
    }
    std::vector<Fixed> fixed;
    int movers = 0;
    for (b2Body *b = w.m_bodyList; b; b = b->m_next) {
        for (b2Fixture *f = b->m_fixtureList; f; f = f->m_next) {
            if (f->m_proxyCount != 1) {
                refuse("fixture without exactly one proxy", f->m_proxyCount);
            }
            int id = f->m_proxies[0].proxyId;
            if (id > 0xffff) {
                refuse("proxy id over 16 bits", id);
            }
            if (id >= int(s.fixture.size())) {
                s.fixture.resize(id + 1), s.proxy.resize(id + 1), s.collide.resize(id + 1),
                    s.shapes.resize(size_t(id + 1) * SHAPE_BYTES);
            }
            s.fixture[id] = f;
            if (b->m_type == b2_staticBody) {
                fixed.push_back({w.m_contactManager.m_broadPhase.GetFatAABB(id), id});
            }
        }
    }
    build_terrain(fixed, 0, int(fixed.size()), s.nodes);
    int k = 0;
    for (b2Body *b = w.m_bodyList; b; b = b->m_next, ++k) {
        lv.body[k] = {
            (b->m_type == b2_dynamicBody ? BODY_DYNAMIC : 0u) | (b->m_type != b2_staticBody ? BODY_NOT_STATIC : 0u) |
                (b->m_flags & b2Body::e_autoSleepFlag ? BODY_AUTO_SLEEP : 0u) | (b->IsBullet() ? BODY_BULLET : 0u),
            0,
            b->m_sweep.localCenter,
            b->m_gravityScale,
            b->m_linearDamping,
            b->m_angularDamping,
            b->m_invMass,
            b->m_invI};
    }
    for (int id = 0; id < int(s.fixture.size()); ++id) {
        const b2Fixture *f = s.fixture[id];
        if (!f) {
            continue;
        }
        int body = body_index(w, f->m_body), type = f->GetType(), mover = -1;
        if (type != b2Shape::e_circle && type != b2Shape::e_polygon) {
            refuse("shape type", type);
        }
        if (lv.body[body].bits & BODY_NOT_STATIC) {
            if (movers == WP) {
                refuse("too many moving fixtures", id);
            }
            mover = movers++, lv.mover[mover] = id, lv.body[body].movers |= 1u << mover;
        }
        s.proxy[id] = {
            body,          mover,           0, type == b2Shape::e_circle, f->m_isSensor, f->m_shape->m_radius,
            f->m_friction, f->m_restitution};
        std::memcpy(s.shapes.data() + size_t(id) * SHAPE_BYTES, static_cast<const void *>(f->m_shape),
                    type == b2Shape::e_circle ? sizeof(b2CircleShape) : sizeof(b2PolygonShape));
    }
    if (movers != WP) {
        refuse("moving fixture count", movers);
    }
    for (int n = 0; n < int(s.nodes.size()); ++n) {
        if (s.nodes[n].id >= 0) {
            s.proxy[s.nodes[n].id].leaf = n;
        }
    }
    for (int id = 0; id < int(s.fixture.size()); ++id) {
        for (int m = 0; s.fixture[id] && m < WP; ++m) {
            b2Fixture *f = s.fixture[id], *o = s.fixture[lv.mover[m]];
            if (f->m_body != o->m_body && f->m_body->ShouldCollide(o->m_body) &&
                w.m_contactManager.m_contactFilter->ShouldCollide(f, o)) {
                s.collide[id] |= 1u << m;
            }
        }
    }
    s.link();
}

inline void import_joint(const b2World &w, b2Joint *j, FJoint &f) {
    std::memset(static_cast<void *>(&f), 0, sizeof f);
    auto common = [&](auto *t) {
        f.impulse = t->m_impulse, f.reference = t->m_referenceAngle;
        f.anchorA = t->m_localAnchorA - j->m_bodyA->m_sweep.localCenter,
        f.anchorB = t->m_localAnchorB - j->m_bodyB->m_sweep.localCenter;
    };
    auto limited = [&](auto *t) {
        f.bits = uint32(t->m_enableMotor) << 24 | uint32(t->m_enableLimit) << 25 | uint32(t->m_limitState) << 26;
        f.motorImpulse = t->m_motorImpulse, f.p1 = t->m_motorSpeed;
    };
    if (j->GetType() == e_revoluteJoint) {
        auto *t = static_cast<b2RevoluteJoint *>(j);
        common(t), limited(t), f.p2 = t->m_maxMotorTorque, f.lower = t->m_lowerAngle, f.upper = t->m_upperAngle;
    } else if (j->GetType() == e_prismaticJoint) {
        auto *t = static_cast<b2PrismaticJoint *>(j);
        common(t), limited(t), f.p2 = t->m_maxMotorForce, f.lower = t->m_lowerTranslation,
                               f.upper = t->m_upperTranslation, f.axis = t->m_localXAxisA;
    } else if (j->GetType() == e_weldJoint) {
        auto *t = static_cast<b2WeldJoint *>(j);
        common(t), f.p1 = t->m_frequencyHz, f.p2 = t->m_dampingRatio;
    } else {
        refuse("joint type", j->GetType());
    }
    f.bits |= uint32(j->GetType()) | uint32(body_index(w, j->m_bodyA)) << 8 | uint32(body_index(w, j->m_bodyB)) << 16;
}

inline void import_world(const Level &lv, b2World &w, World &out) {
    std::memset(static_cast<void *>(&out), 0, sizeof out);
    int k = 0;
    for (b2Body *b = w.m_bodyList; b; b = b->m_next, ++k) {
        const b2Sweep &s = b->m_sweep;
        out.b[k] = {
            s.c0,       s.c,         s.a0,           s.a,    s.alpha0, b->m_linearVelocity, b->m_angularVelocity,
            b->m_force, b->m_torque, b->m_sleepTime, b->m_xf};
        if (b->IsAwake() && b->m_type != b2_staticBody) {
            out.awake |= 1u << k;
        }
        for (b2Fixture *f = b->m_fixtureList; f; f = f->m_next) {
            int m = lv.proxy[f->m_proxies[0].proxyId].mover;
            if (m >= 0) {
                out.friction[m] = f->m_friction, out.restitution[m] = f->m_restitution;
            }
        }
    }
    const b2BroadPhase &bp = w.m_contactManager.m_broadPhase;
    for (int m = 0; m < WP; ++m) {
        out.fat[m] = bp.GetFatAABB(lv.mover[m]);
    }
    for (int m = 0; m < bp.m_moveCount; ++m) {
        int id = bp.m_moveBuffer[m];
        if (id == b2BroadPhase::e_nullProxy) {
            continue;
        }
        if (lv.proxy[id].mover < 0) {
            refuse("a terrain proxy moved", id);
        }
        out.moved |= 1u << lv.proxy[id].mover;
    }
    k = 0;
    for (b2Joint *j = w.m_jointList; j; j = j->m_next, ++k) {
        import_joint(w, j, out.j[k]), out.jorder[k] = uint8(k);
    }
    out.invDt0 = w.m_inv_dt0;
    out.nc = w.m_contactManager.m_contactCount;
    if (out.nc > WC) {
        refuse("too many contacts", out.nc);
    }
    for (k = 0; k < WC; ++k) {
        out.order[k] = uint8(k);
    }
    k = out.nc;
    for (b2Contact *c = w.m_contactManager.m_contactList; c; c = c->m_next) {
        WContact &o = out.c[--k];
        o.a = uint16(c->m_fixtureA->m_proxies[0].proxyId), o.b = uint16(c->m_fixtureB->m_proxies[0].proxyId);
        o.bodyA = uint8(lv.proxy[o.a].body), o.bodyB = uint8(lv.proxy[o.b].body);
        o.flags = uint8((c->IsTouching() ? C_TOUCHING : 0) | (c->IsEnabled() ? C_ENABLED : 0) |
                        (lv.proxy[o.a].sensor || lv.proxy[o.b].sensor ? C_SENSOR : 0));
        o.toiCount = uint8(c->m_toiCount), o.friction = c->m_friction, o.restitution = c->m_restitution,
        o.toi = c->m_toi, o.m = c->m_manifold;
        if (c->m_tangentSpeed != 0.0f) {
            refuse("tangent speed", o.a);
        }
    }
}

// fills a FrameLevel and a Frame from a live goi::Game, and compares frames; built with -fno-access-control
#pragma once
#include <map>
#include <vector>
#include "../recs/native.hpp"
#include "env.hpp"
#include "frame_compare.hpp"
#include "world_import.hpp"

struct FrameStore {
    std::vector<uint16> collider;
    std::vector<FrameCollider> info;
    std::vector<float32> craneX;
    std::map<const goi::ContactCollider *, int> index;
    uint32 jointKey[WJ]; // type and bodies, which name a joint whatever its place in the list
    FrameLevel fl;
    void link() {
        fl.collider = collider.data(), fl.info = info.data(), fl.craneX = craneX.data(),
        fl.craneFrames = int(craneX.size());
    }
};
constexpr uint32 JOINT_KEY = 0xffffff;

inline void import_frame_level(goi::Game &g, const LevelStore &level, FrameStore &s, int frames) {
    b2World &w = *g.w.world;
    FrameLevel &fl = s.fl;
    const auto index = [&](const b2Body *b) { return body_index(w, b); };
    for (int k = 0; k < CHAIN_BODIES; ++k) {
        fl.chain[k] = index(g.body[size_t(k)]);
    }
    fl.crane = index(g.crane), fl.dt = g.dt, fl.craneY = g.crane_y, fl.hubZ = g.hub_z, fl.zoneTop = g.ending.zone_top,
    fl.hand = g.hand;
    if (g.cursor.drag != g.body[0]->m_linearDamping || g.body[0]->m_type == b2_dynamicBody ||
        g.crane->m_type == b2_dynamicBody) {
        refuse("a moved body has damping that matters", 0);
    }
    if (g.scripts.size() != SCRIPTS || g.scripts[0].kind != 'P' || g.scripts[1].kind != 'H') {
        refuse("scripts", int(g.scripts.size()));
    }
    for (auto &[ptr, c] : g.colliders) {
        FrameCollider i{c.id, 255, 0};
        for (int k = 0; k < SCRIPTS; ++k) {
            const uint64_t go = g.scripts[size_t(k)].go;
            if (c.go == go || (c.rb && c.rb_go == go)) {
                i.bits |= uint8(1 << k);
            }
        }
        if (c.seen_layer == g.terrain) {
            i.bits |= COL_TERRAIN;
        }
        if (&c == g.ending.zone) {
            i.bits |= COL_ZONE;
        }
        for (int k = 0; k < 2; ++k) {
            if (&c == g.ending.teleporters[size_t(k)].collider) {
                i.bits |= uint8(COL_TELEPORTER << k);
            }
        }
        if (c.rb_body == g.body[1] && c.go == c.rb_go) {
            i.bits |= COL_PLAYER;
        }
        if (c.rb) {
            i.bits |= COL_HAS_RB, i.body = uint8(index(c.rb_body));
            if (c.rb_body->m_type == b2_staticBody && c.rb_body->IsAwake()) {
                refuse("a static rigidbody that is awake", c.id);
            }
        }
        s.index[&c] = int(s.info.size()), s.info.push_back(i);
    }
    for (const b2Fixture *f : level.fixture) {
        s.collider.push_back(f ? uint16(s.index.at(g.listener.of(f))) : uint16(0xffff));
    }
    for (size_t k = 0; k < SCRIPTS; ++k) {
        ScriptInfo &i = fl.script[k];
        i.movers = 0, i.body = index(g.script_fixtures[k].front()->m_body), i.rb = index(g.scripts[k].rb);
        for (const b2Fixture *f : g.script_fixtures[k]) {
            i.movers |= 1u << level.lv.proxy[f->m_proxies[0].proxyId].mover;
        }
        for (size_t m = 0; m < 2; ++m) {
            i.still[m] = g.scripts[k].still[m], i.sliding[m] = g.scripts[k].sliding[m];
        }
    }
    int k = 0, n = 0;
    for (b2Joint *j = w.m_jointList; j; j = j->m_next, ++k) {
        FJoint f;
        import_joint(w, j, f), s.jointKey[k] = f.bits & JOINT_KEY;
        for (const goi::Joint2D &u : g.joints) {
            if (u.joint != j) {
                continue;
            }
            if (n == CHAIN_JOINTS) {
                refuse("more chain joints than expected", n);
            }
            fl.joint[n++] = {k,
                             u.own,
                             u.connected,
                             {u.at(native::joint2d::anchor), u.at(native::joint2d::anchor_y)},
                             {u.at(native::joint2d::connected_anchor), u.at(native::joint2d::connected_anchor_y)}};
            if (&u == g.hinge) {
                fl.hinge = k;
            }
            if (&u == g.slider) {
                fl.slider = k;
            }
        }
    }
    if (n != CHAIN_JOINTS) {
        refuse("chain joints", n);
    }
    fl.hingeTorque = goi::clamp_torque(g.hinge->at(native::hinge2d::max_motor)),
    fl.sliderForce = goi::clamp_torque(g.slider->at(native::slider2d::max_motor));
    for (long f = 0; f <= g.frame + frames; ++f) {
        const double sine = float(std::sin(double(goi::time_at(f))));
        s.craneX.push_back(float(g.crane_x + sine * 0.01F));
    }
    s.link();
}

// import_world, with each joint in the slot the level gives it
inline void import_game_world(goi::Game &g, const LevelStore &level, const FrameStore &s, World &out) {
    import_world(level.lv, *g.w.world, out);
    const float32 up = g.w.world->m_gravity.y;
    if (up != 0.0f && up != 1.2f && up != level.lv.gravity.y) {
        refuse("an unknown gravity", int(up));
    }
    out.ending = (up == 0.0f ? NO_GRAVITY : up == 1.2f ? UP_GRAVITY : 0u) | (g.ending.won ? WON : 0u);
    for (int k = 0; k < 2; ++k) {
        const goi::Teleporter &t = g.ending.teleporters[size_t(k)];
        out.ending |= ((t.enabled ? 0u : TELEPORTER_OFF) | (t.should_teleport ? SHOULD_TELEPORT : 0u) |
                       (t.should_enable ? SHOULD_ENABLE : 0u))
                      << (TELEPORTER_BITS + 3 * k);
    }
    FJoint list[WJ];
    std::memcpy(static_cast<void *>(list), out.j, sizeof list);
    for (int k = 0; k < WJ; ++k) {
        int at = 0;
        while (at < WJ && s.jointKey[at] != (list[k].bits & JOINT_KEY)) {
            ++at;
        }
        if (at == WJ) {
            refuse("an unknown joint", k);
        }
        out.j[at] = list[k], out.jorder[k] = uint8(at);
    }
}

inline void import_frame(const goi::Game &g, const FrameStore &s, Frame &f) {
    std::memset(static_cast<void *>(&f), 0, sizeof f);
    for (int k = 0; k < CHAIN_BODIES; ++k) {
        f.h.local[k] = g.h.local[size_t(k)];
    }
    f.pc = g.pc;
    f.cursor = {g.cursor.saved, g.cursor.pending}, f.crane = {g.crane_move.saved, g.crane_move.pending};
    f.frame = int(g.frame);
    const goi::ContactMap &m = g.listener.map;
    if (m.buckets.size() > size_t(BUCKETS)) {
        refuse("too many buckets", int(m.buckets.size()));
    }
    f.mapMask = m.mask, f.mapCount = int(m.count), f.mapFree = int(m.free);
    int n = 0;
    for (uint8 &b : f.bucket) {
        b = BUCKET_EMPTY;
    }
    for (size_t i = 0; i < m.buckets.size(); ++i) {
        const goi::ContactBucket &b = m.buckets[i];
        if (b.hash >= goi::ContactMap::GONE) {
            f.bucket[i] = b.hash == goi::ContactMap::GONE ? BUCKET_GONE : BUCKET_EMPTY;
            continue;
        }
        if (n == ENTRIES) {
            refuse("too many contact entries", n);
        }
        const goi::ContactEntry &e = b.value;
        const int lo = s.index.at(b.lo), hi = s.index.at(b.hi);
        const uint8 x = s.info[size_t(lo)].bits, y = s.info[size_t(hi)].bits, scripted = COL_POT | COL_HAMMER;
        const bool wanted = (x & scripted && y & COL_TERRAIN) || (y & scripted && x & COL_TERRAIN);
        f.entry[n] = {uint16(lo), uint16(hi), uint8(e.state), e.trigger, wanted, int8(e.live)};
        for (const goi::ContactRecord &r : e.records) {
            if (!wanted) {
                break;
            }
            if (f.records == RECORDS) {
                refuse("too many contact records", n);
            }
            Record &o = f.record[f.records++];
            o.a = uint16(r.fix_lo->m_proxies[0].proxyId), o.b = uint16(r.fix_hi->m_proxies[0].proxyId);
            o.entry = uint8(n), o.drop = r.drop, o.points = uint8(r.point_count),
            o.relative = {r.rel_vel[0].x, r.rel_vel[0].y};
            for (size_t k = 0; k < size_t(r.point_count); ++k) {
                o.point[k] = {r.point[k].x, r.point[k].y}, o.normal[k] = r.normal_impulse[k],
                o.tangent[k] = r.tangent_impulse[k];
            }
        }
        f.usedEntries |= uint64_t(1) << n, f.bucket[i] = uint8(n++);
    }
    for (size_t k = 0; k < SCRIPTS; ++k) {
        Script &o = f.script[k];
        o.slide = g.scripts[k].slide;
        for (const auto &[c, points] : g.scripts[k].points) {
            const int first = first_point(o, o.keys);
            if (o.keys == KEYS || first + int(points.size()) > POINTS) {
                refuse("too many stored points", int(points.size()));
            }
            o.key[o.keys] = uint16(s.index.at(c)), o.count[o.keys] = uint8(points.size());
            for (size_t q = 0; q < points.size(); ++q) {
                o.point[first + int(q)] = points[q];
            }
            ++o.keys;
        }
    }
}

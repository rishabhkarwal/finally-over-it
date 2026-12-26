// one whole game frame on the compact world: the scripts, the step, the contact callbacks and the write-back
// a port of sim/frame.hpp, contacts.hpp and rigidbody.hpp with no allocation, so one source runs on the CPU and the GPU
#pragma once
#include "hub_pose.hpp"
#include "world.hpp"
#include "player_control.hpp"
#include "transform.hpp"
#include "wells.hpp"

constexpr int CHAIN_BODIES = 7, CHAIN_JOINTS = 5, SCRIPTS = 2;
constexpr int BUCKETS = 256, ENTRIES = 48, RECORDS = 48, KEYS = 8, POINTS = 64;
enum : uint8 { BUCKET_EMPTY = 255, BUCKET_GONE = 254 };

enum : uint8 {
    COL_POT = 1,
    COL_HAMMER = 2,
    COL_TERRAIN = 4,
    COL_HAS_RB = 8,
    COL_ZONE = 16,
    COL_TELEPORTER = 32,
    COL_PLAYER = 128
}; // the left teleporter is 64
struct FrameCollider {
    int id;
    uint8 body, bits; // COL_POT and COL_HAMMER: the script gets this collider's messages
};
struct ScriptInfo {
    uint32 movers; // its own collider's fixtures
    int body, rb;
    float32 still[2], sliding[2]; // friction, bounciness
};
struct ChainJoint {
    int joint, own, connected; // world joint, hierarchy indices
    b2Vec2 anchorA, anchorB;   // before the lossy scale
};
struct FrameLevel {
    const uint16 *collider; // by proxy id
    const FrameCollider *info;
    const float32 *craneX; // CraneMove's target x by frame; its sine depends on nothing else
    int craneFrames, chain[CHAIN_BODIES], crane, hinge, slider;
    float32 dt, craneY, hubZ, hingeTorque, sliderForce, zoneTop;
    ScriptInfo script[SCRIPTS];
    ChainJoint joint[CHAIN_JOINTS];
    goi::Hand hand;
};

struct Chain {
    struct Parent {
        constexpr int operator[](int k) const { return k < 2 ? -1 : k - 1; }
    };
    goi::Local local[CHAIN_BODIES];
    [[no_unique_address]] Parent parent;
};
struct Move {
    b2Vec2 saved;
    uint32 pending;
};
// state 1 entered, 2 exited, 3 entered and exited, 4 staying; a and b are colliders, lower instance id first
struct Entry {
    uint16 a, b;
    uint8 state, trigger, wanted; // wanted: a script reads its records
    int8 live;
};
struct Record {
    uint16 a, b; // proxies, in the entry's order
    uint8 entry, drop, points,
        junk; // junk: the solver dropped a point, whose force the game reads from leftover memory
    b2Vec2 point[2], relative;
    float32 normal[2], tangent[2];
};
struct Script {
    int slide, keys;
    uint16 key[KEYS];
    uint8 count[KEYS];
    goi::Vec2 point[POINTS]; // each key's points in turn
};
struct Frame {
    Chain h;
    goi::PlayerControl pc;
    Move cursor, crane;
    b2Vec2 cursorBefore; // held from frame_begin to frame_end
    int frame, records, mapCount, mapFree;
    uint32 mapMask, overflow;
    uint64_t usedEntries;
    uint8 bucket[BUCKETS];
    Entry entry[ENTRIES];
    Record record[RECORDS]; // each entry's records in its own order, entries mixed
    Script script[SCRIPTS];
};

// the game's contact listener: core::hash_map semantics decide the order callbacks arrive in
struct FrameListener {
    const Level &lv;
    const FrameLevel &fl;
    Frame &f;

    uint32 hash(int a, int b) const {
        uint32 h = uint32(fl.info[a].id) * 0x1001u + 0x7ed55d16u;
        h = h ^ uint32(fl.info[b].id) ^ (h >> 19) ^ 0xc761c23cu;
        return (h * 0x4200u + 0xaccf6200u) ^ (h * 0x21u + 0xe9f8cc1du);
    }
    int find(int a, int b) const {
        uint32 i = hash(a, b) & f.mapMask;
        for (uint32 step = 16;; step += 16) {
            uint8 e = f.bucket[i >> 4];
            if (e == BUCKET_EMPTY) {
                return -1;
            }
            if (e != BUCKET_GONE && f.entry[e].a == a && f.entry[e].b == b) {
                return e;
            }
            i = (i + step) & f.mapMask;
        }
    }
    void grow(uint32 mask) {
        if (mask >> 4 >= uint32(BUCKETS)) {
            f.overflow |= 1;
            return;
        }
        uint8 next[BUCKETS];
        for (uint8 &b : next) {
            b = BUCKET_EMPTY;
        }
        for (uint32 k = 0; k <= f.mapMask >> 4; ++k) {
            uint8 e = f.bucket[k];
            if (e >= BUCKET_GONE) {
                continue;
            }
            uint32 i = hash(f.entry[e].a, f.entry[e].b) & ~3u & mask;
            for (uint32 step = 16; next[i >> 4] != BUCKET_EMPTY; step += 16) {
                i = (i + step) & mask;
            }
            next[i >> 4] = e;
        }
        for (int k = 0; k < BUCKETS; ++k) {
            f.bucket[k] = next[k];
        }
        f.mapMask = mask, f.mapFree = int(((mask >> 4) * 2 + 2) / 3) - f.mapCount;
    }
    int insert(int a, int b) {
        uint64_t free = ~f.usedEntries & ((uint64_t(1) << ENTRIES) - 1);
        if (!free) {
            f.overflow |= 2;
            return 0;
        }
        if (f.mapFree <= 0) {
            bool full = ((f.mapMask >> 4) * 2 + 2) / 3 <= uint32(f.mapCount) * 2;
            grow(!full ? f.mapMask : f.mapMask ? f.mapMask * 2 + 16 : 0x3f0);
        }
        uint32 i = hash(a, b) & f.mapMask;
        for (uint32 step = 16; f.bucket[i >> 4] < BUCKET_GONE; step += 16) {
            i = (i + step) & f.mapMask;
        }
        int e = __builtin_ctzll(free);
        f.usedEntries |= uint64_t(1) << e;
        ++f.mapCount, f.mapFree -= f.bucket[i >> 4] == BUCKET_EMPTY;
        f.bucket[i >> 4] = uint8(e);
        uint8 x = fl.info[a].bits, y = fl.info[b].bits;
        const uint8 scripted = COL_POT | COL_HAMMER;
        bool wanted = (x & scripted && y & COL_TERRAIN) || (y & scripted && x & COL_TERRAIN);
        f.entry[e] = {uint16(a), uint16(b), 0, 0, uint8(wanted), 0};
        return e;
    }

    // the contact's proxies with the lower collider id first, A on a tie
    struct Key {
        int a, b, colliderA, colliderB;
        bool swapped;
    };
    Key key(const WContact &c) const {
        int a = fl.collider[c.a], b = fl.collider[c.b];
        if (fl.info[b].id < fl.info[a].id) {
            return {c.b, c.a, b, a, true};
        }
        return {c.a, c.b, a, b, false};
    }
    int record(int e, const Key &k) const {
        for (int r = 0; r < f.records; ++r) {
            if (f.record[r].entry == e && f.record[r].a == k.a && f.record[r].b == k.b) {
                return r;
            }
        }
        return -1;
    }
    // the entry's last record takes the place of record r
    void remove(int r) {
        int last = f.records - 1;
        while (f.record[last].entry != f.record[r].entry) {
            --last;
        }
        f.record[r] = f.record[last];
        for (--f.records; last < f.records; ++last) {
            f.record[last] = f.record[last + 1];
        }
    }

    void begin(const World &w, int slot) {
        const WContact &c = w.c[slot];
        Key k = key(c);
        int e = find(k.colliderA, k.colliderB);
        if (e < 0) {
            e = insert(k.colliderA, k.colliderB);
            f.entry[e].state = 1;
        } else {
            uint8 &s = f.entry[e].state;
            s = s == 2 ? 4 : s == 3 ? 1 : s;
        }
        f.entry[e].trigger = (c.flags & C_SENSOR) != 0;
        ++f.entry[e].live;
    }
    void end(const World &w, int slot) {
        Key k = key(w.c[slot]);
        int at = find(k.colliderA, k.colliderB);
        if (at < 0) {
            f.overflow |= 4;
            return;
        }
        Entry &e = f.entry[at];
        --e.live;
        if (e.wanted && !e.trigger) {
            int r = record(at, k);
            if (r >= 0) {
                if ((e.state | 2) != 3) {
                    remove(r);
                } else {
                    f.record[r].drop = 1;
                }
            }
        }
        if (e.live <= 0) {
            e.state = e.state == 4 ? 2 : e.state == 1 ? 3 : e.state;
        }
    }
    void pre_solve(const World &w, int slot) {
        const WContact &c = w.c[slot];
        const uint8 scripted = COL_POT | COL_HAMMER;
        if (!((fl.info[fl.collider[c.a]].bits | fl.info[fl.collider[c.b]].bits) & scripted)) {
            return;
        }
        Key k = key(c);
        int e = find(k.colliderA, k.colliderB);
        if (e < 0) {
            f.overflow |= 4;
            return;
        }
        if (!f.entry[e].wanted) {
            return;
        }
        int at = record(e, k);
        if (at < 0) {
            if (f.records == RECORDS) {
                f.overflow |= 8;
                return;
            }
            at = f.records++;
            f.record[at] = {};
            f.record[at].a = uint16(k.a), f.record[at].b = uint16(k.b), f.record[at].entry = uint8(e);
        }
        Record &r = f.record[at];
        b2WorldManifold wm;
        wm.Initialize(&c.m, w.b[c.bodyA].xf, lv.proxy[c.a].radius, w.b[c.bodyB].xf, lv.proxy[c.b].radius);
        r.points = uint8(c.m.pointCount);
        const WBody &lo = w.b[k.swapped ? c.bodyB : c.bodyA], &hi = w.b[k.swapped ? c.bodyA : c.bodyB];
        for (int i = 0; i < r.points; ++i) {
            r.point[i] = wm.points[i];
        }
        // the scripts read only the first point's relative velocity
        b2Vec2 p = wm.points[0];
        r.relative.Set((hi.v.x - (p.y - hi.c.y) * hi.w) - (lo.v.x - (p.y - lo.c.y) * lo.w),
                       ((p.x - hi.c.x) * hi.w + hi.v.y) - ((p.x - lo.c.x) * lo.w + lo.v.y));
    }
    void post_solve(const World &w, int slot, const FContact &s) {
        const WContact &c = w.c[slot];
        const uint8 scripted = COL_POT | COL_HAMMER;
        if (!((fl.info[fl.collider[c.a]].bits | fl.info[fl.collider[c.b]].bits) & scripted)) {
            return;
        }
        Key k = key(c);
        int e = find(k.colliderA, k.colliderB);
        if (e < 0 || !f.entry[e].wanted) {
            return;
        }
        int at = record(e, k);
        if (at < 0) {
            f.overflow |= 4;
            return;
        }
        Record &r = f.record[at];
        int solved = int(s.bits >> 24);
        r.junk = solved < r.points;
        for (int i = 0; i < r.points; ++i) {
            r.normal[i] = i < solved ? s.p[i].normalImpulse : 0.0f,
            r.tangent[i] = i < solved ? s.p[i].tangentImpulse : 0.0f;
        }
    }
};

inline int first_point(const Script &s, int k) {
    int at = 0;
    while (k) {
        at += s.count[--k];
    }
    return at;
}
inline void drop_key(Script &s, int k) {
    const int n = s.count[k], total = first_point(s, s.keys);
    for (int q = first_point(s, k) + n; q < total; ++q) {
        s.point[q - n] = s.point[q];
    }
    for (--s.keys; k < s.keys; ++k) {
        s.key[k] = s.key[k + 1], s.count[k] = s.count[k + 1];
    }
}
// entry -1 has no contacts
inline void add_key(Frame &f, Script &s, int other, int entry) {
    if (s.keys == KEYS) {
        f.overflow |= 16;
        return;
    }
    const int first = first_point(s, s.keys);
    int n = 0;
    for (int r = 0; entry >= 0 && r < f.records; ++r) {
        for (int i = 0; f.record[r].entry == entry && i < f.record[r].points; ++i) {
            if (first + n == POINTS) {
                f.overflow |= 16;
            } else {
                s.point[first + n++] = {f.record[r].point[i].x, f.record[r].point[i].y};
            }
        }
    }
    s.key[s.keys] = uint16(other), s.count[s.keys++] = uint8(n);
}

// PotSounds (0) or HammerCollisions (1) gets kind 'e', 's' or 'x' about `other`; true when the hammer returns
inline bool message(const FrameLevel &fl, const World &w, Frame &f, int which, char kind, int other, int entry,
                    goi::Vec2 relative) {
    using namespace goi;
    Script &s = f.script[which];
    const bool pot = which == 0, terrain = fl.info[other].bits & COL_TERRAIN;
    int at = -1;
    for (int k = 0; k < s.keys; ++k) {
        at = s.key[k] == other ? k : at;
    }
    if (kind == 'e') {
        if (!terrain) {
            return false;
        }
        bool any = false;
        for (int r = 0; entry >= 0 && r < f.records; ++r) {
            any |= f.record[r].entry == entry && f.record[r].points;
        }
        if (!pot && !any) {
            return false;
        }
        if (at < 0 && (!pot || !s.keys)) {
            add_key(f, s, other, entry);
        }
        return !pot && mono::magnitude(relative) > 14.0f;
    }
    if (kind == 's') {
        if (!terrain || at < 0) {
            return false;
        }
        const float threshold = pot ? 0.07f : 0.03f;
        const goi::Vec2 *stored = s.point + first_point(s, at);
        bool flag = true;
        [[maybe_unused]] bool junk = false;
        float num2 = 0.0f;
        for (int r = 0; r < f.records; ++r) {
            const Record &c = f.record[r];
            junk |= c.entry == entry && c.junk;
            for (int i = 0; c.entry == entry && i < c.points; ++i) {
                for (int q = 0; q < s.count[at]; ++q) {
                    float magnitude = mono::magnitude(mono::sub(stored[q], {c.point[i].x, c.point[i].y}));
                    double ratio = (1.0 + double(b2Abs(c.tangent[i]))) / (1.0 + double(b2Abs(c.normal[i])));
                    num2 = mono::max(mono::r4(ratio), num2);
                    if (magnitude < threshold) {
                        flag = false;
                        break;
                    }
                }
            }
        }
        const WBody &rb = w.b[fl.script[which].rb];
        const float speed = mono::magnitude({rb.v.x, rb.v.y});
        if (pot ? num2 > 6.0f && speed > 2.0f : speed > 0.3f && num2 > 5.0f) {
            flag = true;
        }
#ifdef SURE
        // the junk may make the script slide or not, so the game is no longer known from here on
        if (junk && !flag && speed > (pot ? 2.0f : 0.3f)) {
            f.overflow |= 64;
        }
#endif
        if (flag && !(fl.info[other].bits & COL_HAS_RB)) {
            drop_key(s, at), add_key(f, s, other, entry);
        }
        s.slide = flag;
        return false;
    }
    if (terrain && at >= 0) {
        drop_key(s, at);
    }
    if (!s.keys) {
        s.slide = 1;
    }
    return false;
}

// Physics2D.gravity's setter: only a gravity that is not zero wakes the sleeping bodies it acts on
WORLD_INLINE void set_gravity(const Level &lv, World &w, uint32 gravity) {
    w.ending = (w.ending & ~uint32(NO_GRAVITY | UP_GRAVITY)) | gravity;
    for (int b = 0; gravity != NO_GRAVITY && b < WB; ++b) {
        if (lv.body[b].bits & BODY_DYNAMIC && lv.body[b].gravityScale != 0.0f) {
            set_awake(lv, w, b);
        }
    }
}
// GravityControl's and the Teleporters' OnTrigger messages, as in sim/ending.hpp
WORLD_INLINE void trigger_message(const Level &lv, const FrameLevel &fl, World &w, int state, int self, int other) {
    const uint32 bits = fl.info[self].bits, by = fl.info[other].bits;
    const int b = fl.info[other].body;
    if (bits & COL_ZONE) {
        if (state == 1) {
            set_gravity(lv, w, NO_GRAVITY);
        } else if (!(by & COL_HAS_RB)) {
            return;
        } else if (state != 2) {
            if (w.ending & WON || !(lv.body[b].bits & BODY_DYNAMIC)) {
                return;
            }
            set_awake(lv, w, b);
            const goi::Vec2 p{w.b[b].xf.p.x, w.b[b].xf.p.y};
            for (int k = 0; k < 5; ++k) {
                const goi::Vec2 pull = goi::well_force(goi::GRAVITY_WELLS[k], p);
                w.b[b].force.x += pull.x, w.b[b].force.y += pull.y;
            }
        } else if (!(double(w.b[b].xf.p.y) > double(fl.zoneTop) - 5.0)) {
            set_gravity(lv, w, 0);
        } else if (!(w.ending & WON)) {
            set_gravity(lv, w, UP_GRAVITY), w.ending |= WON;
        }
    }
    for (int i = 0; i < 2; ++i) {
        const int at = TELEPORTER_BITS + 3 * i;
        if (!(bits & uint32(COL_TELEPORTER) << i) || !(by & COL_PLAYER)) {
            continue;
        }
        if (state == 1 && !(w.ending >> at & TELEPORTER_OFF)) {
            w.ending |= uint32(SHOULD_TELEPORT) << at;
        }
        if (state == 2) {
            w.ending |= uint32(SHOULD_ENABLE) << at;
        }
    }
}

// ProcessContacts and SendContactCallbacks in one pass, as a message reads only its own entry; returns hammer returns
WORLD_INLINE int contact_callbacks(const Level &lv, const FrameLevel &fl, World &w, Frame &f) {
    // the game picks every message before it sends the first, which may wake a body
    const uint32 awake = w.awake;
    FrameListener l{lv, fl, f};
    int returns = 0;
    for (uint32 b = 0; b <= f.mapMask >> 4; ++b) {
        int at = f.bucket[b];
        if (at >= BUCKET_GONE) {
            continue;
        }
        Entry &e = f.entry[at];
        const int state = e.state;
        auto asleep = [&](int c) { return !(fl.info[c].bits & COL_HAS_RB) || !(awake >> fl.info[c].body & 1); };
        const bool sent = state != 4 || !asleep(e.a) || !asleep(e.b);
        // the message carries the first record from before the dropped ones go
        goi::Vec2 relative{0.0f, 0.0f};
        int held = 0;
        for (int r = f.records - 1; e.wanted && r >= 0; --r) {
            if (f.record[r].entry == at) {
                relative = {f.record[r].relative.x, f.record[r].relative.y}, ++held;
            }
        }
        if (held && held != e.live) {
            for (int r = 0; r < f.records;) {
                if (f.record[r].entry == at && f.record[r].drop) {
                    l.remove(r);
                } else {
                    ++r;
                }
            }
        }
        const Entry was = e;
        const bool gone = state == 2 || state == 3;
        if (state == 1) {
            e.state = 4;
        }
        if (gone) {
            for (int r = f.records - 1; r >= 0; --r) {
                if (f.record[r].entry == at) {
                    l.remove(r);
                }
            }
            f.bucket[b] = BUCKET_GONE, f.usedEntries &= ~(uint64_t(1) << at), --f.mapCount;
        }
        if (!sent || !state) {
            continue;
        }
        if (was.trigger) {
            for (int side = 0; side < 2; ++side) {
                trigger_message(lv, fl, w, state, side ? was.b : was.a, side ? was.a : was.b);
            }
            continue;
        }
        for (int side = 0; side < 2; ++side) {
            const int self = side ? was.b : was.a, other = side ? was.a : was.b;
            goi::Vec2 v = side ? goi::Vec2{-relative.x, -relative.y} : relative;
            for (int s = 0; s < SCRIPTS; ++s) {
                if (!(fl.info[self].bits >> s & 1)) {
                    continue;
                }
                if (state != 2) {
                    returns += message(fl, w, f, s, state == 4 ? 's' : 'e', other, gone ? -1 : at, v);
                }
                if (gone) {
                    message(fl, w, f, s, 'x', other, -1, {0.0f, 0.0f});
                }
            }
        }
    }
    return returns;
}

inline void set_velocity(const Level &lv, World &w, int b, b2Vec2 v) {
    if (b2Dot(v, v) > 0.0f) {
        set_awake(lv, w, b);
    }
    w.b[b].v = v;
}
inline void move_position(const Level &lv, World &w, int b, Move &m, b2Vec2 target, float32 dt) {
    if (!m.pending) {
        m.saved = w.b[b].v;
    }
    const float32 inv = 1.0f / dt;
    const b2Vec2 p = w.b[b].xf.p;
    set_velocity(lv, w, b, b2Vec2(inv * (target.x - p.x), inv * (target.y - p.y)));
    m.pending = 1;
}
inline void reset_move(const Level &lv, World &w, int b, Move &m) {
    if (!m.pending) {
        return;
    }
    m.pending = 0;
    set_velocity(lv, w, b, m.saved);
}
inline void wake_joint(const Level &lv, World &w, const FJoint &j) {
    set_awake(lv, w, int(j.bits >> 8 & 255)), set_awake(lv, w, int(j.bits >> 16 & 255));
}
inline void set_motor(const Level &lv, World &w, int joint, float32 speed, float32 most) {
    FJoint &j = w.j[joint];
    wake_joint(lv, w, j);
    j.bits |= 1u << 24, j.p1 = speed, j.p2 = most;
}

// each frame a script gives its collider a material, which remixes every contact of the body
// the game also touches the proxies, but a box that has not changed already has a contact for everything it meets
inline void set_material(const Level &lv, const ScriptInfo &s, World &w, bool slide) {
    const float32 *m = slide ? s.sliding : s.still;
    for (uint32 left = s.movers; left; left &= left - 1) {
        w.friction[__builtin_ctz(left)] = m[0], w.restitution[__builtin_ctz(left)] = m[1];
    }
    set_awake(lv, w, s.body);
    for (int at = 0; at < w.nc; ++at) {
        WContact &c = w.c[w.order[at]];
        if (c.bodyA != s.body && c.bodyB != s.body) {
            continue;
        }
        const ProxyInfo &pA = lv.proxy[c.a], &pB = lv.proxy[c.b];
        c.friction = b2MixFriction(friction_of(w, pA), friction_of(w, pB));
        c.restitution = b2MixRestitution(restitution_of(w, pA), restitution_of(w, pB));
    }
}

// everything before b2World::Step; returns the cursor's position at the end of it
WORLD_INLINE b2Vec2 frame_begin(const Level &lv, const FrameLevel &fl, World &w, Frame &f, float32 mouseX,
                                float32 mouseY) {
    using namespace goi;
    const auto at = [&](int node) {
        F4 p = world_position(f.h, node);
        return Vec3{p.x, p.y, p.z};
    };
    const int cursor = fl.chain[0];
    const FJoint &hinge = w.j[fl.hinge];
    const float32 angle = w.b[hinge.bits >> 16 & 255].a - w.b[hinge.bits >> 8 & 255].a - hinge.reference;
    const PlayerView view{fl.dt,
                          at(6),
                          at(2),
                          at(1),
                          {w.b[cursor].xf.p.x, w.b[cursor].xf.p.y},
                          hinge.reference * 57.29578f,
                          angle * 57.29578f,
                          0.0001f > fl.dt ? 0.0f : 1.0f / fl.dt * w.j[fl.slider].impulse.y};
    const PlayerCommand c = goi::fixed_update(f.pc, view, mouseX, mouseY);
    if (c.snapped) {
        move_position(lv, w, cursor, f.cursor, b2Vec2(c.snap_target.x, c.snap_target.y), fl.dt);
    }
    if (c.moved) {
        // the velocity set after a move waits for the step's end
        move_position(lv, w, cursor, f.cursor, b2Vec2(c.move_target.x, c.move_target.y), fl.dt);
        f.cursor.saved.Set(c.velocity.x, c.velocity.y);
    }
    // both speeds are inside the +-1e6 that SetMotor clamps to
    set_motor(lv, w, fl.hinge, c.hinge_speed * 0.017453292f, fl.hingeTorque);
    set_motor(lv, w, fl.slider, c.slider_speed, fl.sliderForce);
    for (int s = 0; s < SCRIPTS; ++s) {
        set_material(lv, fl.script[s], w, f.script[s].slide);
    }
    return w.b[cursor].xf.p;
}

// Joint2D::ReCreate on the joints of every body LateUpdate moved: fresh impulses, scaled anchors, a new list order
WORLD_INLINE void recreate_joints(const Level &lv, const FrameLevel &fl, World &w, const Frame &f, int from) {
    for (int k = from; k < CHAIN_BODIES; ++k) {
        uint8 old[WJ];
        for (int i = 0; i < WJ; ++i) {
            old[i] = w.jorder[i];
        }
        for (int i = 0; i < WJ; ++i) {
            const uint32 bits = w.j[old[i]].bits;
            if (int(bits >> 8 & 255) != fl.chain[k] && int(bits >> 16 & 255) != fl.chain[k]) {
                continue;
            }
            int at = 0;
            while (w.jorder[at] != old[i]) {
                ++at;
            }
            for (; at; --at) {
                w.jorder[at] = w.jorder[at - 1];
            }
            w.jorder[0] = old[i];
        }
    }
    goi::F4 scale[CHAIN_BODIES];
    for (int k = 1; k < CHAIN_BODIES; ++k) {
        scale[k] = goi::world_scale_lossy(f.h, k);
    }
    for (const ChainJoint &c : fl.joint) {
        FJoint &j = w.j[c.joint];
        const goi::F4 &a = scale[c.own], &b = scale[c.connected];
        j.anchorA = b2Vec2(c.anchorA.x * a.x, c.anchorA.y * a.y) - lv.body[j.bits >> 8 & 255].localCenter;
        j.anchorB = b2Vec2(c.anchorB.x * b.x, c.anchorB.y * b.y) - lv.body[j.bits >> 16 & 255].localCenter;
        j.impulse.SetZero(), j.motorImpulse = 0.0f, j.bits &= ~uint32(LIMIT_STATE);
        wake_joint(lv, w, j);
    }
}

// Teleporter.LateUpdate on both: Player and Cursor keep their offset; true when they moved
WORLD_INLINE bool teleport(World &w, Frame &f) {
    bool moved = false;
    for (int i = 0; i < 2; ++i) {
        const int at = TELEPORTER_BITS + 3 * i, there = TELEPORTER_BITS + 3 * (1 - i);
        if (w.ending >> at & SHOULD_ENABLE) {
            w.ending &= ~(uint32(TELEPORTER_OFF | SHOULD_ENABLE) << at);
        }
        if (!(w.ending >> at & SHOULD_TELEPORT)) {
            continue;
        }
        const goi::F4 player = f.h.local[1].pos, cursor = f.h.local[0].pos;
        const float32 x = goi::TELEPORTER_X[1 - i];
        goi::set_position(f.h, 1, {x, player.y, player.z, 0.0F});
        goi::set_position(
            f.h, 0,
            {x + (cursor.x - player.x), player.y + (cursor.y - player.y), player.z + (cursor.z - player.z), 0.0F});
        w.ending = (w.ending & ~(uint32(SHOULD_TELEPORT) << at)) | uint32(TELEPORTER_OFF | SHOULD_ENABLE) << at |
                   uint32(TELEPORTER_OFF) << there;
        moved = true;
    }
    return moved;
}

// PoseControl.LateUpdate: the Hub's z follows the right hand
WORLD_INLINE float32 hub_z(const Level &lv, const FrameLevel &fl, const World &w, const Frame &f, goi::F4 hub) {
    if (!fl.hand.animation || f.frame < fl.hand.from) {
        return fl.hubZ;
    }
    const FJoint &hinge = w.j[fl.hinge], &s = w.j[fl.slider];
    const float32 angle = w.b[hinge.bits >> 16 & 255].a - w.b[hinge.bits >> 8 & 255].a - hinge.reference;
    const int a = s.bits >> 8 & 255, b = s.bits >> 16 & 255;
    const b2Vec2 d =
        b2Mul(w.b[b].xf, s.anchorB + lv.body[b].localCenter) - b2Mul(w.b[a].xf, s.anchorA + lv.body[a].localCenter);
    const goi::Vec2 place = goi::hand_place(angle * 57.29578f, hinge.reference * 57.29578f,
                                            b2Dot(d, b2Mul(w.b[a].xf.q, s.axis)), s.lower, s.upper, f.h.local[2].rot);
    return goi::hand_z(*fl.hand.animation, fl.hand.breath[f.frame], place,
                       goi::nearest_spline_z(*fl.hand.animation, {hub.x, hub.y}));
}

// everything after b2World::Step; hub z's animation always counts as moved, as after the opening
WORLD_INLINE void frame_end(const Level &lv, const FrameLevel &fl, World &w, Frame &f, b2Vec2 cursorBefore) {
    using namespace goi;
    reset_move(lv, w, fl.chain[0], f.cursor), reset_move(lv, w, fl.crane, f.crane);
    const int returns = contact_callbacks(lv, fl, w, f);
    if (++f.frame >= fl.craneFrames) {
        f.overflow |= 32, f.frame = 0;
    }
    move_position(lv, w, fl.crane, f.crane, b2Vec2(fl.craneX[f.frame], fl.craneY), fl.dt);
    for (int k = 0; k < CHAIN_BODIES; ++k) {
        const int b = fl.chain[k];
        if (k >= 2 || w.awake >> b & 1) {
            write_back(f.h, k, w.b[b].xf.p.x, w.b[b].xf.p.y, w.b[b].a);
        }
    }
    const F4 tip = world_position(f.h, 6);
    if (returns && !(double(tip.y) - 0.4F < world_position(f.h, 1).y)) {
        f.pc.mouse_snap = true;
    }
    set_position(f.h, 0, {cursorBefore.x, cursorBefore.y, tip.z - 1.0F, 0.0F});
    const auto sync = [&](int at, float32 x, float32 y) {
        WBody &b = w.b[at];
        b.xf.q.Set(b.a), b.xf.p.Set(x, y);
        b.c = b.c0 = b2Mul(b.xf, lv.body[at].localCenter), b.a0 = b.a;
        synchronize_fixtures(lv, w, at, b.xf);
    };
    const bool teleported = teleport(w, f);
    if (teleported) {
        sync(fl.chain[0], f.h.local[0].pos.x, f.h.local[0].pos.y);
    }
    const F4 hub = world_position(f.h, 2);
    set_position(f.h, 2, {hub.x, hub.y, hub_z(lv, fl, w, f, hub), 0.0F});
    for (int k = teleported ? 1 : 2; k < CHAIN_BODIES; ++k) {
        const int at = fl.chain[k];
        const F4 p = world_position(f.h, k);
        sync(at, p.x, p.y);
        // its contacts keep their mixed friction: no material changed since they were made or remixed
        set_awake(lv, w, at);
    }
    recreate_joints(lv, fl, w, f, teleported ? 1 : 2);
}

template <bool FAST>
inline void step_frame(const Level &lv, const FrameLevel &fl, World &w, Frame &f, float32 mouseX, float32 mouseY) {
    const b2Vec2 cursor = frame_begin(lv, fl, w, f, mouseX, mouseY);
    FrameListener l{lv, fl, f};
    step_world<FAST>(lv, w, fl.dt, 300, 30, l);
    frame_end(lv, fl, w, f, cursor);
}

// the agent's view, number for number as goi::observe gives it
struct Observation {
    float32 v[2 + CHAIN_BODIES * 6 + 9];
};
inline void observe(const FrameLevel &fl, const World &w, const Frame &f, Observation &out) {
    const b2Vec2 p = w.b[fl.chain[1]].xf.p;
    int at = 0;
    out.v[at++] = p.x, out.v[at++] = p.y;
    for (int k = 0; k < CHAIN_BODIES; ++k) {
        const WBody &b = w.b[fl.chain[k]];
        out.v[at++] = b.xf.p.x - p.x, out.v[at++] = b.xf.p.y - p.y, out.v[at++] = b.a, out.v[at++] = b.v.x,
        out.v[at++] = b.v.y, out.v[at++] = b.w;
    }
    out.v[at++] = float32(f.pc.mouse_snap), out.v[at++] = float32(f.pc.inputs_to_skip),
    out.v[at++] = f.pc.pause_input_timer, out.v[at++] = f.pc.mouse_velocity_average, out.v[at++] = f.pc.old_angle;
    out.v[at++] = f.pc.old_mouse.x, out.v[at++] = f.pc.old_mouse.y, out.v[at++] = f.pc.mw.x, out.v[at++] = f.pc.mw.y;
}

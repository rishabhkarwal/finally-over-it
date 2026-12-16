#pragma once

// Unity's 2D collision callbacks as the game runs them: PhysicsManager2D's contact map (Begin, End, PreSolve and
// PostSolve listeners), ProcessContacts, SendContactCallbacks, and the two scripts whose callbacks reach physics,
// PotSounds and HammerCollisions; addresses and layouts are in docs/reverse_engineering.md

#include <Box2D/Box2D.h>

#include <array>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

#include "player_control.hpp"

namespace goi {

// one Collider2D as the callbacks see it
struct ContactCollider {
    std::uint64_t ptr = 0;
    int id = 0;
    std::uint64_t go = 0;
    std::uint64_t rb = 0;
    std::uint64_t rb_go = 0;
    b2Body *rb_body = nullptr;
    // Collision2D.gameObject is the attached Rigidbody2D's GameObject if there is one, else the collider's
    int seen_layer = 0;
};

// one record per fixture pair and child pair, written in PreSolve and PostSolve
struct ContactRecord {
    bool drop = false;
    bool enabled = false;
    const b2Fixture *fix_lo = nullptr;
    const b2Fixture *fix_hi = nullptr;
    std::int32_t child_lo = 0;
    std::int32_t child_hi = 0;
    std::int32_t point_count = 0;
    Vec2 normal{};
    std::array<Vec2, 2> point{};
    std::array<Vec2, 2> rel_vel{};
    std::array<float, 2> separation{};
    std::array<float, 2> normal_impulse{};
    std::array<float, 2> tangent_impulse{};
    // points the block solver kept; past it the game copies stale stack bytes, which the sim sets to 0
    std::int32_t solved_count = 0;
};

// a map entry's value; state 1 entered, 2 exited, 3 entered and exited, 4 staying
struct ContactEntry {
    std::vector<ContactRecord> records;
    std::uint32_t state = 0;
    std::int32_t live = 0;
    const ContactCollider *col_a = nullptr;
    const ContactCollider *col_b = nullptr;
    bool enabled = false;
    bool trigger = false;
    bool pending = false;
};

struct ContactBucket {
    std::uint32_t hash = 0xffffffffU;
    const ContactCollider *lo = nullptr;
    const ContactCollider *hi = nullptr;
    ContactEntry value;
};

// core::hash_map over (lower instance id collider, higher); bucket i holds index i * 0x10, as in the game
// do
struct ContactMap {
    static constexpr std::uint32_t EMPTY = 0xffffffffU;
    static constexpr std::uint32_t GONE = 0xfffffffeU;

    std::vector<ContactBucket> buckets = std::vector<ContactBucket>(1);
    std::uint32_t mask = 0;
    std::uint32_t count = 0;
    std::uint32_t free = 0;

    static std::uint32_t hash(int lo, int hi) {
        std::uint32_t h = static_cast<std::uint32_t>(lo) * 0x1001U + 0x7ed55d16U;
        h = h ^ static_cast<std::uint32_t>(hi) ^ (h >> 19U) ^ 0xc761c23cU;
        return (h * 0x4200U + 0xaccf6200U) ^ (h * 0x21U + 0xe9f8cc1dU);
    }

    ContactBucket &at(std::uint32_t index) { return buckets.at(index >> 4U); }

    ContactEntry *find(const ContactCollider *lo, const ContactCollider *hi) {
        const std::uint32_t h = hash(lo->id, hi->id);
        const std::uint32_t key = h & ~3U;
        std::uint32_t i = h & mask;
        for (std::uint32_t step = 0x10;; step += 0x10) {
            ContactBucket &b = at(i);
            if (b.hash == key && b.lo == lo && b.hi == hi) {
                return &b.value;
            }
            if (b.hash == EMPTY) {
                return nullptr;
            }
            i = (i + step) & mask;
        }
    }

    // operator[] for a key find has just missed
    ContactEntry &insert(const ContactCollider *lo, const ContactCollider *hi) {
        if (free == 0) {
            const bool full = ((mask >> 4U) * 2 + 2) / 3 <= count * 2;
            grow(!full ? mask : mask != 0 ? mask * 2 + 0x10 : 0x3f0);
        }
        const std::uint32_t h = hash(lo->id, hi->id);
        std::uint32_t i = h & mask;
        if (at(i).hash <= 0xfffffffdU) {
            for (std::uint32_t step = 0x10; at(i = (i + step) & mask).hash < GONE; step += 0x10) {
            }
        }
        ContactBucket &b = at(i);
        ++count;
        free -= b.hash == EMPTY ? 1 : 0;
        b = ContactBucket{h & ~3U, lo, hi, {}};
        return b.value;
    }

    // grow: rehash live entries in bucket order, dropping tombstones
    void grow(std::uint32_t new_mask) {
        std::vector<ContactBucket> next(new_mask / 16 + 1);
        for (ContactBucket &b : buckets) {
            if (b.hash <= 0xfffffffdU) {
                std::uint32_t i = b.hash & new_mask;
                for (std::uint32_t step = 0x10; next.at(i >> 4U).hash != EMPTY; step += 0x10) {
                    i = (i + step) & new_mask;
                }
                next.at(i >> 4U) = std::move(b);
            }
        }
        buckets = std::move(next);
        mask = new_mask;
        free = ((new_mask >> 4U) * 2 + 2) / 3 - count;
    }
};

// PhysicsManager2D's b2ContactListener; fixture user data indexes `fixture_collider`, as GameFilter's does
class ContactListener : public b2ContactListener {
  public:
    ContactMap map;
    std::vector<const ContactCollider *> fixture_collider;

    const ContactCollider *of(const b2Fixture *f) const {
        return fixture_collider.at(reinterpret_cast<std::size_t>(f->GetUserData()));
    }

    void BeginContact(b2Contact *c) override {
        const b2Fixture *fa = c->GetFixtureA(), *fb = c->GetFixtureB();
        const ContactCollider *lo = of(fa), *hi = of(fb);
        if (hi->id < lo->id) {
            std::swap(lo, hi);
        }
        const bool trigger = fa->IsSensor() || fb->IsSensor();
        ContactEntry *e = map.find(lo, hi);
        if (e == nullptr) {
            e = &map.insert(lo, hi);
            e->live += 1;
            e->enabled = c->IsEnabled();
            e->state = 1;
            e->trigger = trigger;
            e->col_a = lo;
            e->col_b = hi;
            return;
        }
        e->trigger = trigger;
        e->live += 1;
        if (e->pending) {
            throw std::runtime_error("BeginContact on a pending contact entry is not ported");
        }
        e->enabled = c->IsEnabled();
        e->state = e->state == 2 ? 4 : e->state == 3 ? 1 : e->state;
    }

    void EndContact(b2Contact *c) override {
        c->SetEnabled(true);
        const Key k = key(c);
        ContactEntry &e = entry(k, "EndContact");
        e.live -= 1;
        if (!e.trigger) {
            for (std::size_t i = 0; i < e.records.size(); ++i) {
                if (k.matches(e.records[i])) {
                    if ((e.state | 2U) != 3) {
                        e.records[i] = e.records.back();
                        e.records.pop_back();
                    } else {
                        e.records[i].drop = true;
                    }
                    break;
                }
            }
        }
        if (e.live <= 0 && !e.pending) {
            e.state = e.state == 4 ? 2 : e.state == 1 ? 3 : e.state;
        }
    }

    void PreSolve(b2Contact *c, const b2Manifold * /*old*/) override {
        const Key k = key(c);
        ContactEntry &e = entry(k, "PreSolve");
        ContactRecord *r = record(e, k);
        if (r == nullptr) {
            r = &e.records.emplace_back();
            r->fix_lo = k.fix_lo;
            r->fix_hi = k.fix_hi;
            r->child_lo = k.child_lo;
            r->child_hi = k.child_hi;
        }
        e.enabled = c->IsEnabled();
        r->enabled = e.enabled;
        b2WorldManifold wm;
        c->GetWorldManifold(&wm);
        r->normal = k.swapped ? Vec2{wm.normal.x, wm.normal.y} : Vec2{-wm.normal.x, -wm.normal.y};
        r->point_count = c->GetManifold()->pointCount;
        const b2Body *lo = k.fix_lo->GetBody(), *hi = k.fix_hi->GetBody();
        const b2Vec2 vl = lo->GetLinearVelocity(), vh = hi->GetLinearVelocity();
        const b2Vec2 cl = lo->GetWorldCenter(), ch = hi->GetWorldCenter();
        const float wl = lo->GetAngularVelocity(), wh = hi->GetAngularVelocity();
        for (int i = 0; i < r->point_count; ++i) {
            const b2Vec2 p = wm.points[i];
            r->point.at(i) = {p.x, p.y};
            r->separation.at(i) = wm.separations[i];
            r->rel_vel.at(i) = {(vh.x - (p.y - ch.y) * wh) - (vl.x - (p.y - cl.y) * wl),
                                ((p.x - ch.x) * wh + vh.y) - ((p.x - cl.x) * wl + vl.y)};
        }
    }

    void PostSolve(b2Contact *c, const b2ContactImpulse *impulse) override {
        const Key k = key(c);
        ContactRecord *r = record(entry(k, "PostSolve"), k);
        if (r == nullptr) {
            throw std::runtime_error("PostSolve found no contact record");
        }
        r->solved_count = impulse->count;
        for (int i = 0; i < r->point_count; ++i) {
            r->normal_impulse.at(i) = i < impulse->count ? impulse->normalImpulses[i] : 0.0F;
            r->tangent_impulse.at(i) = i < impulse->count ? impulse->tangentImpulses[i] : 0.0F;
        }
    }

  private:
    // the collider pair with the lower instance id first, A on a tie; fixtures and children follow
    struct Key {
        const ContactCollider *lo, *hi;
        const b2Fixture *fix_lo, *fix_hi;
        std::int32_t child_lo, child_hi;
        bool swapped;
        bool matches(const ContactRecord &r) const {
            return r.fix_lo == fix_lo && r.fix_hi == fix_hi && r.child_lo == child_lo && r.child_hi == child_hi;
        }
    };

    Key key(const b2Contact *c) const {
        const b2Fixture *fa = c->GetFixtureA(), *fb = c->GetFixtureB();
        const ContactCollider *a = of(fa), *b = of(fb);
        if (b->id < a->id) {
            return {b, a, fb, fa, c->GetChildIndexB(), c->GetChildIndexA(), true};
        }
        return {a, b, fa, fb, c->GetChildIndexA(), c->GetChildIndexB(), false};
    }

    ContactEntry &entry(const Key &k, const char *who) {
        ContactEntry *e = map.find(k.lo, k.hi);
        if (e == nullptr) {
            throw std::runtime_error(std::string(who) + " found no contact entry");
        }
        return *e;
    }

    static ContactRecord *record(ContactEntry &e, const Key &k) {
        for (ContactRecord &r : e.records) {
            if (k.matches(r)) {
                return &r;
            }
        }
        return nullptr;
    }
};

// one emitted callback item, a copy of an entry taken in ProcessContacts
struct ContactEvent {
    std::vector<ContactRecord> records;
    std::uint32_t state = 0;
    const ContactCollider *col_a = nullptr;
    const ContactCollider *col_b = nullptr;
    bool enabled = false;
    bool trigger = false;
};

// ProcessContacts with a world that is playing; the items it hands to SendContactCallbacks
inline std::vector<ContactEvent> process_contacts(ContactMap &m) {
    std::vector<ContactEvent> out;
    for (ContactBucket &b : m.buckets) {
        if (b.hash >= ContactMap::GONE) {
            continue;
        }
        ContactEntry &e = b.value;
        if (e.pending) {
            throw std::runtime_error("ProcessContacts on a pending contact entry is not ported");
        }
        const auto asleep = [](const ContactCollider *c) { return c->rb == 0 || !c->rb_body->IsAwake(); };
        if (e.state != 4 || !asleep(e.col_a) || !asleep(e.col_b)) {
            out.push_back({e.records, e.state, e.col_a, e.col_b, e.enabled, e.trigger});
        }
        if (static_cast<std::size_t>(e.live) != e.records.size() && !e.records.empty()) {
            for (std::size_t i = 0; i < e.records.size();) {
                if (e.records[i].drop) {
                    e.records[i] = e.records.back();
                    e.records.pop_back();
                } else {
                    ++i;
                }
            }
        }
        if (e.state == 1) {
            e.state = 4;
        } else if (e.state == 2 || e.state == 3) {
            if (e.state == 3) {
                out.back().state = 1;
                ContactEvent exit = out.back();
                exit.records.clear();
                exit.state = 2;
                out.push_back(std::move(exit));
            }
            b.hash = ContactMap::GONE;
            b.value = {};
            --m.count;
        }
    }
    return out;
}

struct ContactPoint {
    Vec2 point, normal, rel_vel;
    float separation, normal_impulse, tangent_impulse;
};

// the Collision2D one receiver gets: `collider` is the other side, `self` its own
struct Collision {
    char kind;
    const ContactCollider *collider, *self;
    Vec2 relative_velocity;
    std::vector<ContactPoint> contacts;
};

// Collision2D.contacts (CreateCollision2DContactsArray), read from the map after ProcessContacts
inline std::vector<ContactPoint> collision_contacts(ContactMap &m, const ContactCollider *collider,
                                                    const ContactCollider *other) {
    std::vector<ContactPoint> out;
    if (collider == other) {
        return out;
    }
    const bool flip = collider->id <= other->id;
    ContactEntry *e = flip ? m.find(collider, other) : m.find(other, collider);
    if (e == nullptr || e->trigger || (e->state != 1 && e->state != 4)) {
        return out;
    }
    const auto f = [flip](Vec2 v) { return flip ? Vec2{-v.x, -v.y} : v; };
    for (const ContactRecord &r : e->records) {
        for (int i = 0; i < r.point_count; ++i) {
            out.push_back({r.point.at(i), f(r.normal), f(r.rel_vel.at(i)), r.separation.at(i), r.normal_impulse.at(i),
                           r.tangent_impulse.at(i)});
        }
    }
    return out;
}

// PotSounds ('P', on the pot) or HammerCollisions ('H', on the tip): the state their callbacks and FixedUpdate share
struct ContactScript {
    char kind;
    std::uint64_t go;
    std::uint64_t own;
    const b2Body *rb;
    bool slide;
    std::array<float, 2> still, sliding;
    std::map<const ContactCollider *, std::vector<Vec2>> points;
    int hammer_returns = 0;

    // FixedUpdate: the friction and bounciness it sets on its own collider
    std::array<float, 2> material() const { return slide ? sliding : still; }

    void message(const Collision &c, int terrain) {
        const bool on_terrain = c.collider->seen_layer == terrain;
        auto stored = points.find(c.collider);
        if (c.kind == 'e') {
            if (!on_terrain || (kind == 'H' && c.contacts.empty())) {
                return;
            }
            if (kind == 'H' && mono::magnitude(c.relative_velocity) > 14.0F) {
                ++hammer_returns;
            }
            if (stored == points.end() && (kind == 'H' || points.empty())) {
                points[c.collider] = positions(c);
            }
        } else if (c.kind == 's') {
            if (!on_terrain || stored == points.end()) {
                return;
            }
            const float threshold = kind == 'P' ? 0.07F : 0.03F;
            bool flag = true;
            float num2 = 0.0F;
            for (const ContactPoint &p : c.contacts) {
                for (const Vec2 &q : stored->second) {
                    const float magnitude = mono::magnitude(mono::sub(q, p.point));
                    const double ratio = (1.0 + std::abs(p.tangent_impulse)) / (1.0 + std::abs(p.normal_impulse));
                    num2 = mono::max(mono::r4(ratio), num2);
                    if (magnitude < threshold) {
                        flag = false;
                        break;
                    }
                }
            }
            const float speed = mono::magnitude({rb->GetLinearVelocity().x, rb->GetLinearVelocity().y});
            if (kind == 'P' ? num2 > 6.0F && speed > 2.0F : speed > 0.3F && num2 > 5.0F) {
                flag = true;
            }
            if (flag && c.collider->rb == 0) {
                stored->second = positions(c);
            }
            slide = flag;
        } else {
            if (on_terrain && stored != points.end()) {
                points.erase(stored);
            }
            slide = points.empty() ? true : slide;
        }
    }

  private:
    static std::vector<Vec2> positions(const Collision &c) {
        std::vector<Vec2> out;
        out.reserve(c.contacts.size());
        for (const ContactPoint &p : c.contacts) {
            out.push_back(p.point);
        }
        return out;
    }
};

// SendContactCallbacks restricted to the scripts given: per item colA's GameObject, then rbA's if it is
// another, then colB's, then rbB's; `log`, if given, gets every Collision a script received
inline void send_contact_callbacks(const std::vector<ContactEvent> &events, ContactMap &m,
                                   std::vector<ContactScript> &scripts, int terrain,
                                   std::vector<std::pair<char, Collision>> *log) {
    for (const ContactEvent &ev : events) {
        if (ev.state == 0 || ev.trigger) {
            continue;
        }
        const char kind = ev.state == 1 ? 'e' : ev.state == 2 ? 'x' : 's';
        const auto deliver = [&](std::uint64_t go, const ContactCollider *self) {
            const ContactCollider *other = self == ev.col_b ? ev.col_a : ev.col_b;
            // the negation flips sign bits, so an item without records gives -0 to colB
            Vec2 rel = ev.records.empty() ? Vec2{0.0F, 0.0F} : ev.records.front().rel_vel.front();
            rel = self == ev.col_b ? Vec2{-rel.x, -rel.y} : rel;
            for (ContactScript &s : scripts) {
                if (s.go == go) {
                    Collision c{kind, other, self, rel, collision_contacts(m, other, self)};
                    s.message(c, terrain);
                    if (log != nullptr) {
                        log->emplace_back(s.kind, std::move(c));
                    }
                }
            }
        };
        const ContactCollider *a = ev.col_a, *b = ev.col_b;
        deliver(a->go, a);
        if (a->rb != 0 && a->rb_go != a->go) {
            deliver(a->rb_go, a);
        }
        deliver(b->go, b);
        if (b->rb != 0 && b->rb_go != b->go) {
            deliver(b->rb_go, b);
        }
    }
}

} // namespace goi

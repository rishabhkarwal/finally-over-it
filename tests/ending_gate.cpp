// gate: the ending's rules on a climber placed near the zero-gravity zone, checked step by step against its scripts
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <memory>
#include <string>

#include "env.hpp"

namespace {

using goi::Game;

bool same(float a, float b) {
    return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
}

int failures = 0;

void check(bool ok, const char *run, int k, const char *what) {
    if (!ok && ++failures <= 20) {
        std::printf("%s, step %d: %s\n", run, k, what);
    }
}

// the level start with the climber and cursor moved so the pot sits at (x, y), all moving at v
std::unique_ptr<Game> placed(char **argv, b2Vec2 at, b2Vec2 v, float gravity) {
    std::unique_ptr<Game> g = goi::start_level(argv[1], argv[2]);
    const b2Vec2 d = at - g->body[1]->GetPosition();
    for (const std::size_t i : {0U, 1U}) {
        g->h.local[i].pos.x += d.x;
        g->h.local[i].pos.y += d.y;
    }
    for (std::size_t i = 0; i < goi::CHAIN; i++) {
        b2Body *b = g->body.at(i);
        goi::sync_position(b, b->GetPosition() + d);
        b->SetLinearVelocity(v);
        b->SetAngularVelocity(0.0F);
    }
    g->pc.anchor.x += d.x;
    g->pc.anchor.y += d.y;
    g->w.world->SetGravity({0.0F, gravity});
    return g;
}

// the pull of all wells on a body, summed the way AddForce does, once per collider
b2Vec2 pull(const b2Body *b, int colliders) {
    b2Vec2 sum{0.0F, 0.0F};
    for (int c = 0; c < colliders; c++) {
        for (const goi::Vec2 w : goi::GRAVITY_WELLS) {
            const goi::Vec2 f = goi::well_force(w, {b->GetPosition().x, b->GetPosition().y});
            sum += b2Vec2{f.x, f.y};
        }
    }
    return sum;
}

struct Result {
    int zero = 0, low = 0, won = 0, jumps = 0;
    float first_jump = 0.0F;
};

Result play(const char *name, Game &g, int steps, float mouse) {
    Result r;
    for (int k = 0; k < steps; k++) {
        const b2Vec2 before = g.w.world->GetGravity();
        const bool was_won = g.ending.won;
        goi::fixed_update(g, mouse * std::sin(static_cast<float>(k) * 0.1F), mouse * 0.5F);
        goi::physics_step(g);
        goi::contact_callbacks(g, nullptr);
        std::array<b2Vec2, goi::CHAIN> p{}, v{};
        std::array<float, goi::CHAIN> a{};
        for (std::size_t i = 0; i < goi::CHAIN; i++) {
            p.at(i) = g.body.at(i)->GetPosition();
            v.at(i) = g.body.at(i)->GetLinearVelocity();
            a.at(i) = g.body.at(i)->GetAngle();
        }
        goi::late_update(g);
        const b2Vec2 now = g.w.world->GetGravity();
        r.zero += now.y == 0.0F && before.y != 0.0F ? 1 : 0;
        r.low += now.y == -30.0F && before.y == 0.0F ? 1 : 0;
        r.won += g.ending.won && !was_won ? 1 : 0;
        if (g.ending.won && !was_won) {
            check(same(now.y, 1.2F), name, k, "the win did not set gravity to 1.2");
            check(b2Max(g.body[1]->GetPosition().y, g.body[6]->GetPosition().y) > g.ending.zone_top - 5.0F, name, k,
                  "won below the zone's top");
        }
        const float dx = g.body[1]->GetPosition().x - p[1].x;
        if (std::abs(dx) > 1.0F) {
            r.first_jump = r.jumps++ == 0 ? dx : r.first_jump;
            check(same(g.body[1]->GetPosition().x, goi::TELEPORTER_X[dx < 0.0F ? 1 : 0]), name, k,
                  "the pot is not at the other teleporter's x");
            for (std::size_t i = 0; i < goi::CHAIN; i++) {
                const b2Body *b = g.body.at(i);
                check(i == 0 || std::abs(b->GetPosition().x - p.at(i).x - dx) < 1e-3F, name, k, "a body fell behind");
                check(i == 0 || std::abs(b->GetPosition().y - p.at(i).y) < 1e-3F, name, k, "a body's y changed");
                check(same(b->GetAngle(), a.at(i)), name, k, "an angle changed");
                check(same(b->GetLinearVelocity().x, v.at(i).x) && same(b->GetLinearVelocity().y, v.at(i).y), name, k,
                      "a velocity changed");
            }
        }
    }
    return r;
}

} // namespace

int main(int argc, char **argv) {
    if (argc != 3 || !std::filesystem::exists(std::string(argv[1]) + "/f0.bin")) {
        std::fprintf(stderr, "usage: ending_gate recs/frames/seg3 recs/curves.bin\n");
        return 77;
    }
    try {
        {
            // deep inside: every collider pulls its body, three on the pot and one on the tip, and gravity is zero
            const auto g = placed(argv, {60.0F, 400.0F}, {0.0F, 0.0F}, 0.0F);
            for (int k = 0; k < 40; k++) {
                goi::fixed_update(*g, 0.0F, 0.0F);
                goi::physics_step(*g);
                goi::contact_callbacks(*g, nullptr);
                const b2Vec2 pot = pull(g->body[1], 3), tip = pull(g->body[6], 1);
                check(k < 2 || (same(g->body[1]->m_force.x, pot.x) && same(g->body[1]->m_force.y, pot.y)), "drift", k,
                      "the pot's force is not three pulls");
                check(k < 2 || (same(g->body[6]->m_force.x, tip.x) && same(g->body[6]->m_force.y, tip.y)), "drift", k,
                      "the tip's force is not one pull");
                goi::late_update(*g);
            }
            check(g->w.world->GetGravity().y == 0.0F && !g->ending.won, "drift", 40, "gravity came back");
        }
        const auto run = [&](const char *name, b2Vec2 at, b2Vec2 v, float gravity, int steps, float mouse, auto ok) {
            const auto g = placed(argv, at, v, gravity);
            const Result r = play(name, *g, steps, mouse);
            std::printf("%-15s pot ends at (%.3f, %.3f), gravity %g; to zero %d, to -30 %d, won %d, jumps %d (%.3f)\n",
                        name, g->body[1]->GetPosition().x, g->body[1]->GetPosition().y, g->w.world->GetGravity().y,
                        r.zero, r.low, r.won, r.jumps, r.first_jump);
            check(ok(r), name, steps, "unexpected outcome");
        };
        run("enter from below", {58.6F, 354.0F}, {-0.3F, 25.0F}, -30.0F, 90, 0.0F,
            [](const Result &r) { return r.zero > 0 && r.won == 0 && r.jumps == 0; });
        run("leave low", {58.8F, 361.5F}, {0.0F, -12.0F}, 0.0F, 120, 0.0F,
            [](const Result &r) { return r.low > 0 && r.won == 0; });
        run("cross right", {97.0F, 420.0F}, {15.0F, 0.0F}, 0.0F, 90, 0.0F,
            [](const Result &r) { return r.jumps == 1 && r.first_jump < -70.0F; });
        run("cross left", {29.0F, 430.0F}, {-15.0F, 0.5F}, 0.0F, 90, 0.0F,
            [](const Result &r) { return r.jumps == 1 && r.first_jump > 70.0F; });
        run("leave at the top", {70.0F, 465.5F}, {0.0F, 15.0F}, 0.0F, 150, 0.0F,
            [](const Result &r) { return r.won == 1 && r.low == 0; });
        run("drift, swinging", {60.0F, 400.0F}, {0.0F, 0.0F}, 0.0F, 240, 3.0F,
            [](const Result &r) { return r.won == 0 && r.low == 0; });
        std::printf("%d checks failed\n", failures);
        return failures == 0 ? 0 : 1;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "ending_gate: %s\n", e.what());
        return 1;
    }
}

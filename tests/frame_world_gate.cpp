// runs the compact frame freely beside goi::step on the stock Box2D and compares everything after every frame
// usage: frame_world_gate <seg or scene.bin> <curves> <pattern> [frames.bin]; the file gets every SPAN frames' start and end
// patterns 0..2 play, 3..7 also throw the player, 8 and up start round the zero-gravity zone; only those re-import
#include <filesystem>
#include <string>
#include "frame_import.hpp"
#include "captures.hpp"
#include "throw_player.hpp"
#include "view.hpp"

// moves the climber and cursor to one of the zone's edges, corners or its middle, with a speed that crosses it
static void enter_zone(goi::Game &g) {
    auto unit = [] { return float32(std::rand()) / float32(RAND_MAX) * 2.0f - 1.0f; };
    const float32 at[6][4] = {{58.6f, 354, 0, 25}, {58.8f, 361.5f, 0, -12}, {97, 420, 15, 0},
                              {29, 430, -15, 0},   {70, 465, 0, 12},        {60, 410, 0, 0}};
    const float32 *s = at[std::rand() % 6];
    const b2Vec2 d = b2Vec2(s[0] + 3.0f * unit(), s[1] + 1.5f * unit()) - g.body[1]->GetPosition(),
                 v(s[2] + 3.0f * unit(), s[3] + 3.0f * unit());
    for (size_t i = 0; i < 2; ++i) {
        g.h.local[i].pos.x += d.x, g.h.local[i].pos.y += d.y;
    }
    for (b2Body *b : g.body) {
        goi::sync_position(b, b->GetPosition() + d), b->SetLinearVelocity(v), b->SetAngularVelocity(2.0f * unit());
    }
    g.pc.anchor.x += d.x, g.pc.anchor.y += d.y;
    g.ending.won = false, g.w.world->SetGravity(b2Vec2(0.0f, s[1] < 358 ? -30.0f : 0.0f));
}
// how many of the view's rays differ from Box2D's own ray cast against every terrain polygon
static int wrong_rays(const LevelStore &level, b2World &world, const View &y) {
    constexpr float32 NEAR = 1e-3f;
    int wrong = 0;
    for (int k = 0; k < ALL_RAYS; ++k) {
        const bool distant = k >= RAYS;
        const int own = distant ? k - RAYS : k, pots = distant ? FAR_POT_RAYS : POT_RAYS;
        const bool pot = own < pots;
        const double turn =
            2 * M_PI * (pot ? double(own) / pots : double(own - pots) / (distant ? FAR_TIP_RAYS : TIP_RAYS));
        const b2Vec2 from(y.v[0] + (pot ? 0.0f : y.v[TIP_AT]), y.v[1] + (pot ? 0.0f : y.v[TIP_AT + 1]));
        const float32 length = distant ? (pot ? 40.0f : 12.0f)
                               : pot   ? 12.0f
                                       : 4.0f,
                      far = y.v[(distant ? FIRST_FAR : FIRST_RAY) + own];
        const float32 *facing = &y.v[(distant ? FIRST_FAR_NORMAL : FIRST_NORMAL) + 2 * own];
        const b2Vec2 normal(facing[0], facing[1]);
        const b2RayCastInput in{from, from + length * b2Vec2(float32(std::cos(turn)), float32(std::sin(turn))), 1.0f};
        float32 best = 1.0f;
        bool same = far == 1.0f && normal.LengthSquared() == 0.0f;
        for (b2Body *b = world.GetBodyList(); b != nullptr; b = b->GetNext()) {
            for (b2Fixture *f = b->GetFixtureList(); f != nullptr; f = f->GetNext()) {
                if (f->m_proxyCount == 0) {
                    continue;
                }
                const ProxyInfo &info = level.proxy[size_t(f->m_proxies[0].proxyId)];
                if (info.mover >= 0 || info.sensor != 0u || info.circle != 0u) {
                    continue;
                }
                b2RayCastOutput hit;
                if (f->TestPoint(from)) {
                    hit = {b2Vec2(0.0f, 0.0f), 0.0f};
                } else if (!f->RayCast(&hit, in, 0)) {
                    continue;
                }
                best = b2Min(best, hit.fraction);
                // two faces can meet where the ray lands, and either is right
                same |= b2Abs(hit.fraction - far) < NEAR && (hit.normal - normal).Length() < NEAR;
            }
        }
        wrong += static_cast<int>(!same || b2Abs(best - far) > NEAR);
    }
    return wrong;
}
#ifdef __aarch64__
static void flush_subnormals(bool on) {
    const uint64_t bit = 1u << 24, was = __builtin_arm_rsr64("fpcr");
    __builtin_arm_wsr64("fpcr", on ? was | bit : was & ~bit);
}
#else
static void flush_subnormals(bool on) {
    if (on) {
        refuse("FLUSH needs an ARM CPU", 0);
    }
}
#endif

int main(int argc, char **argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: frame_world_gate <seg or scene.bin> <curves> <pattern> [frames.bin]\n");
        return 2;
    }
    if (!std::filesystem::is_regular_file(argv[1]) && !std::filesystem::exists(std::string(argv[1]) + "/f0.bin")) {
        std::puts("no recording: skipped");
        return 77;
    }
    const int pattern = std::stoi(argv[3]), frames = 4000, CRANE_FRAMES = 480 * 120,
              SPAN = (std::getenv("SPAN") != nullptr) ? std::stoi(std::getenv("SPAN")) : 80;
    auto g = goi::start_level(argv[1], argv[2]);
    // HAND=<hub.bin> gives the Hub the hand's z
    goi::LevelHand hand;
    if (const char *path = std::getenv("HAND")) {
        hand = goi::level_hand(path, *g, CRANE_FRAMES), g->hand = hand.hand();
    }
    static LevelStore level;
    static FrameStore store;
    static World mine, stock;
    static Frame f, want;
    import_level(*g->w.world, level), import_frame_level(*g, level, store, CRANE_FRAMES);
    const bool flush = std::getenv("FLUSH") != nullptr;
    std::FILE *out = argc > 4 ? std::fopen(argv[4], "wb") : nullptr;
    if (argc > 4 && (out == nullptr)) {
        std::perror(argv[4]);
        return 1;
    }
    const auto write = [&](const void *p, size_t size, size_t n) {
        if (out && std::fwrite(p, size, n, out) != n) {
            refuse("write failed", 0);
        }
    };
    const int head[4] = {int(level.proxy.size()), int(level.nodes.size()), int(sizeof(World)), int(sizeof(Level))};
    write(head, sizeof head, 1), write(&level.lv, sizeof(Level), 1), write(level.shapes.data(), 1, level.shapes.size());
    write(level.proxy.data(), sizeof(ProxyInfo), level.proxy.size()),
        write(level.collide.data(), 4, level.collide.size()),
        write(level.nodes.data(), sizeof(TerrainNode), level.nodes.size());
    const int more[4] = {int(store.info.size()), int(store.craneX.size()), int(sizeof(Frame)), int(sizeof(FrameLevel))};
    write(more, sizeof more, 1), write(&store.fl, sizeof(FrameLevel), 1),
        write(store.collider.data(), 2, store.collider.size());
    write(store.info.data(), sizeof(FrameCollider), store.info.size()),
        write(store.craneX.data(), 4, store.craneX.size());
    static World startWorld;
    static Frame startFrame;
    std::srand(pattern < 3 ? 1 : unsigned(pattern));
    int bad = 0, entries = 0, records = 0, keys = 0, points = 0, snaps = 0, zero = 0, low = 0, wins = 0, jumps = 0;
    uint32 mask = 0;
    const RoutePoint route[2] = {{0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 1.0f}}; // the rays do not use it
    int rays = 0, hits = 0, wrongRays = 0;
    for (int n = 0; n < frames; n++) {
        const auto [dx, dy] = mouse_at(pattern, n);
        const bool thrown = pattern > 2 && n % SPAN == 0;
        if (thrown && pattern > 7) {
            enter_zone(*g);
        } else if (thrown) {
            throw_player(level, *g->w.world, false);
        }
        if (g->w.world->GetContactCount() > WC) {
            std::printf("pattern %d stops at frame %d: a throw made %d contacts; %d frames differ before it\n", pattern,
                        n, g->w.world->GetContactCount(), bad);
            return static_cast<int>(bad != 0);
        }
        if ((n == 0) || thrown) {
            import_game_world(*g, level, store, mine), import_frame(*g, store, f);
        }
        if (n % SPAN == 0) {
            startWorld = mine, startFrame = f;
        }
        const uint32 was = mine.ending;
        const float32 x = mine.b[store.fl.chain[1]].xf.p.x;
        goi::step(*g, dx, dy, 1);
        // FLUSH=1 zeroes subnormals in this step only, as Apple's GPU does
        if (flush) {
            flush_subnormals(true);
        }
        step_frame<true>(level.lv, store.fl, mine, f, dx, dy);
        if (flush) {
            flush_subnormals(false);
        }
        import_game_world(*g, level, store, stock), import_frame(*g, store, want);
        zero += static_cast<int>(((was & NO_GRAVITY) == 0u) && ((mine.ending & NO_GRAVITY)) != 0u),
            low += static_cast<int>(((was & NO_GRAVITY) != 0u) && ((mine.ending & (NO_GRAVITY | UP_GRAVITY))) == 0u),
            wins += static_cast<int>(((mine.ending & WON) != 0u) && ((was & WON)) == 0u);
        jumps += static_cast<int>(b2Abs(mine.b[store.fl.chain[1]].xf.p.x - x) > 70.0f);
        const int worlds = compare_worlds(mine, stock, bad < 200);
        const std::vector<uint32> a = frame_words(f), b = frame_words(want);
        const bool sameFrame = a.size() == b.size() && same_words(a.data(), b.data(), a.size() * 4);
        if ((worlds != 0) || !sameFrame) {
            size_t at = 0;
            while (at < a.size() && at < b.size() && a[at] == b[at]) {
                ++at;
            }
            if (bad++ < 3) {
                std::printf(
                    "  pattern %d frame %d: %d world parts differ, frame words %zu and %zu, first difference at %zu\n",
                    pattern, n, worlds, a.size(), b.size(), a == b ? 0 : at);
            }
        }
        Observation seen;
        float expected[goi::OBS];
        static_assert(sizeof seen == sizeof expected);
        observe(store.fl, mine, f, seen), goi::observe(*g, expected);
        // the gate is on bits, so 0 and -0 differ
        // NOLINTNEXTLINE(bugprone-suspicious-memory-comparison)
        if (std::memcmp(&seen, expected, sizeof seen) != 0) {
            std::printf("  pattern %d frame %d: observations differ\n", pattern, n);
            return 1;
        }
        if (n % 100 == 0) {
            View y;
            view(level.lv, store.fl, route, 2, mine, f, y);
            rays += ALL_RAYS, wrongRays += wrong_rays(level, *g->w.world, y);
            hits += int(std::count_if(y.v + FIRST_RAY, y.v + FIRST_RAY + RAYS, [](float32 q) { return q < 1.0f; }));
        }
        if ((mine.overflow | f.overflow) != 0u) {
            std::printf("  pattern %d frame %d: overflow %x %x\n", pattern, n, mine.overflow, f.overflow);
            return 1;
        }
        if (n % SPAN == SPAN - 1) {
            const int at[2] = {pattern, n + 1 - SPAN};
            write(at, sizeof at, 1), write(&startWorld, sizeof(World), 1), write(&startFrame, sizeof(Frame), 1),
                write(&stock, sizeof(World), 1), write(&want, sizeof(Frame), 1);
        }
        entries = b2Max(entries, f.mapCount), records = b2Max(records, f.records), mask = b2Max(mask, f.mapMask),
        snaps = g->hammer_snaps;
        for (const Script &s : f.script) {
            keys = b2Max(keys, s.keys), points = b2Max(points, first_point(s, s.keys));
        }
    }
    std::printf("sizes %zu %zu; pattern %d: %d frames, %d differ; peaks: %d entries, %u buckets, %d records, %d keys, "
                "%d points; %d hammer returns\n",
                sizeof(World), sizeof(Frame), pattern, frames, bad, entries, (mask >> 4) + 1, records, keys, points,
                snaps);
    std::printf("  %d rays, %d hit terrain, %d differ from Box2D's\n", rays, hits, wrongRays);
    if (pattern > 7) {
        std::printf("  zone: %d enters, %d low exits, %d wins, %d teleports\n", zero, low, wins, jumps);
    }
    return static_cast<int>(bad != 0 || wrongRays != 0 || ((out != nullptr) && (std::fclose(out) != 0)));
}

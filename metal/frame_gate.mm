// the Metal env against the same source on the CPU with subnormals flushed; usage: <worlds> <calls> <frames.bin>...
// default: one frame a call; the engine keeps subnormals, so its count is only reported, and only at 80 calls
// HOLDS=1: holds of 0 to 6 frames, and now and then a restore from another captured start
// NUDGE=k changes the mouse k calls before the end, which must make worlds differ; STAGES=1 times each stage
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <Box2D/Dynamics/Contacts/b2Contact.h>
#include "captures.hpp"
#include "world_compare.hpp"
#include "frame_compare.hpp"
#include "metal_env.hpp"

struct Act {
    Mouse m;
    uint32 hold;
    int restore;
};

int main(int argc, char **argv) {
    if (argc < 4) {
        return 2;
    }
    const int n = std::atoi(argv[1]), calls = std::atoi(argv[2]);
    const bool holds = std::getenv("HOLDS");
    const int nudge = std::getenv("NUDGE") ? calls - 1 - std::atoi(std::getenv("NUDGE")) : -1;
    Captures c(argv + 3);
    Env env(c, n);
    const int R = int(c.at.size()), made = std::min(R, n);
    const auto act = [&](int t, int s) {
        Act a{mouse_at(c.at[size_t(t)].pattern, c.at[size_t(t)].first + s), 1, -1};
        if (holds) {
            const uint32 h = (uint32(t) * 0x9e3779b9u ^ uint32(s) * 0x85ebca6bu) * 0x2c1b3c6du;
            a.hold = (h >> 8) % 7, a.restore = (h >> 16) % 16 ? -1 : int((h >> 20) % uint32(R));
        }
        return a;
    };
    for (int t = 0; t < n; ++t) {
        env.worlds()[t] = c.in[size_t(t % R)], env.frames()[t] = c.frameIn[size_t(t % R)];
    }

    Captures host(argv + 3);
    host.lv.shapes = host.shapes.data(), host.lv.proxy = host.proxy.data(), host.lv.collide = host.collide.data(),
    host.lv.nodes = host.nodes.data();
    host.fl.collider = host.collider.data(), host.fl.info = host.info.data(), host.fl.craneX = host.crane.data();
    std::vector<View> views(size_t(made) * size_t(calls));
    View *vs = views.data();
    const std::vector<RoutePoint> *route = &env.route;
    std::vector<Observation> want(size_t(made) * size_t(calls));
    const Captures *h = &host;
    World *fw = host.in.data();
    Frame *ff = host.frameIn.data();
    Observation *ws = want.data();
    dispatch_apply(size_t(made), dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^(size_t t) {
      // the Mac's FPCR bit 24 flushes subnormal inputs and results
      const uint64_t old = __builtin_arm_rsr64("fpcr");
      __builtin_arm_wsr64("fpcr", old | 1ull << 24);
      for (int s = 0; s < calls; ++s) {
          const Act a = act(int(t), s);
          if (a.restore >= 0) {
              fw[t] = c.in[size_t(a.restore)], ff[t] = c.frameIn[size_t(a.restore)];
          }
          for (uint32 k = 0; k < a.hold; ++k) {
              step_frame<true>(h->lv, h->fl, fw[t], ff[t], a.m.x, a.m.y);
          }
          observe(h->fl, fw[t], ff[t], ws[t * size_t(calls) + size_t(s)]);
          view(h->lv, h->fl, route->data(), int(route->size()), fw[t], ff[t], vs[t * size_t(calls) + size_t(s)]);
      }
      __builtin_arm_wsr64("fpcr", old);
    });

    double frames = 0;
    int wrongViews = 0;
    for (int s = 0; s < calls; ++s) {
        for (int t = 0; t < n; ++t) {
            const Act a = act(t % R, s);
            if (a.restore >= 0) {
                env.worlds()[t] = c.in[size_t(a.restore)], env.frames()[t] = c.frameIn[size_t(a.restore)];
            }
            env.mouse()[t].Set(a.m.x + (s == nudge ? 7.0f : 0.0f), a.m.y), env.hold()[t] = a.hold, frames += a.hold;
        }
        env.step();
        for (int t = 0; t < n; ++t) {
            wrongViews +=
                std::memcmp(&env.seen()[t], &want[size_t(t % R) * size_t(calls) + size_t(s)], sizeof(Observation)) ||
                std::memcmp(&env.views()[t], &views[size_t(t % R) * size_t(calls) + size_t(s)], sizeof(View));
        }
    }
    int bad = 0, engine = 0;
    uint32 overflow = 0;
    for (int t = 0; t < n; ++t) {
        const size_t r = size_t(t % R);
        const World &w = env.worlds()[t];
        overflow |= env.overflow()[t];
        const std::vector<uint32> a = frame_words(env.frames()[t]), b = frame_words(ff[r]);
        engine += compare_worlds(w, c.want[r], false) || a != frame_words(c.frameWant[r]);
        const int parts = compare_worlds(w, fw[r], false);
        const bool same = a.size() == b.size() && same_words(a.data(), b.data(), a.size() * 4);
        if ((parts || !same) && ++bad <= 3) {
            std::printf("world %d, pattern %d from frame %d: %d parts differ, frame %s\n", t, c.at[r].pattern,
                        c.at[r].first, parts, same ? "same" : "differs"),
                compare_worlds(w, fw[r], true);
        }
    }
    std::printf("%d worlds from %d starts, %d calls: %d differ, %d of %ld observations differ, overflow %x; %.0f "
                "frames, %.2f ms a call, %.0f frames/s",
                n, R, calls, bad, wrongViews, long(n) * calls, overflow, frames, env.ms / calls, frames / env.ms * 1e3);
    if (!holds) {
        std::printf("; %d differ from the engine", engine);
    }
    std::puts("");
    for (const Env::Stage &x : env.stages) {
        if (env.timed) {
            std::printf("  %-14s %7.2f ms\n", x.name, x.ms / calls);
        }
    }
    return bad || wrongViews || overflow;
}

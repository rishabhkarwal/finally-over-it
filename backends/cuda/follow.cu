// beam search for the moves that take our climber along a run traced from a video, as near as the physics allows
// HUMAN and the other hand settings put a person's hand between the search and the mouse; tools/follow runs this
// usage: CLOCK=<frame> BREATH_AT=<time> follow_gpu <target.bin> <worlds> <actions.bin> <pot.bin> <frames.bin>
#define SURE // worlds where the game would read leftover memory are dropped
#include "clone.hpp"
#include "cuda_env.hpp"
#include "ppo_cuda.hpp"
#include "train.hpp"
#include "clock.hpp"
#include "climb.hpp"
#include "hand.hpp"
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <unordered_map>

static_assert(HOLD == 4, "the target has a row for every 4 steps");
constexpr int BRANCH = 8;       // copies of each kept world
constexpr float FORGET = 0.93f; // of the error so far, kept from one action to the next
constexpr float STRAY = 1.7f;   // metres off the target at which it goes back for another try
constexpr int TRIES = 12;       // at one place, before it may stray twice as far there
constexpr int SAVE_EVERY = 10;  // actions between the moments it can go back to
constexpr int SAVED = 512;      // worlds kept of each
constexpr int SLACK = 4;        // actions a world may run ahead of the target or behind it
constexpr float PLACE = 20.0f;  // of a metre off, squared
constexpr float SPEED = 0.1f;   // of a metre a second off, squared
constexpr float HAMMER = 8.0f;  // of a metre between the hammer's head and the traced one
constexpr float PULL = 0.063f;  // metres between the hammer and the cursor for a mouse delta of 1
// the way a run went, a row per action from the first move: the pot and its velocity, and the hammer's head from the pot
struct Target {
    float x, y, sure, vx, vy, headX, headY, headSure;
};

// what a world is besides its physics
struct Runner {
    View view;
    b2Vec2 last;
    float error;
    int shift;
    float hand[HAND];
};
struct Moment {
    size_t action;
    std::vector<int> world;
    std::vector<Start> start;
    std::vector<Runner> runner;
};

int main(int argc, char **argv) {
    if (argc < 6) {
        return std::puts(
                   "usage: CLOCK= BREATH_AT= follow_gpu <target.bin> <worlds> <actions.bin> <pot.bin> <frames.bin>"),
               2;
    }
    const Settings set = read_settings();
    if (set.clock < 0 || set.breath_at < 0) {
        throw std::runtime_error("the moves only repeat on one clock: set CLOCK and BREATH_AT");
    }
    const int n = std::atoi(argv[2]);
    const size_t many = size_t(n);
    std::vector<Target> target;
    std::ifstream file(argv[1], std::ios::binary);
    for (Target row{}; file.read(reinterpret_cast<char *>(&row), sizeof row);) {
        target.push_back(row);
    }
    if (target.empty()) {
        throw std::runtime_error("no target");
    }
    const HumanHand human = human_hand(set);
    Captures c(argv + 5);
    if (c.at[0].first != 0) {
        throw std::runtime_error("the first capture is not the level start");
    }
    start_at(c, set.clock, set.breath_at);
    Env env(c, n);
    std::mt19937 rng(set.seed < 0 ? std::random_device{}() : unsigned(set.seed));
    const Start first{c.in[0], c.frameIn[0], {}};
    std::vector<std::pair<int, const Start *>> all;
    for (int t = 0; t < n; ++t) {
        all.push_back({t, &first});
    }
    env.restore(all), env.step(0);
    std::vector<Runner> run(many);
    for (size_t t = 0; t < many; ++t) {
        run[t] = {env.views()[t], b2Vec2(0.0f, 0.0f), 0.0f, 0, {}};
    }
    std::vector<b2Vec2> played;
    std::vector<Moment> moments;
    size_t trouble = 0;
    int tries = 0;
    std::vector<char> out(many, 0);
    std::vector<int> parents, parent(many), order;
    std::normal_distribution<float> normal;
    std::uniform_real_distribution<float> uniform;
    // the pot's mesh hangs below its body's origin
    const auto mesh = [](const View &v) {
        const float *pot = &v.v[2 + 7];
        return b2Vec2(v.v[0] + 0.03f * pot[2] + 0.25f * pot[3], v.v[1] + 0.03f * pot[3] - 0.25f * pot[2]);
    };
    const auto place = [&](size_t action, int shift) {
        return size_t(std::clamp(long(action) + shift, 0L, long(target.size()) - 1));
    };
    int winner = -1;
    size_t actions = 0;
    while (actions < target.size() && winner < 0) {
        std::unordered_map<uint64_t, int> cell;
        for (int t = 0; t < n; ++t) {
            if (out[size_t(t)]) {
                continue;
            }
            const float *v = run[size_t(t)].view.v;
            const auto part = [](float q, float size) { return uint64_t(int(std::floor(q / size)) & 1023); };
            const uint64_t key = part(v[0], 0.1f) | part(v[1], 0.1f) << 10 | part(v[2 + 7 + 4], 1.0f) << 20 |
                                 part(v[2 + 7 + 5], 1.0f) << 30 | part(v[TIP_AT], 0.25f) << 40 |
                                 part(v[TIP_AT + 1], 0.25f) << 50 | uint64_t(run[size_t(t)].shift + SLACK) << 60;
            const auto [it, fresh] = cell.try_emplace(key, t);
            if (!fresh && run[size_t(t)].error < run[size_t(it->second)].error) {
                it->second = t;
            }
        }
        order.clear();
        for (const auto &[key, t] : cell) {
            order.push_back(t);
        }
        std::sort(order.begin(), order.end(),
                  [&](int p, int q) { return run[size_t(p)].error < run[size_t(q)].error; });
        float astray = b2_maxFloat;
        if (!order.empty()) {
            const Runner &lead = run[size_t(order[0])];
            const Target &was = target[place(actions ? actions - 1 : 0, lead.shift)];
            const b2Vec2 at = mesh(lead.view);
            astray = b2Vec2(at.x - was.x, at.y - was.y).Length();
            if (actions % 60 == 0) {
                std::printf("%5.2f s: %zu cells, error %.2f, pot %.2f %.2f, %.2f m off, shift %d, speed %.1f %.1f for "
                            "%.1f %.1f, head %.2f %.2f for %.2f %.2f\n",
                            double(actions) / 30.0, cell.size(), double(lead.error), double(at.x), double(at.y),
                            double(astray), lead.shift, double(lead.view.v[2 + 7 + 4]), double(lead.view.v[2 + 7 + 5]),
                            double(was.vx), double(was.vy), double(lead.view.v[0] + lead.view.v[TIP_AT] - at.x),
                            double(lead.view.v[1] + lead.view.v[TIP_AT + 1] - at.y), double(was.headX),
                            double(was.headY)),
                    std::fflush(stdout);
            }
        }
        if (actions > trouble + 30) {
            tries = 0;
        }
        if (astray > (tries > TRIES ? 2.0f * STRAY : STRAY)) {
            trouble = tries ? std::max(trouble, actions) : actions;
            if (++tries > 2 * TRIES) {
                std::printf("lost for good at %.2f s\n", double(actions) / 30.0);
                break;
            }
            // each try starts a little earlier, and trusts the traced hammer more or less
            const size_t back = size_t(10 + 5 * (tries - 1) % 60);
            while (moments.size() > 1 && moments.back().action + back > trouble) {
                moments.pop_back();
            }
            const Moment &m = moments.back();
            std::printf("%5.2f s: %.2f m off, try %d from %.2f s\n", double(actions) / 30.0, double(astray), tries,
                        double(m.action) / 30.0),
                std::fflush(stdout);
            actions = m.action;
            parents.resize(actions * many), played.resize(actions * many);
            all.clear();
            for (int t = 0; t < n; ++t) {
                const size_t k = size_t(t) % m.start.size();
                all.push_back({t, &m.start[k]}), parent[size_t(t)] = m.world[k], run[size_t(t)] = m.runner[k];
            }
            env.restore(all);
        } else {
            order.resize(std::min(order.size(), many / BRANCH));
            if (actions % SAVE_EVERY == 0 && (moments.empty() || moments.back().action < actions)) {
                Moment &m = moments.emplace_back();
                m.action = actions, m.world = order;
                std::shuffle(m.world.begin() + 1, m.world.end(), rng);
                m.world.resize(std::min(m.world.size(), size_t(SAVED)));
                m.start.resize(m.world.size());
                std::vector<std::pair<int, Start *>> list;
                for (size_t k = 0; k < m.world.size(); ++k) {
                    list.push_back({m.world[k], &m.start[k]}), m.runner.push_back(run[size_t(m.world[k])]);
                }
                std::sort(list.begin(), list.end());
                env.save(list);
            }
            std::vector<char> kept(many, 0);
            for (const int t : order) {
                kept[size_t(t)] = 1, parent[size_t(t)] = t;
            }
            size_t turn = 0;
            for (size_t t = 0; t < many; ++t) {
                if (!kept[t]) {
                    parent[t] = order[turn++ % order.size()];
                }
            }
            clone_all(env, parent);
            for (size_t t = 0; t < many; ++t) {
                run[t] = run[size_t(parent[t])];
            }
        }
        parents.insert(parents.end(), parent.begin(), parent.end());
        const float trust = tries ? std::exp2(2.0f * std::sin(float(tries) * 2.4f)) : 1.0f;
        for (size_t t = 0; t < many; ++t) {
            Runner &me = run[t];
            if (uniform(rng) < 0.03f) {
                me.shift = std::clamp(me.shift + (uniform(rng) < 0.5f ? 1 : -1), -SLACK, SLACK);
            }
            // pull the hammer to where it should be, go on with the last move, or try anything
            const float kind = uniform(rng), size = 24.0f * uniform(rng) * uniform(rng);
            const float gain = 3.0f * uniform(rng) / PULL;
            const float *v = me.view.v;
            const b2Vec2 at = mesh(me.view);
            const Target &soon = target[place(actions + size_t(4.0f * uniform(rng)), me.shift)];
            const b2Vec2 head(v[0] + v[TIP_AT] - at.x, v[1] + v[TIP_AT + 1] - at.y);
            b2Vec2 move = me.last;
            if (kind < 0.4f) {
                move.Set(gain * (soon.headX - head.x), gain * (soon.headY - head.y));
            } else if (kind > 0.85f) {
                move.Set(96.0f * (uniform(rng) - 0.5f), 96.0f * (uniform(rng) - 0.5f));
            }
            move.Set(std::clamp(move.x + size * normal(rng), -48.0f, 48.0f),
                     std::clamp(move.y + size * normal(rng), -48.0f, 48.0f));
            me.last = move, env.mouse()[t] = human.move(me.hand, move, HOLD);
        }
        played.insert(played.end(), env.mouse(), env.mouse() + n);
        env.step(HOLD);
        float least = b2_maxFloat;
        for (int t = 0; t < n; ++t) {
            Runner &me = run[size_t(t)];
            const View &v = me.view = env.views()[t];
            const Target &to = target[place(actions, me.shift)];
            const b2Vec2 at = mesh(v);
            const float x = at.x - to.x, y = at.y - to.y, vx = v.v[2 + 7 + 4] - to.vx, vy = v.v[2 + 7 + 5] - to.vy,
                        hx = v.v[0] + v.v[TIP_AT] - at.x - to.headX, hy = v.v[1] + v.v[TIP_AT + 1] - at.y - to.headY;
            // the traced hammer is wrong in places, so its error grows with distance and not its square
            me.error = FORGET * me.error + to.sure * ((x * x + y * y) * PLACE + SPEED * (vx * vx + vy * vy)) +
                       to.headSure * HAMMER * trust * (std::sqrt(hx * hx + hy * hy + 0.01f) - 0.1f) +
                       0.05f * float(me.shift * me.shift);
            out[size_t(t)] = env.overflow()[t] || !std::isfinite(v.progress) || !std::isfinite(me.error);
            if (!out[size_t(t)] && v.offRoute < 0 && me.error < least) {
                least = me.error, winner = t;
            }
        }
        ++actions;
    }
    std::printf("furthest %.2f s\n", double(actions) / 30.0);
    if (winner < 0) {
        std::puts("the climb was not won; writing the nearest"), winner = 0;
        for (int t = 0; t < n; ++t) {
            if (!out[size_t(t)] && run[size_t(t)].error < run[size_t(winner)].error) {
                winner = t;
            }
        }
    }
    std::vector<b2Vec2> moves(actions);
    for (size_t s = actions, t = size_t(winner); s-- > 0;) {
        moves[s] = played[s * many + t], t = size_t(parents[s * many + t]);
    }
    const int passed = write_climb(c, moves, run[size_t(winner)].view, argv[3], argv[4]);
    std::printf("%.2f s, pot past y 467 after %.2f s; repeated bit for bit\n", double(actions) / 30.0, passed / 30.0);
}

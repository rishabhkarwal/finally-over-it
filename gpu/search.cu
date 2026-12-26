// beam search for a fast climb: every few actions the best and the most different worlds branch over the rest
// usage: CLOCK=<frame> BREATH_AT=<time> search_gpu <ppo.bin> <worlds> <actions.bin> <pot.bin> <frames.bin>...
// all worlds share one clock, so the first to win is the fastest found; the climb is then replayed as a check
#define SURE // worlds where the game would read leftover memory are dropped
#include "cuda_env.hpp"
#include "ppo_cuda.hpp"
#include "train.hpp"
#include "clock.hpp"
#include <algorithm>
#include <unordered_map>

constexpr int WINDOW = 3, BRANCH = 8; // actions between two choices, copies of each kept world
constexpr float BEHIND = 60.0f;       // progress behind the leader at which being different no longer counts

__global__ void clone(Pipeline from, Pipeline to, const int2 *pair, int count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(count) * BOTH) {
        return;
    }
    const int2 at = pair[i / BOTH];
    const size_t q = i % BOTH;
    if (q < WORLD_WORDS) {
        to.world[q * to.n + at.y] = from.world[q * from.n + at.x];
    } else {
        to.frame[(q - WORLD_WORDS) * to.n + at.y] = from.frame[(q - WORLD_WORDS) * from.n + at.x];
    }
}
// a kept world is never written to, so the copies cannot overtake each other
void clone_all(Env &env, const std::vector<int> &parent) {
    static int2 *there = nullptr;
    if (!there) {
        CK(cudaMalloc(&there, size_t(env.n) * sizeof(int2)));
    }
    std::vector<std::vector<int2>> pairs(size_t(env.parts() * env.parts()));
    for (int t = 0; t < env.n; ++t) {
        if (const int p = parent[size_t(t)]; p != t) {
            pairs[size_t(p / env.each * env.parts() + t / env.each)].push_back({p % env.each, t % env.each});
        }
    }
    for (size_t k = 0; k < pairs.size(); ++k) {
        if (pairs[k].empty()) {
            continue;
        }
        const Pipeline &a = env.part[k / size_t(env.parts())], &b = env.part[k % size_t(env.parts())];
        CK(cudaMemcpy(there, pairs[k].data(), pairs[k].size() * sizeof(int2), cudaMemcpyHostToDevice));
        clone<<<int((pairs[k].size() * BOTH + 255) / 256), 256, 0, b.line>>>(a, b, there, int(pairs[k].size()));
        CK(cudaGetLastError());
        CK(cudaStreamSynchronize(b.line));
    }
}
void play_all(Env &env, const std::vector<std::pair<int, const Start *>> &start) {
    env.restore(start), env.step(0);
}

int main(int argc, char **argv) {
    if (argc < 6 || !std::getenv("CLOCK") || !std::getenv("BREATH_AT")) {
        return std::puts(
                   "usage: CLOCK= BREATH_AT= search_gpu <ppo.bin> <worlds> <actions.bin> <pot.bin> <frames.bin>..."),
               2;
    }
    const int n = std::atoi(argv[2]);
    const size_t many = size_t(n);
    Captures c(argv + 5);
    if (c.at[0].first != 0) {
        throw std::runtime_error("the first capture is not the level start");
    }
    start_at(c, std::atoi(std::getenv("CLOCK")), float(std::atof(std::getenv("BREATH_AT"))));
    Env env(c, n);
    std::mt19937 rng(std::random_device{}());
    PpoCuda ppo({.inputs = VIEW, .actions = 2}, rng());
    ppo.load(argv[1]);
    const Start first{c.in[0], c.frameIn[0], {}};
    std::vector<std::pair<int, const Start *>> all;
    for (int t = 0; t < n; ++t) {
        all.push_back({t, &first});
    }
    play_all(env, all);
    std::vector<View> now(env.views(), env.views() + n);
    std::vector<float> raw(many * VIEW), x(raw.size()), a(many * 2), logp(many), value(many), score(many);
    std::vector<b2Vec2> push(many), played;
    std::vector<char> held(many, 0), out(many, 0);
    std::vector<int> parents, parent(many); // of every world after every choice
    std::normal_distribution<float> normal;
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    int winner = -1, actions = 0;
    for (; actions < EPISODE && winner < 0; ++actions) {
        for (int t = 0; t < n; ++t) {
            std::memcpy(&raw[size_t(t) * VIEW], now[size_t(t)].v, VIEW * sizeof(float));
        }
        ppo.normalise(raw.data(), n, x.data()), ppo.act(x.data(), n, a.data(), logp.data(), value.data());
        if (actions % WINDOW == 0) {
            float lead = 0.0f;
            for (size_t t = 0; t < many; ++t) {
                score[t] = 0.1f * now[t].progress + value[t];
                if (!std::isfinite(score[t])) {
                    out[t] = 1;
                }
                if (!out[t]) {
                    lead = std::max(lead, now[t].progress);
                }
            }
            // the best world of every cell of place, speed and hammer angle
            std::unordered_map<uint64_t, int> cell;
            for (int t = 0; t < n; ++t) {
                if (out[size_t(t)]) {
                    continue;
                }
                const float *v = now[size_t(t)].v;
                const auto part = [](float q, float size) { return uint64_t(int(std::floor(q / size)) & 1023); };
                const uint64_t key = part(v[0], 1.0f) | part(v[1], 1.0f) << 10 | part(v[2 + 7 + 4], 4.0f) << 20 |
                                     part(v[2 + 7 + 5], 4.0f) << 30 |
                                     part(std::atan2(v[2 + 7 * 6 + 1], v[2 + 7 * 6]), 0.8f) << 40;
                const auto [it, fresh] = cell.try_emplace(key, t);
                if (!fresh && score[size_t(t)] > score[size_t(it->second)]) {
                    it->second = t;
                }
            }
            std::vector<int> best;
            for (const auto &[key, t] : cell) {
                best.push_back(t);
            }
            if (best.empty()) {
                return std::puts("every world broke"), 1;
            }
            std::sort(best.begin(), best.end(), [&](int p, int q) { return score[size_t(p)] > score[size_t(q)]; });
            const size_t room = many / BRANCH;
            std::vector<int> keep(best.begin(), best.begin() + std::ptrdiff_t(std::min(best.size(), room * 5 / 8)));
            // the other places go round the level's 4 m squares, best first, so a line the net rates low can live on
            std::unordered_map<int, int> met;
            std::vector<std::pair<int, int>> turn;
            for (size_t k = keep.size(); k < best.size(); ++k) {
                const View &v = now[size_t(best[k])];
                if (v.progress > lead - BEHIND) {
                    turn.push_back({met[int(std::floor(v.v[0] / 4)) * 4096 + int(std::floor(v.v[1] / 4))]++, best[k]});
                }
            }
            std::stable_sort(turn.begin(), turn.end(), [](const auto &p, const auto &q) { return p.first < q.first; });
            for (size_t k = 0; k < turn.size() && keep.size() < room; ++k) {
                keep.push_back(turn[k].second);
            }
            std::vector<char> kept(many, 0);
            for (const int t : keep) {
                kept[size_t(t)] = 1, parent[size_t(t)] = t;
            }
            size_t turnOf = 0;
            for (int t = 0; t < n; ++t) {
                if (!kept[size_t(t)]) {
                    parent[size_t(t)] = keep[turnOf++ % keep.size()];
                }
            }
            clone_all(env, parent);
            parents.insert(parents.end(), parent.begin(), parent.end());
            for (size_t t = 0; t < many; ++t) {
                const size_t p = size_t(parent[t]);
                if (p != t) {
                    now[t] = now[p], a[2 * t] = a[2 * p], a[2 * t + 1] = a[2 * p + 1];
                }
                out[t] = 0;
                // half the worlds act as the net does, a third are pushed off it and the rest hold one random move
                const float kind = 0.5f * (uniform(rng) + 1.0f);
                held[t] = kind > 0.84f;
                const float size = kind < 0.5f ? 0.0f : kind < 0.67f ? 0.3f : 1.0f;
                push[t] = held[t] ? b2Vec2(3.0f * uniform(rng), 3.0f * uniform(rng))
                                  : b2Vec2(size * normal(rng), size * normal(rng));
            }
            if (actions % 150 == 0) {
                std::printf("%5.1f s: %zu cells, leader at %.1f, pot %.0f %.0f\n", actions * HOLD / 120.0, cell.size(),
                            double(lead), double(now[size_t(best[0])].v[0]), double(now[size_t(best[0])].v[1])),
                    std::fflush(stdout);
            }
        }
        for (size_t t = 0; t < many; ++t) {
            // children of one parent share its sampled move, so each adds its own noise
            const b2Vec2 net(held[t] ? 0.0f : a[2 * t] + 0.15f * normal(rng),
                             held[t] ? 0.0f : a[2 * t + 1] + 0.15f * normal(rng));
            env.mouse()[t].Set(std::clamp(net.x + push[t].x, -4.0f, 4.0f) * MOUSE,
                               std::clamp(net.y + push[t].y, -4.0f, 4.0f) * MOUSE);
        }
        played.insert(played.end(), env.mouse(), env.mouse() + n);
        env.step(HOLD);
        now.assign(env.views(), env.views() + n);
        for (int t = 0; t < n; ++t) {
            const View &v = now[size_t(t)];
            out[size_t(t)] |=
                env.overflow()[t] || !std::isfinite(v.progress) || (v.offRoute > 40.0f && v.v[1] < ZONE_Y);
            if (winner < 0 && !out[size_t(t)] && v.offRoute < 0) {
                winner = t;
            }
        }
    }
    if (winner < 0) {
        return std::puts("no world won"), 1;
    }
    std::vector<b2Vec2> moves(static_cast<size_t>(actions));
    for (int s = actions - 1, t = winner; s >= 0; --s) {
        moves[size_t(s)] = played[size_t(s) * many + size_t(t)];
        if (s % WINDOW == 0) {
            t = parents[size_t(s / WINDOW) * many + size_t(t)];
        }
    }
    // again from the start in a small batch, with nothing copied
    Env check(c, 64);
    all.resize(64), play_all(check, all);
    std::FILE *file = std::fopen(argv[3], "wb"), *path = std::fopen(argv[4], "wb");
    if (!file || !path) {
        throw std::runtime_error("cannot write the climb");
    }
    int passed = 0;
    for (int s = 0; s < actions; ++s) {
        for (int t = 0; t < 64; ++t) {
            check.mouse()[t] = moves[size_t(s)];
        }
        check.step(HOLD);
        const View &v = check.views()[0];
        if (!passed && v.v[1] > 467.0f) {
            passed = s + 1;
        }
        for (int k = 0; k < HOLD; ++k) {
            std::fwrite(&moves[size_t(s)], sizeof(b2Vec2), 1, file);
        }
        std::fwrite(v.v, sizeof(b2Vec2), 1, path);
    }
    if (std::fclose(file) || std::fclose(path)) {
        throw std::runtime_error("cannot write the climb");
    }
    const View &end = check.views()[0], &found = now[size_t(winner)];
    if (std::memcmp(&end, &found, sizeof end) != 0) {
        return std::puts("the climb does not repeat"), 1;
    }
    std::printf("won after %.2f s, pot past y 467 after %.2f s; repeated bit for bit\n", actions * HOLD / 120.0,
                passed * HOLD / 120.0);
}

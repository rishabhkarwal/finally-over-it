// where tries begin: the level start, states along known climbs, or states the net itself reached
// include after the backend's Env and the constants of train.hpp
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "captures.hpp"
#include "hand.hpp"
#include "paths.hpp"
#include "settings.hpp"

struct Kept {
    Start start;
    float left = 0; // human seconds to the top, which the place alone cannot tell where a path passes itself
};

struct Archive {
    std::vector<std::vector<Kept>> bin{BINS_KEPT};
    int filled() const {
        return int(std::count_if(bin.begin(), bin.end(), [](const auto &b) { return !b.empty(); }));
    }
    void save(const std::string &path) const {
        std::FILE *f = std::fopen((path + ".part").c_str(), "wb");
        bool ok = f != nullptr;
        for (int k = 0; ok && k < BINS_KEPT; ++k) {
            for (const Kept &s : bin[size_t(k)]) {
                ok = ok && std::fwrite(&k, 4, 1, f) == 1 && std::fwrite(&s, sizeof s, 1, f) == 1;
            }
        }
        if (f == nullptr || std::fclose(f) != 0 || !ok || std::rename((path + ".part").c_str(), path.c_str()) != 0) {
            throw std::runtime_error("cannot write " + path);
        }
    }
    // a start whose clock reads `latest` or more is left out
    void load(const std::string &path, int latest, float lost) {
        if (std::filesystem::file_size(path) % (4 + sizeof(Kept)) != 0) {
            throw std::runtime_error(path + " is damaged or of an older trainer; the net can go on without it");
        }
        std::FILE *f = std::fopen(path.c_str(), "rb");
        if (f == nullptr) {
            throw std::runtime_error("cannot open " + path);
        }
        const auto s = std::make_unique<Kept>();
        for (int k; std::fread(&k, 4, 1, f) == 1;) {
            if (k < 0 || k >= BINS_KEPT || std::fread(s.get(), sizeof *s, 1, f) != 1) {
                throw std::runtime_error(path + " is damaged");
            }
            const View &v = s->start.v;
            if (s->start.f.frame < latest && (v.offRoute < lost || v.v[1] > ZONE_Y) &&
                bin[size_t(k)].size() < PER_BIN) {
                bin[size_t(k)].push_back(*s);
            }
        }
        std::fclose(f);
    }
};

struct Climb {
    std::vector<float> reached;      // the action at which it first reached each metre of the route
    std::vector<float> seen, action; // what it saw before each action, and the action
    std::vector<b2Vec2> moves;       // the mouse of each action
    std::vector<Kept> states;        // after each action, without the win
};

inline std::vector<b2Vec2> read_moves(const std::string &path) {
    std::FILE *f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        throw std::runtime_error("cannot open " + path);
    }
    std::vector<b2Vec2> moves;
    for (b2Vec2 frame[HOLD]; std::fread(frame, sizeof frame, 1, f) == 1;) {
        for (const b2Vec2 &m : frame) {
            if (m.x != frame[0].x || m.y != frame[0].y) {
                std::fclose(f);
                throw std::runtime_error(path + " changes its move within an action of " + std::to_string(HOLD) +
                                         " steps: build with a smaller HOLD_FRAMES");
            }
        }
        moves.push_back(frame[0]);
    }
    std::fclose(f);
    if (moves.empty()) {
        throw std::runtime_error(path + " is empty");
    }
    return moves;
}

// a hand that has just made moves[s] and has the next ones on their way
inline void hand_at(float *state, const HumanHand &hand, const std::vector<b2Vec2> &moves, size_t s) {
    const auto put = [&](int at, b2Vec2 v) { state[size_t(at) * 2] = v.x, state[size_t(at) * 2 + 1] = v.y; };
    const auto kept = [&](size_t k) {
        return k < moves.size() ? (1.0f / HAND_SPEED) * at_most(moves[k], hand.ease * hand.top) : b2Vec2(0.0f, 0.0f);
    };
    for (int k = 0; k < hand.delay; ++k) {
        put(k, kept(s + 1 + size_t(k)));
    }
    if (hand.delay >= 0) {
        put(HAND_DELAY, kept(s)), put(HAND_DELAY + 1, s > 0 ? kept(s) - kept(s - 1) : kept(s));
    }
}

// play a climb's moves and keep its states
inline Climb follow(const Captures &c, const Start &first, const std::string &path, const HumanHand &hand,
                    const Paths *map, bool must_win = true) {
    Env env(c, 64);
    std::vector<std::pair<int, const Start *>> all;
    all.reserve(size_t(env.n));
    for (int t = 0; t < env.n; ++t) {
        all.push_back({t, &first});
    }
    env.restore(all), env.step(0);
    Climb climb;
    climb.moves = read_moves(path);
    bool won = false;
    float best = 0.0f, left = map != nullptr ? map->whole : 0.0f;
    for (size_t s = 0; !won && s < climb.moves.size(); ++s) {
        const View &v = env.views()[0];
        const b2Vec2 move = climb.moves[s];
        climb.seen.insert(climb.seen.end(), v.v, v.v + VIEW);
        climb.action.insert(climb.action.end(), {move.x / MOUSE, move.y / MOUSE});
        // a start from this climb goes on with the moves that were on their way
        hand_at(env.hands(), hand, climb.moves, s);
        std::fill_n(env.mouse(), env.n, move), env.step(HOLD);
        won = v.offRoute < 0.0f, best = std::max(best, v.progress);
        while (float(climb.reached.size()) <= best) {
            climb.reached.push_back(float(s + 1));
        }
        if (map != nullptr) {
            left = map->at(v.v[0], v.v[1], v.v[SPEED_AT], v.v[SPEED_AT + 1], left).left;
        }
        if (!won) {
            env.save({{0, &climb.states.emplace_back(Kept{{}, left}).start}});
        }
    }
    if (must_win && !won) {
        throw std::runtime_error(path + " does not win");
    }
    return climb;
}

struct Starts {
    static constexpr int EACH = 64;        // varied starts asked for in a bin
    static constexpr float SHORTEST = 0.1, // s of run-up
        SMOOTH = 0.1f; // s an error lasts, as a hand's does; one that changes each action averages out
    const Settings &set;
    const bool along;         // practise the parts of a known climb, not only what the net reached
    const float whole_climbs; // share of the worlds that climb from the level start
    Archive own, known;       // reached by the net, and by the known climbs
    std::vector<Climb> climbs;
    std::vector<float> pace; // actions CLIMB took to reach each metre of the route
    std::vector<float> rate, behind, weights;
    float total = 0, drill[2] = {0, INFINITY};

    explicit Starts(const Settings &set)
        : set(set), along(!set.starts.empty()), whole_climbs(set.whole >= 0 ? set.whole
                                                             : along        ? 1.0f / 3
                                                                            : 0.25f),
          rate(BINS_KEPT, 0.5f), behind(BINS_KEPT, 0.0f), weights(BINS_KEPT, 0.0f) {
        // saves hold pointers into these bins, so one must never move
        for (auto &b : own.bin) {
            b.reserve(PER_BIN);
        }
        if (std::istringstream times(set.drill); !set.drill.empty() && !(times >> drill[0] >> drill[1])) {
            throw std::runtime_error("DRILL needs two times");
        }
    }
    static int bin_of(const View &v) { return std::clamp(int(v.progress / BIN), 0, BINS_KEPT - 1); }

    // the exact states of a climb
    void add(Climb climb) {
        for (const Kept &s : climb.states) {
            if (auto &bin = known.bin[size_t(bin_of(s.start.v))]; bin.size() < PER_BIN) {
                bin.push_back(s);
            }
        }
        climbs.push_back(std::move(climb));
    }

    // put varied states in place of the exact ones: each plays up to RUN_UP seconds of its climb with an error in the
    // moves, and is dropped if it then lost the path or fell; returns the share kept
    // every world of `env` is overwritten; `more` times the errors of the settings
    float vary(Env &env, const Paths *map, std::mt19937_64 &rng, float more = 1) {
        struct Ask {
            const Climb *climb;
            size_t to;                 // the state it would reach without an error
            std::vector<b2Vec2> moves; // the one before the run-up, then those of it
            int back;                  // actions of run-up
        };
        std::vector<std::vector<std::pair<const Climb *, size_t>>> places(BINS_KEPT);
        for (const Climb &climb : climbs) {
            for (size_t s = 1; s < climb.states.size(); ++s) {
                places[size_t(bin_of(climb.states[s].start.v))].emplace_back(&climb, s);
            }
        }
        std::erase_if(places, [](const auto &p) { return p.empty(); });
        const HumanHand hand = human_hand(set);
        const float second = float(HOLD) / 120, stay = std::exp(-second / SMOOTH);
        const int longest = std::max(1, int(set.run_up / second)), shortest = std::min(longest, int(SHORTEST / second));
        const size_t asked = places.size() * EACH, rounds = (asked + size_t(env.n) - 1) / size_t(env.n);
        std::uniform_real_distribution<float> uniform;
        std::normal_distribution<float> normal;
        Archive varied;
        size_t kept = 0;
        for (size_t round = 0; round < rounds; ++round) {
            std::vector<Ask> asks;
            std::vector<std::pair<int, const Start *>> from;
            for (int t = 0; t < env.n; ++t) {
                const auto &bin = places[(round * size_t(env.n) + size_t(t)) % places.size()];
                const auto [climb, to] = bin[rng() % bin.size()];
                const int back = std::min(int(to), shortest + int(rng() % size_t(longest - shortest + 1)));
                const float kind = uniform(rng), size = more * (kind < set.exact                     ? 0.0f
                                                                : kind < set.exact + set.large_share ? set.large_error
                                                                                                     : set.small_error);
                Ask ask{climb, to, {climb->moves[to - size_t(back)]}, back};
                b2Vec2 error(size * normal(rng), size * normal(rng));
                // the moves after the run-up are on their way too, if the hand is late
                for (size_t s = to + 1 - size_t(back); s < to + 1 + HAND_DELAY && s < climb->moves.size(); ++s) {
                    const b2Vec2 m = climb->moves[s];
                    // adding nothing would still turn -0 into 0
                    const float most = hand.delay < 0 ? 4 * MOUSE : hand.ease * hand.top;
                    ask.moves.push_back(size == 0 ? m : at_most(m + error, std::max(most, std::hypot(m.x, m.y))));
                    const float fresh = size * std::sqrt(1 - stay * stay);
                    error = stay * error + b2Vec2(fresh * normal(rng), fresh * normal(rng));
                }
                from.push_back({t, &climb->states[to - size_t(back)].start}), asks.push_back(std::move(ask));
            }
            env.restore(from);
            std::vector<Kept> ends(size_t(env.n));
            for (int s = 0; s < longest; ++s) {
                std::vector<std::pair<int, Start *>> done;
                for (int t = 0; t < env.n; ++t) {
                    const Ask &ask = asks[size_t(t)];
                    env.mouse()[t] = s < ask.back ? ask.moves[size_t(s) + 1] : b2Vec2(0.0f, 0.0f);
                    hand_at(env.hands() + size_t(t) * HAND, hand, ask.moves, size_t(s) + 1);
                }
                env.step(HOLD);
                for (int t = 0; t < env.n; ++t) {
                    if (s + 1 == asks[size_t(t)].back && env.overflow()[t] == 0) {
                        done.push_back({t, &ends[size_t(t)].start}), ends[size_t(t)].left = -1;
                    }
                }
                if (!done.empty()) {
                    env.save(done);
                }
            }
            for (int t = 0; t < env.n; ++t) {
                Kept &end = ends[size_t(t)];
                const Kept &meant = asks[size_t(t)].climb->states[asks[size_t(t)].to];
                if (end.left < 0 && on_course(end, meant, map)) {
                    varied.bin[size_t(bin_of(end.start.v))].push_back(end), ++kept;
                }
            }
        }
        for (int b = 0; b < BINS_KEPT; ++b) {
            if (!varied.bin[size_t(b)].empty()) {
                known.bin[size_t(b)] = std::move(varied.bin[size_t(b)]);
            }
        }
        return float(kept) / float(rounds * size_t(env.n));
    }

    float pace_at(float s) const {
        const float at = std::clamp(s, 0.0f, float(pace.size() - 1));
        const size_t k = std::min(size_t(at), pace.size() - 2);
        return pace[k] + (pace[k + 1] - pace[k]) * (at - float(k));
    }

    // how much practice each bin gets
    void weigh() {
        total = 0;
        for (int b = 0; b < BINS_KEPT; ++b) {
            const size_t i = size_t(b);
            const float p = rate[i];
            if (along) {
                const auto from = known.bin.begin() + ptrdiff_t(b / STRETCH) * STRETCH;
                const auto open = std::count_if(from, std::min(from + STRETCH, known.bin.end()),
                                                [](const auto &starts) { return !starts.empty(); });
                weights[i] = known.bin[i].empty() ? 0.0f : (set.seek != 0 ? p * (1 - p) + 0.05f : 1.0f) / float(open);
            } else {
                const float at = pace.empty() ? 0.0f : pace_at(float(b) * BIN) * HOLD / 120.0f;
                const bool open = at >= drill[0] && at <= drill[1] && !(own.bin[i].empty() && known.bin[i].empty());
                weights[i] = open ? p * (1 - p) + 0.03f + 0.02f * std::clamp(behind[i], 0.0f, 20.0f) : 0.0f;
            }
            total += weights[i];
        }
    }
    // how often practice succeeds in each stretch of route, for a table; nothing where there is none
    std::string success() const {
        std::string row;
        for (int b = 0; b < BINS_KEPT; b += STRETCH) {
            float sum = 0;
            int open = 0;
            for (int k = b; k < std::min(b + STRETCH, BINS_KEPT); ++k) {
                if (weights[size_t(k)] > 0) {
                    sum += rate[size_t(k)], ++open;
                }
            }
            char text[16] = ",";
            if (open > 0) {
                std::snprintf(text, sizeof text, ",%.3f", double(sum / float(open)));
            }
            row += text;
        }
        return row;
    }
    // the bin and state for a draw from 0 to 1; no state means the level start
    std::pair<int, const Kept *> pick(float place, std::mt19937_64 &rng) const {
        std::pair<int, const Kept *> picked{-1, nullptr};
        if (total <= 0 || place < whole_climbs) {
            return picked;
        }
        float draw = (place - whole_climbs) / (1 - whole_climbs) * total;
        for (size_t b = 0; b < BINS_KEPT; ++b) {
            if (weights[b] == 0) {
                continue;
            }
            const auto &have =
                own.bin[b].empty() || (!known.bin[b].empty() && rng() % 2 == 1) ? known.bin[b] : own.bin[b];
            // what is left of the draw picks the start in its bin, so neighbours share that too
            picked = {int(b), &have[std::min(size_t(draw / weights[b] * float(have.size())), have.size() - 1)]};
            draw -= weights[b];
            if (draw < 0) {
                break;
            }
        }
        return picked;
    }
    // whether a state the net reached is near enough to a known climb to practise from; `off` is from the map's paths
    bool near_known(const View &v, const float *off) const {
        const auto &path = known.bin[size_t(bin_of(v))];
        return !along || (off != nullptr ? *off < set.near_path
                                         : std::any_of(
                                               path.begin(), path.end(),
                                               [&](const Kept &s) { return apart(s.start.v, v) < set.near_path; }));
    }

  private:
    static float apart(const View &a, const View &b) { return std::hypot(a.v[0] - b.v[0], a.v[1] - b.v[1]); }
    // still near where the climb was then, with a path in sight
    bool on_course(Kept &end, const Kept &meant, const Paths *map) const {
        const View &v = end.start.v;
        const Place at =
            map != nullptr ? map->at(v.v[0], v.v[1], v.v[SPEED_AT], v.v[SPEED_AT + 1], meant.left) : Place{};
        end.left = at.left;
        return v.offRoute >= 0.0f && apart(v, meant.start.v) < set.near_path && at.off < set.wide;
    }
};

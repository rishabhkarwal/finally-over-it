// PPO on whole GPU worlds, the same loop for Metal and CUDA; include the backend's Env first
// usage: <run dir> <minutes> <worlds> <frames.bin>...   resumes from the run dir, whichever backend wrote it
// settings: settings.hpp
// starts: the level start, or a state the agent itself reached, kept in an archive of route bins
#pragma once
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <numeric>
#include <sstream>
#include <thread>
#include <utility>
#include "captures.hpp"
#include "hand.hpp"
#include "settings.hpp"

#ifndef HOLD_FRAMES
#define HOLD_FRAMES 4
#endif
#ifndef MOUSE_SCALE
#define MOUSE_SCALE 12.0f
#endif
constexpr int HOLD = HOLD_FRAMES;     // game steps an action
constexpr int EPISODE = 12000 / HOLD; // actions before a cut-off from the level start; the game's tables end there
constexpr float
    MOUSE = MOUSE_SCALE, // mouse units an action of 1 moves a frame; actions are cut at 4
    ZONE_Y = 358.0f,
    BIN = 4.0f; // ZONE_Y: zero gravity starts here, where the wells may pull the player off the route and back
constexpr int BINS_KEPT = 256, PER_BIN = 32;
constexpr int SPEED_AT = 2 + 7 + 4; // the pot's speed in a view
constexpr int STRETCH = 5;          // bins, 20 m of route; with STARTS every stretch gets the same practice
#include "clock.hpp"
#include "reward.hpp"
#include "teach.hpp"

struct Archive {
    std::vector<std::vector<Start>> bin{BINS_KEPT};
    // saves hold pointers into the bins, so a bin must never move
    Archive() {
        for (auto &b : bin) {
            b.reserve(PER_BIN);
        }
    }
    int filled() const {
        int n = 0;
        for (const auto &b : bin) {
            n += !b.empty();
        }
        return n;
    }
    void save(const std::string &path) const {
        std::FILE *f = std::fopen((path + ".part").c_str(), "wb");
        bool ok = f;
        for (int k = 0; ok && k < BINS_KEPT; ++k) {
            for (const Start &s : bin[size_t(k)]) {
                ok = ok && std::fwrite(&k, 4, 1, f) == 1 && std::fwrite(&s, sizeof s, 1, f) == 1;
            }
        }
        if (!f || std::fclose(f) || !ok || std::rename((path + ".part").c_str(), path.c_str())) {
            throw std::runtime_error("cannot write " + path);
        }
    }
    // a start whose clock reads `latest` or more is left out
    void load(const std::string &path, int latest, float lost) {
        std::FILE *f = std::fopen(path.c_str(), "rb");
        if (!f) {
            throw std::runtime_error("cannot open " + path);
        }
        int k;
        while (std::fread(&k, 4, 1, f) == 1) {
            auto s = std::make_unique<Start>();
            if (k < 0 || k >= BINS_KEPT || std::fread(s.get(), sizeof *s, 1, f) != 1) {
                throw std::runtime_error(path + " is damaged");
            }
            if (s->f.frame < latest && (s->v.offRoute < lost || s->v.v[1] > ZONE_Y) &&
                bin[size_t(k)].size() < PER_BIN) {
                bin[size_t(k)].push_back(*s);
            }
        }
        std::fclose(f);
    }
};

// a learner that shares the env's memory reads the views there; the others get a packed copy
template <class Learner> struct Eyes {
    static constexpr bool SHARED_VIEWS = requires(Learner l, goi::Rollout r) { l.act_on(0, nullptr, 0, 0, 0, 0, r); };
    std::vector<float> raw, x, some;
    const float *pack(const Env &env, int n) {
        raw.resize(size_t(n) * VIEW);
        goi::in_blocks(n, [&](int from, int to, int) {
            for (int t = from; t < to; ++t) {
                std::memcpy(&raw[size_t(t) * VIEW], env.views()[t].v, VIEW * sizeof(float));
            }
        });
        return raw.data();
    }
    // worlds [from, from + n) of one part; a learner without act_on has one part, which is every world
    void act(Learner &ppo, const Env &env, int part, int step, int from, int n, goi::Rollout &r) {
        if constexpr (SHARED_VIEWS) {
            ppo.act_on(part, env.raw(), VIEW_STRIDE, step, from, n, r);
        } else {
            const size_t at = size_t(step) * size_t(r.envs);
            const float *seen = pack(env, r.envs);
            ppo.observe(seen, r.envs), ppo.normalise(seen, r.envs, &r.x[at * VIEW]);
            ppo.act(&r.x[at * VIEW], r.envs, &r.action[at * 2], &r.logp[at], &r.value[at]);
        }
    }
    // the values of the worlds in `who`, each written to its place in `value`
    void values_of(Learner &ppo, const Env &env, const std::vector<int> &who, std::vector<float> &value) {
        const int n = int(who.size());
        raw.resize(size_t(n) * VIEW), x.resize(size_t(n) * VIEW), some.resize(size_t(n));
        for (int k = 0; k < n; ++k) {
            std::memcpy(&raw[size_t(k) * VIEW], env.views()[who[size_t(k)]].v, VIEW * sizeof(float));
        }
        ppo.normalise(raw.data(), n, x.data()), ppo.values(x.data(), n, some.data());
        for (int k = 0; k < n; ++k) {
            value[size_t(who[size_t(k)])] = some[size_t(k)];
        }
    }
};

// what one thread gathers in a rollout; adding these up in order afterwards makes a run repeat from its seed
struct Part {
    std::mt19937_64 rng;
    std::deque<std::pair<int, Start>> kept;   // bin and state of new starts
    std::vector<std::pair<int, float>> tried; // bin a practice began in, and 1 if it succeeded
    std::vector<std::pair<int, float>> late;  // the same, and the actions it lost to the climb
    std::vector<std::pair<int, bool>> splits; // each one covered, and whether as quickly as the quickest human
    std::vector<std::pair<float, int>> whole; // how far a climb from the level start got, and its actions if it won
    std::vector<b2Vec2> moves, pots;          // of the fastest win
    Reward::Sums paid{};                      // by kind
    double sim = 0, covered = 0;
    int wins = 0, broken = 0, lost = 0;
};

struct Climb {
    std::vector<float> reached;      // the action at which it first reached each metre of the route
    std::vector<float> seen, action; // what it saw before each action, and the action
    std::vector<float> at;           // how far along the route it was then
};

// play a climb's moves, keeping its states as starts
inline Climb follow(const Captures &c, const Start &first, const std::string &path, int delay, Archive &starts,
                    bool must_win = true) {
    Env env(c, 64);
    Climb climb;
    std::vector<float> &reached = climb.reached;
    std::vector<std::pair<int, const Start *>> all;
    for (int t = 0; t < env.n; ++t) {
        all.push_back({t, &first});
    }
    env.restore(all), env.step(0);
    std::FILE *f = std::fopen(path.c_str(), "rb");
    std::vector<b2Vec2> moves;
    for (b2Vec2 frame[HOLD]; f && std::fread(frame, sizeof frame, 1, f) == 1;) {
        for (const b2Vec2 &m : frame) {
            if (m.x != frame[0].x || m.y != frame[0].y) {
                std::fclose(f);
                throw std::runtime_error(path + " changes its move within an action of " + std::to_string(HOLD) +
                                         " steps: build with a smaller HOLD_FRAMES");
            }
        }
        moves.push_back(frame[0]);
    }
    size_t s = 0;
    bool won = false;
    float best = 0.0f;
    for (; !won && s < moves.size(); ++s) {
        const View &v = env.views()[0];
        climb.seen.insert(climb.seen.end(), v.v, v.v + VIEW), climb.at.push_back(v.progress);
        climb.action.insert(climb.action.end(), {moves[s].x / MOUSE, moves[s].y / MOUSE});
        // a start from this climb goes on with the moves that were on their way
        for (int k = 0; delay >= 0 && k <= delay; ++k) {
            const b2Vec2 m = k == delay                         ? moves[s]
                             : s + 1 + size_t(k) < moves.size() ? moves[s + 1 + size_t(k)]
                                                                : b2Vec2(0.0f, 0.0f);
            const b2Vec2 kept = (1.0f / HAND_SPEED) * at_most(m, HAND_SPEED);
            float *to = env.hands() + 2 * (k == delay ? HAND_DELAY : k);
            to[0] = kept.x, to[1] = kept.y;
        }
        std::fill_n(env.mouse(), env.n, moves[s]), env.step(HOLD);
        won = v.offRoute < 0.0f, best = std::max(best, v.progress);
        while (float(reached.size()) <= best) {
            reached.push_back(float(s + 1));
        }
        auto &keep = starts.bin[size_t(std::clamp(int(v.progress / BIN), 0, BINS_KEPT - 1))];
        if (!won && keep.size() < PER_BIN) {
            env.save({{0, &keep.emplace_back()}});
        }
    }
    if (!f || std::fclose(f) || moves.empty() || (must_win && !won)) {
        throw std::runtime_error(path + (must_win ? " is missing or does not win" : " is missing or empty"));
    }
    return climb;
}

// a climb for tools/play to replay: its moves, one a frame, and the pot after every action
inline void write_replay(const std::string &path, const std::vector<b2Vec2> &moves, const std::vector<b2Vec2> &pot) {
    std::vector<b2Vec2> frames;
    for (const b2Vec2 &m : moves) {
        frames.insert(frames.end(), HOLD, m);
    }
    for (const auto &[name, all] :
         {std::pair{path + ".moves", &std::as_const(frames)}, std::pair{path + ".pot", &pot}}) {
        std::FILE *f = std::fopen((name + ".part").c_str(), "wb");
        const bool ok = f && std::fwrite(all->data(), sizeof(b2Vec2), all->size(), f) == all->size();
        if (!f || std::fclose(f) || !ok || std::rename((name + ".part").c_str(), name.c_str())) {
            throw std::runtime_error("cannot write " + name);
        }
    }
}

template <class Learner> int train(int argc, char **argv) {
    if (argc < 5) {
        return std::puts("usage: train <run dir> <minutes> <worlds> <frames.bin>..."), 2;
    }
    const std::string dir = argv[1];
    const double minutes = std::atof(argv[2]);
    const int n = std::atoi(argv[3]);
    std::filesystem::create_directories(dir);
    Captures c(argv + 4);
    Settings set = read_settings();
    set.built(HOLD, MOUSE, VIEW);
    const HumanHand human = human_hand(set);
    const bool along = !set.starts.empty();
    const int steps = set.steps, stall = set.stall / HOLD, practice = std::max(1, set.practice / HOLD);
    if (along || !set.climb.empty()) {
        start_at(c, set.clock, set.breath_at);
    }
    Env env(c, n);
    [](auto &e) {
        if constexpr (requires { e.longest; }) {
            // a jammed hammer makes 26 impacts a step or more, 45 ms on an i5, and holds up every other world
            e.longest = 12;
        }
    }(env);
    Archive archive;
    const std::string net = dir + "/ppo.bin", kept = dir + "/archive.bin";
    const bool resumed = std::filesystem::exists(net);
    set.ppo.hidden = set.ppo.hidden ? set.ppo.hidden : resumed ? goi::Ppo::width_of(net) : goi::PpoConfig{}.hidden;
    set.seed = set.seed < 0 ? int(std::random_device{}() >> 1) : set.seed;
    set.save(dir + "/settings.txt");
    goi::PpoConfig config = set.ppo;
    config.inputs = VIEW;
    // a rollout of few worlds holds less than the default, and a part-filled minibatch is dropped
    config.minibatch = std::min(n * steps, config.minibatch);
    config.gamma = std::pow(config.gamma, float(HOLD) / 4);
    config.halves = set.halves < 0 ? config.halves : set.halves != 0;
    Learner ppo(config, uint64_t(set.seed));
    if (resumed) {
        ppo.load(net), std::printf("resumed %s\n", net.c_str());
    }
    // TEACHER trains this net, of any width, to answer as that one does on the states it meets itself
    std::unique_ptr<Learner> teacher;
    if (const std::string &path = set.teacher; !path.empty()) {
        teacher = std::make_unique<Learner>(
            goi::PpoConfig{.inputs = VIEW, .actions = 2, .hidden = goi::Ppo::width_of(path)}, 1);
        teacher->load(path), ppo.learn_from(*teacher);
    }
    // a start keeps its clock, so starts saved from tries that began at saved starts would run past the game's tables;
    // none is kept later than a climb from the level start can get
    const int latest = c.frameIn[0].frame + EPISODE * HOLD;
    // an archive on its own gives a new net starts along the whole route
    if (std::filesystem::exists(kept)) {
        archive.load(kept, latest, set.lost), std::printf("%d bins of starts\n", archive.filled());
    }

    // the level start, seen once so its view is known
    Start first{c.in[0], c.frameIn[0], {}};
    if (c.at[0].first != 0) {
        throw std::runtime_error("the first capture is not the level start");
    }
    std::vector<std::pair<int, const Start *>> restart;
    for (int t = 0; t < n; ++t) {
        restart.push_back({t, &first});
    }
    env.restore(restart), env.step(0), first.v = env.views()[0];
    Eyes<Learner> eyes;
    std::printf("seed %d\n", set.seed);
    std::printf("start: progress %.1f, %d inputs, %zu parameters\n", double(first.v.progress), VIEW, ppo.params.size());

    std::vector<int> age(static_cast<size_t>(n)), startBin(size_t(n), -1);
    std::vector<float> startAt(size_t(n), first.v.progress), rate(BINS_KEPT, 0.5f);
    std::vector<char> ended(static_cast<size_t>(n)); // 1 won, 2 broken, 3 fell or lost the route, 0 goes on
    std::vector<char> fromStart(size_t(n), 1), won(static_cast<size_t>(n));
    std::vector<float> best(size_t(n), first.v.progress), after(static_cast<size_t>(n));
    std::deque<float> reached;                 // furthest progress of the last episodes that began at the level start
    std::deque<int> climbs;                    // actions each of the last full climbs took to finish, 0 if it did not
    std::vector<char> staggered(size_t(n), 1); // begun part-way through its clock, so its time means nothing
    float total = 0;
    // the fastest climb from the level start is kept as best.moves and best.pot
    std::vector<std::vector<b2Vec2>> moves(static_cast<size_t>(n)), pots(static_cast<size_t>(n));
    const std::string fastest = dir + "/best";
    size_t record = std::filesystem::exists(fastest + ".pot")
                        ? std::filesystem::file_size(fastest + ".pot") / sizeof(b2Vec2)
                        : size_t(EPISODE) + 1;
    // CLIMB: its states are starts too, and the sections where the net loses most time to it get the most practice
    std::vector<float> pace; // actions the climb took to reach each metre of the route
    Archive raced;
    Climb known;
    if (!set.climb.empty()) {
        known = follow(c, first, set.climb, human.delay, raced), pace = known.reached;
        std::printf("racing a climb of %.2f s\n", double(pace.back()) * HOLD / 120.0);
    }
    if (along) {
        follow(c, first, set.starts, human.delay, raced, false);
        std::printf("practising from %d parts of a known climb\n", raced.filled());
    }
    if (set.imitate != 0) {
        ppo.demonstrate(known.seen, known.action, set.imitate);
    }
    Reward reward(set, float(HOLD) / 120, ppo.config.gamma);
    if (!pace.empty()) {
        reward.cost = 0.01f;
    }
    const auto pace_at = [&](float s) {
        const float at = std::clamp(s, 0.0f, float(pace.size() - 1));
        const size_t k = std::min(size_t(at), pace.size() - 2);
        return pace[k] + (pace[k + 1] - pace[k]) * (at - float(k));
    };
    std::vector<Reward::Try> tries(static_cast<size_t>(n));
    std::vector<float> behind(BINS_KEPT, 0.0f); // actions lost to the climb over a practice of `gain` metres
    std::vector<char> timed(size_t(n), 0);
    std::vector<int> still(size_t(n), 0); // actions since the last new ground
    std::vector<int> clock(size_t(n), 0); // the game's frame
    // what the net has learnt of the teachers is kept across resumes
    Teach teach(reward.split);
    const std::string taught = dir + "/taught.txt";
    {
        std::istringstream names(set.teach);
        for (std::string name; names >> name;) {
            Archive unused;
            const Climb climb = follow(c, first, name, human.delay, unused);
            std::vector<Teach::Pose> poses;
            for (const float *v = climb.seen.data(); v < climb.seen.data() + climb.seen.size(); v += VIEW) {
                poses.push_back({v[0], v[1], v[TIP_AT], v[TIP_AT + 1]});
            }
            teach.add(poses, reward.second, *reward.map);
        }
        if (std::ifstream file(taught); file && !teach.runs.empty()) {
            for (float &met : teach.met) {
                file >> met;
            }
            if (!file) {
                throw std::runtime_error(taught + " is damaged or of another map");
            }
        }
    }
    const auto pull = [&](const View &v, const Reward::Try &t) {
        return set.pose_pay * teach.near({v.v[0], v.v[1], v.v[TIP_AT], v.v[TIP_AT + 1]}, t.last);
    };
    float drill[2] = {0, INFINITY};
    if (!set.drill.empty() && std::sscanf(set.drill.c_str(), "%f %f", &drill[0], &drill[1]) != 2) {
        throw std::runtime_error("DRILL needs two times");
    }
    const auto drilled = [&](int b) {
        const float at = pace.empty() ? 0.0f : pace_at(float(b) * BIN) * HOLD / 120.0f;
        return at >= drill[0] && at <= drill[1];
    };
    const auto weight = [&](int b) {
        const float p = rate[size_t(b)];
        return !drilled(b) || (archive.bin[size_t(b)].empty() && raced.bin[size_t(b)].empty())
                   ? 0.0f
                   : p * (1 - p) + 0.03f + 0.02f * std::clamp(behind[size_t(b)], 0.0f, 20.0f);
    };
    std::vector<float> weights(BINS_KEPT, 0.0f);
    const auto weigh = [&] {
        total = 0;
        for (int b = 0; b < BINS_KEPT; ++b) {
            float &w = weights[size_t(b)];
            if (along) {
                const auto from = raced.bin.begin() + b / STRETCH * STRETCH;
                const auto open = std::count_if(from, std::min(from + STRETCH, raced.bin.end()),
                                                [](const auto &starts) { return !starts.empty(); });
                const float p = rate[size_t(b)];
                w = raced.bin[size_t(b)].empty() ? 0.0f : (set.seek ? p * (1 - p) + 0.05f : 1.0f) / float(open);
            } else {
                w = weight(b);
            }
            total += w;
        }
    };
    const float whole_climbs = set.whole >= 0 ? set.whole : along ? 1.0f / 3 : 0.25f;
    // each world keeps its share of the route, so worlds that share a warp meet the same terrain and branches
    const auto share = [&](int t) { return t % env.each; };
    const auto begin_at = [&](int t, int old, std::mt19937_64 &rng,
                              std::vector<std::pair<int, const Start *>> &restart) {
        const size_t i = size_t(t);
        const float place = (float(share(t)) + std::uniform_real_distribution<float>()(rng)) / float(env.each);
        const Start *from = &first;
        startBin[i] = -1;
        if (total > 0 && place >= whole_climbs) {
            float pick = (place - whole_climbs) / (1 - whole_climbs) * total;
            for (int b = 0; b < BINS_KEPT; ++b) {
                const auto &fast = raced.bin[size_t(b)];
                const auto &own = archive.bin[size_t(b)];
                const auto &have = own.empty() || (!fast.empty() && rng() % 2) ? fast : own;
                if (weights[size_t(b)] == 0) {
                    continue;
                }
                // what is left of the draw picks the start in its bin, so neighbours share that too
                startBin[i] = b,
                from = &have[std::min(size_t(pick / weights[size_t(b)] * float(have.size())), have.size() - 1)];
                if ((pick -= weights[size_t(b)]) < 0) {
                    break;
                }
            }
        }
        moves[i].clear(), pots[i].clear();
        startAt[i] = best[i] = from->v.progress, age[i] = old, still[i] = 0, fromStart[i] = from == &first,
        timed[i] = old != 0, clock[i] = from->f.frame;
        tries[i] = reward.begin(from->v.v[0], from->v.v[1], from->v.v[SPEED_AT], from->v.v[SPEED_AT + 1]);
        tries[i].pose = pull(from->v, tries[i]);
        restart.push_back({t, from});
    };
    const auto on_path = [&](const View &v, int b) {
        const auto &path = raced.bin[size_t(b)];
        return !along || std::any_of(path.begin(), path.end(), [&](const Start &s) {
            return std::hypot(s.v.v[0] - v.v[0], s.v.v[1] - v.v[1]) < set.near_path;
        });
    };
    // staggered ages, so the cut-offs do not all land in one rollout
    restart.clear(), weigh();
    for (int t = 0; t < n; ++t) {
        begin_at(t,
                 int(ppo.rng() % (total > 0 && float(share(t)) >= whole_climbs * float(env.each) ? practice : EPISODE)),
                 ppo.rng, restart);
    }
    env.restore(restart);
    std::FILE *log = std::fopen((dir + "/log.csv").c_str(), "a");
    if (!log) {
        throw std::runtime_error("cannot write the log");
    }
    using Clock = std::chrono::steady_clock;
    const auto seconds = [](Clock::time_point a) { return std::chrono::duration<double>(Clock::now() - a).count(); };
    const Clock::time_point began = Clock::now();
    long actions = 0;
    int wins = 0, broken = 0, lost = 0;
    goi::Rollout r(steps, n, ppo.config);
    std::vector<Part> hauls(size_t(env.parts()));
    for (Part &p : hauls) {
        p.rng.seed(ppo.rng());
    }
    for (int round = 0; seconds(began) < minutes * 60; ++round) {
        const Clock::time_point turn = Clock::now();
        // each part plays its rollout at its own pace, so the others keep the GPU busy while one waits
        // the archive, the success rates and the record hold still until every part is done
        std::mutex copies; // the env's saves and restores share buffers
        weigh();
        const auto roll = [&](int part) {
            const int from = part * env.each, to = std::min(n, from + env.each);
            Part &haul = hauls[size_t(part)];
            std::vector<int> added(BINS_KEPT, 0);
            std::vector<std::pair<int, const Start *>> restart;
            std::vector<std::pair<int, Start *>> keepers;
            std::vector<int> asked; // worlds whose value after the step no later step will give
            for (int s = 0; s < steps; ++s) {
                const size_t at = size_t(s) * size_t(n);
                eyes.act(ppo, env, part, s, from, to - from, r);
                // where the last step led is where this one starts, so its value is known unless the world restarted
                for (int t = from; !Eyes<Learner>::SHARED_VIEWS && s > 0 && t < to; ++t) {
                    if (const size_t last = at - size_t(n) + size_t(t); !r.done[last]) {
                        r.next_value[last] = r.value[at + size_t(t)];
                    }
                }
                for (int t = from; t < to; ++t) {
                    const float *a = &r.action[(at + size_t(t)) * 2];
                    const b2Vec2 want(std::clamp(a[0], -4.0f, 4.0f) * MOUSE, std::clamp(a[1], -4.0f, 4.0f) * MOUSE);
                    env.mouse()[t] = human.move(env.hands() + size_t(t) * HAND, want, HOLD);
                }
                const Clock::time_point sim = Clock::now();
                env.step(part, HOLD);
                const double took = seconds(sim);
                // the value of where each step led, before any restart
                if constexpr (Eyes<Learner>::SHARED_VIEWS) {
                    ppo.values_on(part, env.raw(), VIEW_STRIDE, from, to - from, &after[size_t(from)]);
                }
                haul.sim += took;
                for (int t = from; t < to; ++t) {
                    const size_t i = size_t(t);
                    const View &v = env.views()[t];
                    const bool bad = env.overflow()[t] != 0;
                    clock[i] += HOLD;
                    const bool finished = !bad && v.offRoute<0.0f, floating = v.v[1]> ZONE_Y;
                    if (fromStart[i]) {
                        moves[i].push_back(env.mouse()[t]), pots[i].emplace_back(v.v[0], v.v[1]);
                        if (finished && (haul.moves.empty() || moves[i].size() < haul.moves.size())) {
                            haul.moves = moves[i], haul.pots = pots[i];
                        }
                    }
                    Reward::Try &trial = tries[i];
                    // only new ground pays: with drops charged, it stood at the ledge at s = 537 for 2.0e9 actions
                    const float left = trial.best;
                    const float human_s = reward.map && !bad ? reward.climbed(trial, v.v[0], v.v[1], v.v[SPEED_AT],
                                                                              v.v[SPEED_AT + 1], finished)
                                                             : 0.0f;
                    // a human path far from the game's own line is not off the route
                    const bool gone = !bad && !finished && !floating && v.offRoute > set.lost &&
                                      (!reward.map || trial.off >= std::min(set.lost, reward.map->box[3]));
                    const bool fell = !bad && !finished && !floating && v.progress < best[i] - set.fall;
                    const bool higher = !bad && !gone && v.progress > best[i];
                    const float ground = reward.map     ? reward.pace_pay * human_s
                                         : !higher      ? 0.0f
                                         : pace.empty() ? 0.1f * (v.progress - best[i])
                                                        : 0.05f * (pace_at(v.progress) - pace_at(best[i]));
                    haul.covered += double(human_s / reward.second);
                    const bool fresh = reward.map ? !bad && !gone && trial.best < left : higher;
                    still[i] = fresh ? 0 : still[i] + 1;
                    const bool stalled = !bad && !finished && !floating && still[i] >= stall;
                    if (higher) {
                        best[i] = v.progress;
                    }
                    if (!pace.empty() && startBin[i] >= 0 && !timed[i] && best[i] > startAt[i] + set.gain) {
                        timed[i] = 1;
                        haul.late.emplace_back(startBin[i], float(age[i] + 1) - pace_at(best[i]) + pace_at(startAt[i]));
                    }
                    const bool over =
                        bad || finished || gone || fell || stalled || ++age[i] >= (fromStart[i] ? EPISODE : practice);
                    if (bad) {
                        r.reward[at + i] = 0.0f;
                    } else {
                        const Reward::Paid paid = reward.pay(trial, ground, human_s, pull(v, trial), finished,
                                                             gone || fell || stalled, over, haul.paid);
                        r.reward[at + i] = paid.total;
                        if (paid.split >= 0) {
                            haul.splits.emplace_back(paid.split, paid.matched);
                        }
                    }
                    r.done[at + i] = over, haul.broken += bad, haul.wins += finished, won[i] = finished,
                                haul.lost += gone,
                                ended[i] = bad                       ? 2
                                           : gone || fell || stalled ? 3
                                                                     : finished;
                    if (!ended[i] && (over || s + 1 == steps)) {
                        asked.push_back(t);
                    }
                    const float speed = std::hypot(v.v[SPEED_AT], v.v[SPEED_AT + 1]);
                    const int b = int(v.progress / BIN);
                    // only new ground is kept, or worlds stuck in a trap would fill its bin
                    if (!over && fresh && (floating || speed < set.kept_speed) && b >= 0 && b < BINS_KEPT &&
                        clock[i] < latest) {
                        const int left = PER_BIN - int(archive.bin[size_t(b)].size());
                        // each part fills its share of the room left
                        const bool room = added[size_t(b)] * env.parts() < left;
                        if ((!room && haul.rng() % 256) || !on_path(v, b)) {
                            continue;
                        }
                        added[size_t(b)]++, keepers.push_back({t, &haul.kept.emplace_back(b, Start{}).second});
                    }
                }
                if (const std::scoped_lock only(copies); !keepers.empty()) {
                    env.save(keepers), keepers.clear();
                }
                if constexpr (!Eyes<Learner>::SHARED_VIEWS) {
                    eyes.values_of(ppo, env, asked, after);
                }
                asked.clear();
                restart.clear();
                for (int t = from; t < to; ++t) {
                    const size_t i = size_t(t);
                    // a broken world counts as having stayed where it was
                    r.next_value[at + i] = ended[i] == 2   ? r.value[at + i]
                                           : ended[i] == 3 ? reward.hopeless()
                                           : ended[i]      ? 0.0f
                                                           : after[i];
                    if (!r.done[at + i]) {
                        continue;
                    }
                    if (fromStart[i] && !staggered[i]) {
                        haul.whole.emplace_back(best[i],
                                                won[i] ? age[i] + 1 : 0); // a win ends before its action counts
                    }
                    if (startBin[i] >= 0 && !staggered[i]) {
                        haul.tried.emplace_back(startBin[i], float(won[i] || best[i] > startAt[i] + set.gain));
                    }
                    begin_at(t, 0, haul.rng, restart), staggered[i] = 0;
                }
                if (const std::scoped_lock only(copies); !restart.empty()) {
                    env.restore(restart);
                }
            }
        };
        if constexpr (Eyes<Learner>::SHARED_VIEWS) {
            ppo.open(r, env.parts());
        }
        {
            std::vector<std::jthread> others;
            for (int k = 1; k < env.parts(); ++k) {
                others.emplace_back(roll, k);
            }
            roll(0);
        }
        if constexpr (Eyes<Learner>::SHARED_VIEWS) {
            ppo.close();
        }
        double simTime = 0, covered = 0;
        Reward::Sums paid{};
        for (Part &p : hauls) {
            simTime += p.sim / env.parts(), covered += p.covered;
            wins += p.wins, broken += p.broken, lost += p.lost;
            for (size_t k = 0; k < paid.size(); ++k) {
                paid[k] += p.paid[k];
            }
            for (const auto &[b, matched] : p.splits) {
                teach.learned(b, matched);
            }
            for (auto &[b, start] : p.kept) {
                auto &keep = archive.bin[size_t(b)];
                if (keep.size() < PER_BIN) {
                    keep.push_back(start);
                } else {
                    keep[p.rng() % PER_BIN] = start;
                }
            }
            for (const auto &[b, success] : p.tried) {
                rate[size_t(b)] += 0.01f * (success - rate[size_t(b)]);
            }
            for (const auto &[b, late] : p.late) {
                behind[size_t(b)] += 0.01f * (late - behind[size_t(b)]);
            }
            for (const auto &[top, took] : p.whole) {
                reached.push_back(top), climbs.push_back(took);
            }
            if (!p.moves.empty() && p.moves.size() < record) {
                record = p.moves.size(), write_replay(fastest, p.moves, p.pots);
            }
            p = Part{.rng = p.rng};
        }
        reached.erase(reached.begin(), reached.end() - std::min<long>(500, long(reached.size())));
        climbs.erase(climbs.begin(), climbs.end() - std::min<long>(2000, long(climbs.size())));
        actions += long(n) * steps;
        const double rollout = seconds(turn);
        const goi::PpoStats u = ppo.update(r);
        if (set.kl_goal > 0) {
            // an early stop leaves out the update that went too far, so its mean KL says too little
            const goi::PpoConfig &c = ppo.config;
            const bool cut = u.updates < c.epochs * (n * steps / c.minibatch);
            const float change = cut || u.kl > 2 * set.kl_goal ? 1 / 1.5f : u.kl < set.kl_goal / 2 ? 1.5f : 1.0f;
            ppo.config.learning_rate = std::clamp(c.learning_rate * change, 1e-5f, 1e-3f);
        }
        const double whole = seconds(turn);
        std::vector<float> sorted(reached.begin(), reached.end());
        std::sort(sorted.begin(), sorted.end());
        const auto quantile = [&](double q) {
            return sorted.empty() ? 0.0f : sorted[size_t(q * double(sorted.size() - 1))];
        };
        int top = 0;
        for (int b = 0; b < BINS_KEPT; ++b) {
            if (!archive.bin[size_t(b)].empty()) {
                top = b;
            }
        }
        std::vector<int> times;
        for (const int a : climbs) {
            if (a) {
                times.push_back(a);
            }
        }
        std::sort(times.begin(), times.end());
        const auto climb = [&](double q) {
            return times.empty() ? 0.0 : times[size_t(q * double(times.size() - 1))] * HOLD / 120.0;
        };
        char line[400];
        std::snprintf(line, sizeof line,
                      "%d,%.0f,%ld,%.1f,%.1f,%.1f,%d,%.0f,%d,%d,%.4f,%.4f,%.4f,%.2f,%d,%d,%.1f,%.1f,%.1f,%.3f,%.2f,%."
                      "2f,%.0f,%.4f",
                      round, seconds(began), actions, double(quantile(0.5)), double(quantile(0.9)), double(quantile(1)),
                      archive.filled(), double(float(top) * BIN), wins, broken,
                      std::accumulate(paid.begin(), paid.end(), 0.0) / double(r.reward.size()), double(u.value_loss),
                      double(u.kl), std::exp(double(u.log_std)), lost, u.updates, simTime, rollout, whole,
                      climbs.empty() ? 0.0 : double(times.size()) / double(climbs.size()), climb(0), climb(0.5),
                      double(n) * steps / whole, covered / double(r.reward.size()));
        if (round == 0) {
            std::puts("round,s,actions,start50,start90,start100,bins,top,wins,broken,reward,vloss,kl,std,lost,updates,"
                      "sim_s,rollout_s,round_s,finished,fastest_s,median_s,actions_per_s,pace");
        }
        std::puts(line), std::fflush(stdout), std::fprintf(log, "%s\n", line), std::fflush(log);
        if (round % 10 == 9) {
            ppo.save(net), archive.save(kept);
            if (!teach.runs.empty()) {
                std::ofstream file(taught);
                for (const float met : teach.met) {
                    file << met << '\n';
                }
                if (!file.flush()) {
                    throw std::runtime_error("cannot write " + taught);
                }
            }
            std::string row = "success by bin:";
            for (int b = 0; b < BINS_KEPT; ++b) {
                if (!archive.bin[size_t(b)].empty()) {
                    row += " " + std::to_string(b * int(BIN)) + ":" + std::to_string(int(rate[size_t(b)] * 100));
                }
            }
            std::puts(row.c_str());
            if (const int shown = int(known.action.size() / 2)) {
                std::vector<float> x(known.seen.size()), a(known.action.size()), logp(static_cast<size_t>(shown)),
                    value(static_cast<size_t>(shown));
                ppo.normalise(known.seen.data(), shown, x.data());
                ppo.act(x.data(), shown, a.data(), logp.data(), value.data(), true);
                double apart = 0;
                for (size_t k = 0; k < a.size(); ++k) {
                    apart += std::pow(double(a[k] - known.action[k]), 2);
                }
                std::printf("rms distance from the climb's actions: %.3f\n", std::sqrt(apart / double(a.size())));
            }
            std::fflush(stdout);
        }
    }
    ppo.save(net), archive.save(kept);
    return 0;
}

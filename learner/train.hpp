// PPO on whole GPU worlds, the same loop for Metal and CUDA; include the backend's Env first
// usage: <run dir> <minutes> <worlds> <frames.bin>...   resumes from the run dir, whichever backend wrote it
// starts: the level start, or a state the agent itself reached, kept in an archive of route bins
#pragma once
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <thread>
#include <utility>
#include "captures.hpp"
#include "hand.hpp"

#ifndef HOLD_FRAMES
#define HOLD_FRAMES 4
#endif
#ifndef MOUSE_SCALE
#define MOUSE_SCALE 12.0f
#endif
constexpr int HOLD = HOLD_FRAMES, STEPS = 32; // frames an action, actions a rollout
constexpr int EPISODE = 12000 / HOLD,
              PRACTICE = 800 / HOLD; // actions before a cut-off from the level start and from the archive
constexpr float
    MOUSE = MOUSE_SCALE, // mouse units an action of 1 moves a frame; actions are cut at 4
    ZONE_Y = 358.0f,
    BIN = 4.0f; // ZONE_Y: zero gravity starts here, where the wells may pull the player off the route and back
constexpr float LOST =
    10.0f; // this far off the route its nearest point means nothing: the ground right of the mountain reads as s = 194
constexpr float FALL = 20.0f; // a drop this far below the best ends the episode, at the price of never moving again
constexpr float GAIN = 12.0f; // progress that makes a practice start a success, as a win does
constexpr int BINS_KEPT = 256, PER_BIN = 32;
constexpr int STALL = 1200 / HOLD;     // actions without new ground that end the episode as a fall does
constexpr int STRETCH = 5;             // bins, 20 m of route; with STARTS every stretch gets the same practice
constexpr float SPLIT = 240.0f / HOLD; // actions, 2 s of the known climb
constexpr float NEAR_PATH = 5.0f;      // with STARTS, own starts are kept this close to the known climb's path
constexpr float KEPT_SPEED = 6.0f;     // m/s; whole climbs arrive moving, so practice must start moving too
#include "clock.hpp"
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
    void load(const std::string &path, int latest) {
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
            if (s->f.frame < latest && (s->v.offRoute < LOST || s->v.v[1] > ZONE_Y) &&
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

struct Climb {
    std::vector<float> reached;      // the action at which it first reached each metre of the route
    std::vector<float> seen, action; // what it saw before each action, and the action
    std::vector<float> at;           // how far along the route it was then
};

// play a climb's moves, keeping its states as starts
inline Climb follow(const Captures &c, const Start &first, const char *path, Archive &starts, bool must_win = true) {
    Env env(c, 64);
    Climb climb;
    std::vector<float> &reached = climb.reached;
    std::vector<std::pair<int, const Start *>> all;
    for (int t = 0; t < env.n; ++t) {
        all.push_back({t, &first});
    }
    env.restore(all), env.step(0);
    std::FILE *f = std::fopen(path, "rb");
    std::vector<b2Vec2> moves;
    for (b2Vec2 frame[HOLD]; f && std::fread(frame, sizeof frame, 1, f) == 1;) {
        for (const b2Vec2 &m : frame) {
            if (m.x != frame[0].x || m.y != frame[0].y) {
                std::fclose(f);
                throw std::runtime_error(std::string(path) + " changes its move within an action of " +
                                         std::to_string(HOLD) + " steps: build with a smaller HOLD_FRAMES");
            }
        }
        moves.push_back(frame[0]);
    }
    const int delay = human_hand().delay;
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
        throw std::runtime_error(std::string(path) +
                                 (must_win ? " is missing or does not win" : " is missing or empty"));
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
    // STARTS=<climb.moves> practises from the states of a known climb, and takes neither its moves nor its pace
    const char *along = std::getenv("STARTS");
    if (along && std::getenv("CLIMB")) {
        throw std::runtime_error("CLIMB already practises from its states; leave out STARTS");
    }
    if (along || std::getenv("CLIMB")) {
        if (!std::getenv("CLOCK") || !std::getenv("BREATH_AT")) {
            throw std::runtime_error("CLIMB and STARTS need the CLOCK and BREATH_AT it was made for");
        }
        start_at(c, std::atoi(std::getenv("CLOCK")), float(std::atof(std::getenv("BREATH_AT"))));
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
    const char *hidden = std::getenv("HIDDEN");
    Learner ppo(
        {.inputs = VIEW,
         .actions = 2,
         .hidden = hidden    ? std::atoi(hidden)
                   : resumed ? goi::Ppo::width_of(net)
                             : goi::PpoConfig{}.hidden,
         // a rollout of few worlds holds less than the default, and a part-filled minibatch is dropped
         .minibatch = std::min(n * STEPS, std::getenv("MINIBATCH") ? std::atoi(std::getenv("MINIBATCH")) : 16384),
         .learning_rate = std::getenv("LEARNING_RATE") ? float(std::atof(std::getenv("LEARNING_RATE")))
                                                       : goi::PpoConfig{}.learning_rate,
         .gamma = std::pow(std::getenv("GAMMA") ? float(std::atof(std::getenv("GAMMA"))) : 0.995f, float(HOLD) / 4),
         .lambda = std::getenv("LAMBDA") ? float(std::atof(std::getenv("LAMBDA"))) : goi::PpoConfig{}.lambda,
         .entropy = std::getenv("ENTROPY") ? float(std::atof(std::getenv("ENTROPY"))) : 3e-3f,
         .halves = std::getenv("HALVES") ? std::atoi(std::getenv("HALVES")) != 0 : goi::PpoConfig{}.halves,
         .bound = std::getenv("BOUND") ? float(std::atof(std::getenv("BOUND"))) : 0.0f},
        std::random_device{}());
    if (resumed) {
        ppo.load(net), std::printf("resumed %s\n", net.c_str());
    }
    // TEACHER=<ppo.bin> trains this net, of any width, to answer as that one does on the states it meets itself
    std::unique_ptr<Learner> teacher;
    if (const char *path = std::getenv("TEACHER")) {
        teacher = std::make_unique<Learner>(
            goi::PpoConfig{.inputs = VIEW, .actions = 2, .hidden = goi::Ppo::width_of(path)}, 1);
        teacher->load(path), ppo.learn_from(*teacher);
    }
    // a start keeps its clock, so starts saved from tries that began at saved starts would run past the game's tables;
    // none is kept later than a climb from the level start can get
    const int latest = c.frameIn[0].frame + EPISODE * HOLD;
    // an archive on its own gives a new net starts along the whole route
    if (std::filesystem::exists(kept)) {
        archive.load(kept, latest), std::printf("%d bins of starts\n", archive.filled());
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
    // CLIMB=<moves> with CLOCK and BREATH_AT: races a known climb; ground pays the time that climb took to cover it,
    // its states are starts too, and the sections where the net loses most time to it get the most practice
    // IMITATE=<weight> also pulls the policy towards what that climb did in each of its states
    std::vector<float> pace; // actions the climb took to reach each metre of the route
    Archive raced;
    Climb known;
    if (const char *path = std::getenv("CLIMB")) {
        known = follow(c, first, path, raced), pace = known.reached;
        std::printf("racing a climb of %.2f s\n", double(pace.back()) * HOLD / 120.0);
    }
    std::vector<View> shown; // what the climb of STARTS saw
    float shown_near = 0;
    std::vector<float> shown_reached; // the action at which it first reached each metre
    if (along) {
        const Climb climb = follow(c, first, along, raced, false);
        shown.resize(climb.seen.size() / VIEW), shown_reached = climb.reached;
        for (size_t k = 0; k < shown.size(); ++k) {
            std::copy_n(&climb.seen[k * VIEW], VIEW, shown[k].v);
            shown[k].progress = climb.at[k];
        }
        std::printf("practising from %d parts of a known climb\n", raced.filled());
    }
    if (const char *weight = std::getenv("IMITATE")) {
        if (pace.empty()) {
            throw std::runtime_error("IMITATE needs a CLIMB");
        }
        ppo.demonstrate(known.seen, known.action, float(std::atof(weight)));
    }
    const char *second = std::getenv("TIME_COST"); // reward lost a second, without CLIMB
    const float cost =
        pace.empty() ? (second ? float(std::atof(second)) : 0.06f) * float(HOLD) / 120 : 0.01f; // of an action
    // a fall worth 0 would beat being stuck, whose value is below 0
    const float hopeless = -cost / (1.0f - ppo.config.gamma);
    const auto reached_at = [](const std::vector<float> &when, float s) {
        const float at = std::clamp(s, 0.0f, float(when.size() - 1));
        const size_t k = std::min(size_t(at), when.size() - 2);
        return when[k] + (when[k + 1] - when[k]) * (at - float(k));
    };
    const auto pace_at = [&](float s) { return reached_at(pace, s); };
    // PACE_PAY=<reward> pays for each second the climb of STARTS took over the new ground, instead of 0.1 a metre:
    // slow, hard ground is then worth its time, and places that climb jumped past are worth nothing
    const float pace_pay = std::getenv("PACE_PAY") ? float(std::atof(std::getenv("PACE_PAY"))) : 0.0f;
    // FAST_PAY=<reward> pays on top for each second saved on that climb over a split of its next SPLIT actions; it is
    // paid at the split, since a prize at the top would be discounted to nothing for the ground far below
    const float fast_pay = std::getenv("FAST_PAY") ? float(std::atof(std::getenv("FAST_PAY"))) : 0.0f;
    if ((pace_pay > 0 || fast_pay > 0) && !along) {
        throw std::runtime_error("PACE_PAY and FAST_PAY need STARTS");
    }
    std::vector<float> ahead(size_t(n), 0.0f), split(size_t(n), 0.0f); // actions saved and covered in this split
    std::vector<float> behind(BINS_KEPT, 0.0f); // actions lost to the climb over a practice of GAIN metres
    std::vector<char> timed(size_t(n), 0);
    std::vector<int> still(size_t(n), 0); // actions since the last new ground
    std::vector<int> clock(size_t(n), 0); // the game's frame
    const HumanHand human = human_hand();
    // TEACH="<file> ..." pays extra for new ground taken in the pose a traced run had there; the extra falls to 0 over
    // TEACH_FOR actions, counted across resumes in taught.txt, and the net is on its own from then on
    const Teach teach(std::getenv("TEACH"));
    const double teach_for = std::getenv("TEACH_FOR") ? std::atof(std::getenv("TEACH_FOR")) : 2e9;
    const std::string count = dir + "/taught.txt";
    double taught = 0;
    if (std::ifstream file(count); file && !(file >> taught)) {
        throw std::runtime_error(count + " is damaged");
    }
    for (const View &v : shown) {
        shown_near += teach.near(v) / float(shown.size());
    }
    if (!teach.runs.empty()) {
        std::printf("the known climb gets %.2f of the teachers' extra\n", double(shown_near));
    }
    // DRILL="<from> <to>": practice keeps to the ground the climb covered between these seconds of it
    float drill[2] = {0, INFINITY};
    if (const char *part = std::getenv("DRILL")) {
        if (pace.empty() || std::sscanf(part, "%f %f", &drill[0], &drill[1]) != 2) {
            throw std::runtime_error("DRILL needs two times and a CLIMB");
        }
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
    // SEEK=1 practises most where success is neither sure nor hopeless, instead of evenly
    const bool seek = std::getenv("SEEK") && std::atoi(std::getenv("SEEK"));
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
                w = raced.bin[size_t(b)].empty() ? 0.0f : (seek ? p * (1 - p) + 0.05f : 1.0f) / float(open);
            } else {
                w = weight(b);
            }
            total += w;
        }
    };
    // WHOLE=<share> of the worlds climb from the level start; by default a third with STARTS, else a quarter. The rest
    // practise: evenly over the route with STARTS, else where success is neither sure nor hopeless
    const float whole_climbs = std::getenv("WHOLE") ? float(std::atof(std::getenv("WHOLE"))) : along ? 1.0f / 3 : 0.25f;
    // each world keeps its share of the route, so worlds that share a warp meet the same terrain and branches
    const auto share = [&](int t) { return t % env.each; };
    const auto begin_at = [&](int t, int old, std::vector<std::pair<int, const Start *>> &restart) {
        const size_t i = size_t(t);
        const float place = (float(share(t)) + std::uniform_real_distribution<float>()(ppo.rng)) / float(env.each);
        const Start *from = &first;
        startBin[i] = -1;
        if (total > 0 && place >= whole_climbs) {
            float pick = (place - whole_climbs) / (1 - whole_climbs) * total;
            for (int b = 0; b < BINS_KEPT; ++b) {
                const auto &fast = raced.bin[size_t(b)];
                const auto &own = archive.bin[size_t(b)];
                const auto &have = own.empty() || (!fast.empty() && ppo.rng() % 2) ? fast : own;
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
        timed[i] = old != 0, clock[i] = from->f.frame, ahead[i] = split[i] = 0;
        restart.push_back({t, from});
    };
    const auto on_path = [&](const View &v, int b) {
        const auto &path = raced.bin[size_t(b)];
        return !along || std::any_of(path.begin(), path.end(), [&](const Start &s) {
            return std::hypot(s.v.v[0] - v.v[0], s.v.v[1] - v.v[1]) < NEAR_PATH;
        });
    };
    // staggered ages, so the cut-offs do not all land in one rollout
    restart.clear(), weigh();
    for (int t = 0; t < n; ++t) {
        begin_at(t,
                 int(ppo.rng() % (total > 0 && float(share(t)) >= whole_climbs * float(env.each) ? PRACTICE : EPISODE)),
                 restart);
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
    goi::Rollout r(STEPS, n, ppo.config);
    // KL_GOAL=<kl> raises or lowers the learning rate after each round to keep the policy's change near it
    const float kl_goal = std::getenv("KL_GOAL") ? float(std::atof(std::getenv("KL_GOAL"))) : 0.0f;
    for (int round = 0; seconds(began) < minutes * 60; ++round) {
        double simTime = 0, rewards = 0, covered = 0;
        const float fade = teach.runs.empty() ? 0.0f : float(std::max(0.0, 1 - taught / teach_for));
        const Clock::time_point turn = Clock::now();
        // each part plays its rollout at its own pace, so the others keep the GPU busy while one waits
        std::mutex shared; // guards the archive, the tallies, the random numbers and the env's copies
        const auto roll = [&](int part) {
            const int from = part * env.each, to = std::min(n, from + env.each);
            std::vector<std::pair<int, const Start *>> restart;
            std::vector<std::pair<int, Start *>> keepers;
            std::vector<int> asked; // worlds whose value after the step no later step will give
            for (int s = 0; s < STEPS; ++s) {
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
                const std::scoped_lock only(shared);
                simTime += took / env.parts();
                for (int t = from; t < to; ++t) {
                    const size_t i = size_t(t);
                    const View &v = env.views()[t];
                    const bool bad = env.overflow()[t] != 0;
                    clock[i] += HOLD;
                    const bool finished = !bad && v.offRoute<0.0f, floating = v.v[1]> ZONE_Y;
                    if (fromStart[i]) {
                        moves[i].push_back(env.mouse()[t]), pots[i].emplace_back(v.v[0], v.v[1]);
                        if (finished && moves[i].size() < record) {
                            record = moves[i].size(), write_replay(fastest, moves[i], pots[i]);
                        }
                    }
                    // only new ground pays: with drops charged, it stood at the ledge at s = 537 for 2.0e9 actions
                    const bool gone = !bad && !finished && !floating && v.offRoute > LOST;
                    const bool fell = !bad && !finished && !floating && v.progress < best[i] - FALL;
                    const float ground = gone ? 0.0f : std::max(0.0f, v.progress - best[i]);
                    // actions the climb of STARTS took over this new ground
                    const float taken = along && ground > 0
                                            ? reached_at(shown_reached, v.progress) - reached_at(shown_reached, best[i])
                                            : 0.0f;
                    covered += bad ? 0.0 : double(taken);
                    const float plain = !pace.empty()
                                            ? 0.05f * (ground > 0 ? pace_at(v.progress) - pace_at(best[i]) : 0.0f)
                                        : pace_pay > 0 ? pace_pay * taken * float(HOLD) / 120
                                                       : ground * 0.1f;
                    const float extra = fade > 0 && !bad && plain > 0 ? TEACH_PAY * fade * plain * teach.near(v) : 0.0f;
                    float saved = 0;
                    split[i] += taken, ahead[i] += taken - 1;
                    if (split[i] >= SPLIT) {
                        saved = std::max(ahead[i], 0.0f), ahead[i] = split[i] = 0;
                    }
                    const float paid = plain + extra + fast_pay * saved * float(HOLD) / 120 - cost;
                    r.reward[at + i] = bad ? 0.0f : paid + (finished ? 5.0f : 0.0f);
                    rewards += double(r.reward[at + i]);
                    const bool fresh = !bad && !gone && v.progress > best[i];
                    still[i] = fresh ? 0 : still[i] + 1;
                    const bool stalled = !bad && !finished && !floating && still[i] >= STALL;
                    if (fresh) {
                        best[i] = v.progress;
                    }
                    if (!pace.empty() && startBin[i] >= 0 && !timed[i] && best[i] > startAt[i] + GAIN) {
                        float &late = behind[size_t(startBin[i])];
                        timed[i] = 1,
                        late += 0.01f * (float(age[i] + 1) - pace_at(best[i]) + pace_at(startAt[i]) - late);
                    }
                    const bool over =
                        bad || finished || gone || fell || stalled || ++age[i] >= (fromStart[i] ? EPISODE : PRACTICE);
                    r.done[at + i] = over, broken += bad, wins += finished, won[i] = finished, lost += gone,
                                ended[i] = bad                       ? 2
                                           : gone || fell || stalled ? 3
                                                                     : finished;
                    if (!ended[i] && (over || s + 1 == STEPS)) {
                        asked.push_back(t);
                    }
                    const float speed = std::hypot(v.v[2 + 7 + 4], v.v[2 + 7 + 5]);
                    const int b = int(v.progress / BIN);
                    // only new ground is kept, or worlds stuck in a trap would fill its bin
                    if (!over && fresh && (floating || speed < KEPT_SPEED) && b >= 0 && b < BINS_KEPT &&
                        clock[i] < latest) {
                        auto &keep = archive.bin[size_t(b)];
                        const bool room = keep.size() < PER_BIN;
                        if ((!room && ppo.rng() % 256) || !on_path(v, b)) {
                            continue;
                        }
                        if (room) {
                            keepers.push_back({t, &keep.emplace_back()}), keep.back().v = v;
                        } else {
                            keepers.push_back({t, &keep[ppo.rng() % PER_BIN]});
                        }
                    }
                }
                env.save(keepers), keepers.clear();
                if constexpr (!Eyes<Learner>::SHARED_VIEWS) {
                    eyes.values_of(ppo, env, asked, after);
                }
                asked.clear();
                restart.clear(), weigh();
                for (int t = from; t < to; ++t) {
                    const size_t i = size_t(t);
                    // a broken world counts as having stayed where it was
                    r.next_value[at + i] = ended[i] == 2   ? r.value[at + i]
                                           : ended[i] == 3 ? hopeless
                                           : ended[i]      ? 0.0f
                                                           : after[i];
                    if (!r.done[at + i]) {
                        continue;
                    }
                    if (fromStart[i] && !staggered[i]) {
                        reached.push_back(best[i]);
                        if (reached.size() > 500) {
                            reached.pop_front();
                        }
                        climbs.push_back(won[i] ? age[i] + 1 : 0); // a win ends before its action is counted
                        if (climbs.size() > 2000) {
                            climbs.pop_front();
                        }
                    }
                    if (startBin[i] >= 0 && !staggered[i]) {
                        rate[size_t(startBin[i])] +=
                            0.01f * (float(won[i] || best[i] > startAt[i] + GAIN) - rate[size_t(startBin[i])]);
                    }
                    begin_at(t, 0, restart), staggered[i] = 0;
                }
                env.restore(restart);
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
        actions += long(n) * STEPS, taught += double(n) * STEPS;
        const double rollout = seconds(turn);
        const goi::PpoStats u = ppo.update(r);
        if (kl_goal > 0) {
            // an early stop leaves out the update that went too far, so its mean KL says too little
            const goi::PpoConfig &c = ppo.config;
            const bool cut = u.updates < c.epochs * (n * STEPS / c.minibatch);
            const float change = cut || u.kl > 2 * kl_goal ? 1 / 1.5f : u.kl < kl_goal / 2 ? 1.5f : 1.0f;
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
                      archive.filled(), double(float(top) * BIN), wins, broken, rewards / double(r.reward.size()),
                      double(u.value_loss), double(u.kl), std::exp(double(u.log_std)), lost, u.updates, simTime,
                      rollout, whole, climbs.empty() ? 0.0 : double(times.size()) / double(climbs.size()), climb(0),
                      climb(0.5), double(n) * STEPS / whole, covered / double(r.reward.size()));
        if (round == 0) {
            std::puts("round,s,actions,start50,start90,start100,bins,top,wins,broken,reward,vloss,kl,std,lost,updates,"
                      "sim_s,rollout_s,round_s,finished,fastest_s,median_s,actions_per_s,pace");
        }
        std::puts(line), std::fflush(stdout), std::fprintf(log, "%s\n", line), std::fflush(log);
        if (round % 10 == 9) {
            ppo.save(net), archive.save(kept);
            if (!teach.runs.empty() && !(std::ofstream(count) << taught << std::endl)) {
                throw std::runtime_error("cannot write " + count);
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

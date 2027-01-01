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
    MOUSE = MOUSE_SCALE, // mouse units an action of 1 moves a frame; see HumanHand::wanted for the cut
    ZONE_Y = 358.0f,
    BIN = 4.0f; // ZONE_Y: zero gravity starts here, where the wells may pull the player off the route and back
constexpr int BINS_KEPT = 256, PER_BIN = 32;
constexpr int SPEED_AT = 2 + 7 + 4; // the pot's speed in a view
constexpr float MORE = 1.5f;        // times the error in the starts, each time a run stops getting better
constexpr int STRETCH = 5;          // bins, 20 m of route; with STARTS every stretch gets the same practice
#include "clock.hpp"
#include "reward.hpp"
#include "stages.hpp"
#include "starts.hpp"
#include "table.hpp"
#include "teach.hpp"

// a learner that shares the env's memory reads the views there; the others get a packed copy
template <class Learner> struct Eyes {
    static constexpr bool SHARED_VIEWS = requires(Learner l, goi::Rollout r) { l.act_on(0, nullptr, 0, 0, 0, 0, r); };
    std::vector<float> raw, x, some;
    std::vector<float> noise; // four a world, as `Ppo::sample` keeps them; empty when draws are all fresh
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
        float *last = noise.empty() ? nullptr : &noise[size_t(from) * 4];
        if constexpr (SHARED_VIEWS) {
            ppo.act_on(part, env.raw(), VIEW_STRIDE, step, from, n, r, last);
        } else {
            const size_t at = size_t(step) * size_t(r.envs);
            const float *seen = pack(env, r.envs);
            ppo.observe(seen, r.envs), ppo.normalise(seen, r.envs, &r.x[at * VIEW]);
            ppo.act(&r.x[at * VIEW], r.envs, &r.action[at * 2], &r.logp[at], &r.value[at], false, last);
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
    std::deque<std::pair<int, Kept>> kept;    // bin and state of new starts
    std::vector<std::pair<int, float>> tried; // bin a practice began in, and 1 if it succeeded
    std::vector<std::pair<int, float>> late;  // the same, and the actions it lost to the climb
    std::vector<std::pair<int, bool>> splits; // each one covered, and whether as quickly as the quickest human
    std::vector<std::pair<float, int>> whole; // how far a climb from the level start got, and its actions if it won
    std::vector<b2Vec2> moves, pots;          // of the fastest win
    Reward::Sums paid{};                      // by kind
    double sim = 0, covered = 0;
    int wins = 0, broken = 0, lost = 0, ended = 0;
};

// a climb for tools/play to replay: its moves, one a frame, and the pot after every action
inline void write_replay(const std::string &path, const std::vector<b2Vec2> &moves, const std::vector<b2Vec2> &pot) {
    std::vector<b2Vec2> frames;
    for (const b2Vec2 &m : moves) {
        frames.insert(frames.end(), HOLD, m);
    }
    for (const auto &[name, all] :
         {std::pair{path + ".moves", &std::as_const(frames)}, std::pair{path + ".pot", &pot}}) {
        std::FILE *f = std::fopen((name + ".part").c_str(), "wb");
        const bool ok = f != nullptr && std::fwrite(all->data(), sizeof(b2Vec2), all->size(), f) == all->size();
        if (f == nullptr || std::fclose(f) != 0 || !ok || std::rename((name + ".part").c_str(), name.c_str()) != 0) {
            throw std::runtime_error("cannot write " + name);
        }
    }
}

#include "score.hpp"

inline Teach::Pose pose_of(const float *view) {
    return {view[0], view[1], view[TIP_AT], view[TIP_AT + 1]};
}
inline std::vector<Teach::Pose> poses_of(const Climb &climb) {
    std::vector<Teach::Pose> poses;
    for (size_t at = 0; at < climb.seen.size(); at += VIEW) {
        poses.push_back(pose_of(&climb.seen[at]));
    }
    return poses;
}

template <class Learner> int train(int argc, char **argv) {
    if (argc < 5) {
        return std::puts("usage: train <run dir> <minutes> <worlds> <frames.bin>..."), 2;
    }
    const std::string dir = argv[1];
    double minutes = 0;
    int n = 0;
    Settings::read("<minutes>", argv[2], minutes), Settings::read("<worlds>", argv[3], n);
    std::filesystem::create_directories(dir);
    Captures c(argv + 4);
    Settings set = read_settings();
    set.built(HOLD, MOUSE, VIEW);
    const HumanHand human = human_hand(set);
    const int steps = set.steps, stall = set.stall / HOLD, practice = std::max(1, set.practice / HOLD);
    if (!set.starts.empty() || !set.climb.empty() || !set.teach.empty()) {
        start_at(c, set.clock, set.breath_at);
    }
    Env env(c, n);
    [](auto &e) {
        if constexpr (requires { e.longest; }) {
            // a jammed hammer makes 26 impacts a step or more, 45 ms on an i5, and holds up every other world
            e.longest = 12;
        }
    }(env);
    Starts starts(set);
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
    config.smooth = set.smooth > 0 ? std::exp(-float(HOLD) / 120 / set.smooth) : 0.0f;
    config.halves = set.halves < 0 ? config.halves : set.halves != 0;
    Stages stages(set);
    const std::string state = dir + "/state.txt", best_net = dir + "/best.bin";
    if (resumed && std::filesystem::exists(state)) {
        stages.load(state);
    }
    // a resumed run goes on with new random numbers, not those it began with
    Learner ppo(config, uint64_t(set.seed) + uint64_t(stages.actions));
    if (resumed) {
        ppo.load(net), std::printf("resumed %s after %lld actions\n", net.c_str(), stages.actions);
    }
    if (set.kl_goal > 0 && stages.learning_rate > 0) {
        ppo.config.learning_rate = stages.learning_rate;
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
        starts.own.load(kept, latest, set.lost), std::printf("%d bins of starts\n", starts.own.filled());
    }

    // the level start, seen once so its view is known
    Start first{c.in[0], c.frameIn[0], {}};
    if (c.at[0].first != 0) {
        throw std::runtime_error("the first capture is not the level start");
    }
    std::vector<std::pair<int, const Start *>> restart;
    restart.reserve(size_t(n));
    for (int t = 0; t < n; ++t) {
        restart.push_back({t, &first});
    }
    env.restore(restart), env.step(0), first.v = env.views()[0];
    Eyes<Learner> eyes;
    if (set.smooth > 0) {
        eyes.noise.resize(size_t(n) * 4);
    }
    std::printf("seed %d\n", set.seed);
    std::printf("start: progress %.1f, %d inputs, %zu parameters\n", double(first.v.progress), VIEW, ppo.params.size());

    std::vector<int> age(static_cast<size_t>(n)), startBin(size_t(n), -1);
    std::vector<float> startAt(size_t(n), first.v.progress);
    std::vector<char> ended(static_cast<size_t>(n)); // 1 won, 2 broken, 3 fell or lost the route, 0 goes on
    std::vector<char> fromStart(size_t(n), 1), won(static_cast<size_t>(n));
    std::vector<float> best(size_t(n), first.v.progress), after(static_cast<size_t>(n));
    std::deque<float> reached;                 // furthest progress of the last episodes that began at the level start
    std::deque<int> climbs;                    // actions each of the last full climbs took to finish, 0 if it did not
    std::vector<char> staggered(size_t(n), 1); // begun part-way through its clock, so its time means nothing
    // the fastest climb from the level start is kept as best.moves and best.pot
    std::vector<std::vector<b2Vec2>> moves(static_cast<size_t>(n)), pots(static_cast<size_t>(n));
    const std::string fastest = dir + "/best";
    size_t record = std::filesystem::exists(fastest + ".pot")
                        ? std::filesystem::file_size(fastest + ".pot") / sizeof(b2Vec2)
                        : size_t(EPISODE) + 1;
    // CLIMB: its states are starts too, and the sections where the net loses most time to it get the most practice
    Reward reward(set, float(HOLD) / 120, ppo.config.gamma);
    Climb known;
    const std::vector<float> &pace = starts.pace;
    if (!set.climb.empty()) {
        known = follow(c, first, set.climb, human, nullptr), starts.pace = known.reached, starts.add(known);
        std::printf("racing a climb of %.2f s\n", double(pace.back()) * HOLD / 120.0);
        reward.cost = 0.3f * reward.second;
    }
    if (starts.along) {
        std::istringstream names(set.starts);
        for (std::string name; names >> name;) {
            starts.add(follow(c, first, name, human, reward.map.get(), false));
        }
        std::printf("practising from %d parts of %zu known climbs\n", starts.known.filled(), starts.climbs.size());
    }
    const auto vary = [&] {
        const float kept = starts.vary(env, reward.map.get(), ppo.rng, std::pow(MORE, float(stages.varied)));
        std::printf("%.0f%% of varied starts kept\n", 100 * double(kept));
    };
    if (set.run_up > 0) {
        vary();
    }
    if (set.imitate != 0) {
        ppo.demonstrate(known.seen, known.action, set.imitate);
    }
    std::vector<Reward::Try> tries(static_cast<size_t>(n));
    std::vector<char> timed(size_t(n), 0);
    std::vector<int> still(size_t(n), 0); // actions since the last new ground
    std::vector<int> clock(size_t(n), 0); // the game's frame
    // what the net has learnt of the teachers is kept across resumes
    Teach teach(reward.split);
    const std::string taught = dir + "/taught.txt";
    {
        std::istringstream names(set.teach);
        for (std::string name; names >> name;) {
            teach.add(poses_of(follow(c, first, name, human, nullptr)), reward.second, *reward.map);
        }
        teach.resume(taught);
    }
    const auto pull = [&](const View &v, const Reward::Try &t) {
        return set.pose_pay * teach.near(pose_of(v.v), t.last);
    };
    // each world keeps its share of the route, so worlds that share a warp meet the same terrain and branches
    const auto share = [&](int t) { return t % env.each; };
    const auto begin_at = [&](int t, int old, std::mt19937_64 &rng,
                              std::vector<std::pair<int, const Start *>> &restart) {
        const size_t i = size_t(t);
        const float place = (float(share(t)) + std::uniform_real_distribution<float>()(rng)) / float(env.each);
        const auto [b, kept] = starts.pick(place, rng);
        const Start *from = kept ? &kept->start : &first;
        startBin[i] = b;
        moves[i].clear(), pots[i].clear();
        startAt[i] = best[i] = from->v.progress, age[i] = old, still[i] = 0, fromStart[i] = from == &first,
        timed[i] = old != 0, clock[i] = from->f.frame;
        tries[i] = kept ? Reward::begin(kept->left)
                        : reward.begin(from->v.v[0], from->v.v[1], from->v.v[SPEED_AT], from->v.v[SPEED_AT + 1]);
        tries[i].pose = pull(from->v, tries[i]);
        restart.push_back({t, from});
    };
    // staggered ages, so the cut-offs do not all land in one rollout
    const auto begin_all = [&] {
        restart.clear(), starts.weigh();
        for (int t = 0; t < n; ++t) {
            const bool practises = starts.total > 0 && float(share(t)) >= starts.whole_climbs * float(env.each);
            begin_at(t, int(ppo.rng() % (practises ? practice : EPISODE)), ppo.rng, restart), staggered[size_t(t)] = 1;
        }
        env.restore(restart);
    };
    begin_all();
    const auto save = [&] {
        ppo.save(net), starts.own.save(kept);
        if (!teach.runs.empty()) {
            std::ofstream file(taught);
            for (const float met : teach.met) {
                file << met << '\n';
            }
            if (!file.flush()) {
                throw std::runtime_error("cannot write " + taught);
            }
        }
        stages.learning_rate = ppo.config.learning_rate, stages.save(state);
    };
    // the reward of the stage the run is in
    const auto price = [&] {
        if (known.states.empty()) {
            reward.cost = stages.cost() * reward.second;
        }
        reward.fast_pay = stages.fast_pay();
        ppo.config.entropy = stages.entropy();
    };
    price();
    long long &actions = stages.actions;
    const std::string columns =
        "round,s,actions,start50,start90,start100,bins,top,wins,broken,reward,vloss,kl,std,lost,updates,sim_s,"
        "rollout_s,round_s,finished,fastest_s,median_s,actions_per_s,pace,tries,ground,time,split,pose,fall,win,"
        "learning_rate,time_cost";
    Table log(dir + "/log.csv", columns, 2, actions);
    std::string stretches = "actions";
    for (int b = 0; b < BINS_KEPT; b += STRETCH) {
        stretches += "," + std::to_string(b * int(BIN));
    }
    Table success(dir + "/success.csv", stretches, 0, actions);
    Table tested(dir + "/tests.csv", "actions,finished,fastest_s,median_s,reached,verdict", 0, actions);
    const auto keep = [&] {
        if (stages.keep_due()) {
            std::filesystem::create_directories(dir + "/nets");
            ppo.save(dir + "/nets/" + std::to_string(actions) + ".bin"), stages.kept = actions;
        }
    };
    if (!actions) {
        keep();
    }
    std::puts(columns.c_str());
    using Clock = std::chrono::steady_clock;
    const auto seconds = [](Clock::time_point a) { return std::chrono::duration<double>(Clock::now() - a).count(); };
    const Clock::time_point began = Clock::now();
    const double before = stages.seconds; // of training when this start of the run began
    goi::Rollout r(steps, n, ppo.config);
    std::vector<Part> hauls(size_t(env.parts()));
    std::vector<std::mt19937_64> rngs; // one a part
    rngs.reserve(hauls.size());
    while (rngs.size() < hauls.size()) {
        rngs.emplace_back(ppo.rng());
    }
    // `touch <run dir>/STOP` ends a run cleanly, and a run that is done leaves one itself
    const std::string stop = dir + "/STOP";
    while (seconds(began) < minutes * 60 && !std::filesystem::exists(stop)) {
        const Clock::time_point turn = Clock::now();
        // each part plays its rollout at its own pace, so the others keep the GPU busy while one waits
        // the archive, the success rates and the record hold still until every part is done
        std::mutex copies; // the env's saves and restores share buffers
        starts.weigh();
        const auto roll = [&](int part) {
            const int from = part * env.each, to = std::min(n, from + env.each);
            Part &haul = hauls[size_t(part)];
            std::mt19937_64 &rng = rngs[size_t(part)];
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
                    std::array a = {r.action[(at + size_t(t)) * 2], r.action[(at + size_t(t)) * 2 + 1]};
                    if (!eyes.noise.empty()) {
                        a[0] += eyes.noise[size_t(t) * 4 + 1], a[1] += eyes.noise[size_t(t) * 4 + 3];
                    }
                    env.mouse()[t] = human.move(env.hands() + size_t(t) * HAND, human.wanted(a.data(), MOUSE), HOLD);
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
                    // where the action was taken, not where it led
                    trial.slow = teach.slow(trial.last);
                    r.eager[at + i] = 1 + set.slow_entropy * trial.slow;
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
                    const float ground =
                        reward.map
                            ? reward.pace_pay * human_s + (higher ? set.metre_pay * (v.progress - best[i]) : 0.0f)
                        : !higher      ? 0.0f
                        : pace.empty() ? 0.1f * (v.progress - best[i])
                                       : 1.5f * reward.second * (starts.pace_at(v.progress) - starts.pace_at(best[i]));
                    haul.covered += double(human_s / reward.second);
                    const bool fresh = reward.map ? !bad && !gone && trial.best < left : higher;
                    still[i] = fresh ? 0 : still[i] + 1;
                    const bool stalled = !bad && !finished && !floating && still[i] >= stall;
                    if (higher) {
                        best[i] = v.progress;
                    }
                    if (!pace.empty() && startBin[i] >= 0 && !timed[i] && best[i] > startAt[i] + set.gain) {
                        timed[i] = 1;
                        haul.late.emplace_back(startBin[i], float(age[i] + 1) - starts.pace_at(best[i]) +
                                                                starts.pace_at(startAt[i]));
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
                                haul.lost += gone, haul.ended += over,
                                ended[i] = char(bad                       ? 2
                                                : gone || fell || stalled ? 3
                                                : finished                ? 1
                                                                          : 0);
                    if (!ended[i] && (over || s + 1 == steps)) {
                        asked.push_back(t);
                    }
                    const float speed = std::hypot(v.v[SPEED_AT], v.v[SPEED_AT + 1]);
                    const int b = int(v.progress / BIN);
                    // only new ground is kept, or worlds stuck in a trap would fill its bin
                    if (!over && fresh && (floating || speed < set.kept_speed) && b >= 0 && b < BINS_KEPT &&
                        clock[i] < latest) {
                        const int left = PER_BIN - int(starts.own.bin[size_t(b)].size());
                        // each part fills its share of the room left
                        const bool room = added[size_t(b)] * env.parts() < left;
                        if ((!room && rng() % 256) || !starts.near_known(v, reward.map ? &trial.off : nullptr)) {
                            continue;
                        }
                        added[size_t(b)]++,
                            keepers.push_back({t, &haul.kept.emplace_back(b, Kept{{}, trial.last}).second.start});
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
                                           : ended[i] == 3 ? reward.hopeless(tries[i])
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
                    begin_at(t, 0, rng, restart), staggered[i] = 0;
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
        long tries = 0;
        Reward::Sums paid{};
        for (size_t part = 0; part < hauls.size(); ++part) {
            Part &p = hauls[part];
            simTime += p.sim / env.parts(), covered += p.covered;
            stages.wins += p.wins, stages.broken += p.broken, stages.lost += p.lost, tries += p.ended;
            for (size_t k = 0; k < paid.size(); ++k) {
                paid[k] += p.paid[k];
            }
            for (const auto &[b, matched] : p.splits) {
                teach.learned(b, matched);
            }
            for (auto &[b, start] : p.kept) {
                auto &keep = starts.own.bin[size_t(b)];
                if (keep.size() < PER_BIN) {
                    keep.push_back(start);
                } else {
                    keep[rngs[part]() % PER_BIN] = start;
                }
            }
            for (const auto &[b, success] : p.tried) {
                starts.rate[size_t(b)] += 0.01f * (success - starts.rate[size_t(b)]);
            }
            for (const auto &[b, late] : p.late) {
                starts.behind[size_t(b)] += 0.01f * (late - starts.behind[size_t(b)]);
            }
            for (const auto &[top, took] : p.whole) {
                reached.push_back(top), climbs.push_back(took);
            }
            if (!p.moves.empty() && p.moves.size() < record) {
                record = p.moves.size(), write_replay(fastest, p.moves, p.pots);
            }
            p = {};
        }
        reached.erase(reached.begin(), reached.end() - std::min<long>(500, long(reached.size())));
        climbs.erase(climbs.begin(), climbs.end() - std::min<long>(2000, long(climbs.size())));
        actions += static_cast<long long>(n) * steps;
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
        stages.seconds = before + seconds(began);
        std::vector<float> sorted(reached.begin(), reached.end());
        std::sort(sorted.begin(), sorted.end());
        const auto quantile = [&](double q) {
            return sorted.empty() ? 0.0f : sorted[size_t(q * double(sorted.size() - 1))];
        };
        int top = 0;
        for (int b = 0; b < BINS_KEPT; ++b) {
            if (!starts.own.bin[size_t(b)].empty()) {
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
        char line[600];
        std::snprintf(line, sizeof line,
                      "%d,%.0f,%lld,%.1f,%.1f,%.1f,%d,%.0f,%d,%d,%.4f,%.4f,%.4f,%.2f,%d,%d,%.1f,%.1f,%.1f,%.3f,%.2f,%."
                      "2f,%.0f,%.4f,%ld",
                      stages.round, stages.seconds, actions, double(quantile(0.5)), double(quantile(0.9)),
                      double(quantile(1)), starts.own.filled(), double(float(top) * BIN), stages.wins, stages.broken,
                      std::accumulate(paid.begin(), paid.end(), 0.0) / double(r.reward.size()), double(u.value_loss),
                      double(u.kl), std::exp(double(u.log_std)), stages.lost, u.updates, simTime, rollout, whole,
                      climbs.empty() ? 0.0 : double(times.size()) / double(climbs.size()), climb(0), climb(0.5),
                      double(n) * steps / whole, covered / double(r.reward.size()), tries);
        std::string row = line;
        char more[32];
        // the parts of the reward add up to it
        for (const double part : paid) {
            std::snprintf(more, sizeof more, ",%.5f", part / double(r.reward.size())), row += more;
        }
        std::snprintf(more, sizeof more, ",%.2e", double(ppo.config.learning_rate)), row += more;
        std::snprintf(more, sizeof more, ",%.3f", double(reward.cost / reward.second)), row += more;
        std::puts(row.c_str()), std::fflush(stdout), log.add(row);
        const bool tenth = ++stages.round % 10 == 0;
        if (tenth) {
            success.add(std::to_string(actions) + starts.success());
        }
        if (stages.check_due() && climbs.size() >= 500) {
            const int stage = stages.stage;
            stages.check(float(times.size()) / float(climbs.size())), price();
            if (stage != stages.stage) {
                std::printf("enough climbs finish: on to speed after %lld actions\n", actions);
            }
        }
        if (stages.test_due()) {
            const Clock::time_point start = Clock::now();
            const Score got = [&] {
                Env test(c, set.test_worlds);
                return score(ppo, test, first, human).at.back();
            }();
            const float far = got.far.empty() ? 0.0f : got.far[got.far.size() / 2];
            const int verdict = stages.test(float(got.finished()), float(got.seconds(0.5)), far);
            const char *what[] = {"no better", "the best net so far", "far behind the best net: back to that one",
                                  "no better for long: more varied starts", "no better for long: done"};
            const char *names[] = {"same", "best", "back", "vary", "stop"};
            std::printf("test after %lld actions: finished %.1f%%, fastest %.2f s, median %.2f s, the rest reached "
                        "%.0f m, took %.0f s; %s\n",
                        actions, 100 * got.finished(), got.seconds(0), got.seconds(0.5), double(far), seconds(start),
                        what[verdict]);
            std::snprintf(line, sizeof line, "%lld,%.3f,%.2f,%.2f,%.0f,%s", actions, got.finished(), got.seconds(0),
                          got.seconds(0.5), double(far), names[verdict]);
            tested.add(line);
            if (verdict == Stages::BEST) {
                ppo.save(best_net);
            } else if (verdict == Stages::BACK) {
                ppo.load(best_net), price(), climbs.clear();
            } else if (verdict == Stages::VARY && set.run_up > 0) {
                vary(), begin_all();
            } else if (verdict == Stages::STOP) {
                std::ofstream file(stop);
            }
            save(), std::fflush(stdout);
        }
        keep();
        if (tenth) {
            save();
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
    save();
    return 0;
}

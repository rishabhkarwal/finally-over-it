// what the trainer pays on every game step of finished climbs, for tools/rewards to draw
// usage: rewards <run dir> <start.bin> <out dir> <climb.moves>...
// the settings and what the net has learned come from the run; a run with AUTO is priced as at the end of its ramp
#include <filesystem>
#include <fstream>
#include <future>
#include <iterator>
#include <sstream>
#include <string>
#include <Box2D/Dynamics/Contacts/b2Contact.h>
#include "cpu_env.hpp"
#include "ppo.hpp"
#include "train.hpp"

static std::string stem(const std::string &path) {
    return std::filesystem::path(path).stem().string();
}

static void price(const Reward &reward, const Settings &set, const Teach &teach, const Start &first, const Climb &climb,
                  const std::string &path) {
    const auto pull = [&](const View &v, const Reward::Try &t) {
        return set.pose_pay * teach.near(pose_of(v.v), t.last);
    };
    Reward::Try t = reward.begin(first.v.v[0], first.v.v[1], first.v.v[SPEED_AT], first.v.v[SPEED_AT + 1]);
    t.pose = pull(first.v, t);
    float best = first.v.progress;
    int still = 0;
    Reward::Sums sums{};
    std::ofstream out(path);
    out.precision(9);
    out << "s,x,y,route,off_route,off_path,left,human,unpaid,ground,metres,time,split,pose,win,total,owed,ends\n";
    const size_t n = climb.states.size();
    const bool won = n < climb.moves.size();
    for (size_t s = 0; s < n + size_t(won); ++s) {
        const bool finished = s == n; // the winning step has no state of its own
        const View &v = climb.states[std::min(s, n - 1)].start.v;
        const float *p = v.v, left = t.best;
        const Reward::Sums was = sums;
        t.slow = teach.slow(t.last);
        const float human = reward.climbed(t, p[0], p[1], p[SPEED_AT], p[SPEED_AT + 1], finished);
        // the rules of the trainer's own loop, except that the climb goes on after them
        const bool floating = p[1] > ZONE_Y, playing = !finished && !floating;
        const bool gone = playing && v.offRoute > set.lost && t.off >= std::min(set.lost, reward.map->box[3]);
        const bool fell = playing && v.progress < best - set.fall;
        const bool higher = !finished && !gone && v.progress > best;
        still = !gone && t.best < left ? 0 : still + 1;
        const bool stalled = playing && still >= set.stall / HOLD;
        const float metres = higher ? set.metre_pay * (v.progress - best) : 0.0f,
                    ground = reward.pace_pay * human + metres;
        best = higher ? v.progress : best;
        const float total = reward.pay(t, ground, human, pull(v, t), finished, false, finished, sums).total;
        const auto paid = [&](int kind) { return sums[size_t(kind)] - was[size_t(kind)]; };
        out << float(s + 1) * reward.second << ',' << p[0] << ',' << p[1] << ',' << best << ',' << v.offRoute << ','
            << t.off << ',' << t.best << ',' << human << ',' << left - t.best - human << ',' << reward.pace_pay * human
            << ',' << metres << ',' << paid(Reward::TIME) << ',' << paid(Reward::SPLIT) << ',' << paid(Reward::POSE)
            << ',' << paid(Reward::WIN) << ',' << total << ',' << t.owed << ','
            << (gone      ? "gone"
                : fell    ? "fell"
                : stalled ? "stalled"
                          : "-")
            << '\n';
    }
    if (!out.flush()) {
        throw std::runtime_error("cannot write " + path);
    }
}

static int rewards(int argc, char **argv) {
    if (argc < 5) {
        return std::puts("usage: rewards <run dir> <start.bin> <out dir> <climb.moves>..."), 2;
    }
    const std::string run = argv[1], folder = argv[3];
    Settings set;
    set.load(run + "/settings.txt"), set.environment();
    if (set.paths.empty()) {
        throw std::runtime_error("the run has no PATHS, so its reward follows no human");
    }
    char *files[] = {argv[2], nullptr};
    Captures c(files);
    start_at(c, set.clock, set.breath_at);
    Env env(c, 64);
    Start first{c.in[0], c.frameIn[0], {}};
    env.restore({{0, &first}}), env.step(0), first.v = env.views()[0];

    const float second = float(HOLD) / 120;
    Reward reward(set, second, std::pow(set.ppo.gamma, float(HOLD) / 4));
    if (set.auto_run != 0) {
        reward.cost = set.fast_cost * second;
    }
    const HumanHand hand = human_hand(set);
    Teach teach(reward.split);
    std::istringstream list(set.teach);
    std::vector<std::string> names{std::istream_iterator<std::string>(list), {}};
    const size_t teachers = names.size();
    names.insert(names.end(), argv + 4, argv + argc);
    std::vector<std::future<Climb>> played;
    played.reserve(names.size());
    for (size_t k = 0; k < names.size(); ++k) {
        played.push_back(
            std::async(std::launch::async, [&, k] { return follow(c, first, names[k], hand, nullptr, k < teachers); }));
    }
    for (size_t k = 0; k < teachers; ++k) {
        teach.add(poses_of(played[k].get()), second, *reward.map);
    }
    teach.resume(run + "/taught.txt");
    for (size_t k = teachers; k < names.size(); ++k) {
        price(reward, set, teach, first, played[k].get(), folder + "/" + stem(names[k]) + ".csv");
    }
    return 0;
}

int main(int argc, char **argv) {
    try {
        return rewards(argc, argv);
    } catch (const std::exception &e) {
        return std::fprintf(stderr, "%s\n", e.what()), 1;
    }
}

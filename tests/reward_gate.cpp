// the reward pays what was agreed on real climbs, and standing, circling and falling all lose
// usage: reward_gate <paths.bin> <folder of climbs>...
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <limits>
#include "reward.hpp"
#include "teach.hpp"

using Pot = std::array<float, 2>;
constexpr float SECOND = 1.0f / 60;

static int failed = 0;
static void check(bool ok, const std::string &what) {
    failed += ok ? 0 : 1;
    std::printf("%s: %s\n", ok ? "ok" : "FAILED", what.c_str());
}

// the pot 60 times a second, up to the win
static std::vector<Pot> read(const std::filesystem::path &file) {
    std::vector<Pot> pot(std::filesystem::file_size(file) / sizeof(Pot)), even;
    std::FILE *f = std::fopen(file.c_str(), "rb");
    if (f == nullptr || std::fread(pot.data(), sizeof(Pot), pot.size(), f) != pot.size()) {
        throw std::runtime_error("cannot read " + file.string());
    }
    std::fclose(f);
    std::filesystem::path moves = file;
    const float step =
        float(pot.size()) / (float(std::filesystem::file_size(moves.replace_extension(".moves"))) / 8) * 120 * SECOND;
    float at = 0;
    while (size_t(at) + 1 < pot.size()) {
        const size_t k = size_t(at);
        const float u = at - float(k);
        even.push_back({pot[k][0] * (1 - u) + pot[k + 1][0] * u, pot[k][1] * (1 - u) + pot[k + 1][1] * u});
        if (even.back()[1] >= 467.0f) {
            break;
        }
        at += step;
    }
    return even;
}

struct Score {
    Reward::Sums sums{};
    double discounted = 0, total = 0;
    float most = 0, banked = 0; // the most one step paid before the last, and human seconds banked
};
enum End : std::uint8_t { WON, FELL, CUT };
// what a try along `pot` is paid; `value` is what a cut try could still expect
static Score play(const Reward &reward, const std::vector<Pot> &pot, End end) {
    Score s;
    double worth = 1;
    Reward::Try t = reward.begin(pot[0][0], pot[0][1], 0, 0);
    const float first = t.best;
    for (size_t k = 1; k < pot.size(); ++k) {
        const bool over = k + 1 == pot.size();
        const float vx = (pot[k][0] - pot[k - 1][0]) / SECOND, vy = (pot[k][1] - pot[k - 1][1]) / SECOND;
        const float human = reward.climbed(t, pot[k][0], pot[k][1], vx, vy, over && end == WON);
        const float paid =
            reward.pay(t, reward.pace_pay * human, human, 0.0f, over && end == WON, over && end == FELL, over, s.sums)
                .total;
        s.discounted += worth * double(paid), s.total += double(paid), worth *= double(reward.gamma);
        s.most = over ? s.most : std::max(s.most, paid);
    }
    s.discounted += end == FELL ? worth * double(reward.hopeless(t)) : 0;
    s.banked = first - t.best;
    return s;
}

int main(int argc, char **argv) {
    if (argc < 3 || !std::filesystem::exists(argv[1])) {
        std::puts("no map of paths, skipped");
        return 77;
    }
    Settings set;
    set.paths = argv[1], set.pace_pay = 1.5f, set.fall_pay = 2.0f;
    std::vector<std::pair<std::string, std::vector<Pot>>> climbs;
    std::vector<Pot> pot; // the quickest the map was made from
    for (int k = 2; k < argc; ++k) {
        for (const auto &file : std::filesystem::directory_iterator(argv[k])) {
            if (file.path().extension() == ".pot") {
                climbs.emplace_back(file.path().stem().string(), read(file.path()));
                if (k == 2 && (pot.empty() || climbs.back().second.size() < pot.size())) {
                    pot = climbs.back().second;
                }
            }
        }
    }
    std::sort(climbs.begin(), climbs.end(), [](auto &a, auto &b) { return a.second.size() > b.second.size(); });
    for (const bool fast : {false, true}) {
        set.time_cost = fast ? 1.0f : 0.3f, set.fast_pay = fast ? 1.5f : 0.0f;
        const Reward reward(set, SECOND, std::sqrt(0.995f));
        std::printf("%s stage\n", fast ? "fast" : "finish");
        double before = -std::numeric_limits<double>::infinity();
        for (const auto &[name, path] : climbs) {
            const Score s = play(reward, path, WON);
            const float took = float(path.size() - 1) * SECOND;
            const double want = double(1.5f * s.banked - set.time_cost * took) + s.sums[Reward::SPLIT] + 5;
            char line[200];
            std::snprintf(line, sizeof line,
                          "%s: %.2f s, sum %.1f of %.1f (speed %.1f), from the start %.1f, %.2f most in a step",
                          name.c_str(), double(took), s.total, want, s.sums[Reward::SPLIT], s.discounted,
                          double(s.most));
            // the rest is ground further than `wide` from every path
            check(s.total > 0 && s.total < want + 0.1 && s.total > want - 5 && s.most <= set.most_pay, line);
            // two alike may swap, since speed is paid by the split; a climb that leaves the paths loses ground too
            if (s.total > want - 1) {
                check(!fast || s.total > before - 1, "a quicker climb earns more where speed counts");
                before = std::max(before, s.total);
            }
        }
        const auto &climb = climbs.front().second;
        for (const size_t at : {size_t(0), climb.size() / 4, climb.size() / 2, climb.size() * 3 / 4}) {
            std::vector<Pot> stand(1200, climb[at]), circle,
                fall(climb.begin() + long(at), climb.begin() + long(at) + 60);
            for (int k = 0; k < 1200; ++k) {
                const float turn = float(k) * 0.05f;
                circle.push_back({climb[at][0] + 0.7f * std::sin(turn), climb[at][1] + 0.7f - 0.7f * std::cos(turn)});
            }
            for (int k = 0; k < 120; ++k) {
                fall.push_back({fall.back()[0], fall.back()[1] - 0.2f});
            }
            const double stood = play(reward, stand, FELL).discounted, circled = play(reward, circle, FELL).discounted,
                         fell = play(reward, fall, FELL).discounted,
                         went = play(reward, {climb.begin() + long(at), climb.end()}, WON).discounted;
            char line[200];
            std::snprintf(line, sizeof line, "from %.1f s: stand %.1f, circle %.1f, fall %.1f, climb on %.1f",
                          double(at) * double(SECOND), stood, circled, fell, went);
            check(stood < 0 && circled < 0 && fell < 0 && went > std::max({stood, circled, fell}) + 1, line);
        }
    }

    // a teacher's pose is worth 1 in its place, less with the hammer elsewhere, and nothing once the split is learnt
    const Reward reward(set, SECOND, std::sqrt(0.995f));
    std::vector<Teach::Pose> poses;
    poses.reserve(pot.size());
    for (const Pot &p : pot) {
        poses.push_back({p[0], p[1], 1.0f, 2.0f});
    }
    Teach teach(reward.split);
    teach.add(poses, SECOND, *reward.map);
    float last = reward.map->whole, least = 1, away = 0;
    std::vector<float> lefts(pot.size());
    for (size_t k = 1; k < pot.size(); ++k) {
        last = reward.map
                   ->at(pot[k][0], pot[k][1], (pot[k][0] - pot[k - 1][0]) / SECOND,
                        (pot[k][1] - pot[k - 1][1]) / SECOND, last)
                   .left;
        lefts[k] = last;
        least = std::min(least, teach.near(poses[k], last));
        away = std::max(away, teach.near({pot[k][0], pot[k][1], 1.0f, 3.0f}, last));
    }
    check(least > 0.6f && away < 0.4f,
          "a teacher's own pose pulls at least " + std::to_string(least) + ", 1 m off at most " + std::to_string(away));
    // one learnt split in the middle of the climb: its teacher is let go and taken up again smoothly
    std::ranges::fill(teach.met, 0.0f);
    teach.met[teach.met.size() / 2] = 1;
    float jump = 0, before = 1, low = 1;
    for (size_t k = 1; k < pot.size(); ++k) {
        const float pull = teach.near(poses[k], lefts[k]);
        jump = std::max(jump, std::abs(pull - before)), before = pull, low = std::min(low, pull);
    }
    check(low < 0.1f && jump < 0.3f,
          "a learnt split lets go to " + std::to_string(low) + ", by at most " + std::to_string(jump) + " a step");
    for (size_t b = 0; b < teach.met.size(); ++b) {
        for (int k = 0; k < 2000; ++k) {
            teach.learned(int(b), true);
        }
    }
    check(teach.near(poses.back(), last) == 0.0f, "learnt splits let go");

    // whatever the poses, a potential gives back all it paid
    Reward::Try t{.pose = 0.4f};
    Reward::Sums sums{};
    double worth = 1, shaped = 0;
    for (int k = 0; k < 500; ++k) {
        const float pose = 0.5f * std::abs(std::sin(float(k)));
        shaped += worth * double(reward.pay(t, 0, 0, pose, false, k == 499, k == 499, sums).total + reward.cost);
        worth *= double(reward.gamma);
    }
    shaped += worth / double(reward.gamma) * 2;
    check(std::abs(shaped + 0.4) < 1e-3, "poses add up to minus where they began: " + std::to_string(shaped));

    // a slow split charges more, yet getting through it beats standing still, which beats falling
    Settings dear = set;
    dear.slow_cost = 1, dear.time_cost = 1;
    const Reward paying(dear, SECOND, std::sqrt(0.995f));
    Reward::Try slow = Reward::begin(40), quick = slow;
    slow.slow = 1;
    const auto step = [&](Reward::Try &at, float human) {
        return paying.pay(at, paying.pace_pay * human, human, 0, false, false, false, sums).total;
    };
    const double charged = sums[Reward::TIME];
    const float still = step(slow, 0), cheap = step(quick, 0), moving = step(slow, SECOND);
    check(std::abs(still - 2 * cheap) < 1e-6f, "SLOW_COST 1 doubles the charge where the net is always slow");
    check(std::abs(sums[Reward::TIME] - charged - double(2 * still + cheap)) < 1e-6, "the log adds the dearer charge");
    check(moving > cheap, "going through a slow split at a human's pace beats waiting before it");
    check(std::abs(paying.hopeless(slow) - still / (1 - paying.gamma)) < 1e-3f, "being stuck costs what waiting does");
    return failed > 0 ? 1 : 0;
}

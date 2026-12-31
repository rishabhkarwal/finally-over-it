// a run left alone goes on to speed, keeps its best net, goes back, varies more, stops, and resumes where it was
#include <cstdio>
#include <filesystem>
#include <functional>
#include <sstream>
#include "stages.hpp"

namespace {
int failed = 0;
void check(bool ok, const std::string &what) {
    if (!ok) {
        std::fprintf(stderr, "stages_gate: %s\n", what.c_str()), failed = 1;
    }
}
struct Seen {
    long long fast = 0, stop = 0; // million actions at which it happened, 0 if never
    std::vector<int> verdicts;
    std::vector<float> costs, pushes;
    std::string last;
};
struct Test {
    float share, median, reached;
};
std::string text_of(Stages &s, const std::string &path) {
    s.save(path);
    std::stringstream text;
    text << std::ifstream(path).rdbuf();
    return text.str();
}
// made-up scores over million actions; with `restart`, a new run reads the state back every 10 million
Seen play(const Settings &set, const std::function<float(double)> &share, const std::function<Test(int)> &test,
          bool restart, const std::string &path) {
    auto stages = std::make_unique<Stages>(set);
    Seen seen;
    for (long long m = 1; m <= 20000 && seen.stop == 0; ++m) {
        stages->actions += Stages::MILLION;
        if (stages->check_due()) {
            stages->check(share(double(m)));
            seen.costs.push_back(stages->cost()), seen.pushes.push_back(stages->entropy());
            if (stages->stage == Stages::FAST && seen.fast == 0) {
                seen.fast = m;
            }
        }
        if (stages->test_due()) {
            const Test t = test(int(seen.verdicts.size()));
            seen.verdicts.push_back(stages->test(t.share, t.median, t.reached));
            seen.stop = seen.verdicts.back() == Stages::STOP ? m : 0;
        }
        if (restart && m % 10 == 0) {
            stages->save(path), stages = std::make_unique<Stages>(set), stages->load(path);
        }
    }
    seen.last = text_of(*stages, path);
    return seen;
}
} // namespace

int main() {
    const auto dir = std::filesystem::temp_directory_path() / "goi_stages_gate";
    std::filesystem::create_directories(dir);
    const std::string path = (dir / "state.txt").string();
    Settings set;
    set.auto_run = 1, set.ppo.entropy = 0.01f, set.time_cost = 0.3f, set.fast_pay = 1.5f;
    // every case must go the same when it is stopped and resumed
    const auto run = [&](const std::function<float(double)> &share, const std::function<Test(int)> &test) {
        const Seen whole = play(set, share, test, false, path), parts = play(set, share, test, true, path);
        check(whole.fast == parts.fast && whole.stop == parts.stop && whole.verdicts == parts.verdicts &&
                  whole.costs == parts.costs && whole.pushes == parts.pushes && whole.last == parts.last,
              "a resumed run goes another way");
        return whole;
    };
    const auto better = [](int k) { return Test{0.9f, 60.0f - 0.2f * float(k), 700}; };

    const Seen rises = run([](double m) { return float(std::min(m / 1000, 0.95)); }, better);
    check(rises.fast == 840, "80% held for three looks starts the fast stage, not " + std::to_string(rises.fast));
    check(rises.costs.front() == 0.3f && rises.costs.back() == 1.0f, "the charge goes from TIME_COST to FAST_COST");
    check(std::is_sorted(rises.costs.begin(), rises.costs.end()), "the charge rises steadily");
    check(rises.pushes[600 / 20 - 2] == 0.01f && rises.pushes[600 / 20 - 1] == 3e-3f && rises.pushes.back() == 3e-3f,
          "ENTROPY becomes LATE_ENTROPY when 60% finish");
    check(rises.costs[840 / 20 + 12] < 0.8f, "the charge takes RAMP actions to rise");
    check(rises.stop == 0, "a net that gets better is never stopped");

    const Seen flat = run([](double m) { return float(std::min(m / 1000, 0.7)); }, better);
    check(flat.fast > 700 && flat.fast <= 1100, "a share stuck at 70% moves on");
    const Seen low = run([](double) { return 0.3f; }, better);
    check(low.fast == 0 && low.costs.back() == 0.3f, "a share stuck at 30% does not");
    const Seen falls = run([](double m) { return m < 2000 ? 0.9f : 0.5f; }, better);
    check(falls.fast > 0 && falls.costs.back() == 0.3f, "the charge eases back when too few finish");

    // the best net comes back after two bad tests, not after one
    const Seen drops = run([](double) { return 0.9f; },
                           [&](int k) { return k == 3 || k == 5 || k == 6 ? Test{0.2f, 60, 300} : better(k); });
    check(drops.verdicts[3] == Stages::NOTHING && drops.verdicts[5] == Stages::NOTHING &&
              drops.verdicts[6] == Stages::BACK && drops.verdicts[7] == Stages::BEST,
          "two bad tests in a row, and no fewer, go back to the best net");

    // luck of a tenth of a second is no progress
    const Seen ends =
        run([](double) { return 0.9f; }, [&](int k) { return Test{0.9f, 50.0f + 0.1f * float(k % 3), 700}; });
    const auto count = [&](int v) { return std::count(ends.verdicts.begin(), ends.verdicts.end(), v); };
    check(ends.stop > 0 && count(Stages::VARY) == Stages::VARIES && count(Stages::STOP) == 1,
          "without gains the starts vary more, then the run stops");

    Stages s(set);
    check(s.merit(0, 0, 100) > s.merit(0, 0, 200) && s.merit(0, 0, 700) > s.merit(0.002f, 79, 0) &&
              s.merit(0.5f, 60, 0) > s.merit(0.8f, 60, 0) && s.merit(0.8f, 60, 0) == s.merit(1, 60, 0) &&
              s.merit(0.8f, 59, 0) < s.merit(1, 60, 0),
          "a win beats none, and past FINISHED only speed counts");
    std::ofstream(path) << "STAGE 1\n";
    bool refused = false;
    try {
        s.load(path);
    } catch (const std::runtime_error &) {
        refused = true;
    }
    check(refused, "accepts half a file");
    set.auto_run = 0;
    check(!s.check_due() && !s.test_due() && s.cost() == 0.3f && s.fast_pay() == 1.5f, "off changes nothing");
    std::filesystem::remove_all(dir);
    return failed;
}

// what a run does by itself: learn to finish, then to be fast; keep its best net, go back to it, vary more, and stop
// everything counts actions, never minutes, so a run does the same on any machine
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include "settings.hpp"

struct Stages {
    enum Stage : std::uint8_t { FINISH, FAST };
    enum Verdict : std::uint8_t { NOTHING, BEST, BACK, VARY, STOP };
    static constexpr float RISE = 0.02f, // of the share that finishes; less is no rise
        BETTER = 0.003f;                 // of the merit; less may be luck, over 512 climbs
    static constexpr int COLLAPSED = 2,  // tests in a row before going back
        VARIES = 2;                      // times it varies more before it stops

    const Settings &set;
    int stage = FINISH;
    long long actions = 0, checked = 0, tested = 0; // done, and at the last check and test
    long long kept = 0;                             // actions when a net was last kept in nets/
    int round = 0;                                  // the next one
    int wins = 0, broken = 0, lost = 0;             // tries, over the whole run
    double seconds = 0;                             // of training, over every time the run was started
    float learning_rate = 0;                        // moves with KL_GOAL; 0 is the setting's
    int held = 0;                                   // checks in a row with enough climbs finished
    float top = 0;                                  // the highest share a check has seen
    int flat = 0;                                   // checks since it rose
    float rise = 0;                                 // how far the charge has gone from TIME_COST to FAST_COST
    float best = 0, best_share = 0, best_rise = 0;  // merit, share and charge of the best net; 0 is none yet
    float mark = 0;                                 // the merit that counted as progress last
    int since = 0, worse = 0;                       // tests since then, and in a row far behind the best
    int varied = 0;                                 // times the starts were made more varied

    explicit Stages(const Settings &set) : set(set) {}

    static constexpr long long MILLION = 1'000'000;
    bool check_due() const { return set.auto_run != 0 && actions - checked >= set.check_every * MILLION; }
    bool test_due() const { return set.auto_run != 0 && actions - tested >= set.test_every * MILLION; }

    // closer together early on, when a net changes fastest
    bool keep_due() const {
        const long long most = set.keep_every * MILLION;
        return most > 0 && (actions == 0 || actions - kept >= std::clamp(actions / 15, most / 5, most));
    }

    float cost() const {
        return set.auto_run != 0 ? set.time_cost + rise * (set.fast_cost - set.time_cost) : set.time_cost;
    }
    // noise finds a way up; once there is one, it only costs climbs
    float entropy() const { return set.auto_run != 0 && top >= set.ease ? set.late_entropy : set.ppo.entropy; }
    float fast_pay() const { return set.auto_run != 0 ? rise * set.fast_pay : set.fast_pay; }

    // the share of the last climbs from the level start that finished
    void check(float share) {
        checked = actions;
        if (stage == FAST) {
            const float step = float(set.check_every) / float(set.ramp);
            rise = std::clamp(rise + (share < set.ease ? -step : step), 0.0f, 1.0f);
            return;
        }
        held = share >= set.finished ? held + 1 : 0;
        flat = share > top + RISE ? 0 : flat + 1, top = flat > 0 ? top : share;
        // a share that stays between the two will not get there without more speed to aim for
        if (held >= set.held || (share >= set.ease && flat >= set.plateau)) {
            stage = FAST, since = 0;
        }
    }

    // lower is better: seconds, more of them when too few climbs finish, and metres short when none does
    float merit(float share, float median, float reached) const {
        return share > 0 ? median / std::clamp(share, 0.002f, set.finished) : 1e5f - 50 * reached;
    }
    Verdict test(float share, float median, float reached) {
        tested = actions;
        const float now = merit(share, median, reached);
        const bool first = best <= 0;
        since = first || now < mark * (1 - BETTER) ? 0 : since + 1, mark = since > 0 ? mark : now;
        if (first || now < best) {
            best = now, best_share = share, best_rise = rise, worse = 0;
            return BEST;
        }
        // while few climbs finish, their share jumps about by itself
        worse = best_share >= set.ease && now > best * set.collapse ? worse + 1 : 0;
        if (since >= set.patience) {
            since = worse = 0;
            return varied++ < VARIES ? VARY : STOP;
        }
        if (worse >= COLLAPSED) {
            worse = 0, rise = best_rise;
            return BACK;
        }
        return NOTHING;
    }

    template <class F> void each(const F &f) {
        f("STAGE", stage), f("ACTIONS", actions), f("CHECKED", checked), f("TESTED", tested), f("KEPT", kept);
        f("ROUND", round), f("WINS", wins), f("BROKEN", broken), f("LOST", lost), f("SECONDS", seconds);
        f("LEARNING_RATE", learning_rate), f("HELD", held), f("TOP", top), f("FLAT", flat), f("RISE", rise);
        f("BEST", best), f("BEST_SHARE", best_share), f("BEST_RISE", best_rise), f("MARK", mark);
        f("SINCE", since), f("WORSE", worse), f("VARIED", varied);
    }
    void save(const std::string &path) {
        std::ofstream file(path + ".part");
        file.precision(17);
        each([&](const char *name, auto &value) { file << name << ' ' << value << '\n'; });
        file.close();
        if (!file || std::rename((path + ".part").c_str(), path.c_str()) != 0) {
            throw std::runtime_error("cannot write " + path);
        }
    }
    void load(const std::string &path) {
        std::ifstream file(path);
        each([&](const char *name, auto &value) {
            if (std::string found; !(file >> found >> value) || found != name) {
                throw std::runtime_error(path + " is damaged: no " + name);
            }
        });
    }
};

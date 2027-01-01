// every number a training run can be given, with its default
// a file holds one `name value` a line; SETTINGS=<file> names it, and an environment variable of the same name wins
#pragma once
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include "ppo.hpp"

struct Settings {
    int seed = -1; // of every random number; -1 picks one, and the run's settings.txt keeps it

    // the learner; a hidden width of 0 is the checkpoint's own, or 256
    goi::PpoConfig ppo{.inputs = 0, .actions = 2, .hidden = 0, .entropy = 3e-3f};
    int halves = -1;      // half-precision products: 1 on, 0 off, -1 whichever is faster on this machine
    int steps = 32;       // actions of each world in a round
    float smooth = 0.0f;  // s over which the noise in the moves fades, so it bends whole swings; 0 draws each afresh
    float kl_goal = 0.0f; // above 0, the learning rate moves by itself to keep a round's KL near it
    std::string teacher;  // another net to copy instead of learning from the reward

    // the game's clock where CLIMB and STARTS were made
    int clock = -1;
    float breath_at = -1.0f;
    std::string climb;    // moves of a known climb to race: ground pays the time that climb took to cover it
    float imitate = 0.0f; // weight of the pull towards what CLIMB did
    std::string drill;    // "<from> <to>": practice keeps to these seconds of CLIMB
    std::string starts;   // moves of known climbs whose states are practised from, without racing them
    float run_up = 0.0f;  // s; above 0, a start plays up to this much of its climb first, with an error in the moves
    float small_error = 0.5f, large_error = 2.0f; // of a move a step, in mouse units; the hand's most is 12
    float exact = 0.2f, large_share = 0.2f;       // of the starts without an error and with the large one
    float whole = -1.0f;     // share of the worlds that climb from the level start; -1 is 1/3 with STARTS, else 1/4
    int seek = 0;            // 1 practises most where success is neither sure nor hopeless, instead of evenly
    float near_path = 5.0f;  // m; with STARTS, own starts are kept this close to its path
    float kept_speed = 6.0f; // m/s; whole climbs arrive moving, so practice must start moving too

    float time_cost = 0.06f; // reward lost a second, without CLIMB
    float win_pay = 5.0f;    // reward for the win
    float fall_pay = 0.0f;   // reward lost once when a fall, or being stuck, ends the try
    std::string paths;       // map of human climbs from tools/paths.py, which the settings down to POSE_PAY need
    float pace_pay = 0.0f;   // reward for each second the quickest human took over new ground, instead of 0.1 a metre
    float wide = 4.0f;       // m from the nearest path with full pay for ground; it falls to 0 at twice that
    float metre_pay = 0.0f;  // reward for each metre of new route on top of that, since a launch is over in little time
    float most_pay = 1.5f;   // the most one action pays for ground and speed; the next ones pay the rest
    float fast_pay = 0.0f;   // reward for each second saved on the quickest human over a split
    int split = 240;         // game steps of that human in a split
    float slow_cost = 0.0f; // times TIME_COST added in a split where no try is as quick as that human, less as more are
    float slow_entropy = 0.0f; // the same for ENTROPY, so the net tries more where it is slow
    std::string teach;         // moves of human climbs whose poses the net is drawn to
    float pose_pay = 0.0f;     // the pull of a teacher's exact pose, which adds up to nothing over a try

    float lost = 10.0f; // m off the route that end a try: the ground right of the mountain reads as s = 194
    float fall = 20.0f; // m below the best that end a try, at the price of never moving again
    float gain = 12.0f; // m of progress that make a practice start a success, as a win does
    int stall = 1200;   // game steps without new ground that end a try as a fall does
    int practice = 800; // game steps before a practice try is cut off

    int auto_run = 0;           // 1 lets the run change its own stage, keep its best net and stop; stages.hpp
    int check_every = 20;       // million actions between looks at the climbs from the level start
    float finished = 0.8f;      // share of them that must finish before speed counts
    int held = 3;               // looks in a row that must find it
    float ease = 0.6f;          // below this share, the charge for time goes back down
    int plateau = 15;           // looks without a rise after which a share between the two is enough
    float late_entropy = 3e-3f; // what ENTROPY becomes once a look has found EASE of them finishing
    float fast_cost = 1.0f;     // what TIME_COST rises to, with FAST_PAY rising from 0 beside it
    int ramp = 500;             // million actions that takes
    int test_every = 250;       // million actions between tests of the net, always on the same luck
    int test_worlds = 2048;     // climbs in a test, a quarter of them with all the net's own noise
    float collapse = 1.25f;     // times the best net's time that sends a run back to that net
    int keep_every = 0;         // million actions between nets kept in nets/, a fifth of that early on; 0 keeps none
    int patience = 6;           // tests without a better net before the starts vary more, and in the end the run stops

    int human = -1;            // the hand's delay in actions; -1 lets the policy move the mouse itself
    float human_ease = 1.0f;   // times the limits of the quickest professionals
    float human_speed = 85.2f; // the hand's top speed, mouse units a step before HUMAN_EASE; 85.2 is 1.8 m/s
    float human_mm = 0.176f;   // of hand for one mouse unit: an 800 DPI mouse at the top of the game's slider

    // fixed when the trainer is built, and 0 in a file that does not say; a net plays only as it was trained
    int hold_frames = 0;
    float mouse_scale = 0.0f;
    int inputs = 0;

    template <class F> void each(const F &f) {
        f("SEED", seed);
        f("HIDDEN", ppo.hidden), f("EPOCHS", ppo.epochs), f("MINIBATCH", ppo.minibatch);
        f("LEARNING_RATE", ppo.learning_rate), f("GAMMA", ppo.gamma), f("LAMBDA", ppo.lambda), f("CLIP", ppo.clip);
        f("ENTROPY", ppo.entropy), f("VALUE_WEIGHT", ppo.value_weight), f("MAX_GRAD_NORM", ppo.max_grad_norm);
        f("TARGET_KL", ppo.target_kl), f("BOUND", ppo.bound), f("HALVES", halves), f("STEPS", steps);
        f("SMOOTH", smooth), f("KL_GOAL", kl_goal), f("TEACHER", teacher);
        f("CLOCK", clock), f("BREATH_AT", breath_at), f("CLIMB", climb), f("IMITATE", imitate), f("DRILL", drill);
        f("STARTS", starts), f("RUN_UP", run_up), f("SMALL_ERROR", small_error), f("LARGE_ERROR", large_error);
        f("EXACT", exact), f("LARGE_SHARE", large_share), f("WHOLE", whole), f("SEEK", seek), f("NEAR_PATH", near_path),
            f("KEPT_SPEED", kept_speed);
        f("TIME_COST", time_cost), f("WIN_PAY", win_pay), f("FALL_PAY", fall_pay);
        f("PATHS", paths), f("PACE_PAY", pace_pay), f("METRE_PAY", metre_pay), f("WIDE", wide), f("MOST_PAY", most_pay);
        f("FAST_PAY", fast_pay), f("SPLIT", split), f("SLOW_COST", slow_cost), f("SLOW_ENTROPY", slow_entropy),
            f("TEACH", teach), f("POSE_PAY", pose_pay);
        f("LOST", lost), f("FALL", fall), f("GAIN", gain), f("STALL", stall), f("PRACTICE", practice);
        f("AUTO", auto_run), f("CHECK_EVERY", check_every), f("FINISHED", finished), f("HELD", held), f("EASE", ease);
        f("PLATEAU", plateau), f("LATE_ENTROPY", late_entropy), f("FAST_COST", fast_cost), f("RAMP", ramp),
            f("TEST_EVERY", test_every);
        f("TEST_WORLDS", test_worlds), f("COLLAPSE", collapse), f("PATIENCE", patience), f("KEEP_EVERY", keep_every);
        f("HUMAN", human), f("HUMAN_EASE", human_ease), f("HUMAN_MM", human_mm), f("HUMAN_SPEED", human_speed);
        f("HOLD_FRAMES", hold_frames), f("MOUSE_SCALE", mouse_scale), f("INPUTS", inputs);
    }

    template <class T> static void read(const std::string &name, const std::string &text, T &to) {
        if constexpr (std::is_same_v<T, std::string>) {
            to = text;
        } else {
            char *end = nullptr;
            errno = 0;
            double x = 0;
            if constexpr (std::is_same_v<T, int>) {
                const long whole = std::strtol(text.c_str(), &end, 10);
                to = int(whole), x = double(whole) - double(to);
            } else if constexpr (std::is_same_v<T, float>) {
                to = std::strtof(text.c_str(), &end), x = double(to);
            } else {
                to = std::strtod(text.c_str(), &end), x = to;
            }
            // x is what an int lost, or the number itself
            if (text.empty() || *end || errno || !std::isfinite(x) || (std::is_same_v<T, int> && x != 0)) {
                throw std::runtime_error(name + " is not a number it can be: " + text);
            }
        }
    }
    void load(const std::string &path) {
        std::ifstream file(path);
        if (!file) {
            throw std::runtime_error("cannot open " + path);
        }
        for (std::string line; std::getline(file, line);) {
            const size_t gap = line.find(' ');
            if (line.empty() || line[0] == '#') {
                continue;
            }
            const std::string name = line.substr(0, gap);
            bool known = false;
            each([&](const char *one, auto &value) {
                if (name == one) {
                    known = true, read(name, gap == std::string::npos ? "" : line.substr(gap + 1), value);
                }
            });
            if (!known) {
                throw std::runtime_error(
                    std::string(path).append(" sets ").append(name).append(", which is no setting"));
            }
        }
    }
    void environment() {
        each([](const char *name, auto &value) {
            // an empty variable is one that is not set
            if (const char *text = std::getenv(name); text && *text) {
                read(name, text, value);
            }
        });
        check();
    }
    void check() const {
        const auto need = [](bool ok, const char *what) {
            if (!ok) {
                throw std::runtime_error(what);
            }
        };
        need(ppo.hidden >= 0 && ppo.epochs > 0 && ppo.minibatch > 0 && steps > 0 && split > 0 && stall > 0 &&
                 practice > 0,
             "EPOCHS, MINIBATCH, STEPS, SPLIT, STALL and PRACTICE are above 0, HIDDEN at least 0");
        need(ppo.gamma > 0 && ppo.gamma < 1 && ppo.lambda >= 0 && ppo.lambda <= 1,
             "GAMMA is above 0 and below 1, LAMBDA 0 to 1");
        need(smooth >= 0, "SMOOTH is at least 0");
        need(seed >= -1, "SEED is 0 or above, or -1 for any");
        need(whole <= 1, "WHOLE is a share, at most 1");
        need(climb.empty() || starts.empty(), "CLIMB already practises from its states; leave out STARTS");
        need((climb.empty() && starts.empty() && teach.empty()) || (clock >= 0 && breath_at >= 0),
             "CLIMB, STARTS and TEACH need the CLOCK and BREATH_AT they were made for");
        need(run_up >= 0 && (run_up == 0 || !starts.empty()), "RUN_UP is at least 0 and needs STARTS");
        need(small_error >= 0 && large_error >= 0 && exact >= 0 && large_share >= 0 && exact + large_share <= 1,
             "SMALL_ERROR and LARGE_ERROR are at least 0, EXACT and LARGE_SHARE shares of at most 1 together");
        need(!climb.empty() || (imitate == 0 && drill.empty()), "IMITATE and DRILL need a CLIMB");
        need(paths.empty() == (pace_pay <= 0) && (!paths.empty() || (fast_pay <= 0 && teach.empty())),
             "PATHS needs a PACE_PAY, and PACE_PAY, FAST_PAY and TEACH need PATHS");
        need(paths.empty() || climb.empty(), "CLIMB pays by its own pace; leave out PATHS");
        need(metre_pay >= 0 && (metre_pay <= 0 || !paths.empty()), "METRE_PAY is at least 0 and needs PATHS");
        need(wide > 0 && most_pay > 0 && fall_pay >= 0, "WIDE and MOST_PAY are above 0, FALL_PAY at least 0");
        need(auto_run == 0 || climb.empty(), "AUTO raises TIME_COST, which CLIMB does not use");
        need(check_every > 0 && test_every > 0 && ramp > 0 && held > 0 && plateau > 0 && patience > 0 &&
                 test_worlds >= 4 && collapse > 1,
             "CHECK_EVERY, TEST_EVERY, RAMP, HELD, PLATEAU and PATIENCE are above 0, TEST_WORLDS at least 4, COLLAPSE "
             "above 1");
        need(keep_every >= 0, "KEEP_EVERY is at least 0");
        need(ease > 0 && ease <= finished && finished <= 1, "EASE is above 0 and at most FINISHED, which is at most 1");
        need(teach.empty() == (pose_pay <= 0), "TEACH and POSE_PAY need each other");
        need(slow_cost >= 0 && slow_entropy >= 0 && ((slow_cost <= 0 && slow_entropy <= 0) || !teach.empty()),
             "SLOW_COST and SLOW_ENTROPY are at least 0 and need TEACH");
        need(slow_cost <= 0 || slow_cost * std::max(time_cost, auto_run != 0 ? fast_cost : 0.0f) < pace_pay,
             "SLOW_COST times the charge for time must stay below PACE_PAY, or standing still beats a slow split");
    }
    // refuse a file made by a trainer that was built another way, then note how this one was built
    void built(int hold, float mouse, int view) {
        if ((hold_frames != 0 && hold_frames != hold) || (mouse_scale != 0 && mouse_scale != mouse) ||
            (inputs != 0 && inputs != view)) {
            throw std::runtime_error("the settings are for HOLD_FRAMES " + std::to_string(hold_frames) +
                                     ", MOUSE_SCALE " + std::to_string(mouse_scale) + " and " + std::to_string(inputs) +
                                     " inputs; this program has " + std::to_string(hold) + ", " +
                                     std::to_string(mouse) + " and " + std::to_string(view));
        }
        hold_frames = hold, mouse_scale = mouse, inputs = view;
    }
    void save(const std::string &path) {
        std::ofstream file(path + ".part");
        file.precision(17);
        each([&](const char *name, auto &value) {
            if constexpr (std::is_same_v<std::decay_t<decltype(value)>, std::string>) {
                if (!value.empty()) {
                    file << name << ' ' << value << '\n';
                }
            } else if constexpr (std::is_same_v<std::decay_t<decltype(value)>, float>) {
                char text[32];
                std::snprintf(text, sizeof text, "%.9g", double(value)), file << name << ' ' << text << '\n';
            } else {
                file << name << ' ' << value << '\n';
            }
        });
        file.close();
        if (!file || std::rename((path + ".part").c_str(), path.c_str()) != 0) {
            throw std::runtime_error("cannot write " + path);
        }
    }
};

// of a training run
inline Settings read_settings() {
    Settings s;
    if (const char *path = std::getenv("SETTINGS"); path != nullptr && *path != 0) {
        s.load(path);
    }
    return s.environment(), s;
}
// of the run that made this net, so it is played as it was trained; an older net has no such file
inline Settings settings_of(const std::string &net) {
    Settings s;
    if (const auto path = std::filesystem::path(net).parent_path() / "settings.txt"; std::filesystem::exists(path)) {
        s.load(path.string());
    }
    return s.environment(), s;
}

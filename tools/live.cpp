// the net plays the real game live: every few physics steps it reads the game's state, runs the net and sets the mouse
// usage: live <ppo.bin> <opening.bin> <port> <level start capture>   GREEDY=1 takes the mean
// HOLD=2 is for a net trained on 60 choices a second; the default is 4, for 30
// PLAN=<script> pauses after the opening while the script finds a climb; the net takes over if the game leaves it
// it writes live_{moves,pot,bodies}.bin to OUT, or run_logs/show: mouse and bodies by step, and the pot by action
#include <string>
#include <arpa/inet.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <thread>
#include <Box2D/Dynamics/Contacts/b2Contact.h>
#include "ppo.hpp"
#include "captures.hpp"
#include "hand.hpp"

constexpr int LOAD_IN = 656, RATE = 120, LONGEST = 100 * RATE;
constexpr float MOUSE = 12.0f, WIN_Y = 467.0f; // as in train.hpp; the zone's top is y 467.6
constexpr int RUN_ON = 2 * RATE;               // steps played past WIN_Y, so that the credits start in the kept climb
struct Body {
    float x, y, degrees, vx, vy, w;
};

class Game {
  public:
    explicit Game(int port) : fd_(socket(AF_INET, SOCK_STREAM, 0)) {
        sockaddr_in at{};
        at.sin_family = AF_INET, at.sin_port = htons(uint16_t(port)), at.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        const int one = 1;
        if (fd_ < 0 || (connect(fd_, reinterpret_cast<sockaddr *>(&at), sizeof at) != 0)) {
            throw std::runtime_error("no game on this port");
        }
        setsockopt(fd_, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        char hello[21]; // magic, version, capture rate, step length, trackpad, sensitivity
        take(hello, sizeof hello);
        if (std::memcmp(hello, "GOI0", 4) != 0) {
            throw std::runtime_error("not a lockstep plugin on this port");
        }
        int count = 0;
        take(&count, 4);
        if (count < CHAIN_BODIES) {
            throw std::runtime_error("the game has too few bodies");
        }
        for (int k = 0, length = 0; k < count; ++k) {
            take(&length, 4), name_.resize(size_t(length)), take(name_.data(), name_.size());
        }
        body.resize(size_t(count));
    }
    ~Game() { close(fd_); }
    Game(const Game &) = delete;
    Game &operator=(const Game &) = delete;
    void step(b2Vec2 mouse) {
        char out[9] = {'S'};
        std::memcpy(out + 1, &mouse, 8);
        give(out, sizeof out), state();
    }
    float breath() {
        float head[9], bone[10];
        int count = 0, length = 0;
        give("N", 1), take(head, sizeof head), take(&count, 4);
        for (int k = 0; k < count; ++k) {
            take(&length, 4), name_.resize(size_t(length)), take(name_.data(), name_.size()), take(bone, sizeof bone);
        }
        return head[2];
    }
    float clock = 0.0f; // Time.time at the last Update
    void begin(const std::string &table) { give("B", 1), text(table); }
    void ghost(const std::string &show, const std::string &record) { give("Z", 1), text(show), text(record); }
    // what the port of the hand animation is checked against: op X, then op N without the bones' names
    void oracle(std::FILE *x, std::FILE *n) {
        std::vector<char> all(body.size() * 104);
        give("X", 1), take(all.data(), all.size()), std::fwrite(all.data(), 1, all.size(), x);
        float head[9], bone[10];
        int count = 0, length = 0;
        give("N", 1), take(head, sizeof head), take(&count, 4), std::fwrite(head, sizeof head, 1, n);
        for (int k = 0; k < count; ++k) {
            take(&length, 4), name_.resize(size_t(length)), take(name_.data(), name_.size()), take(bone, sizeof bone);
            std::fwrite(bone, sizeof bone, 1, n);
            if (!named_) {
                std::printf("bone %d %s\n", k, name_.c_str());
            }
        }
        named_ = true;
    }
    void control(float (&v)[9]) { give("A", 1), take(v, sizeof v); }
    // what the pot and the hammer hold on to; the colliders' names are left out
    void grips(Script (&grip)[SCRIPTS]) {
        give("K", 1);
        for (Script &g : grip) {
            char head[45]; // two pointers, slide, two materials, a pointer, the number of colliders
            take(head, sizeof head), std::memcpy(&g.keys, head + 41, 4);
            g.slide = static_cast<int>(head[16] != 0);
            if (g.keys < 0 || g.keys > KEYS) {
                throw std::runtime_error("the game holds on to more colliders than the simulator can");
            }
            for (int k = 0, at = 0, n = 0; k < g.keys; ++k, at += n) {
                char key[12];
                take(key, sizeof key), std::memcpy(&n, key + 8, 4);
                if (n < 0 || at + n > POINTS) {
                    throw std::runtime_error("the game holds on to more points than the simulator can");
                }
                g.count[k] = uint8(n), take(g.point + at, size_t(n) * sizeof(goi::Vec2));
            }
        }
        int layer = 0;
        take(&layer, sizeof layer);
    }
    std::vector<Body> body; // the first seven are the Player chain, in the order of FrameLevel::chain

  private:
    void text(const std::string &s) {
        const int n = int(s.size());
        give(reinterpret_cast<const char *>(&n), 4), give(s.data(), s.size());
    }
    void state() {
        char head[12];
        take(head, sizeof head), std::memcpy(&clock, head + 4, 4), take(body.data(), body.size() * sizeof(Body));
    }
    void give(const char *p, size_t n) const {
        if (send(fd_, p, n, 0) != ssize_t(n)) {
            throw std::runtime_error("the game closed the connection");
        }
    }
    void take(void *p, size_t n) const {
        if ((n != 0u) && recv(fd_, p, n, MSG_WAITALL) != ssize_t(n)) {
            throw std::runtime_error("the game closed the connection");
        }
    }
    int fd_;
    std::string name_;
    bool named_ = false;
};

void read_game(Game &game, const FrameLevel &fl, World &w, Frame &f) {
    for (int k = 0; k < CHAIN_BODIES; ++k) {
        const Body &from = game.body[size_t(k)];
        WBody &b = w.b[fl.chain[k]];
        const double turn = double(from.degrees) * M_PI / 180;
        b.xf.p.Set(from.x, from.y), b.xf.q.c = float(std::cos(turn)), b.xf.q.s = float(std::sin(turn));
        b.v.Set(from.vx, from.vy), b.w = float(double(from.w) * M_PI / 180);
    }
    float v[9];
    game.control(v);
    f.pc.tip_snapped = v[0] != 0.0f, f.pc.moves_to_skip = int(v[1]), f.pc.wait = v[2], f.pc.hand_speed = v[3];
    f.pc.last_drive = v[4], f.pc.mouse = {v[5], v[6]}, f.pc.anchor = {v[7], v[8]};
    game.grips(f.script);
}

int main(int argc, char **argv) {
    if (argc != 5) {
        return std::puts("usage: live <ppo.bin> <opening.bin> <port> <level start capture>"), 2;
    }
    const char *hold = std::getenv("HOLD"), *out = std::getenv("OUT");
    const std::string show = out != nullptr ? out : "run_logs/show";
    Settings set = settings_of(argv[1]);
    // frames an action; a net from before settings.txt needs it said when it is not 4
    const int HOLD = hold != nullptr ? int(std::strtol(hold, nullptr, 10)) : set.hold_frames != 0 ? set.hold_frames : 4;
    if (HOLD < 1) {
        throw std::runtime_error("HOLD is the number of physics steps an action is held: 2 or 4");
    }
    // a net with fewer inputs than this program ignores the rest
    set.built(HOLD, MOUSE, set.inputs != 0 && set.inputs < VIEW ? set.inputs : VIEW);
    Captures c(argv + 4);
    c.lv.shapes = c.shapes.data(), c.lv.proxy = c.proxy.data(), c.lv.collide = c.collide.data(),
    c.lv.nodes = c.nodes.data(), c.lv.nodeCount = int(c.nodes.size());
    const std::vector<RoutePoint> route = load_route();
    const unsigned seed = std::random_device{}();
    goi::Ppo ppo({.inputs = VIEW, .actions = 2, .hidden = goi::Ppo::width_of(argv[1])}, seed);
    ppo.load(argv[1]);
    std::vector<b2Vec2> opening(LOAD_IN);
    std::FILE *file = std::fopen(argv[2], "rb");
    if ((file == nullptr) || std::fread(opening.data(), sizeof(b2Vec2), LOAD_IN, file) != LOAD_IN) {
        throw std::runtime_error("the opening is missing or short");
    }
    std::fclose(file);

    Game game(std::stoi(argv[3]));
    auto begun = std::chrono::steady_clock::now();
    int steps = 0;
    const auto play = [&](b2Vec2 mouse) {
        game.step(mouse);
        std::this_thread::sleep_until(begun + std::chrono::microseconds(++steps * 1000000LL / RATE));
    };
    for (const b2Vec2 m : opening) {
        play(m);
    }
    std::vector<b2Vec2> plan, planPot;
    if (const char *script = std::getenv("PLAN")) {
        char line[300];
        std::snprintf(line, sizeof line, "bash %s %ld %.9g", script, std::lround(double(game.clock) * RATE),
                      double(game.breath()));
        const auto paused = std::chrono::steady_clock::now();
        std::printf("loaded in; %s\n", line), std::fflush(stdout);
        // PLAN is the user's own script
        if (std::system(line) != 0) { // NOLINT(bugprone-command-processor)
            throw std::runtime_error("no plan");
        }
        begun += std::chrono::steady_clock::now() - paused;
        for (auto [path, to] :
             {std::pair{"run_logs/show/plan_moves.bin", &plan}, std::pair{"run_logs/show/plan_pot.bin", &planPot}}) {
            std::ifstream in(path, std::ios::binary);
            for (b2Vec2 v; in.read(reinterpret_cast<char *>(&v), sizeof v);) {
                to->push_back(v);
            }
        }
    }
    if (plan.size() != planPot.size() * HOLD) {
        throw std::runtime_error("the plan's moves and pot do not match");
    }
    bool planned = !plan.empty();
    std::ifstream splits("run_logs/splits.tsv");
    if (!splits) {
        throw std::runtime_error("run_logs/splits.tsv is missing; run tools/splits.py");
    }
    game.begin({std::istreambuf_iterator<char>(splits), {}});
    const char *ghost = std::getenv("GHOST");
    // in WSL2 the Windows game needs this side's root before a path
    const char *root = std::getenv("GAME_ROOT");
    const auto path = [&](const std::string &file) {
        return (root == nullptr ? "" : root) + std::filesystem::absolute(file).string();
    };
    game.ghost(ghost != nullptr && *ghost != '\0' ? path(ghost) : "", path(show + "/live_ghost.bin"));

    World w = c.in[0];
    Frame f = c.frameIn[0];
    View want, y;
    view(c.lv, c.fl, route.data(), int(route.size()), w, f, want);
    float gap = 0.0f, x[VIEW], a[2], logp, value;
    double thought = 0;
    std::FILE *moves = std::fopen((show + "/live_moves.bin").c_str(), "wb"),
              *pots = std::fopen((show + "/live_pot.bin").c_str(), "wb"),
              *bodies = std::fopen((show + "/live_bodies.bin").c_str(), "wb");
    std::FILE *xs = std::fopen((show + "/live_x.bin").c_str(), "wb"),
              *ns = std::fopen((show + "/live_pose.bin").c_str(), "wb");
    if ((moves == nullptr) || (pots == nullptr) || (bodies == nullptr) || (xs == nullptr) || (ns == nullptr)) {
        throw std::runtime_error("cannot write the climb");
    }
    const long start = std::lround(double(game.clock) * RATE);
    std::printf("game clock %.4f s, frame %ld\n", double(game.clock), start);
    game.oracle(xs, ns);
    float top = 0.0f;
    int won = 0; // the action that got to the top, counted from 1
    const HumanHand human = human_hand(set);
    float held[HAND] = {};
    for (int s = 0; s < LONGEST / HOLD; ++s) {
        const auto t = std::chrono::steady_clock::now();
        read_game(game, c.fl, w, f), view(c.lv, c.fl, route.data(), int(route.size()), w, f, y);
        std::copy_n(held, HAND, &y.v[FIRST_HAND]);
        if (s == 0) {
            for (int k = 0; k < VIEW; ++k) {
                gap = std::max(gap, std::fabs(y.v[k] - want.v[k]));
                if (std::fabs(y.v[k] - want.v[k]) > 1e-3f) {
                    std::printf("input %d is %.9g, not %.9g\n", k, double(y.v[k]), double(want.v[k]));
                }
            }
            std::printf("seed %u; first view differs from the simulator's by at most %.2g over %d inputs\n", seed,
                        double(gap), VIEW),
                std::fflush(stdout);
            // 1.60 and later are up to 0.0066 off; with no graphics 1.5861 starts a frame ahead, 0.0167
            if (gap > 0.02f) {
                throw std::runtime_error("the net would not see what it was trained on");
            }
        }
        ppo.normalise(y.v, 1, x), ppo.act(x, 1, a, &logp, &value, std::getenv("GREEDY") != nullptr);
        thought += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
        const b2Vec2 mouse = planned && size_t(s) < planPot.size() ? plan[size_t(s) * HOLD]
                                                                   : human.move(held, human.wanted(a, MOUSE), HOLD);
        for (int k = 0; k < HOLD; ++k) {
            play(mouse), game.oracle(xs, ns), std::fwrite(&mouse, sizeof mouse, 1, moves),
                std::fwrite(game.body.data(), sizeof(Body), game.body.size(), bodies);
        }
        const Body pot = game.body[1];
        if (planned && size_t(s) < planPot.size() && (pot.x != planPot[size_t(s)].x || pot.y != planPot[size_t(s)].y)) {
            planned = false,
            std::printf("left the plan at action %d: game %.9g %.9g, plan %.9g %.9g\n", s, double(pot.x), double(pot.y),
                        double(planPot[size_t(s)].x), double(planPot[size_t(s)].y));
        }
        std::fwrite(&pot, sizeof(b2Vec2), 1, pots);
        top = std::max(top, pot.y);
        if (s % 150 == 149) {
            std::printf("%5.1f s  pot %7.2f %7.2f\n", double(s + 1) * HOLD / RATE, double(pot.x), double(pot.y)),
                std::fflush(stdout);
        }
        // the tip can leave the zone before the pot, so this can be a few steps later than the real win
        if (won == 0 && pot.y > WIN_Y) {
            won = s + 1;
            std::printf("%s", planned ? "every pot position matched the plan\n" : ""),
                std::printf("won after %.2f s at pot %.2f %.2f; %.2f ms a decision\n", double(won) * HOLD / RATE,
                            double(pot.x), double(pot.y), thought / won);
        }
        if (won != 0 && (s + 1 - won) * HOLD >= RUN_ON) {
            for (int k = 0; k < 15 * RATE; ++k) {
                play(b2Vec2(0.0f, 0.0f));
            }
            if ((std::fclose(moves) != 0) || (std::fclose(pots) != 0) || (std::fclose(bodies) != 0) ||
                (std::fclose(xs) != 0) || (std::fclose(ns) != 0)) {
                throw std::runtime_error("cannot write the climb");
            }
            // the next run overwrites live_*, so every win is kept for REPLAY
            const std::string wins = show + "/wins";
            char file_name[40];
            std::snprintf(file_name, sizeof file_name, "/%.2f_clock%ld", double(won) * HOLD / RATE, start);
            const std::string name = wins + file_name;
            std::filesystem::create_directories(wins);
            for (const auto &[from, to] : {std::pair{"moves.bin", ".moves"}, std::pair{"pot.bin", ".pot"},
                                           std::pair{"ghost.bin", ".ghost"}, std::pair{"ghost.sounds", ".sounds"}}) {
                std::filesystem::copy_file(show + "/live_" + from, name + to,
                                           std::filesystem::copy_options::overwrite_existing);
            }
            std::printf("kept as %s.moves\n", name.c_str());
            return 0;
        }
    }
    std::printf("no win in %d s; highest pot y %.2f; %.2f ms a decision\n", LONGEST / RATE, double(top),
                thought * HOLD / LONGEST);
    return 1;
}

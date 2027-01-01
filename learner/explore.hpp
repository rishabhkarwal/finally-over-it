// looks for faster ways up with no route to follow: keeps the earliest arrival in every cell of the level, starts again
// from any of them and tries moves. A known climb fills the first cells, so an earlier arrival on it is a time saving
// usage: CLOCK= BREATH_AT= explore <ppo.bin> <climb.moves> <out dir> <minutes> <worlds> <frames.bin>...
// PRACTISE="<y from> <y to>" starts only in that part of the level, or from a saving to carry it on up the climb
// WAYS="<way.moves> ..." also fills cells from the savings of earlier runs
// LEG=<actions> changes how long each try is, AVOID keeps the pot out of a part of the level (climb.hpp)
// include the backend's Env, its net and train.hpp first
#pragma once
#include "clock.hpp"
#include "climb.hpp"
#include <algorithm>
#include <sstream>
#include <unordered_map>

constexpr float SPEED = 8.0f;      // the search's 4 m/s would need more cells than fit in memory
constexpr size_t PER_SQUARE = 256; // cells of 27 kB; a full square gives up its latest arrival for an earlier one
constexpr int WORTH = 8;           // actions a saving must be to be written; less can be two states sharing a cell
constexpr int WRITTEN = 12;

struct Node { // a kept state: the moves that led to it from its parent
    int parent, first, count, time;
    b2Vec2 pot;
};
struct Cell {
    int time, node, picks;
    std::unique_ptr<Start> state;
    uint64_t key;
    long step;   // when it was claimed: its state is not on the host before that step ends
    bool pinned; // on the known climb
};
struct Square { // 4 m of the level; all of them get an equal share of the starts, however many cells they hold
    std::vector<Cell *> cells;
    long picks = 0;
    bool open = false; // in the part being practised
};

template <class Learner> int explore_main(int argc, char **argv) {
    if (argc < 7 || !std::getenv("CLOCK") || !std::getenv("BREATH_AT")) {
        return std::puts("usage: CLOCK= BREATH_AT= explore <ppo.bin> <climb.moves> <out dir> <minutes> <worlds> "
                         "<frames.bin>..."),
               2;
    }
    const std::string dir = argv[3];
    const double minutes = std::stod(argv[4]);
    const char *leg_text = std::getenv("LEG");
    const int leg_length = leg_text != nullptr ? std::stoi(leg_text) : 12; // actions tried from a cell before another
    const int n = std::stoi(argv[5]);
    const size_t many = size_t(n);
    std::filesystem::create_directories(dir);
    float low = -b2_maxFloat, high = b2_maxFloat;
    if (const char *part = std::getenv("PRACTISE");
        part != nullptr && (!(std::istringstream(part) >> low >> high) || !(low < high))) {
        throw std::runtime_error("PRACTISE needs two heights, the lower one first");
    }
    Captures c(argv + 6);
    if (c.at[0].first != 0) {
        throw std::runtime_error("the first capture is not the level start");
    }
    start_at(c, std::stoi(std::getenv("CLOCK")), std::stof(std::getenv("BREATH_AT")));
    const auto read_moves = [](const std::string &name) {
        std::vector<b2Vec2> read;
        std::FILE *f = std::fopen(name.c_str(), "rb");
        for (b2Vec2 frame[HOLD]; f && std::fread(frame, sizeof frame, 1, f) == 1;) {
            read.push_back(frame[0]);
        }
        if (!f || read.empty() || std::fclose(f)) {
            throw std::runtime_error("cannot read " + name);
        }
        return read;
    };
    const std::vector<b2Vec2> known = read_moves(argv[2]);
    Settings set = settings_of(argv[1]); // the hand the net trained with, unless the environment says otherwise
    set.built(HOLD, MOUSE, VIEW);
    const HumanHand human = human_hand(set);

    std::vector<Node> nodes;
    std::vector<b2Vec2> moves;
    std::unordered_map<uint64_t, Cell> cells;
    std::unordered_map<int, Square> squares;
    long step = 0;
    // the cell this view belongs in, if it got there first
    const auto claim = [&](const View &v, int time) -> Cell * {
        const uint64_t key = cell_of(v, SPEED);
        auto at = cells.find(key);
        if (at == cells.end()) {
            Square &square = squares[int(std::floor(v.v[0] / 4)) * 4096 + int(std::floor(v.v[1] / 4))];
            const float floor = 4 * std::floor(v.v[1] / 4);
            square.open = floor + 4 > low && floor < high;
            std::vector<Cell *> &all = square.cells;
            size_t place = all.size();
            if (place >= PER_SQUARE) {
                int latest = time;
                for (size_t k = 0; k < all.size(); ++k) {
                    if (!all[k]->pinned && all[k]->step != step && all[k]->time > latest) {
                        latest = all[k]->time, place = k;
                    }
                }
                if (place == all.size()) {
                    return nullptr;
                }
                cells.erase(all[place]->key);
            } else {
                all.push_back(nullptr);
            }
            at = cells.emplace(key, Cell{time + 1, -1, 0, std::make_unique<Start>(), key, step, false}).first;
            all[place] = &at->second;
        }
        Cell &cell = at->second;
        if (time >= cell.time) {
            return nullptr;
        }
        cell.time = time, cell.picks = 0, cell.step = step;
        return &cell;
    };
    const auto keep = [&](Cell &cell, int parent, const b2Vec2 *with, int count, const View &v) {
        cell.node = int(nodes.size());
        nodes.push_back({parent, int(moves.size()), count, cell.time, b2Vec2(v.v[0], v.v[1])});
        moves.insert(moves.end(), with, with + count);
        return cell.node;
    };

    const Start first{c.in[0], c.frameIn[0], {}};
    std::vector<b2Vec2> path;                       // the known climb's pot after every action
    std::vector<std::pair<uint64_t, int>> on_climb; // its cells and when it reached them
    int best = int(known.size());
    {
        Env env(c, 64);
        std::vector<std::pair<int, const Start *>> all;
        all.reserve(64);
        for (int t = 0; t < 64; ++t) {
            all.push_back({t, &first});
        }
        env.restore(all), env.step(0);
        for (int s = 0, node = -1; s <= best; ++s) {
            const View &v = env.views()[0];
            path.push_back(b2Vec2(v.v[0], v.v[1]));
            if (v.offRoute < 0.0f) {
                best = s; // the file may go on after the win
                break;
            }
            if (ruled_out(v)) {
                throw std::runtime_error("the known climb enters the part to AVOID");
            }
            const uint64_t key = cell_of(v, SPEED);
            Cell *cell = claim(v, s);
            // every state of the climb is a node, so what follows can be told from it
            Cell passing{s, -1, 0, nullptr, 0, 0, false};
            node = keep(cell ? *cell : passing, node, s ? &known[size_t(s) - 1] : nullptr, s ? 1 : 0, v);
            if (cell) {
                env.save({{0, cell->state.get()}}), on_climb.push_back({key, s}), cell->pinned = true;
            }
            if (s < best) {
                hand_at(env.hands(), human, known, size_t(s));
                std::fill_n(env.mouse(), 64, known[size_t(s)]), env.step(HOLD);
            }
        }
        if (env.views()[0].offRoute >= 0.0f) {
            throw std::runtime_error("the known climb does not win");
        }
        std::istringstream names(std::getenv("WAYS") ? std::getenv("WAYS") : "");
        for (std::string name; names >> name;) {
            const std::vector<b2Vec2> way = read_moves(name);
            env.restore(all), env.step(0);
            // the climb's node after s actions is number s, and a way is on the climb until its moves differ
            int node = 0, sooner = 0;
            for (int s = 1; s <= int(way.size()); ++s) {
                const b2Vec2 &move = way[size_t(s) - 1];
                hand_at(env.hands(), human, way, size_t(s) - 1);
                std::fill_n(env.mouse(), 64, move), env.step(HOLD);
                const View &v = env.views()[0];
                if (v.offRoute < 0.0f || env.overflow()[0] || ruled_out(v)) {
                    break;
                }
                if (node == s - 1 && s < best && move == known[size_t(s) - 1]) {
                    node = s;
                    continue;
                }
                Cell *cell = claim(v, s);
                Cell passing{s, -1, 0, nullptr, 0, 0, false};
                node = keep(cell ? *cell : passing, node, &move, 1, v);
                if (cell) {
                    env.save({{0, cell->state.get()}}), ++sooner;
                }
            }
            std::printf("%s reaches %d cells sooner\n", name.c_str(), sooner);
        }
    }
    const int seeds = best; // the nodes of the known climb come first
    std::printf("the known climb wins after %d actions and fills %zu cells\n", best, on_climb.size());

    const auto moves_to = [&](int node) {
        std::vector<int> line;
        for (int k = node; k >= 0; k = nodes[size_t(k)].parent) {
            line.push_back(k);
        }
        std::vector<b2Vec2> all;
        for (size_t k = line.size(); k-- > 0;) {
            const Node &at = nodes[size_t(line[k])];
            all.insert(all.end(), moves.begin() + at.first, moves.begin() + at.first + at.count);
        }
        return all;
    };
    struct Saving {
        int node, actions, left, back; // left and back: when the known climb was left and when it reached this cell
        float away;                    // the furthest the pot went from the known climb
    };
    const auto savings = [&] {
        std::vector<Saving> all;
        for (const auto &[key, time] : on_climb) {
            const Cell &cell = cells.at(key);
            if (time - cell.time < WORTH) {
                continue;
            }
            Saving s{cell.node, time - cell.time, 0, time, 0.0f};
            int k = cell.node;
            for (; k >= seeds; k = nodes[size_t(k)].parent) {
                float near = b2_maxFloat;
                for (const b2Vec2 &p : path) {
                    near = std::min(near, b2Distance(p, nodes[size_t(k)].pot));
                }
                s.away = std::max(s.away, near);
            }
            s.left = nodes[size_t(k)].time, all.push_back(s);
        }
        // the most different ways first, then the largest savings
        std::sort(all.begin(), all.end(), [](const Saving &p, const Saving &q) {
            return std::pair(int(p.away), p.actions) > std::pair(int(q.away), q.actions);
        });
        return all;
    };

    Env env(c, n);
    std::mt19937 rng(std::random_device{}());
    Learner ppo({.inputs = VIEW, .actions = 2, .hidden = goi::Ppo::width_of(argv[1])}, rng());
    ppo.load(argv[1]);
    std::vector<float> raw(many * VIEW), x(raw.size()), a(many * 2), logp(many), value(many);
    std::vector<int> node(many), time(many), kind(many);
    std::vector<b2Vec2> push(many), since(many * size_t(leg_length));
    std::vector<int> count(many, 0);
    std::vector<char> carry(many, 0), dead(many, 0);
    std::normal_distribution<float> normal;
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
    const auto began = std::chrono::steady_clock::now();
    const auto elapsed = [&] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count() / 60;
    };
    double told = 0;
    long tried = 0, kept = 0, broken = 0;
    int wins = 0;
    std::vector<b2Vec2> won; // the fastest climb not yet written
    View ended;
    double wrote = 0;
    const auto write_win = [&] {
        write_climb(c, won, ended, (dir + "/win.moves").c_str(), (dir + "/win.pot").c_str());
        std::printf("%6.1f min: wrote the climb of %zu actions; repeated bit for bit\n", elapsed(), won.size());
        std::fflush(stdout);
        won.clear(), wrote = elapsed();
    };
    while (elapsed() < minutes) {
        // a world that has just claimed a cell goes on from it, the others start from another one
        std::vector<Square *> square;
        std::vector<double> up_to;
        for (auto &[key, s] : squares) {
            if (s.open) {
                square.push_back(&s);
                up_to.push_back((up_to.empty() ? 0.0 : up_to.back()) + 1 / std::sqrt(1.0 + double(s.picks)));
            }
        }
        if (square.empty()) {
            throw std::runtime_error("the climb never enters the part to practise");
        }
        std::vector<Cell *> ahead;
        for (const auto &[key, was] : on_climb) {
            if (Cell &cell = cells.at(key); cell.time < was) {
                ahead.push_back(&cell);
            }
        }
        std::vector<std::pair<int, const Start *>> restart;
        for (size_t t = 0; t < many; ++t) {
            // a quarter play as the net does, a quarter are pushed off it, the rest never ask it: it knows one route
            kind[t] = int(rng() % 4), push[t] = b2Vec2(3 * normal(rng), 3 * normal(rng));
            if (carry[t]) {
                carry[t] = 0;
                continue;
            }
            const size_t k =
                size_t(std::lower_bound(up_to.begin(), up_to.end(), uniform(rng) * up_to.back()) - up_to.begin());
            // a quarter of the starts carry a saving on up the climb
            const bool lead = !ahead.empty() && rng() % 4 == 0;
            Square &s = *square[std::min(k, square.size() - 1)];
            const std::vector<Cell *> &among = lead ? ahead : s.cells;
            Cell *p = among[rng() % among.size()], *q = among[rng() % among.size()];
            Cell &from = p->picks < q->picks ? *p : *q;
            ++from.picks, s.picks += !lead;
            restart.push_back({int(t), from.state.get()}), node[t] = from.node, time[t] = from.time, count[t] = 0,
                                                           dead[t] = 0;
        }
        env.restore(restart);
        for (int leg = 0; leg < leg_length; ++leg) {
            for (size_t t = 0; t < many; ++t) {
                std::memcpy(&raw[t * VIEW], env.views()[t].v, VIEW * sizeof(float));
            }
            ppo.normalise(raw.data(), n, x.data()), ppo.act(x.data(), n, a.data(), logp.data(), value.data());
            for (size_t t = 0; t < many; ++t) {
                b2Vec2 m(a[2 * t], a[2 * t + 1]);
                if (kind[t] == 1) {
                    m += 0.3f * push[t];
                } else if (kind[t] >= 2) {
                    // a held move, or one that turns now and then
                    if (kind[t] == 3 && rng() % 3 == 0) {
                        push[t] = b2Vec2(3 * normal(rng), 3 * normal(rng));
                    }
                    m = push[t];
                }
                const float want[2] = {m.x, m.y};
                env.mouse()[t] = human.move(env.hands() + t * HAND, human.wanted(want, MOUSE), HOLD);
                if (!dead[t]) {
                    since[t * size_t(leg_length) + size_t(count[t]++)] = env.mouse()[t];
                }
            }
            env.step(HOLD), tried += n, ++step;
            std::vector<std::pair<int, Start *>> keepers;
            for (size_t t = 0; t < many; ++t) {
                const View &v = env.views()[t];
                carry[t] = 0;
                if (dead[t]) {
                    continue;
                }
                ++time[t];
                const bool bad = env.overflow()[t] || !std::isfinite(v.progress);
                broken += bad;
                if (bad || ruled_out(v) || time[t] >= best) {
                    dead[t] = 1;
                    continue;
                }
                if (v.offRoute < 0.0f) {
                    dead[t] = 1, best = time[t], ++wins;
                    won = moves_to(node[t]), ended = v;
                    won.insert(won.end(), &since[t * size_t(leg_length)], &since[t * size_t(leg_length)] + count[t]);
                    std::printf("%6.1f min: won after %d actions, %.2f s\n", elapsed(), best, best * HOLD / 120.0);
                    std::fflush(stdout);
                    continue;
                }
                if (Cell *cell = claim(v, time[t])) {
                    node[t] = keep(*cell, node[t], &since[t * size_t(leg_length)], count[t], v), count[t] = 0;
                    keepers.push_back({int(t), cell->state.get()}), carry[t] = 1, ++kept;
                }
            }
            env.save(keepers);
        }
        // playing a climb again takes up to a minute, and most gain a step or two on the last
        if (!won.empty() && elapsed() - wrote > 5) {
            write_win();
        }
        if (elapsed() - told > 2 || elapsed() >= minutes) {
            told = elapsed();
            const std::vector<Saving> all = savings();
            int most = 0, apart = 0;
            for (const Saving &s : all) {
                most = std::max(most, s.actions), apart += s.away > 3.0f;
            }
            std::printf(
                "%6.1f min: %ld actions, %zu cells in %zu squares, %ld kept, %ld broken; %zu of the climb's %zu "
                "cells sooner, by up to %.2f s, %d of them 3 m or more off it\n",
                told, tried, cells.size(), squares.size(), kept, broken, all.size(), on_climb.size(),
                most * HOLD / 120.0, apart);
            std::fflush(stdout);
        }
    }

    if (!won.empty()) {
        write_win();
    }

    // every cell's place and time, for a map
    std::FILE *map = std::fopen((dir + "/map.bin").c_str(), "wb");
    for (const auto &[key, cell] : cells) {
        const Node &at = nodes[size_t(cell.node)];
        const float row[3] = {at.pot.x, at.pot.y, float(cell.time)};
        if (!map || std::fwrite(row, sizeof row, 1, map) != 1) {
            throw std::runtime_error("cannot write the map");
        }
    }
    if (!map || std::fclose(map)) {
        throw std::runtime_error("cannot write the map");
    }
    std::vector<Saving> shown;
    for (const Saving &s : savings()) {
        // one of each way: another that leaves and rejoins the climb within a second of it is the same
        const bool seen = std::any_of(shown.begin(), shown.end(), [&](const Saving &q) {
            return std::abs(q.left - s.left) < 120 / HOLD && std::abs(q.back - s.back) < 120 / HOLD;
        });
        if (seen || shown.size() == WRITTEN) {
            continue;
        }
        const std::string name = dir + "/way" + std::to_string(shown.size());
        const b2Vec2 from = path[size_t(s.left)], to = path[size_t(s.back)];
        for (const auto &[key, cell] : cells) {
            if (cell.node == s.node) {
                write_climb(c, moves_to(s.node), cell.state->v, (name + ".moves").c_str(), (name + ".pot").c_str());
            }
        }
        std::printf("way%zu: leaves at %.2f s (%.0f, %.0f), back at %.2f s (%.0f, %.0f), %.2f s sooner, up to %.1f m "
                    "away; repeated bit for bit\n",
                    shown.size(), s.left * HOLD / 120.0, double(from.x), double(from.y), s.back * HOLD / 120.0,
                    double(to.x), double(to.y), s.actions * HOLD / 120.0, double(s.away));
        shown.push_back(s);
    }
    std::printf("%d faster climbs; best %.2f s\n", wins, best * HOLD / 120.0);
    return 0;
}

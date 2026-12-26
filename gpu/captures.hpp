// the frame captures that frame_world_gate.cpp writes: one level, then pairs of worlds a span of frames apart
#pragma once
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>
#include "view.hpp"
inline std::vector<RoutePoint> load_route() {
    std::vector<RoutePoint> route(119);
    std::FILE *f = std::fopen("recs/route.bin", "rb");
    if (!f || std::fread(route.data(), sizeof(RoutePoint), route.size(), f) != route.size()) {
        std::puts("recs/route.bin: missing or short"), std::exit(1);
    }
    std::fclose(f);
    return route;
}
// read from the game: Breathe's normalised time as the climb starts, and the frames until the opening's animation ends
constexpr float32 BREATH = 4.83817768f;
constexpr int OPENING = 80;
struct Case {
    int pattern, first;
};
struct Start {
    World w;
    Frame f;
    View v;
};
struct Captures {
    Level lv;
    FrameLevel fl;
    std::vector<char> shapes;
    std::vector<ProxyInfo> proxy;
    std::vector<uint32> collide;
    std::vector<TerrainNode> nodes;
    std::vector<uint16> collider;
    std::vector<FrameCollider> info;
    std::vector<float32> crane;
    std::vector<goi::HubAnimation> hand = goi::load_animation("recs/hub/hub.bin");
    std::vector<goi::Breath> breath;
    std::vector<Case> at;
    std::vector<World> in, want;
    std::vector<Frame> frameIn, frameWant;

    explicit Captures(char **files) {
        for (; *files; ++files) {
            std::FILE *f = std::fopen(*files, "rb");
            if (!f) {
                std::perror(*files), std::exit(1);
            }
            const auto need = [&](bool ok) {
                if (!ok) {
                    std::printf("%s: short file or other sizes\n", *files), std::exit(1);
                }
            };
            const auto all = [&](auto &v, size_t n) {
                v.resize(n), need(std::fread(v.data(), sizeof v[0], n, f) == n);
            };
            const auto one = [&](auto &v) { need(std::fread(&v, sizeof v, 1, f) == 1); };
            int h[4];
            one(h), need(h[2] == sizeof(World) && h[3] == sizeof(Level));
            one(lv), all(shapes, size_t(h[0]) * SHAPE_BYTES), all(proxy, h[0]), all(collide, h[0]), all(nodes, h[1]);
            one(h), need(h[2] == sizeof(Frame) && h[3] == sizeof(FrameLevel));
            one(fl), all(collider, proxy.size()), all(info, h[0]), all(crane, h[1]);
            Case c;
            while (std::fread(&c, sizeof c, 1, f) == 1) {
                at.push_back(c);
                one(in.emplace_back()), one(frameIn.emplace_back()), one(want.emplace_back()),
                    one(frameWant.emplace_back());
            }
            std::fclose(f);
        }
        const long start = frameIn.at(0).frame;
        breath = goi::breath_table(hand[0], start, BREATH, long(crane.size()), fl.dt);
        fl.hand = {hand.data(), breath.data(), start + OPENING};
    }
};

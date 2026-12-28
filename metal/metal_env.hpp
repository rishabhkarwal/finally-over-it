// many worlds on the Apple GPU: hold a mouse delta for some frames each, then observe
// worlds and frames sit in unified memory, so a state is saved or restored by copying it while no step runs
#pragma once
#include <array>
#include <cstring>
#include <stdexcept>
#include "captures.hpp"
#include "metal.hpp"

struct Env {
    struct Stage {
        const char *name;
        id<MTLComputePipelineState> p;
        int threads, plan;
        double ms;
    };
    static constexpr int GROUP = 32, WORLD_BINS = 2 * (2 + (FC + 1) * (FC + 1) + Any::C + 1);
    int n, each; // worlds in all and in each part
    Gpu g{slurp("build/goi.metal")};
    std::vector<id<MTLBuffer>> level, bound;
    std::vector<Stage> stages;
    id<MTLComputePipelineState> look;
    bool timed = std::getenv("STAGES");
    double ms = 0;

    std::vector<RoutePoint> route = load_route();
    std::vector<float> hand;

    Env(const Captures &c, int count) : n(count), each(count), hand(size_t(count) * HAND) {
        Level lv = c.lv;
        FrameLevel fl = c.fl;
        // the level holds GPU addresses where the host's holds pointers
        const auto point = [&](auto &field, const auto &v) {
            id<MTLBuffer> b = [g.device newBufferWithBytes:v.data()
                                                    length:v.size() * sizeof v[0]
                                                   options:MTLResourceStorageModeShared];
            const uint64_t address = b.gpuAddress;
            level.push_back(b), std::memcpy(&field, &address, 8);
        };
        point(lv.shapes, c.shapes), point(lv.proxy, c.proxy), point(lv.collide, c.collide), point(lv.nodes, c.nodes);
        point(fl.collider, c.collider), point(fl.info, c.info), point(fl.craneX, c.crane),
            point(fl.hand.animation, c.hand), point(fl.hand.breath, c.breath);
        const size_t N = size_t(n), other = N + 64, slots = 4 * N + 2 * other;
        // in the order of SHARED in pipeline.metal
        for (const size_t bytes : {sizeof(World) * N,
                                   sizeof(Frame) * N,
                                   sizeof lv,
                                   sizeof fl,
                                   8 * N,
                                   sizeof(Islands) * N,
                                   4 * WB * N,
                                   size_t(4 * WORLD_BINS),
                                   4 * (slots + other),
                                   sizeof(FullWorld) * slots,
                                   sizeof(AnyWorld) * other,
                                   size_t(64),
                                   size_t(4),
                                   sizeof(Middle) * other,
                                   4 * (other + 1),
                                   4 * N,
                                   sizeof(Observation) * N,
                                   4 * N,
                                   route.size() * sizeof(RoutePoint),
                                   sizeof(View) * N}) {
            bound.push_back(g.buffer(bytes));
            if (!bound.back()) {
                throw std::runtime_error("Env: no memory for " + std::to_string(bytes) + " bytes; use fewer worlds");
            }
        }
        std::memcpy(bound[2].contents, &lv, sizeof lv), std::memcpy(bound[3].contents, &fl, sizeof fl),
            std::memcpy(bound[12].contents, &n, 4),
            std::memcpy(bound[18].contents, route.data(), route.size() * sizeof(RoutePoint));
        check_sizes();
        const std::array<std::pair<const char *, int>, 11> order{{{"begin", -1},
                                                                  {"plan", -1},
                                                                  {"sort_islands", -1},
                                                                  {"solve_free", 0},
                                                                  {"solve_arm", 1},
                                                                  {"chain_init", 2},
                                                                  {"chain_velocity", 2},
                                                                  {"position_first", 2},
                                                                  {"position_rest", 2},
                                                                  {"solve_rest", 3},
                                                                  {"finish", -1}}};
        for (const auto &[name, plan] : order) {
            stages.push_back({name, g.pipeline(name), std::strcmp(name, "plan") ? n : 1, plan, 0});
        }
        look = g.pipeline("look");
    }
    template <class T> T *buffer(int k) const { return static_cast<T *>(bound[size_t(k)].contents); }
    World *worlds() const { return buffer<World>(0); }
    Frame *frames() const { return buffer<Frame>(1); }
    b2Vec2 *mouse() const { return buffer<b2Vec2>(4); }
    float *hands() { return hand.data(); }              // HAND floats a world, copied into its view
    uint32 *hold() const { return buffer<uint32>(15); } // frames to hold the mouse delta; 0 leaves a world as it is
    const Observation *seen() const { return buffer<Observation>(16); }
    const View *views() const { return buffer<View>(19); }
    const float *raw() const { return views()->v; }
    const uint32 *overflow() const {
        return buffer<uint32>(17);
    } // not 0: the world is wrong from here and must be restored

    int parts() const { return 1; }
    void step(int, int frames) { step(frames); }
    void step(int frames) { std::fill_n(hold(), n, uint32(frames)), step(); }
    void restore(const std::vector<std::pair<int, const Start *>> &list) {
        for (const auto &[t, s] : list) {
            worlds()[t] = s->w, frames()[t] = s->f, buffer<View>(19)[t] = s->v;
            std::copy_n(&s->v.v[FIRST_HAND], HAND, &hand[size_t(t) * HAND]);
        }
    }
    void save(const std::vector<std::pair<int, Start *>> &list) {
        for (const auto &[t, s] : list) {
            *s = {worlds()[t], frames()[t], views()[t]};
        }
    }
    void step() {
        uint32 most = 0;
        for (int t = 0; t < n; ++t) {
            most = std::max(most, hold()[t]);
        }
        id<MTLCommandBuffer> cb = [g.queue commandBuffer];
        for (uint32 frame = 0; frame < most; ++frame) {
            for (Stage &s : stages) {
                encode(cb, s.p, s.threads, s.plan, frame);
                if (timed) {
                    s.ms += run(cb), cb = [g.queue commandBuffer];
                }
            }
        }
        encode(cb, look, n, -1, 0);
        run(cb);
        for (int t = 0; t < n; ++t) {
            std::copy_n(&hand[size_t(t) * HAND], HAND, &buffer<View>(19)[t].v[FIRST_HAND]);
        }
    }

  private:
    void encode(id<MTLCommandBuffer> cb, id<MTLComputePipelineState> p, int threads, int plan, uint32 frame) const {
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p];
        for (size_t k = 0; k < bound.size(); ++k) {
            [e setBuffer:bound[k] offset:0 atIndex:k];
        }
        const uint32 points = uint32(route.size());
        [e setBytes:&frame length:4 atIndex:bound.size()], [e setBytes:&points length:4 atIndex:bound.size() + 1];
        for (id<MTLBuffer> b : level) {
            [e useResource:b usage:MTLResourceUsageRead];
        }
        const MTLSize group = MTLSizeMake(GROUP, 1, 1);
        if (plan < 0) {
            [e dispatchThreads:MTLSizeMake(NSUInteger(threads), 1, 1) threadsPerThreadgroup:group];
        } else {
            [e dispatchThreadgroupsWithIndirectBuffer:bound[11]
                                 indirectBufferOffset:NSUInteger(16 * plan)
                                threadsPerThreadgroup:group];
        }
        [e endEncoding];
    }
    double run(id<MTLCommandBuffer> cb) {
        [cb commit], [cb waitUntilCompleted];
        if (cb.error) {
            throw std::runtime_error(cb.error.localizedDescription.UTF8String);
        }
        const double took = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
        ms += took;
        return took;
    }
    void check_sizes() {
        const uint32 mine[] = {sizeof(World),       sizeof(Frame),     sizeof(Level),       sizeof(FrameLevel),
                               SHAPE_BYTES,         sizeof(ProxyInfo), sizeof(TerrainNode), sizeof(FrameCollider),
                               sizeof(Islands),     sizeof(FullWorld), sizeof(AnyWorld),    sizeof(Middle),
                               sizeof(Observation), WORLD_BINS,        sizeof(View)};
        id<MTLBuffer> out = g.buffer(sizeof mine);
        id<MTLCommandBuffer> cb = [g.queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:g.pipeline("sizes")], [e setBuffer:out offset:0 atIndex:0];
        [e dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)], [e endEncoding], run(cb);
        ms = 0;
        if (std::memcmp(out.contents, mine, sizeof mine)) {
            throw std::runtime_error("Env: the GPU lays out a struct differently from the CPU");
        }
    }
};

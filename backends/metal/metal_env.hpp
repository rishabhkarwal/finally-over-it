// many worlds on the Apple GPU: hold a mouse delta for some frames each, then observe
// worlds and frames sit in unified memory, so a state is saved or restored by copying it while no step runs,
// and the processor's cores can step some of the worlds at the same time
#pragma once
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include "captures.hpp"
#include "cores.hpp"
#include "metal.hpp"

// makes this thread round subnormals to 0, as the GPU does, so a world goes the same way on either
class FlushSubnormals {
  public:
    FlushSubnormals() { __builtin_arm_wsr64("fpcr", before_ | 1ull << 24); }
    ~FlushSubnormals() { __builtin_arm_wsr64("fpcr", before_); }
    FlushSubnormals(const FlushSubnormals &) = delete;
    FlushSubnormals &operator=(const FlushSubnormals &) = delete;

  private:
    uint64_t before_ = __builtin_arm_rsr64("fpcr");
};

#ifdef SURE
constexpr const char *SHADERS = "build/goi_sure.metal";
#else
constexpr const char *SHADERS = "build/goi.metal";
#endif

struct Env {
    struct Stage {
        const char *name;
        id<MTLComputePipelineState> p;
        int plan;
        double ms;
    };
    static constexpr int CORES = -2; // the plan of the stage that the processor runs
    static constexpr int GROUP = 32, WORLD_BINS = 2 * (2 + (FC + 1) * (FC + 1) + Any::C + 1);
    int n, each; // worlds in all and in each part
    Gpu g{slurp(SHADERS)};
    std::vector<id<MTLBuffer>> level, bound;
    std::vector<Stage> stages;
    id<MTLComputePipelineState> look;
    bool timed = std::getenv("STAGES");
    double ms = 0;

    std::vector<RoutePoint> route = load_route();
    std::vector<float> hand;

    double share = std::getenv("SHARE") ? std::atof(std::getenv("SHARE")) : -1; // of the worlds, the GPU's; -1 finds it

    Env(const Captures &c, int count)
        : n(count), each(count), hand(size_t(count) * HAND), cores_(c, count), split_(share < 0 ? 0.5 : share) {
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
                                   size_t(16 * 6),
                                   size_t(4),
                                   sizeof(Middle) * other,
                                   4 * (other + 1),
                                   4 * N,
                                   sizeof(Observation) * N,
                                   4 * N,
                                   route.size() * sizeof(RoutePoint),
                                   sizeof(View) * N,
                                   4 * (2 + 6 * N)}) {
            bound.push_back(g.buffer(bytes));
            if (!bound.back()) {
                throw std::runtime_error("Env: no memory for " + std::to_string(bytes) + " bytes; use fewer worlds");
            }
        }
        std::memcpy(bound[2].contents, &lv, sizeof lv), std::memcpy(bound[3].contents, &fl, sizeof fl),
            std::memcpy(bound[18].contents, route.data(), route.size() * sizeof(RoutePoint));
        check_sizes();
        const std::array<std::pair<const char *, int>, 16> order{{{"begin", -1},
                                                                  {"plan", -1},
                                                                  {"sort_islands", -1},
                                                                  {"solve_free", 0},
                                                                  {"solve_arm", 1},
                                                                  {"chain_init", 2},
                                                                  {"chain_velocity", 2},
                                                                  {"position_first", 2},
                                                                  {"plan_late", -1},
                                                                  {"position_rest", 4},
                                                                  {"solve_rest", 3},
                                                                  {"finish", -1},
                                                                  {"plan_late", -1},
                                                                  {"impact_times", 5},
                                                                  {"impacts", CORES},
                                                                  {"tail", -1}}};
        for (const auto &[name, plan] : order) {
            stages.push_back({name, plan == CORES ? nil : g.pipeline(name), plan, 0});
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
    // the GPU takes the first worlds and the cores the rest, split so that both finish together
    void step(int frames) {
        const int on_gpu = std::min(n, int(std::lround(split_ * n / GROUP)) * GROUP);
        id<MTLCommandBuffer> cb = nil;
        if (on_gpu > 0) {
            std::fill_n(hold(), on_gpu, uint32(frames));
            cb = start(on_gpu, uint32(frames));
        }
        const auto began = std::chrono::steady_clock::now();
        cores_.step<FlushSubnormals>(
            {worlds(), this->frames(), mouse(), hand.data(), buffer<View>(19), buffer<uint32>(17)}, on_gpu, n, frames);
        const double cores_took = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
        if (cb == nil) {
            return;
        }
        const double gpu_took = finish(cb, on_gpu) * 1e-3;
        if (share < 0 && on_gpu < n && frames > 0) {
            const double gpu_rate = on_gpu / gpu_took;
            split_ += 0.2 * (gpu_rate / (gpu_rate + (n - on_gpu) / cores_took) - split_);
            split_ = std::clamp(split_, 0.05, 0.95);
        }
    }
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
    // the physics alone: the views come with the next step
    void copy(int from, int to) { worlds()[to] = worlds()[from], frames()[to] = frames()[from]; }
    void step() {
        uint32 most = 0;
        for (int t = 0; t < n; ++t) {
            most = std::max(most, hold()[t]);
        }
        finish(start(n, most), n);
    }

  private:
    // sets the first `count` worlds going
    id<MTLCommandBuffer> start(int count, uint32 frames) {
        std::memcpy(bound[12].contents, &count, 4);
        id<MTLCommandBuffer> cb = [g.queue commandBuffer];
        helper_ = std::jthread([this, from = turn_, frames](const std::stop_token &stop) { help(from, frames, stop); });
        for (uint32 frame = 0; frame < frames; ++frame) {
            for (Stage &s : stages) {
                if (s.plan == CORES) {
                    [cb encodeSignalEvent:event_ value:turn_ + 1], [cb encodeWaitForEvent:event_ value:turn_ + 2];
                    turn_ += 2;
                    if (timed) {
                        s.ms += run(cb), cb = [g.queue commandBuffer];
                    }
                    continue;
                }
                encode(cb, s.p, std::strncmp(s.name, "plan", 4) ? count : 1, s.plan, frame);
                if (timed) {
                    s.ms += run(cb), cb = [g.queue commandBuffer];
                }
            }
        }
        encode(cb, look, count, -1, 0);
        [cb commit];
        return cb;
    }
    // one world's impacts can run on for long, which a core gets through far sooner than a GPU thread
    void help(uint64_t turn, uint32 frames, const std::stop_token &stop) {
        const uint32 *impact = buffer<uint32>(20);
        for (uint32 frame = 0; frame < frames; ++frame, turn += 2) {
            while (![event_ waitUntilSignaledValue:turn + 1 timeoutMS:100]) {
                if (stop.stop_requested()) {
                    return;
                }
            }
            dispatch_apply(impact[1], dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t k) {
              const FlushSubnormals flush;
              const size_t t = impact[2 + k];
              cores_.impacts(worlds()[t], this->frames()[t]);
            });
            event_.signaledValue = turn + 2;
        }
    }
    double finish(id<MTLCommandBuffer> cb, int count) {
        const double took = wait(cb);
        for (int t = 0; t < count; ++t) {
            std::copy_n(&hand[size_t(t) * HAND], HAND, &buffer<View>(19)[t].v[FIRST_HAND]);
        }
        return took;
    }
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
        [cb commit];
        return wait(cb);
    }
    double wait(id<MTLCommandBuffer> cb) {
        [cb waitUntilCompleted];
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

    Cores cores_;
    double split_;
    id<MTLSharedEvent> event_ = [g.device newSharedEvent];
    uint64_t turn_ = 0;
    std::jthread helper_;
};

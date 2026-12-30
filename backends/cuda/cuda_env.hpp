// many worlds on an NVIDIA card, with the same interface as metal/metal_env.hpp
// states live on the device word by word, so they are saved and restored in batches
#pragma once
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <map>
#include <string>
#include <thread>
#include "world_kernels.hpp"
#pragma clang force_cuda_host_device begin
#include "view.hpp"
#pragma clang force_cuda_host_device end
#include "captures.hpp"

__global__ void look(Pipeline p, Level lv, const RoutePoint *route, int points, View *views, uint32_t *overflow,
                     const float *hands, bool resume) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= p.n) {
        return;
    }
    World &w = hold(p, t).w;
    Frame &f = here.f;
    if (resume) {
        end_step<true>(p, lv, w, f), settle_order(w);
    }
    View y;
    view_bodies(p.fl, route, points, w, f, y);
    for (int k = 0; k < HAND; ++k) {
        y.v[FIRST_HAND + k] = hands[t * HAND + k];
    }
    views[t] = y, overflow[t] = w.overflow | f.overflow << 16 | view_flags(y);
}
__global__ void look_rays(Level lv, View *views, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count * ALL_RAYS) {
        fan_ray(lv, views[i / ALL_RAYS], i % ALL_RAYS);
    }
}
// state k of the packed list is world at[k]
constexpr int BOTH = WORLD_WORDS + FRAME_WORDS;
template <bool IN> __global__ void move_states(Pipeline p, const int *at, uint32_t *packed, int count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(count) * BOTH) {
        return;
    }
    const int k = int(i / BOTH), q = int(i % BOTH);
    uint32_t &there =
        q < WORLD_WORDS ? p.world[size_t(q) * p.n + at[k]] : p.frame[size_t(q - WORLD_WORDS) * p.n + at[k]];
    if (IN) {
        there = packed[i];
    } else {
        packed[i] = there;
    }
}

__global__ void put_views(View *views, const int *at, const View *from, int count) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < count) {
        views[at[k]] = from[k];
    }
}

constexpr uint32_t GAVE_UP = 32; // beside the overflow bits of world.hpp
// one thread of the card is far slower than one of the CPU, so long chains of impacts end there
struct Late {
    static constexpr int MOST = 256, THREADS = 6, SHARE = 64; // worlds worth starting a thread for
    uint32_t *packed, *here;
};
struct Env {
    static constexpr int BATCH = 1024;
    const int events = std::getenv("EVENTS") ? std::atoi(std::getenv("EVENTS")) : 1;
    int longest = 1 << 30; // impacts a world may finish on the CPU before it counts as broken
    Level hostLevel;
    FrameLevel hostFrame;
    std::vector<Late> late;
    int n, each; // worlds in all and in each part
    std::vector<Pipeline> part;
    Level lv;
    RoutePoint *route;
    int points, *at_;
    uint32_t *packed_, *over_;
    View *views_, *fresh_;
    float *hands_;
    std::vector<View> seen, fresh;
    std::vector<uint32_t> over, both;
    std::vector<b2Vec2> delta;
    std::vector<float> hand;
    // STAGES: wait after every kernel to time it, from that step on; early steps mislead, as all worlds share a pose
    const int warm = std::getenv("STAGES") ? std::atoi(std::getenv("STAGES")) : -1;
    int steps = 0;
    bool timed = false;
    std::map<std::string, double> stages;
    std::chrono::steady_clock::time_point marked;

    Env(const Captures &c, int count)
        : hostLevel(c.lv), hostFrame(c.fl), n(count), lv(c.lv), seen(size_t(count)), over(size_t(count)), fresh(BATCH),
          both(size_t(BATCH) * BOTH), delta(size_t(count)), hand(size_t(count) * HAND) {
        const int parts = std::getenv("PARTS") ? std::atoi(std::getenv("PARTS")) : 4;
        each = (n + parts - 1) / parts;
        lv.shapes = upload(c.shapes), lv.proxy = upload(c.proxy), lv.collide = upload(c.collide),
        lv.nodes = upload(c.nodes);
        // the captures outlive this
        hostLevel.shapes = c.shapes.data(), hostLevel.proxy = c.proxy.data(), hostLevel.collide = c.collide.data(),
        hostLevel.nodes = c.nodes.data(), hostLevel.nodeCount = int(c.nodes.size());
        hostFrame.collider = c.collider.data(), hostFrame.info = c.info.data(), hostFrame.craneX = c.crane.data(),
        hostFrame.craneFrames = int(c.crane.size()), hostFrame.hand = {c.hand.data(), c.breath.data(), c.fl.hand.from};
        FrameLevel fl = c.fl;
        fl.collider = upload(c.collider), fl.info = upload(c.info), fl.craneX = upload(c.crane),
        fl.hand.animation = upload(c.hand), fl.hand.breath = upload(c.breath);
        for (int from = 0; from < n; from += each) {
            Pipeline &p = part.emplace_back();
            make_pipeline(p, std::min(each, n - from));
            p.fl = fl;
            CK(cudaStreamCreate(&p.line));
            CK(cudaEventCreateWithFlags(&p.ready, cudaEventDisableTiming));
            for (cudaStream_t &s : p.lane) {
                CK(cudaStreamCreate(&s));
            }
            for (cudaEvent_t &event : p.done) {
                CK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
            }
            CK(cudaMalloc(&p.mouse, size_t(p.n) * sizeof(float2)));
            Late &x = late.emplace_back();
            CK(cudaMalloc(&x.packed, size_t(Late::MOST) * BOTH * 4));
            CK(cudaMallocHost(&x.here, size_t(Late::MOST) * BOTH * 4));
        }
        const std::vector<RoutePoint> r = load_route();
        route = upload(r), points = int(r.size());
        CK(cudaMalloc(&at_, BATCH * 4));
        CK(cudaMalloc(&packed_, both.size() * 4));
        CK(cudaMalloc(&over_, size_t(n) * 4));
        CK(cudaMalloc(&views_, size_t(n) * sizeof(View)));
        CK(cudaMalloc(&fresh_, BATCH * sizeof(View)));
        CK(cudaMalloc(&hands_, hand.size() * 4));
    }
    ~Env() {
#ifdef PROF
        unsigned long long laps[32];
        CK(cudaMemcpyFromSymbol(laps, laps_, sizeof laps));
        for (int k = 1; k < 20; ++k) {
            std::printf("lap %2d %8.1f\n", k, double(laps[k]) * 1e-12);
        }
#endif
        for (const auto &[name, s] : stages) {
            std::printf("stage %-22s %7.4f us\n", name.c_str(), s * 1e6 / (double(steps - warm) * 4 * n));
        }
        // a program that replays every climb it finds makes one of these each time, 67 MB for 64 worlds
        CK(cudaDeviceSynchronize());
        const FrameLevel &fl = part[0].fl;
        for (const void *d : std::initializer_list<const void *>{lv.shapes, lv.proxy, lv.collide, lv.nodes, fl.collider,
                                                                 fl.info, fl.craneX, fl.hand.animation, fl.hand.breath,
                                                                 route, at_, packed_, over_, views_, fresh_, hands_}) {
            CK(cudaFree(const_cast<void *>(d)));
        }
        for (const Pipeline &p : part) {
            free_pipeline(p);
            CK(cudaFree(p.mouse));
            CK(cudaStreamDestroy(p.line));
            CK(cudaEventDestroy(p.ready));
            for (const cudaStream_t s : p.lane) {
                CK(cudaStreamDestroy(s));
            }
            for (const cudaEvent_t event : p.done) {
                CK(cudaEventDestroy(event));
            }
        }
        for (const Late &x : late) {
            CK(cudaFree(x.packed));
            CK(cudaFreeHost(x.here));
        }
    }
    Env(const Env &) = delete;
    Env &operator=(const Env &) = delete;
    b2Vec2 *mouse() { return delta.data(); }
    float *hands() { return hand.data(); } // HAND floats a world, copied into its view
    const View *views() const { return seen.data(); }
    const float *raw() const { return views_->v; } // on the device
    const uint32_t *overflow() const { return over.data(); }

    int parts() const { return int(part.size()); }
    // one part; different parts may step at the same time from their own threads
    void step(int k, int frames) {
        static_assert(sizeof(b2Vec2) == sizeof(float2));
        if (warm >= 0) {
            if (part.size() > 1) {
                throw std::runtime_error("STAGES needs PARTS=1");
            }
            timed = steps++ >= warm;
            if (timed) {
                cudaDeviceSynchronize(), marked = std::chrono::steady_clock::now();
            }
        }
        {
            const Pipeline &p = part[size_t(k)];
            const size_t from = size_t(k) * size_t(each);
            CK(cudaMemcpyAsync(p.mouse, &delta[from], size_t(p.n) * sizeof(float2), cudaMemcpyHostToDevice, p.line));
            CK(cudaMemcpyAsync(hands_ + from * HAND, &hand[from * HAND], size_t(p.n) * HAND * 4, cudaMemcpyHostToDevice,
                               p.line));
            uint32_t kinds[KINDS];
            for (int f = 0; f < frames; ++f) {
                gpu_step<true>(
                    p, lv, kinds,
                    [&](const char *name) {
                        CK(cudaGetLastError());
                        if (timed) {
                            mark(name);
                        }
                    },
                    f > 0, false, events, [&](int count) { finish_late(p, late[size_t(k)], count); });
            }
            look<<<(p.n + 63) / 64, 64, 0, p.line>>>(p, lv, route, points, views_ + from, over_ + from,
                                                     hands_ + from * HAND, frames > 0);
            if (timed) {
                mark("look");
            }
            look_rays<<<(p.n * ALL_RAYS + 255) / 256, 256, 0, p.line>>>(lv, views_ + from, p.n);
            if (timed) {
                mark("look rays");
            }
            CK(cudaMemcpyAsync(&seen[from], views_ + from, size_t(p.n) * sizeof(View), cudaMemcpyDeviceToHost, p.line));
            CK(cudaMemcpyAsync(&over[from], over_ + from, size_t(p.n) * 4, cudaMemcpyDeviceToHost, p.line));
            CK(cudaStreamSynchronize(p.line));
        }
    }
    void step(int frames) {
        std::vector<std::jthread> others;
        for (int k = 1; k < parts(); ++k) {
            others.emplace_back([=, this] { step(k, frames); });
        }
        step(0, frames);
    }
    // restore and save share buffers, so one thread at a time; each part's copies wait only for that part
    void restore(const std::vector<std::pair<int, const Start *>> &list) {
        batches(list, [&](int count, const auto *item, cudaStream_t line) {
            for (int k = 0; k < count; ++k) {
                World w = item[k].second->w;
                oldest_first(w);
                uint32_t *to = &both[size_t(k) * BOTH];
                std::memcpy(to, &w, sizeof w), std::memcpy(to + WORLD_WORDS, &item[k].second->f, sizeof(Frame));
                fresh[size_t(k)] = seen[size_t(item[k].first)] = item[k].second->v;
                std::copy_n(&item[k].second->v.v[FIRST_HAND], HAND, &hand[size_t(item[k].first) * HAND]);
            }
            CK(cudaMemcpyAsync(packed_, both.data(), size_t(count) * BOTH * 4, cudaMemcpyHostToDevice, line));
            CK(cudaMemcpyAsync(fresh_, fresh.data(), size_t(count) * sizeof(View), cudaMemcpyHostToDevice, line));
            move<true>(item[0].first / each, count);
            put_views<<<(count + 63) / 64, 64, 0, line>>>(views_ + size_t(item[0].first / each) * size_t(each), at_,
                                                          fresh_, count);
            CK(cudaGetLastError());
        });
    }
    void save(const std::vector<std::pair<int, Start *>> &list) {
        batches(list, [&](int count, const auto *item, cudaStream_t line) {
            move<false>(item[0].first / each, count);
            CK(cudaMemcpyAsync(both.data(), packed_, size_t(count) * BOTH * 4, cudaMemcpyDeviceToHost, line));
            CK(cudaStreamSynchronize(line));
            for (int k = 0; k < count; ++k) {
                Start &s = *item[k].second;
                const uint32_t *from = &both[size_t(k) * BOTH];
                std::memcpy(&s.w, from, sizeof s.w), std::memcpy(&s.f, from + WORLD_WORDS, sizeof s.f),
                    s.v = seen[size_t(item[k].first)];
                settle_saved(s.w);
            }
        });
    }

  private:
    void finish_late(const Pipeline &p, const Late &x, int count) {
        for (int from = 0; from < count; from += Late::MOST) {
            const int many = std::min(count - from, Late::MOST), blocks = (many * BOTH + 255) / 256;
            const size_t bytes = size_t(many) * BOTH * 4;
            move_states<false><<<blocks, 256, 0, p.line>>>(p, p.late + from, x.packed, many);
            CK(cudaMemcpyAsync(x.here, x.packed, bytes, cudaMemcpyDeviceToHost, p.line));
            CK(cudaStreamSynchronize(p.line));
            std::atomic<int> next = 0;
            const auto work = [&] {
                for (int k; (k = next++) < many;) {
                    World &w = *reinterpret_cast<World *>(x.here + size_t(k) * BOTH);
                    Frame &f = *reinterpret_cast<Frame *>(x.here + size_t(k) * BOTH + WORLD_WORDS);
                    settle_saved(w);
                    FrameListener l{hostLevel, hostFrame, f};
                    if (!solve_toi(hostLevel, w, time_step(w, p.dt, 300, 30), l, longest)) {
                        w.overflow |= GAVE_UP;
                    }
                    oldest_first(w);
                }
            };
            {
                std::vector<std::jthread> others;
                for (int k = 1; k < std::min(1 + many / Late::SHARE, Late::THREADS); ++k) {
                    others.emplace_back(work);
                }
                work();
            }
            CK(cudaMemcpyAsync(x.packed, x.here, bytes, cudaMemcpyHostToDevice, p.line));
            move_states<true><<<blocks, 256, 0, p.line>>>(p, p.late + from, x.packed, many);
            CK(cudaGetLastError());
        }
    }
    // contacts are stored oldest first; the whole order is written, since its tail is the free list elsewhere
    static void settle_saved(World &w) {
        for (int q = 0; q < WC; ++q) {
            w.order[q] = uint8(q);
        }
        for (int q = 0; q < w.nc; ++q) {
            if ((w.c[q].flags & (C_TOUCHING | C_SENSOR)) != C_TOUCHING) {
                w.c[q].m.pointCount = 0;
            }
        }
    }
    void mark(const char *name) {
        CK(cudaDeviceSynchronize());
        const auto now = std::chrono::steady_clock::now();
        stages[name] += std::chrono::duration<double>(now - marked).count(), marked = now;
    }
    // up to BATCH states at a time, all from one part
    template <class L, class F> void batches(const L &list, F &&go) {
        L mine;
        std::vector<int> at;
        for (size_t k = 0; k < part.size(); ++k) {
            mine.clear();
            for (const auto &x : list) {
                if (size_t(x.first / each) == k) {
                    mine.push_back(x);
                }
            }
            for (size_t from = 0; from < mine.size(); from += BATCH) {
                const int count = int(std::min(mine.size() - from, size_t(BATCH)));
                at.clear();
                for (int q = 0; q < count; ++q) {
                    at.push_back(mine[from + size_t(q)].first % each);
                }
                const cudaStream_t line = part[k].line;
                CK(cudaMemcpyAsync(at_, at.data(), at.size() * 4, cudaMemcpyHostToDevice, line));
                go(count, &mine[from], line);
                CK(cudaStreamSynchronize(line));
            }
        }
    }
    template <bool IN> void move(int k, int count) {
        move_states<IN><<<int((size_t(count) * BOTH + 255) / 256), 256, 0, part[size_t(k)].line>>>(part[size_t(k)], at_,
                                                                                                   packed_, count);
        CK(cudaGetLastError());
    }
};

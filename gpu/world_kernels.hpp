// the GPU pipeline for one step of many worlds: collide, build islands, solve them by kind, sync, time of impact
// with FRAME the same kernels also run the game's scripts and callbacks
#pragma once
#ifdef PROF
// each thread's clocks between marks, summed
__device__ unsigned long long laps_[32];
#define LAP(k) lap(k)
__host__ __device__ inline void lap(int k);
#endif
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <numeric>
#include <ctime>
#include <type_traits>
#include <vector>
#include <cuda_runtime.h>
#include <assert.h>
#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <limits>
#include <limits.h>
#pragma clang force_cuda_host_device begin
#include <Box2D/Dynamics/Contacts/b2Contact.h>
#include "frame_world.hpp"
#include <Box2D/Common/b2Math.cpp>
#include <Box2D/Collision/b2Collision.cpp>
#include <Box2D/Collision/b2CollidePolygon.cpp>
#include <Box2D/Collision/b2CollideCircle.cpp>
#include "narrow_src/b2Distance.cpp"
#include "narrow_src/b2TimeOfImpact.cpp"
#pragma clang force_cuda_host_device end
#include "world_compare.hpp"

#define CK(x)                                                                                                          \
    do {                                                                                                               \
        cudaError_t e = (x);                                                                                           \
        if (e != cudaSuccess) {                                                                                        \
            std::printf("%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e));                              \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)
#include "full_kernels.hpp"

#ifdef PROF
__device__ long long lap_at_[1 << 18];
__host__ __device__ inline void lap(int k) {
#ifdef __CUDA_ARCH__
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const long long now = clock64();
    if (k) {
        atomicAdd(&laps_[k], (unsigned long long)(now - lap_at_[i]));
    }
    lap_at_[i] = clock64();
#endif
}
#endif
constexpr int WORLD_WORDS = sizeof(World) / 4, HEAD_WORDS = offsetof(World, c) / 4,
              CONTACT_WORDS = sizeof(WContact) / 4;
constexpr int ISLAND_WORDS = sizeof(Islands) / 4, ANY_WORDS = sizeof(AnyWorld) / 4, KINDS = 6;
static_assert(sizeof(Islands) % 4 == 0 && sizeof(WContact) % 4 == 0 && offsetof(World, c) % 4 == 0);
// islands counted by cost: free, arms, chains by contacts, the rest by contacts, then the slots given out to the rest
constexpr int CHAIN_BIN = 2, ANY_BIN = CHAIN_BIN + FC + 1, ANY_SLOTS = ANY_BIN + Any::C + 1, LEAN_BIN = ANY_SLOTS + 1,
              PAIR_BIN = LEAN_BIN + 1, BINS = PAIR_BIN + 1;
constexpr int COLD = offsetof(WContact, m) / 4, FRAME_WORDS = sizeof(Frame) / 4;
struct Hot {
    uint32_t w[COLD];
};

inline const int SPREAD_ANY = std::getenv("SA") ? std::atoi(std::getenv("SA")) : 16,
                 SPREAD_HIT = std::getenv("SH") ? std::atoi(std::getenv("SH")) : 16;
enum { RARE_LANE = 2, ANY_LANE, LANES };
struct Pipeline {
    uint32_t *world, *islands, *place;
    uint32_t *queue[KINDS], *count; // the chain queue has a region of n slots for each contact count
    uint32_t *any;                  // the rest's bin and rank by slot, then the slots in order of cost
    int n, cap[KINDS];
    float dt;
    uint32_t *frame; // whole frames only: each world's Frame and mouse delta
    float2 *mouse;
    FrameLevel fl;
    // impacts: near contacts (world, contact), worlds one of them strikes, and the length of each list
    uint2 *pairs;
    int *struck, pairCap;
    uint32_t *hit, *tally;
    int *late; // worlds with more impacts than one kernel solves
    // kernels of one step overlap: two lanes for chain velocities, one for rarer islands, one for the slow few
    cudaStream_t lane[LANES];
    cudaEvent_t ready, done[LANES];
    // pipelines on different streams overlap, so one waiting on a few slow worlds leaves the card to the others
    cudaStream_t line;
};

// the world a kernel works on, in place: inplace.py turns accesses to this into the world's own words in global memory
struct Here {
    World w;
    Frame f;
};
static __shared__ Here here;
__device__ __forceinline__ Here &hold(const Pipeline &p, int t) {
    asm volatile("//HERE %0 %1 %2" ::"l"(p.world + t), "r"(p.n), "l"((__attribute__((address_space(3))) Here *)&here)
                 : "memory");
    return here;
}
// puts the contacts back in order of age, so that neighbouring worlds keep the same contact in the same words
__device__ __forceinline__ void settle_order(World &w) {
    bool moved = false;
    for (int k = 0; k < w.nc; ++k) {
        int from = w.order[k];
        if (from == k) {
            continue;
        }
        while (from < k) {
            from = w.order[from];
        }
        moved = true;
        WContact &x = w.c[k], &y = w.c[from];
        const bool solid = (x.flags | y.flags) & C_TOUCHING;
        const Hot h = reinterpret_cast<const Hot &>(x);
        reinterpret_cast<Hot &>(x) = reinterpret_cast<const Hot &>(y), reinterpret_cast<Hot &>(y) = h;
        if (solid) {
            const b2Manifold m = x.m;
            x.m = y.m, y.m = m;
        } else {
            x.m.pointCount = y.m.pointCount = 0;
        }
    }
    if (!moved) {
        return;
    }
    for (int k = 0; k < WC / 4; ++k) {
        reinterpret_cast<uint32_t *>(w.order)[k] = 0x03020100u + 0x04040404u * k;
    }
}

// only the parts an island uses travel; a fixed shape also reads its missing static body, which must be empty
template <class W> __device__ __forceinline__ void store_queue(const Global &g, const W &f, int bodies) {
    g.store(f.h, 0);
    for (int k = 0; k < bodies; ++k) {
        g.store(f.b[k], int(offsetof(W, b) + sizeof(FBody) * k) / 4);
    }
    for (int k = 0; k < f.h.nj; ++k) {
        g.store(f.j[k], int(offsetof(W, j) + sizeof(FJoint) * k) / 4);
    }
    for (int k = 0; k < f.h.nc; ++k) {
        g.store(f.c[k], int(offsetof(W, c) + sizeof(FContact) * k) / 4);
    }
}
template <class W> __device__ __forceinline__ void load_queue(const Global &g, W &f) {
    g.load(f.h, 0);
    for (int k = 0; k < f.h.nb; ++k) {
        g.load(f.b[k], int(offsetof(W, b) + sizeof(FBody) * k) / 4);
    }
    for (int k = 0; k < f.h.nj; ++k) {
        g.load(f.j[k], int(offsetof(W, j) + sizeof(FJoint) * k) / 4);
    }
    for (int k = 0; k < f.h.nc; ++k) {
        g.load(f.c[k], int(offsetof(W, c) + sizeof(FContact) * k) / 4);
    }
}

// what is left of a step once its impacts are solved
template <bool FRAME> __device__ __forceinline__ void end_step(const Pipeline &p, const Level &lv, World &w, Frame &f) {
    const b2TimeStep step = time_step(w, p.dt, 300, 30);
    if constexpr (FRAME) {
        FrameListener l{lv, p.fl, f};
        step_tail(lv, w, step, l), frame_end(lv, p.fl, w, f, f.cursorBefore);
    } else {
        NoListener l;
        step_tail(lv, w, step, l);
    }
}
template <class W>
__device__ __forceinline__ void store_island(const Global &g, const Level &lv, const World &w, const Islands &s, int k,
                                             const FHeader &h, const uint8 *index) {
    g.store(h, 0);
    for (int q = 0; q < h.nb; ++q) {
        FBody f;
        pack_body(lv, w, s.body[s.firstBody[k] + q], f);
        g.store(f, int(offsetof(W, b) + sizeof(FBody) * q) / 4);
    }
    for (int q = 0; q < h.nj; ++q) {
        g.store(pack_joint(w, s.joint[s.firstJoint[k] + q], index), int(offsetof(W, j) + sizeof(FJoint) * q) / 4);
    }
    for (int q = 0; q < h.nc; ++q) {
        const WContact &c = w.c[s.contact[s.firstContact[k] + q]];
        FContact f;
        pack_contact(lv, c, index[c.bodyA], index[c.bodyB], f);
        g.store(f, int(offsetof(W, c) + sizeof(FContact) * q) / 4);
    }
}
template <class S>
__device__ __forceinline__ bool island_fits(const World &w, const Islands &s, int k, const FHeader &h,
                                            const uint8 *index) {
    if (h.nj != S::J || h.nb > S::B || (h.nc && !S::CONTACTS)) {
        return false;
    }
    if constexpr (S::J > 0) {
        for (int q = 0; q < S::J; ++q) {
            if (!joint_fits<S>(q, pack_joint(w, s.joint[s.firstJoint[k] + q], index))) {
                return false;
            }
        }
    }
    for (int q = 0; q < h.nc; ++q) {
        const WContact &c = w.c[s.contact[s.firstContact[k] + q]];
        if (!pair_fits<S>(index[c.bodyA] | uint32(index[c.bodyB]) << 8)) {
            return false;
        }
    }
    return true;
}
// writes island k straight into its solver's queue and returns its place: the kind and the slot
__device__ __forceinline__ uint32_t queue_island(const Pipeline &p, const Level &lv, World &w, const Islands &s, int k,
                                                 const b2TimeStep &step) {
    const FHeader h = pack_header(lv, w, s, k, step);
    uint8 index[WB];
    for (int q = 0; q < h.nb; ++q) {
        index[s.body[s.firstBody[k] + q]] = uint8(q);
    }
    Solver kind = SOLVE_ANY;
    if (h.nb <= FB && h.nc <= FC) {
        if (island_fits<Free1>(w, s, k, h, index) && h.nb == 1) {
            kind = SOLVE_FREE;
        } else if (island_fits<Arm3>(w, s, k, h, index)) {
            kind = SOLVE_ARM;
        } else if (island_fits<Chain5>(w, s, k, h, index)) {
            kind = SOLVE_CHAIN;
        } else if (island_fits<Lean>(w, s, k, h, index)) {
            kind = SOLVE_LEAN;
        } else if (island_fits<Pair>(w, s, k, h, index)) {
            kind = SOLVE_PAIR;
        }
    }
    const int slot = kind == SOLVE_CHAIN ? h.nc * p.n + int(atomicAdd(&p.count[CHAIN_BIN + h.nc], 1u))
                                         : int(atomicAdd(&p.count[kind == SOLVE_ANY    ? ANY_SLOTS
                                                                  : kind == SOLVE_LEAN ? LEAN_BIN
                                                                  : kind == SOLVE_PAIR ? PAIR_BIN
                                                                                       : int(kind)],
                                                         1u));
    const uint32_t place = uint32_t(kind) << 28 | uint32_t(slot);
    if (slot >= p.cap[kind]) {
        w.overflow |= 32;
        return place;
    }
    const Global g{p.queue[kind], (size_t)p.cap[kind], slot};
    if (kind == SOLVE_ANY) {
        store_island<AnyWorld>(g, lv, w, s, k, h, index);
        p.any[slot] = uint32_t(h.nc) << 24 | atomicAdd(&p.count[ANY_BIN + h.nc], 1u);
        return place;
    }
    store_island<FullWorld>(g, lv, w, s, k, h, index);
    // the constant-index solvers read every body, so the missing static one must be empty
    if (kind != SOLVE_FREE) {
        FBody none;
        __builtin_memset(static_cast<void *>(&none), 0, sizeof none);
        for (int q = h.nb; q < (kind == SOLVE_ARM     ? Arm3::B
                                : kind == SOLVE_CHAIN ? Chain5::B
                                : kind == SOLVE_LEAN  ? Lean::B
                                                      : 0);
             ++q) {
            g.store(none, int(offsetof(FullWorld, b) + sizeof(FBody) * q) / 4);
        }
    }
    return place;
}
// start[nc] is where the islands with nc contacts begin
struct AnyStarts {
    uint32_t at[Any::C + 1];
};
__global__ void any_order(Pipeline p, AnyStarts start, int count) {
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot < count) {
        p.any[p.cap[SOLVE_ANY] + start.at[p.any[slot] >> 24] + (p.any[slot] & 0xffffff)] = uint32_t(slot);
    }
}

// resume: the last frame of these worlds still lacks its tail
template <bool FRAME> __global__ void begin(Pipeline p, Level lv, bool resume) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= p.n) {
        return;
    }
    LAP(0);
    World &w = hold(p, t).w;
    Islands s;
    LAP(1);
    if constexpr (FRAME) {
        Frame &f = here.f;
        if (resume) {
            end_step<true>(p, lv, w, f);
        }
        LAP(9);
        f.cursorBefore = frame_begin(lv, p.fl, w, f, p.mouse[t].x, p.mouse[t].y);
        FrameListener l{lv, p.fl, f};
        LAP(2);
        step_begin(lv, w, s, l);
    } else {
        NoListener l;
        step_begin(lv, w, s, l);
    }
    LAP(5);
    const b2TimeStep step = time_step(w, p.dt, 300, 30);
    for (int k = 0; k < s.n; ++k) {
        p.place[(size_t)k * p.n + t] = queue_island(p, lv, w, s, k, step);
    }
    LAP(6);
    uint8 at[WC];
    for (int k = 0; k < w.nc; ++k) {
        at[w.order[k]] = uint8(k);
    }
    for (int k = 0; k < s.firstContact[s.n]; ++k) {
        s.contact[k] = at[s.contact[k]];
    }
    Global{p.islands, (size_t)p.n, t}.store(s, 0);
    settle_order(w);
    LAP(7);
}

// few and uneven items finish sooner apart: only every spread-th thread takes one, so a slow one holds up fewer others
__device__ __forceinline__ int spread_item(int spread, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    return i % spread ? count : i / spread;
}
__global__ void any_islands(Pipeline p, int count, int spread) {
    const int k = spread_item(spread, count);
    if (k >= count) {
        return;
    }
    AnyWorld a;
    const Global g{p.queue[SOLVE_ANY], (size_t)p.cap[SOLVE_ANY], int(p.any[p.cap[SOLVE_ANY] + k])};
    load_queue(g, a);
    solve_any(a);
    store_queue(g, a, a.h.nb);
}

template <class W, class L>
__device__ __forceinline__ void read_island(const Global &g, World &w, const Islands &s, int k, L &l) {
    for (int q = s.firstBody[k]; q < s.firstBody[k + 1]; ++q) {
        FBody f;
        g.load(f, int(offsetof(W, b) + sizeof(FBody) * (q - s.firstBody[k])) / 4);
        unpack_body(w, s.body[q], f);
    }
    for (int q = s.firstJoint[k]; q < s.firstJoint[k + 1]; ++q) {
        FJoint f;
        g.load(f, int(offsetof(W, j) + sizeof(FJoint) * (q - s.firstJoint[k])) / 4);
        unpack_joint(w, s.joint[q], f);
    }
    for (int q = s.firstContact[k]; q < s.firstContact[k + 1]; ++q) {
        FContact f;
        g.load(f, int(offsetof(W, c) + sizeof(FContact) * (q - s.firstContact[k])) / 4);
        unpack_contact(w, s.contact[q], f, l);
    }
}
template <class L>
__device__ __forceinline__ void unpack_step(const Pipeline &p, const Level &lv, World &w, int t, L &l) {
    Islands s;
    Global{p.islands, (size_t)p.n, t}.load(s, 0);
    for (int k = 0; k < s.n; ++k) {
        const uint32_t place = p.place[(size_t)k * p.n + t];
        const int kind = int(place >> 28), slot = int(place & 0xfffffff);
        if (slot >= p.cap[kind]) {
            continue;
        }
        const Global g{p.queue[kind], (size_t)p.cap[kind], slot};
        if (kind != SOLVE_ANY) {
            read_island<FullWorld>(g, w, s, k, l);
        } else {
            read_island<AnyWorld>(g, w, s, k, l);
        }
    }
    LAP(8);
    step_sync(lv, w, s.bodies);
}
// lists the contacts near enough to hit within the step; a world whose list overflows counts as struck
__device__ __forceinline__ void list_near(const Pipeline &p, const Level &lv, World &w, int t) {
    int near = 0;
    uint8 which[WC];
    for (int k = 0; k < w.nc; ++k) {
        WContact &c = w.c[w.order[k]];
        if (!may_hit(lv, w, c)) {
            continue;
        }
        if (stays_clear(lv, w, c)) {
            c.toi = 1.0f, c.flags |= C_TOI;
        } else {
            which[near++] = uint8(k);
        }
    }
    if (!near) {
        return;
    }
    const uint32_t from = atomicAdd(&p.tally[0], uint32_t(near));
    for (int k = 0; k < near && from + k < uint32_t(p.pairCap); ++k) {
        p.pairs[from + k] = {uint32_t(t), which[k]};
    }
    const bool full = from + uint32_t(near) > uint32_t(p.pairCap);
    p.hit[t] = full;
    if (full) {
        p.struck[atomicAdd(&p.tally[1], 1u)] = t;
    }
}
template <bool FRAME> __global__ void finish(Pipeline p, Level lv) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= p.n) {
        return;
    }
    LAP(0);
    World &w = hold(p, t).w;
    if constexpr (FRAME) {
        Frame &f = here.f;
        FrameListener l{lv, p.fl, f};
        unpack_step(p, lv, w, t, l);
        LAP(11);
        list_near(p, lv, w, t);
        LAP(12);
    } else {
        NoListener l;
        unpack_step(p, lv, w, t, l);
        list_near(p, lv, w, t);
    }
    LAP(15);
}
// the time of impact of one listed contact; only its two bodies are read
__global__ void impact_times(Pipeline p, Level lv, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) {
        return;
    }
    const int t = int(p.pairs[i].x), at = HEAD_WORDS + CONTACT_WORDS * int(p.pairs[i].y);
    Global g{p.world, (size_t)p.n, t};
    WContact c;
    g.load(*reinterpret_cast<Hot *>(&c), at);
    b2TOIInput in;
    b2Sweep *sweep[2] = {&in.sweepA, &in.sweepB};
    for (int s = 0; s < 2; ++s) {
        const int k = s ? c.bodyB : c.bodyA;
        WBody b;
        g.load(b, int(offsetof(World, b) + sizeof(WBody) * k) / 4);
        sweep[s]->localCenter = lv.body[k].localCenter, sweep[s]->c0 = b.c0, sweep[s]->c = b.c, sweep[s]->a0 = b.a0,
        sweep[s]->a = b.a, sweep[s]->alpha0 = 0.0f;
    }
    in.proxyA.Set(shape_of(lv, c.a), 0), in.proxyB.Set(shape_of(lv, c.b), 0), in.tMax = 1.0f;
    b2TOIOutput out;
    b2TimeOfImpact(&out, &in);
    // the same sums as contact_toi with alpha0 at 0
    c.toi = out.state == b2TOIOutput::e_touching ? b2Min(0.0f + (1.0f - 0.0f) * out.t, 1.0f) : 1.0f;
    c.flags |= C_TOI;
    g.store(*reinterpret_cast<const Hot *>(&c), at);
    if (!(TOI_END < c.toi) && !atomicExch(&p.hit[t], 1u)) {
        p.struck[atomicAdd(&p.tally[1], 1u)] = t;
    }
}
template <bool FRAME> __global__ void impacts(Pipeline p, Level lv, int count, int spread, int events) {
    const int i = spread_item(spread, count);
    if (i >= count) {
        return;
    }
    const int t = p.struck[i];
    LAP(0);
    World &w = hold(p, t).w;
    b2TimeStep step = time_step(w, p.dt, 300, 30);
    bool done;
    if constexpr (FRAME) {
        Frame &f = here.f;
        FrameListener l{lv, p.fl, f};
        LAP(16);
        done = solve_toi(lv, w, step, l, events);
        LAP(17);
    } else {
        NoListener l;
        done = solve_toi(lv, w, step, l, events);
    }
    settle_order(w);
    if (!done) {
        p.late[atomicAdd(&p.tally[2], 1u)] = t;
    }
    LAP(18);
}

template <bool FRAME> __global__ void tail(Pipeline p, Level lv) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= p.n) {
        return;
    }
    Here &h = hold(p, t);
    end_step<FRAME>(p, lv, h.w, h.f);
    settle_order(h.w);
}

template <class T> T *upload(const std::vector<T> &v) {
    T *d;
    CK(cudaMalloc(&d, v.size() * sizeof(T)));
    CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

inline void make_pipeline(Pipeline &p, int n) {
    p = {};
    p.n = n, p.dt = 1.0f / 120.0f;
    // worlds in step with each other peak together: 4.8 free bodies and 2.1 pairs each on a whole climb
    p.cap[SOLVE_FREE] = 6 * n, p.cap[SOLVE_PAIR] = 3 * n + 64;
    p.cap[SOLVE_ARM] = p.cap[SOLVE_ANY] = p.cap[SOLVE_LEAN] = n + 64;
    p.cap[SOLVE_CHAIN] = (FC + 1) * n;
    CK(cudaMalloc(&p.world, sizeof(Here) * n));
    p.frame = p.world + offsetof(Here, f) / 4 * size_t(n);
    CK(cudaMalloc(&p.islands, (size_t)ISLAND_WORDS * n * 4));
    CK(cudaMalloc(&p.place, (size_t)WB * n * 4));
    CK(cudaMalloc(&p.count, BINS * 4));
    CK(cudaMalloc(&p.any, size_t(2) * p.cap[SOLVE_ANY] * 4));
    p.pairCap = 16 * n;
    CK(cudaMalloc(&p.pairs, size_t(p.pairCap) * sizeof(uint2)));
    CK(cudaMalloc(&p.struck, size_t(n) * 4));
    CK(cudaMalloc(&p.hit, size_t(n) * 4));
    CK(cudaMalloc(&p.tally, 3 * 4));
    CK(cudaMalloc(&p.late, size_t(n) * 4));
    for (int k = 0; k < KINDS; ++k) {
        CK(cudaMalloc(&p.queue[k], k == SOLVE_ANY
                                       ? (size_t)ANY_WORDS * p.cap[k] * 4
                                       : ((size_t)(WORDS + sizeof(Middle) / 4) * p.cap[k] + 1 + p.cap[k]) * 4));
    }
}

inline void free_pipeline(const Pipeline &p) {
    // frame lies inside world
    for (void *d : std::initializer_list<void *>{p.world, p.islands, p.place, p.count, p.any, p.pairs, p.struck, p.hit,
                                                 p.tally, p.late}) {
        CK(cudaFree(d));
    }
    for (auto *q : p.queue) {
        CK(cudaFree(q));
    }
}

// a chain stage takes the islands with from to to contacts
struct Stage {
    int kind;
    const char *name;
    Kernel fn;
    int from = 0, to = FC;
};
const Stage STAGES[] = {{SOLVE_FREE, "free init", kernel_init<Free1>},
                        {SOLVE_FREE, "free position", kernel_position<Free1>},
                        {SOLVE_ARM, "arm init", kernel_init<Arm3>},
                        {SOLVE_ARM, "arm velocity", velocity_local<Arm3>},
                        {SOLVE_ARM, "arm position", kernel_position<Arm3>},
                        {SOLVE_CHAIN, "chain init", kernel_init<Chain5>},
                        {SOLVE_CHAIN, "chain velocity 0", velocity_exact<Chain5, 0>, 0, 0},
                        {SOLVE_CHAIN, "chain velocity 1", velocity_exact<Chain5, 1>, 1, 1},
                        {SOLVE_CHAIN, "chain velocity 2", velocity_local<Chain5>, 2, 2},
                        {SOLVE_CHAIN, "chain velocity 3", velocity_local<Chain5>, 3, 3},
                        {SOLVE_CHAIN, "chain velocity 4", velocity_local<Chain5>, 4, 4},
                        {SOLVE_CHAIN, "chain velocity 5+", velocity_local<Chain5>, 5, FC},
                        {SOLVE_CHAIN, "chain position first", position_first<Chain5>},
                        {SOLVE_CHAIN, "chain position rest", position_rest<Chain5>},
                        {SOLVE_LEAN, "lean init", kernel_init<Lean>},
                        {SOLVE_LEAN, "lean velocity", velocity_local<Lean>},
                        {SOLVE_LEAN, "lean position", kernel_position<Lean>},
                        {SOLVE_PAIR, "pair init", kernel_init<Pair>},
                        {SOLVE_PAIR, "pair velocity", velocity_local<Pair>},
                        {SOLVE_PAIR, "pair position", kernel_position<Pair>}};

// one step or whole frame of every world; mark(name) runs after each kernel, count gets the islands of each kind
// each step's tail may wait for the next: resume says the last one did, whole that this one must not
// a world with more than events impacts is left to rest(how many such worlds)
inline constexpr auto NO_REST = [](int) {};
template <bool FRAME, class M, class R = decltype(NO_REST)>
void gpu_step(const Pipeline &p, const Level &lv, uint32_t (&count)[KINDS], M &&mark, bool resume = false,
              bool whole = true, int events = 1 << 30, R &&rest = R(NO_REST)) {
    const int bs = 64, blocks = (p.n + bs - 1) / bs;
    CK(cudaMemsetAsync(p.count, 0, BINS * 4, p.line));
    begin<FRAME><<<blocks, bs, 0, p.line>>>(p, lv, resume);
    uint32_t bins[BINS];
    CK(cudaMemcpyAsync(bins, p.count, sizeof bins, cudaMemcpyDeviceToHost, p.line));
    CK(cudaStreamSynchronize(p.line));
    mark("begin");
    count[SOLVE_FREE] = std::min(bins[SOLVE_FREE], uint32_t(p.cap[SOLVE_FREE])), count[SOLVE_ARM] = bins[SOLVE_ARM];
    count[SOLVE_CHAIN] = std::accumulate(bins + CHAIN_BIN, bins + ANY_BIN, 0u),
    count[SOLVE_ANY] = std::min(bins[ANY_SLOTS], uint32_t(p.cap[SOLVE_ANY]));
    count[SOLVE_LEAN] = std::min(bins[LEAN_BIN], uint32_t(p.cap[SOLVE_LEAN])),
    count[SOLVE_PAIR] = std::min(bins[PAIR_BIN], uint32_t(p.cap[SOLVE_PAIR]));
    CK(cudaMemsetAsync(p.queue[SOLVE_CHAIN] + (size_t)(WORDS + sizeof(Middle) / 4) * p.cap[SOLVE_CHAIN], 0, 4, p.line));
    const auto join = [&](int k) {
        CK(cudaEventRecord(p.done[k], p.lane[k]));
        CK(cudaStreamWaitEvent(p.line, p.done[k]));
    };
    for (const Stage &s : STAGES) {
        // chain velocities of 4 and 0 contacts, then of 3 and 2, beside those of 5 or more and 1
        const int lane = s.kind != SOLVE_CHAIN                       ? RARE_LANE
                         : s.from == 4 || (s.from == 0 && s.to == 0) ? 0
                         : s.from == 3 || s.from == 2                ? 1
                                                                     : -1;
        if (s.fn == static_cast<Kernel>(velocity_exact<Chain5, 0>)) {
            CK(cudaEventRecord(p.ready, p.line));
            for (int k = 0; k < 2; ++k) {
                CK(cudaStreamWaitEvent(p.lane[k], p.ready));
            }
        }
        if (s.fn == static_cast<Kernel>(position_first<Chain5>)) {
            join(0), join(1);
        }
        const cudaStream_t at = lane < 0 ? p.line : p.lane[lane];
        Slots slots(0);
        int many = int(count[s.kind]);
        if (s.kind == SOLVE_CHAIN) {
            many = 0;
            for (int nc = 0; nc <= FC; ++nc) {
                const int here = nc < s.from || nc > s.to ? 0 : int(bins[CHAIN_BIN + nc]);
                slots.base[nc] = nc * p.n - many, slots.end[nc] = many += here;
            }
        }
        if (many) {
            s.fn<<<(many + bs - 1) / bs, bs, 0, at>>>(p.queue[s.kind], p.cap[s.kind], slots, many);
        }
        mark(s.name);
    }
    if (const int many = int(count[SOLVE_ANY])) {
        AnyStarts start;
        std::exclusive_scan(bins + ANY_BIN, bins + ANY_SLOTS, start.at, 0u);
        any_order<<<(many + bs - 1) / bs, bs, 0, p.lane[ANY_LANE]>>>(p, start, many);
        any_islands<<<(many * SPREAD_ANY + bs - 1) / bs, bs, 0, p.lane[ANY_LANE]>>>(p, many, SPREAD_ANY);
        mark("any");
    }
    join(RARE_LANE), join(ANY_LANE);
    const auto groups = [](uint32_t count) { return (int(count) + bs - 1) / bs; };
    uint32_t tally[3];
    CK(cudaMemsetAsync(p.tally, 0, sizeof tally, p.line));
    finish<FRAME><<<blocks, bs, 0, p.line>>>(p, lv);
    CK(cudaMemcpyAsync(tally, p.tally, sizeof tally, cudaMemcpyDeviceToHost, p.line));
    CK(cudaStreamSynchronize(p.line));
    mark("finish");
    if (tally[0]) {
        const int pairs = int(std::min(tally[0], uint32_t(p.pairCap)));
        impact_times<<<groups(uint32_t(pairs)), bs, 0, p.line>>>(p, lv, pairs);
        CK(cudaMemcpyAsync(tally, p.tally, sizeof tally, cudaMemcpyDeviceToHost, p.line));
        CK(cudaStreamSynchronize(p.line));
        mark("impact times");
        if (tally[1]) {
            impacts<FRAME><<<groups(tally[1] * SPREAD_HIT), bs, 0, p.line>>>(p, lv, int(tally[1]), SPREAD_HIT, events);
        }
        mark("impacts");
        if (tally[1] && events < 1 << 30) {
            CK(cudaMemcpyAsync(tally, p.tally, sizeof tally, cudaMemcpyDeviceToHost, p.line));
            CK(cudaStreamSynchronize(p.line));
            if (tally[2]) {
                rest(int(tally[2]));
            }
            mark("late impacts");
        }
    }
    if (whole) {
        tail<FRAME><<<blocks, bs, 0, p.line>>>(p, lv);
    }
}

// the header and level that the capturing gates write; every file holds the same level, so the first upload is kept
inline Level read_level(std::FILE *f, const char *name) {
    static bool once = false;
    static Level lv;
    int h[4];
    if (std::fread(h, sizeof h, 1, f) != 1 || h[2] != sizeof(World) || h[3] != sizeof(Level)) {
        std::printf("%s: sizes differ\n", name);
        std::exit(1);
    }
    std::vector<char> shapes(size_t(h[0]) * SHAPE_BYTES);
    std::vector<ProxyInfo> proxy(h[0]);
    std::vector<uint32> mask(h[0]);
    std::vector<TerrainNode> nodes(h[1]);
    Level mine;
    size_t got = std::fread(&mine, sizeof mine, 1, f) + std::fread(shapes.data(), 1, shapes.size(), f) +
                 std::fread(proxy.data(), sizeof(ProxyInfo), proxy.size(), f) +
                 std::fread(mask.data(), 4, mask.size(), f) +
                 std::fread(nodes.data(), sizeof(TerrainNode), nodes.size(), f);
    if (got != 1 + shapes.size() + 2 * proxy.size() + nodes.size()) {
        std::printf("%s: short file\n", name);
        std::exit(1);
    }
    if (!once) {
        lv = mine, lv.shapes = upload(shapes), lv.proxy = upload(proxy), lv.collide = upload(mask),
        lv.nodes = upload(nodes), once = true;
    }
    return lv;
}

// contacts go to the device oldest first, with an order that says so
inline void oldest_first(World &w) {
    const World y = w;
    for (int k = 0; k < w.nc; ++k) {
        w.c[k] = y.c[y.order[k]];
    }
    for (int k = 0; k < WC; ++k) {
        w.order[k] = uint8(k);
    }
    for (int k = 0; k < WC; ++k) {
        if (k >= w.nc || (w.c[k].flags & (C_TOUCHING | C_SENSOR)) != C_TOUCHING) {
            w.c[k].m.pointCount = 0;
        }
    }
}
inline void scatter_world(World x, std::vector<uint32_t> &g, int n, int t) {
    oldest_first(x);
    for (int k = 0; k < WORLD_WORDS; ++k) {
        g[(size_t)k * n + t] = reinterpret_cast<const uint32_t *>(&x)[k];
    }
}
inline void gather_world(World &w, const std::vector<uint32_t> &g, int n, int t) {
    for (int k = 0; k < WORLD_WORDS; ++k) {
        reinterpret_cast<uint32_t *>(&w)[k] = g[(size_t)k * n + t];
    }
    for (int k = 0; k < w.nc; ++k) {
        w.order[k] = uint8(k);
        if ((w.c[k].flags & (C_TOUCHING | C_SENSOR)) != C_TOUCHING) {
            w.c[k].m.pointCount = 0;
        }
    }
}

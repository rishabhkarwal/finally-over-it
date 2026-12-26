// the island solver's GPU kernels, one per phase, over worlds stored word by word
#pragma once
constexpr int WORDS = sizeof(FullWorld) / 4;
constexpr int CCW = sizeof(CContact) / 4;

// word w of world t lives at g[w * n + t], so a warp's loads coalesce
struct Global {
    uint32_t *g;
    size_t n;
    int t;
    template <class T> __device__ __forceinline__ void load(T &x, int word) const {
#pragma unroll
        for (int w = 0; w < int(sizeof(T) / 4); w++) {
            uint32_t u = g[(word + w) * n + t];
            // memcpy, since reading floats through a uint32_t pointer lets the compiler drop their stores
            __builtin_memcpy(reinterpret_cast<char *>(&x) + 4 * w, &u, 4);
        }
    }
    template <class T> __device__ __forceinline__ void store(const T &x, int word) const {
#pragma unroll
        for (int w = 0; w < int(sizeof(T) / 4); w++) {
            uint32_t u;
            __builtin_memcpy(&u, reinterpret_cast<const char *>(&x) + 4 * w, 4);
            g[(word + w) * n + t] = u;
        }
    }
};

// contacts in shared memory, interleaved by thread like global memory
struct SharedContacts {
    uint32_t *s;
    int b, t;
    __device__ float f(int w) const { return __uint_as_float(s[w * b + t]); }
    __device__ void point(int w, CPoint &p) const {
        p.rA.x = f(w), p.rA.y = f(w + 1), p.rB.x = f(w + 2), p.rB.y = f(w + 3);
        p.velocityBias = f(w + 4), p.normalImpulse = f(w + 5), p.tangentImpulse = f(w + 6);
    }
    __device__ void load(int k, CContact &x) const {
        int w = k * CCW;
        x.bits = s[w * b + t];
        x.normal.x = f(w + 1), x.normal.y = f(w + 2), x.friction = f(w + 3), x.tangentSpeed = f(w + 4);
        point(w + 5, x.p[0]);
        if (x.bits >> 16 == 2) {
            point(w + 12, x.p[1]);
        }
    }
    __device__ void store(int k, int p, float normal, float tangent) const {
        int w = k * CCW + 5 + 7 * p;
        s[(w + 5) * b + t] = __float_as_uint(normal), s[(w + 6) * b + t] = __float_as_uint(tangent);
    }
};

// the k-th island of a launch: slots in a row, or the used starts of one region for each contact count
struct Slots {
    int base[FC + 1] = {}, end[FC + 1] = {};
    Slots(int first) { base[0] = first, end[0] = 1 << 30; }
    __device__ int operator[](int k) const {
        int q = 0;
        while (k >= end[q]) {
            ++q;
        }
        return base[q] + k;
    }
};
#define THREAD                                                                                                         \
    int k = blockIdx.x * blockDim.x + threadIdx.x;                                                                     \
    if (k >= count)                                                                                                    \
        return;                                                                                                        \
    const int slot = first[k];                                                                                         \
    Global a{g, (size_t)n, slot}, t {                                                                                  \
        g + (size_t)WORDS *n, (size_t)n, slot                                                                          \
    }

template <class S> __global__ void kernel_init(uint32_t *g, int n, Slots first, int count) {
    THREAD;
    phase_init<S>(a, t);
}
// after the worlds: how many are unfinished, then their indices
#define UNFINISHED (g + (size_t)(WORDS + sizeof(Middle) / 4) * n)

template <class S> __global__ void kernel_position(uint32_t *g, int n, Slots first, int count) {
    THREAD;
    phase_position<S, false>(a, t, 1 << 30);
}
template <class S> __global__ void position_first(uint32_t *g, int n, Slots first, int count) {
    THREAD;
    if (!phase_position<S, false>(a, t, POSITION_CUT)) {
        UNFINISHED[1 + atomicAdd(UNFINISHED, 1u)] = slot;
    }
}
template <class S> __global__ void position_rest(uint32_t *g, int n, Slots, int) {
    unsigned k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= UNFINISHED[0]) {
        return;
    }
    int w = UNFINISHED[1 + k];
    Global a{g, (size_t)n, w}, t{g + (size_t)WORDS * n, (size_t)n, w};
    phase_position<S, true>(a, t, 1 << 30);
}

template <class S> __global__ void velocity_local(uint32_t *g, int n, Slots first, int count) {
    THREAD;
    if constexpr (S::CONTACTS) {
        CContact c[FC];
        int nc;
        a.load(nc, AT(FHeader, nc));
        for (int q = 0; q < nc; q++) {
            t.load(c[q], MID_CONTACT_AT(q, bits));
        }
        phase_velocity<S>(a, t, LocalContacts{c});
        for (int q = 0; q < nc; q++) {
            t.store(c[q], MID_CONTACT_AT(q, bits));
        }
    } else {
        phase_velocity<S>(a, t, LocalContacts{nullptr});
    }
}
// islands that all have NC contacts, held in registers
template <class S, int NC> __global__ void velocity_exact(uint32_t *g, int n, Slots first, int count) {
    THREAD;
    CContact c[NC ? NC : 1];
    for (int q = 0; q < NC; q++) {
        t.load(c[q], MID_CONTACT_AT(q, bits));
    }
    phase_velocity<S, NC>(a, t, LocalContacts{c});
    for (int q = 0; q < NC; q++) {
        t.store(c[q], MID_CONTACT_AT(q, bits));
    }
}
template <class S> __global__ void velocity_shared(uint32_t *g, int n, Slots first, int count) {
    extern __shared__ uint32_t shm[];
    THREAD;
    int nc;
    a.load(nc, AT(FHeader, nc));
    for (int q = 0; q < nc * CCW; q++) {
        t.load(shm[q * blockDim.x + threadIdx.x], AT(Middle, c) + q);
    }
    phase_velocity<S>(a, t, SharedContacts{shm, (int)blockDim.x, (int)threadIdx.x});
    for (int q = 0; q < nc * CCW; q++) {
        t.store(shm[q * blockDim.x + threadIdx.x], AT(Middle, c) + q);
    }
}

using Kernel = void (*)(uint32_t *, int, Slots, int);

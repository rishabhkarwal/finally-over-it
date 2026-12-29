// one whole frame as a pipeline: scripts and islands, one kernel for each kind of island, then the rest of the step
// islands of equal cost sit side by side, so a SIMD group's threads finish together; no stage needs the CPU
constexpr constant int KINDS = 4, CHAIN_BINS = (FC + 1) * (FC + 1), BINS = 2 + CHAIN_BINS + Any::C + 1, GROUP = 32;
constexpr constant int FIRST_BIN[KINDS + 1] = {0, 1, 2, 2 + CHAIN_BINS, BINS};
struct Plan {
    packed_uint3 groups;
    uint count;
};

// free islands come up to four a world, every other kind about one
inline uint capacity(int kind, uint n) {
    return kind == SOLVE_FREE ? 4 * n : n + 64;
}
inline uint first_slot(int kind, uint n) {
    return kind == SOLVE_FREE ? 0 : 4 * n + (kind - 1) * (n + 64);
}
inline int kind_of(int bin) {
    return bin >= FIRST_BIN[SOLVE_ANY] ? SOLVE_ANY : bin >= FIRST_BIN[SOLVE_CHAIN] ? SOLVE_CHAIN : bin;
}

inline int bin_of(const device World &w, const thread Islands &s, int k) {
    const int nb = s.firstBody[k + 1] - s.firstBody[k], nc = s.firstContact[k + 1] - s.firstContact[k],
              nj = s.firstJoint[k + 1] - s.firstJoint[k];
    int two = 0;
    for (int q = 0; q < nc; ++q) {
        two += w.c[s.contact[s.firstContact[k] + q]].m.pointCount == 2;
    }
    if (nb == 1 && nc == 0 && nj == 0) {
        return FIRST_BIN[SOLVE_FREE];
    }
    if (nb <= FB && nc == 0 && nj == Arm3::J) {
        return FIRST_BIN[SOLVE_ARM];
    }
    if (nb <= FB && nc <= FC && nj == Chain5::J) {
        return FIRST_BIN[SOLVE_CHAIN] + nc * (FC + 1) + two;
    }
    return FIRST_BIN[SOLVE_ANY] + nc;
}

template <class W> inline void put(device W &to, const thread W &f) {
    to.h = f.h;
    for (int k = 0; k < f.h.nb; ++k) {
        to.b[k] = f.b[k];
    }
    for (int k = 0; k < f.h.nj; ++k) {
        to.j[k] = f.j[k];
    }
    for (int k = 0; k < f.h.nc; ++k) {
        to.c[k] = f.c[k];
    }
}
template <class W> inline void take(const device W &from, thread W &f) {
    f.h = from.h;
    for (int k = 0; k < f.h.nb; ++k) {
        f.b[k] = from.b[k];
    }
    for (int k = 0; k < f.h.nj; ++k) {
        f.j[k] = from.j[k];
    }
    for (int k = 0; k < f.h.nc; ++k) {
        f.c[k] = from.c[k];
    }
}

// a packed island in device memory, read and written a field at a time by the phases
struct DeviceWorld {
    device uint *g;
    template <class T> void load(thread T &x, int word) const thread {
        x = *reinterpret_cast<const device T *>(g + word);
    }
    template <class T> void store(const thread T &x, int word) const thread {
        *reinterpret_cast<device T *>(g + word) = x;
    }
    template <class T, int N> void load(thread T (&x)[N], int word) const thread {
        for (int k = 0; k < N; ++k) {
            x[k] = reinterpret_cast<const device T *>(g + word)[k];
        }
    }
    template <class T, int N> void store(const thread T (&x)[N], int word) const thread {
        for (int k = 0; k < N; ++k) {
            reinterpret_cast<device T *>(g + word)[k] = x[k];
        }
    }
};

#define SHARED                                                                                                         \
    device World *w [[buffer(0)]], device Frame *f [[buffer(1)]], constant Level &lv [[buffer(2)]],                    \
        constant FrameLevel &fl [[buffer(3)]], const device float2 *mouse [[buffer(4)]],                               \
        device Islands *islands [[buffer(5)]], device uint *place [[buffer(6)]],                                       \
        device atomic_uint *count [[buffer(7)]], device uint *list [[buffer(8)]],                                      \
        device FullWorld *full [[buffer(9)]], device AnyWorld *any_ [[buffer(10)]], device Plan *plans [[buffer(11)]], \
        constant uint &n [[buffer(12)]], device Middle *middle [[buffer(13)]],                                         \
        device atomic_uint *unfinished [[buffer(14)]], const device uint *hold [[buffer(15)]],                         \
        device Observation *seen [[buffer(16)]], device uint *overflow [[buffer(17)]],                                 \
        const device RoutePoint *route [[buffer(18)]], device View *views [[buffer(19)]],                              \
        device atomic_uint *impact [[buffer(20)]], constant uint &frame [[buffer(21)]],                                \
        constant uint &points [[buffer(22)]], uint t [[thread_position_in_grid]]

// impact holds two counts, the worlds that were struck, a flag for each world that is listed there, and the contacts
// near enough to hit within the step as world << 8 | contact
constexpr constant uint NEAR = 0, STRUCK = 1;
inline uint struck_at(uint k) {
    return 2 + k;
}
inline uint listed_at(uint n, uint t) {
    return 2 + n + t;
}
inline uint near_at(uint n, uint k) {
    return 2 + 2 * n + k;
}
inline uint near_capacity(uint n) {
    return 4 * n;
}

// a world whose hold is over has no islands and is left alone
kernel void begin(SHARED) {
    if (frame >= hold[t]) {
        islands[t].n = 0;
        return;
    }
    f[t].cursorBefore = frame_begin(lv, fl, w[t], f[t], mouse[t].x, mouse[t].y);
    FrameListener l{lv, fl, f[t]};
    Islands s;
    step_begin(lv, w[t], s, l);
    const b2TimeStep step = time_step(w[t], fl.dt, 300, 30);
    for (int k = 0; k < s.n; ++k) {
        int bin = bin_of(w[t], s, k);
        if (bin < FIRST_BIN[SOLVE_ANY]) {
            FullWorld x;
            solver_of(s, k, x);
            pack_island(lv, w[t], s, k, step, x);
            const bool fits = bin == FIRST_BIN[SOLVE_FREE]  ? full_fits<Free1>(x)
                              : bin == FIRST_BIN[SOLVE_ARM] ? full_fits<Arm3>(x)
                                                            : full_fits<Chain5>(x);
            if (!fits) {
                bin = FIRST_BIN[SOLVE_ANY] + x.h.nc;
            }
        }
        place[k * n + t] = uint(bin) << 24 | atomic_fetch_add_explicit(&count[bin], 1u, memory_order_relaxed);
    }
    islands[t] = s;
}

// the first slot of each bin and the size of each kind's dispatch; the counts go back to zero for the next frame
kernel void plan(SHARED) {
    atomic_store_explicit(unfinished, 0u, memory_order_relaxed);
    atomic_store_explicit(&impact[NEAR], 0u, memory_order_relaxed);
    atomic_store_explicit(&impact[STRUCK], 0u, memory_order_relaxed);
    for (int k = 0; k < KINDS; ++k) {
        uint sum = 0;
        for (int q = FIRST_BIN[k]; q < FIRST_BIN[k + 1]; ++q) {
            atomic_store_explicit(&count[BINS + q], sum, memory_order_relaxed);
            sum += atomic_exchange_explicit(&count[q], 0u, memory_order_relaxed);
        }
        sum = min(sum, capacity(k, n));
        plans[k] = Plan{packed_uint3((sum + GROUP - 1) / GROUP, 1, 1), sum};
    }
}

// the size of the dispatches whose work is gathered as the frame goes on
kernel void plan_late(SHARED) {
    const uint late[] = {atomic_load_explicit(unfinished, memory_order_relaxed),
                         min(atomic_load_explicit(&impact[NEAR], memory_order_relaxed), near_capacity(n))};
    for (int k = 0; k < 2; ++k) {
        plans[KINDS + k] = Plan{packed_uint3((late[k] + GROUP - 1) / GROUP, 1, 1), late[k]};
    }
}

inline uint slot_of(const device uint *place, device atomic_uint *count, uint n, int k, uint t, thread int &kind) {
    const uint at = place[k * n + t];
    kind = kind_of(at >> 24);
    return atomic_load_explicit(&count[BINS + (at >> 24)], memory_order_relaxed) + (at & 0xffffff);
}

kernel void sort_islands(SHARED) {
    for (int k = 0; k < islands[t].n; ++k) {
        int kind;
        const uint slot = slot_of(place, count, n, k, t, kind);
        if (slot < capacity(kind, n)) {
            list[first_slot(kind, n) + slot] = t << 4 | uint(k);
        } else {
            w[t].overflow |= 32;
        }
    }
}

template <class S> inline void solve_kind(int kind, SHARED) {
    if (t >= plans[kind].count) {
        return;
    }
    const uint slot = first_slot(kind, n) + t, at = list[slot] >> 4;
    const Islands s = islands[at];
    const b2TimeStep step = time_step(w[at], fl.dt, 300, 30);
    FullWorld x;
    solver_of(s, list[slot] & 15, x);
    pack_island(lv, w[at], s, list[slot] & 15, step, x);
    solve_full_host<S>(x);
    put(full[slot], x);
}
#define PASS                                                                                                           \
    w, f, lv, fl, mouse, islands, place, count, list, full, any_, plans, n, middle, unfinished, hold, seen, overflow,  \
        route, views, impact, frame, points, t
kernel void solve_free(SHARED) {
    solve_kind<Free1>(SOLVE_FREE, PASS);
}
kernel void solve_arm(SHARED) {
    solve_kind<Arm3>(SOLVE_ARM, PASS);
}
// the chain takes most of the time, so its phases are kernels of their own: each needs fewer registers
kernel void chain_init(SHARED) {
    if (t >= plans[SOLVE_CHAIN].count) {
        return;
    }
    const uint slot = first_slot(SOLVE_CHAIN, n) + t, at = list[slot] >> 4;
    const Islands s = islands[at];
    const b2TimeStep step = time_step(w[at], fl.dt, 300, 30);
    FullWorld x;
    solver_of(s, list[slot] & 15, x);
    pack_island(lv, w[at], s, list[slot] & 15, step, x);
    put(full[slot], x);
    // a missing body must read as empty
    for (int k = x.h.nb; k < FB; ++k) {
        full[slot].b[k] = x.b[k];
    }
    const DeviceWorld g{reinterpret_cast<device uint *>(full + slot)}, m{reinterpret_cast<device uint *>(middle + t)};
    phase_init<Chain5>(g, m);
}
kernel void chain_velocity(SHARED) {
    if (t >= plans[SOLVE_CHAIN].count) {
        return;
    }
    const DeviceWorld g{reinterpret_cast<device uint *>(full + first_slot(SOLVE_CHAIN, n) + t)},
        m{reinterpret_cast<device uint *>(middle + t)};
    const int nc = full[first_slot(SOLVE_CHAIN, n) + t].h.nc;
    CContact c[FC];
    for (int q = 0; q < nc; ++q) {
        c[q] = middle[t].c[q];
    }
    phase_velocity<Chain5>(g, m, LocalContacts{c});
    for (int q = 0; q < nc; ++q) {
        middle[t].c[q] = c[q];
    }
}
// few islands need more than POSITION_CUT position iterations, so those are gathered and finished together
kernel void position_first(SHARED) {
    if (t >= plans[SOLVE_CHAIN].count) {
        return;
    }
    const DeviceWorld g{reinterpret_cast<device uint *>(full + first_slot(SOLVE_CHAIN, n) + t)},
        m{reinterpret_cast<device uint *>(middle + t)};
    if (!phase_position<Chain5, false>(g, m, POSITION_CUT)) {
        atomic_store_explicit(&unfinished[1 + atomic_fetch_add_explicit(unfinished, 1u, memory_order_relaxed)], t,
                              memory_order_relaxed);
    }
}
kernel void position_rest(SHARED) {
    if (t >= plans[KINDS].count) {
        return;
    }
    const uint at = atomic_load_explicit(&unfinished[1 + t], memory_order_relaxed);
    const DeviceWorld g{reinterpret_cast<device uint *>(full + first_slot(SOLVE_CHAIN, n) + at)},
        m{reinterpret_cast<device uint *>(middle + at)};
    phase_position<Chain5, true>(g, m, 1 << 30);
}
kernel void solve_rest(SHARED) {
    if (t >= plans[SOLVE_ANY].count) {
        return;
    }
    const uint from = list[first_slot(SOLVE_ANY, n) + t], at = from >> 4;
    const Islands s = islands[at];
    const b2TimeStep step = time_step(w[at], fl.dt, 300, 30);
    AnyWorld x;
    pack_island(lv, w[at], s, from & 15, step, x);
    solve_any(x);
    put(any_[t], x);
}

inline void strike(device atomic_uint *impact, uint n, uint at) {
    if (!atomic_exchange_explicit(&impact[listed_at(n, at)], 1u, memory_order_relaxed)) {
        const uint k = atomic_fetch_add_explicit(&impact[STRUCK], 1u, memory_order_relaxed);
        atomic_store_explicit(&impact[struck_at(k)], at, memory_order_relaxed);
    }
}
kernel void finish(SHARED) {
    if (frame >= hold[t]) {
        return;
    }
    const Islands s = islands[t];
    FrameListener l{lv, fl, f[t]};
    for (int k = 0; k < s.n; ++k) {
        int kind;
        const uint slot = slot_of(place, count, n, k, t, kind);
        if (slot >= capacity(kind, n)) {
            continue;
        }
        if (kind == SOLVE_ANY) {
            AnyWorld x;
            take(any_[slot], x);
            unpack_island(w[t], s, k, x, l);
        } else {
            FullWorld x;
            take(full[first_slot(kind, n) + slot], x);
            unpack_island(w[t], s, k, x, l);
        }
    }
    step_sync(lv, w[t], s.bodies);
    atomic_store_explicit(&impact[listed_at(n, t)], 0u, memory_order_relaxed);
    for (int k = 0; k < w[t].nc; ++k) {
        const uint slot = w[t].order[k];
        device WContact &c = w[t].c[slot];
        if (!may_hit(lv, w[t], c)) {
            continue;
        }
        if (stays_clear(lv, w[t], c)) {
            c.toi = 1.0f, c.flags |= C_TOI;
            continue;
        }
        const uint at = atomic_fetch_add_explicit(&impact[NEAR], 1u, memory_order_relaxed);
        if (at < near_capacity(n)) {
            atomic_store_explicit(&impact[near_at(n, at)], t << 8 | slot, memory_order_relaxed);
        } else {
            strike(impact, n, t); // solve_toi works out the times that are missing
        }
    }
}
// every body is still at the start of its step here
kernel void impact_times(SHARED) {
    if (t >= plans[KINDS + 1].count) {
        return;
    }
    const uint from = atomic_load_explicit(&impact[near_at(n, t)], memory_order_relaxed), at = from >> 8;
    device WContact &c = w[at].c[from & 255];
    c.toi = impact_time(lv, w[at], c, 0.0f), c.flags |= C_TOI;
    if (c.toi <= TOI_END) {
        strike(impact, n, at);
    }
}
kernel void tail(SHARED) {
    if (frame >= hold[t]) {
        return;
    }
    FrameListener l{lv, fl, f[t]};
    step_tail(lv, w[t], time_step(w[t], fl.dt, 300, 30), l);
    frame_end(lv, fl, w[t], f[t], f[t].cursorBefore);
}
kernel void look(SHARED) {
    Observation x;
    observe(fl, w[t], f[t], x);
    View y;
    view(lv, fl, route, int(points), w[t], f[t], y);
    views[t] = y, seen[t] = x, overflow[t] = w[t].overflow | f[t].overflow << 16 | view_flags(y);
}
kernel void sizes(device uint *out [[buffer(0)]]) {
    out[0] = sizeof(World), out[1] = sizeof(Frame), out[2] = sizeof(Level), out[3] = sizeof(FrameLevel);
    out[4] = SHAPE_BYTES, out[5] = sizeof(ProxyInfo), out[6] = sizeof(TerrainNode), out[7] = sizeof(FrameCollider);
    out[8] = sizeof(Islands), out[9] = sizeof(FullWorld), out[10] = sizeof(AnyWorld), out[11] = sizeof(Middle),
    out[12] = sizeof(Observation), out[13] = 2 * BINS, out[14] = sizeof(View);
}

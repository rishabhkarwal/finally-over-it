// copy worlds over others on the graphics card, so that a search can branch from the ones it keeps
#pragma once
#include "cuda_env.hpp"

__global__ void clone(Pipeline from, Pipeline to, const int2 *pair, int count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(count) * BOTH) {
        return;
    }
    const int2 at = pair[i / BOTH];
    const size_t q = i % BOTH;
    if (q < WORLD_WORDS) {
        to.world[q * to.n + at.y] = from.world[q * from.n + at.x];
    } else {
        to.frame[(q - WORLD_WORDS) * to.n + at.y] = from.frame[(q - WORLD_WORDS) * from.n + at.x];
    }
}
// a kept world is never written to, so the copies cannot overtake each other
inline void clone_all(Env &env, const std::vector<int> &parent) {
    static int2 *there = nullptr;
    if (!there) {
        CK(cudaMalloc(&there, size_t(env.n) * sizeof(int2)));
    }
    std::vector<std::vector<int2>> pairs(size_t(env.parts() * env.parts()));
    for (int t = 0; t < env.n; ++t) {
        if (const int p = parent[size_t(t)]; p != t) {
            pairs[size_t(p / env.each * env.parts() + t / env.each)].push_back({p % env.each, t % env.each});
        }
    }
    for (size_t k = 0; k < pairs.size(); ++k) {
        if (pairs[k].empty()) {
            continue;
        }
        const Pipeline &a = env.part[k / size_t(env.parts())], &b = env.part[k % size_t(env.parts())];
        CK(cudaMemcpy(there, pairs[k].data(), pairs[k].size() * sizeof(int2), cudaMemcpyHostToDevice));
        clone<<<int((pairs[k].size() * BOTH + 255) / 256), 256, 0, b.line>>>(a, b, there, int(pairs[k].size()));
        CK(cudaGetLastError());
        CK(cudaStreamSynchronize(b.line));
    }
}

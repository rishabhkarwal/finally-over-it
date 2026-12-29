#pragma once

// splits work over the processor's cores

#include <algorithm>
#include <atomic>
#include <thread>
#include <vector>

namespace goi {

// small enough for a block's layers to stay in cache
constexpr int BLOCK = 512;

inline int crew_for(int n, int size = BLOCK) {
    return std::clamp(static_cast<int>(std::thread::hardware_concurrency()), 1, std::max(1, (n + size - 1) / size));
}

// runs f(from, to, worker) over 0 to n in blocks of `size`, on crew_for(n, size) threads
template <class F> void in_blocks(int n, const F &f, int size = BLOCK) {
    std::atomic<int> next = 0;
    const auto work = [&](int worker) {
        for (int from = next.fetch_add(size); from < n; from = next.fetch_add(size)) {
            f(from, std::min(n, from + size), worker);
        }
    };
    std::vector<std::jthread> others;
    for (int k = 1; k < crew_for(n, size); k++) {
        others.emplace_back(work, k);
    }
    work(0);
}

} // namespace goi

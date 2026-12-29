// the GPU's sine and cosine against the processor's for every float; it flushes subnormals, so those count as zero
#include "blocks.hpp"
#include "metal.hpp"
#include "sincosf.hpp"
#include <atomic>
#include <bit>

int main() {
    const Gpu g{slurp("build/goi.metal") + R"(
kernel void every_sine(device goi::SinCos *out [[buffer(0)]], constant uint &first [[buffer(1)]],
                       device atomic_uint &slow [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    const float x = as_type<float>(first + i);
    out[i] = goi::sincosf(x);
    if (fabs(x) >= 0x1p-40f && fabs(x) <= 64.0f && quick_sincosf(x).z == 0.0f) {
        atomic_fetch_add_explicit(&slow, 1, memory_order_relaxed);
    }
})"};
    constexpr uint32_t PART = 1U << 26;
    const id<MTLComputePipelineState> sine = g.pipeline("every_sine");
    const id<MTLBuffer> out = g.buffer(sizeof(goi::SinCos) * size_t{PART}), slow = g.buffer(4);
    const auto *got = static_cast<const goi::SinCos *>(out.contents);
    std::atomic<long> wrong = 0;
    long doubted = 0;
    for (uint32_t part = 0; part < 64; ++part) {
        const uint32_t first = part * PART;
        *static_cast<uint32_t *>(slow.contents) = 0;
        const id<MTLCommandBuffer> c = [g.queue commandBuffer];
        const id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
        [e setComputePipelineState:sine];
        [e setBuffer:out offset:0 atIndex:0];
        [e setBytes:&first length:4 atIndex:1];
        [e setBuffer:slow offset:0 atIndex:2];
        [e dispatchThreads:MTLSizeMake(PART, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(sine.maxTotalThreadsPerThreadgroup, 1, 1)];
        [e endEncoding];
        [c commit];
        [c waitUntilCompleted];
        if (c.error != nil) {
            std::fprintf(stderr, "%s\n", c.error.localizedDescription.UTF8String);
            return 1;
        }
        doubted += *static_cast<uint32_t *>(slow.contents);
        goi::in_blocks(
            PART,
            [&](int begin, int end, int) {
                long bad = 0;
                const auto bits = [](float v) {
                    const auto b = std::bit_cast<uint32_t>(v);
                    return (b & 0x7fffffffU) <= 0x00800000U ? b & 0x80000000U : b;
                };
                for (int i = begin; i < end; ++i) {
                    const goi::SinCos want =
                        goi::sincosf(std::bit_cast<float>(bits(std::bit_cast<float>(first + uint32_t(i)))));
                    if (bits(want.sin) != bits(got[i].sin) || bits(want.cos) != bits(got[i].cos)) {
                        ++bad;
                        std::printf("%08x: %08x %08x, not %08x %08x\n", first + uint32_t(i), bits(got[i].sin),
                                    bits(got[i].cos), bits(want.sin), bits(want.cos));
                    }
                }
                wrong += bad;
            },
            1 << 16);
    }
    std::printf("%ld of 4294967296 floats differ; %ld from 2^-40 to 64 took the slow path\n", wrong.load(), doubted);
    return wrong != 0;
}

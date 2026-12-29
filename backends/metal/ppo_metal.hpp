// goi::Ppo with its matrix products on the Apple GPU; losses, Adam and checkpoints stay the processor's
#pragma once
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include "metal.hpp"
#include "ppo.hpp"
#include <array>

class PpoMetal : public goi::Ppo {
  public:
    using Ppo::Ppo;

    double loss(const Batch &b, goi::PpoStats *stats, float *grad) override {
        @autoreleasepool {
            // the cores learn the last rows while the GPU learns the rest, more of them in its pass back
            const int all = b.n + b.demos;
            const int share = all / PIECE / 32 * PIECE;
            const int rows = all - 8 * share;
            const int middle = rows + 3 * share;
            const int pieces = pieces_of(rows);
            lay(b.x.data(), config.inputs, rows);
            id<MTLCommandBuffer> work = [gpu_.queue commandBuffer];
            forward(work, policy, params.data(), pieces, policy_);
            forward(work, critic, params.data() + policy.size(), pieces, critic_);
            [work commit];
            Sum sum = learn(b, rows, middle, grad);
            finish(work);
            // rows past the batch only fill the last piece, and must not teach
            const auto derivatives = [&](const goi::Mlp &net, Work &w) {
                float *dy = w.dy.room(gpu_, area(pieces * PIECE, net.out));
                std::fill(dy + area(rows, net.out), dy + area(pieces * PIECE, net.out), 0.0F);
                return dy;
            };
            float *dy = derivatives(policy, policy_);
            float *dvalue = derivatives(critic, critic_);
            std::vector<Sum> sums(pieces);
            goi::in_blocks(
                rows,
                [&](int from, int to, int) {
                    score(b, from, to, policy_.y.data() + area(from, policy.out), critic_.y.data() + from,
                          dy + area(from, policy.out), dvalue + from, sums[from / PIECE]);
                },
                PIECE);
            if (grad != nullptr) {
                work = [gpu_.queue commandBuffer];
                turn(work, x_, turned_x_, padded(config.inputs), pieces);
                backward(work, policy, pieces, policy_);
                backward(work, critic, pieces, critic_);
                [work commit];
                sum.add(learn(b, middle, all, grad));
                finish(work);
                collect(policy, pieces, policy_, grad);
                collect(critic, pieces, critic_, grad + policy.size());
            } else {
                sum.add(learn(b, middle, all, nullptr));
            }
            for (const Sum &s : sums) {
                sum.add(s);
            }
            return mean_loss(b, sum, stats);
        }
    }

  protected:
    void answer(const goi::Mlp &net, const float *p, const float *x, int n, float *y) override {
        if (n == 0) {
            return; // MPS stops the program at a product of no rows
        }
        @autoreleasepool {
            lay(x, net.in, n);
            id<MTLCommandBuffer> work = [gpu_.queue commandBuffer];
            forward(work, net, p, pieces_of(n), answer_);
            finish(work);
            std::copy_n(answer_.y.data(), area(n, net.out), y);
        }
    }

  private:
    // MPS runs 4 times slower on one tall product than on the same rows in pieces
    static constexpr int PIECE = 4096;
    // max() would turn a NaN into 0 and hide it
    static constexpr const char *SOURCE = R"(
        #include <metal_stdlib>
        using namespace metal;
        kernel void positive(device float *h [[buffer(0)]], uint i [[thread_position_in_grid]]) {
            h[i] = h[i] < 0 ? 0 : h[i];
        }
        kernel void masked(device float *d [[buffer(0)]], device const float *h [[buffer(1)]],
                           uint i [[thread_position_in_grid]]) {
            d[i] = h[i] > 0 ? d[i] : 0;
        }
        // each piece of `a` on its side, 4 rows by 4 columns at a time
        kernel void turned(device const float4 *a [[buffer(0)]], device float4 *to [[buffer(1)]],
                           constant uint2 &piece [[buffer(2)]], uint2 i [[thread_position_in_grid]]) {
            const uint wide = piece.x / 4, tall = piece.y / 4;
            device const float4 *from = a + i.y * 4 * wide + i.x;
            const float4x4 t = transpose(float4x4(from[0], from[wide], from[2 * wide], from[3 * wide]));
            device float4 *out = to + (i.y / tall * piece.x + i.x * 4) * tall + i.y % tall;
            for (uint k = 0; k < 4; k++) {
                out[k * tall] = t[k];
            }
        })";

    // shared memory that only grows
    class Memory {
      public:
        float *room(const Gpu &gpu, std::size_t count) {
            const std::size_t bytes = count * sizeof(float);
            if (bytes > buffer_.length) {
                if (bytes > REPEAT / 2) {
                    throw std::runtime_error("PpoMetal: the minibatch is too large");
                }
                std::vector<id<MTLBuffer>> refused; // held, so that the next one lies elsewhere
                for (buffer_ = gpu.buffer(bytes); garbled(buffer_); buffer_ = gpu.buffer(bytes)) {
                    refused.push_back(buffer_);
                }
                if (buffer_ == nil) {
                    throw std::runtime_error("PpoMetal: no memory for " + std::to_string(bytes) + " bytes");
                }
            }
            return data();
        }
        [[nodiscard]] float *data() const { return static_cast<float *>(buffer_.contents); }
        [[nodiscard]] id<MTLBuffer> buffer() const { return buffer_; }
        // the first `columns` of rows `stride` long; one matrix a piece, `apart` rows from the next
        [[nodiscard]] MPSMatrix *matrix(int pieces, int rows, int columns, int stride, int apart) const {
            const NSUInteger row = stride * sizeof(float);
            MPSMatrixDescriptor *shape = [MPSMatrixDescriptor matrixDescriptorWithRows:rows
                                                                               columns:columns
                                                                              matrices:pieces
                                                                              rowBytes:row
                                                                           matrixBytes:row * apart
                                                                              dataType:MPSDataTypeFloat32];
            return [[MPSMatrix alloc] initWithBuffer:buffer_ descriptor:shape];
        }

      private:
        static constexpr std::uint64_t REPEAT = 1ULL << 31U;
        id<MTLBuffer> buffer_ = nil;
        // MPS writes NaN, with no error, where the low half of an output's address is a NaN's bits
        static bool garbled(id<MTLBuffer> b) {
            constexpr std::uint64_t FIRST = 0x7F800000;
            constexpr std::uint64_t LENGTH = 0x800000;
            const std::uint64_t past = (b.gpuAddress - FIRST) % REPEAT;
            return past < LENGTH || past + b.length > REPEAT;
        }
    };
    // hidden layers end in a column of ones like the inputs, so one product covers weights and biases
    struct Work {
        std::array<Memory, 3> weights, grads; // of each layer, once for each piece
        Memory h1, h2, y, dy, d1, d2, turned_h1, turned_h2;
        int hidden = 0, rows = 0; // what the ones are set for
    };
    Gpu gpu_{SOURCE};
    id<MTLComputePipelineState> positive_ = gpu_.pipeline("positive");
    id<MTLComputePipelineState> masked_ = gpu_.pipeline("masked");
    id<MTLComputePipelineState> turned_ = gpu_.pipeline("turned");
    Memory x_, turned_x_;
    Work policy_, critic_, answer_;

    static std::size_t area(int a, int b) { return static_cast<std::size_t>(a) * b; }
    static int pieces_of(int rows) { return (rows + PIECE - 1) / PIECE; }
    static int padded(int width) { return (width + 1 + 7) / 8 * 8; }

    // rows of `width` values into padded rows that end in a one
    void lay(const float *x, int width, int rows) {
        const int stride = padded(width);
        const int all = pieces_of(rows) * PIECE;
        float *to = x_.room(gpu_, area(all, stride));
        goi::in_blocks(all, [&](int first, int last, int) {
            for (int i = first; i < last; i++) {
                float *row = to + area(i, stride);
                std::fill_n(row, stride, 0.0F);
                if (i < rows) {
                    std::copy_n(x + area(i, width), width, row);
                }
                row[width] = 1.0F;
            }
        });
    }
    static std::array<std::pair<int, int>, 3> layers(const goi::Mlp &net) {
        return {{{net.in, net.hidden}, {net.hidden, net.hidden}, {net.hidden, net.out}}};
    }
    void multiply(id<MTLCommandBuffer> work, MPSMatrix *left, bool flip_left, MPSMatrix *right, bool flip_right,
                  MPSMatrix *result) const {
        MPSMatrixMultiplication *product =
            [[MPSMatrixMultiplication alloc] initWithDevice:gpu_.device
                                              transposeLeft:flip_left
                                             transposeRight:flip_right
                                                 resultRows:result.rows
                                              resultColumns:result.columns
                                            interiorColumns:flip_left ? left.rows : left.columns
                                                      alpha:1.0
                                                       beta:0.0];
        product.batchSize = result.matrices;
        [product encodeToCommandBuffer:work leftMatrix:left rightMatrix:right resultMatrix:result];
    }
    static void each_value(id<MTLCommandBuffer> work, id<MTLComputePipelineState> kernel, std::size_t count,
                           const Memory &a, const Memory &b) {
        id<MTLComputeCommandEncoder> encoder = [work computeCommandEncoder];
        [encoder setComputePipelineState:kernel];
        [encoder setBuffer:a.buffer() offset:0 atIndex:0];
        [encoder setBuffer:b.buffer() offset:0 atIndex:1];
        [encoder dispatchThreads:MTLSizeMake(count, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(kernel.maxTotalThreadsPerThreadgroup, 1, 1)];
        [encoder endEncoding];
    }
    // MPS multiplies by a matrix it must transpose itself 4 times slower
    void turn(id<MTLCommandBuffer> work, const Memory &a, Memory &to, int width, int pieces) {
        to.room(gpu_, area(pieces * PIECE, width));
        const std::array<std::uint32_t, 2> piece{static_cast<std::uint32_t>(width), PIECE};
        id<MTLComputeCommandEncoder> encoder = [work computeCommandEncoder];
        [encoder setComputePipelineState:turned_];
        [encoder setBuffer:a.buffer() offset:0 atIndex:0];
        [encoder setBuffer:to.buffer() offset:0 atIndex:1];
        [encoder setBytes:piece.data() length:sizeof piece atIndex:2];
        [encoder dispatchThreads:MTLSizeMake(width / 4, pieces * PIECE / 4, 1)
            threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [encoder endEncoding];
    }
    static void finish(id<MTLCommandBuffer> work) {
        if (work.status < MTLCommandBufferStatusCommitted) {
            [work commit];
        }
        [work waitUntilCompleted];
        if (work.status != MTLCommandBufferStatusCompleted) {
            throw std::runtime_error(std::string("PpoMetal: ") + work.error.localizedDescription.UTF8String);
        }
    }

    // the hidden layers' memory, with their columns of ones set
    void ready(Work &w, int hidden, int rows) {
        if (w.hidden == hidden && w.rows >= rows) {
            return;
        }
        const int stride = padded(hidden);
        for (Memory *h : {&w.h1, &w.h2}) {
            float *to = h->room(gpu_, area(rows, stride));
            for (int i = 0; i < rows; i++) {
                std::fill_n(to + area(i, stride) + hidden, stride - hidden, 0.0F);
                to[area(i, stride) + hidden] = 1.0F;
            }
        }
        w.hidden = hidden, w.rows = rows;
    }
    void forward(id<MTLCommandBuffer> work, const goi::Mlp &net, const float *p, int pieces, Work &w) {
        const int rows = pieces * PIECE;
        ready(w, net.hidden, rows);
        w.y.room(gpu_, area(rows, net.out));
        const std::array<const Memory *, 4> through{&x_, &w.h1, &w.h2, &w.y};
        int layer = 0;
        for (const auto [in, out] : layers(net)) {
            const int tall = padded(in);
            float *copies = w.weights[layer].room(gpu_, area(pieces * tall, out));
            for (int k = 0; k < pieces; k++) {
                float *end = std::copy_n(p, area(in + 1, out), copies + area(k * tall, out));
                std::fill_n(end, area(tall - in - 1, out), 0.0F);
            }
            p += area(in + 1, out);
            const bool last = layer == 2;
            const Memory &result = *through[layer + 1];
            multiply(work, through[layer]->matrix(pieces, PIECE, tall, tall, PIECE), false,
                     w.weights[layer].matrix(pieces, tall, out, out, tall), false,
                     result.matrix(pieces, PIECE, out, last ? out : padded(out), PIECE));
            if (!last) {
                each_value(work, positive_, area(rows, padded(out)), result, result);
            }
            layer++;
        }
    }
    void backward(id<MTLCommandBuffer> work, const goi::Mlp &net, int pieces, Work &w) {
        const int stride = padded(net.hidden);
        const std::size_t size = area(pieces * PIECE, stride);
        w.d1.room(gpu_, size);
        w.d2.room(gpu_, size);
        const std::array<const Memory *, 3> inputs{&x_, &w.h1, &w.h2};
        const std::array<const Memory *, 3> turned{&turned_x_, &w.turned_h1, &w.turned_h2};
        const std::array<const Memory *, 3> slopes{&w.d1, &w.d2, &w.dy};
        turn(work, w.h1, w.turned_h1, stride, pieces);
        turn(work, w.h2, w.turned_h2, stride, pieces);
        for (int layer = 2; layer >= 0; layer--) {
            const auto [in, out] = layers(net)[layer];
            const int tall = padded(in);
            w.grads[layer].room(gpu_, area(pieces * tall, out));
            MPSMatrix *slope = slopes[layer]->matrix(pieces, PIECE, out, layer == 2 ? out : stride, PIECE);
            multiply(work, turned[layer]->matrix(pieces, tall, PIECE, PIECE, tall), false, slope, false,
                     w.grads[layer].matrix(pieces, tall, out, out, tall));
            if (layer > 0) {
                const Memory &before = *slopes[layer - 1];
                multiply(work, slope, false, w.weights[layer].matrix(pieces, in, out, out, tall), true,
                         before.matrix(pieces, PIECE, in, stride, PIECE));
                each_value(work, masked_, size, before, *inputs[layer]);
            }
        }
    }
    // adds the pieces' gradients
    static void collect(const goi::Mlp &net, int pieces, const Work &w, float *grad) {
        int layer = 0;
        for (const auto [in, out] : layers(net)) {
            const std::size_t count = area(in + 1, out);
            for (int k = 0; k < pieces; k++) {
                cblas_saxpy(static_cast<int>(count), 1.0F, w.grads[layer].data() + area(k * padded(in), out), 1, grad,
                            1);
            }
            grad += count;
            layer++;
        }
    }
};

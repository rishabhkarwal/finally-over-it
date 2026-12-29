// a Metal device, its queue and source compiled at run time, since the offline compiler is not installed
#pragma once
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
struct Gpu {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLLibrary> library;
    explicit Gpu(const std::string &source) {
        MTLCompileOptions *op = [MTLCompileOptions new];
        op.mathMode = MTLMathModeSafe;
        NSError *e = nil;
        library = [device newLibraryWithSource:@(source.c_str()) options:op error:&e];
        if (!library) {
            std::fprintf(stderr, "%s\n", e.localizedDescription.UTF8String), std::exit(1);
        }
    }
    id<MTLComputePipelineState> pipeline(const char *name) const {
        NSError *e = nil;
        id<MTLComputePipelineState> p =
            [device newComputePipelineStateWithFunction:[library newFunctionWithName:@(name)] error:&e];
        if (!p) {
            std::fprintf(stderr, "%s: %s\n", name, e.localizedDescription.UTF8String), std::exit(1);
        }
        return p;
    }
    id<MTLBuffer> buffer(size_t bytes) const {
        return [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    }
};
inline std::string slurp(const char *path) {
    std::ifstream f(path);
    if (!f) {
        std::perror(path), std::exit(1);
    }
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

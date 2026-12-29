// usage: train_gpu <run dir> <minutes> <worlds> <frames.bin>...
#include <cstdlib>
#include "cuda_env.hpp"
#include "ppo_cuda.hpp"
#include "train.hpp"
int main(int argc, char **argv) {
    // four parts use more streams than the default 8 hardware queues, which would then wait on each other for nothing
    setenv("CUDA_DEVICE_MAX_CONNECTIONS", "32", 0);
    return train<PpoCuda>(argc, argv);
}

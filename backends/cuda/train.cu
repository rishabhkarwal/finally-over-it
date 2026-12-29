// usage: train_gpu <run dir> <minutes> <worlds> <frames.bin>...
#include <cstdlib>
#include <cstring>
#include "cuda_env.hpp"
#include "ppo_cuda.hpp"
#include "train.hpp"
int main(int argc, char **argv) {
    // four parts use more streams than the default 8 hardware queues, which would then wait on each other for nothing
    setenv("CUDA_DEVICE_MAX_CONNECTIONS", "32", 0);
    cudaDeviceProp card;
    CK(cudaGetDeviceProperties(&card, 0));
    // GTX cards have no tensor cores: a GTX 1650 learns at 58,900 actions/s in 32 bits, 25,300 in 16
    return std::strstr(card.name, "GTX") ? train<PpoCudaOf<float>>(argc, argv) : train<PpoCuda>(argc, argv);
}

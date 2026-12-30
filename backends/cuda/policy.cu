// usage: policy_gpu <ppo.bin> <worlds> <climb> <frames.bin>...
#include "cuda_env.hpp"
#include "ppo_cuda.hpp"
#include "train.hpp"
#include "score.hpp"
int main(int argc, char **argv) {
    return score_main<PpoCuda>(argc, argv);
}

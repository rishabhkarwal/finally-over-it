#define SURE // worlds where the game would read leftover memory are dropped
#include "cuda_env.hpp"
#include "ppo_cuda.hpp"
#include "train.hpp"
#include "explore.hpp"
int main(int argc, char **argv) {
    return explore_main<PpoCuda>(argc, argv);
}

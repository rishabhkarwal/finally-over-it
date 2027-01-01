#define SURE // worlds where the game would read leftover memory are dropped
#include "clone.hpp"
#include "cuda_env.hpp"
#include "ppo_cuda.hpp"
#include "train.hpp"
#include "follow.hpp"
int main(int argc, char **argv) {
    return follow_main(argc, argv);
}

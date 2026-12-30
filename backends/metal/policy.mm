// usage: metal_policy <ppo.bin> <worlds> <climb> <frames.bin>...
#include <Box2D/Dynamics/Contacts/b2Contact.h>
#include "metal_env.hpp"
#include "ppo_metal.hpp"
#include "train.hpp"
#include "score.hpp"
int main(int argc, char **argv) {
    return score_main<PpoMetal>(argc, argv);
}

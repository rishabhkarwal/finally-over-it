// usage: score_cpu <ppo.bin> <worlds> <climb> <frames.bin>...
#include <string>
#include <Box2D/Dynamics/Contacts/b2Contact.h>
#include "cpu_env.hpp"
#include "ppo.hpp"
#include "train.hpp"
#include "score.hpp"
int main(int argc, char **argv) {
    return score_main<goi::Ppo>(argc, argv);
}

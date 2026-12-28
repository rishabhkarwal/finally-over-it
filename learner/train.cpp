// usage: train_cpu <run dir> <minutes> <worlds> <frames.bin>...
#include <string>
#include <Box2D/Dynamics/Contacts/b2Contact.h>
#include "cpu_env.hpp"
#include "ppo.hpp"
#include "train.hpp"
int main(int argc, char **argv) {
    return train<goi::Ppo>(argc, argv);
}

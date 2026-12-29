// usage: metal_train <run dir> <minutes> <worlds> <frames.bin>...
#include <Box2D/Dynamics/Contacts/b2Contact.h>
#include "metal_env.hpp"
#include "ppo_metal.hpp"
#include "train.hpp"
int main(int argc, char **argv) {
    return train<PpoMetal>(argc, argv);
}

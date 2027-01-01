#define SURE // worlds where the game would read leftover memory are dropped
#include <Box2D/Dynamics/Contacts/b2Contact.h>
#include "metal_env.hpp"
#include "ppo_metal.hpp"
#include "train.hpp"
#include "search.hpp"
int main(int argc, char **argv) {
    return search_main<PpoMetal>(argc, argv);
}

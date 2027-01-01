#define SURE // worlds where the game would read leftover memory are dropped
#include <string>
#include <Box2D/Dynamics/Contacts/b2Contact.h>
#include "cpu_env.hpp"
#include "ppo.hpp"
#include "train.hpp"
#include "follow.hpp"
int main(int argc, char **argv) {
    return follow_main(argc, argv);
}

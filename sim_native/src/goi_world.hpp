// native world that replays world_spec.json from the pybox2d oracle
//
// every calibration is already resolved in the spec, so this only makes plain Box2D 2.3.1 calls and can't drift from the oracle
#pragma once
#include <Box2D/Box2D.h>
#include <string>
#include <vector>

namespace goi {

struct GOIWorld {
    b2World* world = nullptr;
    std::vector<b2Body*> bodies;   // index-aligned with spec "bodies"
    b2RevoluteJoint* hj = nullptr;  // hinge Hub<->Slider, the wrist motor
    b2PrismaticJoint* sj = nullptr;  // slider Slider<->Handle, the telescoping pole

    // rig bodies the control law reads by name, from spec "rig_roles"
    b2Body* pot = nullptr;  // Player, the pot (PlayerControl.transform)
    b2Body* hub = nullptr;  // Hub, owns hj and is the bearing reference
    b2Body* tip = nullptr;  // Tip, the hammer head
    b2Body* cursor = nullptr;  // Cursor, kinematic MovePosition target

    float dt = 1.0f / 120.0f;
    int velIters = 300, posIters = 30;

    // build from a resolved spec file; b2Settings stay stock, as world.py sets none
    explicit GOIWorld(const std::string& spec_path);
    ~GOIWorld();

    void step();  // one solver step at GOI settings

    b2Body* body(int i) const { return bodies[i]; }
};

}  // namespace goi

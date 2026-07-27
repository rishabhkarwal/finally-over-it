// build from world_spec.json, turn motors off, settle N steps and dump every body to JSON for diff_trajectory.py
//
// a t=0 diff would match trivially, as both sides build from the same spec; the settle is what predicts the rec gate
#include "../src/goi_world.hpp"
#include "../third_party/json.hpp"
#include <cstdio>
#include <fstream>

using json = nlohmann::json;

int main(int argc, char** argv) {
    const char* spec = argc > 1 ? argv[1] : "sim_native/world_spec.json";
    const char* out  = argc > 2 ? argv[2] : "sim_native/settle_native.json";
    int steps = argc > 3 ? atoi(argv[3]) : 600;

    goi::GOIWorld w(spec);

    // motors off, so the settle is pure gravity
    if (w.hj) { w.hj->EnableMotor(false); }
    if (w.sj) { w.sj->EnableMotor(false); }

    for (int i = 0; i < steps; ++i) w.step();

    json arr = json::array();
    for (size_t i = 0; i < w.bodies.size(); ++i) {
        b2Body* b = w.bodies[i];
        b2Vec2 p = b->GetPosition();
        b2Vec2 v = b->GetLinearVelocity();
        arr.push_back({
            {"i", (int)i},
            {"pos", {p.x, p.y}},
            {"angle", b->GetAngle()},
            {"vel", {v.x, v.y}},
            {"av", b->GetAngularVelocity()},
        });
    }
    std::ofstream f(out);
    f << arr.dump();
    printf("settle_native: %zu bodies, %d steps -> %s\n", w.bodies.size(), steps, out);
    return 0;
}

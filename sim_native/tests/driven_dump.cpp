// native side of the driven diff: run a scripted mouse sequence through tick, step and after_step, and dump every body's final pose like settle_dump.cpp
//
// tests/driven_oracle.py runs the same sequence in pybox2d, and diff_trajectory gates the two
// this covers what the motors-off settle can't: motor drive, reaction-torque feedback and the kinematic cursor
#include "../src/goi_world.hpp"
#include "../src/control.hpp"
#include <cstdio>
#include <cmath>
#include <string>

using namespace goi;

// scripted mouse sequence, shared with driven_oracle.py; drive, reversals and a burst exercise the reshape, reach clamp and torque feedback
static void mouse_at(int t, double& dx, double& dy) {
    if (t < 60)        { dx = 0.03; dy = 0.00; }
    else if (t < 120)  { dx = 0.00; dy = 0.04; }
    else if (t < 180)  { dx = -0.05; dy = -0.02; }
    else if (t < 240)  { dx = 0.02 * std::sin(t * 0.3); dy = 0.02 * std::cos(t * 0.2); }
    else if (t < 300)  { dx = 0.12; dy = -0.08; }  // burst, hits the reach clamp
    else               { dx = 0.00; dy = 0.00; }  // release and settle
}

int main(int argc, char** argv) {
    std::string spec = argc > 1 ? argv[1] : "world_spec.json";
    std::string out  = argc > 2 ? argv[2] : "driven_native.json";
    // bit identity holds only for ~40 steps: double-ULP ordering in terms like current_deg = RAD2DEG*atan2(~pi) - 180 - offset is amplified by the stiff solver; the rec gate is the real check
    int steps = argc > 3 ? atoi(argv[3]) : 40;

    GOIWorld w(spec);
    HammerControl ctl(&w, spec);
    ctl.snap_cursor_to_hammer(true);

#ifdef GOI_CTL_TRACE
    const char* tracepath = getenv("GOI_TRACE");
    if (tracepath) ctl.trace = fopen(tracepath, "w");
#endif

    for (int t = 0; t < steps; ++t) {
        double dx, dy; mouse_at(t, dx, dy);
        ctl.tick(dx, dy);
        w.step();
        ctl.after_step();
    }

    FILE* f = fopen(out.c_str(), "w");
    fprintf(f, "[");
    for (size_t i = 0; i < w.bodies.size(); ++i) {
        b2Body* b = w.bodies[i];
        b2Vec2 p = b->GetPosition();
        b2Vec2 v = b->GetLinearVelocity();
        fprintf(f, "%s{\"i\":%zu,\"pos\":[%.17g,%.17g],\"angle\":%.17g,"
                   "\"vel\":[%.17g,%.17g],\"av\":%.17g}",
                i ? "," : "", i, p.x, p.y, b->GetAngle(),
                v.x, v.y, b->GetAngularVelocity());
    }
    fprintf(f, "]");
    fclose(f);
    printf("driven_native: %zu bodies, %d steps -> %s\n", w.bodies.size(), steps, out.c_str());
    return 0;
}

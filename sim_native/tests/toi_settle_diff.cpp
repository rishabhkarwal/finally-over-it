// check that the TOI-off reset settle changes nothing: settle each placed pose 60 frames with step() and with settle_step() and report the largest body position delta
#include "../src/goi_world.hpp"
#include "../src/control.hpp"
#include "../third_party/json.hpp"
#include <cstdio>
#include <cmath>
#include <fstream>
#include <string>

using namespace goi;
using json = nlohmann::json;
static const char* RIG[7] =
    {"Player", "Hub", "Slider", "Handle", "PoleMiddle", "Tip", "Cursor"};
static b2Body* rig_by_name(GOIWorld& w, const json& spec, const std::string& n) {
    return w.bodies[(int)spec["rig_roles"][n]];
}

// settle one placed pose; toi=true uses step(), false settle_step()
static void settle(const json& pose, const json& spec, const std::string& specpath,
                   double press_mag, int steps, bool toi, double out[7][2]) {
    GOIWorld w(specpath);
    for (const char* nm : RIG) {
        const auto& s = pose["rig"][nm];
        b2Body* b = rig_by_name(w, spec, nm);
        b->SetTransform(b2Vec2((float)s["pos"][0], (float)s["pos"][1]), (float)s["angle"]);
        b->SetLinearVelocity(b2Vec2((float)s["vel"][0], (float)s["vel"][1]));
        b->SetAngularVelocity((float)s["av"]);
    }
    HammerControl ctl(&w, specpath);
    ctl.snap_cursor_to_hammer(true);
    bool has_press = !pose["press_dir"].is_null();
    double pdx = 0, pdy = 0;
    if (has_press) { pdx = pose["press_dir"][0]; pdy = pose["press_dir"][1]; }
    for (int t = 0; t < steps; ++t) {
        ctl.tick(has_press ? pdx * press_mag : 0.0, has_press ? pdy * press_mag : 0.0);
        if (toi) w.step(); else w.settle_step();
        ctl.after_step();
    }
    int k = 0;
    for (const char* nm : RIG) {
        b2Vec2 p = rig_by_name(w, spec, nm)->GetPosition();
        out[k][0] = p.x; out[k][1] = p.y; ++k;
    }
}

int main(int argc, char** argv) {
    std::string specpath = argc > 1 ? argv[1] : "world_spec.json";
    std::string posespath = argc > 2 ? argv[2] : "rec_poses.json";
    int steps = argc > 3 ? atoi(argv[3]) : 60;
    std::ifstream sf(specpath); json spec; sf >> spec;
    std::ifstream pf(posespath); json doc; pf >> doc;
    double press_mag = doc.value("press_mag", 3.0);
    const auto& poses = doc["poses"];
    double gmax = 0; int gmax_i = -1;
    for (size_t pi = 0; pi < poses.size(); ++pi) {
        double on[7][2], off[7][2];
        settle(poses[pi], spec, specpath, press_mag, steps, true, on);
        settle(poses[pi], spec, specpath, press_mag, steps, false, off);
        double m = 0;
        for (int k = 0; k < 7; ++k) {
            double dx = on[k][0]-off[k][0], dy = on[k][1]-off[k][1];
            double d = std::sqrt(dx*dx+dy*dy);
            if (d > m) m = d;
        }
        if (m > gmax) { gmax = m; gmax_i = (int)pi; }
        printf("pose %2zu  max_body_delta = %.9e\n", pi, m);
    }
    printf("\nGLOBAL MAX delta (TOI-on vs TOI-off settle) = %.9e at pose %d\n", gmax, gmax_i);
    printf("%s\n", gmax < 1e-3 ? "PASS: fidelity-neutral (< 1mm)" : "REVIEW: delta exceeds 1mm");
    return 0;
}

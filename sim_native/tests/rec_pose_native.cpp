// native side of the rec-gate check: replay each placed pose from rec_poses.json for `steps` control-active frames, then dump the 7 rig bodies by name, as tests/rec_pose_oracle.py
#include "../src/goi_world.hpp"
#include "../src/control.hpp"
#include "../third_party/json.hpp"
#include <cstdio>
#include <cmath>
#include <fstream>
#include <string>
#include <map>

using namespace goi;
using json = nlohmann::json;

static const char* RIG[7] =
    {"Player", "Hub", "Slider", "Handle", "PoleMiddle", "Tip", "Cursor"};

// rig body by canonical name from spec rig_roles
static b2Body* rig_by_name(GOIWorld& w, const json& spec, const std::string& n) {
    return w.bodies[(int)spec["rig_roles"][n]];
}

int main(int argc, char** argv) {
    std::string specpath = "world_spec.json";
    std::string posespath = "rec_poses.json";
    int steps = argc > 1 ? atoi(argv[1]) : 60;
    int only = argc > 2 ? atoi(argv[2]) : -1;
    std::string out = argc > 3 ? argv[3] : "rec_native.json";

    std::ifstream sf(specpath); json spec; sf >> spec;
    std::ifstream pf(posespath); json doc; pf >> doc;
    double press_mag = doc.value("press_mag", 3.0);
    const auto& poses = doc["poses"];

    json results = json::array();
    for (size_t pi = 0; pi < poses.size(); ++pi) {
        if (only >= 0 && (int)pi != only) continue;
        const auto& pose = poses[pi];

        GOIWorld w(specpath);
        // apply the placed rig state by name
        for (const char* nm : RIG) {
            const auto& s = pose["rig"][nm];
            b2Body* b = rig_by_name(w, spec, nm);
            b->SetTransform(b2Vec2((float)s["pos"][0], (float)s["pos"][1]),
                            (float)s["angle"]);
            b->SetLinearVelocity(b2Vec2((float)s["vel"][0], (float)s["vel"][1]));
            b->SetAngularVelocity((float)s["av"]);
        }

        HammerControl ctl(&w, specpath);
        ctl.snap_cursor_to_hammer(true);

        bool has_press = !pose["press_dir"].is_null();
        double pdx = 0, pdy = 0;
        if (has_press) { pdx = pose["press_dir"][0]; pdy = pose["press_dir"][1]; }

        for (int t = 0; t < steps; ++t) {
            if (has_press) ctl.tick(pdx * press_mag, pdy * press_mag);
            else           ctl.tick(0.0, 0.0);
            w.step();
            ctl.after_step();
        }

        json rig = json::object();
        for (const char* nm : RIG) {
            b2Body* b = rig_by_name(w, spec, nm);
            b2Vec2 p = b->GetPosition(); b2Vec2 v = b->GetLinearVelocity();
            rig[nm] = { {"pos", {p.x, p.y}}, {"angle", b->GetAngle()},
                        {"vel", {v.x, v.y}}, {"av", b->GetAngularVelocity()} };
        }
        results.push_back({ {"frame", pose["frame"]}, {"py", pose["py"]},
                            {"rig", rig} });
    }

    std::ofstream of(out); of << results.dump();
    printf("rec_native: %zu poses x %d steps -> %s\n", results.size(), steps, out.c_str());
    return 0;
}

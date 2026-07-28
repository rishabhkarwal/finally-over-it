// diagnose slow resets: place the rig at each (px, py) from argv, run one step and report the deepest rig-terrain penetration and the TOI contact count; deep and many marks a bad spawn
#include "../src/goi_world.hpp"
#include "../third_party/json.hpp"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <cmath>

using namespace goi;
using json = nlohmann::json;

// canonical placed rig offsets, as WorldPool::place
struct Off { int role; float dx, dy, angle; };
static const Off OFF[7] = {
    {5, 0.0f, 0.0f, -0.001560324f}, {3, 0.032236900f, 0.353165390f, 0.0f},
    {2, 0.032236900f, 0.353165620f, -0.653677118f}, {10, -0.257493100f, 0.575106500f, 2.487915501f},
    {9, 0.674020000f, -0.136132480f, 2.489490224f}, {11, 1.564100000f, -0.772900000f, 2.507881055f},
    {13, 1.564100000f, -0.772900000f, 0.0f},
};

// count touching contacts for the rig placed at (px, py)
static int touching_at(GOIWorld& w, float px, float py) {
    for (const auto& o : OFF) {
        b2Body* b = w.bodies[o.role];
        b->SetTransform(b2Vec2(px + o.dx, py + o.dy), o.angle);
        b->SetLinearVelocity(b2Vec2(0,0)); b->SetAngularVelocity(0);
    }
    w.step();
    int ntoi = 0;
    for (b2Contact* c = w.world->GetContactList(); c; c = c->GetNext())
        if (c->IsTouching()) ++ntoi;
    return ntoi;
}

int main(int argc, char** argv) {
    std::string specpath = "world_spec.json";
    // "sanitize" reads px, py pairs from the JSON in argv[2] and writes the lift (dy >= 0) that gets contacts to THRESH or fewer; otherwise probe
    std::ifstream sf(specpath); json spec; sf >> spec;
    const int THRESH = 8;  // a healthy start spawn has 6 touching
    const float STEP = 0.25f;  // lift step in units
    const float MAXLIFT = 8.0f;  // give up past this many units

    if (argc >= 3 && std::string(argv[1]) == "sanitize") {
        std::ifstream pf(argv[2]); json pts; pf >> pts;  // [[px, py], ...]
        json lifts = json::array();
        for (const auto& pt : pts) {
            float px = pt[0], py = pt[1];
            GOIWorld w(specpath);
            float lift = 0;
            int t = touching_at(w, px, py);
            while (t > THRESH && lift < MAXLIFT) {
                lift += STEP;
                GOIWorld w2(specpath);
                t = touching_at(w2, px, py + lift);
            }
            lifts.push_back(lift);
        }
        std::ofstream out(argv[3]); out << lifts.dump();
        fprintf(stderr, "wrote %zu lifts to %s\n", lifts.size(), argv[3]);
        return 0;
    }

    // probe mode: px, py pairs on the command line
    for (int a = 1; a + 1 < argc; a += 2) {
        float px = atof(argv[a]), py = atof(argv[a+1]);
        GOIWorld w(specpath);
        int t = touching_at(w, px, py);
        int nc = 0;
        for (b2Contact* c = w.world->GetContactList(); c; c = c->GetNext()) ++nc;
        printf("spawn (%8.2f,%8.2f)  contacts=%3d touching=%3d\n", px, py, nc, t);
    }
    return 0;
}

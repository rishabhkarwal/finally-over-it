// multi-world obs harness: place the spawn on world 0, snap, calibrate and settle, then dump world 0's 85 physics dims for tests/pool_obs_oracle.py; also times an N-world step
#include "../src/world_pool.hpp"
#include "../third_party/json.hpp"
#include <cstdio>
#include <fstream>
#include <chrono>
#include <string>

using namespace goi;
using json = nlohmann::json;

// canonical spawn, as backend.py CANONICAL
static constexpr double CANON_ANGLE_DEG = -1109.8397;
static constexpr double CANON_EXT = -0.7706918;

int main(int argc, char** argv) {
    std::string spec = "world_spec.json";
    int N = argc > 1 ? atoi(argv[1]) : 64;
    std::string out = argc > 2 ? argv[2] : "pool_obs_native.json";

    WorldPool pool(spec, N);

    // world 0 starts at the spec's rest pose; snap, settle and calibrate like SimBackend._do_reset
    pool.snap_all(true);
    for (int t = 0; t < 30; ++t) {
        std::vector<float> a(2 * N, 0.0f), o(OBS_PHYS * N);
        pool.step(a.data(), o.data());
    }
    // mid-reset snap(reset=False), 30 outer zero-input steps (rest at frame 60, like the rec gate), then calibrate
    for (int i = 0; i < N; ++i) pool.ctl(i).snap_cursor_to_hammer(false);
    for (int t = 0; t < 30; ++t) {
        std::vector<float> a(2 * N, 0.0f), o(OBS_PHYS * N);
        pool.step(a.data(), o.data());
    }
    pool.calibrate(CANON_ANGLE_DEG, CANON_EXT);

    // final observation
    std::vector<float> obs(OBS_PHYS * N);
    pool.observe(obs.data());

    json arr = json::array();
    for (int d = 0; d < OBS_PHYS; ++d) arr.push_back(obs[d]);  // world 0
    std::ofstream of(out); of << arr.dump();
    printf("pool_obs_native: N=%d obs_dim=%d -> %s\n", N, OBS_PHYS, out.c_str());

    // timing: 100 zero-action steps over all N worlds
    std::vector<float> a(2 * N, 0.0f), o(OBS_PHYS * N);
    auto t0 = std::chrono::high_resolution_clock::now();
    int STEPS = 100;
    for (int t = 0; t < STEPS; ++t) pool.step(a.data(), o.data());
    auto t1 = std::chrono::high_resolution_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    double sps = (double)N * STEPS / sec;
    printf("timing: %d worlds x %d steps in %.3fs -> %.0f world-steps/s\n",
           N, STEPS, sec, sps);
    return 0;
}

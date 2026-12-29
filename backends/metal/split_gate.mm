// worlds stepped by the GPU, by the processor's cores and by both must agree; usage: <worlds> <steps> <frames.bin>...
#include <random>
#include <Box2D/Dynamics/Contacts/b2Contact.h>
#include "metal_env.hpp"

int main(int argc, char **argv) {
    if (argc < 4) {
        return 2;
    }
    const int n = std::atoi(argv[1]), steps = std::atoi(argv[2]);
    Captures c(argv + 3);
    std::vector<std::unique_ptr<Env>> envs;
    for (const char *share : {"1", "0", "0.4"}) {
        setenv("SHARE", share, 1), envs.push_back(std::make_unique<Env>(c, n));
        for (int t = 0; t < n; ++t) {
            const size_t from = size_t(t) % c.in.size();
            envs.back()->worlds()[t] = c.in[from], envs.back()->frames()[t] = c.frameIn[from];
        }
    }
    std::mt19937 rng(1);
    std::normal_distribution<float> normal;
    std::vector<int> apart(envs.size());
    int broken = 0;
    for (int s = 0; s < steps; ++s) {
        for (int t = 0; t < n; ++t) {
            const b2Vec2 mouse(normal(rng) * 2, normal(rng) * 2);
            for (const auto &env : envs) {
                env->mouse()[t] = mouse;
            }
        }
        for (const auto &env : envs) {
            env->step(4);
        }
    }
    for (int t = 0; t < n; ++t) {
        broken += envs[0]->overflow()[t] != 0;
        for (size_t k = 1; k < envs.size(); ++k) {
            apart[k] += std::memcmp(&envs[0]->views()[t], &envs[k]->views()[t], sizeof(View)) != 0 ||
                        envs[0]->overflow()[t] != envs[k]->overflow()[t];
        }
    }
    std::printf(
        "of %d worlds after %d steps of 4 frames, %d broken; differ from the GPU's: %d on the cores, %d on both\n", n,
        steps, broken, apart[1], apart[2]);
    return apart[1] + apart[2] == 0 ? 0 : 1;
}

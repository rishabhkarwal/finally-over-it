// the CUDA learner and env against the CPU: a gradient, an update, a checkpoint, and the captured frames through Env
// usage: train_gate_gpu <span> <frames.bin>...; the span is the captures' own, 80 unless frame_world_gate ran with SPAN
#include "cuda_env.hpp"
#include "ppo_cuda.hpp"
#include "frame_compare.hpp"
int main(int argc, char **argv) {
    if (argc < 3) {
        return 2;
    }
    int failures = 0;
    const auto expect = [&](bool ok, const char *what, double got) {
        std::printf("%s %s: %g\n", ok ? "ok  " : "FAIL", what, got), failures += !ok;
    };
    const auto apart = [](const std::vector<float> &a, const std::vector<float> &b) {
        double d = 0, s = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            d += (double(a[i]) - b[i]) * (double(a[i]) - b[i]), s += double(b[i]) * b[i];
        }
        return std::sqrt(d / s);
    };
    const goi::PpoConfig c{
        .inputs = VIEW, .actions = 2, .epochs = 2, .minibatch = 4096, .entropy = 3e-3f, .target_kl = 1e9f};
    goi::Ppo cpu(c, 5);
    PpoCudaOf<float> gpu(c, 5);
    std::normal_distribution<float> normal;
    goi::Rollout r(4, 4096, c);
    std::mt19937_64 rng(9);
    for (auto *v : {&r.x, &r.reward, &r.next_value}) {
        for (float &q : *v) {
            q = normal(rng);
        }
    }
    for (auto &q : r.done) {
        q = rng() % 50 == 0;
    }
    const int n = 4 * 4096;
    cpu.act(r.x.data(), n, r.action.data(), r.logp.data(), r.value.data());
    std::vector<float> action(r.action.size()), logp(r.logp.size()), value(r.value.size());
    gpu.act(r.x.data(), n, action.data(), logp.data(), value.data());
    expect(apart(action, r.action) < 1e-5, "actions apart", apart(action, r.action));
    expect(apart(value, r.value) < 1e-5, "values apart", apart(value, r.value));
    {
        // a rollout step read straight from the views, against the CPU's own path
        goi::Ppo host(c, 6);
        PpoCudaOf<float> card(c, 6);
        goi::Rollout h(1, 4000, c), d(1, 4000, c);
        std::vector<float> raw(size_t(h.envs) * VIEW), wide(size_t(h.envs) * VIEW_STRIDE), x(raw.size()),
            hv(h.value.size()), dv(hv);
        for (int i = 0; i < int(raw.size()); ++i) {
            wide[size_t(i / VIEW) * VIEW_STRIDE + i % VIEW] = raw[size_t(i)] = 3.0f + float(i % 7) * normal(rng);
        }
        Buffer<float> on;
        on.put(wide.data(), wide.size());
        host.observe(raw.data(), h.envs), host.normalise(raw.data(), h.envs, x.data());
        host.act(x.data(), h.envs, h.action.data(), h.logp.data(), h.value.data());
        host.values(x.data(), h.envs, hv.data());
        // two parts over two rollouts, since the second reads with what the first took in
        const int half = d.envs / 2;
        for (int turn = 0; turn < 2; ++turn) {
            card.open(d, 2);
            for (int k = 0; k < 2; ++k) {
                card.act_on(k, on.p, VIEW_STRIDE, 0, k * half, half, d);
            }
            if (turn) {
                for (int k = 0; k < 2; ++k) {
                    card.values_on(k, on.p, VIEW_STRIDE, k * half, half, &dv[size_t(k * half)]);
                }
            } else {
                card.close();
            }
        }
        expect(apart(d.value, h.value) < 1e-5 && apart(dv, hv) < 1e-5, "values from the views apart", apart(dv, hv));
    }
    for (float &q : r.logp) {
        q += 0.2f * normal(rng); // so some samples are clipped
    }
    for (float &q : r.eager) {
        q = 1 + 4 * std::abs(normal(rng));
    }
    goi::Ppo::Batch b{4096,
                      {r.x.begin(), r.x.begin() + 4096 * VIEW},
                      {r.action.begin(), r.action.begin() + 8192},
                      {r.logp.begin(), r.logp.begin() + 4096},
                      {r.reward.begin(), r.reward.begin() + 4096},
                      {r.next_value.begin(), r.next_value.begin() + 4096}};
    // demonstrated rows follow the samples
    const std::vector<float> shown(r.x.end() - 300 * VIEW, r.x.end()), done(r.action.end() - 600, r.action.end());
    b.demos = 300, b.eager.assign(r.eager.begin(), r.eager.begin() + 4096);
    b.x.insert(b.x.end(), shown.begin(), shown.end()), b.action.insert(b.action.end(), done.begin(), done.end());
    std::vector<float> want(cpu.params.size()), got;
    goi::PpoStats s;
    cpu.demonstrate(shown, done, 0.7f), gpu.demonstrate(shown, done, 0.7f);
    cpu.loss(b, &s, want.data());
    const goi::PpoStats g = gpu.gradient(b, got);
    expect(apart(got, want) < 1e-5, "gradient apart", apart(got, want));
    expect(std::abs(g.kl - s.kl) < 1e-5 && std::abs(g.value_loss - s.value_loss) < 1e-4 && g.clipped > 0, "kl apart",
           g.kl - s.kl);
    PpoCuda rounded(c, 5);
    rounded.demonstrate(shown, done, 0.7f);
    std::vector<float> near;
    rounded.gradient(b, near);
    expect(apart(near, want) < 1e-2, "gradient in 16 bits apart", apart(near, want));
    {
        // one far sample on large weights overflows 16 bits on the way back
        PpoCuda strained(c, 5);
        for (float &q : strained.params) {
            q *= 4.0f;
        }
        strained.push();
        goi::Ppo::Batch far = b;
        far.target[0] = 1e9f;
        std::vector<float> grad;
        strained.gradient(far, grad);
        const auto broken = std::count_if(grad.begin(), grad.end(), [](float q) { return !std::isfinite(q); });
        expect(broken == 0, "weights with no finite gradient after a far sample", double(broken));
    }
    {
        goi::Ppo::Batch lesson = b;
        lesson.taught.assign(r.x.begin(), r.x.begin() + 4096 * 4);
        std::vector<float> wanted(want.size()), have;
        cpu.loss(lesson, &s, wanted.data()), gpu.gradient(lesson, have);
        expect(apart(have, wanted) < 1e-5, "gradient under a teacher apart", apart(have, wanted));
    }
    const std::vector<float> before = cpu.params;
    cpu.update(r), gpu.update(r), gpu.pull();
    std::vector<float> a = cpu.params, d = gpu.params;
    for (size_t i = 0; i < a.size(); ++i) {
        a[i] -= before[i], d[i] -= before[i];
    }
    expect(apart(d, a) < 1e-2, "change of the weights after 8 steps apart", apart(d, a));
    gpu.save("build/train_gate_ppo.bin"), cpu.load("build/train_gate_ppo.bin"), std::remove("build/train_gate_ppo.bin");
    expect(cpu.params == gpu.params, "the CPU loads the CUDA checkpoint", 1);

    const int span = std::atoi(argv[1]);
    const Captures cap(argv + 2);
    const int R = int(cap.at.size()), worlds = 2048;
    Env env(cap, worlds);
    std::vector<Start> from, to(worlds);
    for (int k = 0; k < R; ++k) {
        from.push_back({cap.in[k], cap.frameIn[k], {}});
    }
    std::vector<std::pair<int, const Start *>> in;
    std::vector<std::pair<int, Start *>> out;
    for (int t = 0; t < worlds; ++t) {
        in.push_back({t, &from[t % R]}), out.push_back({t, &to[t]});
    }
    env.restore(in);
    // half way, every state goes through save and restore, shifted by one world
    for (int f = 0; f < span; ++f) {
        const int shift = f >= span / 2;
        if (f == span / 2) {
            env.save(out), in.clear();
            for (int t = 0; t < worlds; ++t) {
                in.push_back({t, &to[(t + 1) % worlds]});
            }
            env.restore(in);
        }
        for (int t = 0; t < worlds; ++t) {
            const Case &k = cap.at[((t + shift) % worlds) % R];
            const Mouse m = mouse_at(k.pattern, k.first + f);
            env.mouse()[t].Set(m.x, m.y);
        }
        env.step(1);
    }
    env.save(out);
    int bad = 0, wrongView = 0;
    const std::vector<RoutePoint> route = load_route();
    for (int t = 0; t < worlds; ++t) {
        const int k = ((t + 1) % worlds) % R;
        const bool wrong =
            compare_worlds(to[t].w, cap.want[k], false) || frame_words(to[t].f) != frame_words(cap.frameWant[k]);
        if (wrong && ++bad <= 3) {
            std::printf("world %d, pattern %d from frame %d differs\n", t, cap.at[k].pattern, cap.at[k].first),
                compare_worlds(to[t].w, cap.want[k], true);
        }
        Level lv = cap.lv;
        FrameLevel fl = cap.fl;
        lv.shapes = const_cast<char *>(cap.shapes.data()), lv.proxy = const_cast<ProxyInfo *>(cap.proxy.data()),
        lv.collide = const_cast<uint32 *>(cap.collide.data()), lv.nodes = const_cast<TerrainNode *>(cap.nodes.data());
        View v;
        view(lv, fl, route.data(), int(route.size()), to[t].w, to[t].f, v);
        wrongView += std::memcmp(&v, &to[t].v, sizeof v) != 0;
    }
    expect(bad == 0, "worlds that differ from the stock engine", bad);
    expect(wrongView == 0, "views that differ from the CPU's", wrongView);
    return failures != 0;
}

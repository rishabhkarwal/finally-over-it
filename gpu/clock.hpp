// start the captures where a running game is; include after train.hpp
#pragma once
inline void start_at(Captures &c, int clock, float breath) {
    World &w = c.in[0];
    Frame &f = c.frameIn[0];
    std::vector<float32> x(size_t(clock) + size_t(EPISODE) * HOLD + 2);
    for (size_t k = 0; k < x.size(); ++k) {
        x[k] = float(c.crane[0] + double(float(std::sin(double(float(double(k) * double(1.0f / 120.0f)))))) * 0.01f);
    }
    WBody &crane = w.b[c.fl.crane];
    const b2Vec2 shift(x[size_t(clock) - 1] - crane.xf.p.x, 0.0f);
    crane.xf.p += shift, crane.c += shift, crane.c0 += shift, f.frame = clock;
    Level lv = c.lv;
    lv.shapes = c.shapes.data(), lv.proxy = c.proxy.data(), lv.collide = c.collide.data(), lv.nodes = c.nodes.data(),
    lv.nodeCount = int(c.nodes.size());
    move_position(lv, w, c.fl.crane, f.crane, b2Vec2(x[size_t(clock)], c.fl.craneY), c.fl.dt);
    c.breath = goi::breath_table(c.hand[0], clock, breath, long(x.size()), c.fl.dt);
    c.crane = x, c.fl.craneFrames = int(x.size()), c.fl.hand = {c.hand.data(), c.breath.data(), clock + OPENING};
}

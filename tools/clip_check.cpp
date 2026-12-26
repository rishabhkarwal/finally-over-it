// glitchless check of a climb: how far the pot and hammer sink into solids, and how far a body outruns its speed
// usage: clip_check <clock frame> <level start capture> <moves.bin>...
#include <string>
#include <cmath>
#include <cstdio>
#include <Box2D/Dynamics/Contacts/b2Contact.h>
#include "captures.hpp"
constexpr int EPISODE = 2000, HOLD = 4; // clock.hpp sizes its tables by the trainer's
#include "clock.hpp"

// overlap of the polygons' cores along the axis that parts them best, radii added; at or below 0 they are apart
float32 best_gap(const b2PolygonShape &p, const b2Transform &xp, const b2PolygonShape &q, const b2Transform &xq) {
    float32 best = -b2_maxFloat;
    for (int i = 0; i < p.m_count; ++i) {
        const b2Vec2 n = b2Mul(xp.q, p.m_normals[i]), v = b2Mul(xp, p.m_vertices[i]);
        float32 low = b2_maxFloat;
        for (int k = 0; k < q.m_count; ++k) {
            low = b2Min(low, b2Dot(n, b2Mul(xq, q.m_vertices[k]) - v));
        }
        best = b2Max(best, low);
    }
    return best;
}
float32 circle_gap(const b2PolygonShape &p, const b2Transform &xp, b2Vec2 centre, float32 radius) {
    float32 best = -b2_maxFloat;
    for (int i = 0; i < p.m_count; ++i) {
        best = b2Max(best, b2Dot(b2Mul(xp.q, p.m_normals[i]), centre - b2Mul(xp, p.m_vertices[i])));
    }
    return best - radius;
}
b2Vec2 middle(const Level &lv, int proxy, const b2Transform &xf) {
    if (lv.proxy[proxy].circle != 0u) {
        return b2Mul(xf, static_cast<const b2CircleShape *>(shape_of(lv, proxy))->m_p);
    }
    return b2Mul(xf, static_cast<const b2PolygonShape *>(shape_of(lv, proxy))->m_centroid);
}

int main(int argc, char **argv) {
    if (argc < 4) {
        return std::puts("usage: clip_check <clock frame> <level start capture> <moves.bin>..."), 2;
    }
    char *capture[] = {argv[2], nullptr};
    const float32 sink = (std::getenv("SINK") != nullptr)
                             ? std::stof(std::getenv("SINK"))
                             : 0.0f; // the control: judge the bodies this far down, which must fail
    bool clean = true;
    for (int file = 3; file < argc; ++file) {
        std::vector<b2Vec2> moves;
        std::FILE *f = std::fopen(argv[file], "rb");
        if (f == nullptr) {
            return std::perror(argv[file]), 1;
        }
        for (b2Vec2 m; std::fread(&m, sizeof m, 1, f) == 1;) {
            moves.push_back(m);
        }
        std::fclose(f);
        Captures c(capture);
        start_at(c, std::stoi(argv[1]), BREATH);
        c.lv.shapes = c.shapes.data(), c.lv.proxy = c.proxy.data(), c.lv.collide = c.collide.data(),
        c.lv.nodes = c.nodes.data(), c.lv.nodeCount = int(c.nodes.size());
        c.fl.collider = c.collider.data(), c.fl.info = c.info.data(), c.fl.craneX = c.crane.data();
        World w = c.in[0];
        Frame fr = c.frameIn[0];
        const Level &lv = c.lv;
        float32 deepest = -b2_maxFloat, furthest = 0.0f;
        int deep_step = -1, far_step = -1, sunk = 0, buried = 0, won = -1, solids = 0;
        for (size_t k = 0; k < moves.size() && won < 0; ++k) {
            World before = w;
            step_frame<true>(lv, c.fl, w, fr, moves[k].x, moves[k].y);
            if ((w.ending & WON) != 0u) {
                won = int(k) + 1;
            }
            for (int body : c.fl.chain) {
                const float32 excess = (w.b[body].c - before.b[body].c).Length() -
                                       b2Max(before.b[body].v.Length(), w.b[body].v.Length()) * c.fl.dt;
                if (body != c.fl.chain[0] && excess > furthest) {
                    furthest = excess, far_step = int(k);
                }
            }
            float32 now = -b2_maxFloat;
            bool inside = false;
            World seen = w;
            for (int body : c.fl.chain) {
                seen.b[body].xf.p.y -= sink, before.b[body].xf.p.y -= sink;
            }
            for (int m = 0; m < WP; ++m) {
                const int mover = lv.mover[m];
                if (mover < 0 || mover >= int(c.proxy.size()) || (lv.proxy[mover].sensor != 0u)) {
                    continue;
                }
                const int own = lv.proxy[mover].body;
                bool chain = false;
                for (int body : c.fl.chain) {
                    chain |= body == own;
                }
                if (!chain) {
                    continue;
                }
                const b2AABB box = shape_box(lv, mover, seen.b[own].xf);
                const b2Vec2 to = middle(lv, mover, seen.b[own].xf), from = middle(lv, mover, before.b[own].xf);
                for (int s = 0; s < int(c.proxy.size()); ++s) {
                    const ProxyInfo &p = lv.proxy[s];
                    if (p.mover >= 0 || (p.sensor != 0u) || (p.circle != 0u) ||
                        ((uint32(lv.collide[s]) >> uint32(m) & 1U) == 0u)) {
                        continue;
                    }
                    const b2AABB &near = lv.nodes[p.leaf].box;
                    solids += static_cast<int>(k == 0);
                    b2AABB path = box;
                    path.Combine(shape_box(lv, mover, before.b[own].xf));
                    if (!b2TestOverlap(path, near)) {
                        continue;
                    }
                    const b2PolygonShape &solid = *static_cast<const b2PolygonShape *>(shape_of(lv, s));
                    const b2Transform &xs = w.b[p.body].xf;
                    float32 gap;
                    if (lv.proxy[mover].circle != 0u) {
                        gap = circle_gap(solid, xs, to, lv.proxy[mover].radius);
                    } else {
                        const b2PolygonShape &shape = *static_cast<const b2PolygonShape *>(shape_of(lv, mover));
                        gap = b2Max(best_gap(solid, xs, shape, seen.b[own].xf),
                                    best_gap(shape, seen.b[own].xf, solid, xs));
                    }
                    now = b2Max(now, -gap);
                    for (int i = 0; i <= 16; ++i) {
                        inside |= solid.b2PolygonShape::TestPoint(xs, from + (float32(i) / 16.0f) * (to - from));
                    }
                }
            }
            sunk += static_cast<int>(now > 0.05f), buried += static_cast<int>(inside);
            if (now > deepest) {
                deepest = now, deep_step = int(k);
            }
        }
        std::printf("%s: win step %d, overflow %u, %d solid pairs\n  deepest overlap (below 0: apart, radii left out) "
                    "%.4f m at step %d (%.2f s); over 0.05 m in %d steps; a shape's middle inside a solid in %d steps; "
                    "most movement beyond speed %.4f m at step %d\n",
                    argv[file], won, w.overflow | fr.overflow, solids, double(deepest), deep_step, deep_step / 120.0,
                    sunk, buried, double(furthest), far_step);
        clean &= won > 0 && buried == 0 && sunk == 0 && !(w.overflow | fr.overflow);
    }
    return clean ? 0 : 1;
}

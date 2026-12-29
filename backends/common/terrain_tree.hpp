// builds the read-only terrain tree on the host
#pragma once
#include <algorithm>
#include <vector>
#include "terrain.hpp"

struct Fixed {
    b2AABB box;
    int id;
};
inline void build_terrain(std::vector<Fixed> &f, int lo, int hi, std::vector<TerrainNode> &nodes) {
    int at = int(nodes.size());
    b2AABB box = f[lo].box;
    for (int k = lo + 1; k < hi; k++) {
        box.Combine(f[k].box);
    }
    nodes.push_back({box, 0, hi - lo == 1 ? f[lo].id : -1});
    if (hi - lo > 1) {
        b2Vec2 size = box.upperBound - box.lowerBound;
        int mid = (lo + hi) / 2;
        std::nth_element(f.begin() + lo, f.begin() + mid, f.begin() + hi, [&](const Fixed &a, const Fixed &b) {
            b2Vec2 p = a.box.GetCenter(), q = b.box.GetCenter();
            return size.x > size.y ? p.x < q.x : p.y < q.y;
        });
        build_terrain(f, lo, mid, nodes), build_terrain(f, mid, hi, nodes);
    }
    nodes[at].next = int(nodes.size());
}

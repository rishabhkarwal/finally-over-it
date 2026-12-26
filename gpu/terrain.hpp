// read-only tree over the static fixtures' fat boxes, shared by every world, in depth-first order
#pragma once
#include <Box2D/Collision/b2Collision.h>

constexpr int MAX_HITS = 128;
struct TerrainNode {
    b2AABB box;
    int next, id; // next: where to go when the box misses; id: proxy id, or -1 inside the tree
};
static_assert(sizeof(TerrainNode) == 24);

// writes the overlapping proxy ids in tree order and returns how many there are, which may pass MAX_HITS
inline int terrain_query(const TerrainNode *nodes, int count, const b2AABB &box, int *hits) {
    int n = 0;
    for (int i = 0; i < count;) {
        TerrainNode node = nodes[i];
        if (!b2TestOverlap(node.box, box)) {
            i = node.next;
            continue;
        }
        if (node.id >= 0) {
            if (n < MAX_HITS) {
                hits[n] = node.id;
            }
            ++n;
        }
        ++i;
    }
    return n;
}

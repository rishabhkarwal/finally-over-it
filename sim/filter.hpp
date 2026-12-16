#pragma once

#include <Box2D/Box2D.h>

#include <array>
#include <cstdint>
#include <set>
#include <utility>
#include <vector>

// What Unity's contact filter needs to know about one fixture's Collider2D
struct ColliderInfo {
    int id = 0;
    int layer = 0;
    bool enabled = true;
    bool full_kinematic = false;
};

// PhysicsManager2D::WorldContactFilter2D::ShouldCollide without effectors, which this level has none of
class GameFilter : public b2ContactFilter {
  public:
    std::vector<ColliderInfo> colliders;
    std::array<std::uint32_t, 32> layer_mask{};
    std::set<std::pair<int, int>> ignored;

    // fixture user data holds an index into `colliders`; Box2D 2.3.0 offers only a void*
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    static void bind(b2Fixture *f, std::size_t index) { f->SetUserData(reinterpret_cast<void *>(index)); }

    bool ShouldCollide(b2Fixture *fa, b2Fixture *fb) override {
        const ColliderInfo &a = info(fa), &b = info(fb);
        if (!a.enabled || !b.enabled) {
            return false;
        }
        b2BodyType ta = fa->GetBody()->GetType(), tb = fb->GetBody()->GetType();
        if (ta != b2_dynamicBody && tb != b2_dynamicBody &&
            !((ta == b2_kinematicBody && a.full_kinematic) || (tb == b2_kinematicBody && b.full_kinematic) ||
              fa->IsSensor() || fb->IsSensor())) {
            return false;
        }
        if (((layer_mask.at(static_cast<std::size_t>(a.layer)) >> static_cast<unsigned>(b.layer)) & 1U) == 0) {
            return false;
        }
        return ignored.empty() || !ignored.contains(std::minmax(a.id, b.id));
    }

  private:
    const ColliderInfo &info(const b2Fixture *f) const {
        return colliders.at(reinterpret_cast<std::size_t>(f->GetUserData()));
    }
};

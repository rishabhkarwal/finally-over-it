#!/bin/bash
# write build/narrow_src: Box2D's distance and time of impact without the globals a GPU cannot reach
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p build/narrow_src
for f in b2Distance b2TimeOfImpact; do
    sed -e '/b2_gjk/d' -e '/b2_toi[A-Z]/d' -e '/b2Timer timer/d' -e '/timer\.Get/d' \
        -e 's/b2Vec2_zero/b2Vec2(0.0f, 0.0f)/' "third_party/box2d/Box2D/Collision/$f.cpp" >"build/narrow_src/$f.cpp"
done

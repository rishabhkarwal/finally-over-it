#!/bin/bash
# build build/metal_<name> and the shader source it loads; the names are the .mm files: metal/build.sh train
set -euo pipefail
cd "$(dirname "$0")/.."
gpu/box2d.sh
python3 metal/translate.py build/goi.metal metal/pipeline.metal
b=third_party/box2d/Box2D
clang++ -std=c++20 -O3 -flto=thin -mcpu=native -fno-access-control -ffp-contract=off -fno-fast-math -fobjc-arc \
    -DNDEBUG -DACCELERATE_NEW_LAPACK \
    -Imetal -Igpu -Ilearner -Isim -Ithird_party/box2d -Ibuild "metal/$1.mm" $b/Common/b2Math.cpp \
    $b/Collision/{b2Collision,b2CollidePolygon,b2CollideCircle}.cpp build/narrow_src/{b2Distance,b2TimeOfImpact}.cpp \
    -framework Metal -framework MetalPerformanceShaders -framework Foundation -framework Accelerate -o "build/metal_$1"

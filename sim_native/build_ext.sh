#!/usr/bin/env bash
# build the goi_native pybind11 extension into sim_native/; needs build/libbox2d.a, the Box2D 2.3 static lib vendored by pybox2d
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-$HOME/Projects/goi/venv/bin/python}"
PB=$("$PY" -c "import pybind11; print(pybind11.get_include())")
PYH=$("$PY" -c "import sysconfig; print(sysconfig.get_path('include'))")
EXT=$("$PY" -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
clang++ -O3 -std=c++17 -pthread -shared -fPIC -undefined dynamic_lookup \
  -I"$PB" -I"$PYH" -I box2d_src -I src -I third_party \
  src/bindings.cpp src/goi_world.cpp build/libbox2d.a -o "goi_native$EXT"
echo "built goi_native$EXT"

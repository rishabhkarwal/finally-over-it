#!/bin/bash
# build a CUDA program with clang into build/<name>_gpu; usage: build.sh train|policy|search|follow|explore|train_gate
# CUDA_HOME (/usr/local/cuda), ARCH (sm_75) and BLAS (-lcblas) fit the machine; DEFS adds flags such as -DHOLD_FRAMES=2 -DMOUSE_SCALE=24.0f
set -euo pipefail
cd "$(dirname "$0")/../.."
name=$1 cuda=${CUDA_HOME:-/usr/local/cuda} arch=${ARCH:-sm_75} out=build/cuda/$1
backends/common/box2d.sh
mkdir -p build/cuda
rm -f "build/${name}_gpu"
# NVIDIA's library uses approximate square roots unless told otherwise
flags=(-x cuda -std=c++20 -O2 -DNDEBUG -ffp-contract=off -Xarch_device -mllvm=-nvvm-reflect-add=__CUDA_PREC_SQRT=1
    --cuda-path="$cuda" --cuda-gpu-arch="$arch" -Wno-unknown-cuda-version
    -Ibackends/cuda -Ibackends/common -Ilearner -Isim -Ithird_party/box2d -Ibuild)
read -ra defs <<<"${DEFS:-}"
read -ra blas <<<"${BLAS:--lcblas}"
flags+=(${defs[@]+"${defs[@]}"})
clang++ "${flags[@]}" --cuda-device-only -S "backends/cuda/$name.cu" -o "$out.raw.ptx"
python3 backends/cuda/inplace.py "$out.raw.ptx" "$out.ptx"
if grep -q "sqrt.approx.f32" "$out.ptx"; then
    echo "approximate square root in $out.ptx" >&2
    exit 1
fi
"$cuda/bin/ptxas" -m64 -O2 --gpu-name "$arch" "$out.ptx" -o "$out.cubin"
"$cuda/bin/fatbinary" -64 --create="$out.fatbin" --image3=kind=elf,sm="${arch#sm_}",file="$out.cubin"
clang++ "${flags[@]}" --cuda-host-only -Xclang -fcuda-include-gpubinary -Xclang "$out.fatbin" "backends/cuda/$name.cu" \
    -L"$cuda/lib64" -lcudart -lcublas "${blas[@]}" -Wl,-rpath,"$cuda/lib64" -o "build/${name}_gpu"

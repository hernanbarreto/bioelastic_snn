#!/bin/bash
# Compila el motor grande para una placa con clang, sin placa y sin el paquete de CUDA, las dos mitades. Con nvcc instalado, además lo compila entero.
set -e
cd "$(dirname "$0")"
sale="${1:-/tmp/grande.ptx}"
op=(-x cuda placa.cu --cuda-gpu-arch=sm_90 -nogpuinc -nogpulib -DGRANDE_SIN_CUDA -std=c++17 -O2 -Wno-unknown-cuda-version -fms-extensions)
clang++ "${op[@]}" --cuda-device-only -S -o "$sale"
clang++ "${op[@]}" --cuda-host-only -fsyntax-only
echo "PTX: $(grep -c . "$sale") líneas, $(grep -c '\.entry' "$sale") núcleos"
if command -v nvcc >/dev/null; then nvcc -std=c++17 -O3 --extended-lambda -shared -fPIC -o "${sale%.ptx}.so" placa.cu -lcublas && echo "nvcc: ${sale%.ptx}.so"; fi

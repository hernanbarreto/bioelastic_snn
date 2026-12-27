#!/bin/bash
# Compila el lote para una placa de NVIDIA con clang, sin placa y sin el paquete de CUDA: deja el código intermedio (PTX) en el lugar que se pida.
# Con nvcc instalado, además lo compila entero.
set -e
cd "$(dirname "$0")"
sale="${1:-/tmp/lote.ptx}"
clang++ -x cuda placa.cu --cuda-device-only --cuda-gpu-arch=sm_90 -nogpuinc -nogpulib -DLOTE_SIN_CUDA -std=c++17 -O3 -ffp-contract=off \
    -Wno-unknown-cuda-version -fms-extensions "${@:2}" -S -o "$sale"
echo "PTX: $(grep -c . "$sale") líneas, $(grep -c 'fma' "$sale") FMA, $(grep -cE '\bcall\b' "$sale") llamadas, $(grep -c '\.extern' "$sale") funciones externas"
if command -v nvcc >/dev/null; then nvcc -std=c++17 -O3 --fmad=false --prec-div=true --prec-sqrt=true --ftz=false -shared -fPIC -o "${sale%.ptx}.so" placa.cu && echo "nvcc: ${sale%.ptx}.so"; fi

#!/bin/bash
# Elegir qué experiencia sirve (elegir_criterios.json), en Rust, un proceso; retoma. Se turna por el candado con las otras colas de transferencia.
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1
cd "$(dirname "$0")/.." || exit 1
mkdir -p results/elegir
exec 7> /tmp/cola_transferencia.lock; flock 7
nice python3 experiments/exp_elegir.py correr primera 7>&- || exit 1
git add results/elegir && git commit -qm "Elegir qué experiencia sirve: primera tanda" && git push -q origin agent/elegir
echo LISTO elegir

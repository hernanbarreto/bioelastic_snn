#!/bin/bash
# Transferencia por distancia y la recién nacida (README 6.39; anticipo_criterios.json). En Rust, un proceso; retoma de la caché.
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1
cd "$(dirname "$0")/.." || exit 1
guardar() { git add results/transferencia/medicion && git commit -qm "Transferencia: caché de la medición" && git push -q; }
( while sleep 1200; do guardar; done ) & S=$!
trap 'kill $S 2>/dev/null' EXIT
nice python3 experiments/exp_transferencia2.py correr primera && nice python3 experiments/exp_transferencia2.py recien primera
nice python3 experiments/exp_transferencia2.py sol primera
nice python3 experiments/exp_transferencia2.py sol ampliacion pong8
nice python3 experiments/exp_transferencia2.py correr ampliacion ant_permutado,marco_mudo,marco_azar_mudo,sol_mudo
guardar
echo LISTO enmienda 1

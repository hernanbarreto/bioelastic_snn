#!/bin/bash
# Más capas en los desafíos. Retoma de la caché. La llama la cola de capas cuando le toca.
cd "$(dirname "$0")/.." || exit 1
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sube() { git add results/capas/desafios_profundidad && git commit -qm "Profundidad en los desafíos: caché" ; git push -q origin agent/profundidad; }
[ -f results/capas/desafios_profundidad/tasas.json ] || nice python3 experiments/desafios_profundidad.py piloto
sube
nice python3 experiments/desafios_profundidad.py medir; sube
nice python3 experiments/desafios_profundidad.py veredicto > results/capas/desafios_profundidad/veredicto.txt; sube

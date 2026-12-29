#!/bin/bash
# La deuda en W4 (deuda_criterios.json): 3 000 pares, un proceso; retoma
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1
cd "$(dirname "$0")/.." || exit 1
mkdir -p results/deuda; exec 7> /tmp/cola_deuda.lock; flock -n 7 || exit 0
nice -n 15 python3 experiments/exp_deuda.py correr 7>&- || { echo "se detiene"; exit 1; }
nice -n 15 python3 experiments/exp_deuda.py leer primera 7>&- > results/deuda/lectura_primera.txt || exit 1
git add results/deuda && git commit -qm "La deuda en W4: 3 000 pares" && git push -q origin HEAD
echo LISTO deuda

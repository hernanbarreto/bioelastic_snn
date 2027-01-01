#!/bin/bash
# W4 con 3 000 pares (version07_criterios.json, w4_largo): la 0.6.0 y las dos piezas juntas. En paralelo con cola_version07.sh; retoma.
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1
cd "$(dirname "$0")/.." || exit 1
mkdir -p results/version07
exec 7> /tmp/cola_w4largo.lock; flock -n 7 || exit 0
python3 experiments/exp_version07.py correr w4_largo 7>&- || { echo "se detiene en w4_largo"; exit 1; }
python3 experiments/exp_version07.py leer w4_largo 7>&- > results/version07/lectura_w4_largo.txt || { echo "no se pudo leer w4_largo"; exit 1; }
git add results/version07/w4_largo results/version07/*_w4_largo* && git commit -qm "version07: W4, 3 000 pares" && git push -q origin HEAD
echo LISTO w4largo

#!/bin/bash
# El marco que separa el cuerpo del mundo (cuerpo_criterios.json). En Rust, un proceso; retoma de la caché.
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1
cd "$(dirname "$0")/.." || exit 1
mkdir -p results/transferencia/cuerpo
nice python3 experiments/exp_cuerpo.py correr primera
nice python3 experiments/exp_cuerpo.py correr ampliacion cuerpo,sorteado,nada,cuerpo_sin_soltar
git add results/transferencia/cuerpo && git commit -qm "Marco que separa el cuerpo: caché de la medición" && git push -q
echo LISTO ampliacion

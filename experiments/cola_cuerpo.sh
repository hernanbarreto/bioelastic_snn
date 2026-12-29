#!/bin/bash
# Diseño de «el mapa es del cuerpo» (cuerpo_criterios.json). Retoma desde lo guardado.
cd "$(dirname "$0")/.." || exit 1
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -c "
import json; [print(m,*v) for m,v in json.load(open('experiments/cuerpo_criterios.json'))['mundos'].items()]" | while read m a b; do
  nice -n 5 python3 experiments/diag_cuerpo.py correr $m $a $b base,C,R,CR < /dev/null
done
echo TERMINO

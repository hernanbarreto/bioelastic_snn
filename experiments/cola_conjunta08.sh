#!/bin/bash
# La confirmación conjunta del escalón siguiente (conjunta08_criterios.json), en el orden de los criterios; W4 primero. Retoma.
# W4 se lee sola antes de seguir: sin results/conjunta08/w4_paso no corre ningún otro mundo.
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
K=experiments/conjunta08_criterios.json
python experiments/exp_piezas.py $K correr w4 && echo W4 || exit 1
while [ ! -f results/conjunta08/w4_paso ]; do sleep 20; done
python experiments/exp_piezas.py $K correr "$(python -c "import json; print(','.join(json.load(open('$K'))['orden'][1:]))")" && echo TERMINO

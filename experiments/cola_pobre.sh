#!/bin/bash
# La puerta de pobre: Pong, tres brazos (pobre_criterios.json). Retoma.
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python experiments/exp_piezas.py experiments/pobre_criterios.json correr pong && echo TERMINO

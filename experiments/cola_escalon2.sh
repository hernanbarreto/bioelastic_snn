#!/bin/bash
# Escalón 2, W4 sola: el azar que baja y no baja con necesidad, sobre la 0.6.0. Los otros mundos, solo si pasa. Retoma; guarda cada tanto.
cd "$(dirname "$0")/.." || exit 1
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
nice -n 5 python experiments/exp_conjunta.py escalon2 w4
echo TERMINO W4

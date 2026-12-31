#!/bin/bash
# Dos redes en el mismo mundo de Acrobot, 60 parejas, y cada una sola (dos_redes_criterios.json). Retoma. Va por control/turno.sh, orden 30.
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$(dirname "$0")/.." || exit 1
nice -n 5 python3 experiments/exp_rival.py parejas acrobot 212050 212110 hr_todo results/competencia

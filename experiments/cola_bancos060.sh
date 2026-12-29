#!/bin/bash
# Los bancos de bancos060_criterios.json: retoma por semilla y no arranca si ya hay uno corriendo.
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
pgrep -f "bancos060.py correr" >/dev/null && exit 0
exec nice -n 15 python3 experiments/bancos060.py correr pmnist_hlop,pmnist_agem

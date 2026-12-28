#!/bin/bash
# El resultado como premio (README 6.38; logro_criterios.json): piloto, elección del peso y etapa 1. Retoma desde la caché.
# Uso: cd <worktree>; setsid nohup bash experiments/cola_logro.sh >> results/logro/cola.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1
export OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 BIOELASTIC_NUCLEO=1
mkdir -p results/logro
guardar() { git add results/logro; git commit -qm "Logro: caché de las mediciones" -- results/logro && git push -q origin HEAD:agent/logro; }
( while sleep 300; do guardar; done ) & g=$!
trap 'kill $g; guardar' EXIT
nice -n 10 python3 experiments/exp_logro.py piloto && nice -n 10 python3 experiments/exp_logro.py etapa1

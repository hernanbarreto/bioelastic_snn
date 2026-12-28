#!/bin/bash
# La confirmación de la red candidata, W4 primero (conjunta_criterios.json, enmienda 4). Retoma desde la caché.
# Uso: cd <worktree>; setsid nohup bash experiments/cola_riesgo.sh >> results/conjunta/cola_riesgo.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1
export OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 BIOELASTIC_NUCLEO=1
guardar() { git add results/conjunta; git commit -qm "Conjunta: caché de las mediciones" -- results/conjunta && git push -q origin HEAD:refs/heads/agent/w4-riesgo; }
( while sleep 600; do guardar; done ) & g=$!
trap 'kill $g; guardar' EXIT
nice -n 5 python3 experiments/exp_conjunta.py riesgo "$@"

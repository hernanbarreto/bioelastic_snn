#!/bin/bash
# La red conjunta: la confirmación (conjunta_criterios.json, enmienda 2). Retoma desde la caché.
# Uso: cd <worktree>; setsid nohup bash experiments/cola_conjunta.sh >> results/conjunta/cola.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1
export OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 BIOELASTIC_NUCLEO=1
guardar() { git add results/conjunta; git commit -qm "Conjunta: caché de las mediciones" -- results/conjunta && git push -q origin HEAD:agent/version06; }
( while sleep 600; do guardar; done ) & g=$!
trap 'kill $g; guardar' EXIT
nice -n 10 python3 experiments/exp_conjunta.py confirma

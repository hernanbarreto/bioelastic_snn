#!/bin/bash
# La red conjunta: el piloto (conjunta_criterios.json). Espera a que termine el examen del premio. Retoma desde la caché.
# Uso: cd <worktree>; setsid nohup bash experiments/cola_conjunta.sh >> results/conjunta/cola.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1
export OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 BIOELASTIC_NUCLEO=1
while pgrep -f '^python3 experiments/exp_logro.py' > /dev/null; do sleep 15; done
guardar() { git add results/conjunta; git commit -qm "Conjunta: caché de las mediciones" -- results/conjunta && git push -q origin HEAD:agent/version06; }
( while sleep 600; do guardar; done ) & g=$!
trap 'kill $g; guardar' EXIT
nice -n 10 python3 experiments/exp_conjunta.py piloto

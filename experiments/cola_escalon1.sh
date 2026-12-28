#!/bin/bash
# Escalón 1 (conjunta_criterios.json): W4 en dos procesos que se reparten las semillas. Retoma desde la caché.
# Uso: cd <worktree>; setsid nohup bash experiments/cola_escalon1.sh >> results/conjunta/cola_escalon1.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1
export OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 BIOELASTIC_NUCLEO=1
guardar() { git add results/conjunta; git commit -qm "Conjunta: caché de las mediciones" -- results/conjunta && git push -q origin HEAD:refs/heads/agent/w4-riesgo; }
( while sleep 900; do guardar; done ) & g=$!
trap 'kill $g; guardar' EXIT
nice -n 5 python3 experiments/exp_conjunta.py escalon1 w4 120000 123000 & a=$!
nice -n 5 python3 experiments/exp_conjunta.py escalon1 w4 123000 126000 & b=$!
wait $a $b
python3 experiments/exp_conjunta.py leer escalon1 w4

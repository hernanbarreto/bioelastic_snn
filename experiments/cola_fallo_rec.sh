#!/bin/bash
# La red reducida y la compuerta por fallo sobre la 0.4.0 con recuerdos (fallo_criterios.json, enmiendas 1 y 2). Retoma desde la caché.
# Uso: cd <worktree>; setsid nohup bash experiments/cola_fallo_rec.sh >> results/fallo_recuerdos.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1
export OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 BIOELASTIC_NUCLEO=1
while pgrep -f 'exp_fallo.py|exp_logro.py' > /dev/null; do sleep 30; done
guardar() { git add results/necesaria/fallo results/fallo_recuerdos.log; git commit -qm "Fallo con recuerdos: caché de las mediciones" && git push -q origin HEAD:agent/fallo-recuerdos; }
( while sleep 300; do guardar; done ) & g=$!
trap 'kill $g; guardar' EXIT
nice -n 15 python3 experiments/exp_fallo.py recuerdos

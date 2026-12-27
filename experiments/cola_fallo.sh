#!/bin/bash
# La compuerta que se abre por el fallo, sobre la 0.4.0 (README 6.38; fallo_criterios.json). Retoma desde la caché; cede el procesador.
# Uso: cd <worktree>; setsid nohup bash experiments/cola_fallo.sh >> results/necesaria/fallo.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1
export OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 BIOELASTIC_NUCLEO=1
guardar() { git add results/necesaria; git commit -qm "Necesaria: caché de las mediciones" -- results/necesaria && git push -q origin HEAD:agent/necesaria; }
( while sleep 300; do guardar; done ) & g=$!
trap 'kill $g; guardar' EXIT
nice -n 15 python3 experiments/exp_fallo.py etapa1
# la etapa 2 se agrega acá si la 1 da lugar

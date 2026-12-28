#!/bin/bash
# Auditoría de necesidad con el núcleo en Rust (README 6.38): tandas 1 a 3. Espera a la exploración corregida: un proceso a la vez.
# Uso: cd <worktree>; setsid nohup bash experiments/cola_orden.sh >> results/necesaria/orden.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1
export OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 BIOELASTIC_NUCLEO=1
while pgrep -f 'cola_sustento.sh|medir_silencio.py' > /dev/null; do sleep 20; done
guardar() { git add results/necesaria; git commit -qm "Necesaria: caché de las mediciones" -- results/necesaria && git push -q origin HEAD:agent/necesaria; }
( while sleep 300; do guardar; done ) & g=$!
trap 'kill $g; guardar' EXIT
nice python3 experiments/orden_necesaria.py

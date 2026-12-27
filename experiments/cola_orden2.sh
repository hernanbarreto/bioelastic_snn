#!/bin/bash
# Auditoría de necesidad con el núcleo en Rust (README 6.38): tandas 1 a 3, y después las partes de la enmienda 2. Retoma desde la caché.
# Uso: cd <worktree>; setsid nohup bash experiments/cola_orden2.sh >> results/necesaria/orden.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1
export OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 BIOELASTIC_NUCLEO=1
while pgrep -f 'cola_sustento.sh|medir_silencio.py|cola_orden.sh|orden_necesaria.py' > /dev/null; do sleep 20; done
guardar() { git add results/necesaria; git commit -qm "Necesaria: caché de las mediciones" -- results/necesaria && git push -q origin HEAD:agent/necesaria; }
( while sleep 300; do guardar; done ) & g=$!
trap 'kill $g; guardar' EXIT
nice -n 15 python3 experiments/orden_necesaria.py && nice -n 15 python3 experiments/orden_necesaria.py enmienda && nice -n 15 python3 experiments/orden_necesaria.py enmienda3
# la red reducida, cuando esté fijada en necesaria_criterios.json; Breakout corre en Python y va al final
grep -q '"reducida": {' experiments/necesaria_criterios.json && nice -n 15 python3 experiments/exp_necesaria.py reducida correr && nice -n 15 python3 experiments/orden_necesaria.py devolver && nice -n 15 python3 experiments/orden_necesaria.py prediccion

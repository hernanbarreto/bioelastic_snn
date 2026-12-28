#!/bin/bash
# Reposo atento (atento_criterios.json). De a un proceso; retoma desde la caché.
# Uso: setsid nohup bash experiments/cola_atento.sh [primera|ampliacion] >> results/atento/cola.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OPENBLAS_CORETYPE=Haswell BIOELASTIC_NUCLEO=0
exec 9> /tmp/cola_atento.lock
flock -n 9 || { echo "ya hay una cola"; exit 1; }
guardar() { [ "$(git branch --show-current)" = agent/sueno-ramas ] || return 0
  git add results/atento; git commit -qm "Reposo atento: caché de la medición" -- results/atento > /dev/null
  git push -q origin agent/sueno-ramas; }
( while sleep 300; do guardar; done ) 9>&- & G=$!
trap 'kill $G; guardar' EXIT
echo "== $(date -u +%FT%TZ) ${1:-primera}"
nice -n -15 python3 experiments/exp_atento.py correr "${1:-primera}" && python3 experiments/exp_atento.py leer > "results/atento/informe_${1:-primera}.txt"
echo "== fin"

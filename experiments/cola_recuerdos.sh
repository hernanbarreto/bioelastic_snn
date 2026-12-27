#!/bin/bash
# La 0.4.0 con recuerdos (recuerdos_criterios.json). De a un proceso; W4 primero. Cede el procesador a version04.py. Retoma desde la caché.
# Uso: setsid nohup bash experiments/cola_recuerdos.sh >> results/recuerdos/cola.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OPENBLAS_CORETYPE=Haswell BIOELASTIC_NUCLEO=1
exec 8> /tmp/cola_recuerdos.lock
flock -n 8 || { echo "ya hay una cola"; exit 1; }
guardar() { [ "$(git branch --show-current)" = agent/contraste ] || return 0
  git add results/recuerdos; git commit -qm "Recuerdos sobre la 0.4.0: caché de la medición" -- results/recuerdos > /dev/null
  git push -q origin agent/contraste; }
( while sleep 300; do guardar; done ) 8>&- & G=$!
trap 'kill $G; guardar' EXIT
for m in w4 secuencia pong calle espejo quietud_carro carro atrapar acrobot montana quietud; do
  echo "== $(date -u +%FT%TZ) $m"
  nice -n 12 python3 experiments/exp_recuerdos.py correr $m || { echo "== se detiene en: $m"; exit 1; }
  nice python3 experiments/exp_recuerdos.py leer $m > results/recuerdos/informe_$m.txt || { echo "== no se pudo leer: $m"; exit 1; }
done
echo "== fin"

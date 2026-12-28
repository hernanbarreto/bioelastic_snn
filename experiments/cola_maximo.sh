#!/bin/bash
# La red entera que practica mientras mejore (maximo_criterios.json). De a un proceso; W4 primero. Retoma desde la caché.
# Uso: setsid nohup bash experiments/cola_maximo.sh >> results/maximo/cola.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1
export RECUERDOS=maximo OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OPENBLAS_CORETYPE=Haswell BIOELASTIC_NUCLEO=1
exec 9> /tmp/cola_maximo.lock
flock -n 9 || { echo "ya hay una cola"; exit 1; }
guardar() { [ "$(git branch --show-current)" = agent/mellizas ] || return 0
  git add results/maximo; git commit -qm "Practicar mientras mejore: caché de la medición" -- results/maximo > /dev/null
  git push -q origin agent/mellizas; }
( while sleep 300; do guardar; done ) 9>&- & G=$!
trap 'kill $G; guardar' EXIT
for m in acrobot w4 quietud_carro secuencia pong calle espejo carro atrapar montana quietud; do
  echo "== $(date -u +%FT%TZ) $m"
  nice -n 5 python3 experiments/exp_recuerdos.py correr $m || { echo "== se detiene en: $m"; exit 1; }
  nice python3 experiments/exp_recuerdos.py leer $m > results/maximo/informe_$m.txt || { echo "== no se pudo leer: $m"; exit 1; }
done
echo "== fin"

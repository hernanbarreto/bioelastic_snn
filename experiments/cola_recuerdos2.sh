#!/bin/bash
# La red con recuerdos, corregida (recuerdos2_criterios.json). De a un proceso; W4 primero. Retoma desde la caché.
# Uso: setsid nohup bash experiments/cola_recuerdos2.sh >> results/recuerdos2/cola.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1
export RECUERDOS=recuerdos2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OPENBLAS_CORETYPE=Haswell BIOELASTIC_NUCLEO=1
exec 9> /tmp/cola_recuerdos2.lock
flock -n 9 || { echo "ya hay una cola"; exit 1; }
guardar() { [ "$(git branch --show-current)" = agent/golpe ] || return 0
  git add results/recuerdos2; git commit -qm "Recuerdos corregidos: caché de la medición" -- results/recuerdos2 > /dev/null
  git push -q origin agent/golpe; }
while pgrep -f "experiments/cola_recuerdos.sh" > /dev/null; do sleep 30; done
( while sleep 300; do guardar; done ) 9>&- & G=$!
trap 'kill $G; guardar' EXIT
for m in w4 secuencia pong calle espejo quietud_carro carro atrapar acrobot montana quietud; do
  echo "== $(date -u +%FT%TZ) $m"
  nice -n 12 python3 experiments/exp_recuerdos.py correr $m || { echo "== se detiene en: $m"; exit 1; }
  nice python3 experiments/exp_recuerdos.py leer $m > results/recuerdos2/informe_$m.txt || { echo "== no se pudo leer: $m"; exit 1; }
done
echo "== fin"

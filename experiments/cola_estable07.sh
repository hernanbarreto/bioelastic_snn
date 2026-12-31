#!/bin/bash
# La estabilidad de la 0.7.0 en Acrobot y MountainCar (estable07_criterios.json). Retoma; lo leído se saltea
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1
cd "$(dirname "$0")/.." || exit 1
exec 9> /tmp/cola_estable07.lock; flock -n 9 || exit 0
for m in montana ampliacion acrobot; do
  [ -s results/estable07/informe_$m.json ] && continue
  python3 experiments/exp_estable07.py correr $m && python3 experiments/exp_estable07.py leer $m > results/estable07/lectura_$m.txt || { echo "se detiene en $m"; exit 1; }
  git add results/estable07 && git commit -qm "Estabilidad de la 0.7.0: $m" && git push -q origin HEAD
done
echo LISTO estable07

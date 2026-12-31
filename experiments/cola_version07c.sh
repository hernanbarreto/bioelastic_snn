#!/bin/bash
# Lo que falta de version07_criterios.json: el resto de cambio_muerto, MountainCar lento y un eje. Se lanza con control/turno.sh 60
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1
cd "$(dirname "$0")/.." || exit 1
R=results/version07
for m in cambio_muerto montana_lenta un_eje; do
  [ -s "$R/informe_${m}_primera.json" ] && continue
  python3 experiments/exp_version07.py correr $m primera && python3 experiments/exp_version07.py leer $m primera > $R/lectura_$m.txt || { echo "se detiene en $m"; exit 1; }
  git add $R/$m* $R/*_$m* && git commit -qm "version07: $m, primera" && git push -q origin HEAD
done
echo LISTO version07c

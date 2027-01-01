#!/bin/bash
# La confirmación de invierte (invierte_criterios.json): un proceso, retoma donde quedó. Unas 4 horas de procesador: batería 1.5, MountainCar 1, W4 2.
# Uso: setsid nohup /home/claude/control/turno.sh ORDEN invierte /home/claude/wt/invierte08/experiments/cola_invierte.sh >> registro.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1
sube() { git add results && git commit -qm "$1" && git push -q origin HEAD; }
python3 experiments/reales/exp_luz.py medicion caja && LUZ_BRAZO=invierte python3 experiments/reales/exp_luz.py medicion caja || exit 1
python3 experiments/reales/exp_luz.py leer caja > results/reales/lectura_base.txt && python3 experiments/reales/exp_luz.py invierte > results/reales/lectura_invierte.txt || exit 1
sube "Batería con precios reales: la 0.8.0, y con invierte"
for m in montana w4; do
  python3 experiments/exp_invierte.py correr $m && python3 experiments/exp_invierte.py leer $m > results/invierte/lectura_$m.txt || exit 1
  sube "invierte: $m"
done
echo LISTO invierte

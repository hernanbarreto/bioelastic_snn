#!/bin/bash
# Separar sola, sin turnos (turnos_criterios.json y su enmienda 1). Va antes que cola_turnos.sh; comparten el candado.
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1
cd "$(dirname "$0")/.." || exit 1
exec 7> /tmp/cola_transferencia.lock; flock 7
for m in familia espejo calle familia_muda acrobot carro atrapar montana pong quietud quietud_carro; do
  nice python3 experiments/exp_turnos.py correr $m primera v05,v05_sep 7>&- || { echo "se detiene en $m"; exit 1; }
  git add results/turnos && git commit -qm "Separar: $m" && git push -q origin agent/turnos
done
echo LISTO separar

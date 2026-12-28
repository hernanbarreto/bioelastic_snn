#!/bin/bash
# Separar y turnos sobre la 0.5.0 (turnos_criterios.json), en Rust, un proceso; retoma. Se turna por el candado con las otras colas de transferencia.
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1
cd "$(dirname "$0")/.." || exit 1
mkdir -p results/turnos
exec 7> /tmp/cola_transferencia.lock; flock 7
for m in secuencia elegir familia espejo familia_muda calle; do
  nice python3 experiments/exp_turnos.py correr $m 7>&- || { echo "se detiene en $m"; exit 1; }
  git add results/turnos && git commit -qm "Separar y turnos: $m" && git push -q origin agent/turnos
done
echo LISTO turnos

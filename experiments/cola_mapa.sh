#!/bin/bash
# Ubicarse y elegir (mapa_criterios.json), en Rust, un proceso; retoma. Se turna por el candado con las otras colas de transferencia.
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1
cd "$(dirname "$0")/.." || exit 1
mkdir -p results/mapa
exec 7> /tmp/cola_transferencia.lock; flock 7
for m in elegir familia_muda familia espejo secuencia calle carro pong atrapar quietud quietud_carro montana acrobot; do
  nice python3 experiments/exp_mapa.py correr $m 7>&- || { echo "se detiene en $m"; exit 1; }
  git add results/mapa && git commit -qm "Mapa: $m" && git push -q origin agent/onda
done
echo LISTO mapa

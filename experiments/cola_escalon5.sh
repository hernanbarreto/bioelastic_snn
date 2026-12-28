#!/bin/bash
# Ubicarse y elegir (escalon5_criterios.json), en Rust, un proceso; retoma. W4 primero. No se lanza hasta que cierre el escalón 1.
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1
cd "$(dirname "$0")/.." || exit 1
mkdir -p results/escalon5
exec 7> /tmp/cola_transferencia.lock; flock 7
for m in w4 elegir familia_muda familia espejo secuencia pong acrobot carro calle atrapar montana quietud quietud_carro; do
  nice -n 15 python3 experiments/exp_escalon5.py correr $m 7>&- || { echo "se detiene en $m"; exit 1; }
  git add results/escalon5 && git commit -qm "Escalón 5: $m" && git push -q origin HEAD
done
echo LISTO escalon5

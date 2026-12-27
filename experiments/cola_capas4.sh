#!/bin/bash
# Después de los bancos: W4, la segunda tanda y, al final, CIFAR a igual capacidad.
cd "$(dirname "$0")/.." || exit 1
while pgrep -f "cola_capas.sh .*exp_capas.py" > /dev/null; do sleep 60; done
exec bash experiments/cola_capas.sh "env NECESIDAD=cap python3 experiments/exp_necesidad.py correr se,cap,cap3 13000-13135" \
  "python3 experiments/exp_capas2.py piloto tiempo" "bash experiments/fijar_capas2.sh tiempo" "python3 experiments/exp_capas2.py medir tiempo" \
  "python3 experiments/exp_capas2.py veredicto tiempo" \
  "python3 experiments/exp_capas2.py piloto tamano" "bash experiments/fijar_capas2.sh tamano" "python3 experiments/exp_capas2.py medir tamano" \
  "python3 experiments/exp_capas2.py veredicto tamano" \
  "python3 experiments/exp_capas2.py piloto cifar" "bash experiments/fijar_capas2.sh cifar" "python3 experiments/exp_capas2.py medir cifar" \
  "python3 experiments/exp_capas2.py veredicto cifar"

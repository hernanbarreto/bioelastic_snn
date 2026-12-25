#!/bin/bash
# cola de la calibración (README 6.21): espera el diagnóstico de MountainCar y corre la calibración en Pong
cd /home/claude/wt/velocidad
export OMP_NUM_THREADS=1
while pgrep -f exp_velocidad_montana > /dev/null; do sleep 30; done
nice -n 19 python3 experiments/exp_velocidad.py calibrar_pong rd
nice -n 19 python3 experiments/exp_velocidad.py calibrar_pong tf

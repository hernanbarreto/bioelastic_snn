#!/bin/bash
cd /home/claude/wt/velocidad
export OMP_NUM_THREADS=1
while pgrep -f results/velocidad/cola_pilotos.sh > /dev/null; do sleep 5; done
nice -n 10 python3 experiments/exp_velocidad.py correr pong rd_k2_L8,rd_k7.5_L16 --semillas 100-109 --dir calibracion_cobro --pasos 30000
echo FIN

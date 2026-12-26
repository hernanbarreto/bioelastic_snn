#!/bin/bash
# Default de Pong en la segunda máquina, para parear pr, pr_sin_ensenar y las vidas de cu_w1 corridas ahí
cd /home/claude/wt/curiosidad
export OMP_NUM_THREADS=1
until grep -q "CIERRE TERMINADO" results/curiosidad/cierre.log; do sleep 20; done
nice -n 10 python3 experiments/diag_curiosidad.py correr pong default2 150-169
echo CIERRE3 TERMINADO

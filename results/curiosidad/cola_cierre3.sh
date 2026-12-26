#!/bin/bash
# Segunda máquina: default de Pong para parear pr, pr_sin_ensenar y parte de cu_w1; el transitorio del
# nacimiento en W4 y Breakout, con todos los brazos en la misma máquina
cd /home/claude/wt/curiosidad
export OMP_NUM_THREADS=1
until grep -q "CIERRE TERMINADO" results/curiosidad/cierre.log; do sleep 20; done
D="nice -n 10 python3 experiments/diag_curiosidad.py correr"
$D pong default2 150-169
$D w4 default,cu,cu_tarde 100-119
$D breakout default,cu,cu_barajada,cu_tarde 150-159
echo CIERRE3 TERMINADO

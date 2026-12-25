#!/bin/bash
# Chequeo de W4 en las semillas piloto 100 a 119 (calibracion_C.chequeo_w4) y pr, descriptivo
cd /home/claude/wt/curiosidad
export OMP_NUM_THREADS=1
nice -n 10 python3 experiments/exp_curiosidad.py w4 vm,cu,pr 100-119

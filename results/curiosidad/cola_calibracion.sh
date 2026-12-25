#!/bin/bash
# Calibración de w (hipótesis C) en MountainCar con el premio escaso, semillas piloto 120 a 129
cd /home/claude/wt/curiosidad
export OMP_NUM_THREADS=1
nice -n 19 python3 experiments/exp_curiosidad.py calibrar

#!/bin/bash
# cola de la medición preinscrita (README 6.21), un proceso a la vez, con caché por semilla
cd /home/claude/wt/velocidad
export OMP_NUM_THREADS=1
N="nice -n 19 python3"
# Pong: semillas 1000 a 1099, video de la 1000
$N experiments/exp_velocidad.py correr pong default,rd,tf --grabar 1000
# W4: regla 8, semillas 3058 a 3193
NECESIDAD=vel $N experiments/exp_necesidad.py correr vm,rd,tf 3058-3193
# Breakout: semillas 1000 a 1029, video de la 1000
$N experiments/exp_velocidad.py correr breakout default,rd,tf --grabar 1000
# Pong: DQN descriptivo en las mismas semillas
# (DQN de Pong: descriptivo con las vidas de 6.19, enmienda 2)
# Bancos externos (H1)
$N experiments/exp_velocidad.py bancos

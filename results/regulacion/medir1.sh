#!/bin/bash
# Medición, etapa 1: el default en las semillas de medición (no depende de los parámetros fijados)
cd /home/claude/wt/regulacion
export OMP_NUM_THREADS=1
while pgrep -f "cola3.sh" > /dev/null; do sleep 30; done
R="nice -n 19 python3 experiments/exp_regulacion.py"
$R pong default --semillas 2000-2049 --grabar 2000
$R juego carro default --semillas 2000-2009
$R juego montana default --semillas 2000-2015
$R juego breakout default --semillas 2000-2023 --grabar 2000

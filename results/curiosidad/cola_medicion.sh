#!/bin/bash
# Cola de la medición preinscrita (curiosidad_criterios.json, enmienda 4). Un proceso; caché por semilla
cd /home/claude/wt/curiosidad
export OMP_NUM_THREADS=1
C="nice -n 10 python3 experiments/exp_curiosidad.py"
$C correr montana default cu pr grande --semillas 4000-4019 --grabar 4000-4000
$C correr pong32 default pr grande --semillas 4100-4109 --grabar 4100-4100
$C correr pong8 default cu pr --semillas 4000-4029 --grabar 4000-4000
$C correr breakout default cu pr --semillas 4000-4019 --grabar 4000-4000
$C correr carro default cu pr --semillas 4000-4009 --grabar 4000-4000
$C w4 vm,cu,pr 3600-3735
echo COLA TERMINADA

#!/bin/bash
# a2c68: para la conjunta al terminar el mundo que corre (familia_muda). Solo mis procesos.
W=/home/claude/wt/cuerpo3/results/examen_mapa
while [ "$(ls $W/familia_muda/cu_base $W/familia_muda/cu_QMSAVC | grep -c json)" -lt 400 ]; do sleep 5; done
pkill -f "exp_examen_mapa.py correr"; pkill -f "cola_examen_mapa.sh"; date -u +%H:%M

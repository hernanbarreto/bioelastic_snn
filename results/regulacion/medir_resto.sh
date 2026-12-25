#!/bin/bash
# Lo que queda de medir.sh tras el reinicio: maestría, casos y examen (caché por semilla)
cd /home/claude/wt/regulacion
export OMP_NUM_THREADS=1
N="nice -n 10 python3"
R="$N experiments/exp_regulacion.py"
for s in $(seq 2100 2109); do $R maestria default rga rgb --semillas $s --grabar 2100; done
$R casos
$N experiments/examen.py correr '{"nombre": "regulacion_a", "cerebro": {"compuerta_accion": {"umbral": 9, "n0": 1000}}}'
$N experiments/examen.py correr '{"nombre": "regulacion_b", "cerebro": {"tendencia": 10000.0}}'
echo FIN

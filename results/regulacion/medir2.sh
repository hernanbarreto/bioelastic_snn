#!/bin/bash
# Medición, etapa 2: las piezas con los parámetros fijados (regulacion_criterios.json, fijados)
cd /home/claude/wt/regulacion
export OMP_NUM_THREADS=1
while pgrep -f "medir1.sh" > /dev/null; do sleep 30; done
R="nice -n 19 python3 experiments/exp_regulacion.py"
for s in $(seq 2000 2049); do $R pong rga rgb --semillas $s --grabar 2000; done
$R juego carro rga rgb --semillas 2000-2009
for s in $(seq 2000 2015); do $R juego montana rga rgb --semillas $s; done
for s in $(seq 2000 2023); do $R juego breakout rga rgb --semillas $s --grabar 2000; done
NECESIDAD=rg nice -n 19 python3 experiments/exp_necesidad.py correr vm,rga,rgb 3330-3429
for s in $(seq 2100 2109); do $R maestria default rga rgb --semillas $s --grabar 2100; done
$R casos
nice -n 19 python3 experiments/examen.py correr '{"nombre": "regulacion_a", "cerebro": {"compuerta_accion": {"umbral": 9, "n0": 1000}}}'
nice -n 19 python3 experiments/examen.py correr '{"nombre": "regulacion_b", "cerebro": {"tendencia": 10000.0}}'

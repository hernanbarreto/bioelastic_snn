#!/bin/bash
# Medición preinscrita de la regulación, un proceso; la caché por semilla permite retomarla
cd /home/claude/wt/regulacion
export OMP_NUM_THREADS=1
N="nice -n 10 python3"
R="$N experiments/exp_regulacion.py"
$R pong default --semillas 2000-2049 --grabar 2000
$R juego carro default --semillas 2000-2009
$R juego montana default --semillas 2000-2015
$R juego breakout default --semillas 2000-2023 --grabar 2000
for s in $(seq 2000 2049); do $R pong rga rgb --semillas $s --grabar 2000; done
$R juego carro rga rgb --semillas 2000-2009
for s in $(seq 2000 2015); do $R juego montana rga rgb --semillas $s; done
for s in $(seq 2000 2023); do $R juego breakout rga rgb --semillas $s --grabar 2000; done
NECESIDAD=rg $N experiments/exp_necesidad.py correr vm,rga,rgb 3330-3429
for s in $(seq 2100 2109); do $R maestria default rga rgb --semillas $s --grabar 2100; done
$R casos
$N experiments/examen.py correr '{"nombre": "regulacion_a", "cerebro": {"compuerta_accion": {"umbral": 9, "n0": 1000}}}'
$N experiments/examen.py correr '{"nombre": "regulacion_b", "cerebro": {"tendencia": 10000.0}}'
echo FIN

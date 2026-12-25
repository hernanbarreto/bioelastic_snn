#!/bin/bash
# Diagnósticos en semillas piloto y examen único (informativo). Un proceso; caché por semilla
cd /home/claude/wt/curiosidad
export OMP_NUM_THREADS=1
D="nice -n 10 python3 experiments/diag_curiosidad.py correr"
$D carro default,cu,cu_se_apaga,cu_gasto,cu_barajada,cu_tarde,cu_w1 150-169
$D pong cu_tarde,cu_w1,pr,pr_sin_ensenar 150-169
$D montana cu,cu_barajada,cu_tarde 150-159
nice -n 10 python3 experiments/examen.py correr '{"nombre": "curiosidad", "cerebro": {"curiosidad": 9.0}}' --sin_default
nice -n 10 python3 experiments/examen.py correr '{"nombre": "prospectiva", "cerebro": {"prospectiva": [0.8, 0.95]}}' --sin_default
echo CIERRE TERMINADO

#!/bin/bash
# Después de la medición: diagnósticos en semillas piloto y el examen único (informativo). Un proceso
cd /home/claude/wt/curiosidad
export OMP_NUM_THREADS=1
until grep -q "COLA TERMINADA" results/curiosidad/medicion.log; do sleep 20; done
D="nice -n 10 python3 experiments/diag_curiosidad.py correr"
$D pong default,cu,cu_barajada,cu_tarde,pr,pr_sin_ensenar 150-169
$D montana cu,cu_barajada,cu_tarde 150-159
$D w4 default,cu,cu_barajada,cu_tarde,pr,pr_sin_ensenar 100-119
nice -n 10 python3 experiments/examen.py correr '{"nombre": "curiosidad", "cerebro": {"curiosidad": 9.0}}' --sin_default
nice -n 10 python3 experiments/examen.py correr '{"nombre": "prospectiva", "cerebro": {"prospectiva": [0.8, 0.95]}}' --sin_default
echo CIERRE TERMINADO

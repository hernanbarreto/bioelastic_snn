#!/bin/bash
# pilotos después de la calibración (README 6.25): el elegido con el cobro de los spikes laterales
# (enmienda 4), el chequeo en W4 y el ancho del control grande. Con caché: se relanza sin repetir
cd /home/claude/wt/velocidad
export OMP_NUM_THREADS=1
P="nice -n 10 python3"
RD=$(python3 -c "import json;print(json.load(open('results/velocidad/calibracion_pong_rd.json'))['elegido'])")
TF=$(python3 -c "import json;print(json.load(open('results/velocidad/calibracion_pong_tf.json'))['elegido'])")
$P experiments/exp_velocidad.py correr pong $RD --semillas 100-109 --dir calibracion_cobro --pasos 30000
$P experiments/exp_velocidad.py correr pong grande_40,grande_48,grande_56,grande_64 --semillas 100-104 --dir calibracion --pasos 30000
NECESIDAD=vel $P experiments/exp_necesidad.py piloto_vel $RD
NECESIDAD=vel $P experiments/exp_necesidad.py piloto_vel $TF
echo FIN

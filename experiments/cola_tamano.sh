#!/bin/bash
# tamano_criterios.json: la curva de tamaño. Retoma por archivo; lee sola al terminar. Se lanza con control/turno.sh 25 tamano
cd "$(dirname "$0")/.." || exit 1
python3 experiments/exp_tamano.py correr && python3 experiments/exp_tamano.py leer > results/tamano/lectura.txt

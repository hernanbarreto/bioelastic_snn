#!/bin/bash
# tamano_criterios.json: la curva de tamaño. Retoma por archivo; lee después de cada tanda. Se lanza con control/turno.sh 25 tamano
cd "$(dirname "$0")/.." || exit 1
for t in correr grandes vistazo; do python3 experiments/exp_tamano.py $t && python3 experiments/exp_tamano.py leer > results/tamano/lectura.txt; done
python3 experiments/mnist_tamano.py > results/tamano/lectura_pmnist10.txt

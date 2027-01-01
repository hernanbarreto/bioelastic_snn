#!/bin/bash
# ¿Se estorban las piezas del escalón siguiente? (choques_criterios.json), detrás de la puerta de pobre. Retoma.
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sleep 30
while pgrep -f "experiments/exp_piezas.py experiments/pobre_criterios.json" > /dev/null; do sleep 20; done
python experiments/exp_choques.py experiments/choques_criterios.json correr acrobot,familia_espejo_vuelven,familia,montana,pong,w4 && echo TERMINO

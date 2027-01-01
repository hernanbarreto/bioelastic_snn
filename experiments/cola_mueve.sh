#!/bin/bash
# Confirmación de «mueve» sobre la 0.8.0 (mueve_criterios.json). W4 primero: si una vida difiere, se detiene. Retoma; guarda cada tanto.
# Uso: setsid nohup /home/claude/control/turno.sh 10 mueve bash experiments/cola_mueve.sh >> results/piezas/cola_mueve.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
guardar() { git add results/piezas; git commit -qm "Mueve: vidas de la confirmación" -- results/piezas && git push -q origin HEAD; }
( while sleep 1800; do guardar; done ) & g=$!
trap 'kill $g; guardar' EXIT
nice -n 5 python experiments/exp_piezas.py correr mueve w4 && python experiments/exp_piezas.py identicas mueve w4 || { echo "SE DETIENE: W4"; exit 1; }
nice -n 5 python experiments/exp_piezas.py correr mueve pong_espejo,secuencia,cambio_espejo,cambio_ciclo,cambio_par,familia_espejo_vuelve,familia_muda,pong,buscar,esquivar && echo "TERMINO"

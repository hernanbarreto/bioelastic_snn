#!/bin/bash
# El examen con los mapas de cada rama, sobre version07 (examen_mapa_criterios.json). W4 primero. Retoma; guarda cada tanto.
# Uso: setsid nohup bash experiments/cola_examen_mapa.sh >> results/examen_mapa/cola.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
guardar() { git add results/examen_mapa; git commit -qm "Examen con mapas: vidas de la confirmación" -- results/examen_mapa && git push -q origin HEAD:refs/heads/agent/cuerpo3; }
( while sleep 1800; do guardar; done ) & g=$!
trap 'kill $g; guardar' EXIT
nice -n 1 python experiments/exp_examen_mapa.py correr "${1:-w4,familia_espejo_vuelven,familia_espejo_viva,carro,acrobot,atrapar,buscar,secuencia,familia,familia_muda,queda,alterna,cambio_espejo,cambio_ciclo,cambio_par,pong,esquivar,montana,montana_lenta,calle,quietud,quietud_carro,elegir}"
echo "TERMINO"

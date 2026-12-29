#!/bin/bash
# Examinarse antes de darse por sabida, sobre version07. W4 sola; los otros mundos, solo si pasa. Retoma; guarda cada tanto.
# Uso: setsid nohup bash experiments/cola_examen_sabe.sh w4 >> results/examen_sabe/cola.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
guardar() { git add results/examen_sabe; git commit -qm "Examinarse: vidas de la confirmación" -- results/examen_sabe && git push -q origin HEAD:refs/heads/agent/memoria07b; }
( while sleep 1200; do guardar; done ) & g=$!
trap 'kill $g; guardar' EXIT
nice -n 5 python experiments/exp_examen_sabe.py correr "$1" $2
echo "TERMINO $1"

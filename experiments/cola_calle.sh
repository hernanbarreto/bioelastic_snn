#!/bin/bash
# La ampliación de la calle cerrada, cuando termina cola_desafios.sh. De a un proceso; retoma desde la caché.
# Uso: setsid nohup bash experiments/cola_calle.sh >> results/desafios/cola_calle.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OPENBLAS_CORETYPE=Haswell BIOELASTIC_NUCLEO=1
exec 7> /tmp/cola_calle.lock
flock -n 7 || { echo "ya hay una cola"; exit 1; }
while pgrep -f 'cola_desafios.sh' > /dev/null; do sleep 30; done
while [ "$(pgrep -fc '^[^ ]*python3 experiments/(medir_|exp_|diag_)')" -ge 2 ]; do sleep 20; done
guardar() { git add results/desafios/calle results/desafios/informe_calle.*; git commit -qm "Calle cerrada: ampliación" -- results/desafios/calle results/desafios/informe_calle.* > /dev/null; git push -q origin agent/desafios; }
( while sleep 300; do guardar; done ) 7>&- & G=$!
trap 'kill $G; guardar' EXIT
echo "== $(date -u +%FT%TZ) correr"
nice python3 experiments/exp_calle.py correr && nice python3 experiments/exp_calle.py leer > results/desafios/informe_calle.txt
echo "== $(date -u +%FT%TZ) fin"

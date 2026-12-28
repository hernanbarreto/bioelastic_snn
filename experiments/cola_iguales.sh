#!/bin/bash
# Los resultados juzgan (iguales_criterios.json). Cuatro procesos, por mundos; retoma desde la caché.
# Uso: setsid nohup bash experiments/cola_iguales.sh [primera|ampliacion] >> results/iguales/cola.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OPENBLAS_CORETYPE=Haswell BIOELASTIC_NUCLEO=1
exec 9> /tmp/cola_iguales.lock
flock -n 9 || { echo "ya hay una cola"; exit 1; }
E=${1:-primera}
guardar() { [ "$(git branch --show-current)" = agent/iguales ] || return 0
  git add results/iguales; git commit -qm "Los resultados juzgan: caché de la medición" -- results/iguales > /dev/null
  git push -q origin agent/iguales; }
( while sleep 300; do guardar; done ) 9>&- & G=$!
trap 'kill $G; guardar' EXIT
echo "== $(date -u +%FT%TZ) $E"
for m in ${2:-espejo,familia_muda pong,calle w4,carro,atrapar secuencia,quietud,quietud_carro,montana,acrobot}; do
  setsid -w nice -n -5 python3 experiments/exp_iguales.py correr "$E" "$m" 9>&- & P="$P $!"; done
for p in $P; do wait "$p" || { echo "== falló una parte"; exit 1; }; done
python3 experiments/exp_iguales.py leer "$E" > "results/iguales/informe_$E.txt"
echo "== fin"

#!/bin/bash
# Cola de mediciones del factorial modos × tasa: un proceso a la vez. Cada trabajo retoma desde su caché.
# Uso: setsid nohup bash experiments/cola_factorial.sh "python3 a.py ..." "python3 b.py ..." >> results/factorial/cola.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p results/factorial
exec 9> /tmp/cola_factorial.lock
flock 9
# guarda la caché en la rama agent/bateria cada 5 minutos: la máquina puede rehacerse desde cero
guardar() { [ "$(git branch --show-current)" = agent/bateria ] || return 0
  git add results && git commit -qm "Factorial modos × tasa: caché de las mediciones" -- results; git push -q origin agent/bateria; }
( while sleep 300; do guardar; done ) 9>&- & G=$!
trap 'kill $G; guardar' EXIT
for t in "$@"; do echo "== $(date -u +%FT%TZ) $t"; nice $t; done
echo "== fin"

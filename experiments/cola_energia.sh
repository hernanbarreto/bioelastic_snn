#!/bin/bash
# Cola de mediciones de la línea de energía: un proceso a la vez. Cada trabajo retoma desde su caché.
# Uso: setsid nohup bash experiments/cola_energia.sh "python3 a.py ..." "python3 b.py ..." &
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec 9> /tmp/cola_energia.lock
flock 9
for t in "$@"; do echo "== $(date -u +%FT%TZ) $t"; nice $t; done
echo "== fin"

#!/bin/bash
# Cola de las capas: un proceso a la vez, cada uno espera que haya menos de dos mediciones en la máquina. Todo retoma de su caché.
# Uso: setsid nohup bash experiments/cola_capas.sh "python3 experiments/exp_capas.py diag arbol" ... >> results/capas/cola.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p results/capas
exec 9> /tmp/cola_capas.lock
flock 9
guardar() { [ "$(git branch --show-current)" = agent/capas ] || return 0
  git add results/capas results/mundo && git commit -qm "Capas: caché de las mediciones"; git push -q origin agent/capas; }
( while sleep 300; do guardar; done ) 9>&- & G=$!
trap 'kill $G; guardar' EXIT
for t in "$@"; do echo "== $(date -u +%FT%TZ) $t"; nice bash experiments/esperar_turno.sh $t; done
echo "== fin"

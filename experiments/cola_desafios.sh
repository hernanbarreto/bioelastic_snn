#!/bin/bash
# Cola de la línea de desafíos: un proceso a la vez, y solo cuando la máquina tiene lugar. Cada trabajo retoma desde su caché.
# Uso: setsid nohup bash experiments/cola_desafios.sh "secuencia default,suf 11000-11030" ... >> results/desafios/cola.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec 9> /tmp/cola_desafios.lock
flock 9
guardar() { [ "$(git branch --show-current)" = agent/desafios ] || return 0
  git add results/desafios && git commit -qm "Desafíos: caché de las mediciones" -- results/desafios; git push -q origin agent/desafios; }
# lugar: a lo sumo una medición larga de otra línea en marcha (dos procesadores)
ajenas() { pgrep -fc '^[^ ]*python3 experiments/(medir_|exp_|diag_)'; }
( while sleep 300; do guardar; done ) 9>&- & G=$!
trap 'kill $G; guardar' EXIT
for t in "$@"; do
  while [ "$(ajenas)" -ge 2 ]; do sleep 60; done
  echo "== $(date -u +%FT%TZ) $t"
  nice python3 experiments/exp_desafios.py correr $t
done
echo "== fin"

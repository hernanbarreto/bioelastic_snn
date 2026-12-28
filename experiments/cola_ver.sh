#!/bin/bash
# Notar al ver (ver_criterios.json). De a un proceso, detrás de la forma que sigue (forma_criterios.json). Retoma desde la caché.
# Uso: setsid nohup bash experiments/cola_ver.sh >> results/ver/cola.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OPENBLAS_CORETYPE=Haswell BIOELASTIC_NUCLEO=1
exec 6> /tmp/cola_ver.lock
flock -n 6 || { echo "ya hay una cola"; exit 1; }
guardar() { [ "$(git branch --show-current)" = agent/ver ] || return 0
  git add results/ver; git commit -qm "Notar al ver: caché de la medición" -- results/ver > /dev/null
  git push -q origin agent/ver; }
lugar() { while [ "$(pgrep -fc '^[^ ]*python3 experiments/(medir_|exp_|diag_)')" -ge 2 ]; do sleep 30; done; }
while pgrep -f '^[^ ]*python3 experiments/exp_forma.py correr' > /dev/null; do sleep 60; done
( while sleep 300; do guardar; done ) 6>&- & G=$!
trap 'kill $G; guardar' EXIT
for m in secuencia calle espejo quietud_carro quietud w4 pong; do
  lugar; echo "== $(date -u +%FT%TZ) $m"
  nice python3 experiments/exp_ver.py correr $m || { echo "== se detiene en: $m"; exit 1; }
done
nice python3 experiments/exp_ver.py leer > results/ver/informe.txt || exit 1
echo "== fin"

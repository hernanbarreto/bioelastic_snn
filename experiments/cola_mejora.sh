#!/bin/bash
# Seguir mejorando (mejora_criterios.json). De a un proceso, detrás de notar al ver (cola_ver.sh). Retoma desde la caché.
# Uso: setsid nohup bash experiments/cola_mejora.sh >> results/mejora/cola.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OPENBLAS_CORETYPE=Haswell BIOELASTIC_NUCLEO=1
exec 7> /tmp/cola_mejora.lock
flock -n 7 || { echo "ya hay una cola"; exit 1; }
guardar() { [ "$(git branch --show-current)" = agent/mejora ] || return 0
  git add results/mejora; git commit -qm "Seguir mejorando: caché de la medición" -- results/mejora > /dev/null
  git push -q origin agent/mejora; }
lugar() { while pgrep -f '^[^ ]*python3 experiments/version04.py' > /dev/null; do sleep 60; done      # la prueba de la 0.4.0 va primero
  while [ "$(pgrep -fc '^[^ ]*python3 experiments/(medir_|exp_|diag_)')" -ge 2 ]; do sleep 30; done; }
while pgrep -f 'experiments/cola_(ver|recuerdos).sh' > /dev/null; do sleep 60; done
( while sleep 300; do guardar; done ) 7>&- & G=$!
trap 'kill $G; guardar' EXIT
for m in secuencia pong quietud_carro calle quietud w4; do
  lugar; echo "== $(date -u +%FT%TZ) $m"
  nice -n 15 python3 experiments/exp_mejora.py correr $m || { echo "== se detiene en: $m"; exit 1; }
done
nice python3 experiments/exp_mejora.py leer > results/mejora/informe.txt || exit 1
echo "== fin"

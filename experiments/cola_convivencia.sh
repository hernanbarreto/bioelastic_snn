#!/bin/bash
# Cola de la enmienda 6: ramas solo en la acción sobre el default que duerme. Espera a cola_reconocer.sh y a cola_desafios.sh, que corren
# en su propio worktree, y toma sus elecciones. De a un proceso.
# Uso: setsid nohup bash experiments/cola_convivencia.sh >> results/desafios/cola_convivencia.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec 7> /tmp/cola_convivencia.lock
flock -n 7 || { echo "ya hay una cola"; exit 1; }
exec 8> /tmp/cola_reconocer.lock
flock 8
exec 9> /tmp/cola_desafios.lock
flock 9
guardar() { [ "$(git branch --show-current)" = agent/convivencia ] || return 0
  git add results/desafios; git commit -qm "${1:-Convivencia: caché de las mediciones}" -- results/desafios $2 > /dev/null; git push -q origin agent/convivencia; }
lugar() { while [ "$(pgrep -fc '^[^ ]*python3 experiments/(medir_|exp_|diag_)')" -ge 2 ]; do sleep 60; done; }
( while sleep 300; do guardar; done ) 7>&- 8>&- 9>&- & G=$!
trap 'kill $G; guardar' EXIT
for t in "fijar heredar" \
  "correr secuencia duerme,ACC,ACC_REC,RAMAS,RECONOCE,ACC_SIN 14000-14030" \
  "correr quietud duerme,ACC,ACC_REC,RAMAS 14200-14220" "correr quietud_carro duerme,ACC,ACC_REC,RAMAS 14300-14320"; do
  lugar
  echo "== $(date -u +%FT%TZ) $t"
  nice python3 experiments/exp_desafios.py $t || { echo "== se detiene en: $t"; exit 1; }
  case "$t" in fijar*) guardar "Convivencia: las elecciones de agent/desafios" experiments/desafios_criterios.json;; esac
done
nice python3 experiments/exp_desafios.py convivencia > results/desafios/informe_convivencia.txt
echo "== fin"

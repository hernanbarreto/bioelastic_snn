#!/bin/bash
# Cola de la prueba de transferencia (transferencia_criterios.json). Espera a cola_convivencia.sh y a las que ella espera. De a un proceso.
# Uso: setsid nohup bash experiments/cola_transferencia.sh >> results/transferencia/cola.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec 6> /tmp/cola_transferencia.lock
flock -n 6 || { echo "ya hay una cola"; exit 1; }
exec 7> /tmp/cola_convivencia.lock
flock 7
exec 8> /tmp/cola_reconocer.lock
flock 8
exec 9> /tmp/cola_desafios.lock
flock 9
guardar() { [ "$(git branch --show-current)" = agent/convivencia ] || return 0
  git add results/transferencia; git commit -qm "Transferencia: caché de las mediciones" -- results/transferencia > /dev/null; git push -q origin agent/convivencia; }
lugar() { while [ "$(pgrep -fc '^[^ ]*python3 experiments/(medir_|exp_|diag_)')" -ge 2 ]; do sleep 60; done; }
( while sleep 300; do guardar; done ) 6>&- 7>&- 8>&- 9>&- & G=$!
trap 'kill $G; guardar' EXIT
for t in "comun duerme,suf_ram,suf_acc 17000-17005" "propio duerme,suf_ram,suf_acc 17000-17005" \
  "comun duerme,suf_ram,suf_acc 18000-18020" "propio duerme,suf_ram,suf_acc 18000-18020"; do
  lugar
  echo "== $(date -u +%FT%TZ) $t"
  nice python3 experiments/exp_transferencia.py correr $t || { echo "== se detiene en: $t"; exit 1; }
done
nice python3 experiments/exp_transferencia.py leer > results/transferencia/informe.txt
echo "== fin"

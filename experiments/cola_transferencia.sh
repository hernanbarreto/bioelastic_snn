#!/bin/bash
# Cola de la prueba de transferencia (transferencia_criterios.json). Va después de cola_convivencia.sh, sin quitarle el lugar a
# cola_repaso.sh. De a un proceso.
# Uso: setsid nohup bash experiments/cola_transferencia.sh >> results/transferencia/cola.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec 6> /tmp/cola_transferencia.lock
flock -n 6 || { echo "ya hay una cola"; exit 1; }
# empieza cuando convivencia terminó (su informe), y usa solo el lugar que deja la cola de repaso y mantenimiento
until [ -s results/desafios/informe_convivencia.txt ] && ! pgrep -f 'cola_convivencia.sh' > /dev/null; do sleep 120; done
guardar() { [ "$(git branch --show-current)" = agent/convivencia ] || return 0
  git add results/transferencia; git commit -qm "Transferencia: caché de las mediciones" -- results/transferencia > /dev/null; git push -q origin agent/convivencia; }
cuantos() { pgrep -fc '^[^ ]*python3 experiments/(medir_|exp_|diag_)'; }
# libre: menos de dos mediciones en marcha, y la de repaso, si está viva, ya tiene la suya
libre() { [ "$(cuantos)" -lt 2 ] && { ! pgrep -f 'cola_repaso.sh' > /dev/null || pgrep -f '^[^ ]*python3 experiments/exp_(repaso|desafios)' > /dev/null; }; }
lugar() { until libre; do sleep 60; done; }
( while sleep 300; do guardar; done ) 6>&- & G=$!
trap 'kill $G; guardar' EXIT
for t in "comun duerme,suf_ram,suf_acc 17000-17005" "propio duerme,suf_ram,suf_acc 17000-17005" \
  "comun duerme,suf_ram,suf_acc 18000-18020" "propio duerme,suf_ram,suf_acc 18000-18020"; do
  lugar
  echo "== $(date -u +%FT%TZ) $t"
  nice python3 experiments/exp_transferencia.py correr $t || { echo "== se detiene en: $t"; exit 1; }
done
nice python3 experiments/exp_transferencia.py leer > results/transferencia/informe.txt
echo "== fin"

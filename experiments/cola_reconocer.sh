#!/bin/bash
# Cola de la enmienda 4: las ramas que reconocen. Espera a que termine cola_desafios.sh (el mismo candado) y corre de a un proceso.
# Uso: setsid nohup bash experiments/cola_reconocer.sh >> results/desafios/cola_reconocer.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec 8> /tmp/cola_reconocer.lock
flock -n 8 || { echo "ya hay una cola"; exit 1; }
exec 9> /tmp/cola_desafios.lock
flock 9
guardar() { [ "$(git branch --show-current)" = agent/desafios ] || return 0
  git add results/desafios; git commit -qm "${1:-Desafíos: caché de las mediciones}" -- results/desafios $2 > /dev/null; git push -q origin agent/desafios; }
lugar() { while [ "$(pgrep -fc '^[^ ]*python3 experiments/(medir_|exp_|diag_)')" -ge 2 ]; do sleep 60; done; }
( while sleep 300; do guardar; done ) 8>&- 9>&- & G=$!
trap 'kill $G; guardar' EXIT
for t in \
  "correr secuencia RAMAS,suf_ram_rec,suf_ram_rec2 10030-10040" "fijar reconoce" \
  "correr secuencia default,RAMAS,RECONOCE 12000-12030" \
  "correr calle default,RAMAS,RECONOCE 12100-12130" \
  "correr quietud default,RECONOCE 12200-12220" "correr quietud_carro default,RECONOCE 12300-12320"; do
  lugar
  echo "== $(date -u +%FT%TZ) $t"
  nice python3 experiments/exp_desafios.py $t || { echo "== se detiene en: $t"; exit 1; }
  case "$t" in fijar*) guardar "Desafíos: ${t#fijar }, elegido con la regla preinscripta" experiments/desafios_criterios.json;; esac
done
nice python3 experiments/exp_desafios.py reconocer > results/desafios/informe_reconocer.txt
echo "== fin"

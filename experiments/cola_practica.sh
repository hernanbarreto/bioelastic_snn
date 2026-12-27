#!/bin/bash
# Cola de la enmienda 5: practicar en una copia. Espera a que terminen cola_reconocer.sh y cola_desafios.sh, y corre de a un proceso.
# Uso: setsid nohup bash experiments/cola_practica.sh >> results/desafios/cola_practica.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec 7> /tmp/cola_practica.lock
flock -n 7 || { echo "ya hay una cola"; exit 1; }
exec 8> /tmp/cola_reconocer.lock
flock 8
exec 9> /tmp/cola_desafios.lock
flock 9
guardar() { [ "$(git branch --show-current)" = agent/desafios ] || return 0
  git add results/desafios; git commit -qm "${1:-Desafíos: caché de las mediciones}" -- results/desafios > /dev/null; git push -q origin agent/desafios; }
lugar() { while [ "$(pgrep -fc '^[^ ]*python3 experiments/(medir_|exp_|diag_)')" -ge 2 ]; do sleep 60; done; }
( while sleep 300; do guardar; done ) 7>&- 8>&- 9>&- & G=$!
trap 'kill $G; guardar' EXIT
python3 -c 'import json,sys; sys.exit("reconoce" not in json.load(open("experiments/desafios_criterios.json"))["eleccion"])' \
  || { echo "== falta elegir la forma de reconocer (cola_reconocer.sh)"; exit 1; }
for t in "correr quieta_larga_carro default,RECONOCE,PRACTICA 13100-13120" "correr quieta_larga default,RECONOCE,PRACTICA 13000-13020"; do
  lugar
  echo "== $(date -u +%FT%TZ) $t"
  nice python3 experiments/exp_desafios.py $t || { echo "== se detiene en: $t"; exit 1; }
done
nice python3 experiments/exp_desafios.py practicar > results/desafios/informe_practica.txt
echo "== fin"

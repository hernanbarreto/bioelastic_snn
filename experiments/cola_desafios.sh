#!/bin/bash
# Cola de la línea de desafíos: un proceso a la vez, y solo cuando la máquina tiene lugar. Cada trabajo retoma desde su caché.
# Sin argumentos corre todo lo preinscripto, en orden. Las elecciones las escribe `fijar` con la regla ya escrita y se commitean
# antes de medir. Si a una regla le faltan datos, la cola se detiene.
# Uso: setsid nohup bash experiments/cola_desafios.sh >> results/desafios/cola.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec 9> /tmp/cola_desafios.lock
flock -n 9 || { echo "ya hay una cola"; exit 1; }
# commitea solo sus archivos, sin tocar lo que haya preparado otro
guardar() { [ "$(git branch --show-current)" = agent/desafios ] || return 0
  git add results/desafios; git commit -qm "${1:-Desafíos: caché de las mediciones}" -- results/desafios $2 > /dev/null; git push -q origin agent/desafios; }
# lugar: a lo sumo una medición larga de otra línea en marcha (dos procesadores)
lugar() { while [ "$(pgrep -fc '^[^ ]*python3 experiments/(medir_|exp_|diag_)')" -ge 2 ]; do sleep 60; done; }
( while sleep 300; do guardar; done ) 9>&- & G=$!
trap 'kill $G; guardar' EXIT
if [ $# -eq 0 ]; then set -- \
  "correr piloto_alto6 default 10003-10013" "correr piloto_alto4 default 10003-10013" "correr piloto_alto8 default 10003-10013" \
  "fijar alto" \
  "correr secuencia default 11000-11030" "correr turnos default 11000-11015" \
  "correr calle suf,suf_alerta 10003-10013" "correr quietud suf,suf_alerta 10003-10013" \
  "fijar pieza" \
  "correr secuencia RAMAS 11000-11030" \
  "correr quietud default,RAMAS 11200-11220" "correr quietud_carro default,RAMAS 11300-11320" \
  "refutar" \
  "correr secuencia RAMAS_AZAR,grande 11000-11030" \
  "correr secuencia PIEZA 11000-11030" "correr quietud PIEZA 11200-11220" \
  "correr calle default,RAMAS 11100-11130" "refutar" \
  "fijar proteccion" "correr secuencia PROTECCION,TAU3 10013-10018" "fijar tau" \
  "correr secuencia PROTECCION 11000-11030" "correr quietud PROTECCION 11200-11220" \
  "correr calle PIEZA,PROTECCION,RAMAS_AZAR 11100-11130" \
  "correr nueva_alto default 11000-11030" "correr nueva_cruce default 11100-11130" \
  "correr secuencia_ojo_propio default 11000-11015"
fi
for t in "$@"; do
  lugar
  echo "== $(date -u +%FT%TZ) $t"
  nice python3 experiments/exp_desafios.py $t || { echo "== se detiene en: $t"; exit 1; }
  case "$t" in fijar*) guardar "Desafíos: ${t#fijar }, elegido con la regla preinscripta" experiments/desafios_criterios.json;; esac
done
nice python3 experiments/exp_desafios.py informe > results/desafios/informe.txt
echo "== fin"

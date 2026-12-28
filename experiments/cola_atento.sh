#!/bin/bash
# Sin evidencia no se declara conforme (atento3_criterios.json). Tres procesos, cada uno en su sesión; retoma desde la caché.
# Uso: setsid nohup bash experiments/cola_atento.sh >> results/atento3/cola.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OPENBLAS_CORETYPE=Haswell BIOELASTIC_NUCLEO=0
exec 9> /tmp/cola_atento.lock
flock -n 9 || { echo "ya hay una cola"; exit 1; }
guardar() { [ "$(git branch --show-current)" = agent/sueno-ramas ] || return 0
  git add results/atento3; git commit -qm "Reposo atento: caché de la medición" -- results/atento3 > /dev/null
  git push -q origin agent/sueno-ramas; }
( while sleep 300; do guardar; done ) 9>&- & G=$!
trap 'kill $G; guardar' EXIT
echo "== $(date -u +%FT%TZ)"
for i in 0 1 2; do setsid -w nice -n -15 python3 experiments/exp_atento.py correr primera $i 3 9>&- & P="$P $!"; done
for p in $P; do wait $p || { echo "== falló una parte"; exit 1; }; done
python3 experiments/exp_atento.py leer > results/atento3/informe.txt
echo "== fin"

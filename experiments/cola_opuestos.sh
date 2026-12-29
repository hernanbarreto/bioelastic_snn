#!/bin/bash
# Qué actos se oponen: dicho, corregible, aprendido y mal dicho (parejas_criterios.json), en Rust, un proceso; retoma. Espera por el candado a que terminen
# las colas de version07. W4 primero y entero.
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1
cd "$(dirname "$0")/.." || exit 1
mkdir -p results/parejas_confirma
until ls "${VERSION07:-../version07}"/results/version07/lectura_w4_largo.txt "${VERSION07:-../version07}"/results/version07/lectura_familia_espejo_vuelve.txt > /dev/null 2>&1; do sleep 60; done
exec 7> /tmp/cola_transferencia.lock; flock 7
for m in $(python3 -c "import json; print(*json.load(open('experiments/parejas_criterios.json'))['mundos'])"); do
  nice -n 15 python3 experiments/exp_opuestos.py correr "$m" 7>&- || { echo "se detiene en $m"; exit 1; }
  nice -n 15 python3 experiments/exp_opuestos.py leer "$m" 7>&- > "results/parejas_confirma/lectura_$m.txt" || { echo "no se pudo leer $m"; exit 1; }
  git add results/parejas_confirma && git commit -qm "Parejas: $m" && git push -q origin HEAD
  if [ "$m" = w4 ] && ! grep -q "3000 pares.*3000 vidas" results/parejas_confirma/lectura_w4.txt; then echo "W4: hay vidas distintas; se detiene"; exit 1; fi
done
echo LISTO parejas

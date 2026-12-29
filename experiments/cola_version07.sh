#!/bin/bash
# Ubicarse, elegir y los actos, solos y juntos (version07_criterios.json), en Rust, un proceso; retoma. W4 primero y entero. NO se lanza sin aviso.
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1
cd "$(dirname "$0")/.." || exit 1
mkdir -p results/version07
exec 7> /tmp/cola_transferencia.lock; flock 7
for m in $(python3 -c "import json; print(*json.load(open('experiments/version07_criterios.json'))['mundos'])"); do
  nice -n 15 python3 experiments/exp_version07.py correr "$m" 7>&- || { echo "se detiene en $m"; exit 1; }
  if [ "$m" = w4 ]; then python3 experiments/exp_version07.py w4 7>&- || exit 1; fi
  nice -n 15 python3 experiments/exp_version07.py leer "$m" 7>&- > "results/version07/lectura_$m.txt" || { echo "no se pudo leer $m"; exit 1; }
  git add results/version07 && git commit -qm "version07: $m" && git push -q origin HEAD
done
echo LISTO version07

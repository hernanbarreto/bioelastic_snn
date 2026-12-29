#!/bin/bash
# La familia del espejo con vuelta a Atrapar, red viva (version07_criterios.json, vuelta). Espera a las otras colas por el candado; retoma.
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1
cd "$(dirname "$0")/.." || exit 1
mkdir -p results/version07
exec 7> /tmp/cola_transferencia.lock; flock 7
nice -n 15 python3 experiments/exp_version07.py correr familia_espejo_vuelve 7>&- || { echo "se detiene en familia_espejo_vuelve"; exit 1; }
nice -n 15 python3 experiments/exp_version07.py leer familia_espejo_vuelve 7>&- > results/version07/lectura_familia_espejo_vuelve.txt || { echo "no se pudo leer familia_espejo_vuelve"; exit 1; }
git add results/version07 && git commit -qm "version07: la vuelta a Atrapar, red viva" && git push -q origin HEAD
echo LISTO vuelta

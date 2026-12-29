#!/bin/bash
# El examen corregido (examen_percibe_criterios.json). Detrás de Acrobot: espera su lectura
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1
cd "$(dirname "$0")/.." || exit 1
exec 9> /tmp/cola_examen_percibe.lock; flock -n 9 || exit 0
[ -s results/examen_percibe/informe.json ] && exit 0
until [ -s /home/claude/wt/version07/results/version07/informe_acrobot_primera.json ]; do sleep 30; done
python3 experiments/exp_examen_percibe.py correr && python3 experiments/exp_examen_percibe.py leer > results/examen_percibe/lectura.txt || { echo "se detiene"; exit 1; }
git add results/examen_percibe && git commit -qm "El examen que sigue percibiendo: vidas y lectura" && git push -q origin HEAD
echo LISTO examen_percibe

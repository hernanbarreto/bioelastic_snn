#!/bin/bash
# Exploración corregida con el núcleo en Rust (README 6.35): la ampliación y los controles que van al núcleo. Retoma desde la caché.
# Uso: cd <worktree>; setsid nohup bash experiments/cola_sustento.sh >> results/progreso/cola_sustento.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1
export OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 BIOELASTIC_NUCLEO=1 PIEZA=sil FORMA=sus
nice python3 experiments/medir_silencio.py correr && nice python3 experiments/medir_silencio.py ampliar
git add results/progreso; git commit -qm "Exploración corregida: caché de las mediciones" -- results/progreso && git push -q origin HEAD:agent/progreso

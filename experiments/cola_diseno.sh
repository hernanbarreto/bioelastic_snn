#!/bin/bash
# Vidas de diseño del azar por rama (conjunta_criterios.json, enmienda 1) y después lo que falta del piloto. Retoma desde la caché.
# Uso: cd <worktree>; setsid nohup bash experiments/cola_diseno.sh >> results/conjunta/cola_diseno.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1
export OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 BIOELASTIC_NUCLEO=1
nice -n 10 python3 experiments/exp_conjunta.py diseno
cd /home/claude/wt/version06 && exec bash experiments/cola_conjunta.sh >> results/conjunta/cola.log 2>&1

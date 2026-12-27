#!/bin/bash
# Fija los ajustes de una prueba de exp_capas2.py y los deja en la rama antes de que empiece su medición. Si la piloto está incompleta,
# no fija nada y la medición no puede empezar (no hay ajustes).
cd "$(dirname "$0")/.." || exit 1
python3 experiments/exp_capas2.py fijar "$1" && git add results/capas && git commit -qm "Capas, $1: ajustes elegidos en las semillas piloto, antes de medir"
git push -q origin agent/capas

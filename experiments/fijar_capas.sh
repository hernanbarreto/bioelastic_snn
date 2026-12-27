#!/bin/bash
# Fija las tasas de las piloto y las deja en la rama antes de que empiece la medición.
cd "$(dirname "$0")/.." || exit 1
python3 experiments/exp_capas.py fijar && git add results/capas && git commit -qm "Capas: tasas elegidas en las semillas piloto, antes de medir"
git push -q origin agent/capas

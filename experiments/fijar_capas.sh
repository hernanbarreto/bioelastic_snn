#!/bin/bash
# Completa lo que falte de las piloto (lo demás sale de la caché), fija las tasas y las deja en la rama antes de que empiece la medición.
cd "$(dirname "$0")/.." || exit 1
python3 experiments/exp_capas.py direccion > results/capas/direccion.txt
python3 experiments/exp_capas.py piloto && python3 experiments/exp_capas.py fijar && git add results/capas && git commit -qm "Capas: tasas elegidas en las semillas piloto, antes de medir"
git push -q origin agent/capas

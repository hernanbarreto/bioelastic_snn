#!/bin/bash
# Completa lo que falte de las piloto (lo demás sale de la caché). NO fija las tasas: la medición formal se amplía antes de empezar y corre
# con el motor en Rust, así que sin tasas.json la medición se niega. Para fijar: python3 experiments/exp_capas.py fijar.
cd "$(dirname "$0")/.." || exit 1
python3 experiments/exp_capas.py direccion > results/capas/direccion.txt
python3 experiments/exp_capas.py piloto
git add results/capas && git commit -qm "Capas: piloto completa"
git push -q origin agent/capas

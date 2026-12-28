#!/bin/bash
# El marco con ejes (ejes_criterios.json) y soltar sobre la 0.4.0 (soltar04_criterios.json). Un proceso; retoma de la caché.
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1
cd "$(dirname "$0")/.." || exit 1
exec 7> /tmp/cola_transferencia.lock; flock 7        # un proceso por vez con cola_entera.sh del árbol entera
sube() { git add results/transferencia && git commit -qm "$1" && git push -q; }
nice python3 experiments/exp_ejes.py una primera && sube "Marco con ejes: primera tanda en una dimensión"
nice python3 experiments/exp_soltar04.py desafios primera && sube "Soltar sobre la 0.4.0: desafíos"
nice python3 experiments/exp_soltar04.py traer /home/claude/wt/capas-v04/results/capas/version04
nice python3 experiments/exp_soltar04.py medir pong carro atrapar acrobot montana && sube "Soltar sobre la 0.4.0: juegos"
nice python3 experiments/exp_soltar04.py medir w4 && sube "Soltar sobre la 0.4.0: W4"
nice python3 experiments/exp_ejes.py una ampliacion 030_ejes,030_ajeno,030_sorteado,040_ejes,040_ajeno,040_sorteado,040_nada && sube "Marco con ejes: ampliación en una dimensión"
nice python3 experiments/exp_ejes.py dos primera && sube "Marco con ejes: primera tanda en dos dimensiones"
echo LISTO sin breakout

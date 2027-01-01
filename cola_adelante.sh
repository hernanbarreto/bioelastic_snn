#!/bin/bash
# Confirmación de mirar adelante (experiments/adelante_criterios.json), copia quieta en 2120e1f9. Retoma. J1 entero y su lectura; después Atrapar y CartPole.
cd /home/claude/wt/adelantefija || exit 1
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p results/pacman
for a in $(seq 545000 10 545090); do
  for r in candidato adelante; do python3 experiments/exp_pacman.py correr $r $a $((a+10)) || exit 1; done
done
[ -f results/pacman/j1/informe_adelante.json ] || python3 experiments/exp_pacman.py leer adelante candidato > results/pacman/lectura_j1.txt 2>&1
python3 experiments/diag_adelante_dano.py correr atrapar 546000 546200 8:30 > results/pacman/lectura_atrapar.txt 2>&1 || exit 1
python3 experiments/diag_adelante_dano.py correr carro 546200 546400 8:30 > results/pacman/lectura_carro.txt 2>&1 || exit 1
echo LISTA

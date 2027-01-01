#!/bin/bash
# La cuna, segunda forma (cuna2_criterios.json). Por turno.sh, desde una copia congelada con el candidato ya fijo; retoma.
cd "$(dirname "$0")/.." || exit 1
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for m in acrobot atrapar_viento atrapar w4 carro familia_espejo pong familia secuencia familia_muda montana buscar; do
  python3 experiments/exp_cuna.py correr $m || exit 1
  python3 experiments/exp_cuna.py leer $m
done
echo FIN

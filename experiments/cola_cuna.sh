#!/bin/bash
# La cuna sobre el candidato (cuna_criterios.json). Por turno.sh 15, desde una copia congelada; retoma. Lee cada mundo solo cuando está completo.
cd "$(dirname "$0")/.." || exit 1
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for m in w4 acrobot atrapar_viento atrapar carro familia_espejo pong familia secuencia familia_muda montana buscar; do
  python3 experiments/exp_cuna.py correr $m || exit 1
  python3 experiments/exp_cuna.py leer $m
done
echo FIN

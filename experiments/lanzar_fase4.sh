#!/bin/bash
# Fase 4 larga. NO lanzar sin coordinar el CPU con el coordinador.
# Un proceso por tramo de ~9 min de CPU (caché reanudable); se relanza hasta que fase4 devuelve 0.
# Uso: nohup experiments/lanzar_fase4.sh 0,1,2 > results/mundo/fase4.log 2>&1 &
cd "$(dirname "$0")/.."
SEM=${1:-0,1,2}
while true; do
  nice -n 19 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python3 experiments/exp_mundo.py fase4 --semillas "$SEM"
  [ $? -eq 0 ] && break
done
echo FIN

#!/bin/bash
# Fase 4 larga: ocupa un CPU durante horas; no correr en paralelo con otras corridas pesadas (la máquina tiene 2 CPU).
# Un proceso por tramo de ~9 min de CPU (caché reanudable); se relanza hasta que fase4 devuelve 0.
# Uso: nohup experiments/lanzar_fase4.sh 0,1,2 [nichos] [epocas] [prefijo] > results/mundo/fase4.log 2>&1 &
# Opción reducida: experiments/lanzar_fase4.sh 0 1 100 f4r
cd "$(dirname "$0")/.."
SEM=${1:-0,1,2}
NICHOS=${2:-2}
EPOCAS=${3:-200}
PREF=${4:-f4}
while true; do
  nice -n 19 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python3 experiments/exp_mundo.py fase4 --semillas "$SEM" --nichos "$NICHOS" --epocas "$EPOCAS" --prefijo4 "$PREF"
  [ $? -eq 0 ] && break
done
echo FIN

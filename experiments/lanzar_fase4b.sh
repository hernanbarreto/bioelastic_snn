#!/bin/bash
# Fase 4b preinscrita (criterios_fase4b.json). ~26 h de CPU: lanzar sólo con acuerdo del coordinador.
# Tramos de ~9 min de CPU con caché reanudable; se relanza hasta terminar.
# Uso: nohup experiments/lanzar_fase4b.sh > results/mundo/fase4b.log 2>&1 &
cd "$(dirname "$0")/.."
while true; do
  nice -n 19 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 experiments/exp_mundo.py fase4b
  [ $? -eq 0 ] && break
done
nice -n 19 python3 experiments/exp_mundo.py veredicto_fase4b
echo FIN

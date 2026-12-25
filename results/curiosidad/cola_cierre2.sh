#!/bin/bash
# Segundo cierre: diagnóstico de CartPole en semillas piloto, después del examen
cd /home/claude/wt/curiosidad
export OMP_NUM_THREADS=1
until grep -q "CIERRE TERMINADO" results/curiosidad/cierre.log; do sleep 20; done
nice -n 10 python3 experiments/diag_curiosidad.py correr carro default,cu,cu_barajada,cu_tarde 150-169
echo CIERRE2 TERMINADO

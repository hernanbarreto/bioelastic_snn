#!/bin/bash
# diagnóstico descriptivo de H1 en semillas piloto (README 6.25); corre entre los bancos y el examen
cd /home/claude/wt/velocidad
export OMP_NUM_THREADS=1
for m in bifurca vida w4 resumen; do nice -n 10 python3 experiments/diag_velocidad.py $m; done
echo FIN

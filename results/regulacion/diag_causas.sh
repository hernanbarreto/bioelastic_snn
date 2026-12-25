#!/bin/bash
cd /home/claude/wt/regulacion
export OMP_NUM_THREADS=1
while pgrep -f "regulacion/medir_resto.sh" > /dev/null; do sleep 10; done
nice -n 10 python3 experiments/diag_regulacion.py causa_a 100-107
nice -n 10 python3 experiments/diag_regulacion.py causa_b 100-107
echo FIN_DIAG

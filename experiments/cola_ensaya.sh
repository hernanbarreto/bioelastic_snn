#!/bin/bash
# El diseño de ensaya_criterios.json. Retoma desde la caché.
cd "$(dirname "$0")/.." || exit 1
nice -n 8 python3 experiments/diag_trabadas.py acrobot ensaya 200 > /tmp/v06/ens_a.txt 2>&1
nice -n 8 python3 experiments/diag_largo.py dano carro,secuencia hr,hr_ensaya 40 > /tmp/v06/ens_j.txt 2>&1
nice -n 8 python3 experiments/diag_trabadas.py w4 ensaya 600 > /tmp/v06/ens_w.txt 2>&1

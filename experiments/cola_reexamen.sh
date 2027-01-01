#!/bin/bash
# Volver a examinar lo publicado (reexamen_criterios.json). Retoma. Por el carril B.
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python experiments/exp_reexamen.py correr "$(python -c "import json; print(','.join(json.load(open('experiments/reexamen_criterios.json'))['mundos']))")" && echo TERMINO

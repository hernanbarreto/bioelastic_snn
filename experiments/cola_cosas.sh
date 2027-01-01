#!/bin/bash
# Duda y grupo sobre la 0.8.0 (cosas_criterios.json), en el orden de los criterios. Retoma.
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python experiments/exp_cosas.py correr "$(python -c "import json; print(','.join(json.load(open('experiments/cosas_criterios.json'))['orden']))")" && echo TERMINO

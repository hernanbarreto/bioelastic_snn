#!/bin/bash
# La conjunta no pasó W4 (conjunta08_criterios.json). Cuál es: la conjunta sin una pieza, en las mismas 3 000 semillas; exploración, no confirmación. Retoma.
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for b in sin_pobre sin_cuna sin_curiosa; do BRAZOS=$b python experiments/exp_piezas.py experiments/conjunta08_criterios.json correr w4 && echo CERRO $b; done
echo TERMINO

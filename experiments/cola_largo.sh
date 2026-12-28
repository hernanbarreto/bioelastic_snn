#!/bin/bash
# Vidas de diseño del camino largo (diag_largo.py). Retoma desde la caché.
cd "$(dirname "$0")/.." || exit 1
nice -n 15 python3 experiments/diag_largo.py dano quietud_carro,pong,atrapar,familia_muda,familia todo,varia3,prisa_varia3,sin_azar 30
nice -n 15 python3 experiments/diag_largo.py montana todo,varia3,prisa_varia3 40

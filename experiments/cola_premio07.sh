#!/bin/bash
# premio07_criterios.json: 60 parejas de Breakout. Retoma por archivo. Se lanza con control/turno.sh 40 premio07
cd "$(dirname "$0")/.." || exit 1
exec python3 experiments/diag_breakout07.py correr "base;premio" 435000 435060

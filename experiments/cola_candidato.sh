#!/bin/bash
# Confirmación del candidato contra la 0.7.0 (candidato_criterios.json). W4 primero. Retoma; guarda cada tanto.
# Uso: setsid nohup bash experiments/cola_candidato.sh >> results/candidato/cola.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
guardar() { git add results/candidato; git commit -qm "Candidato: vidas de la confirmación" -- results/candidato && git push -q origin HEAD:refs/heads/agent/cand; }
( while sleep 1800; do guardar; done ) & g=$!
trap 'kill $g; guardar' EXIT
O=$(python3 -c "import json;print(','.join(json.load(open('experiments/candidato_criterios.json'))['orden']))")
nice -n 1 python experiments/exp_candidato.py correr "${1:-$O}"
echo "TERMINO"

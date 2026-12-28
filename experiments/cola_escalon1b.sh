#!/bin/bash
# Escalón 1, los otros 13 mundos en dos procesos (conjunta_criterios.json, escalon_1.si_pasa). Retoma desde la caché.
# Uso: cd <worktree>; setsid nohup bash experiments/cola_escalon1b.sh >> results/conjunta/cola_escalon1b.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1
export OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 BIOELASTIC_NUCLEO=1
guardar() { git add results/conjunta; git commit -qm "Conjunta: caché de las mediciones" -- results/conjunta && git push -q origin HEAD:refs/heads/agent/w4-riesgo; }
( while sleep 900; do guardar; done ) & g=$!
trap 'kill $g; guardar' EXIT
nice -n 5 python3 experiments/exp_conjunta.py escalon1 secuencia,pong,familia_muda,familia,familia_espejo,calle & a=$!
nice -n 5 python3 experiments/exp_conjunta.py escalon1 carro,montana,acrobot,montana_lenta,atrapar,quietud_carro,quietud & b=$!
wait $a $b
python3 experiments/exp_conjunta.py leer escalon1 secuencia,carro,montana,pong,montana_lenta,familia_muda,acrobot,atrapar,familia,familia_espejo,calle,quietud_carro,quietud

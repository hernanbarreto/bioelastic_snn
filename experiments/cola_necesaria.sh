#!/bin/bash
# Piloto de la auditoría del default (README 6.38). Cede el lugar a desafíos, reconocer y convivencia, que deciden si el sueño sigue.
# Uso: cd <worktree>; setsid nohup bash experiments/cola_necesaria.sh >> results/necesaria/cola.log 2>&1 < /dev/null &
while pgrep -f 'cola_(desafios|reconocer|convivencia).sh' > /dev/null; do sleep 120; done
( while sleep 300; do git add results/necesaria 2>/dev/null; git commit -qm "Necesaria: caché de las mediciones" -- results/necesaria && git push -q origin HEAD:agent/necesaria; done ) & g=$!
bash experiments/esperar_turno.sh python3 experiments/exp_necesaria.py piloto --tandas 1,2,3 && python3 experiments/exp_necesaria.py informe --mirada piloto
kill $g; git add results/necesaria; git commit -qm "Necesaria: piloto completa" -- results/necesaria; git push -q origin HEAD:agent/necesaria

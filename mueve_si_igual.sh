#!/bin/bash
# Lanza la confirmación de «mueve» (a5b7) en el carril B, orden 10, recién cuando la base dio las vidas publicadas de la 0.8.0.
L=/home/claude/revisa/igual08.log
until grep -q "FIN a5b7_igual08" /home/claude/control/pilotos.log; do sleep 30; done
P=$(sed '/^---/,$d' $L)
if [ "$(echo "$P" | grep -c ' igual$')" -lt 8 ] || echo "$P" | grep -q "DISTINTA"; then echo "NO SE LANZA: la base no da las vidas de la 0.8.0"; echo "$P"; exit 1; fi
touch /home/claude/revisa/igual08.ok
pgrep -f "experiments/cola_mueve.sh" >/dev/null && exit 0
cd /home/claude/wt/muevefija && exec /home/claude/control/turno.sh 10 mueve bash experiments/cola_mueve.sh >> results/piezas/cola_mueve.log 2>&1 < /dev/null

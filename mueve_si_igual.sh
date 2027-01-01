#!/bin/bash
# Lanza la confirmación de «mueve» (a5b7) en el carril B, orden 10, recién cuando la base dio las vidas publicadas de la 0.8.0.
# Comprobado 2027-01-01 con agent/mueve08 cdbf8800: 12 mundos, una vida por mundo, las doce iguales a results/version08 (igual08.py). Antes diferían los exámenes, porque faltaba
# el examen con que se publicó la 0.8.0. Sin ese archivo no se lanza.
[ -f /home/claude/revisa/igual08.ok ] || { echo "NO SE LANZA: falta la comprobación"; exit 1; }
pgrep -f "experiments/cola_mueve.sh" >/dev/null && exit 0
cd /home/claude/wt/muevefija && exec /home/claude/control/turno.sh 10 mueve bash experiments/cola_mueve.sh >> results/piezas/cola_mueve.log 2>&1 < /dev/null

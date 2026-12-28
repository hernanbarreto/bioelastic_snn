#!/bin/bash
# El azar que baja. Retoma de la caché; espera a que cierre la confirmación del horizonte y el repaso.
cd "$(dirname "$0")/.." || exit 1
export CAMINO=azar
exec 9> /tmp/cola_azar.lock; flock -n 9 || exit 0
while pgrep -f cola_camino.sh > /dev/null; do sleep 60; done
sube() { git add results/azar && git commit -qm "Azar: caché de las mediciones"; git push -q origin agent/caida; }
for m in carro calle w4 pong secuencia atrapar montana acrobot; do nice python3 experiments/camino.py medir $m; sube; done
nice python3 experiments/camino.py veredicto > results/azar/veredicto.txt; sube

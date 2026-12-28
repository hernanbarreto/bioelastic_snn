#!/bin/bash
# El horizonte aprendido y el repaso del camino. Retoma de la caché.
cd "$(dirname "$0")/.." || exit 1
exec 9> /tmp/cola_camino.lock; flock -n 9 || exit 0
sube() { git add results/camino && git commit -qm "Camino: caché de las mediciones"; git push -q origin agent/buen-camino; }
for m in montana montana4 atrapar secuencia acrobot acrobot_partes w4 carro calle pong pong_fija; do nice python3 experiments/camino.py medir $m; sube; done
nice python3 experiments/camino.py veredicto > results/camino/veredicto.txt; sube

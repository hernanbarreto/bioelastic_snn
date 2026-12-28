#!/bin/bash
# La W4 de la candidata con los spikes enteros, y un lote del default para comprobar que no cambia. Retoma de la caché.
cd "$(dirname "$0")/.." || exit 1
exec 9> /tmp/cola_w4_camino.lock; flock -n 9 || exit 0
sube() { git add results/camino && git commit -qm "$1"; git push -q origin agent/camino-w4; }
[ -f results/camino/comprobacion_w4/w4/default_71000_71049.json ] || nice -n 19 python3 -c "
import sys; sys.path[:0]=['experiments','.']
import camino as c
c.BRAZOS.update(c.criterios()['brazos']); c.lote('w4','default',list(range(71000,71050)),'comprobacion_w4')"
cmp results/camino/comprobacion_w4/w4/default_71000_71049.json results/camino/med/w4/default_71000_71049.json && echo "default identico" || echo "DEFAULT DISTINTO: rehacer todos"
sube "Camino, W4: comprobación del default"
nice -n 19 python3 experiments/camino.py medir w4; sube "Camino, W4 rehecha con spikes enteros"
echo listo

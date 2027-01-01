#!/bin/bash
# a7bef: los 15 videos de la 0.8.0, de a uno, nice 12. Cada uno se graba cuando su mundo tiene todas las vidas de la confirmación. Retoma: lo grabado no se repite.
cd /home/claude/wt/videos08 || exit 1
export MEDIDAS=/home/claude/wt/cand/results/candidato
hecho() { [ -f results/galeria/.hecho_$1 ]; }
guarda() { nice -n 12 python3 experiments/videos_leyendas.py > /tmp/camino/v/leyendas.txt 2>&1; git add results/galeria results/version08/videos/*.mp4 results/version08/videos/cuentas.json && git commit -qm "Videos de la 0.8.0: $1" && git push -q; }
while :; do
  falta=0
  for v in w4 vuelta cartpole familias espejo retencion acrobot mountaincar atrapar buscar esquivar pong elegir reglas breakout; do
    hecho $v && continue
    falta=1
    nice -n 12 python3 experiments/videos_vigente.py $v > /tmp/camino/v/video_$v.log 2>&1 && touch results/galeria/.hecho_$v && echo "$(date -u +%H:%M) $v" && tail -n 1 /tmp/camino/v/video_$v.log && guarda $v
  done
  [ $falta = 0 ] && break
  sleep 240
done
echo TERMINO

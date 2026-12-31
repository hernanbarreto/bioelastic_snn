#!/bin/bash
# a2c68: para cola_examen_sabe.sh al completar la secuencia, y relanza la conjunta con el orden de la enmienda 2 al completar W4. Solo toca esos procesos.
E=/home/claude/wt/memoria07b/results/examen_sabe/secuencia; W=/home/claude/wt/cuerpo3; X=
while :; do
  if [ -z "$X" ] && [ $(ls $E/base $E/EL $E/QELD | grep -c json) -ge 600 ]; then pkill -f "exp_examen_sabe.py correr"; pkill -f "cola_examen_sabe.sh"; X=1; echo "$(date -u +%H:%M) secuencia completa: examen solo, detenido"; fi
  if [ $(ls $W/results/examen_mapa/w4/cu_QMSAVC | grep -c json) -ge 3000 ]; then
    pkill -f "exp_examen_mapa.py correr"; pkill -f "cola_examen_mapa.sh"; sleep 5
    ( cd $W && setsid nohup bash experiments/cola_examen_mapa.sh >> results/examen_mapa/cola.log 2>&1 < /dev/null & ); echo "$(date -u +%H:%M) W4 completo: relanzada"; Y=1
  fi
  [ -n "$X" ] && [ -n "$Y" ] && exit
  [ -n "$Y" ] && while [ -z "$X" ]; do sleep 20; [ $(ls $E/base $E/EL $E/QELD | grep -c json) -ge 600 ] && { pkill -f "exp_examen_sabe.py correr"; pkill -f "cola_examen_sabe.sh"; X=1; }; done
  sleep 20
done

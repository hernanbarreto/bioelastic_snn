#!/bin/bash
# Carril B: una sola medición larga a la vez. El carril A es de la versión que sigue (cola_examen_mapa.sh) y no pasa por acá.
# Uso: setsid nohup /home/claude/control/turno.sh ORDEN NOMBRE comando... >> registro.log 2>&1 < /dev/null &
# ORDEN: número chico pasa antes. Espera su turno; un reinicio libera el carril solo.
O=$(printf %03d "$1"); N=$2; shift 2; D=/home/claude/control/turnos; mkdir -p $D; F=$D/$O-$N-$$
echo $$ > $F; trap 'rm -f $F' EXIT
exec 9>$D/.carril
while :; do
  for f in $D/[0-9]*; do kill -0 "$(cat $f 2>/dev/null)" 2>/dev/null || rm -f $f; done
  if [ "$(ls $D | head -1)" = "$(basename $F)" ] && flock -n 9; then break; fi
  sleep 20
done
echo "$(date -u +%H:%M) TURNO $N"; "$@"; r=$?; echo "$(date -u +%H:%M) FIN $N ($r)"; exit $r

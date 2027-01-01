#!/bin/bash
# Si tu turno no está en turnos_c, mirá turnos_c/.espera: adelantar_c.sh deja pasar a otro y después devuelve todos. NO relances.
# Carril C: un piloto por vez en toda la máquina, a buena velocidad y por orden de llegada. Uso: piloto.sh NOMBRE comando...   (tandas de 10 a 15 minutos; corta a los 20)
N=$1; shift; D=/home/claude/control/turnos_c; mkdir -p $D; F=$D/$(date +%s%N)-$$; mkdir -p $D/.espera; echo $$ > $D/.espera/t$$ && mv $D/.espera/t$$ $F; trap 'rm -f $F' EXIT
exec 7>/tmp/piloto.lock
echo "$(date -u +%H:%M) ESPERA $N" >> /home/claude/control/pilotos.log
while :; do
  for f in $D/*; do kill -0 "$(cat $f 2>/dev/null)" 2>/dev/null || rm -f $f; done
  [ "$(ls $D | head -1)" = "$(basename $F)" ] && flock -n 7 && break
  sleep 3
done
echo 2 > /proc/$$/autogroup 2>/dev/null
echo "$(date -u +%H:%M) CORRE $N" >> /home/claude/control/pilotos.log
timeout 1200 "$@"; r=$?
echo "$(date -u +%H:%M) FIN $N ($r)" >> /home/claude/control/pilotos.log
exit $r

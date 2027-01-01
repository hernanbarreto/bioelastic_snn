#!/bin/bash
# Carril C: un piloto por vez en toda la máquina, a buena velocidad. Uso: piloto.sh NOMBRE comando...   (menos de 15 minutos de reloj)
N=$1; shift
exec 7>/tmp/piloto.lock
echo "$(date -u +%H:%M) ESPERA $N" >> /home/claude/control/pilotos.log
flock 7
echo 2 > /proc/$$/autogroup 2>/dev/null
echo "$(date -u +%H:%M) CORRE $N" >> /home/claude/control/pilotos.log
timeout 1200 "$@"; r=$?
echo "$(date -u +%H:%M) FIN $N ($r)" >> /home/claude/control/pilotos.log
exit $r

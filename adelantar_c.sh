#!/bin/bash
# Carril C: deja pasar primero a los pilotos cuyo nombre contiene $1. Esconde los otros turnos y los devuelve cuando terminan. Uso: setsid nohup adelantar_c.sh pongE &
D=/home/claude/control/turnos_c; mkdir -p $D/.espera
es() { tr '\0' ' ' < /proc/$(cat $1 2>/dev/null)/cmdline 2>/dev/null | grep -q "piloto.sh [^ ]*$2"; }
quedan() { for f in $D/[0-9]*; do [ -f $f ] && es $f "$1" && return 0; done; return 1; }
while quedan "$1"; do for f in $D/[0-9]*; do [ -f $f ] && ! es $f "$1" && mv $f $D/.espera/; done; sleep 10; done
mv $D/.espera/[0-9]* $D/ 2>/dev/null; echo "$(date -u +%H:%M) ADELANTADO $1 listo" >> /home/claude/control/pilotos.log

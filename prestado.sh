#!/bin/bash
# Igual que turno.sh pero sin esperar: para usar el carril A mientras está libre. Cede ante la versión que sigue (prioridad de sesión 6).
shift; N=$1; shift; echo 6 > /proc/$$/autogroup 2>/dev/null; echo "$(date -u +%H:%M) PRESTADO $N" >> /home/claude/control/turnos.log; "$@"

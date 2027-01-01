#!/bin/bash
# Borra los árboles viejos (ramas ya en GitHub, lo suelto ya guardado). Lento a propósito: no compite con las mediciones.
for w in verde caidas camino_sabe ejes memoria07 deuda corte espejo07 desvio vara onda publica memoria esc2 espejo practica w4 turnos2 camino07 transferencia; do nice -n 15 ionice -c3 rm -rf /home/claude/wt/$w; done
git -C /home/claude/bioelastic_snn worktree prune; echo "$(date -u) limpio" >> /tmp/limpiar.log

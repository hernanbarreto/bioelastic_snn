#!/bin/bash
# Estado de las líneas activas: máquina, procesos y último avance de cada rama.
date -u; uptime
ps aux | grep -E "experiments/|cola_" | grep -v grep | awk '{print $2,$3,$10,substr($0,index($0,$11),150)}'
for w in /home/claude/wt/*/; do [ -e "$w/.git" ] || continue
 echo "== $(basename $w) | sueltos $(git -C $w status --short | wc -l)"; git -C $w log --since="62 minutes ago" --format='%h %cr %s' | cut -c1-260 | head -8; done

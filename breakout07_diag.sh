#!/bin/bash
# Diagnósticos de Breakout sobre la 0.7.0 (a7bef): de a uno, nice 12. Retoma por archivo. ¿Hasta dónde mirar, y sirve comparar los tres actos?
cd /home/claude/wt/breakout07 || exit 1
D="nice -n 12 python3 experiments/diag_breakout07.py correr"
Q="ocultas enseñadas quietas, sin marco"
for s in 430000 430004 430008 430012; do
  $D "$Q;$Q, mira 10;$Q, compara;$Q, compara y suma;$Q, mira 10, compara;$Q, mira 10, compara y suma;$Q, mira 5;$Q, mira 33;$Q, elige x10;$Q, mira 10, elige x10;$Q, mira 10, elige x3" $s $((s+1))
done

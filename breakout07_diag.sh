#!/bin/bash
# Diagnósticos de Breakout sobre la 0.7.0 (a7bef): de a uno, nice 12. Retoma por archivo. El crítico con una capa propia, y comparar los tres actos cuando ya aprendió
cd /home/claude/wt/breakout07 || exit 1
D="nice -n 12 python3 experiments/diag_breakout07.py correr"
Q="ocultas enseñadas quietas, sin marco"
for s in 430000 430004 430008 430012; do
  $D "$Q, capa propia 64 0.1 0.5, compara desde 100 mil;$Q, capa propia 64 0.1 0.5, compara y suma desde 100 mil;$Q, compara y suma desde 100 mil;$Q, capa propia 64 0.1 0.5, compara y suma;$Q, capa propia 64 0.1 0.5;$Q;$Q, el crítico ve si llega, compara" $s $((s+1))
done

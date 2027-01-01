#!/bin/bash
# Diagnósticos de Breakout sobre la 0.7.0 (a7bef): de a uno, nice 12. Retoma por archivo. ¿Alcanza con que el crítico vea si llega a la pelota?
cd /home/claude/wt/breakout07 || exit 1
D="nice -n 12 python3 experiments/diag_breakout07.py correr"
Q="ocultas enseñadas quietas, sin marco"
for s in 430000 430004 430008 430012; do
  $D "$Q;$Q, el crítico ve si llega;$Q, el crítico ve si llega, elige x10;$Q, el crítico ve si llega, compara;$Q, el crítico ve si llega, compara y suma;$Q, elige x10" $s $((s+1))
done
nice -n 12 python3 experiments/diag_critico07.py "$Q, el crítico ve si llega" 430000,430004
for s in 430008 430012; do $D "$Q, mira 10;$Q, compara;$Q, compara y suma" $s $((s+1)); done

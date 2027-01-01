#!/bin/bash
# Diagnósticos de Breakout sobre la 0.7.0 (a7bef): de a uno, nice 12. Retoma por archivo. Comparar los tres actos con un crítico aparte que repasa
cd /home/claude/wt/breakout07 || exit 1
while pgrep -f /tmp/camino/v/ap.sh >/dev/null; do sleep 5; done
D="nice -n 12 python3 experiments/diag_breakout07.py correr"
Q="ocultas enseñadas quietas, sin marco"
for s in 430000 430004 430008 430012; do
  $D "$Q, aparte mira 10 repasa 1, compara y suma;$Q, aparte mira 10 repasa 1, compara;$Q, aparte mira 10 repasa 8, compara y suma;$Q;$Q, el crítico ve si llega, compara y suma" $s $((s+1))
done

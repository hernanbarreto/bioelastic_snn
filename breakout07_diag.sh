#!/bin/bash
# Diagnósticos de Breakout sobre la 0.7.0 (a7bef): de a uno, nice 12. Retoma por archivo. Comparar los tres actos solo donde la diferencia supera la duda
cd /home/claude/wt/breakout07 || exit 1
D="nice -n 12 python3 experiments/diag_breakout07.py correr"
Q="ocultas enseñadas quietas, sin marco"
A="$Q, aparte mira 10 repasa 1"
for s in 430000 430004 430008 430012; do
  $D "$A, compara y suma si difieren 0.3;$A, compara si difieren 0.3;$A, compara y suma si difieren más que su duda;$A, compara si difieren más que su duda;$A, compara y suma si difieren dos dudas;$Q;$A, compara y suma;$Q, el crítico ve si llega, compara y suma" $s $((s+1))
done

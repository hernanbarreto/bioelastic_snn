#!/bin/bash
# Diagnósticos de Breakout sobre la 0.7.0 (a7bef): de a uno, nice 12. Retoma por archivo. Desde cero y con las ocultas enseñadas: el paso de la elección y hasta dónde llega el mérito
cd /home/claude/wt/breakout07 || exit 1
D="nice -n 12 python3 experiments/diag_breakout07.py correr"
Q="ocultas enseñadas quietas"
for s in 430000 430001 430002 430003; do
  $D "premio;base;premio, elige x10;premio, elige x10, lam 0.95;premio, lam 0.95;premio, elige x3;base, elige x10;base, elige x10, lam 0.95" $s $((s+1))
done
for s in 430008 430012; do
  $D "$Q;$Q, elige x3;$Q, elige x10;$Q, elige x3, lam 0.95;$Q, elige x3, lam 0.6;$Q, sin marco;$Q, sin rastro;$Q, plano" $s $((s+1))
done

#!/bin/bash
# Diagnósticos de Breakout sobre la 0.7.0 (a7bef): de a uno, nice 12. Retoma por archivo. ¿Falla la señal o la regla que aprende a elegir?
cd /home/claude/wt/breakout07 || exit 1
D="nice -n 12 python3 experiments/diag_breakout07.py correr"
Q="ocultas enseñadas quietas"
for s in 430000 430004 430008 430012; do
  $D "$Q;$Q, acierto como error, lam 0;$Q, acierto como premio;$Q, acierto como error" $s $((s+1))
done
for s in 430000 430001 430002 430003; do
  $D "base;premio;base, acierto como error, lam 0;premio, acierto como error, lam 0;base, acierto como premio;premio, acierto como premio" $s $((s+1))
done

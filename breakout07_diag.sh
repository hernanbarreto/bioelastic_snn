#!/bin/bash
# Diagnósticos de Breakout sobre la 0.7.0 (a7bef): de a uno, nice 12. Retoma por archivo.
cd /home/claude/wt/breakout07 || exit 1
D="nice -n 12 python3 experiments/diag_breakout07.py correr"
Q="ocultas enseñadas quietas"
# la red enseñada 430000 con varias vidas: las semillas que dan resto 0 al dividir por 4
for s in 430000 430004 430008 430012; do
  $D "$Q;premio, ocultas enseñadas;$Q, sin marco;$Q, sin averiguar;$Q, sin explorar;$Q, sin soltar;$Q, sin rastro;$Q, elige x3;$Q, elige x0.3;$Q, valora x3" $s $((s+1))
done
$D "premio;premio, 64-64, mismo precio;premio, 128-128, mismo precio;premio, 64-64-64, mismo precio;base" 430000 430006
nice -n 12 python3 experiments/diag_tamano07.py correr 431000 431006

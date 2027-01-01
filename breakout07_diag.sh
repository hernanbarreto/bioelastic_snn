cd /home/claude/wt/breakout07
D="nice -n 12 python3 experiments/diag_breakout07.py correr"
$D "ocultas enseñadas quietas;ocultas enseñadas, solo premio;premio, ocultas enseñadas" 430000 430004
Q="ocultas enseñadas quietas"
$D "$Q, sin marco;$Q, sin averiguar;$Q, sin explorar;$Q, sin soltar;$Q, sin rastro;$Q, elige x3;$Q, elige x0.3;$Q, valora x3" 430000 430004
$D "premio;premio, solo premio;premio, 64-64, mismo precio;premio, 128-128, mismo precio;premio, 64-64-64, mismo precio;base;base, no anticipa" 430000 430006
nice -n 12 python3 experiments/diag_tamano07.py correr 431000 431006

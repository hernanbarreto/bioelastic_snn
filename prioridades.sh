#!/bin/bash
# El kernel reparte por sesión (autogroup) y no mira el nice de cada proceso: con 11 sesiones, la 0.7.0 recibía lo mismo que lo secundario.
# Pone en la sesión la prioridad que corresponde. Correr en cada control y al lanzar una cola; no para nada.
pon() { for p in $(pgrep -f "$1"); do [ -w /proc/$p/autogroup ] && echo "$2" > /proc/$p/autogroup 2>/dev/null; done; }
for p in $(pgrep -f "python3? (experiments|/tmp|-m pytest)"); do n=$(ps -o ni= -p "$p" | tr -d ' '); [ "${n:-0}" -gt 0 ] && echo "$n" > /proc/$p/autogroup 2>/dev/null; done
pon "experiments/bancos060.py" 15
pon "experiments/diag_credito.py" 12
pon "experiments/diag_breakout07.py ensenar|;premio,|;nace" 12
pon "experiments/exp_deuda.py" 10
pon "experiments/exp_rival.py" 12
pon "experiments/exp_marca.py" 10
pon "experiments/diag_cuerpo.py" 5
pon "experiments/exp_examen_sabe.py" 2
pon "experiments/exp_candidato.py" 0          # carril A: el candidato
pon "experiments/exp_examen_mapa.py" 0        # la versión que sigue, primero
pon "experiments/diag_invertido.py|invp/ctl.sh" 12
pon "experiments/exp_version07.py" 5
pon "experiments/exp_tamano.py" 9          # cede ante el carril C (piloto.sh): no es urgente
pon "experiments/exp_central.py" 6
pon "experiments/videos_(vigente|leyendas).py|videos08.sh" 0        # hacen falta para publicar la 0.8.0
pon "experiments/exp_estable07.py" 0
pon "experiments/exp_bancos07.py|cola_bancos07.sh" 0
# carril C: todo lo que cuelga de piloto.sh va a 2
for q in $(pgrep -f "control/piloto.sh"); do for c in $(pgrep -g $(ps -o pgid= -p $q | tr -d " ")); do echo 2 > /proc/$c/autogroup 2>/dev/null; done; done
for p in $(pgrep -f "[p]ython3? (experiments|/tmp|-m pytest)"); do echo "$(cut -d' ' -f3 /proc/$p/autogroup) $(ps -o args= -p $p | cut -c1-90)"; done | sort -n

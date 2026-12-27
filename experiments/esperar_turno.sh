#!/bin/bash
# Corre un trabajo cuando hay menos de dos mediciones en la máquina (dos procesadores; la línea de desafíos tiene prioridad:
# mientras su cola tenga trabajo pendiente y no esté midiendo, se le deja el lugar).
# Uso: bash experiments/esperar_turno.sh python3 x.py ...
libre() { n=$(pgrep -fc '^(nice |env [A-Z_=a-z0-9]+ )?python3 experiments/'); d=$(pgrep -fc '^python3 experiments/.*desafios')
  c=$(pgrep -fc 'cola_desafios.sh'); [ "$n" -lt 2 ] && { [ "$c" -eq 0 ] || [ "$d" -ge 1 ]; }; }
until libre && sleep 20 && libre; do sleep 60; done
exec "$@"

#!/bin/bash
# Relanza las colas activas si no están corriendo. Todas retoman desde su caché.
pgrep -f cola_desafios.sh >/dev/null || ( cd /home/claude/wt/desafios && git add results && git commit -qm "Desafíos: caché de las mediciones" -- results; git push -q origin agent/desafios
  setsid nohup bash experiments/cola_desafios.sh >> results/desafios/cola.log 2>&1 < /dev/null & )
sleep 5
pgrep -f cola_progreso.sh >/dev/null || ( cd /home/claude/wt/progreso
  setsid nohup bash experiments/cola_progreso.sh "bash experiments/esperar_turno.sh env PIEZA=sil FORMA=sus python3 experiments/medir_silencio.py correr" "bash experiments/esperar_turno.sh env PIEZA=sil FORMA=sus python3 experiments/medir_silencio.py ampliar" >> results/progreso/cola_sustento.log 2>&1 < /dev/null & )
sleep 5
pgrep -f cola_reconocer.sh >/dev/null || ( cd /home/claude/wt/desafios
  setsid nohup bash experiments/cola_reconocer.sh >> results/desafios/cola_reconocer.log 2>&1 < /dev/null & )

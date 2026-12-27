#!/bin/bash
# Relanza las colas activas si no están corriendo. Todas retoman desde su caché.
export BIOELASTIC_NUCLEO=1   # vida de desafíos en Rust, verificada bit a bit
pgrep -f cola_desafios.sh >/dev/null || ( cd /home/claude/wt/desafios && git add results && git commit -qm "Desafíos: caché de las mediciones" -- results; git push -q origin agent/desafios
  setsid nohup bash experiments/cola_desafios.sh >> results/desafios/cola.log 2>&1 < /dev/null & )
sleep 5
pgrep -f cola_reconocer.sh >/dev/null || ( cd /home/claude/wt/desafios
  setsid nohup bash experiments/cola_reconocer.sh >> results/desafios/cola_reconocer.log 2>&1 < /dev/null & )

# capas: una cola, en Rust; W4 y los bancos (y lo que se agregue en ese archivo), retoma de la caché
pgrep -f cola_capas5.sh >/dev/null || ( cd /home/claude/wt/capas
  setsid nohup bash experiments/cola_capas5.sh >> results/capas/cola5.log 2>&1 < /dev/null & )
sleep 2
# exploración corregida: cede el lugar a capas; vuelve cuando capas termine
if ! pgrep -f cola_capas5.sh >/dev/null; then
pgrep -f cola_progreso.sh >/dev/null || ( cd /home/claude/wt/progreso
  setsid nohup bash experiments/cola_progreso.sh "bash experiments/esperar_turno.sh env PIEZA=sil FORMA=sus python3 experiments/medir_silencio.py correr" "bash experiments/esperar_turno.sh env PIEZA=sil FORMA=sus python3 experiments/medir_silencio.py ampliar" >> results/progreso/cola_sustento.log 2>&1 < /dev/null & )
fi
# auditoría de necesidad: se mide con el núcleo en Rust; no relanzar cola_necesaria.sh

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
sleep 5
pgrep -f cola_convivencia.sh >/dev/null || ( cd /home/claude/wt/convivencia; setsid nohup bash experiments/cola_convivencia.sh >> results/desafios/cola_convivencia.log 2>&1 < /dev/null & )
# transferencia, en Rust, detrás de convivencia
pgrep -f cola_transferencia.sh >/dev/null || ( cd /home/claude/wt/convivencia; setsid nohup bash experiments/cola_transferencia.sh >> results/desafios/cola_transferencia.log 2>&1 < /dev/null & )
# cola_practica.sh: postergada, no relanzar
# exploración corregida: la corre el agente de mediciones con el núcleo, no relanzar la versión en Python
# auditoría de necesidad: se mide con el núcleo en Rust; no relanzar cola_necesaria.sh

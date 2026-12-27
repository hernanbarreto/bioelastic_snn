#!/bin/bash
# Relanza las colas activas si no están corriendo. Todas retoman desde su caché.
pgrep -f cola_desafios.sh >/dev/null || ( cd /home/claude/wt/desafios && git add results && git commit -qm "Desafíos: caché de las mediciones" -- results; git push -q origin agent/desafios
  setsid nohup bash experiments/cola_desafios.sh >> results/desafios/cola.log 2>&1 < /dev/null & )
sleep 5
pgrep -f cola_reconocer.sh >/dev/null || ( cd /home/claude/wt/desafios
  setsid nohup bash experiments/cola_reconocer.sh >> results/desafios/cola_reconocer.log 2>&1 < /dev/null & )

# capas: tres colas en serie (comparten candado)
if ! pgrep -f cola_capas.sh >/dev/null; then cd /home/claude/wt/capas
  setsid nohup bash experiments/cola_capas.sh 'python3 experiments/exp_capas.py diag arbol' 'python3 experiments/exp_capas.py diag habla' 'python3 experiments/exp_capas.py diag cifras' 'python3 experiments/exp_capas.py piloto arbol' 'python3 experiments/exp_capas.py piloto habla' 'python3 experiments/exp_capas.py piloto cifras' 'python3 experiments/exp_capas.py fijar' >> results/capas/cola.log 2>&1 < /dev/null &
  sleep 2
  setsid nohup bash experiments/cola_capas.sh 'python3 experiments/exp_capas.py diag arbol abajo' 'python3 experiments/exp_capas.py diag cifras abajo' >> results/capas/cola2.log 2>&1 < /dev/null &
  sleep 2
  setsid nohup bash experiments/cola_capas.sh 'bash experiments/fijar_capas.sh' 'python3 experiments/exp_capas.py medir arbol 13000-13019' 'python3 experiments/exp_capas.py medir habla 13000-13019' 'python3 experiments/exp_capas.py medir cifras 13000-13019' 'python3 experiments/exp_capas.py veredicto' >> results/capas/cola3.log 2>&1 < /dev/null &
  sleep 2
fi
sleep 5
pgrep -f cola_convivencia.sh >/dev/null || ( cd /home/claude/wt/convivencia; setsid nohup bash experiments/cola_convivencia.sh >> results/desafios/cola_convivencia.log 2>&1 < /dev/null & )
pgrep -f cola_transferencia.sh >/dev/null || ( cd /home/claude/wt/convivencia; setsid nohup bash experiments/cola_transferencia.sh >> results/desafios/cola_transferencia.log 2>&1 < /dev/null & )
# cola_practica.sh: postergada, no relanzar
# exploración corregida: cede el lugar a capas; vuelve cuando capas termine
if ! pgrep -f cola_capas.sh >/dev/null; then
pgrep -f cola_progreso.sh >/dev/null || ( cd /home/claude/wt/progreso
  setsid nohup bash experiments/cola_progreso.sh "bash experiments/esperar_turno.sh env PIEZA=sil FORMA=sus python3 experiments/medir_silencio.py correr" "bash experiments/esperar_turno.sh env PIEZA=sil FORMA=sus python3 experiments/medir_silencio.py ampliar" >> results/progreso/cola_sustento.log 2>&1 < /dev/null & )
fi
# auditoría de necesidad: espera a desafíos, reconocer y convivencia
pgrep -f cola_necesaria.sh >/dev/null || ( cd /home/claude/wt/necesaria; mkdir -p results/necesaria
  setsid nohup bash experiments/cola_necesaria.sh >> results/necesaria/cola.log 2>&1 < /dev/null & )

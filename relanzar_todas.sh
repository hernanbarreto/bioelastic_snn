#!/bin/bash
# Relanza las colas activas si no están corriendo. Todas retoman desde su caché.
export BIOELASTIC_NUCLEO=1   # vida de desafíos en Rust, verificada bit a bit
export OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1   # el entorno en que el núcleo es fiel
# cola_desafios.sh (protección por consolidación, en Python, lenta) va última: lanzarla a mano cuando terminen las demás
sleep 5
pgrep -f cola_reconocer.sh >/dev/null || ( cd /home/claude/wt/desafios
  setsid nohup bash experiments/cola_reconocer.sh >> results/desafios/cola_reconocer.log 2>&1 < /dev/null & )

# capas: una cola, en Rust; W4 y los bancos (y lo que se agregue en ese archivo), retoma de la caché
pgrep -f cola_capas5.sh >/dev/null || ( cd /home/claude/wt/capas
  setsid nohup bash experiments/cola_capas5.sh >> results/capas/cola5.log 2>&1 < /dev/null & )
sleep 5
pgrep -f cola_convivencia.sh >/dev/null || ( cd /home/claude/wt/convivencia; setsid nohup bash experiments/cola_convivencia.sh >> results/desafios/cola_convivencia.log 2>&1 < /dev/null & )
# cola_practica.sh: postergada, no relanzar
# exploración corregida, en Rust; retoma de la caché y termina enseguida si ya está
pgrep -f 'cola_sustento.sh|medir_silencio.py' >/dev/null || ( cd /home/claude/wt/progreso
  setsid nohup bash experiments/cola_sustento.sh >> results/progreso/cola_sustento.log 2>&1 < /dev/null & )
# auditoría de necesidad: cerrada; sigue la compuerta por fallo sobre la 0.4.0, en Rust y con nice
pgrep -f 'cola_fallo.sh|exp_fallo.py' >/dev/null || ( cd /home/claude/wt/necesaria
  setsid nohup bash experiments/cola_fallo.sh >> results/necesaria/fallo.log 2>&1 < /dev/null & )
# ramas: la forma que sigue, si hace falta dormir y los bancos (forma_criterios.json y repaso_criterios.json), en Rust
pgrep -f cola_repaso.sh >/dev/null || ( cd /home/claude/wt/restituir; mkdir -p results/repaso
  setsid nohup bash experiments/cola_repaso.sh >> results/repaso/cola.log 2>&1 < /dev/null & )
# notar al ver (ver_criterios.json), en Rust, detrás de la forma; retoma de la caché
pgrep -f cola_ver.sh >/dev/null || ( cd /home/claude/wt/ver; mkdir -p results/ver
  setsid nohup bash experiments/cola_ver.sh >> results/ver/cola.log 2>&1 < /dev/null & )
# la 0.4.0 con recuerdos (recuerdos_criterios.json), en Rust; va antes que cola_mejora.sh; retoma de la caché
pgrep -f cola_recuerdos.sh >/dev/null || ( cd /home/claude/wt/contraste; mkdir -p results/recuerdos
  setsid nohup bash experiments/cola_recuerdos.sh >> results/recuerdos/cola.log 2>&1 < /dev/null & )
sleep 2
# seguir mejorando lo que sabe (mejora_criterios.json), en Rust, detrás de cola_ver.sh; retoma de la caché
pgrep -f cola_mejora.sh >/dev/null || ( cd /home/claude/wt/mejora; mkdir -p results/mejora
  setsid nohup bash experiments/cola_mejora.sh >> results/mejora/cola.log 2>&1 < /dev/null & )
# el marco que separa el cuerpo del mundo (cuerpo_criterios.json), en Rust; retoma de la caché
pgrep -f cola_cuerpo.sh >/dev/null || ( cd /home/claude/wt/transferencia; mkdir -p results/transferencia/cuerpo
  setsid nohup bash experiments/cola_cuerpo.sh >> results/transferencia/cuerpo/cola.log 2>&1 < /dev/null & )
# transferencia por distancia y la recién nacida (anticipo_criterios.json), en Rust; retoma de la caché y termina enseguida si ya está
pgrep -f cola_transferencia2.sh >/dev/null || ( cd /home/claude/wt/transferencia; mkdir -p results/transferencia/medicion
  setsid nohup bash experiments/cola_transferencia2.sh >> results/transferencia/medicion/cola.log 2>&1 < /dev/null & )
# el marco con ejes y soltar sobre la 0.4.0 (ejes_criterios.json y soltar04_criterios.json), en Rust; retoma de la caché
pgrep -f cola_ejes.sh >/dev/null || ( cd /home/claude/wt/transferencia; mkdir -p results/transferencia/ejes
  setsid nohup bash experiments/cola_ejes.sh >> results/transferencia/ejes/cola.log 2>&1 < /dev/null & )
# la red entera (entera_criterios.json), en Rust; retoma de la caché. Se turna con cola_ejes.sh por un candado
pgrep -f cola_entera.sh >/dev/null || ( cd /home/claude/wt/entera; mkdir -p results/entera
  setsid nohup bash experiments/cola_entera.sh >> results/entera/cola.log 2>&1 < /dev/null & )

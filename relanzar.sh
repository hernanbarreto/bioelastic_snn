#!/bin/bash
# Relanza las colas activas si no están corriendo. Todas retoman desde su caché.
# Solo lo que mide sobre la 0.4.0 (28-12-2026). Las colas anteriores, sobre la 0.3.0, están en relanzar_todas.sh y no se relanzan solas.
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1   # el entorno en que el núcleo es fiel
lanzar() { # carpeta, cola, registro
  pgrep -f "$2" >/dev/null && return
  ( cd "/home/claude/wt/$1" && mkdir -p "$(dirname "$3")" && setsid nohup bash "experiments/$2" >> "$3" 2>&1 < /dev/null & ); sleep 2; }
# en pausa (28-12): cede el procesador a cola_camino.sh. Falta: permutados, Breakout, profundidad en los desafíos y la segunda tanda de capas
# lanzar capas cola_capas5.sh results/capas/cola5.log                # permutados y Breakout de la 0.4.0
# lista (28-12), la 0.6.0 perdió en W4: lanzar reposo06 cola_conjunta.sh results/conjunta/cola.log       # la red conjunta sobre la 0.5.0: confirmación
# lista (28-12): lanzar transferencia cola_ejes.sh results/transferencia/ejes/cola.log   # marco con ejes y soltar sobre la 0.4.0
# lista (28-12): lanzar entera cola_entera.sh results/entera/cola.log               # la red entera; se turna con cola_ejes.sh
# lista (28-12): lanzar elegir cola_elegir.sh results/elegir/cola.log              # atrapar y esquivar: elegir qué experiencia sirve; por el candado
# lista (28-12): el horizonte aprendido y el repaso del camino, contra la 0.4.0
# lanzar camino cola_camino.sh results/camino/cola.log              # el horizonte aprendido y el repaso del camino, contra la 0.4.0
# lista (28-12): la W4 de la candidata, rehecha con los spikes enteros
# lanzar camino-w4 cola_w4.sh results/camino/cola_w4.log              # la W4 de la candidata, rehecha con los spikes enteros
# frenada (28-12), antes de medir nada: la forma del azar cambia (cada rama con su cuenta) y las semillas 73000-73299 ya fueron leídas en otra línea. No relanzar hasta enmendar experiments/azar_criterios.json
# lanzar caida cola_azar.sh results/azar/cola.log                   # el azar que baja; espera a cola_camino.sh
# lista (28-12): lanzar turnos cola_turnos2.sh results/turnos/cola2.log            # separar sola: va antes
# lista (28-12): lanzar turnos cola_turnos.sh results/turnos/cola.log              # separar y turnos sobre la 0.5.0; por el candado de transferencia
# lista (28-12): lanzar onda cola_mapa.sh results/mapa/cola.log                    # ubicarse y elegir sobre la 0.6.0; por el candado de transferencia
# la candidata a 0.6.0 en W4, 600 pares (la cola lleva argumento: no pasa por lanzar)
# lista (28-12), no pasó: pgrep -f "cola_riesgo.sh" >/dev/null || ( cd /home/claude/wt/w4 && setsid nohup bash experiments/cola_riesgo.sh w4 >> results/conjunta/cola_riesgo.log 2>&1 < /dev/null & )
# lista (29-12), entra: lanzar w4 cola_escalon1b.sh results/conjunta/cola_escalon1b.log       # escalón 1 de la 0.6.0: W4 pasó; los otros 13 mundos
# CERRADA 2026-12-29: lanzar esc2 cola_escalon2.sh results/conjunta/cola_escalon2.log       # escalón 2: el azar que no baja con necesidad, W4, 6 000 pares
lanzar version07 cola_version07.sh results/version07/cola.log       # la 0.7.0 en estudio: ubicarse, elegir y los actos, solos y juntos; W4 primero; por el candado de transferencia
lanzar version07 cola_w4largo.sh results/version07/cola_w4largo.log   # W4, 3 000 pares, las dos piezas juntas contra la 0.6.0; espera a cola_version07.sh por el candado
lanzar version07 cola_vuelta.sh results/version07/cola_vuelta.log       # la vuelta a Atrapar con la red viva en la familia del espejo; espera por el candado
pgrep -f "cola_examen_sabe.sh w4$" >/dev/null || ( cd /home/claude/wt/memoria07 && setsid nohup bash experiments/cola_examen_sabe.sh w4 >> results/examen_sabe/cola.log 2>&1 < /dev/null & )   # examinarse, sobre version07: W4, 6 000 pares
pgrep -f "cola_examen_sabe.sh w4 QELD" >/dev/null || ( cd /home/claude/wt/memoria07b && setsid nohup bash experiments/cola_examen_sabe.sh w4 QELD >> results/examen_sabe/cola.log 2>&1 < /dev/null & )   # el brazo con repartir y descansar: W4, 6 000 vidas
pgrep -f "cola_premio.sh" >/dev/null || ( cd /home/claude/control && setsid nohup bash /home/claude/control/cola_premio.sh >> /home/claude/wt/videos060/results/cola_premio.log 2>&1 < /dev/null & )   # el premio hasta las ocultas: confirmación (a7bef)
pgrep -f "cola_premio2.sh" >/dev/null || ( cd /home/claude/control && setsid nohup bash /home/claude/control/cola_premio2.sh >> /home/claude/wt/videos060/results/cola_premio2.log 2>&1 < /dev/null & )   # azar repartido en Breakout y W4 del premio; espera a la anterior
pgrep -f "bancos060.py correr" >/dev/null || ( cd /home/claude/wt/videos060 && setsid nohup bash experiments/cola_bancos060.sh >> results/cola_bancos060.log 2>&1 < /dev/null & )   # MNIST permutado, 17 tareas
lanzar deuda cola_deuda.sh results/deuda/cola.log       # la deuda (notar que se vacía aunque siga cobrando) en W4, 3 000 pares
pgrep -f "cola_cuerpo.sh" >/dev/null || ( cd /home/claude/wt/cuerpo && setsid nohup bash experiments/cola_cuerpo.sh > results/cuerpo/cola.log 2>&1 < /dev/null & )   # el mapa es del cuerpo: diseño

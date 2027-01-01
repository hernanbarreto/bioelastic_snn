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
# DETENIDA 2026-12-31, sigue por turno: lanzar version07 cola_version07.sh results/version07/cola.log       # la 0.7.0 en estudio: ubicarse, elegir y los actos, solos y juntos; W4 primero; por el candado de transferencia
pgrep -f "cola_version07c.sh" >/dev/null || ( cd /home/claude/wt/version07 && setsid nohup /home/claude/control/turno.sh 60 faltan07 bash experiments/cola_version07c.sh >> results/version07/cola_c.log 2>&1 < /dev/null & )   # MountainCar lento y un eje
# CERRADA 2026-12-31: pgrep -f "cola_estable07.sh" >/dev/null || ( cd /home/claude/wt/estable07 && setsid nohup /home/claude/control/turno.sh 10 estabilidad bash experiments/cola_estable07.sh >> results/estable07/cola.log 2>&1 < /dev/null & )   # ¿el mapa cuesta estabilidad en Acrobot y MountainCar?
# CERRADA 2026-12-29: lanzar version07 cola_w4largo.sh results/version07/cola_w4largo.log   # W4, 3 000 pares, las dos piezas juntas contra la 0.6.0; en paralelo con cola_version07.sh
# PAUSADA 31-12 (plan de dos carriles): pgrep -f "cola_premio.sh" >/dev/null || ( cd /home/claude/control && setsid nohup bash /home/claude/control/cola_premio.sh >> /home/claude/wt/videos060/results/cola_premio.log 2>&1 < /dev/null & )   # el premio hasta las ocultas: confirmación (a7bef)
# PAUSADA 31-12 (plan de dos carriles): pgrep -f "cola_premio2.sh" >/dev/null || ( cd /home/claude/control && setsid nohup bash /home/claude/control/cola_premio2.sh >> /home/claude/wt/videos060/results/cola_premio2.log 2>&1 < /dev/null & )   # azar repartido en Breakout y W4 del premio; espera a la anterior
# PAUSADA 31-12 (plan de dos carriles): pgrep -f "bancos060.py correr" >/dev/null || ( cd /home/claude/wt/videos060 && setsid nohup bash experiments/cola_bancos060.sh >> results/cola_bancos060.log 2>&1 < /dev/null & )   # MNIST permutado, 17 tareas
# CERRADA 2026-12-29: lanzar deuda cola_deuda.sh results/deuda/cola.log       # la deuda (notar que se vacía aunque siga cobrando) en W4, 3 000 pares
# CERRADA: [ $(ls /home/claude/wt/memoria07b/results/examen_sabe/secuencia/{base,EL,QELD} | grep -c json) -ge 600 ] || pgrep -f "cola_examen_sabe.sh" >/dev/null || ( cd /home/claude/wt/memoria07b && setsid nohup bash experiments/cola_examen_sabe.sh secuencia >> results/examen_sabe/cola.log 2>&1 < /dev/null & )   # el examen solo: termina en la secuencia; lo que sigue va en la conjunta
# CERRADA 2026-12-31: lanzar v070 cola_bancos07.sh results/version07/bancos/cola.log       # Esquivar, Buscar, Pong de 20 minutos y Breakout con la 0.7.0; después de W4 largo
# CERRADA 2026-12-31: lanzar v07ex cola_examen_percibe.sh results/examen_percibe/cola.log       # el examen corregido de la 0.7.0; detrás de Acrobot
# CERRADA 31-12 (la marca con cuantil no pasó): pgrep -f "exp_marca.py correr" >/dev/null || ( mkdir -p /tmp/rec; cp -n /home/claude/control/competencia/* /tmp/rec/; cd /home/claude/wt/compite && setsid nohup bash /tmp/rec/mc.sh >> /tmp/rec/mc.log 2>&1 < /dev/null & )   # competir contra su propia marca, vidas sin elegir (a0bd); retoma
lanzar externas cola_idea.sh results/idea_central/cola.log          # la idea central, siempre abierta contra la vigente: por turno.sh, orden 20
lanzar externas cola_vuelta_precio.sh results/vuelta/cola.log       # la vuelta (ángulo) y el precio de la energía en W4: orden 50
lanzar externas cola_rivales.sh results/rivales/cola.log            # redes externas en varios juegos, ajuste y medición: orden 70
pgrep -f "cola_premio07.sh" >/dev/null || ( cd /home/claude/wt/premio07 && setsid nohup /home/claude/control/turno.sh 40 premio07 bash experiments/cola_premio07.sh >> results/premio07.log 2>&1 < /dev/null & )   # el premio hasta las ocultas en Breakout, sobre la 0.7.0
pgrep -f "cola_tamano.sh" >/dev/null || ( cd /home/claude/wt/tamano && setsid nohup /home/claude/control/turno.sh 37 tamano bash experiments/cola_tamano.sh >> results/tamano/cola.log 2>&1 < /dev/null & )   # la curva de tamaño: más neuronas y más capas (a7bef)
pgrep -f "cola_bancos060.sh" >/dev/null || ( cd /home/claude/wt/videos060 && setsid nohup /home/claude/control/turno.sh 80 mnist17 bash experiments/cola_bancos060.sh >> results/cola_bancos060.log 2>&1 < /dev/null & )   # MNIST permutado, 17 tareas
# CERRADA 2027-01-01 (primera forma, no entra por el caso difícil): pgrep -f "cola_cuna.sh" >/dev/null || ( cd /home/claude/wt/cunafija && setsid nohup /home/claude/control/turno.sh 15 cuna bash experiments/cola_cuna.sh >> results/cuna/cola.log 2>&1 < /dev/null & )   # la cuna sobre el candidato (a0bd), carril B
# CERRADA 2027-01-01: pgrep -f "cola_cuna2.sh" >/dev/null || ( cd /home/claude/wt/cunafija && setsid nohup /home/claude/control/turno.sh 15 cuna2 bash experiments/cola_cuna2.sh >> results/cuna2/cola.log 2>&1 < /dev/null & )   # la cuna, segunda forma, sobre el candidato fijo (a0bd), carril B
pgrep -f "cola_dos_redes.sh" >/dev/null || ( cd /home/claude/wt/dosredes && setsid nohup /home/claude/control/turno.sh 30 dos_redes bash experiments/cola_dos_redes.sh >> results/competencia/cola.log 2>&1 < /dev/null & )   # dos redes en el mismo mundo (a0bd), carril B
# CERRADA 2027-01-01: pgrep -f "exp_cuna.py ampliar atrapar_viento" >/dev/null || ( cd /home/claude/wt/cunafija && setsid nohup env BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /home/claude/control/turno.sh 16 cuna2-viento python3 experiments/exp_cuna.py ampliar atrapar_viento >> results/cuna2/cola.log 2>&1 < /dev/null & )   # la ampliación que manda el criterio
# CERRADA 2027-01-01: pgrep -f "exp_cuna.py ampliar montana" >/dev/null || ( cd /home/claude/wt/cunafija && setsid nohup env BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /home/claude/control/turno.sh 16 cuna2-montana python3 experiments/exp_cuna.py ampliar montana >> results/cuna2/cola.log 2>&1 < /dev/null & )   # la ampliación que manda el criterio
# CERRADA 2027-01-01: pgrep -f "exp_cuna.py ampliar familia" >/dev/null || ( cd /home/claude/wt/cunafija && setsid nohup env BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /home/claude/control/turno.sh 16 cuna2-familia python3 experiments/exp_cuna.py ampliar familia >> results/cuna2/cola.log 2>&1 < /dev/null & )   # la ampliación que manda el criterio
# EN ESPERA de la forma final (2027-01-01): pgrep -f "control/cola_adelante.sh" >/dev/null || ( cd /home/claude/wt/adelantefija && mkdir -p results/pacman && setsid nohup /home/claude/control/turno.sh 17 adelante bash /home/claude/control/cola_adelante.sh >> results/pacman/cola.log 2>&1 < /dev/null & )   # mirar adelante sobre el candidato: J1, Atrapar y CartPole (carril B)
pgrep -f "cola_pobre.sh" >/dev/null || ( cd /home/claude/wt/v080p && setsid nohup bash experiments/cola_pobre.sh >> results/pobre08/cola.log 2>&1 < /dev/null & )   # CARRIL A: la puerta de pobre, Pong 900, tres brazos (a2c68)
pgrep -f "cola_choques.sh" >/dev/null || ( cd /home/claude/wt/e2 && mkdir -p results/choques && setsid nohup bash experiments/cola_choques.sh >> results/choques/cola.log 2>&1 < /dev/null & )   # CARRIL A, detrás de la puerta de pobre: ¿se estorban las piezas de E2? (a2c68)
sleep 20; bash /home/claude/control/prioridades.sh >/dev/null 2>&1   # al final, con las colas ya andando
# CERRADA 2026-12-31: lanzar version07 cola_version07b.sh results/version07/cola_b.log       # la vuelta y la ampliación de cambio_par; después de W4 largo
# PARADA 2027-01-01, QMSAVC ya no es el candidato: pgrep -f "cola_examen_mapa.sh" >/dev/null || ( cd /home/claude/wt/cuerpo3 && setsid nohup bash experiments/cola_examen_mapa.sh >> results/examen_mapa/cola.log 2>&1 < /dev/null & )   # la conjunta, enmienda 2: primero base y QMSAVC en todos los mundos
# CERRADA 2027-01-01: pgrep -f "cola_candidato.sh" >/dev/null || ( cd /home/claude/wt/cand && setsid nohup bash experiments/cola_candidato.sh >> results/candidato/cola.log 2>&1 < /dev/null & )   # CARRIL A: confirmación del candidato contra la 0.7.0 (candidato_criterios.json)
# CERRADA 2027-01-01: pgrep -f "control/videos08.sh" >/dev/null || ( setsid nohup bash /home/claude/control/videos08.sh >> /home/claude/control/videos08.log 2>&1 < /dev/null & )   # los videos de la 0.8.0, cada uno cuando cierra su mundo (a7bef)

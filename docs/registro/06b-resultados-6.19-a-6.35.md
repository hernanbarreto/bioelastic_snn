[Registro experimental](README.md) · Resultados 6.19 a 6.35: Pong, juegos, sueño, curiosidad, exploración

### 6.19 Pong: banco de vida real

Primer banco de vida real. Sirve para tres cosas: ubicar la red frente a laboratorios externos con
un protocolo comparable, seguir la mejora de la arquitectura contra sus versiones pasadas y exigirle
a la red en un mundo que cambia. Es una medición: la red no cambió. Mundo en
`bioelastic/mundo/pong.py`, controles de refuerzo profundo en `bioelastic/mundo/pong_rl.py`, banco en
`experiments/exp_pong.py`, criterios en `experiments/pong_criterios.json` (preinscritos en 7958354,
antes de medir), resumen en `results/pong/medicion/resumen.json` y tests en `tests/test_pong.py`.
Metadato: 2026-12-21.

**Lo que se leyó antes de diseñar** (regla 7 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas): lo
que funcionó y dónde chocaron otros).

- **DishBrain** ([Kagan et al. 2022](https://doi.org/10.1016/j.neuron.2022.09.001)). Neuronas
  corticales cultivadas sobre una matriz de electrodos juegan un Pong simplificado: una paleta y la
  pelota que rebota en las otras tres paredes. La entrada es un código de lugar en 8 electrodos, la
  altura de la pelota relativa a la paleta, y un código de tasa de 4 a 40 Hz para la distancia
  horizontal. La salida es la actividad de dos regiones motoras, una sube la paleta y la otra la baja.
  El juego se actualiza cada 10 ms. Al golpear, la red recibe un estímulo predecible (100 Hz, 100 ms,
  en los 8 electrodos); al errar, uno impredecible (5 Hz, 4 s) y 4 s de reposo. Sesiones de 20
  minutos, unos 69 peloteos, y comparación de los minutos 0 a 5 con los 6 a 20. Medidas: largo medio
  del peloteo (golpes por peloteo), porcentaje de aces (peloteos sin golpe) y de peloteos largos.
  Medias leídas de su figura 5 (con un error de lectura del orden de 0.02): las neuronas humanas
  pasan de 0.67 a 1.14 golpes por peloteo y las de ratón de 0.79 a 1.03; el control in silico movido
  por ruido queda en 0.83 y 0.80, y el de medio sin células en 0.90 y 0.88. Dónde chocó: el efecto
  es chico frente a sus controles, los cultivos empiezan debajo del azar, los peloteos de 3 golpes o
  más no pasan del 11 %, y la lectura de «sentiencia» recibió una crítica de 30 investigadores
  ([Balci et al. 2023](https://doi.org/10.1016/j.neuron.2023.02.009)).
- **DishBrain contra refuerzo profundo** ([Khajehnejad et al. 2024](https://arxiv.org/abs/2405.16946),
  versión de revista en Cyborg Bionic Syst. 2025). DQN, A2C y PPO en el mismo juego, con 70
  episodios por corrida para igualar los unos 69 peloteos de una sesión de 20 minutos, 150 semillas
  por algoritmo y tres entradas: imagen de 40 × 40, posiciones de paleta y pelota, y una parecida a la
  de DishBrain (8 franjas de altura y la distancia). En 70 episodios ningún algoritmo mejora con
  significación (0.70 a 0.79 golpes por peloteo, figura 7E), y los cultivos sí (de 0.65 a 0.72 a
  0.85 y 0.86 en ese conjunto de datos). Dónde chocó: el RL recibe diferencias de cuadros que, según
  los autores, no captan bien el movimiento, la búsqueda de hiperparámetros fue limitada y los
  agentes necesitan miles de episodios. El resultado depende de cómo se implemente el RL.
- **Inferencia activa.** Agentes con aprendizaje contrafáctico y memoria de 1 a 4 pasos
  ([Paul et al. 2025](https://arxiv.org/abs/2508.06980)) reproducen la mejora de DishBrain: con un
  paso de memoria quedan 0.17 golpes por encima del cultivo de ratón; con cuatro, mucho más. Dónde
  chocó: el resultado es muy sensible a la estructura del modelo, y memorias de 4 pasos o más no
  tienen respaldo en el cultivo.
- **Redes de spikes con reglas locales.** BrainScaleS-2 aprende un Pong simplificado por
  seguimiento suave con STDP modulada por recompensa ([Wunderlich et al. 2019](https://doi.org/10.3389/fnins.2019.00260)).
  Una red de spikes de corteza visual y motora aprende un juego de raqueta y pelota con STDP y
  recompensa ([Anwar et al. 2022](https://doi.org/10.1371/journal.pone.0265808)). Ninguna se mide
  contra DishBrain ni contra RL con el mismo presupuesto.
- **Atari Pong (ALE)**, la referencia de escala, con píxeles. En el banco Atari 100k (100 000 actos,
  400 000 cuadros, unas 2 horas de juego), el azar hace −21, una persona 15, PPO −20 y los mejores
  modelos del mundo 13 a 19 ([Hafner et al. 2023](https://arxiv.org/abs/2301.04104), tabla 9). DQN
  sin límite usó 50 millones de cuadros.

**Analogía de control** (regla 7). Devolver la pelota es un problema de seguimiento. La paleta que
sigue la altura de la pelota es un controlador proporcional sobre el error de seguimiento con
saturación de velocidad: alcanza mientras la paleta sea más rápida que la componente vertical de la
pelota. Si no, se atrasa, como un amplificador limitado por su velocidad de respuesta. La
alternativa es anticipativa: predecir el punto de llegada. Los rebotes se vuelven lineales con el
método de las imágenes. Se despliegan las paredes, la trayectoria es una recta, y la altura real es
la onda triangular de la altura desplegada: llegada = pliegue(y + v_y t). El interceptor de los
controles hace exactamente eso. El mundo que evoluciona usa esta separación: sube la velocidad de la
pelota hasta que el seguimiento reactivo no alcanza y solo la anticipación paga.

**Protocolo elegido** (preinscrito):

- **Juego.** El de DishBrain: arena de 40 × 40, paleta de 15, pelota de radio 1. Pelota y paleta
  se mueven 1 por paso. Saque desde un lugar y una dirección al azar, ángulo de hasta 50°, un giro de
  hasta 15° en cada golpe y una pausa de 30 pasos tras errar. El largo de la paleta y la pausa se
  calibraron con las semillas piloto 100 a 199 para que el azar reproduzca el control in silico de
  DishBrain. En 10 000 pasos, el azar hace 70.1 peloteos, 0.80 golpes por peloteo, 55.8 % de aces
  y 9.0 % de peloteos largos, contra 69, 0.80 a 0.83, 54 a 56 % y 9 % de DishBrain. Así las cifras
  absolutas se comparan sin normalizar.
- **Sesión comparable.** Los primeros 10 000 pasos de cada vida son los 20 minutos de DishBrain:
  ventanas de 0 a 2 500 (minutos 0 a 5) y de 2 500 a 10 000 (minutos 6 a 20). Mismo juego, mismo
  presupuesto en peloteos del azar y mismas medidas. Largo medio = golpes / errores de la ventana,
  sin el sesgo del peloteo que cruza el corte; peloteo largo = 3 golpes o más.
- **Vida con dificultad fija.** 50 000 pasos. Mejor aprendizaje: tasa de golpe entre los pasos 40 000
  y 50 000. Más rápido: pasos hasta el criterio, una ventana de 2 500 pasos con tasa de golpe
  ≥ 0.9.
- **Mundo que evoluciona, en la misma vida y sin reiniciar el cerebro** (semillas 0 a 29). Desde el
  paso 50 000 hasta el 150 000, las llegadas a la paleta se agrupan en bloques de 40. Si un bloque
  tiene 90 % de golpes, el mundo sube un nivel: la pelota pasa a 1 + 0.15 n por paso y la paleta a
  máx(6, 15 − 0.6 n), hasta el nivel 30. Como un entrenador: el mundo avanza cuando se domina el
  nivel. La regla es la misma para todos. Con dificultad fija, el seguidor baja de 0.9 de tasa de
  golpe entre los niveles 8 y 10; en las semillas piloto, con esta regla, llega al nivel 17 a 22, y
  el interceptor al 30.
- **Necesidad.** La red tiene energía, y solo el mundo la escribe. El basal cuesta 0.0004 por
  paso, y se cobran los spikes y las sinapsis con los precios de W4. Golpear da +0.15 y errar cuesta
  0.10, como la apuesta errada de W4. La reserva se llena en 0.7, el equilibrio del genoma, y no hay
  muerte: la energía puede quedar en deuda, y la deuda pesa en el impulso.
- **Interfaz delgada, en el mundo.** El cerebro es `CerebroTasas` sin cambios
  ([4.1](04-arquitectura.md#41-arquitectura-vigente-el-cerebro-en-tasas)), con 3 actos: bajar, quedarse y subir.
  - **Quién mueve la paleta.** El actor-crítico lineal de tres factores del cerebro: TD(λ) con
    trazas de elegibilidad, que lee la entrada y las ocultas, igual que en W2 y W4. La recompensa es
    la reducción del impulso de energía, con la misma `Homeostasis` y la misma `Emocion` del mundo,
    que fijan también la temperatura de la política.
  - **Qué anticipan las ocultas.** El sitio de lugar del paso siguiente, agrupado en 4. La red no
    recibe imagen.
  - **La velocidad por modo del default** es la local: el circuito lateral de cada capa estima los
    modos de su entrada con la regla de Sanger y frena los fuertes
    ([6.14](06a-resultados-6.1-a-6.18.md#614-velocidad-propia-por-modo-local-prueba-formal)). No es la inversión global de la
    covarianza de la exploración de [8.5](08-trabajo-en-curso.md#85-líneas-exploratorias-cambios-de-dominio).
- **Qué información recibe cada sistema.**
  - La red recibe la corriente sensorial de DishBrain: 8 sitios de lugar con la intensidad como
    código de tasa, los 8 sitios del paso anterior y la copia eferente del último acto. Recibe
    además el hambre y la energía. Su objetivo de anticipación es parte de su propia entrada. No
    recibe el punto de llegada ni la velocidad de la pelota. Ningún sistema los recibe, así que no
    hace falta una variante con información comparable.
  - El RL recibe la misma corriente y la copia eferente, con +1 al golpear y −1 al errar. Es una
    recompensa más limpia que la de la red, que mezcla el costo basal y el de los spikes. Aprende con
    retropropagación y Adam, con varias actualizaciones por paso.
  - DishBrain recibe la estimulación de lugar y de tasa y la retroalimentación predecible o
    impredecible.
- **Controles.**
  - Azar: el control in silico de DishBrain.
  - Seguidor: control proporcional.
  - Interceptor: anticipativo, por el método de las imágenes.
  - DQN, A2C y PPO chicos en numpy: una capa oculta de 64, γ 0.95, con el mismo presupuesto de
    pasos y la misma regla del entrenador. Sus hiperparámetros se eligieron con las semillas piloto
    100 a 109, con la mayor tasa de golpe media en la vida (`results/pong/piloto_rl/eleccion_rl.json`).
- **Versiones de la red.**
  - El default vigente: salida en log-odds, velocidad por modo 0.3, tasa 0.3, período crítico y g3.
  - La salida en log-odds sin modos, con tasa 0.1: el default entre 6.12 y 6.14.
  - La salida de H3c sin modos, con tasa 0.1: el default hasta 6.12.
  - El reservorio: el default con las ocultas fijas.
- **Semillas y regla.** Medición con las semillas 0 a 99, nuevas y registradas. La comparación
  es simétrica y pareada por semilla: IC 95 % de la diferencia y McNemar exacto sobre un binario. Se
  aplica la regla de prioridad de 2.5 (mejor, más rápido, menos energía), con los binarios
  preinscritos: supera el percentil 95 del azar en la sesión, llega al criterio en la vida y llega
  al nivel 10 en el mundo que evoluciona.

**Resultados** (semillas de medición 0 a 99; el mundo que evoluciona, 0 a 29; resumen en
`results/pong/medicion/resumen.json`, por semilla en `results/pong/medicion/<condición>/`). Los IC son
del 95 %. Reproducibilidad: la semilla 0 del default, corrida de nuevo con el código final, da los
mismos eventos, métricas y niveles (`results/pong/verificacion/`).

*Sesión comparable con DishBrain* (pasos 0 a 10 000; largo medio = golpes por peloteo):

| Sistema | n | Largo, min 0 a 5 | Largo, min 6 a 20 | Mejora | Aces (%) | Largos ≥ 3 (%) |
|---|---|---|---|---|---|---|
| DishBrain, neuronas humanas (publicado) | 138 sesiones | 0.67 | 1.14 | +0.47 | 55 → 49 | 4.5 → 10.7 |
| DishBrain, neuronas de ratón (publicado) | 101 sesiones | 0.79 | 1.03 | +0.24 | 54 → 50 | 7.3 → 12.3 |
| DishBrain, control in silico (publicado) | 38 sesiones | 0.83 | 0.80 | −0.03 | 54 → 56 | 9.4 → 8.6 |
| DQN, A2C y PPO de Khajehnejad et al. (publicado, 70 episodios) | 150 semillas | 0.70 a 0.73 | 0.70 a 0.78 | sin mejora significativa | | |
| Red, default vigente | 100 | 0.82 [0.76, 0.88] | 1.34 [1.23, 1.45] | +0.52 [0.39, 0.64] | 58 → 49 | 8.6 → 16.7 |
| Red, salida log-odds sin modos | 100 | 0.82 [0.76, 0.88] | 1.04 [0.97, 1.10] | +0.22 [0.12, 0.31] | 58 → 52 | 8.3 → 13.1 |
| Red, salida H3c sin modos | 100 | 0.85 [0.78, 0.91] | 1.02 [0.95, 1.09] | +0.17 [0.08, 0.27] | 57 → 52 | 9.0 → 12.9 |
| Red, reservorio (ocultas fijas) | 100 | 0.87 [0.79, 0.95] | 0.90 [0.85, 0.94] | +0.03 [−0.07, 0.12] | 57 → 55 | 9.4 → 10.9 |
| DQN (acá) | 100 | 1.07 [0.97, 1.16] | 7.04 [6.27, 7.80] | +5.97 [5.19, 6.75] | 54 → 26 | 11.6 → 47.9 |
| A2C (acá) | 100 | 0.93 [0.85, 1.01] | 2.78 [2.41, 3.15] | +1.85 [1.48, 2.22] | 56 → 42 | 9.7 → 26.2 |
| PPO (acá) | 100 | 1.07 [0.96, 1.17] | 3.01 [2.49, 3.52] | +1.94 [1.45, 2.44] | 54 → 41 | 11.0 → 29.3 |
| Azar | 100 | 0.81 [0.74, 0.87] | 0.82 [0.78, 0.85] | +0.01 [−0.06, 0.08] | 57 → 55 | 8.2 → 9.1 |
| Seguidor e interceptor | 100 | 27.9 | 81.1 | | 0 | 100 |

- **P1, aprende en la sesión: cumple.** La mejora del default es +0.52 (IC [0.39, 0.64]).
- **P2, frente a DishBrain: supera en el largo y empata en la mejora.** En los minutos 6 a 20 el
  default hace 1.34 golpes por peloteo (IC [1.23, 1.45]), entero sobre los 1.14 de las neuronas
  humanas. La mejora, +0.52, queda a la par de la de HCC, +0.47. Los aces bajan igual que en HCC
  (de 58 a 49 %) y los peloteos largos suben más (de 8.6 a 16.7 %). Las versiones anteriores de la
  red (1.02 y 1.04) quedan debajo de HCC y sobre el de ratón.
- **P3, frente al RL con el mismo presupuesto: pierde con los tres.** DQN, −5.70 (IC [−6.47, −4.93]);
  A2C, −1.44 (IC [−1.85, −1.04]); PPO, −1.67 (IC [−2.20, −1.14]), con McNemar a favor del RL. El
  RL implementado acá, con la entrada de DishBrain y una actualización por paso, aprende en la sesión
  mucho más que el publicado, que en 70 episodios no mejoraba. La conclusión publicada de que los
  cultivos superan al RL en eficiencia de muestras depende de esa implementación: con esta, un DQN
  chico llega a 7 golpes por peloteo en los mismos 20 minutos.

*Vida con dificultad fija* (50 000 pasos; regla de prioridad: tasa final, después pasos hasta el
criterio y después spikes):

| Sistema | Tasa de golpe final (pasos 40 000 a 50 000) | Llega al criterio | Pasos hasta el criterio | Spikes por paso |
|---|---|---|---|---|
| Red, default vigente | 0.965 [0.948, 0.982] | 98 % | 18 900 [17 168, 20 632] | 835 |
| Red, salida H3c sin modos | 0.931 [0.913, 0.949] | 96 % | 26 375 [24 629, 28 121] | 897 |
| Red, log-odds sin modos | 0.925 [0.901, 0.950] | 95 % | 27 625 [24 558, 30 692] | 872 |
| Red, reservorio | 0.909 [0.882, 0.937] | 91 % | 34 725 [30 327, 39 123] | 536 |
| DQN | 0.863 [0.847, 0.879] | 100 % | 9 450 [8 695, 10 205] | — |
| A2C | 0.910 [0.897, 0.922] | 100 % | 13 625 [12 620, 14 630] | — |
| PPO | 0.879 [0.860, 0.899] | 100 % | 16 450 [14 761, 18 139] | — |
| Azar | 0.441 | 0 % | — | — |
| Seguidor e interceptor | 1.000 | 100 % | 2 500 | — |

- **P4: el default gana a todos en el primer nivel de la regla, el mejor aprendizaje.** Contra la
  salida H3c sin modos: +0.034 (IC [0.011, 0.057]). Contra log-odds sin modos: +0.039 (IC
  [0.009, 0.070]). Contra el reservorio: +0.055 (IC [0.023, 0.088]), así que cumple la regla del
  reservorio. Contra DQN: +0.102 (IC [0.078, 0.125]); contra A2C: +0.055 (IC [0.033, 0.076]);
  contra PPO: +0.086 (IC [0.060, 0.111]).
- El RL llega antes al criterio, pero se estanca debajo. La tasa del DQN sube a 0.91 hacia los
  15 000 pasos y baja después a 0.87; la del default sube sin bajar hasta 0.97. Las versiones
  sucesivas de la red ordenan la mejora de la arquitectura: H3c y log-odds sin modos llegan a 0.93,
  y con la velocidad por modo, a 0.97 y 7 500 pasos antes.

*Mundo que evoluciona en la misma vida* (pasos 50 000 a 150 000, semillas 0 a 29):

| Sistema | Nivel final | Mediana | Llega al nivel 10 | Pasos medios por nivel dominado | Spikes por paso |
|---|---|---|---|---|---|
| Red, default vigente | 14.0 [13.4, 14.6] | 14 | 100 % | 6 212 | 661 |
| Red, salida H3c sin modos | 14.6 [14.2, 15.1] | 14 | 100 % | 5 944 | 815 |
| Red, log-odds sin modos | 13.1 [12.4, 13.8] | 13 | 97 % | 6 765 | 832 |
| Red, reservorio | 12.6 [12.1, 13.1] | 13 | 100 % | 6 942 | 409 |
| DQN | 3.6 [2.8, 4.4] | 4 | 0 % | 31 094 | — |
| A2C | 12.5 [11.9, 13.1] | 12 | 100 % | 6 779 | — |
| PPO | 10.5 [9.8, 11.2] | 11 | 73 % | 8 016 | — |
| Seguidor (exacto) | 18.9 | 19 | 100 % | 4 486 | — |
| Interceptor (exacto) | 30.0 | 30 | 100 % | 1 965 | — |

Los niveles de esta tabla son a los 100 000 pasos de mundo que evoluciona (pasos 50 000 a 150 000).
En la prueba de maestría ([6.19.1](#6191-prueba-de-maestría)) las vidas duran hasta 2 millones de
pasos, y con ese tiempo el seguidor exacto llega al nivel 22 a 24: las dos cifras no se contradicen,
miden duraciones distintas.

- **P5, contra el RL y el reservorio: el default gana en el nivel final.** Contra el reservorio:
  +1.4 niveles (IC [0.5, 2.3]); contra A2C: +1.5 (IC [0.7, 2.3]); contra PPO: +3.5 (IC [2.7, 4.3]);
  contra DQN: +10.4 (IC [9.3, 11.4]). El DQN casi no se readapta: con la exploración en 1 % y la
  repetición de experiencia vieja, tarda 31 000 pasos por nivel.
- **Contra las versiones anteriores, empata en nivel y en velocidad y gana por energía.** Contra la
  salida H3c sin modos: −0.6 niveles (IC [−1.4, 0.2]), −268 pasos por nivel (IC [−795, 260]) y 154
  spikes menos por paso (IC [108, 200]). Contra log-odds sin modos: +0.9 niveles (IC [−0.05, 1.85]) y
  171 spikes menos.
- Por nivel, la tasa de golpe del default baja de 0.97 en el nivel 0 a 0.81 en el 10 y a 0.71 en
  el 14. La mediana de pasos para volver a dominar tras un escalón va de 2 300 a 7 200 entre los
  niveles 4 y 12.
- **El techo del tramo es de la información, no del cerebro.** Con el código de 8 sitios, los
  controles que ven exactamente lo que ve la red llegan con la misma regla al nivel 11: el seguidor
  codificado y un interceptor codificado de dos cuadros, en las semillas piloto
  (`results/pong/maestria/referencias.json`). Con nivel fijo, el seguidor codificado es perfecto en
  el nivel 0 y cae a 0.32 en el 15, donde la paleta (6.6) es más chica que una franja del código
  (5) más el radio. La red, con nivel 14, supera a esos controles: usa la tasa y el cuadro anterior.
  El seguidor exacto, que ve la posición sin cuantizar, llega al 19, y el interceptor exacto, al 30.
- **La probabilidad de subir por suerte** con un bloque de 40 llegadas y 90 % es 63 % con una tasa
  real de 0.90, 47 % con 0.88, 26 % con 0.85, 7.6 % con 0.80 y 1.6 % con 0.75. Como los bloques se
  repiten, una tasa de 0.80 sube en promedio cada 13 bloques; los niveles altos se alcanzan con
  tasas de 0.7 a 0.8 y algo de suerte. Los golpes del bloque que disparó cada subida quedan en el
  registro: en la semilla 0 del default, de 36 a 40.

*Deuda de energía.* Sin muerte, la energía puede quedar negativa. Con la regla de W2 y W4, todas las
vidas de la red habrían muerto al principio, antes de aprender:

| Sistema | Habría muerto (regla de W4) | Paso de muerte, mediana | Percentiles 10 a 90 | Energía mínima media (en cortes de 2 500 pasos) | Peor |
|---|---|---|---|---|---|
| Red, default vigente | 100 % | 441 | 221 a 901 | −11.9 | −63.2 |
| Red, salida H3c sin modos | 100 % | 473 | 230 a 1 083 | −18.2 | −60.3 |
| Red, log-odds sin modos | 100 % | 473 | 229 a 1 117 | −18.6 | −64.9 |
| Red, reservorio | 100 % | 471 | 231 a 1 153 | −15.1 | −40.3 |
| DQN | 83 % | 1 096 | 410 a 2 394 | −0.1 | −1.7 |
| A2C | 98 % | 1 089 | 381 a 3 121 | −0.9 | −3.4 |
| PPO | 95 % | 1 091 | 441 a 5 991 | −0.9 | −8.6 |
| Azar | 100 % | 1 133 | 294 a 2 926 | −13.2 | −21.9 |
| Seguidor e interceptor | 0 % | — | — | 0.7 | 0.7 |

La red paga además unos 840 spikes por paso; el RL y los controles no pagan su cómputo. Por eso el
azar habría vivido más que la red: 1 133 pasos contra 441. El dato mide la velocidad: con 0.5 de
energía inicial, aprender a devolver la pelota tiene que ocurrir en unos 500 pasos, y la red tarda
unos 19 000. Con muerte, Pong necesitaría una crianza, como la del diseño de la etapa 4.

*Control sin capa oculta en la lectura* (descriptivo, agregado después de preinscribir, semillas 0 a
9). Es el default con el actor-crítico leyendo solo la entrada (`escala_rasgos` 0): las ocultas
siguen aprendiendo y cobrándose, pero no llegan a la lectura. Contra el default en las mismas
semillas, llega al criterio 11 500 pasos más tarde (IC [6 498, 16 502]) y su tasa final es 0.952
contra 0.984 (−0.032, IC [−0.064, −0.000]). En la sesión hace 0.94 contra 1.22 golpes por peloteo
(IC de la diferencia [−0.71, 0.14]) y en el mundo que evoluciona, nivel 13.5 contra 13.7 (IC
[−1.5, 1.1]). La capa oculta aporta velocidad con dificultad fija; en el mundo que evoluciona, con
10 semillas, no se ve diferencia. Se detuvo en 10 de las 30 semillas previstas para liberar la CPU.

*El temblor de la paleta.* En los videos, la paleta tiembla. La política del actor es estocástica
(softmax con la temperatura de `Emocion`), el código de lugar tiene franjas de 5 unidades y el acto
mueve un paso fijo. Es un control todo o nada con un sensor cuantizado: dentro de la franja central
no hay error que corregir. En la semilla 0 del default, los cambios de sentido bajan de 35 cada
100 pasos al inicio a 10 al final, y la fracción de pasos quieta sube de 0.42 a 0.65. No se tocó en
la medición. Dos líneas para después, como reglas del mundo: un costo de energía por moverse y una
inercia motora.

**Lectura.**

- Frente a DishBrain, la red supera al cultivo humano en el largo del peloteo de los minutos 6 a 20
  y lo iguala en la mejora, con el mismo juego, la misma duración y el azar calibrado.
- Frente al RL profundo con el mismo presupuesto, pierde la velocidad de la sesión, por mucho. Gana
  el mejor aprendizaje a la larga y la readaptación en un mundo que cambia, donde el DQN se traba.
- Contra sus versiones pasadas, la mejora de la arquitectura se ve en Pong como se vio en W4: la
  velocidad por modo sube la tasa final y la rapidez, y en el mundo que evoluciona iguala el nivel
  con menos energía.
- La brecha abierta es la velocidad inicial: 19 000 pasos hasta el criterio contra 9 450 del DQN, y
  una vida que con la regla de muerte terminaría a los 441 pasos.

**Videos** (`results/pong/videos/`; 480 px, 30 cuadros por segundo; cada rótulo lleva la red, la
versión del código, la configuración, la semilla, el paso de vida, el nivel, el rendimiento de la
ventana y la energía):

- [default_s0_evolucion.mp4](../../results/pong/videos/medicion/default_s0/default_s0_evolucion.mp4): el
  default, semilla 0, en el tramo fijo: 10 s al inicio, a un cuarto, a la mitad y al final.
- [default_s0_evolucion_resumen.mp4](../../results/pong/videos/medicion/default_s0_evolucion/default_s0_evolucion_resumen.mp4):
  la misma vida en el mundo que evoluciona, 4 s adaptada a cada nivel del 0 al 13, con el bloque que
  disparó cada subida.
- [nivel 4](../../results/pong/videos/medicion/default_s0_evolucion/default_s0_nivel04_despues_del_escalon.mp4),
  [nivel 9](../../results/pong/videos/medicion/default_s0_evolucion/default_s0_nivel09_despues_del_escalon.mp4) y
  [nivel 12](../../results/pong/videos/medicion/default_s0_evolucion/default_s0_nivel12_despues_del_escalon.mp4):
  10 s justo después de subir, con los errores de la readaptación.
- [comparacion_default_h3c_azar_s0.mp4](../../results/pong/videos/medicion/comparacion_default_h3c_azar_s0.mp4):
  el default, la salida H3c sin modos y la paleta al azar, lado a lado, en los mismos pasos de la
  semilla 0.
- [default_s100_evolucion.mp4](../../results/pong/videos/piloto/vida40k/default_s100_evolucion.mp4): el
  piloto de calibración, semilla 100.

Los registros de los que salen los videos quedan en `results/pong/videos/registros/` y
`experiments/pong_video.py` los dibuja sin repetir la simulación.

**Limitaciones.** Las cifras de DishBrain se leyeron de un gráfico, con un error de lectura del
orden de 0.02. El juego reproduce el de DishBrain en su azar y en su codificación, no en su
geometría exacta, que no está publicada. El RL tiene una sola capa oculta y hiperparámetros
elegidos en 10 semillas piloto. La red no paga energía por moverse, y la economía sin muerte es una
regla distinta de la de W4.

#### 6.19.1 Prueba de maestría

¿Llega la red al comportamiento ideal si no se le limita el tiempo? Criterios en
`experiments/pong_maestria_criterios.json`, preinscritos antes de correr (efa07bf), script en
`experiments/exp_pong_maestria.py` y resultados por semilla en `results/pong/maestria/`. La velocidad
se estudia aparte. Metadato: 2026-12-22.

**Definición operativa del ideal.**

- **Juego fijo, nivel 0:** una racha de al menos 1 000 llegadas seguidas sin errar, unos 85 000
  pasos sin un error. Referencias: el seguidor y el interceptor no erran nunca.
- **Mundo que evoluciona:** el nivel 30, el máximo, al que llega el interceptor exacto con la regla
  del entrenador. Con nivel fijo, el interceptor exacto hace 0.82 de tasa de golpe en el nivel 30.

**Protocolo.** Una vida por semilla, sin reiniciar el cerebro. Primero, juego fijo hasta la racha
ideal, con un tope de un millón de pasos. Desde ese paso, el mundo evoluciona con la regla de 6.19
hasta el nivel 30, con un tope total de 2 millones. El default se corre con dos entradas:

- **La de DishBrain**, de 8 sitios, la de la medición: semillas de medición 500 a 509.
- **Una variante diagnóstica**, fuera de la comparación externa: 32 sitios relativos y la altura
  absoluta de la paleta en 32 sitios. Semillas 510 a 514.

Se registra a lo largo de la vida la tasa de golpe, la racha, el nivel, la temperatura de la
política, la entropía del actor y la energía. Cada 200 000 pasos, una copia congelada de la red
juega 20 000 pasos en el nivel vigente: con la política estocástica y con la acción de máxima
probabilidad.

**Diagnóstico de la información** (`results/pong/maestria/referencias.json`, semillas piloto). La
pregunta es si alcanza con lo que ve la red. Se probaron controles que ven exactamente eso: el sitio
de la pelota ahora y antes, la tasa y, en la variante, el sitio de la paleta.

| Entrada | Seguidor codificado | Interceptor codificado de dos cuadros | Seguidor exacto | Interceptor exacto |
|---|---|---|---|---|
| 8 sitios (DishBrain) | nivel 11 | nivel 11 | 22 a 24 | 30 |
| 32 + 32 sitios | nivel 21 | 27 a 30 | 22 a 24 | 30 |

Con nivel fijo y 8 sitios, el seguidor codificado no erra en el nivel 0 y cae a 0.32 de tasa de
golpe en el nivel 15. Ahí la paleta (6.6) es más chica que una franja del código (5) más el radio.
Con 8 sitios, la información alcanza para el ideal del juego fijo. Para el nivel 30, ningún control
con esa información llegó: lo que manda es el sensor. Con 32 + 32 sitios, un interceptor de dos
cuadros llega al 27 a 30.

**Resultado** (`results/pong/maestria/resumen.json`):

| Entrada | Semilla | Racha ideal: paso | Racha máxima | Tasa viva al cerrar el tramo fijo | Copia congelada en el nivel 0: estocástica / máxima probabilidad | Temperatura al cerrar el tramo fijo | Nivel final | Paso del nivel final |
|---|---|---|---|---|---|---|---|---|
| 8 sitios | 500 | 637 277 | 1 089 | 1.000 | 1.000 / 1.000 | 0.50 | 25 | 1 354 167 |
| 8 sitios | 501 | 535 352 | 1 039 | 1.000 | 0.914 / 0.947 | 0.50 | 24 | 1 529 538 |
| 8 sitios | 502 | 312 162 | 1 148 | 1.000 | 1.000 / 1.000 | 0.50 | 26 | 1 050 819 |
| 8 sitios | 503 | no llega | 387 | 0.914 | 0.959 / 0.781 | 1.00 | 23 | 1 651 589 |
| 8 sitios | 504 | 529 676 | 1 192 | 1.000 | 1.000 / 1.000 | 0.50 | 26 | 1 917 147 |
| 8 sitios | 505 | 744 621 | 1 169 | 1.000 | 1.000 / 1.000 | 0.50 | 23 | 1 804 327 |
| 8 sitios | 506 | 733 849 | 1 181 | 1.000 | 0.995 / 1.000 | 0.94 | 25 | 1 926 913 |
| 8 sitios | 507 | 425 057 | 1 135 | 1.000 | 1.000 / 0.995 | 0.50 | 28 | 1 901 834 |
| 8 sitios | 508 | no llega | 354 | 0.946 | 0.991 / 1.000 | 1.16 | 27 | 1 910 710 |
| 8 sitios | 509 | 140 440 | 1 113 | 1.000 | — | 0.50 | 26 | 983 062 |
| 32 + 32 sitios | 510 | no llega | 325 | 0.964 | 0.795 / 0.515 | 0.70 | 26 | 1 699 204 |
| 32 + 32 sitios | 511 | no llega | 504 | 0.993 | 1.000 / 1.000 | 0.50 | 23 | 1 511 906 |
| 32 + 32 sitios | 512 | 634 388 | 1 111 | 1.000 | 0.987 / 1.000 | 0.50 | 26 | 1 497 515 |
| 32 + 32 sitios | 513 | no llega | 357 | 0.880 | 0.974 / 0.819 | 1.34 | 26 | 1 996 173 |
| 32 + 32 sitios | 514 | no llega | 503 | 0.994 | 1.000 / 1.000 | 0.50 | 25 | 1 892 596 |

La tasa viva es la de los últimos 50 000 pasos del tramo fijo. La copia congelada es la del último
punto de control en el nivel 0 (la semilla 509 cumplió la racha antes del primero).

- **Ideal del juego fijo, con la entrada de DishBrain: lo alcanzan 8 de 10 vidas**, en una mediana
  de 532 514 pasos (140 440 a 744 621): 1 000 llegadas seguidas sin errar, unos 90 000 pasos sin
  un error. Con la entrada de 32 + 32 sitios, 1 de 5.
- **Ideal del mundo que evoluciona: no lo alcanza ninguna vida.** Con 8 sitios, los niveles finales
  van de 23 a 28 (mediana 25.5): la pelota va a 4.45 a 5.20 por paso y la paleta mide 6. Con 32 +
  32 sitios, de 23 a 26 (mediana 26). La tasa de golpe en vivo baja con el nivel: con 8 sitios, 0.86
  en los niveles 0 a 4, 0.70 en los 10 a 14, 0.55 en los 20 a 24 y 0.47 desde el 25.
- La paleta se mueve 1 por paso para todos. El interceptor exacto llega al nivel 30 con esa misma
  velocidad: el límite no es lo rápido que se mueve la paleta, sino anticipar dónde va a llegar la
  pelota.

**Diagnóstico** (las tres causas preinscritas):

- **Información.** Alcanza para el ideal del juego fijo: el seguidor codificado no erra en el nivel
  0. No alcanza para el nivel 30 con 8 sitios: ningún control con esa información pasa del nivel
  11, y la red llega a 23 a 28, más alto que esos controles. Con 32 + 32 sitios la información
  alcanza para un interceptor de dos cuadros (27 a 30), y la red no pasa del 26. En la variante, el
  límite no es el sensor.
- **Ruido de la política.** En los niveles altos no es la causa: la copia congelada con la acción
  de máxima probabilidad juega igual o peor que la estocástica (0.41 a 0.60 contra 0.47 a 0.58). En
  el juego fijo pesa en las vidas que no llegan a la racha. En ellas la temperatura no bajó: queda
  en 1.0 a 1.34 contra 0.50 en las que llegan. Esas vidas gastan más spikes: 1 069 y 1 215 por paso
  en las dos de 8 sitios, contra 625 a 872 en siete de las ocho que llegan. La octava, la 506, gasta
  1 148, tiene temperatura 0.94 y llega tarde, en el paso 733 849. Con ese gasto entran en deuda. La deuda baja la
  valencia y la valencia sube la temperatura de `Emocion`: más ruido, más errores y más deuda. En los
  niveles altos, la deuda llega a −720 y la temperatura a 1.5.
- **El aprendizaje en sí.** En dos vidas de 32 + 32 sitios, la copia congelada no erra, ni
  estocástica ni con la acción de máxima probabilidad, y la red viva juega a 0.993. Los errores
  salen de seguir aprendiendo. La compuerta de necesidad frena la plasticidad de las ocultas, pero el
  actor-crítico aprende en cada paso: un error de TD mueve la política aunque ya sea perfecta. En los
  niveles altos con 32 + 32 sitios, la información alcanza y la red no aprende a interceptar con dos
  cuadros: es una capacidad que la red no tiene, sin memoria de más de un paso.

**Lectura.** Con dificultad fija, la red llega al comportamiento ideal en la mayoría de las vidas
cuando se le da tiempo: medio millón de pasos de mediana. En un mundo que se acelera, llega lejos
(niveles 23 a 28 de 30, más que el seguidor exacto) pero no al ideal. Lo que falta no es la velocidad
de la paleta ni el ruido de la política. Faltan tres cosas: un sensor más fino, que con 8 sitios
pone el techo; anticipar con más de un cuadro; y dejar de perturbar una política ya aprendida, lo que
pide sujetar a la necesidad también la plasticidad del actor-crítico.

**Videos de la maestría** (`results/pong/videos/maestria/`):

- [racha_completa_8_s500.mp4](../../results/pong/videos/maestria/racha_completa_8_s500.mp4): la racha
  ideal entera de la semilla 500, re-simulada y verificada en el mismo paso (637 277), en 80 s. Tiene
  el comienzo, la mitad (golpe 500), el final hasta el golpe 1 000 y dos tramos acelerados ×3, con
  el contador de golpes seguidos.
- [maestria_8_s500_racha_ideal.mp4](../../results/pong/videos/maestria/maestria_8_s500_racha_ideal.mp4):
  los últimos 30 s de esa racha.
- [maestria_8_s500_nivel25_maximo.mp4](../../results/pong/videos/maestria/maestria_8_s500_nivel25_maximo.mp4)
  y [maestria_32_32_s510_nivel26_maximo.mp4](../../results/pong/videos/maestria/maestria_32_32_s510_nivel26_maximo.mp4):
  la llegada al nivel máximo de cada vida, con la entrada de DishBrain y con la de 32 + 32 sitios.

### 6.20 Capa rala fija en el cerebro: prueba formal

**Hipótesis y origen.** Sale de la exploración de cambios de dominio de
[8.5](08-trabajo-en-curso.md#85-líneas-exploratorias-cambios-de-dominio), concepto 4, expansión a más dimensiones. En el
banco de conjunciones, una expansión rala fija de 128 unidades con 16 activas, con solo la salida
aprendiendo, llegó a 0.9 en 2 880 presentaciones, contra 13 320 de H3c con dos ocultas que aprenden:
4.6 veces más rápido. Una expansión densa al azar del mismo tamaño no se separó de H3c, así que la
ganancia venía del código ralo y no del tamaño. Esa prueba no contó la energía de la capa.

La hipótesis: una capa rala fija entre la entrada y las ocultas del cerebro vigente vuelve separables
las conjunciones (fuente, símbolo anterior y actual) y acelera la anticipación en W4, con su energía
contada, sin dañar la vida. La predicción que podía fallar era la energía: con k activas, la capa cuesta
25 k spikes por propagación, del orden de las diferencias de balance que se miden.

**Mecanismo** (`bioelastic/dendritas/rala.py`, `CerebroTasas(rala=N, rala_activas=k)`).

- La corriente sensorial de 17 líneas pasa por N = 128 unidades fijas: a = W x, con W ~ N(0, 1/17)
  fija al azar.
- Una inhibición global deja en 1 las k unidades con mayor a y el resto en 0 (k-WTA).
- Las ocultas 32 y 32 y la salida ven el código ralo. La plasticidad no cambia: H3c en las ocultas,
  log-odds en la salida y velocidad por modo en todas las capas plásticas. El circuito lateral de la
  primera oculta ve las 129 líneas del código: 33 neuronas laterales en lugar de 5.
- Ninguna sinapsis de la capa cambia. El actor y el crítico siguen leyendo la entrada y las ocultas.
- Energía: cada unidad activa cuenta como una unidad con tasa 1, 25 spikes esperados, en cada
  propagación, al percibir y al aprender. Las sinapsis fijas no se cobran, como ninguna sinapsis que
  no cambia en el proyecto.

**Base biológica.**

- Medido: la expansión rala de los granos del cerebelo, de las células de Kenyon del cuerpo
  pedunculado de la mosca y de los granos del giro dentado. Son muchas más neuronas que entradas, y
  pocas están activas. En la mosca, la retroalimentación inhibitoria de la neurona APL mantiene ralo y
  decorrelacionado el código de las células de Kenyon; sin ella, la mosca no discrimina olores
  parecidos ([Lin et al. 2014](https://doi.org/10.1038/nn.3660)). En el giro dentado, después de
  explorar un ambiente, solo una fracción chica de los granos expresa Arc
  ([Chawla et al. 2005](https://doi.org/10.1002/hipo.20091)).
- Teoría: la idea de la recodificación expansiva viene de las teorías del cerebelo
  ([Marr 1969](https://doi.org/10.1113/jphysiol.1969.sp008820);
  [Albus 1971](https://doi.org/10.1016/0025-5564(71)90051-4)). Con pesos al azar, la expansión rala
  aumenta la separabilidad, con dos límites: amplifica el ruido de la entrada y, si la entrada tiene
  pocas dimensiones, los códigos se solapan
  ([Babadi y Sompolinsky 2014](https://doi.org/10.1016/j.neuron.2014.07.035)). Con pesos fijos, la
  conectividad rala, unas 4 entradas por grano y unas 7 por célula de Kenyon, da una dimensión casi
  óptima, y la densa solo se aprovecha con plasticidad supervisada de la entrada
  ([Litwin-Kumar et al. 2017](https://doi.org/10.1016/j.neuron.2017.01.030)).
- Diferencias con la biología, a sabiendas: la conectividad de la capa es densa, con pesos de los dos
  signos, porque es la versión que se midió en 8.5; la inhibición es un k-WTA exacto, sin dinámica.

**Preinscripción** (metadato: 2026-12-21). Criterios en `results/mundo/criterios_necesidad_ra.json`
y `results/externo/criterios_rala.json`, commiteados antes de medir (5d4da7b); tests en
`tests/test_rala.py`. Antes de preinscribir, con la grilla ya elegida, una vida de 6 000 pasos en la
semilla piloto 100 verificó el código y midió el costo.

- **W4:** 272 semillas nuevas, de la 2514 a la 2785 (de la 2242 a la 2513 son de la prueba del
  sueño). Candidato `ra`, el default vigente con la capa rala; control `vm`, el default vigente.
  - No inferioridad con los márgenes de necesidad 4: vida (ra − 0.9 vm, IC > 0, y McNemar),
    anticipación (0.03), balance neto del libro de energía de [6.15](06a-resultados-6.1-a-6.18.md#615-auditoría-del-balance-de-energía)
    (10⁻⁵) y estabilidad (95 %). La serie de actividad de la estabilidad cuenta los spikes de las
    ocultas y la salida, como antes: los de la capa, constantes por construcción, se cobran en la
    energía pero no entran en la serie.
  - Ganancia, en el primer nivel del principio de prioridad que no empate: anticipación; si empata,
    velocidad de reaprendizaje tras reglas nuevas; si empata, energía de aprender. Pasa al default
    con la no inferioridad y la ganancia; si no, se aplica la regla 6 de 2.5 antes de decidir.
- **Calibración en W4:** k activas y tasa, en las semillas piloto 100 a 119, grilla k 4, 8 y 16 y
  tasa 0.1 y 0.3, con la regla de las pruebas anteriores: mayor anticipación; empate dentro de 0.005,
  mayor vida; regla del borde en la tasa.
- **Bancos:** los tres, semillas 0 a 9, como medición, sin criterio de paso. N = 1 024 unidades en
  los tres (con la expansión de W4, 5 880 unidades, la medición no entraba en el presupuesto de CPU)
  y la misma fracción activa que en W4. La tasa se calibra como la del default, con la secuencia
  completa en las semillas piloto 100 y 101, en una grilla centrada en la tasa del default. Control:
  `h3c_lo_vm` con sus corridas de las semillas 0 a 9.

**Calibración en W4** (semillas piloto 100 a 119; `nra_calibracion.json`). Elegido k 8 de 128, una
fracción activa de 1/16, con la tasa 0.3, en el interior de lo probado:

| k activas | Tasa | Anticipación | Vida media (pasos) | Energía de la capa por paso |
|---|---|---|---|---|
| 4 | 0.1 | 0.901 | 20 084 | 1.7 × 10⁻⁴ |
| 4 | 0.3 | 0.953 | 25 362 | 1.6 × 10⁻⁴ |
| 8 | 0.1 | 0.953 | 21 933 | 3.2 × 10⁻⁴ |
| **8** | **0.3** | **0.969** | **28 648** | **3.1 × 10⁻⁴** |
| 8 | 0.9 (regla del borde) | 0.926 | 19 791 | 3.3 × 10⁻⁴ |
| 16 | 0.1 | 0.959 | 14 217 | 6.6 × 10⁻⁴ |
| 16 | 0.3 | 0.959 | 17 181 | 6.6 × 10⁻⁴ |

Con 16 activas, la de la prueba de concepto, la capa anticipa bien pero cuesta 6.6 × 10⁻⁴ por paso y
la vida cae a 17 181 pasos: la energía de la capa decide el tamaño del código.

**Resultado en W4** (272 semillas, de la 2514 a la 2785, las mismas en las dos condiciones;
`nra_veredicto.json`). El balance es el neto del libro de energía:

| Condición | Vida media (pasos) | Llegan al horizonte | Anticipación | Energía de aprender por paso | Gasto total por paso | Balance neto por paso |
|---|---|---|---|---|---|---|
| (ra) default con la capa rala, k 8 | 24 979 | 165 | 0.964 | 6.1 × 10⁻⁴ | 2.74 × 10⁻³ | −0.43 × 10⁻⁴ |
| (vm) default vigente | 28 602 | 236 | 0.950 | 4.0 × 10⁻⁴ | 2.30 × 10⁻³ | −0.39 × 10⁻⁴ |

- **No inferioridad, con los márgenes de necesidad 4:**
  - vida: **no se cumple**. ra − 0.9 vm −763 (IC [−1 792, 266]); ra − vm −3 624 (IC [−4 677, −2 570]),
    23 a 100 semillas. McNemar a favor de vm: 87 vidas en las que solo vm llega al horizonte, contra 16;
  - anticipación: se cumple, +0.014 (IC [0.011, 0.017]), mejor en 219 de 272 semillas;
  - balance por paso: **no se cumple**, por poco. ra − vm −0.40 × 10⁻⁵ (IC [−1.37, 0.57] × 10⁻⁵): el
    límite inferior queda debajo del margen de −10⁻⁵;
  - estabilidad: se cumple, 272 de 272 vidas estables en las dos. Las ocultas saturan menos: 0.035
    contra 0.067 en la última ventana.
- **Ganancia:** en el primer nivel, la anticipación (IC > 0). Tras una estación que vuelve, +0.011
  (IC [0.009, 0.013]); tras reglas nuevas, +0.011 (IC [−0.002, 0.023]). La recuperación tras reglas
  nuevas empata: mediana de Kaplan-Meier de 326 pasos contra 333 (IC por bootstrap de la diferencia
  [−16, 2]).
- **Energía.** La capa cuesta 3.2 × 10⁻⁴ por paso: 8 unidades con tasa 1 en cada percepción y en
  cada evento de aprendizaje. El circuito lateral de la primera oculta, con 33 neuronas, sube los
  spikes laterales de 75 a 109 por paso. El gasto total sube 4.5 × 10⁻⁴ por paso (IC [4.2, 4.7] ×
  10⁻⁴). Al anticipar mejor, ra apuesta más y erra menos: el ingreso sube 4.2 × 10⁻⁴ por paso
  (2.77 contra 2.35 × 10⁻³) y la penalidad baja de 0.80 a 0.61 × 10⁻⁴. No alcanza: después del destete,
  el balance neto queda en −5.7 × 10⁻⁵ por paso, contra −1.0 × 10⁻⁵ de vm. Mueren 107 vidas contra
  36, todas por energía; 24 contra 7 antes del paso 10 000.
- **Desvío de medición, sin efecto en la decisión.** La función de no inferioridad del código exige en
  toda comparación el McNemar de la supervivencia; el texto preinscrito lo pide solo para la vida.
  Con el McNemar a favor de vm, el código marca también la anticipación como no cumplida. Leída según
  el texto, solo con el IC, la anticipación se cumple. La decisión no cambia: la vida no se cumple de
  ninguna de las dos formas. El veredicto guarda las dos lecturas (`no_inferioridad` y
  `no_inferioridad_segun_el_texto`).

**Medición en los bancos** (semillas 0 a 9, pareadas, contra `h3c_lo_vm`, el default de los bancos;
diferencias en puntos, IC 95 %; `results/externo/resumen_rala.json`). N = 1 024 y k = 64, la fracción
activa de W4. Tasas calibradas: 0.003 en `pmnist_agem`, 0.03 en `pmnist_hlop` y 0.03 en `smnist_mir`.
En cada banco, la regla eligió la única tasa con el acierto final cerca del mejor; en `pmnist_hlop`,
62.1 % con 0.03, 57.8 % con 0.1, 47.2 % con 0.3 y 49.7 % con 0.01.

| Banco | Acierto final, ra y default (%) | Diferencia | Acierto en línea, ra y default (%) | Diferencia | Olvido, diferencia | Acierto justo después de cada tarea, ra y default (%) | Spikes por inferencia, ra y default |
|---|---|---|---|---|---|---|---|
| `pmnist_agem` | 48.2 y 63.3 | −15.1 [−16.2, −13.9] | 48.3 y 80.5 | −32.3 [−33.1, −31.5] | −6.7 [−8.2, −5.3] | 66.8 y 88.6 | 3 777 y 2 569 |
| `pmnist_hlop` | 60.8 y 72.1 | −11.3 [−12.5, −10.0] | 61.8 y 84.9 | −23.1 [−23.4, −22.8] | −0.8 [−2.3, 0.8] | 78.8 y 90.7 | 7 746 y 7 266 |
| `smnist_mir` | 35.1 y 37.5 | −2.5 [−6.9, 2.0] | 20.7 y 42.1 | −21.4 [−23.6, −19.3] | −47.0 [−53.7, −40.3] | 41.5 y 81.8 | 5 105 y 3 812 |

- En imágenes, la capa rala fija aprende menos dentro de cada tarea: el acierto en línea cae de 21 a
  32 puntos en los tres bancos, y en los permutados ninguna tarea llega a 0.9. Interpretación, sin
  aislar: el código binario de 64 unidades sobre una proyección al azar de los píxeles, sin centrar,
  pierde información que las ocultas no recuperan. Es el límite que anticipa la teoría para entradas
  de pocas dimensiones efectivas (Babadi y Sompolinsky 2014), con una expansión de solo 1.3 veces los
  píxeles.
- En el dividido por clases el olvido baja de 55.3 a 8.4 %, pero porque cada tarea se aprende poco
  (41.5 % justo después de aprenderla, contra 81.8 %): el acierto final empata.
- En los permutados olvida algo menos (−6.7 puntos en el de A-GEM, empate en el de HLOP), pero
  aprende tanto menos que el acierto final cae 15.1 y 11.3 puntos. Los spikes por inferencia suben:
  la capa agrega 64 unidades con tasa 1 a cada inferencia.
- Los bancos no tenían criterio de paso y no cambian la decisión; confirman que el costo de la capa
  no se paga en imágenes con esta versión.

**Regla 6: la prueba mide lo que dice.** Antes de decidir se verificó:

- el mundo: el control, el default vigente, reproduce sus cifras de 6.14 con otras semillas (vida
  28 602 contra 28 794; anticipación 0.950 contra 0.952);
- el código: con el código fusionado, una vida de cada condición se repite idéntica; los tests
  verifican que quedan k activas, que cada propagación cobra 25 spikes por unidad activa al percibir y
  al aprender, y que la serie de la estabilidad no cuenta la capa;
- la cuenta de energía: la preinscrita. 8 unidades por 25 spikes por 1.6 propagaciones por paso dan
  3.2 × 10⁻⁴; medido, 3.18 × 10⁻⁴;
- la causa de la pérdida de vida: la energía. Todas las muertes son por energía, y el balance después
  del destete es 4.7 × 10⁻⁵ peor por paso.

**Decisión.** La capa rala no pasa al default.

- Por los criterios preinscritos: gana en anticipación, pero no cumple la no inferioridad de la vida
  ni la del balance.
- Por la regla 8 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas), que entra si gana en una prueba
  válida y no empeora la vida ni la anticipación en W4: gana en una prueba válida, W4, y no empeora la
  anticipación, pero empeora la vida. Tampoco entra.
- Por la regla 6, no se borra: queda como candidata fuera del default, con tests
  (`CerebroTasas(rala=128, rala_activas=8)`).
- La hipótesis de 8.5 se confirma en parte: la expansión rala acelera y mejora la anticipación también
  dentro del cerebro vigente, que ya anticipa 0.95. Pero el costo que la prueba de concepto no contó
  es más grande que lo que la mejora devuelve en energía. La calibración ya lo mostraba: con 16
  activas, las de 8.5, la vida cae a 17 181 pasos.

### 6.21 Batería de juegos: Breakout, MountainCar y CartPole

Criterios en `experiments/bateria_criterios.json`, preinscritos antes de medir (1f03cec), con las
elecciones de calibración hechas en las semillas piloto 100 a 102. Banco en `experiments/exp_bateria.py`,
mundos en `bioelastic/mundo/breakout.py`, `montana.py` y `carro.py`, agente en `juegos.py`, RL en
`rl_juegos.py`, tests en `tests/test_bateria.py` y resultados en `results/juegos/`. Es una medición: la
red no cambió. Metadato: 2026-12-22. La batería de juegos es otra cosa que la batería de comparación de la
línea de base ([9.2](09-comparacion-externa.md#92-línea-de-base-batería-de-comparación)).

**Para qué.** Medir cada mejora futura, sobre todo de velocidad de aprendizaje, contra externos y contra
las versiones pasadas de la propia red, en juegos que ponen a prueba capacidades distintas de Pong
([6.19](#619-pong-banco-de-vida-real)):

- **Breakout de MinAtar** ([Young y Tian 2019](https://arxiv.org/abs/1903.03176)): el golpe de la
  paleta ocurre varios pasos antes de que la pelota rompa un ladrillo (asignación de crédito
  diferida), y la mejor estrategia, abrir un túnel y dejar la pelota entre el techo y los ladrillos,
  hay que descubrirla.
- **MountainCar de Gymnasium**, con acciones discretas: el premio es escaso. Al azar, el auto casi
  nunca llega a la cima en 200 pasos, y para llegar hay que alejarse primero de la meta para tomar
  impulso. Pone a prueba la exploración.
- **CartPole de Gymnasium**, como chequeo rápido: equilibrio inestable con microcorrecciones.

**Lo que dice la literatura, en los dos sentidos** (regla 7 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas)):

- En MinAtar, DQN mejora más rápido al principio y el actor-crítico en línea con trazas, AC(λ), lo
  supera a la larga. Sin repetición de experiencia, DQN queda muy abajo: en Breakout, 4.3 ladrillos
  por episodio contra 10.1 a los 5 millones de pasos, en la figura 3 de Young y Tian. Los métodos en
  línea modernos, sin repetición, quedan en 6 a 13 ladrillos a los 5 millones
  ([Nilaksh et al. 2026](https://arxiv.org/abs/2602.09396), tabla 7; [Elsayed, Vasan y Mahmood 2024](https://arxiv.org/abs/2410.14606)).
- En MountainCar, DQN tarda al menos 100 episodios en empezar a progresar y falla en algunas corridas
  ([Gou y Liu 2019](https://arxiv.org/abs/1903.09295)). PPO no aprende con el premio escaso sin
  moldear la recompensa ([Chevtchenko et al. 2023](https://arxiv.org/abs/2307.02947)), que con una
  red de spikes y TD llega al nivel de un actor-crítico tabular. Con inferencia activa, el agente llega
  en el primer episodio de la versión continua, pero con un modelo del mundo y planificación por
  entropía cruzada ([Tschantz et al. 2020](https://arxiv.org/abs/2002.12636)). En la «cápsula» de
  [Daniel Noel et al. 2021](https://arxiv.org/abs/2106.02390), el término de información solo alcanza y
  el de la recompensa solo casi nunca llega. La solución clásica sin modelo es la codificación gruesa
  ([Sutton 1996](http://incompleteideas.net/papers/sutton-96.pdf))
  con valores iniciales optimistas: lo no visitado vale más que lo visitado, y eso dirige la
  exploración.
- Codificación biológica de un estado continuo: células de lugar ([O'Keefe y Dostrovsky 1971](https://doi.org/10.1016/0006-8993(71)90358-1)),
  campos receptivos gaussianos y códigos de población ([Pouget, Dayan y Zemel 2000](https://doi.org/10.1038/35039062);
  [Bohte, Kok y La Poutré 2002](https://doi.org/10.1016/S0925-2312(01)00658-0)). Con células de lugar y TD, el actor-crítico resuelve el laberinto
  acuático ([Foster, Morris y Dayan 2000](https://doi.org/10.1002/(SICI)1098-1063(2000)10:1%3C1::AID-HIPO1%3E3.0.CO;2-1);
  [Frémaux, Sprekeler y Gerstner 2013](https://doi.org/10.1371/journal.pcbi.1003024)).
- Analogías de control y de señales. La codificación gruesa es el CMAC de Albus (1975), un modelo del
  cerebelo. La referencia de MountainCar es el control por energía: empujar en el sentido de la
  velocidad suma energía mecánica, como el balanceo de un péndulo ([Åström y Furuta 2000](https://doi.org/10.1016/S0005-1098(99)00140-5)).
  La de CartPole es un control proporcional y derivativo.

**Diseño.** Cada juego es un mundo con la economía de energía de Pong y W4. La energía la escribe solo
el mundo: el paso, los spikes y las sinapsis cambiadas cuestan, y el premio del juego da energía. La
reserva se llena en 0.7. No hay muerte: la energía puede quedar en deuda. Los episodios se suceden en
una misma vida, sin reiniciar el cerebro, que no recibe la señal de fin de episodio: solo la energía.

| Juego | Premio y costo en energía | Vida | Semillas de medición | Umbral |
|---|---|---|---|---|
| Breakout | +0.05 por ladrillo; −0.1 al perder la pelota | 200 000 pasos | 0 a 29 | 3 ladrillos por episodio |
| MountainCar | +0.3 al llegar a la cima; cada paso cuesta | 100 000 pasos | 0 a 19 | −160 |
| CartPole | +0.002 por paso en pie; −0.1 al caer | 50 000 pasos | 0 a 9 | 110 pasos |

El umbral de cada juego es el punto de equilibrio de la energía de la red: con ese rendimiento, la vida
se sostiene. En Breakout, con unos 12 pasos por ladrillo y 0.0014 de gasto por paso, el episodio paga
lo que cuesta con unos 3 ladrillos.

**Qué información recibe cada sistema.** La red recibe vectores, no píxeles, y sus acciones son
discretas:

- **Breakout:** la grilla de MinAtar decodificada en las posiciones de sus objetos y pasada a
  códigos de lugar. La columna de la pelota relativa a la paleta, en 19 sitios, lleva la cercanía
  vertical como código de tasa, como en DishBrain y en Pong. Recibe además la fila y la columna de la
  pelota, la columna de la paleta, el desplazamiento de la pelota en el último paso (pelota menos
  rastro), los ladrillos por columna y la copia eferente. Anticipa la dirección diagonal de la pelota.
  Las acciones son pegajosas con probabilidad 0.1, como en MinAtar, y se usa el conjunto mínimo de 3
  acciones.
- **MountainCar:** un código de población de 9 × 9 células de lugar gaussianas en el plano de fase y
  la copia eferente. Anticipa el cuadrante del plano de fase.
- **CartPole:** 11 campos gaussianos por variable del estado. Anticipa el cuadrante del péndulo.

El DQN y el AC(λ) chicos reciben el mismo vector, con la recompensa publicada del juego y el fin del
episodio como estado terminal, y aprenden con retropropagación. Siguen los ejemplos `dqn.py` y
`AC_lambda.py` de MinAtar, con una capa densa de 128 en lugar de la convolución. Los hiperparámetros
salen de las semillas piloto, con un punto más allá del borde de cada grilla antes de elegir. Las
cifras publicadas de Breakout usan la grilla completa, que trae la posición exacta de cada ladrillo,
con una red convolucional y 6 acciones.

**Comparaciones.** Con la regla simétrica de Pong, pareada por semilla, con IC 95 % y McNemar, y con
la regla de prioridad. (1) Mejor aprendizaje: el retorno medio de los últimos 100 episodios de la vida,
la métrica de MinAtar, con «llega al umbral» como resultado binario. (2) Más rápido: los pasos hasta
el umbral. (3) Menos energía: spikes por paso, solo entre versiones de la red. Se compara el default
contra las dos versiones pasadas (salida H3c sin modos y log-odds sin modos), contra el DQN y el AC(λ)
con el mismo presupuesto de pasos y contra el azar.

**Breakout: resultados** (`results/juegos/breakout/medicion/resumen.json`, 30 semillas). Ladrillos
por episodio, media de los últimos 100 episodios de la vida, con IC 95 %:

| Sistema | A los 100 000 pasos | A los 200 000 pasos | Vidas que llegan a 3 | Pasos hasta 3 | Spikes por paso |
|---|---|---|---|---|---|
| Red actual (default) | 3.98 | 4.68 [3.23, 6.12] | 16 de 30 | 130 449 | 902 |
| Salida H3c sin modos | 3.32 | 3.98 [2.91, 5.05] | 16 de 30 | 139 651 | 979 |
| Log-odds sin modos | 3.86 | 4.39 [3.25, 5.52] | 20 de 30 | 131 257 | 972 |
| DQN chico | 5.27 | 5.41 [5.25, 5.56] | 30 de 30 | 20 155 | — |
| AC(λ) chico | 11.43 | 16.09 [14.89, 17.29] | 30 de 30 | 29 313 | — |
| Azar | 0.38 | 0.39 [0.37, 0.42] | 0 de 30 | — | — |
| Seguidor (sin aprendizaje) | — | 8.34 | — | — | — |
| Interceptor (sin aprendizaje) | — | 7.13 | — | — | — |

Los pasos hasta el umbral cuentan 200 000 cuando la vida no llega.

Veredictos con la regla de prioridad, preinscritos:

| Comparación | Veredicto | Nivel que decide | Diferencia (IC 95 %) | McNemar |
|---|---|---|---|---|
| Default contra H3c sin modos | gana | 3, energía | −77 spikes por paso [−123, −31]; empatan el retorno (+0.70 [−1.19, 2.58]) y la rapidez | 6 contra 6 |
| Default contra log-odds sin modos | gana | 3, energía | −70 spikes por paso [−117, −22]; empatan el retorno (+0.29 [−1.40, 1.99]) y la rapidez | 3 contra 7 |
| Default contra DQN | pierde | 2, rapidez | −110 294 pasos hasta el umbral [−137 892, −82 696]; empatan el retorno (−0.73 [−2.16, 0.70]) | 0 contra 14 |
| Default contra AC(λ) | pierde | 1, aprendizaje | −11.41 ladrillos [−13.15, −9.68] | 0 contra 14 |
| Default contra azar | gana | 1, aprendizaje | +4.28 ladrillos [2.84, 5.72] | 16 contra 0 |

Frente a lo publicado (Young y Tian 2019, figura 3, con la grilla completa y una red convolucional),
el default queda **a la par** del DQN (4.4 y 6.0 a los 100 000 y 200 000 pasos) y del AC(0.8) (3.6 y
5.1). El IC del default contiene las cuatro cifras. El DQN chico de este banco, con la misma entrada
vectorial, da 5.3 y 5.4, cerca del publicado. El AC(λ) chico da 11.4 y 16.1, tres veces el AC(0.8)
publicado a los 200 000 pasos y por encima de su cifra final a los 5 millones (17.7) al cabo de 200 000:
la entrada vectorial, con la columna de la pelota relativa a la paleta, le simplifica la tarea.

**Lectura.**

- El default aprende Breakout y se sostiene en la mitad de las vidas: 16 de 30 llegan al punto de
  equilibrio de la energía.
- El retorno es bimodal en las tres versiones de la red. Hay un grupo que aprende a seguir la pelota:
  8 vidas del default terminan entre 9.6 y 12.8 ladrillos, contra 5 de H3c y 7 de log-odds. El resto
  queda entre 1.2 y 3.5. Seis vidas del default quedan entre 1.2 y 1.4; en H3c ninguna baja de 2.1, y
  en log-odds solo una, en 1.3.
- El default no aprende mejor ni más rápido que las versiones pasadas, y gasta 7 a 8 % menos spikes.
- Contra el RL con la misma entrada: en las 8 vidas que aprenden, el default llega a 5.1 ladrillos a
  los 50 000 pasos, 9.4 a los 100 000 y 10.8 a los 200 000. El AC(λ) llega a 8.4, 11.4 y 16.1, y lo
  hace en las 30 vidas.
- La deuda de energía es grande: la energía final media del default es −268. El cerebro vive casi
  toda la vida con la compuerta abierta por hambre.

**MountainCar: resultados** (`results/juegos/montana/medicion/resumen.json`, 20 semillas, premio
escaso). Retorno medio de los últimos 100 episodios, con −200 si nunca llega:

| Sistema | Retorno final (IC 95 %) | Vidas que llegan a −160 | Vidas con alguna llegada | Llegadas por episodio | En los últimos 10 000 pasos |
|---|---|---|---|---|---|
| Red actual (default) | −199.9 [−200.1, −199.8] | 0 de 20 | 1 de 20 (5 llegadas) | 0.001 | 0.00 |
| Salida H3c sin modos | −181.9 [−196.4, −167.5] | 5 de 20 | 8 de 20 | 0.102 | 0.27 |
| Log-odds sin modos | −190.2 [−199.0, −181.4] | 2 de 20 | 9 de 20 | 0.054 | 0.20 |
| DQN chico | −142.3 [−146.5, −138.1] | 19 de 20 | 20 de 20 | 0.703 | 0.95 |
| AC(λ) chico | −200.0 | 0 de 20 | 4 de 20 (1 llegada cada una) | 0.000 | 0.00 |
| Azar | −200.0 | 0 de 20 | 0 de 20 | 0 | 0 |
| Control por energía (bombeo) | −129.0 | 20 de 20 | 20 de 20 | 1 | 1 |

Veredictos: el default **pierde** contra la salida H3c sin modos (−18.0 de retorno, IC [−32.5, −3.5];
0 contra 5 en McNemar) y contra log-odds sin modos (−9.8, IC [−18.6, −1.0]; 0 contra 2), en el nivel 1.
**Pierde** contra DQN (−57.7, IC [−61.8, −53.5]; 0 contra 19). **Empata** con el AC(λ) y con el azar:
ninguno llega al umbral ni lo cruza más rápido. El DQN llega a la cima por primera vez en el episodio 94
de media (IC [77, 111]), como en la literatura, donde tarda al menos 100 episodios en empezar.

**Lectura.** Con el premio escaso, el default no explora: en 20 vidas de 500 episodios llega a la cima
en una sola, 5 veces. Las dos versiones pasadas sí empiezan a encontrar la cima en la segunda mitad de
la vida, en 8 y 9 de 20 vidas, y su curva de llegadas sigue subiendo al final (0.27 y 0.20 por
episodio en los últimos 10 000 pasos). Es la primera prueba en que el default queda debajo de sus
versiones pasadas en aprendizaje. La causa no está aislada: lo que separa al default de las versiones
pasadas es la velocidad por modo y la tasa 0.3. El AC(λ), en política y sin repetición, tampoco
explora. El DQN explora con épsilon y repite la experiencia de las pocas llegadas. La compuerta g3
abre o cierra la plasticidad, pero no mueve la acción: no hay en el cerebro una exploración dirigida
por la necesidad de información.

**CartPole: resultados** (`results/juegos/carro/medicion/resumen.json`, 10 semillas, chequeo rápido).
Pasos en pie por episodio, media de los últimos 100 episodios a los 50 000 pasos:

| Sistema | Final (IC 95 %) | Pasos hasta 110 | Episodios que llegan a 500 | Spikes por paso |
|---|---|---|---|---|
| Red actual (default) | 415.5 [386.8, 444.1] | 15 354 | 26 % | 740 |
| Salida H3c sin modos | 386.1 [329.9, 442.2] | 13 343 | 22 % | 783 |
| Log-odds sin modos | 380.0 [335.5, 424.5] | 14 881 | 19 % | 793 |
| DQN chico | 158.1 [126.4, 189.8] | 16 240 | 1 % | — |
| AC(λ) chico | 272.8 [250.9, 294.7] | 13 062 | 8 % | — |
| Azar | 22.3 | — | 0 % | — |
| Control PD | 500 | — | 100 % | — |

Veredictos: el default **gana** a DQN (+257.4 pasos, IC [225.8, 288.9]), al AC(λ) (+142.7, IC [104.4,
180.9]) y al azar. Contra la salida H3c sin modos, el final empata (+29.4, IC [−34.9, 93.7]) y
**pierde** en rapidez (−2 011 pasos hasta el umbral, IC [−3 350, −672]). Con log-odds sin modos,
**empata** en los tres niveles. En el control fino, a esta escala de pasos, la red aprende más que el
RL con la misma entrada; ninguna vida del default llega todavía al «resuelto» de CartPole-v1 (475).

**Diagnóstico con moldeado en MountainCar** (descriptivo, fuera de la medición). Separa la exploración
del control: el mismo mundo paga además el acercamiento a la meta, con moldeado basado en potencial
([Ng, Harada y Russell 1999](https://mlanthology.org/icml/1999/ng1999icml-policy/)).
El potencial es la energía mecánica del auto, normalizada entre el fondo del valle en reposo (0) y la
meta en reposo (1). El pago es k = 0.3 por unidad, el mismo que llegar. Se paga el empujón en el
sentido de la velocidad, que es el balanceo de ida y vuelta, y un ciclo no deja ganancia: la trampa de
la bicicleta que daba vueltas cobrando el premio de acercarse
(Randløv y Alstrøm 1998, ICML).
Corre al final de la cola, en las semillas piloto 100 a 104, con las tres versiones de la red y sin
RL. Resultado: pendiente.

**Diagnósticos pedidos por la revisión externa** (descriptivos, semillas piloto; `results/juegos/diagnosticos_revision.json`):

- **Breakout: por qué el seguidor sin aprendizaje (8.34) supera al interceptor (7.13).** Pérdidas de
  la pelota por cada 10 000 pasos, semillas 100 a 109, 50 000 pasos:

  | Control | Con acciones pegajosas 0.1 (MinAtar) | Sin acciones pegajosas |
  |---|---|---|
  | Seguidor de la columna de la pelota | 101.4 | 0 |
  | Interceptor (predice la llegada sin ver los ladrillos) | 121.2 | 125.0 |
  | Planificador con los ladrillos exactos | 0.9 | 0 |
  | Planificador con la información de un paso de la red | 5.1 | 0 |

  El interceptor pierde igual con y sin acciones pegajosas: predice la llegada como si no hubiera
  ladrillos, y después de un rebote en un ladrillo va a una columna equivocada. El seguidor no pierde
  nunca sin acciones pegajosas, porque la paleta se mueve de costado tan rápido como la pelota (una
  celda por paso): seguir la columna actual alcanza. Solo pierde cuando una acción pegajosa lo atrasa
  un paso. La velocidad de la paleta no limita en Breakout de MinAtar. Con las acciones pegajosas, no
  perder exige anticipar la llegada con los ladrillos, como el planificador.
- **CartPole: DQN y AC(λ) no colapsan.** Media móvil de 100 episodios a los 10 000, 20 000, 30 000,
  40 000 y 50 000 pasos, 10 semillas de medición:

  | Sistema | 10 000 | 20 000 | 30 000 | 40 000 | 50 000 | Vidas con el final debajo del 85 % de su mejor ventana |
  |---|---|---|---|---|---|---|
  | Red actual (default) | 115 | 196 | 290 | 373 | 415 | 0 de 10 |
  | AC(λ) | 87 | 148 | 179 | 229 | 273 | 1 de 10 (0.82) |
  | DQN | 61 | 134 | 134 | 142 | 158 | 5 de 10 (0.67 a 0.85) |

  El AC(λ) sigue subiendo a los 50 000 pasos: aprende más lento, no olvida. El DQN es inestable en 5
  de 10 vidas, sin colapso total. Con épsilon final 0.01 en lugar de 0.1, en las semillas piloto 100
  a 102, sube de 168 a 193: el ruido de exploración explica una parte chica.

**Videos** (480 px, 30 cuadros por segundo; Breakout a 10 pasos por segundo, MountainCar y CartPole a
30). Cada rótulo lleva la red, la versión del código, la configuración, la semilla y su tipo, el paso
de vida, la energía, el episodio, las métricas del juego en la ventana y la autoría. Semilla de
medición 0:

- Breakout, la red actual: [inicio](../../results/juegos/breakout/videos/breakout_default_s0_v0.mp4),
  [un cuarto](../../results/juegos/breakout/videos/breakout_default_s0_v1.mp4),
  [mitad](../../results/juegos/breakout/videos/breakout_default_s0_v2.mp4) y
  [final](../../results/juegos/breakout/videos/breakout_default_s0_v3.mp4) de la vida, 30 s cada uno; y
  [evolucion](../../results/juegos/breakout/videos/breakout_default_s0_evolucion.mp4), 10 s de cada momento.
- [Breakout, comparación](../../results/juegos/breakout/videos/breakout_comparacion_s0.mp4): la red actual,
  la salida H3c sin modos y el AC(λ), lado a lado, en los mismos pasos.
- MountainCar, la red actual: [inicio](../../results/juegos/montana/videos/montana_default_s0_v0.mp4),
  [un cuarto](../../results/juegos/montana/videos/montana_default_s0_v1.mp4),
  [mitad](../../results/juegos/montana/videos/montana_default_s0_v2.mp4),
  [final](../../results/juegos/montana/videos/montana_default_s0_v3.mp4) y
  [evolucion](../../results/juegos/montana/videos/montana_default_s0_evolucion.mp4), con el plano de fase
  del episodio abajo.
- [MountainCar, comparación](../../results/juegos/montana/videos/montana_comparacion_s0.mp4): la red actual,
  la salida H3c sin modos y el DQN.
- CartPole, la red actual: [inicio](../../results/juegos/carro/videos/carro_default_s0_v0.mp4),
  [un cuarto](../../results/juegos/carro/videos/carro_default_s0_v1.mp4),
  [mitad](../../results/juegos/carro/videos/carro_default_s0_v2.mp4),
  [final](../../results/juegos/carro/videos/carro_default_s0_v3.mp4) y
  [evolucion](../../results/juegos/carro/videos/carro_default_s0_evolucion.mp4).
- [CartPole, comparación](../../results/juegos/carro/videos/carro_comparacion_s0.mp4): la red actual, la
  salida H3c sin modos y el DQN.

Los registros de los que salen los videos quedan en `results/juegos/<juego>/videos/registros/`, y
`experiments/juegos_video.py`, que generaliza `pong_video.py`, los dibuja sin repetir la simulación.

**Desvíos.** La máquina se reinició durante la medición de Breakout (semilla 23). La cola se retomó
desde la caché por semilla, sin cambios de código ni de protocolo.

**Limitaciones.** Las cifras publicadas de Breakout se leyeron de un gráfico, con un error del orden
de 0.3 ladrillos, y usan otra información (la grilla completa), otro modelo (convolucional) y 6
acciones. El RL tiene una capa oculta de 128 y hiperparámetros elegidos en 3 semillas piloto. La red
no paga energía por moverse. Sin muerte, la economía es una regla distinta de la de W4. MountainCar
y CartPole tienen 20 y 10 semillas, menos que Breakout.

### 6.22 Breakout: prueba de maestría

Criterios en `experiments/bateria_criterios.json`, clave `maestria`, preinscritos con la batería
(1f03cec). Banco en `experiments/exp_maestria.py` y resultados en `results/juegos/breakout/maestria/`.
Metadato: 2026-12-22.

**Pregunta.** ¿Llega la red al comportamiento ideal si se le da todo el tiempo que necesite? La
velocidad se estudia aparte. Vidas de hasta 3 millones de pasos, o hasta cumplir el ideal, en 10
semillas de medición nuevas, de la 30 a la 39.

**El ideal, definido antes de correr.** Se juzga en ventanas de 50 000 pasos:

- **M1, no perder la pelota.** Con acciones pegajosas 0.1, ningún control llega a cero pérdidas:
  cuando la acción se repite en el último paso, la paleta no llega. El umbral es el peor de un control
  programado con la misma información de un paso que la red, 6.4 pérdidas por cada 10 000 pasos. Ese
  control simula el juego con los ladrillos por columna y la dirección de la pelota inferida de la
  pelota y el rastro. Aparte se informa el M1 absoluto, 1.3, el peor del control que usa el estado
  interno exacto del juego.
- **M2, romper el muro entero.** Al menos un muro limpiado en la ventana. En MinAtar, el muro se
  repone cuando la pelota llega a la fila de la paleta con el muro vacío (`breakout.py`, rama
  `new_y == 9`).
- **M3, eficiencia.** Al menos 0.98 ladrillos por golpe de paleta, el menor de ese control. Atrapar la
  pelota sin estrategia da casi 1 ladrillo por golpe; el túnel, que deja la pelota rebotando entre el
  techo y los ladrillos, da más.
- **Maestría:** M1, M2 y M3 en una misma ventana. La vida termina al cumplirla.

**Referencias**, medidas en las semillas piloto 100 a 109 (`referencias_controles.json`):

| Control | Pérdidas por 10 000 pasos | Ladrillos por golpe | Ladrillos por paso | Muros por 10 000 pasos |
|---|---|---|---|---|
| Con el estado exacto del juego | 0.9 (0.6 a 1.3) | 0.994 | 0.083 | 27.2 |
| Con la información de la red y la dirección anterior | 1.04 (0.7 a 1.6) | 0.993 | 0.082 | 27.1 |
| Con la información de un paso, como la red | 5.04 (4.1 a 6.4) | 0.990 | 0.082 | 25.9 |
| Seguidor de la columna de la pelota | 100.8 | 1.000 | 0.085 | 4.4 |

La entrada de la red alcanza para casi no perder la pelota si se recuerda la dirección del paso
anterior. Con un solo paso, la dirección queda ambigua tras algunos rebotes en un ladrillo; el control
la acierta el 98.7 % de los pasos y pierde 5 veces más. La red no tiene recurrencia: su ideal
alcanzable con esta entrada es el del control de un paso. El DQN publicado rompe 10.1 ladrillos por
episodio a los 5 millones de pasos: pierde la pelota cada unos 10 ladrillos.

**Registro y diagnóstico.** Por bloque de 10 000 pasos se guardan las pérdidas, los ladrillos, los
golpes de paleta, los ladrillos rotos desde arriba (la firma del túnel), los muros limpiados, la
temperatura y la entropía de la política, la energía y los spikes. Cada 250 000 pasos se evalúa una
copia congelada de la red, sin plasticidad y con temperatura 0.05, durante 10 000 pasos en otra
semilla del mundo. Si una vida no cumple al tope, se separan tres causas: el ruido de la política (la
copia casi determinista cumple M1 o pierde menos de la mitad), la información de entrada (resuelta
arriba con los controles) y la asignación de crédito diferida, que queda como causa si las otras dos
no explican la falla. El AC(λ) con la misma entrada, semillas 30 a 34, es la referencia de que la
tarea se puede aprender con esa entrada por retropropagación.

**Estado: en curso.** La prueba corre después de la medición preinscrita, con un proceso; cada vida
del default toma alrededor de una hora por cada millón de pasos. El control con la información de un
paso cumple el ideal en las 10 semillas, entre 50 000 y 100 000 pasos. Las vidas de la red que
empezaron después de fusionar main usan ese código. Su dinámica es idéntica a la de 1f03cec: una vida
de 3 000 pasos de Breakout y de MountainCar da el mismo resultado, bit a bit, con los dos códigos.

### 6.23 Sueño por necesidad: etapa 5, novena prueba

**Problema.** Nadie aprende porque sí, y tampoco duerme porque sí. En [6.18](06a-resultados-6.1-a-6.18.md#618-sueño-con-salida-en-log-odds-y-sueño-en-w4-etapa-5-octava-prueba) la presión de
sueño suma el error de anticipación de cada muestra aprendida. Con 10 clases ese error no baja de
0.3, así que la red duerme por tiempo despierto, haya o no olvido. En W4, que no olvida, dormir costó
1 982 pasos de vida y 0.039 de anticipación. Esta prueba busca una señal de necesidad que el
organismo detecte solo: en W4 casi no dormiría, y en los bancos dormiría y protegería lo aprendido.
El relevamiento está en [3.7](03-fundamentos-biologicos.md#37-sueño-y-reorganización). Se mide contra el default vigente, con
la velocidad por modo ([6.14](06a-resultados-6.1-a-6.18.md#614-velocidad-propia-por-modo-local-prueba-formal)), y se decide con
la regla 8 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas).

**Diagnóstico previo: por qué el sueño bajó la anticipación en W4.** Código en
`experiments/diag_sueno_w4.py` y resultados en `results/mundo/necesidad_sn/diag/`. Se usaron 10
semillas piloto, de la 100 a la 109, y dos condiciones con el sueño de 6.18 (umbral 30, r 0.5): `su`,
con el default de 6.18 (lo, sin la velocidad por modo), y `vsu`, con el default vigente. En cada
sueño se mide el acierto de la red en las entradas reales de la estación vigente: los 12 pares del
ciclo de cada fuente que paga. El mismo sueño se repite, sobre copias de la red al dormirse, con
otros contenidos (diferencias en puntos, media y error estándar sobre los sueños):

| Contenido del repaso | `su`: estación vigente (1 572 sueños) | `su`: la otra estación | `vsu`: estación vigente (1 417 sueños) | `vsu`: la otra estación |
|---|---|---|---|---|
| El del sueño (generado) | −5.3 (0.4) | −0.8 (0.3) | −4.0 (0.2) | −1.8 (0.2) |
| Generado y proyectado a un código válido por grupo sensorial | −8.5 (0.4) | −2.9 (0.4) | −8.2 (0.3) | −6.0 (0.3) |
| Solo las asambleas del contexto vigente del hipocampo | −5.3 (0.4) | −1.3 (0.3) | −3.8 (0.2) | −1.9 (0.2) |
| El del sueño, con la traza sin la velocidad por modo | — | — | −32.4 (0.5) | −22.9 (0.5) |
| Entradas reales de la estación vigente, con su símbolo siguiente | +5.7 (0.3) | +0.8 (0.3) | +2.1 (0.2) | −0.4 (0.1) |

- **Causa principal: el contenido del repaso enseña conjunciones falsas.** La regla de W4 es de orden
  2: el símbolo siguiente depende de la conjunción de fuente, símbolo anterior, símbolo actual y
  estación. El modelo de factores de cada asamblea, una gaussiana por clase, guarda la media y las
  covarianzas de a pares, y sus muestras mezclan las partes de conjunciones distintas. Solo el
  22 % de las muestras generadas son códigos válidos, y el 33 % mezcla las dos estaciones. Cada
  sueño baja el acierto en lo vigente, mientras que repasar lo real lo subiría. No es la mezcla de
  códigos: proyectarlos a códigos válidos empeora, porque la conjunción sigue siendo falsa y queda
  más nítida. Tampoco son los contextos viejos del hipocampo: con solo el vigente pasa lo mismo.
- **Costo del tiempo dormido.** Dormida, la red no percibe y su predicción queda congelada; W4 cuenta
  esas predicciones. En `su`, el 2.0 % de las predicciones se hace dormida, con acierto 0.20 contra
  0.77 despierta: 0.011 de anticipación. En `vsu`, el 0.9 %, con 0.19 contra 0.95: 0.007 de los
  0.013 que pierde `vsu` contra el default en las mismas semillas (0.939 contra 0.952).
- **Velocidad por modo: correcta.** Dormida, la red usa la traza de los modos sin actualizar sus
  estadísticas, como dice el código fusionado. Sin esa traza, con la tasa 0.3 del default, cada
  sueño cuesta 32 puntos: la traza frenada es necesaria. Se corrigieron dos defectos menores:
  - los spikes laterales de la traza dormida no se cobraban;
  - en la red del banco, `RedTasas` sí actualizaba las estadísticas de los modos al dormir.

  Ninguna medición anterior combinaba el sueño con la velocidad por modo.
- **Lo que no se arregla en esta prueba.** El defecto es de representación: una gaussiana por clase no
  puede guardar conjunciones. Arreglarlo es una pieza nueva, un hipocampo conjuntivo que separe
  patrones, con su propia prueba. Esta prueba ataca la otra mitad: no dormir cuando no hace falta, y
  no repasar memorias que la corteza no reconoce como reales.

**Mecanismo** (`bioelastic/dendritas/repaso.py`, `VigilanciaOlvido` y `SuenoPorNecesidad`; en
`CerebroTasas(sueno={"theta_on": ...})` y en la red del banco, `h3c_lo_vm_sn`). El hipocampo es el
de [6.13](06a-resultados-6.1-a-6.18.md#613-sueño-con-repaso-generativo-etapa-5-sexta-prueba); cambia lo que dispara el sueño.

- **Reloj.** Cada 100 muestras aprendidas en vigilia, es decir, eventos de plasticidad, el cerebro
  se sondea a sí mismo. Sin aprendizaje no puede haber interferencia.
- **Sonda.** El hipocampo genera 8 muestras de una asamblea; la corteza, sin plasticidad, da su error
  de anticipación 1 − p(clase). Una asamblea es presente si se observó en las últimas 100 muestras de
  vigilia y ausente si no.
  - En cada sonda se refresca la referencia de una presente al azar: su error mientras se la ve.
  - Se sondean hasta 16 ausentes al azar: su error actual, con media móvil de 0.5.
- **Necesidad.** N es la media, sobre las ausentes sondeadas, de max(0, error − referencia): cuánto
  se olvidó lo que no se está viendo. Lo presente no cuenta: lo reaprende la vigilia.
- **Disparo de Schmitt.** Duerme si N ≥ θ_on. Despierta si N ≤ θ_on / 2, con un rechequeo cada 50
  repasos, o a los 2 000 repasos. Si llega al tope con N ≥ θ_on, lo no reparado se acepta como
  cambiado: su referencia pasa a su error actual (habituación).
- **Control de realidad.** La brecha es la media móvil, sobre las sondas de las presentes, del error
  en lo generado menos el error real de vigilia de su clase. Si pasa de 0.15, no se sondean las
  ausentes ni se repasa: el sueño queda sin disparo, como el silenciador de un receptor.
- **Repaso.** El de 6.13: muestras generadas con prioridad por debilidad, que ahora también se
  actualiza con las sondas. Las sondas y los repasos se cobran como aprender. Dormida, el circuito de
  la velocidad por modo no observa.

**Desarrollo** (descriptivo, antes de preinscribir: semilla piloto 100 de `smnist_mir` y de
`pmnist_agem`, y 100 a 103 de W4).

- **Presión por cambio sináptico, el candidato 1.** El cambio sináptico relativo, Σ‖ΔW‖/‖W‖, es de
  7 × 10⁻⁴ por muestra en el MNIST dividido y de 2 × 10⁻⁴ en los permutados, contra 1.6 × 10⁻² por
  evento de aprendizaje en W4 después de la crianza. Como disparador, haría dormir más justo al
  mundo que no olvida, así que queda como medida descriptiva.
- **Fidelidad.** La brecha entre lo generado y lo real es de 0.05 de media en el MNIST dividido
  (percentil 90: 0.12) y de −0.04 en el permutado. En W4 va de 0.26 a 0.30. Sin el control de
  realidad, en W4 la sonda de las asambleas viejas fluctúa hasta 0.3 entre sondas y dispara falsas
  alarmas. En una semilla, tres sueños con 2 650 repasos en total terminaron en una muerte dormida,
  a los 5 374 pasos.
- **Tope y habituación.** Con un tope de 500 repasos, en el dividido el sueño llegaba al tope
  mientras reparaba y se habituaba de más. Pasó a 2 000, y la habituación se limitó a los sueños
  que terminan con N ≥ θ_on.

**Preinscripción** (metadato: 2026-12-21). Criterios en `results/externo/criterios_etapa5_sn.json` y
`results/mundo/criterios_necesidad_sn.json`, fijados antes de calibrar y de medir; tests en
`tests/test_sueno_necesidad.py`.

- **Calibración:** θ_on en {0.02, 0.05, 0.1}, en `smnist_mir`, con las semillas piloto nuevas 120 a
  129. Gana el mayor acierto final; con empate dentro de 1 punto, el de menos repasos por muestra.
  Los permutados y W4 usan el mismo valor: la red es una sola.
- **Bancos:** el candidato `h3c_lo_vm_sn` contra el default `h3c_lo_vm`, con la misma tasa y el mismo
  ε por banco, en semillas nuevas: 30 a 49 en `smnist_mir` y 30 a 39 en los permutados. Regla
  simétrica sobre el IC 95 % del acierto final pareado: gana si el límite inferior es > 0, pierde si
  el superior es < 0, y si no, empata. Hay victoria en los bancos si gana en uno al menos y no pierde
  en ninguno.
- **W4:** `sn` contra el default `vm`, en 272 semillas nuevas, de la 2786 a la 3057.
  - Vida: IC 95 % de sn − 0.9 vm > 0, y McNemar no significativo a favor de vm.
  - Anticipación: IC de sn − vm > −0.03.
  - Descriptivo: cuánto duerme y sondea, la fidelidad, el balance y la energía.
- **Decisión:** con la victoria en los bancos y las dos no inferioridades en W4, el sueño por
  necesidad pasa al default. Si no, queda como candidato con tests (regla 6) y se registra en la
  [sección 7](07-resultados-negativos.md#7-registro-de-resultados-negativos).

**Calibración** (`results/externo/hiperparametros_etapa5_sn.json`): el acierto final medio en
`smnist_mir` fue de 0.812 con θ_on 0.02, 0.750 con 0.05 y 0.615 con 0.1; el default dio 0.368. Ganó
0.02, el extremo inferior de la grilla, con 1.83 repasos por muestra. Por la regla del borde, la
grilla no se extendió. El valor quedó escrito en `criterios_necesidad_sn.json` antes de correr
ninguna vida de medición (e31a0a3).

**Resultado en `smnist_mir`** (semillas 30 a 49, pareadas):

| Medida | Sueño por necesidad | Default (`h3c_lo_vm`) | Diferencia, IC 95 % |
|---|---|---|---|
| Acierto final A, % | **81.2** [80.1, 82.3] | 36.7 | **+44.4** [42.4, 46.5], 20 de 20 |
| Olvido F | 0.07 | 0.57 | −0.50 [−0.53, −0.47] |
| Acierto final por tarea, % | 95.7, 80.0, 71.6, 83.3, 75.3 | 31.3, 4.2, 12.8, 55.0, 80.4 | — |
| A justo después de aprender, % | 86.4 | 82.6 | — |
| Acierto en línea, % | 52.5 | 42.6 | +9.9 [8.2, 11.6] |
| Repasos por muestra | 1.83, en 12.4 sueños | — | — |
| Sondas por muestra | 1.95 | — | — |
| CPU por corrida | 8.5 s | 4.1 s | — |

- **Gana**, por la regla simétrica. Es el mejor acierto final del proyecto en el dividido: 4.1
  puntos sobre el mejor anterior, el sueño de presión de 6.18 con la salida en log-odds (77.1 %), con
  un tercio de los repasos (1.83 contra 6.3 por muestra).
- **Distancia con lo publicado:** +1.9 sobre GEN (79.3 %), −0.9 debajo de ER y de GEN-MIR (82.1 %),
  −5.1 debajo de GEM (86.3 %) y −6.4 debajo de ER-MIR (87.6 %). La memoria es de 101 960 valores en float64,
  815 680 bytes en 10 asambleas, contra los 392 000 bytes de los 500 ejemplos de ER en uint8.
- Las 20 corridas son fieles: la brecha media es −0.04, por debajo del margen de 0.15. Se habitúan
  0.25 veces por corrida.

**Resultado en W4** (272 semillas, de la 2786 a la 3057; veredicto en
`results/mundo/necesidad_sn/nsn_veredicto.json`):

| Condición | Vida media (pasos) | Llegan al horizonte | Anticipación | Energía de aprender por paso | Balance neto por paso | Fracción de pasos dormido |
|---|---|---|---|---|---|---|
| (sn) default con sueño por necesidad | 21 327 | 170 | 0.884 | 8.3 × 10⁻⁴ | −4.8 × 10⁻⁴ | 3.6 % |
| (vm) default | 28 420 | 236 | 0.949 | 4.0 × 10⁻⁴ | −0.4 × 10⁻⁴ | — |

- **Vida: no cumple.** sn − 0.9 vm da −4 251, IC [−5 823, −2 679]; sn − vm da −7 093, IC [−8 690,
  −5 496]. McNemar: 24 vidas en las que solo sn llega al horizonte, contra 90 en las que solo llega vm.
- **Anticipación: no cumple.** −0.065, IC [−0.079, −0.050], fuera del margen de 0.03. Baja tras las
  estaciones que vuelven (−0.054) y más tras reglas nuevas (−0.089).
- **El daño está en las vidas que duermen.** Las 122 vidas que nunca duermen no pierden nada: +1 551
  pasos de vida y +0.006 de anticipación contra vm, con sondas que cuestan 2.1 × 10⁻⁵ por paso. Las
  150 que duermen pierden 14 124 pasos y 0.122 de anticipación. Duermen el 6.6 % de los pasos, con
  4.9 sueños y 3 362 repasos por vida. Mueren 102 vidas de sn y 36 de vm.
- **Por qué duermen.** El control de realidad no se cerró en 87 vidas: al final su brecha es de 0.15
  o menos. La brecha de W4 varía mucho entre vidas: media 0.27, percentil 10 0.10 y percentil 90
  0.43. En el desarrollo se había estimado de 0.26 a 0.30 en 3 semillas. En las otras 64 vidas que
  duermen, el control se cerró después de los primeros sueños.
- **Qué detectan.** Lo ausente en W4 son las asambleas de los contextos viejos del hipocampo. Sus
  muestras son conjunciones falsas o reglas que el mundo ya cambió. Repararlas choca con la estación
  vigente, y el contenido de cada repaso daña, como mostró el diagnóstico. El disparo de Schmitt
  mantiene cada sueño hasta que la necesidad baja a θ_on / 2. Por eso se duerme más que en 6.18: 3.6 %
  de los pasos contra 2.1 %.

**Resultado en los permutados** (semillas 30 a 39, pareadas; resumen de los tres bancos en
`results/externo/resumen_etapa5_sn.json`):

| Banco | A, sueño por necesidad, % | A, default, % | Diferencia, IC 95 % | Olvido F | A justo después, % | En línea, % | Repasos por muestra | Sondas por muestra | CPU por corrida |
|---|---|---|---|---|---|---|---|---|---|
| `pmnist_agem` | **80.9** [80.7, 81.2] | 63.1 | **+17.8** [17.1, 18.5], 10 de 10 | 0.08 contra 0.27 | 88.8 contra 88.6 | 81.2 contra 80.4 | 0.15, en 187 sueños | 1.64 | 643 s contra 338 s |
| `pmnist_hlop` | **86.1** [86.0, 86.3] | 72.4 | **+13.8** [12.3, 15.2], 10 de 10 | 0.05 contra 0.20 | 90.9 contra 90.8 | 85.3 contra 85.1 | 0.09, en 78 sueños | 1.10 | 450 s contra 285 s |

- **Gana en los dos**, por la regla simétrica. Con el dividido, gana en los tres bancos: hay victoria
  en los bancos.
- **El sueño repara el olvido y no cambia lo que se aprende dentro de cada tarea.** El acierto justo
  después de aprender y el acierto en línea casi no cambian. La ganancia es el olvido: F baja de 0.27
  a 0.08 y de 0.20 a 0.05.
- **Contra el sueño por presión de 6.18**, con lo y sin la velocidad por modo: 87.6 y 86.8 %, con 6.6
  y 7.4 repasos por muestra. El sueño por necesidad queda 6.7 y 0.7 puntos debajo, con 44 y 82 veces
  menos repasos. No es una comparación pareada: cambian el default y las semillas.
- **Distancia con lo publicado.** En `pmnist_agem`: +12.6 sobre EWC, −4.8 debajo de RWALK, −8.2
  debajo de A-GEM y −8.6 debajo de GEM. En `pmnist_hlop`: +15.5 sobre el Baseline, −5.3 debajo de EWC,
  −6.4 debajo de MR y −9.0 debajo de HLOP.
- **Memoria**, en bytes reales: 170 asambleas en `pmnist_agem`, 1 733 320 valores en float64, es decir
  13.9 MB, contra los 3.3 MB en uint8 de A-GEM. En `pmnist_hlop`, 100 asambleas: 8.2 MB.

**Lectura.**

- **Donde las memorias son fieles, la necesidad funciona.** En los tres bancos, la red duerme cuando
  olvida lo ausente y gana al default. En el dividido repara con un tercio del repaso del sueño por
  presión y logra el mejor acierto del proyecto; en los permutados, con 44 a 82 veces menos repaso,
  queda 0.7 a 6.7 puntos debajo de ese sueño, que repasaba siempre.
- **En W4, el control de realidad no alcanza.** La señal de olvido mide memorias que el hipocampo no
  representa bien, y un margen fijo sobre una brecha que varía entre vidas deja pasar el sueño en la
  mitad de ellas. La causa de fondo es la misma del diagnóstico: una gaussiana por clase no guarda
  conjunciones.
- **La presión por cambio sináptico, el candidato 1, tampoco servía en W4.** Allí es de
  2.8 × 10⁻² por evento de aprendizaje, contra 6.8 × 10⁻⁴ por muestra en el dividido.

**Decisión, con las reglas fijadas.** Hay victoria en los bancos: gana en los tres. W4 no cumple la
no inferioridad en vida ni en anticipación, así que el sueño por necesidad no pasa al default.
Por la regla 6 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas) queda en el código como candidato,
con tests: `CerebroTasas(sueno={"theta_on": ...})`, `RedTasas(sueno={"theta_on": ...})` y
`h3c_lo_vm_sn`. Se registra en la [sección 7](07-resultados-negativos.md#7-registro-de-resultados-negativos).

**Paso siguiente propuesto.**

- Un hipocampo conjuntivo, que separe patrones: memorias fieles en W4, sonda con sentido y repaso
  que no enseñe conjunciones falsas. Su prueba es propia.
- Un control de realidad que falle cerrado: sin fidelidad medida, no se duerme.
- Que el hambre suprima el sueño: en W4, dormir es no comer.

### 6.24 Regulación: compuerta de la acción y temperatura por la tendencia

La maestría de Pong ([6.19.1](#6191-prueba-de-maestría)) dejó dos fallas generales. **A:** el
actor-crítico aprende en cada paso aunque ya sepa; la copia congelada de la red no erraba y la viva sí.
**B:** en deuda de energía, la valencia negativa sube la temperatura de la política aunque la política
funcione, y aparecen más errores y más deuda. Se corrigen de forma general, sin decirle a la red qué
mirar ni qué hacer en un juego: las mismas dos piezas, con los mismos parámetros, en todos los mundos.
**Ninguna de las dos entró al default:** A no tuvo efecto y B resultó inducida.
Criterios en `experiments/regulacion_criterios.json` y `results/mundo/criterios_necesidad_rg.json`,
preinscritos antes de calibrar y de medir (68be5c1, con adendas registradas antes de ver mediciones de
las piezas); banco en `experiments/exp_regulacion.py`; W4 en `experiments/exp_necesidad.py`
(`NECESIDAD=rg`); resultados en `results/regulacion/`; tests en `tests/test_regulacion.py`.
Metadato: preinscripción, 2026-12-22; medición, 2026-12-24.

**Lo que se leyó antes de diseñar** (regla 7 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas): lo que
funcionó y dónde chocaron otros).

- **Para A, la tasa de aprendizaje.** La tasa óptima sigue a la volatilidad del mundo: las personas la
  suben cuando el mundo cambia y la bajan cuando es estable, y la corteza cingulada anterior la refleja
  ([Behrens et al. 2007](https://doi.org/10.1038/nn1954)). El filtro de Kalman da la misma regla: la
  ganancia es la incertidumbre sobre la asociación dividida por la incertidumbre total, baja en un mundo
  estable y sube con cada cambio ([Dayan, Kakade y Montague 2000](https://doi.org/10.1038/81504);
  [Gershman 2015](https://doi.org/10.1371/journal.pcbi.1004567), con TD). Una versión barata, el
  delta-rule bayesiano reducido, usa dos números: la probabilidad de un cambio, alta tras un error
  inesperado, y la incertidumbre relativa, que decae con el tiempo desde el último cambio
  ([Nassar et al. 2010](https://doi.org/10.1523/JNEUROSCI.0822-10.2010)). La incertidumbre esperada
  y la inesperada tienen moduladores propuestos, la acetilcolina y la noradrenalina
  ([Yu y Dayan 2005](https://doi.org/10.1016/j.neuron.2005.04.026)), y la acetilcolina fija la tasa de
  aprendizaje en el esquema de [Doya 2002](https://doi.org/10.1016/S0893-6080(02)00044-8). En la
  sinapsis, la tasa puede salir de su propia incertidumbre
  ([Aitchison et al. 2021](https://doi.org/10.1038/s41593-021-00809-5)), y la metaplasticidad es la
  plasticidad de la plasticidad ([Abraham y Bear 1996](https://doi.org/10.1016/S0166-2236(96)80018-X)).
  En la conducta, el control pasa del sistema dirigido al hábito del estriado dorsolateral cuando el
  hábito es el más confiable ([Daw, Niv y Dayan 2005](https://doi.org/10.1038/nn1560)), y la habilidad
  se consolida al automatizarse ([Yin et al. 2009](https://doi.org/10.1038/nn.2261)). El antecedente
  propio es g3, que ya sujeta a la necesidad la plasticidad de la corteza
  ([6.2.8](06a-resultados-6.1-a-6.18.md#628-necesidad-5-compuerta-g3-la-necesidad-de-información-manda)).
  **Dónde chocaron.** La volatilidad y el ruido suben los dos el error y piden tasas opuestas: un
  aprendiz que los confunde lee el ruido como un cambio ([Piray y Daw 2021](https://doi.org/10.1038/s41467-021-26731-9)).
  Las tasas por meta-descenso, IDBD y su versión para TD, dependen de una meta-tasa y divergen sin cotas
  ([Kearney et al. 2019](https://arxiv.org/abs/1903.03252)). El hábito no se entera de que el resultado
  perdió valor, y el estrés lo favorece ([Schwabe y Wolf 2009](https://doi.org/10.1523/JNEUROSCI.0979-09.2009)).
  Una tasa que solo baja pierde la plasticidad ([Dohare et al. 2024](https://doi.org/10.1038/s41586-024-07711-7)).
  Por eso la tasa de A se reabre con la sorpresa y con la necesidad, y no baja por meta-descenso.
- **Para B, la temperatura.** En la teoría de ganancia adaptativa, el locus coeruleus pasa al modo
  tónico, que desengancha de la tarea y explora, cuando la utilidad de la tarea decae; la corteza
  orbitofrontal y la cingulada evalúan esa utilidad en escalas corta y larga
  ([Aston-Jones y Cohen 2005](https://doi.org/10.1146/annurev.neuro.28.061604.135709)). El modelo de
  [McClure, Gilzenrat y Cohen 2005](https://proceedings.neurips.cc/paper/2005/hash/bc4e356fee1972242c8f7eabf4dff517-Abstract.html)
  fija el modo con la tasa de premio y el conflicto en dos escalas, y la temperatura de la política sale
  de la diferencia entre la media corta y la larga del premio en
  [Ishii, Yoshida y Yoshimoto 2002](https://doi.org/10.1016/S0893-6080(02)00056-4) y en
  [Schweighofer y Doya 2003](https://doi.org/10.1016/S0893-6080(02)00228-9). La relación entre
  activación y rendimiento es una U invertida (Yerkes y Dodson 1908). Las personas usan dos
  exploraciones, la dirigida por la información y la al azar ([Wilson et al. 2014](https://doi.org/10.1037/a0038199)),
  y la al azar escala con la incertidumbre total ([Gershman 2018](https://doi.org/10.1016/j.cognition.2017.12.014)).
  **Dónde chocaron.** La atomoxetina, que sube la noradrenalina tónica, bajó la exploración al azar en
  lugar de subirla ([Warren et al. 2017](https://doi.org/10.1371/journal.pone.0176034)). El modelo de
  McClure et al. explora sin dirección y solo cubre el rango de premios de su tarea. La regla del
  presupuesto de energía, más riesgo con déficit, es la defensa teórica de lo que hace el default, y solo
  algunos estudios encuentran ese efecto ([Kacelnik y Bateson 1996](https://doi.org/10.1093/icb/36.4.402)).
  Por eso B cambia solo lo que la temperatura lee y no agrega exploración dirigida, que es otra línea
  (Lo que sigue).

**Diagnóstico previo** (descriptivo, semillas piloto 100 a 103, `experiments/diag_regulacion.py`).
Desde el paso 100 000 de una vida del default, la misma red sigue 30 000 pasos en cuatro copias con el
mismo mundo. Errores en esos 30 000 pasos:

| Semilla | Todo vivo | Actor-crítico congelado | Corteza congelada | Todo congelado |
|---|---|---|---|---|
| 100 | 10 | 3 | 14 | 8 |
| 101 | 18 | 14 | 23 | 15 |
| 102 | 0 | 0 | 4 | 0 |
| 103 | 7 | 1 | 4 | 1 |
| Total | 35 | 18 | 45 | 24 |

En estas cuatro semillas, congelar el actor-crítico nunca empeoró y redujo los errores a la mitad
(con ocho, más abajo, el cuadro cambia); congelar la corteza empeoró en
tres de cuatro semillas. En la semilla 100, con la deuda cerca de −15 y ningún error en la ventana, la
temperatura quedó en 0.68 a 0.71, contra 0.50 con la reserva llena. La razón es aritmética. Con la
energía en −10, un golpe da unos 8.7 de recompensa y cada uno de los 84 pasos restantes resta unos 0.07;
tanh comprime el golpe a 1, y la valencia queda negativa aunque la energía suba.

**Las dos piezas.**

- **A, compuerta de la acción** (`CerebroTasas(compuerta_accion={umbral, n0})`). La plasticidad del
  actor y del crítico se multiplica por una ganancia G en [0, 1], sujeta a la necesidad como la de la
  corteza. La necesidad de información sale del error de TD δ: es una sorpresa si δ² > umbral · v, con
  v la media lenta de δ² (τ 1 000 pasos), la incertidumbre esperada. Con n los pasos desde la última
  sorpresa, la incertidumbre relativa n0 / (n0 + n) decae como la ganancia de Kalman en un mundo
  estable. La necesidad de energía es la de g3. G = máx(las dos), y G = 1 en el período crítico. Es
  local: usa solo el error de TD, la energía y el balance propios, sin aviso de tarea. El default es
  G = 1 en cada paso.
- **B, temperatura por la tendencia** (`Emocion(tendencia=τu)`). Una segunda media de tanh(r), lenta
  (τu pasos), da la utilidad esperada v_l, y la temperatura pasa de T0 exp(5 k_v máx(−v, 0) − k_a a)
  a T0 exp(5 k_v máx(v_l − v, 0) − k_a a). La exploración sube cuando la utilidad cae en el tiempo y no
  por el nivel de la valencia. Con τu infinito, v_l queda en 0 y es el default. La valencia, la
  ganancia y los umbrales no cambian; la deuda sigue en el impulso, en la recompensa y, en W4, en la
  entrada del actor.

**Protocolo** (preinscrito, con adendas registradas antes de ver mediciones de las piezas).

- **Calibración**, semillas piloto 100 a 103, vidas de Pong de 150 000 pasos con dificultad fija. Regla:
  mayor AUC, la media de la tasa de golpe por ventana de 2 500 pasos, y con empate dentro de 0.003,
  menos spikes. A: umbral 9, n0 300, 1 000 y 3 000. B: τu 1 000, 3 000 y 10 000, y por la regla del
  borde, 30 000. Chequeo en W4 con las semillas piloto 100 a 119: vida no menor que 0.9 veces la del
  default y anticipación no menor que la del default menos 0.03.
- **Medición**, semillas nuevas y registradas, el default corrido de nuevo en las mismas:
  - Pong, semillas 2000 a 2049: la sesión comparable con DishBrain y la vida de 50 000 pasos; en las
    2000 a 2024, el mundo que evoluciona hasta el paso 150 000.
  - Maestría corta, semillas 2100 a 2109: juego fijo hasta la racha ideal de 6.19.1 o hasta 400 000
    pasos.
  - Breakout, MountainCar y CartPole con la vida, la métrica y el umbral de la batería: semillas 2000
    a 2023, 2000 a 2015 y 2000 a 2009.
  - W4 con la regla 8 y la causa de la pérdida de vida: semillas 3330 a 3429.
- **Regla.** La simétrica pareada de 5.2 con la regla de prioridad en cada prueba. La decisión aplica
  la lógica del examen único a esta batería: un mundo mejora si alguna prueba gana y ninguna pierde, y
  empeora si alguna pierde. Pong reúne la sesión, la vida, el mundo que evoluciona y la maestría; W4,
  la vida y la anticipación. Una pieza entra si mejora dos o más mundos y no empeora ninguno.
- **Examen único** ([5.9](05-metodos.md#59-examen-único)), presupuesto corto de 5 semillas, informado. Con 5
  semillas, «sin efecto» es «no detectado» ([8.2](08-trabajo-en-curso.md#82-limitaciones)); la decisión sale de la batería.
- **Control de capacidad** (Lo que sigue 14). Las piezas no agregan unidades, sinapsis ni spikes. A
  agrega tres números de estado y dos parámetros; B, uno y uno. El default con el mismo gasto y los
  mismos parámetros es el default mismo.
- **Desvío, registrado antes de ver resultados de las piezas.** Siete procesos compartían los dos
  núcleos: una vida piloto de 116 s de CPU tardó 10 minutos. La calibración pasó de 6 semillas con
  200 000 pasos a 4 con 150 000, y el umbral de A quedó fijo en 9. En la prueba de humo, las sorpresas
  por paso con umbral 9 y 25 coincidían. Las semillas de medición bajaron: Pong de 60 a 50, Breakout
  de 30 a 24, MountainCar de 20 a 16, W4 de 136 a 100, y la maestría a un tope de 400 000 pasos. La
  combinación de las dos piezas se mide solo si cada una gana en una prueba válida.
- **Parámetros fijados.** A: umbral 9 y n0 1 000 (AUC 0.925; el default, 0.930). B: τu 10 000 (0.940;
  con 30 000, 0.936). Las dos pasaron el chequeo en W4.

**Resultados.** El default y las dos piezas en las mismas semillas; medias con IC 95 % y diferencia
pareada contra el default (`results/regulacion/resumen.json`; W4 en `results/mundo/necesidad_rg/`).

| Prueba | n | Default | A, compuerta de la acción | A − default | B, temperatura por la tendencia | B − default |
|---|---|---|---|---|---|---|
| Pong, sesión: golpes por peloteo, minutos 6 a 20 | 50 | 1.45 [1.20, 1.70] | 1.45 | 0 (vidas idénticas) | 1.38 [1.18, 1.57] | −0.07 [−0.33, 0.18] |
| Pong, vida: tasa de golpe final | 50 | 0.961 [0.937, 0.986] | 0.964 | +0.003 [−0.002, 0.007] | 0.964 | +0.002 [−0.034, 0.039] |
| Pong, vida: pasos hasta el criterio | 50 | 21 150 | 21 150 | 0 | 19 800 | −1 350 [−9 311, 6 611] |
| Pong, mundo que evoluciona: nivel final | 25 | 14.2 [13.5, 14.9] | 14.2 | +0.04 [−0.56, 0.64] | 13.0 [11.7, 14.2] | −1.24 [−2.77, 0.29] |
| Pong, maestría corta: racha máxima (tope 1 000) | 10 | 759; llegan 4 | 849; llegan 5 | +90 [−99, 279] | 720; llegan 2 | −38 [−329, 252] |
| Breakout: ladrillos por episodio | 24 | 4.97 [3.32, 6.62] | 4.59 | −0.38 [−0.92, 0.17] | 3.56 [2.41, 4.71] | −1.41 [−3.30, 0.48] |
| MountainCar: retorno | 16 | −200 | −200 | 0 (vidas idénticas) | −196.7 | +3.3 [−3.7, 10.3] |
| CartPole: pasos en pie | 10 | 418 [399, 437] | 413 | −4.4 [−11.2, 2.5] | 424 | +6.6 [−13.5, 26.6] |
| W4: vida | 100 | 28 663 | 27 682 | −981 [−2 359, 396] | 29 274 | +611 [−461, 1 683] |
| W4: anticipación | 100 | 0.949 | 0.948 | −0.001 [−0.007, 0.004] | 0.952 | +0.003 [−0.003, 0.008] |

- **A: sin efecto.** Empata en todos los mundos. En W4 cumple la no inferioridad de la vida (contra 0.9
  veces el default, +1 885, IC [551, 3 219]) y de la anticipación.
- **B: inducida.** Empata en el aprendizaje y en la rapidez en todos los mundos. En MountainCar gana
  solo el tercer nivel de la regla de prioridad, la energía (−16.7 spikes por paso, IC [−26.3, −7.1]).
  Cumple la regla 8 en W4. Dos binarios van en contra, sin alcanzar para que pierda, porque la regla
  pide el IC de la diferencia: superar al azar en la sesión de Pong (5 vidas contra 15 a favor del
  default) y llegar a 3 ladrillos en Breakout (2 contra 9).
- **Examen único**, 5 semillas (`results/examen/regulacion_a/` y `regulacion_b/`): «sin efecto» para las
  dos, todas las medidas empatan.
- **Veredicto preinscrito: ninguna entra al default.** Ninguna mejora dos mundos. La combinación no se
  midió, porque su condición no se cumplió. Las dos quedan como candidatas fuera del default, con tests
  (regla 6).

**Casos de diagnóstico** (descriptivo): las vidas de la maestría donde se vieron las fallas, repetidas
desde el nacimiento con la pieza que corresponde, 600 000 pasos de juego fijo. Antes, el default repitió
golpe por golpe los primeros 50 000 pasos registrados en las seis.

| Semilla | Pieza | Errores, default | Errores, pieza | Racha máxima, default | Racha máxima, pieza |
|---|---|---|---|---|---|
| 511 | A | 438 | 435 | 504 | 524 |
| 514 | A | 815 | 824 | 174 | 174 |
| 503 | B | 438 | 265 | 387 | 805 |
| 508 | B | 324 | 780 | 354 | 291 |
| 510 | B | 366 | 176 | 325 | 984 |
| 513 | B | 2 376 | 268 | 357 | 664 |

A no corrige el autosabotaje. B mejora tres de cuatro, pero estas vidas se eligieron por malas: con
cualquier perturbación se espera que mejoren, así que no cuenta como evidencia. En la 508, la
temperatura baja de 0.99 a 0.44 y la deuda llega a −92, más honda que los −62 del default.

**Por qué fallaron** (descriptivo, semillas piloto 100 a 107, `diag_regulacion.py causa_a` y `causa_b`).

- **A: la compuerta casi nunca cierra.** Su ganancia media es 0.99. El 61 % de los pasos, la energía
  está debajo de 0.35, la mitad del equilibrio, y ahí la necesidad de energía la abre del todo. Sin deuda tampoco cierra, 0.96, porque el detector de
  sorpresa se dispara con cada llegada de la pelota: 0.0125 sorpresas por paso contra 0.0113 llegadas.
  Un premio raro y esperado parece un cambio del mundo: es la confusión entre ruido y volatilidad de
  Piray y Daw.
- **A: cerrarla sin más tampoco alcanza.** La misma red, desde el paso 100 000 y por 30 000 pasos:

  | Ganancia del actor y del crítico | Errores, 8 semillas | Sin la semilla 106 | Semilla 106 |
  |---|---|---|---|
  | 1, el default | 80 | 53 | 27 |
  | La pieza | 80 | 56 | 24 |
  | Solo la necesidad de información | 103 | 71 | 32 |
  | Fija en 0.1 | 78 | 29 | 49 |
  | 0, congelado | 93 | 31 | 62 |

  Bajar la plasticidad a un décimo reduce los errores en las vidas que ya juegan bien y los duplica en
  la 106, que todavía aprende. Una tasa única no puede hacer las dos cosas.
- **B: la temperatura de la deuda habitual casi no causa errores.** La misma red, desde el paso 40 000 y
  por 20 000 pasos, con la temperatura fija:

  | Temperatura | 0.3 | 0.5 | 0.7 | 1.0 | 1.5 | Default (0.60) | Pieza (0.48) |
  |---|---|---|---|---|---|---|---|
  | Errores, 8 semillas | 47 | 47 | 44 | 94 | 154 | 51 | 61 |

  Entre 0.3 y 0.7 no hay diferencia; recién desde 1.0 los errores se duplican. La deuda común deja la
  temperatura en 0.6 a 0.7, así que la pieza corrige algo que ahí no daña. La espiral por temperatura
  solo existe con deudas muy grandes, como en las semillas 508 y 513 del default.
- **B: lo que sostiene la deuda apunta al gasto.** En la maestría corta, en las ventanas de 10 000 pasos
  del default en deuda y con dos errores o menos, la energía sube 2.95 con menos de 1 000 spikes por paso
  (6 ventanas) y 1.23 con más (29 ventanas); la correlación entre spikes y recuperación es −0.64. Es una
  asociación, no una causa probada.

**Lectura.** Las fallas existen; estas dos formas de corregirlas no sirven. A eligió una señal que no
distingue un premio esperado de un cambio. B actuó sobre el ruido de la política, que en el rango
habitual no es lo que cuesta. Descartar la forma no descarta la función.

**Siguiente forma candidata para cada función** (propuesta, sin medir; mecanismo distinto, no otros
parámetros).

- **Para A, consolidar en lugar de frenar: un actor de dos vías.** Una vía rápida aprende siempre y
  explora; una lenta absorbe el promedio de la rápida, y la acción sale de la suma con la rápida
  decayendo hacia cero. El ruido se cancela en el promedio y lo consistente queda, sin decidir cuándo
  aprender ni detectar cambios. En el pájaro cantor, el circuito de los ganglios basales sesga el canto
  y corrige el error, y la vía motora lo consolida después
  ([Andalman y Fee 2009](https://doi.org/10.1073/pnas.0903214106)). En refuerzo, una política que se
  recuerda a sí misma en varias escalas de tiempo olvida menos sin conocer los límites de la tarea
  ([Kaplanis et al. 2019](https://arxiv.org/abs/1902.00255)), igual que las sinapsis con varias escalas
  ([Kaplanis et al. 2018](https://arxiv.org/abs/1802.07239)). Riesgo: la vía lenta retrasa la
  readaptación. Prueba que la refutaría: en las ramas de arriba, no bajar los errores de las vidas que
  ya juegan bien, o subirlos en la 106.
- **Para B, que la deuda baje el gasto y no toque la política: modo de bajo consumo.** Con deuda
  sostenida, la homeostasis baja la actividad de las ocultas. En la corteza visual del ratón, la
  restricción de alimento reduce un 29 % el gasto sináptico de ATP
  ([Padamsey et al. 2022](https://doi.org/10.1016/j.neuron.2021.10.024)). Dónde chocó: el ratón pierde
  precisión, con una sintonía 32 % más ancha. Se une con la saturación de las ocultas (Lo que sigue 13).
  Prueba que la refutaría: que bajar los spikes no acelere la salida de la deuda, o que baje la tasa de
  golpe.

**Limitaciones.** La calibración usó 4 semillas de un solo mundo. La maestría corta tiene 10 semillas:
McNemar solo marca 5 contra 0 o más. Los diagnósticos usan 8 semillas y se diseñaron después de ver los
juegos y W4; no cambian ningún criterio. No hay videos comparativos, porque ninguna pieza mejoró Pong ni
Breakout; los registros de la semilla 2000 quedan en `results/regulacion/`.

### 6.25 Velocidad de aprendizaje: repaso despierto y tercer factor en las ocultas

Pong dejó abierta la velocidad inicial ([6.19](#619-pong-banco-de-vida-real)): en los 10 000 pasos
comparables con DishBrain, el default hace 1.34 golpes por peloteo y el DQN, 7.04. En Breakout, 8 de 30
vidas aprenden a seguir la pelota ([6.21](#621-batería-de-juegos-breakout-mountaincar-y-cartpole)). Dos
hipótesis: **H1**, que la red repase despierta lo que acaba de vivir; **H2**, que el error de TD module
también la plasticidad de las ocultas. **Ninguna de las dos entró al default:** H1 pierde la tasa final
en Pong y la vida en W4, y H2 no mejora ningún mundo. Criterios en `experiments/velocidad_criterios.json`
y `results/mundo/criterios_necesidad_vel.json`, preinscritos antes de calibrar y de medir (ad02bf7, con
cuatro enmiendas fechadas antes de la primera vida de medición; parámetros fijados en 887863a); banco en
`experiments/exp_velocidad.py`; W4 en `experiments/exp_necesidad.py` (`NECESIDAD=vel`); resultados en
`results/velocidad/`; tests en `tests/test_velocidad.py`. Metadato: preinscripción, 2026-12-22;
medición, 2026-12-24 y 25.

**Lo que se leyó antes de diseñar** (regla 7 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas): lo que
funcionó y dónde chocaron otros).

- **Por qué el DQN chico llega antes.** Hace varias actualizaciones por paso sobre un buffer, con
  retropropagación y Adam. El buffer funciona como un modelo no paramétrico: más cómputo sin más datos
  ([van Hasselt, Hessel y Aslanides 2019](https://arxiv.org/abs/1906.05243)). La red ve cada experiencia
  una vez, y su traza, con γλ 0.82, lleva el crédito unos 6 pasos atrás; la pelota tarda unos 40 en cruzar.
- **Para H1.** El hipocampo de la rata repasa despierto la trayectoria reciente en orden inverso
  ([Foster y Wilson 2006](https://doi.org/10.1038/nature04587)), y la teoría lo explica como acceso a la
  memoria por ganancia y necesidad ([Mattar y Daw 2018](https://doi.org/10.1038/s41593-018-0232-z)). En la
  máquina, la repetición de experiencia de [Lin 1992](https://doi.org/10.1007/BF00992699), que pide
  repasar solo actos de la política vigente, y la prioridad por |δ| de
  [Schaul et al. 2016](https://arxiv.org/abs/1511.05952). **Dónde chocaron:** un buffer grande daña
  ([Zhang y Sutton 2017](https://arxiv.org/abs/1712.01275)); repasar mucho sobreajusta lo primero
  ([Nikishin et al. 2022](https://arxiv.org/abs/2205.07802)); las trazas λ se llevan mal con el muestreo
  al azar ([Daley y Amato 2019](https://arxiv.org/abs/1810.09967)).
- **Para H2.** La plasticidad de tres factores con elegibilidad de segundos tiene respaldo experimental
  ([Frémaux y Gerstner 2016](https://doi.org/10.3389/fncir.2015.00085);
  [Gerstner et al. 2018](https://doi.org/10.3389/fncir.2018.00053)). En AuGMEnT, la retroalimentación del
  acto elegido marca la sinapsis y el error de TD la cambia
  ([Rombouts et al. 2015](https://doi.org/10.1371/journal.pcbi.1004060)); e-prop con recompensa usa una
  señal por neurona ([Bellec et al. 2020](https://doi.org/10.1038/s41467-020-17236-y)); las ráfagas llevan
  crédito entre capas ([Payeur et al. 2021](https://doi.org/10.1038/s41593-021-00857-x);
  [Greedy et al. 2022](https://arxiv.org/abs/2206.11769)). **Dónde chocaron:** con una señal escalar, el
  tiempo de aprendizaje crece con el número de unidades
  ([Werfel, Xie y Seung 2005](https://doi.org/10.1162/089976605774320539)); la variante profunda de esta
  familia necesita de 1.5 a 2.5 veces más épocas que la retropropagación
  ([Pozzi et al. 2018](https://arxiv.org/abs/1811.01768)). Sumar objetivos auxiliares al refuerzo acelera
  ([Jaderberg et al. 2017](https://arxiv.org/abs/1611.05397)): por eso H2 se suma a la anticipación.

**Las piezas**, las mismas y con los mismos parámetros en todos los mundos.

- **H1, repaso despierto** (`CerebroTasas(repaso={kappa, largo})`). El mundo, no el cerebro, guarda las
  últimas `largo` transiciones (`bioelastic/mundo/repaso_despierto.py`). La red pide repasarlas cuando el
  error de TD o el de anticipación supera κ veces su media lenta, y se re-expone de la más nueva a la más
  vieja con sus propias reglas. Como máximo, una transición repasada por paso. Cada repaso paga sus
  spikes y sus sinapsis. No corre dormida ni toca el hipocampo del sueño.
- **H2, tercer factor** (`CerebroTasas(tercer_factor=η)`). Cada sinapsis oculta lleva una elegibilidad con
  la retroalimentación fija al azar del acto elegido y del crítico; el error de TD la convierte en cambio
  cuando la compuerta de las ocultas abre.

**Calibración** (Pong, semillas piloto 100 a 109, 30 000 pasos, tasa de golpe media en la vida; default
0.755).

- H1: 20 configuraciones. La mejor, κ 3 y largo 8, dio 0.825. Al fusionar main, el repaso pasó a cobrar los
  spikes laterales, y en el chequeo de la enmienda 4 esa configuración bajó a 0.746: parte de la ventaja
  era de haber elegido entre 20. La única que pasó el chequeo fue κ 2 y largo 8, con 0.796. Los repasos de
  32 y 64 pasos dejan vidas trabadas en una política quieta.
- H2: seis tasas, todas debajo del default. La mejor, 0.001, dio 0.746.

**Resultados.** IC del 95 %, pareado por semilla. «Grande» es el control de capacidad: el default con 56
unidades por oculta, el ancho cuyo gasto alcanza al de H1.

| Prueba | n | Default | H1 | H1 − default | H2 | H2 − default | Grande |
|---|---|---|---|---|---|---|---|
| Pong, sesión: golpes por peloteo, min 6 a 20 | 100 | 1.31 | 1.42 | +0.11 [−0.06, 0.28] | 1.27 | −0.04 [−0.19, 0.11] | 1.17 |
| Pong, vida: tasa final | 100 | 0.954 | 0.912 | **−0.041 [−0.075, −0.008]** | 0.954 | +0.001 [−0.025, 0.027] | 0.955 |
| Pong, vida: pasos hasta 0.9 | 100 | 20 450 | 20 650 | — | 19 625 | −825 [−2 961, 1 311] | 21 250 |
| Pong, spikes por paso | 100 | 847 | 1 123 | — | 852 | +5 [−7, 18] | 1 228 |
| Breakout: retorno final | 20 | 3.18 | 5.61 | +2.43 [−0.09, 4.94] | 4.28 | +1.10 [−0.50, 2.70] | — |
| Breakout: pasos hasta 3 ladrillos | 20 | 151 586 | 138 876 | −12 709 [−64 585, 39 167] | 123 267 | −28 319 [−69 170, 12 533] | — |
| Breakout: spikes por paso | 20 | 961 | 1 259 | **+298 [240, 357]** | 1 018 | **+57 [26, 88]** | — |
| Breakout: vidas que despegan (descriptivo) | 20 | 1 | 6 | McNemar 6 a 1, p 0.06 | 3 | 3 a 1 | — |
| W4: vida | 136 | 29 086 | 25 702 | **−3 385 [−4 633, −2 136]** | 29 101 | +14 [−791, 819] | — |
| W4: anticipación | 136 | 0.953 | 0.959 | +0.006 [0.002, 0.011] | 0.952 | −0.001 [−0.005, 0.003] | — |
| Bancos: acierto en línea, `pmnist_agem` | 10 | 80.54 % | 80.56 % | +0.02 [0.01, 0.02] | no aplica | | — |
| Bancos: acierto en línea, `pmnist_hlop` | 10 | 84.94 % | 85.12 % | +0.18 [0.15, 0.20] | no aplica | | — |

- **Contra el RL.** En la sesión de Pong, el DQN de 6.19 (semillas 0 a 99, sin parear) hace 7.04 golpes por
  peloteo: H1 queda 5.62 debajo (IC [−6.41, −4.83]) y H2, 5.77 (IC [−6.55, −5.00]). Las dos lo superan en
  la tasa final (+0.049 y +0.091). En Breakout, en las semillas de la batería, el DQN termina en 5.41 y el
  AC(λ) en 16.09. La brecha de velocidad queda igual.
- **Bancos.** H1 repasa muy poco, entre 0.3 y 1.6 % de las muestras: el error nunca baja lo suficiente para que
  una muestra sorprenda. En `smnist_mir` no se dispara y es el default. El acierto final en `pmnist_hlop`
  baja 1.62 puntos (IC [−2.14, −1.10]), fuera del margen de 2 por el límite inferior. H2 no actúa sin
  recompensa.
- **La sonda lineal de las ocultas** (enmienda 1) predice en Breakout la columna de llegada de la pelota con R²
  0.66 en el default, 0.68 con H1 y 0.64 con H2: ninguna de las dos hace que las ocultas representen mejor
  lo que haría falta. En Pong es negativo para todas, también desde la entrada: la relación no es lineal.
- **Examen único** ([5.9](05-metodos.md#59-examen-único)), 5 semillas: «sin efecto» para las dos. No contradice las pérdidas de
  H1: con 5 semillas sus intervalos son varias veces más anchos que los de 100 en Pong y 136 en W4.

**Veredicto por los criterios preinscritos.**

- **H1 no entra.** Pierde la vida de Pong y pierde Breakout en el nivel de la energía. En W4 no cumple la regla
  8: vida − 0.9 default −476 (IC [−1 703, 750]), con McNemar 46 a 9 en contra. Las 51 muertes son por energía y
  la anticipación sube, pero no es «deuda de energía» en el sentido de 2.5, porque el acierto baja en Pong.
  Contra «grande» gana la sesión y pierde la tasa final: no queda probado que aporte más que agrandar.
- **H2 no entra.** Cumple la regla 8, empata Pong y pierde Breakout por energía. No gana en ninguna prueba.
- Como ninguna cumple, la combinación no se midió, y no hay videos comparativos. Las dos quedan como candidatas
  fuera del default, con tests (regla 6).

**Causas aisladas** (descriptivo, semillas piloto, sin tocar criterios;
`experiments/diag_velocidad.py` y `diag_velocidad_h2.py`).

*H1.* El barrido corre entero, y después se devuelven los pesos de las partes excluidas: el gasto es el
mismo y cambia solo lo que se aprende. «Nada» paga el repaso y no aprende; «sin cobro» aprende y no paga.
30 semillas en Pong (120 a 149) y 20 en W4 (100 a 119), diferencias contra el default:

| Variante | Pong, política ya aprendida: tasa en 20 000 pasos | Pong, vida entera: tasa final | W4: vida | W4: anticipación |
|---|---|---|---|---|
| Todo (H1) | −0.019 [−0.051, 0.012] | −0.067 [−0.143, 0.010] | −2 551 [−5 505, 403] | +0.010 [0.000, 0.019] |
| Solo el actor | −0.030 [−0.054, −0.005] | −0.101 [−0.182, −0.020] | | |
| Solo el crítico | −0.015 [−0.029, −0.000] | −0.016 [−0.067, 0.035] | | |
| Solo las ocultas | −0.009 [−0.026, 0.007] | −0.014 [−0.059, 0.031] | | |
| Nada, solo el costo | −0.006 [−0.019, 0.007] | −0.049 [−0.115, 0.018] | −5 084 [−8 986, −1 183] | −0.010 [−0.021, 0.002] |
| Sin cobro | −0.014 [−0.032, 0.004] | −0.030 [−0.089, 0.029] | +346 [−378, 1 069] | +0.014 [0.007, 0.021] |

- **En Pong, el daño más claro viene del actor.** Es la única parte cuyo intervalo queda debajo de cero en las
  dos pruebas. La entropía de la política baja 0.12 (IC [−0.19, −0.05]): la red se decide antes, a veces por un
  acto malo, y en la medición la cola lo muestra, con 11 vidas de 100 debajo de 0.8 contra 5 del default. Es
  coherente con contar dos veces el mismo acto. No es una política vieja: el buffer tiene 8 pasos.
- **El costo aporta por otra vía.** Pagar el repaso sube la temperatura 0.07 a 0.10 y ahonda la deuda; su efecto en
  la tasa no se separa de cero con 30 semillas.
- **El repaso no se apaga cuando la red ya sabe.** Repasa 0.41 transiciones por paso toda la vida, porque el
  disparo es relativo a la media del propio error: cuando el error baja, la vara baja con él.
- **En W4, la pérdida de vida es del costo.** El repaso cuesta 2.6 × 10⁻⁴ por paso, dos tercios del gasto extra
  (3.9 × 10⁻⁴). Sin cobrarlo, ninguna de las 20 vidas piloto muere y anticipa 0.014 más; pagándolo sin aprender,
  mueren 8. Lo que el repaso enseña ahí sirve, y no alcanza a pagarse.

*H2, en Breakout* (semillas 100 a 109, 100 000 pasos). Se comparó el crédito con retroalimentación al azar contra
el mismo crédito por los pesos de lectura reales, con la misma norma en cada paso.

- **La dirección no es el problema.** Con la tasa 0.001, el coseno entre los dos créditos pasa de 0.24 en el primer
  cuarto de la vida a 0.63 en el último: la red se alinea con su retroalimentación. Usar los pesos reales no
  mejora: despegan 0 de 10, contra 3 con la retroalimentación al azar y 2 el default.
- **El tamaño sí.** Aun con 0.001, el recorrido de los pesos por el error de TD es 3.6 veces el de la anticipación, y
  con 0.01, 11 veces. Las unidades saturadas de la primera oculta suben de 7 a 13 y a 30 %. Un error de TD
  ruidoso, sin cota, empuja las unidades a la saturación. No queda demostrado que con otro tamaño ayude.

**Divergencia del circuito lateral** (`experiments/diag_circuito_lateral.py`). El diagnóstico de H2 encontró que el
circuito de la velocidad por modo ([6.14](06a-resultados-6.1-a-6.18.md#614-velocidad-propia-por-modo-local-prueba-formal)), que es parte del
default, puede irse a infinito.

- **Cuándo.** Solo se vio con el crédito alineado y la tasa 0.01, diez veces la medida: 2 de 10 vidas, y en la
  semilla 100, en el paso 716. No ocurre en el default. El error corta la ejecución, y terminaron las 280 vidas del
  default en los juegos y todas las de W4 en caché. En 32 vidas instrumentadas, la norma máxima de los pesos laterales es
  1.15, con 1 como valor de equilibrio.
- **Qué diverge.** Los pesos de Sanger del circuito de la capa de salida. Su paso es 0.5 / P, con P la media lenta de
  la potencia de la entrada (τ 1 000 muestras). Si las ocultas se saturan más rápido de lo que P sigue, el paso
  efectivo pasa el límite de estabilidad y la norma crece de 1.3 a infinito en unas 6 actualizaciones. Las varianzas
  y la ganancia se rompen después. Los pesos de la red siguen finitos. Antes del corte, la actividad lateral se
  cobra como energía, la deuda se dispara y arrastra al crítico.
- **Margen del default.** La potencia por lote sobre P llega como máximo a 2.79; debajo de 2, el equilibrio de la regla es
  estable. La norma máxima aparece en las primeras 15 actualizaciones de la vida. En el circuito solo, un salto de potencia hacia otra dirección no diverge hasta
  6 veces y diverge en 4 de 20 semillas con 8 (`python experiments/diag_circuito_lateral.py caso`).
- **Breakout.** No explica las vidas que no despegan: en 8 que despegan y 8 que no, la norma máxima es parecida,
  de 1.07 a 1.15.
- Era un defecto latente. Se corrigió después, acotando la norma de cada fila
  ([6.27](#627-consolidación-en-la-sinapsis-variables-lentas-en-el-actor-el-crítico-y-toda-la-red)).

**Siguiente forma candidata para cada función** (propuesta, sin medir; mecanismo distinto, no otros parámetros).

- **Aprovechar mejor cada experiencia, sin repetirla: velocidad por modo en el actor y el crítico.** Con lecturas
  lineales, los mínimos cuadrados recursivos sacan más de cada muestra y no necesitan tasa
  ([Bradtke y Barto 1996](https://doi.org/10.1007/BF00114723); con trazas,
  [Xu, He y Hu 2002](https://arxiv.org/abs/1106.0707)); en el actor, el equivalente es el gradiente natural
  ([Bhatnagar et al. 2009](https://doi.org/10.1016/j.automatica.2009.07.008)). La versión local ya existe en la red: el
  circuito lateral de 6.14, hoy ausente de las lecturas, que aprenden con una sola tasa para todas las direcciones. El acto
  se cuenta una vez, que es donde falló H1, y el costo es el de un circuito y no el de reactivar la red. Riesgo:
  la inversa amplifica el ruido de las direcciones raras; por eso solo frenaría modos fuertes, con la cota de arriba.
  Prueba que la refutaría: no bajar los pasos hasta el criterio en Pong, o volver a bajar la entropía sin subir la tasa.
- **Que las ocultas aprendan de las consecuencias: anticiparlas, en lugar de ser moduladas por ellas.** La salida que
  hoy anticipa el próximo símbolo anticiparía también el próximo cambio de energía propio. La consecuencia entra como
  una enseñanza acotada, por la misma regla de ráfagas y con la misma velocidad por modo, y no como un factor
  ruidoso sin cota. Predecir la recompensa es uno de los objetivos auxiliares que aceleraron a UNREAL
  ([Jaderberg et al. 2017](https://arxiv.org/abs/1611.05397)), y la corteza interoceptiva como predictora del estado del
  cuerpo tiene propuesta biológica ([Barrett y Simmons 2015](https://doi.org/10.1038/nrn3950)). Es general: todo mundo
  tiene energía. Riesgo: con premios raros la enseñanza casi siempre es «no cambia nada». Prueba que la refutaría: que
  la sonda de la columna de llegada en Breakout no suba.

**Limitaciones.** Breakout tiene 20 semillas, no 30, por presupuesto, y sus vidas son bimodales: la diferencia de 6 a 1 en
las vidas que despegan con H1 no alcanza significancia y tampoco se puede descartar. W4 usa 136 semillas, la mitad de las
pruebas anteriores. El control de capacidad se midió solo en Pong. Los diagnósticos se diseñaron después de ver Pong, W4 y
Breakout. El tamaño del cambio se midió como recorrido acumulado, que cuenta el ruido.

### 6.26 Sueño de episodios, por necesidad y seguro: etapa 5, décima prueba

**Problema.** En [6.23](#623-sueño-por-necesidad-etapa-5-novena-prueba), el sueño por necesidad gana en los tres bancos y daña en
W4. Hay dos causas medidas:
- el hipocampo de factores inventa conjunciones de orden 2 falsas, y repasarlas baja el acierto en
  lo vigente, mientras que repasar entradas reales lo sube (+5.7 y +2.1 puntos por sueño);
- dormir cuesta tiempo y energía en las vidas que duermen.

Esta prueba cambia las dos cosas y mantiene el disparador: guarda episodios reales y duerme solo en
ratos seguros. Se decide con la regla 8 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas), su nota sobre la causa de la pérdida de vida y el
examen único de [5.9](05-metodos.md#59-examen-único).

**Relevamiento** (metadato: 2026-12-22).
- **Separación y completado.** El giro dentado separa patrones con un código ralo; CA3 completa un
  recuerdo desde una parte ([Marr 1971](https://doi.org/10.1098/rstb.1971.0078); [McNaughton y Morris 1987](https://doi.org/10.1016/0166-2236(87)90092-3);
  [Rolls 2013](https://doi.org/10.3389/fnsys.2013.00074); [Yassa y Stark 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC3183227)). El hipocampo guarda un índice que
  reinstala el patrón ([Teyler y DiScenna 1986](https://neomed.omeka.net/items/show/7313)).
- **Recuerdos que el mundo cambió.** Un recuerdo reactivado se modifica cuando hay error de
  predicción ([Sevenster, Beckers y Kindt 2013](https://pubmed.ncbi.nlm.nih.gov/23413355/)).
- **Hambre y vigilia.** Las neuronas de orexina detectan el balance de energía y, con ayuno,
  mantienen la vigilia ([Yamanaka et al. 2003](https://doi.org/10.1016/S0896-6273(03)00331-3)).

**Mecanismo** (`HipocampoEpisodico` en `bioelastic/dendritas/repaso.py`; `CerebroTasas(sueno={"memoria": "episodica", "seguro": True, ...})`;
en la red del banco, `h3c_lo_vm_se`).
- **Giro dentado.** Cada entrada pasa por una expansión rala fija, de 512 unidades con 16 activas
  (la `CapaRala` de [6.20](#620-capa-rala-fija-en-el-cerebro-prueba-formal)).
- **CA3, índice.** El código ralo es la clave de un índice:
  - si la entrada vuelve con la misma clase, el episodio se confirma;
  - si vuelve con otra clase, el mundo lo refutó: no se repasa más, y lo nuevo se guarda aparte.
- **Almacén.** Hasta 50 episodios reales por asamblea, es decir, por clase y contexto: el
  presupuesto por clase de ER. Se guarda por muestreo de reservorio, y al llenarse se descartan
  primero los refutados. La entrada va en uint8, el tipo de ER y de A-GEM, y la memoria se cuenta en
  bytes reales.
- **Disparador.** El de 6.23, con las sondas sobre episodios reales. Hay dos cambios de desarrollo:
  - no hay control de realidad, porque los episodios son reales;
  - las sondas usan 4 muestras y hasta 8 asambleas ausentes, la mitad del costo.
- **Sueño seguro**, solo en el cerebro del mundo. Con una alarma, la red duerme en ratos de a lo sumo
  20 repasos, 2 pasos, y solo cuando el rato es seguro:
  - la necesidad de energía de g3 está en 0, ahora y con la que trae el balance: la energía llena;
  - no hay racha en juego: la última anticipación sobre una entrada válida no acertó, o no hay entrada
    válida que seguir.

  Al final de cada rato se rechequea. La alarma sigue hasta que el olvido baja a θ_on / 2 o hasta
  2 000 repasos.
- **Acto de reposo.** Dormida, la red hace el acto neutro del mundo: espera en W4, se queda en Pong y
  queda quieta en Breakout y MountainCar. En CartPole, que no tiene acto neutro, repite el último.

**Desarrollo** (descriptivo: semilla piloto 130 de `smnist_mir` y 100 a 103 de W4). En el dividido,
el hipocampo de episodios da 0.801 de acierto final con θ_on 0.02, contra 0.809 del de factores en
la misma semilla, con 473 200 bytes. En W4 duerme del 0 al 0.5 % de los pasos, con anticipación de
0.941 a 0.957, contra 0.921 a 0.960 del default en las mismas semillas.

**Preinscripción** (metadato: 2026-12-22). Criterios en `results/externo/criterios_etapa5_se.json` y
`results/mundo/criterios_necesidad_se.json`, fijados antes de calibrar y de medir; tests en
`tests/test_sueno_necesidad.py`.
- **Calibración:** θ_on en {0.02, 0.05, 0.1}, en `smnist_mir`, semillas piloto 130 a 139, con la regla
  de 6.23.
- **Bancos:** `h3c_lo_vm_se` contra `h3c_lo_vm`, en semillas nuevas: 50 a 69 en el dividido y 40 a 49
  en los permutados. Se usa la regla simétrica de 6.23. Hay victoria si gana en un banco al menos y
  no pierde en ninguno.
- **W4:** `se` contra `vm`, en 272 semillas nuevas, de la 3900 a la 4171 (enmienda 1: el rango
  preinscrito primero, 3058 a 3329, se superponía con otras pruebas; se cortó a los pocos minutos y
  las vidas corridas se borraron sin leerlas).
  - Vida: IC de se − 0.9 vm > 0 y McNemar no significativo a favor de vm.
  - Anticipación: IC de se − vm > −0.03.
  - Si falla la vida y no la anticipación, se lee la causa con el libro de energía, por la nota de
    la regla 8.
- **Examen único:** la configuración en `experiments/examen_sueno_episodios.json`; se informa su juicio.
- **Decisión:** pasa al default con tres condiciones:
  - la victoria en los bancos;
  - la no inferioridad en W4, en vida y en anticipación;
  - un examen sin ningún mundo que empeore.

  Los bancos formales cuentan como mundos para la exigencia de mejorar dos o más. Si falla solo la
  vida y no la anticipación, queda como candidata con deuda de energía. En cualquier otro caso, queda
  como candidata con tests (regla 6).

**Calibración** (`results/externo/hiperparametros_etapa5_se.json`). El acierto final medio en
`smnist_mir` fue de 0.802 con θ_on 0.02, 0.737 con 0.05 y 0.667 con 0.1; el default dio 0.393. Ganó 0.02,
el extremo inferior de la grilla, que no se extendió. El valor se escribió en los criterios antes de
correr ninguna vida de medición.

**Resultado en los bancos: gana en los tres** (resumen en `results/externo/resumen_etapa5_se.json`).

| Banco | A, sueño de episodios, % | A, default, % | Diferencia, IC 95 % | Olvido F | A justo después, % | En línea, % | Repasos por muestra | Memoria, bytes | CPU por corrida |
|---|---|---|---|---|---|---|---|---|---|
| `smnist_mir`, 20 semillas | **79.8** [78.4, 81.2] | 38.6 | **+41.2** [38.6, 43.8], 20 de 20 | 0.11 contra 0.55 | 88.1 contra 82.3 | 55.7 contra 42.1 | 1.95 | 473 200 | 9.0 s contra 4.1 s |
| `pmnist_agem`, 10 semillas | **83.5** [83.2, 83.7] | 63.1 | **+20.4** [18.9, 21.8], 10 de 10 | 0.06 contra 0.27 | 89.0 contra 88.5 | 81.6 contra 80.3 | 0.29 | 8 044 400 | 446 s contra 256 s |
| `pmnist_hlop`, 10 semillas | **87.6** [87.4, 87.7] | 71.4 | **+16.2** [15.1, 17.3], 10 de 10 | 0.04 contra 0.22 | 91.0 contra 90.7 | 85.9 contra 85.0 | 0.20 | 4 732 000 | 295 s contra 196 s |

- **Contra el hipocampo de factores de 6.23**, con otras semillas y sin parear: −1.4 puntos en el
  dividido, +2.6 en el de A-GEM y +1.5 en el de HLOP. La memoria baja un 42 %: 473 200 bytes contra
  815 680 en el dividido.
- **Distancia con lo publicado.**
  - En `smnist_mir`: +0.5 sobre GEN, −2.3 debajo de ER y de GEN-MIR, −6.5 debajo de GEM y −7.8 debajo de
    ER-MIR.
  - En `pmnist_agem`: +15.2 sobre EWC, −2.2 debajo de RWALK, −5.6 debajo de A-GEM y −6.0 debajo de GEM.
  - En `pmnist_hlop`: −3.9 debajo de EWC, −5.0 debajo de MR y −7.6 debajo de HLOP.
- **Memoria, con el mismo tipo de dato.** En el dividido ocupa 1.2 veces los 392 000 bytes de los 500
  ejemplos de ER: las mismas 500 entradas más el índice. En el de A-GEM ocupa 2.4 veces los 3 332 000
  bytes de A-GEM, porque el tope es por clase y contexto y hay 17 contextos. Esta pieza sí guarda
  ejemplos: se compara con ER, no con los métodos sin memoria.

**Resultado en W4: cumple las dos no inferioridades** (272 semillas, de la 3900 a la 4171; veredicto en
`results/mundo/necesidad_se/nse_veredicto.json`).

| Condición | Vida media (pasos) | Llegan al horizonte | Anticipación | Energía de aprender por paso | Balance neto por paso | Fracción de pasos dormida |
|---|---|---|---|---|---|---|
| (se) default con sueño de episodios | 28 574 | 234 | 0.950 | 4.92 × 10⁻⁴ | −3.8 × 10⁻⁵ | 0.46 % |
| (vm) default | 29 028 | 236 | 0.952 | 3.95 × 10⁻⁴ | −3.6 × 10⁻⁵ | — |

- **Vida.** se − 0.9 vm da +2 448, IC [1 803, 3 094]; se − vm da −454, IC [−1 124, 215]. McNemar: 27
  contra 29 vidas, p 0.45.
- **Anticipación.** −0.002, IC [−0.005, 0.001]; tras las estaciones que vuelven, −0.001 (IC [−0.002,
  0.001]), y tras reglas nuevas, −0.005 (IC [−0.016, 0.006]).
- **El daño de 6.23 desapareció.** El sueño de factores costaba 7 093 pasos y 0.065 de anticipación en
  otras semillas. Con episodios reales y ratos seguros, duermen 210 de 272 vidas, 1 320 repasos y 66
  ratos por vida. Todas las muertes son por energía en las dos condiciones, 38 y 36.
- **Lo que cuesta.** La energía de aprender sube 1.0 × 10⁻⁴ por paso (IC [0.9, 1.1]). Las sondas, 159 por
  vida, cuestan 6.3 × 10⁻⁵, el doble que dormir (3.1 × 10⁻⁵).

**Resultado en el examen único: empeora Pong.** Con las 5 semillas del examen ningún mundo empeoraba,
pero las cuatro medidas de Pong y de Breakout tenían la media más baja, y con esos intervalos empatar no
muestra que no dañe. La enmienda 2, fijada antes de correr, llevó esos dos mundos a las 20 semillas
registradas, con esta regla:
- **daña** si alguna de las cuatro medidas empeora con la regla simétrica;
- **no daña** si ninguna empeora y el IC excluye una pérdida mayor que el margen, un desvío entre
  semillas del default, en las cuatro;
- **no concluyente** en cualquier otro caso.

Se decide con las 20, sin volver a ampliar (`experiments/decision_se_enmienda2.py`;
`results/examen/sueno_episodios/enmienda2.json`).

| Medida | Sueño de episodios | Default | Diferencia, IC 95 %, 20 semillas | Margen | Resultado | Las 15 semillas nuevas, aparte |
|---|---|---|---|---|---|---|
| Pong, sesión: golpes por peloteo | 1.03 | 0.99 | +0.04 [−0.14, 0.22] | 0.55 | empata, dentro del margen | +0.10 [−0.12, 0.32] |
| Pong, vida: tasa final | 0.951 | 0.937 | +0.014 [−0.068, 0.095] | 0.084 | empata, dentro del margen | +0.052 [−0.030, 0.133] |
| Pong que evoluciona: nivel final | 12.6 | 14.4 | **−1.85 [−3.48, −0.22]** | 1.5 | **empeora** | −0.93 [−1.90, 0.04] |
| Breakout: ladrillos por episodio | 3.99 | 3.58 | +0.41 [−1.82, 2.64] | 3.9 | empata, dentro del margen | +1.57 [−0.85, 3.99] |

- **Veredicto de la enmienda: daña.** El examen lo juzga «empeora»: mejora los bancos y empeora Pong.
- **Qué pesa en ese resultado.** La semilla 7000, en la que el candidato no aprendió a jugar y quedó en
  el nivel 0, aporta 0.75 de los 1.85 niveles. En las 15 semillas nuevas solas la diferencia es la mitad
  y su intervalo toca el cero. La regla fijaba decidir con las 20, y con ellas se decide.
- **Los demás mundos**, con las semillas del examen: CartPole, MountainCar y W4 empatan; en los bancos,
  el acierto en línea mejora en dos y empata en uno.
- **Cuánto duerme en los juegos.** Casi nada. En las 5 primeras semillas de Pong, del 0 al 0.29 % de los
  pasos; en Breakout, en las 2 examinadas, nunca: la energía está en deuda, la alarma queda pendiente y
  mientras tanto bloquea las sondas siguientes. Lo que guarda el hipocampo es fiel: del 95 al 100 % de los
  episodios tiene la clase que esa entrada trae la mayoría de las veces.

**Diagnóstico de la caída en Pong: la causa no quedó aislada** (descriptivo, semillas piloto, sin tocar
criterios; `experiments/diag_sueno_juegos.py`, resultados en `results/examen/diag_sueno_juegos/`). Se
repitió la vida entera de Pong con variantes que quitan una parte por vez. Diferencias en el nivel final,
pareadas, con IC del 95 %:

| Comparación | Qué separa | Semillas 100 a 119 | Semillas 120 a 139 |
|---|---|---|---|
| Candidato − default | todo | −0.55 [−1.61, 0.51] | −0.05 [−0.98, 0.88] |
| Solo sondas − default | sondearse, sin dormir | −0.80 [−1.57, −0.03] | — |
| Duerme sin aprender − solo sondas | el tiempo dormida | −0.10 [−0.84, 0.64] | — |
| Candidato − duerme sin aprender | el repaso | +0.35 [−0.28, 0.98] | — |
| Sondas cobradas tres veces − default | la energía de las sondas | — | +0.75 [−0.28, 1.78] |
| Candidato sin cobrarle nada − default | dormir y repasar, sin su energía | — | +0.30 [−0.69, 1.29] |

- **El repaso y el tiempo dormida no muestran daño.** Duerme en todas las vidas piloto, unos 270 pasos de
  150 000, casi siempre en el tramo que evoluciona.
- **El costo de energía era la hipótesis y no se confirmó.** En las primeras 20 semillas, la sonda sola
  quedaba apenas debajo del default, una de cuatro comparaciones. La confirmación se escribió antes de
  correr: el costo sería la causa si la sonda cobrada tres veces quedaba debajo de cero. No quedó. Sin
  cobrarla, en una vida que se comprobó, la red con sondas es idéntica al default: la sonda solo actúa por
  su energía.
- **La caída no se reproduce en las semillas piloto.** En las 40 juntas, el candidato queda en −0.30 (IC
  [−0.98, 0.38]), contra −1.85 en las 20 del examen. En el examen no es solo la semilla 7000: sin ella la
  diferencia es −1.16 (IC [−1.95, −0.37]), un cálculo hecho después de ver los datos.
- **Qué se puede afirmar.** O el daño existe y es menor que el medido en el examen, o es en parte azar de
  esas semillas; estos datos no lo deciden. El veredicto no se revisa: las semillas del examen son las que
  juzgan, y las piloto no se usan para decidir.

**Lectura.**

- **El hipocampo de episodios arregló lo que se proponía arreglar.** Con memorias fieles y sueño en ratos
  seguros, W4 deja de sufrir y los tres bancos se sostienen. El sueño ya no enseña lo que el mundo no
  produce.
- **Donde no hay olvido, la pieza solo puede costar.** El default no olvida en W4, y que olvide en Pong no
  está medido. Allí lo esperable, en el mejor caso, es empatar.
- **La energía llena casi no existe en los juegos.** Una regla de sueño que la exige deja la función
  apagada en Breakout y la corre al final de la vida en Pong.

**Qué cuenta como un mundo.** La preinscripción contaba cada banco formal como un mundo; el examen único
([5.9](05-metodos.md#59-examen-único)) los cuenta como uno. Las dos lecturas se escribieron en la enmienda 2 antes de
conocer el resultado:
- (A) cada banco es un mundo: la pieza mejora tres;
- (B) los tres bancos son un mundo: la pieza es «inducida».

La regla vigente es la (B), fijada después en la regla 8 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas)
(metadato: 2026-12-25). No cambia este veredicto: con cualquiera de las dos, una pieza que empeora un
mundo no entra.

**Decisión del 2026-12-25, reemplazada por el veredicto vigente de abajo.** Hay victoria en los bancos y no inferioridad en W4, y falla la
tercera condición: el examen no puede tener ningún mundo que empeore. El sueño de episodios no pasa al
default. No se lee como «deuda de energía» de la regla 8, porque lo que baja en Pong es el nivel que
alcanza, y no solo la energía. Queda como candidato con tests (regla 6): `CerebroTasas(sueno={"memoria":
"episodica", "seguro": True, ...})` y `h3c_lo_vm_se`.

**Segunda medición en Pong: el sueño no daña el mundo que evoluciona, y entra en la versión nueva** (metadato: 2026-12-26). La regla 9 de
[2.5](02-principios.md#25-plan-de-investigación-por-etapas) pide separar una duda de un daño, y la caída del examen no se repetía en las piloto. Se midió de
nuevo con la misma pieza, sin cambios: 90 semillas nuevas, de la 8000 a la 8089, pareadas y en una sola máquina. El tamaño se fijó
antes, para excluir una pérdida del 10 %. Criterios en `experiments/version_criterios.json` (68e46a7b), banco en
`experiments/exp_version.py`, resultados en `results/version/pong/`. Los IC son del 97.06 %, porque estaban previstas dos miradas; alcanzó una.

| Medida | Default | Diferencia [IC] | Pérdida que importa | Resultado |
|---|---|---|---|---|
| Pong que evoluciona: nivel final | 13.81 | **−0.12 [−0.61, 0.36]** | −1.38 | no daña |
| Pong, vida: tasa final | 0.960 | +0.004 [−0.021, 0.030] | −0.096 | no daña |
| Pong, sesión: golpes por peloteo | 1.35 | +0.05 [−0.18, 0.28] | −0.14 | en duda, sin daño demostrado |

- **Los −1.85 niveles del examen no se repiten.** Una pérdida de ese tamaño queda excluida. Las 20 vidas del examen (−1.85 [−3.48, −0.22]) y las 40
  piloto (−0.30 [−0.98, 0.38]) no entraron en la decisión.
- **Vida por vida:** el sueño termina en un nivel más alto en 36, igual en 8 y más bajo en 46. Ninguna vida queda trabada en un nivel bajo, con ni sin sueño.
- **Tampoco gana en Pong.** Duerme en todas las vidas, unos 256 pasos de 150 000, y gasta 22 spikes más por paso (3 %).
- **Desvío.** Al probar el comando de análisis se leyó el parcial con 9 pares. La decisión se tomó con los 90, como estaba escrito.

**CartPole y MountainCar, el hueco que quedaba** (semillas nuevas, 8200 a 8219 y 8200 a 8209; IC del 95 %). Tenían 5 pares cada uno. Se fijó
antes que solo un daño demostrado en el retorno final frenaba la entrada.

| Medida | n | Default sin sueño | Diferencia [IC 95 %] | Resultado |
|---|---|---|---|---|
| CartPole: pasos en pie | 20 | 426.2 | −8.9 [−19.2, 1.4] | no daña |
| CartPole: pasos hasta 110 (menos es mejor) | 20 | 18 140 | −569 [−2 123, 985] | no daña |
| CartPole: spikes por paso | 20 | 705 | **+142 [101, 182]** | gasta 20 % más |
| MountainCar: retorno final | 10 | −193.2 | +1.3 [−1.7, 4.4] | no daña |
| MountainCar: spikes por paso | 10 | 916 | +13 [−6, 33] | igual |

**Veredicto vigente: el sueño de episodios es parte del default desde la versión 0.3.0** (metadato: 2026-12-26).

- **La historia completa en Pong:** −1.85 niveles [−3.48, −0.22] en las 20 vidas del examen, que lo dejaron fuera; −0.30 [−0.98, 0.38] en 40 piloto; y
  −0.12 [−0.61, 0.36] en 90 nuevas, con el tamaño calculado antes. La primera cifra no se repitió. El veredicto anterior se tomó con las reglas de
  entonces y queda registrado arriba.
- **Los parámetros son los medidos,** sin tocar. En los bancos, el default es `h3c_lo_vm_se`.
- **La versión anterior se reproduce bit a bit** con `CerebroTasas(sueno=None)`, o `sin_sueno` por nombre (`tests/test_sueno_default.py`). Los
  experimentos cerrados fijan esa base al correrse.
- **No mezclar.** La medición del silencio de la vida (`agent/progreso`) y la de los desafíos (`agent/desafios`) empezaron contra el default
  anterior y siguen contra él. Sus resultados no se comparan con vidas del default nuevo.

**Lo que cuesta.**

| Dónde | Memoria del hipocampo | Gasto |
|---|---|---|
| `smnist_mir` | 473 200 bytes | 2.2 veces la CPU |
| `pmnist_agem` | 8 044 400 bytes | 1.7 veces |
| `pmnist_hlop` | 4 732 000 bytes | 1.5 veces |
| W4 | sin medir | energía de aprender +1.0 × 10⁻⁴ por paso |
| Pong | 11 800 bytes, iguales a los 15 000 y a los 150 000 pasos: no crece | +22 spikes por paso [9, 36], 3 % |
| CartPole | 478 472 bytes al final de la vida, 46 veces los pesos | +142 spikes por paso, 20 % |
| MountainCar | 685 152 bytes al final de la vida, 45 veces los pesos | sin diferencia clara |

La memoria de los juegos sale de una vida piloto por juego (semilla 400).

**Lo que sigue sin resolver.**

- **No gana en ningún juego.** Su ganancia está en los bancos, contra el olvido. En MountainCar no durmió en ninguna de las 10 vidas, porque la
  energía nunca está llena.
- **La memoria no tiene tope en una vida larga.** Hay un máximo por símbolo y contexto, y el hipocampo sigue abriendo contextos: en CartPole pasa de 24
  asambleas a los 10 000 pasos a 132 a los 50 000. No se vio antes porque solo se había medido en los bancos.
- **Breakout sigue en duda:** +0.41 ladrillos [−1.82, 2.64] en 20 pares, sin daño demostrado ni descartado.
- **En CartPole paga por sondearse y por dormir** donde no se demostró que olvide.
- **Contra el principio rector ([regla 10](02-principios.md#25-plan-de-investigación-por-etapas)):** conserva mejor lo aprendido y no hace que la red deje de aprender lo que ya domina.


**Siguiente forma candidata para la misma función** (propuesta, sin medir; otro mecanismo, no otros
parámetros): **que la consolidación ocurra en la sinapsis, sin sondas, sin repaso y sin dormir.** No se
elige por la caída en Pong, cuya causa no se aisló, sino porque puede ganar fuera de los bancos.

- **Mecanismo.** Cada sinapsis lleva, además de su peso rápido, una o dos variables lentas acopladas en
  los dos sentidos. Lo consistente pasa a la lenta; lo pasajero se cancela, y la lenta tira del peso
  rápido hacia lo que sostuvo mucho tiempo. Es la cadena de
  [Benna y Fusi 2016](https://doi.org/10.1038/nn.4401), del relevamiento de
  [3.8](03-fundamentos-biologicos.md#38-consolidación-contra-la-interferencia).
- **Por qué es otra cosa.** No reactiva la red: no hay spikes de sonda ni de repaso, no hay almacén de
  ejemplos ni ventana de sueño que esperar. La información es la de la propia sinapsis.
- **Por qué puede ganar en más de un mundo.** Es la misma pieza que [6.24](#624-regulación-compuerta-de-la-acción-y-temperatura-por-la-tendencia)
  propone para el actor, puesta en toda la red. En dos vidas de la
  maestría de Pong, la copia congelada no erraba y la red que seguía aprendiendo sí
  ([6.19.1](#6191-prueba-de-maestría)): hay algo que estabilizar allí, además del olvido
  de los bancos. Con la regla 8 vigente, una pieza que solo actúe contra el olvido de los bancos no puede
  entrar.
- **Apoyo.** En refuerzo profundo, con dos y tres tareas simples que se alternan, la red con estas
  sinapsis recupera antes lo aprendido, sin saber cuándo cambia el mundo
  ([Kaplanis et al. 2018](https://arxiv.org/abs/1802.07239)).
- **Dónde chocaron otros.** Ese mismo trabajo no alcanzó a su control en juegos de Atari con redes más
  grandes, y a veces aprende más lento al principio. Los métodos que solo protegen pesos suelen fallar en el aprendizaje por clases
  ([Bhat et al. 2025](https://arxiv.org/abs/2505.21942)); los que combinan una copia lenta con repaso
  andan mejor ([Arani et al. 2022](https://arxiv.org/abs/2201.12604)). Es probable que en `smnist_mir`
  no alcance sola, y que la vía lenta retrase la readaptación.
- **Prueba que la refutaría.** Que no reduzca el olvido en los dos permutados, o que no baje los errores
  de las vidas de Pong que ya juegan bien.

**Y un requisito de la medición:** un mundo de vida donde el default olvide. Sin él, el sueño solo puede
ganar en los bancos ([lo que sigue](01-resumen-y-plan.md#lo-que-sigue), punto 5).

**Limitaciones.** El θ_on elegido quedó en el extremo de la grilla. Los permutados tienen 10 semillas. El
margen de la enmienda, un desvío, es amplio: en las tres medidas que empatan no se excluyen pérdidas
menores. La ampliación a 20 semillas se decidió después de ver las 5 primeras. CartPole, MountainCar y W4
tienen solo 5 semillas en el examen. La causa de la caída en Pong quedó sin aislar. La pieza se comparó con el default del mismo tamaño, sin el control
de capacidad de una red más grande.

### 6.27 Consolidación en la sinapsis: variables lentas en el actor, el crítico y toda la red

En la maestría de Pong ([6.19.1](#6191-prueba-de-maestría)), la copia congelada no erraba y la red que seguía
aprendiendo sí. La hipótesis es que cada peso lleve variables lentas acopladas a la rápida: lo que se repite
se guarda y el ruido se cancela, sin sondas, repaso ni sueño. **La cadena de variables lentas no pasó la
compuerta de la calibración, ni en el actor y el crítico ni en toda la red, y no se midió:** desde el
nacimiento, frena el aprendizaje en los cuatro mundos piloto. **El filtro en sí funciona sobre una política
madura:** baja los errores de 82 a 14 con dificultad fija, y atrasa a la red cuando el mundo cambia. Criterios en
`experiments/consolidacion_criterios.json`, preinscritos antes de calibrar (ad1ceb95); mecanismo en
`bioelastic/dendritas/consolidacion.py`; banco en `experiments/exp_consolidacion.py`; diagnósticos en
`experiments/diag_consolidacion.py`; resultados en `results/consolidacion/`; tests en
`tests/test_consolidacion_sinaptica.py`. Metadato: 2026-12-25.

**Lo que se leyó antes de diseñar** (regla 7 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas): lo que
funcionó y dónde chocaron otros).

- **El modelo.** En [Benna y Fusi 2016](https://arxiv.org/abs/1507.07580), cada sinapsis es una cadena de
  variables cada vez más lentas que se equilibran con sus vecinas, y un recuerdo decae como 1/√t. Con dos
  variables es el modelo de dos estados de la adaptación motora, uno rápido que retiene poco y uno lento que
  retiene mucho ([Smith, Ghazizadeh y Shadmehr 2006](https://pmc.ncbi.nlm.nih.gov/articles/PMC1463025)).
- **En refuerzo.** Con la cadena en cada peso, un DQN chico reaprende más rápido la tarea que vuelve y aprende
  CartPole en línea sin memoria de repaso ([Kaplanis et al. 2018](https://arxiv.org/abs/1802.07239)). Una
  cascada de políticas que se recuerdan entre sí olvida menos ([Kaplanis et al. 2019](https://arxiv.org/abs/1902.00255)),
  y separar un valor permanente de uno transitorio mejora la predicción y el control en un mundo que cambia
  ([Anand y Precup 2023](https://arxiv.org/abs/2312.11669)). Promediar los pesos de un A2C da una política más
  estable, evaluada aparte del entrenamiento
  ([Nikishin et al. 2018](https://izmailovpavel.github.io/files/swa_rl/paper.pdf)).
- **Dónde chocaron.** En redes grandes con Atari, los agentes con la cadena no alcanzaron a sus controles, y el
  trabajo no explica por qué (Kaplanis 2018). La cascada de políticas nace sobreconsolidada, aprende lento al
  principio y le cuesta cambiar de tarea seguido (Kaplanis 2019). La teoría supone cambios equilibrados y sin
  correlación, y los de una red que aprende no lo son
  ([Zenke y Laborieux 2024](https://arxiv.org/abs/2405.16922)).

**Diagnóstico previo: ¿hay algo que filtrar?** (descriptivo, semillas piloto 100 a 109). Desde un paso de la
vida del default, la misma red sigue en copias con el mismo mundo: viva; con el actor y el crítico quietos en su
valor instantáneo; o quietos en la media móvil de sus pesos. La corteza sigue aprendiendo en todas.

| Mundo (paso en que se copia) | Viva | Un décimo de plasticidad | Quieta | Promedio de 3 000 pasos | Promedio de 30 000 pasos |
|---|---|---|---|---|---|
| Pong, dificultad fija (100 000): errores | 64 | 44 | 56 | 43 | **11** |
| Pong, dificultad fija: tasa de golpe | 0.971 | 0.981 | 0.975 | 0.981 | 0.995 |
| Pong en el nivel alcanzado (150 000): tasa de golpe | 0.699 | 0.689 | 0.686 | 0.698 | 0.615 |
| Breakout (100 000): ladrillos por pelota | 3.94 | 3.86 | 3.62 | 3.83 | 3.48 |
| CartPole (40 000): pasos por caída | 481 | 485 | 489 | 470 | 500 |

- Con dificultad fija hay ruido que filtrar: el promedio de 30 000 pasos juega mejor que la red viva, +0.024 de
  tasa (IC [0.003, 0.045]). En un nivel recién alcanzado ese promedio es una política vieja: −0.084 (IC [−0.130, −0.039]).
  En Breakout y CartPole ninguna copia se separa de la viva.
- El ruido es lento. El cuadrado de lo que se mueven los pesos del actor crece en proporción al tiempo entre 500
  y 8 000 pasos, como un camino al azar, sin meseta. Un filtro que sirva tiene que promediar decenas de miles de
  pasos, y en esa escala el mundo que evoluciona ya cambió.

**La pieza** (`CerebroTasas(consolidacion={"variables", "tau", "donde"})`). El peso es la primera de N variables; la
plasticidad cambia solo esa. Cada una intercambia con sus vecinas un flujo proporcional a la diferencia, y cada una
es el doble de ancha y cuatro veces más lenta que la anterior. Un cambio aislado decae a la fracción
1 / (1 + 2 + … + 2^(N−1)); uno que se repite queda. La vuelta de cada variable lenta se habilita cuando pasó su
propia escala de tiempo, como en Kaplanis et al. 2018, para no frenar lo primero que se aprende. El flujo se
integra cada 32 pasos, y toda variable que cambia se cobra como una sinapsis.

**Calibración y compuerta** (semillas piloto 100 a 105, vidas del examen). El puntaje es la diferencia pareada con
el default, en desvíos entre semillas del default, promediada en las cuatro medidas. La regla: si ninguna
configuración supera 0, la forma no se mide.

| Configuración | Puntaje | Pong, tasa final | Pong que evoluciona, nivel | Breakout, ladrillos | CartPole, pasos |
|---|---|---|---|---|---|
| Default | 0 | 0.978 | 14.0 | 3.11 | 401 |
| Actor y crítico, 2 variables, tau 3 000 | −0.38 | 0.954 | 12.2 | 3.57 | 356 |
| Actor y crítico, 2 variables, tau 10 000 | −0.55 | 0.975 | 12.8 | 2.49 | 395 |
| Actor y crítico, 4 variables, tau 3 000 | −2.04 | 0.898 | 10.2 | 2.02 | 323 |
| Actor y crítico, 4 variables, tau 1 000 | −3.59 | 0.768 | 8.7 | 1.59 | 284 |
| Toda la red, 2 variables, tau 10 000 | −0.87 | 0.956 | 12.3 | 2.27 | 392 |
| Toda la red, 2 variables, tau 3 000 | −1.15 | 0.927 | 13.0 | 2.16 | 367 |
| Toda la red, 4 variables, tau 3 000 | −2.37 | 0.868 | 9.7 | 1.76 | 319 |
| Toda la red, 4 variables, tau 1 000 | −5.01 | 0.651 | 4.0 | 1.65 | 268 |

- **La compuerta cierra en las dos formas.** El daño crece con el largo de la cadena. No se corrieron vidas de
  medición, W4 ni los controles de tasa y de capacidad: sin una ganancia en las piloto no había qué controlar.
- **En los bancos** (descriptivo, piloto, toda la red, 2 variables, tau 3 000). En `pmnist_agem`, 2 semillas, el olvido
  baja de 0.28 a 0.19 y el acierto final sube de 62.6 a 65.0 %, y el acierto en línea cae de 80.6 a 70.6 %. En
  `smnist_mir` la secuencia dura 5 000 muestras, menos de lo que tarda en habilitarse la vuelta de la variable
  lenta, y el resultado es el del default; con 4 variables y tau 1 000, que sí actúa, el acierto final cae de 40.4 a
  22.4 %.

**Causa aislada** (descriptivo, Pong, semillas piloto 100 a 109). La cadena se enciende recién en el paso 100 000, sobre
una política madura, con la variable lenta en el promedio de los últimos 30 000 pasos y 30 veces más ancha que la
rápida: el actor de dos vías. El control es la plasticidad del actor y del crítico dividida por 31, la que esa cadena
deja a la larga.

| Desde el paso 100 000 | Viva | Dos vías | Plasticidad / 31 |
|---|---|---|---|
| Dificultad fija, 20 000 pasos: errores en 10 vidas | 82 | **14** | 96 |
| Diferencia con la viva, por vida | | −6.8 [−12.3, −1.3] | +1.4 [−4.9, 7.7] |
| Mundo que evoluciona, 50 000 pasos: nivel final | 10.2 | 8.8 | 7.9 |
| Diferencia con la viva | | −1.4 [−2.2, −0.6] | −2.3 [−3.6, −1.0] |

- **El filtro hace lo que promete, y no es aprender más despacio.** Con dificultad fija erra menos que la
  viva y que el control de tasa (−8.2 errores por vida, IC [−15.7, −0.7]). Congelar o frenar deja a la red en un punto
  cualquiera del camino al azar; la variable lenta la lleva al centro.
- **El precio es el atraso.** La misma inercia que cancela el ruido se opone a los cambios que hacen falta. En una vida
  que empieza de cero, casi todo lo que se aprende en 50 000 a 200 000 pasos es de esa clase: por eso la cadena
  daña en la calibración y daña más cuanto más larga es.
- **La sinapsis sola no puede distinguir los dos casos.** Se comparó, por peso, la media de los cambios al cuadrado sobre
  la media de sus cuadrados, contra el mismo cociente con los signos sorteados por tramos, en 4 semillas. En el actor da
  0.97 veces el sorteado en Pong, 0.70 con el juego fijo ya aprendido y 1.07 cuando el mundo evoluciona; 0.58 en Breakout y
  2.6 en CartPole. Donde más importa, el cambio útil no asoma sobre el ruido de cada peso en 2 000 pasos. Una regla que
  regule cada peso por su consistencia, como la tasa óptima de [Schaul, Zhang y LeCun 2013](https://arxiv.org/abs/1206.1106),
  tendría señal en CartPole y no en Pong.

**Siguiente forma candidata** (propuesta, sin medir; mecanismo distinto). **Dos vías con un vínculo sujeto a la
necesidad.** Un actor rápido y uno lento, y el vínculo entre los dos regulado para toda la red por el rendimiento
propio: con la utilidad estable, la vía lenta retiene a la rápida; cuando la utilidad cae, el vínculo se suelta y la
lenta sigue a la rápida. Es la lógica de g3 llevada al actor, y la señal es de toda la red porque la de cada sinapsis no
alcanza. No es la compuerta de 6.24, que apagaba la plasticidad: acá la red aprende siempre y lo que se regula es a
qué vuelve. Prueba que la refutaría: que la utilidad no caiga a tiempo al subir de nivel, o que el vínculo suelto
no recupere los 1.4 niveles.

**Limitaciones.** La calibración usa 6 semillas y la causa, 10. La grilla no buscó otras razones entre variables. Las
semillas que juzgan la causa son las del diagnóstico previo. **Cambio de máquina:** la grilla de toda la red quedó a
caballo de dos procesadores con distinto redondeo; cada vida se comparó con el default corrido en su misma máquina
(enmienda 3). Las dos enmiendas anteriores agregaron y recortaron la lectura descriptiva de los bancos.

**La cota del circuito lateral.** El defecto latente de [6.25](#625-velocidad-de-aprendizaje-repaso-despierto-y-tercer-factor-en-las-ocultas)
quedó corregido (`bioelastic/dendritas/proyeccion.py`, tests en `tests/test_cota_lateral.py`): una fila de pesos
laterales que pasa de norma 1.5 vuelve a esa norma sin cambiar de dirección. Con eso los pesos quedan finitos con
cualquier entrada finita.

- **Por qué no la corrección propuesta.** Dividir siempre por el máximo entre la potencia media y la del lote cambiaría al
  default en cada lote más potente que la media.
- **Un primer intento falló.** Acotar el paso cuando la potencia de la entrada o la de las salidas laterales pasaba 3
  veces la media sí actuaba en el default: en las primeras actualizaciones, con las filas todavía sin ortogonalizar, la
  potencia de las salidas llega a 5.5 veces la media sin que la regla diverja. Cambió 3 de 20 corridas del examen
  (CartPole 7000 y 7001, Breakout 7002). Las vidas de esta sección corrieron con esa versión en todas las condiciones, el
  default incluido.
- **Verificación.** Un salto de potencia que manda a infinito a la regla sin cota deja los pesos acotados, y la primera
  componente vuelve a norma 1. En el default la norma máxima es 1.196 en los primeros 6 000 pasos de 80 vidas, y la
  cota no actuó. Con la regla sin cota y con ella, corridas en la misma máquina, 18 vidas enteras del
  examen (tres semillas en los cinco mundos y en `smnist_mir`) dan los mismos valores exactos.

### 6.28 Curiosidad y memoria temporal: la novedad como premio y la predicción larga

Dos fallas generales del default. En MountainCar con el premio escaso no explora
([6.21](#621-batería-de-juegos-breakout-mountaincar-y-cartpole)): la necesidad de saber abre la plasticidad y no
mueve la conducta. Y en Pong mira solo el paso siguiente ([6.19.1](#6191-prueba-de-maestría)): con 32 + 32
sitios, la información alcanza para interceptar y la red no pasa del nivel 26. Dos hipótesis: **C**, que lo nuevo
premie la acción cuando la energía baja; **D**, que la salida anticipe también el futuro descontado. **Ninguna
entró al default.** C corrige la falla de MountainCar y mejora Breakout, y empeora Pong, CartPole y la vida en W4.
D no corrige la suya y gasta más en todos los juegos. Criterios en `experiments/curiosidad_criterios.json` y
`results/mundo/criterios_necesidad_cur.json`, preinscritos antes de calibrar y de medir, con cuatro enmiendas
fechadas antes de la primera vida de medición (la última, ab91cb62; parámetros fijados en d6d548cc). Banco en
`experiments/exp_curiosidad.py`; W4 en `experiments/exp_necesidad.py` (`NECESIDAD=cur`); diagnósticos en
`experiments/diag_curiosidad.py`; resultados en `results/curiosidad/`; tests en `tests/test_curiosidad.py`.
Metadato: preinscripción, 2026-12-22; medición y diagnósticos, 2026-12-25.

**Lo que se leyó antes de diseñar** (regla 7 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas): lo que funcionó y
dónde chocaron otros).

- **Qué premiar.** El error de predicción crudo se queda mirando el ruido, el televisor con estática
  ([Burda et al. 2018a](https://arxiv.org/abs/1808.04355), que estudia a gran escala la curiosidad de
  [Pathak et al. 2017](https://arxiv.org/abs/1705.05363)). Lo evitan la destilación de una red al azar
  ([Burda et al. 2018b](https://arxiv.org/abs/1810.12894)), el progreso de aprendizaje
  ([Oudeyer, Kaplan y Hafner 2007](https://doi.org/10.1109/TEVC.2006.890271);
  [Schmidhuber 2010](https://doi.org/10.1109/TAMD.2010.2056368)) y los conteos
  ([Bellemare et al. 2016](https://arxiv.org/abs/1606.01868)).
- **Qué hace el cerebro.** La dopamina responde a lo nuevo y se habitúa; se la modeló como un bono de
  exploración ([Kakade y Dayan 2002](https://doi.org/10.1016/S0893-6080(02)00048-5)). Las personas exploran de
  dos maneras, hacia la información y por azar ([Wilson et al. 2014](https://doi.org/10.1037/a0038199)).
- **MountainCar.** La inferencia activa lo resuelve con el término de información, con un modelo del mundo y
  planificación ([Tschantz et al. 2020](https://arxiv.org/abs/2002.12636);
  [Daniel Noel et al. 2021](https://arxiv.org/abs/2106.02390)), que este cerebro no tiene. Con conteos hay
  resultados en los dos sentidos: a favor, [Tang et al. 2017](https://arxiv.org/abs/1611.04717); en contra,
  [Ma, Zhao y Li 2019](https://arxiv.org/abs/1906.02457), donde la novedad distrae, y
  [Yasui 2020](https://doi.org/10.7939/R3-8FVC-9G30), donde el bono llega después del acto y no se propaga.
- **Predecir más lejos.** La representación sucesora ([Dayan 1993](https://doi.org/10.1162/neco.1993.5.4.613)) y su
  lectura del hipocampo como mapa predictivo
  ([Stachenfeld, Botvinick y Gershman 2017](https://doi.org/10.1038/nn.4650)); neuronas de dopamina con descuentos
  distintos ([Masset et al. 2025](https://doi.org/10.1038/s41586-025-08929-9)); predicciones auxiliares que
  aceleran ([Jaderberg et al. 2017](https://arxiv.org/abs/1611.05397)). **Dónde chocaron:** la ocupación futura depende
  de la política, y como tarea auxiliar la política propia es de las menos útiles
  ([Rafiee et al. 2022](https://arxiv.org/abs/2204.00565)).

**Las piezas**, con los mismos parámetros en todos los mundos.

- **C, curiosidad** (`CerebroTasas(curiosidad=w)`). Cada línea sensorial lleva la cuenta n de su actividad. La
  novedad ν de lo percibido es el promedio de (1 + n)^−1/2 pesado por la actividad: vale 1 al nacer y baja sola.
  Entra al error de TD como premio, w · N · ν. N va de 0 a 1 según cuánto baja la energía: si lo que la red sabe
  sostiene la vida, se apaga.
- **D, grupos prospectivos** (`CerebroTasas(prospectiva=(0.8, 0.95))`). Ocho unidades más en la salida anticipan la
  ocupación futura descontada del símbolo, con horizontes de 5 y 20 pasos. Aprenden por TD y su error baja a las
  ocultas como el de la anticipación. El lado del pasado, las trazas de Laplace, ya se había medido en
  [8.5](08-trabajo-en-curso.md#85-líneas-exploratorias-cambios-de-dominio).
- **Grande**, el control de capacidad: el default con 38 unidades por oculta en lugar de 32, igualado al gasto
  de D en la prueba de humo.

**Calibración de w** (MountainCar, semillas piloto 120 a 129, 100 000 pasos). Las vidas que llegan alguna vez a la
cima suben con w: 0 de 10 el default, y 0, 1, 2, 5, 8 y 9 con w 0.1, 0.3, 1, 3, 9 y 27. Con w 27, las vidas de W4
bajan al 78 % del default en semillas piloto y no pasan el chequeo preinscrito; con w 9, el 91 %. Se midió w 9.

**Resultados.** IC del 95 %, pareado por semilla. En los pasos y los spikes, menos es mejor.

| Prueba | n | Default | C | C − default | D | D − default | Grande |
|---|---|---|---|---|---|---|---|
| MountainCar: retorno final | 20 | −200.0 | −158.1 | **+41.9 [26.3, 57.5]** | −200.0 | 0 | −199.9 |
| MountainCar: vidas que llegan a la cima al menos una vez | 20 | 0 | 13 | | 0 | | 1 |
| MountainCar: vidas que cumplen el criterio (media de 100 episodios en −160) | 20 | 0 | 12 | | 0 | | 0 |
| Breakout: retorno final | 20 | 4.19 | 6.65 | **+2.46 [0.16, 4.75]** | 3.88 | −0.31 [−1.82, 1.21] | — |
| Breakout: vidas que llegan a 3 ladrillos | 20 | 11 | 18 | McNemar 8 a 1 | 8 | 3 a 6 | — |
| Pong, sesión: golpes por peloteo, min 6 a 20 | 30 | 1.32 | 0.75 | **−0.57 [−0.86, −0.28]** | 1.23 | −0.10 [−0.41, 0.22] | — |
| Pong, vida: tasa final | 30 | 0.935 | 0.939 | +0.004 [−0.043, 0.050] | 0.966 | +0.031 [−0.015, 0.078] | — |
| Pong, vida: pasos hasta 0.9 | 30 | 20 167 | 27 833 | **+7 667 [3 543, 11 790]** | 18 167 | −2 000 [−4 799, 799] | — |
| Pong que evoluciona: nivel final | 30 | 13.5 | 12.6 | −0.90 [−1.89, 0.09] | 14.3 | +0.83 [−0.07, 1.73] | — |
| Pong que evoluciona, 32 + 32 sitios: nivel final | 10 | 20.0 | — | | 21.8 | +1.80 [−0.10, 3.70] | 21.1 |
| CartPole: retorno final | 10 | 421 | 366 | **−56 [−96, −15]** | 415 | −6 [−31, 19] | — |
| CartPole: pasos hasta 110 (mediana) | 10 | 18 598 | 11 338 | | 17 342 | | — |
| W4: vida | 136 | 28 753 | 27 880 | −873 [−1 913, 167] | 27 848 | −904 [−1 968, 159] | — |
| W4: anticipación | 136 | 0.951 | 0.953 | +0.002 [−0.002, 0.006] | 0.947 | **−0.004 [−0.008, −0.000]** | — |

- **Qué mide «llega» en MountainCar.** Son dos cosas, y la tabla las separa: la primera llegada a la cima y el
  criterio preinscrito. El 1 de 20 del default en 6.21 es primera llegada; acá, con semillas nuevas, 0 de 20. El
  DQN de 6.21, sin parear, llegó en 20 de 20.
- **Gasto.** D gasta entre 11 y 36 % más de spikes por paso, según el juego; la prueba de humo había dado 14 %. Con 32 + 32 sitios gasta 887 contra 811 de «grande». C gasta lo mismo que el
  default en MountainCar, 4 % menos en Breakout y 10 % más en CartPole.
- **Saturación.** La fracción de unidades ocultas saturadas no cambia con C (0.06 a 0.10, según el juego) y sube con D:
  de 0.041 a 0.071 en Pong con 32 + 32 sitios y de 0.091 a 0.124 en Breakout.
- **La sonda lineal de las ocultas.** Con 32 + 32 sitios, al final de la vida, el punto de llegada de la pelota se lee
  con R² 0.49 en el default, 0.38 con D y 0.47 en «grande». Los niveles alcanzados difieren, así que no es una
  comparación limpia; en el tramo fijo da 0.16 y 0.15. En Breakout, la columna de llegada: 0.71 en el default,
  0.72 con C y 0.77 con D (+0.06, IC [−0.01, 0.13]). En ningún caso las ocultas la dicen mejor que la entrada con
  claridad, y D no hace que la representen mejor.
- **Bancos externos.** Cuentan como un solo mundo (regla 8). Las piezas no actúan ahí: no hay premio ni un paso
  siguiente que anticipar. No aplica.
- **Examen único** ([5.9](05-metodos.md#59-examen-único)), 5 semillas, informativo: C «empeora» (mejora MountainCar; empeora
  CartPole, −102, y el balance de W4); D «sin efecto». Se corrió en otra máquina que el default en caché.

**Veredicto por los criterios preinscritos.**

- **C no entra.** Corrige la falla para la que se diseñó, también contra «grande» (+41.8, IC [26.2, 57.4]), y mejora
  Breakout. Pero empeora Pong y CartPole, y no son pérdidas de energía sino de aprendizaje. En W4, vida − 0.9
  default es positiva (+2 002, IC [994, 3 010]), pero McNemar está en contra, 21 a 10 (p 0.035): no cumple
  la regla 8. El libro atribuye esa pérdida al gasto, con la anticipación igual. No es «deuda de energía», porque
  aprende peor en otros mundos.
- **D no entra.** No gana en ninguna prueba y pierde MountainCar, Breakout, CartPole y Pong en el nivel de la energía. En W4
  cumple la regla 8. Con 32 + 32 sitios, 6 de 10 vidas pasan el nivel 21, el techo del control reactivo, contra
  ninguna del default y 3 de «grande»: el nivel medio empata con los dos, y lo que haya de mejora no se separa de
  agrandar la red.
- Como ninguna cumple, la combinación no se midió. Quedan como candidatas fuera del default, con tests (regla 6).

**Diagnóstico de C** (descriptivo, semillas piloto, sin tocar criterios). Cada variante cambia una sola cosa.
«Sin dirección» paga el mismo premio en momentos al azar; «sin nacimiento» lo apaga en los primeros 4 000 pasos, la
crianza, y sigue contando lo visto; «w 1» lo achica nueve veces; «se apaga al saber» lo corta para siempre cuando la
vida cumple el criterio; «gasto igualado» le cobra el gasto del default.

| Variante | MountainCar: cumplen el criterio (n 10) | CartPole: retorno final contra el default (n 20) | CartPole: pasos hasta 110 contra el default | Pong, sesión, contra el default (n 20) |
|---|---|---|---|---|
| C | 3 | −19 [−59, 22] | −5 174 [−6 553, −3 795] | −0.61 [−0.95, −0.27] |
| Sin dirección | 0 | −19 [−62, 25] | −4 605 [−6 035, −3 175] | −0.67 [−1.01, −0.33] |
| Sin nacimiento | 10 | −2 [−28, 23] | −521 [−1 634, 592] | −0.52 [−0.84, −0.21] |
| w 1 | | +14 [−14, 42] | +498 [−976, 1 973] | −0.12 [−0.68, 0.44] |
| Se apaga al saber | | −24 [−69, 22] | −5 243 [−6 599, −3 886] | |
| Gasto igualado | | −16 [−48, 15] | −5 152 [−6 645, −3 660] | |

- **En CartPole, la causa de la caída del final no quedó aislada.** Los pilotos no la reproducen con claridad: −19, IC
  [−59, 22], contra −56 en la medición y −102 en el examen. Con ese margen ninguna variante se separa de C en el
  final. Lo que deja cada ablación:
  - *Que el premio no se apague cuando la red ya sabe: no hay evidencia.* Se apaga solo, de 0.121 por paso en el primer
    cuarto de la vida a 0.005 en el último. Cortarlo del todo al llegar al criterio, en el paso 3 800 de media, no
    corrige el final (−5 contra C, IC [−20, 10]).
  - *El gasto: no concluyente.* Cobrarle el gasto del default deja el final igual (+2 contra C, IC [−36, 41]).
  - *La escala: sugerente.* Con w 1 termina 33 arriba de C (IC [−3, 69]).
- **El arranque rápido de CartPole sí tiene causa: el premio del nacimiento.** Sin él desaparecen la ventaja de 5 000 pasos
  y el gasto extra (774 spikes por paso contra 924; el default, 770), que si no queda para toda la vida aunque el
  premio se corte. Tampoco es buscar lo nuevo: con el premio al azar arranca igual de rápido. Es un premio grande que
  paga por seguir en pie.
- **En MountainCar el nacimiento estorba.** Sin él, las 10 vidas cumplen el criterio, contra 3 con C, y hace falta la
  dirección: con el premio al azar, ninguna llega ni una vez.
- **En Pong el daño es otro.** Sigue sin el premio del nacimiento y sigue sin dirección. Con C, el premio interno llega
  al 60 % del tamaño del error de TD del default (0.115 contra 0.19), y se cobra haga lo que haga la
  red. Es coherente con un actor que fija actos que no ganaron el premio; no está demostrado. Desde los 10 000 pasos, además, la novedad es 1.4 veces mayor con la pelota lejos de la paleta: lo raro pasa a ser lo que
  sale mal. Con w 1 el daño no se distingue de cero, con un intervalo ancho.
- **En W4** el piloto no separa las variantes: contra el default, C vive −3 969 pasos (IC [−7 982, 44]) y sin nacimiento,
  −2 063 (IC [−5 372, 1 246]). En la medición, el libro da el mayor gasto como causa.
- **La mejora de Breakout no se repite fuera de la medición.** En 10 semillas piloto, C termina −0.62 contra el default
  (IC [−2.64, 1.40]), y en las 5 del examen, −1.66 (IC [−9.72, 6.40]). Ni quitarle la dirección ni quitarle el nacimiento
  la separan de C. Cuenta como ganada por la regla preinscrita, y es frágil: las vidas son bimodales.

**Causa aislada de D** (Pong, semillas piloto 150 a 169; 50 000 pasos).

- **El objetivo no contiene la trayectoria.** Aun con la ocupación futura real, sin error de aprendizaje, el punto de
  llegada se lee con R² 0.21: el símbolo es la posición relativa a la paleta, y la paleta se mueve. Es la
  dependencia de la política que señala la literatura. Los grupos aprenden bien el horizonte corto (R² 0.66 con 0.8)
  y mal el largo (0.27 con 0.95).
- **Lo que enseña no paga lo que cuesta.** Si los grupos aprenden y su error no baja a las ocultas, la sesión y la
  tasa final quedan iguales (enseñar suma +0.07 golpes por peloteo, IC [−0.33, 0.47], y −0.014 de tasa, IC [−0.033, 0.006]).
  Las unidades nuevas suman 107 spikes por paso (IC [70, 143]) y enseñar a las ocultas suma 59 más (IC [31, 88]).

**Siguiente forma candidata para cada función** (propuesta, sin medir; mecanismo distinto, no otros parámetros).

- **Curiosidad por progreso, con su propio crítico.** El premio deja de ser lo poco visto y pasa a ser cuánto
  mejora la predicción de lo que la red percibe: el error lento menos el rápido, por zona de la entrada. Se extingue
  solo en las dos puntas, en lo ya aprendido y en lo que no se puede aprender. Las personas siguen esa señal cuando
  eligen qué explorar ([Ten et al. 2021](https://doi.org/10.1038/s41467-021-26196-w)). Un segundo crítico lleva el
  valor de explorar, para que el de vivir no se infle: separar las dos señales da más robustez a la escala y al
  decaimiento del premio ([Schäfer et al. 2022](https://arxiv.org/abs/2107.08966)), y que un premio interno ayude con el
  premio escaso y dañe en otros juegos ya se había visto
  ([Chen et al. 2022](https://cap.csail.mit.edu/sites/default/files/research-pdfs/Redeeming%20Intrinsic%20Rewards%20via%20Constrained%20Optimization.pdf)).
  Al nacer todavía no hay progreso que medir, y es ahí donde el premio de C es más grande y menos informa. Riesgo: el progreso aparece después
  de visitar; en MountainCar la anticipación de cuatro símbolos se aprende enseguida, así que habría que predecir la
  entrada completa, y eso cuesta. Pruebas que la refutarían: que con el premio al azar en el tiempo rinda igual, o
  que la sesión de Pong siga cayendo.
- **Un modelo directo encadenado, en lugar de la ocupación futura.** La red anticipa su próxima entrada completa dado el
  acto, y aplica esa predicción sobre sí misma unos pasos, como los modelos directos del cerebelo
  ([Miall y Wolpert 1996](https://doi.org/10.1016/S0893-6080(96)00035-4)). El acto queda como entrada y no mezclado en el
  objetivo, que es donde falló D: puede preguntarse adónde va la pelota si la paleta no se mueve. Es general, porque
  todo mundo tiene entrada y acto. Riesgo: el error crece con cada paso encadenado, y encadenar cuesta una propagación
  por paso. Prueba que la refutaría: que el punto de llegada no se lea mejor desde la predicción encadenada que
  desde la entrada.

**Videos.**

- [MountainCar, primera llegada a la cima](../../results/curiosidad/montana/videos/montana_primera_llegada_curiosidad_s4002.mp4),
  episodio 113, con el default en la misma semilla y los mismos pasos. Es la semilla 4002, la primera de la medición
  que llega; en la 4000 y la 4001 no llega ninguna de las dos redes.
- [MountainCar, final de la vida](../../results/curiosidad/montana/videos/montana_comparacion_curiosidad_s4002.mp4), semilla 4002.
- [Breakout, comparación](../../results/curiosidad/breakout/videos/breakout_comparacion_curiosidad_s4000.mp4), semilla 4000, la
  primera de la medición.

**Limitaciones y desvíos.**

- w 27 quedó en el borde de la grilla después de las dos extensiones permitidas: el mejor w de MountainCar puede
  estar más afuera, y el costo en W4 crece con w.
- Breakout tiene 20 semillas y W4 136, por presupuesto. Para W4 estaba previsto llegar a 272 solo si los juegos
  dejaban lugar a que una pieza entrara.
- El entorno se reemplazó por otra máquina durante los diagnósticos, con la medición ya completa. Con otro procesador
  cambia el redondeo y una vida puede separarse: la semilla 4000 de CartPole repite bit a bit con instrucciones AVX-512
  y se separa sin ellas en el episodio 55. En Pong, D se midió en la segunda máquina y el default se corrió de nuevo
  ahí: las 20 vidas dan lo mismo que en la primera. El examen de C y de D se corrió en la segunda y el default en caché, en otra.
- La enmienda 1 dejaba la decisión en el examen de 5 semillas. La 4 la devolvió a la batería propia antes de medir,
  porque 6.24 y 6.25 mostraron que 5 semillas no detectan daños.
- Dos citas de la preinscripción tenían mal el autor: el trabajo de Ma, Zhao y Li figuraba como «Yang et al.» y el de
  Rafiee et al., como «Zheng et al.».

### 6.29 Curiosidad por progreso al aprender y el valor de lo desconocido

La novedad como premio corrige la falta de exploración y daña donde explorar no hace falta
([6.28](#628-curiosidad-y-memoria-temporal-la-novedad-como-premio-y-la-predicción-larga)). La forma que había quedado
propuesta era premiar el progreso al aprender: cuánto mejora la propia anticipación. **El progreso no da señal en
estos mundos, y la pieza no se construyó.** Se pasó a otro mecanismo, **el valor de lo desconocido**, un segundo crítico
sin premio que nace en 1. En semillas piloto resuelve MountainCar en 10 de 10 vidas. **No pasó la compuerta de no daño:
empeora Pong. No se midió en semillas de medición y no entra al default.** Criterios en
`experiments/progreso_criterios.json`, preinscritos antes de la primera vida con la pieza (7439f281); mecanismo en
`CerebroTasas(desconocido=w)`; banco en `experiments/exp_progreso.py`; diagnósticos en `experiments/diag_progreso.py`,
`diag_desconocido.py` y `diag_des_pong.py`; resultados en `results/progreso/`; tests en `tests/test_progreso.py`.
Metadato: 2026-12-26. **Todo lo que sigue sale de semillas piloto (200 a 229).**

**Lo que se leyó antes de diseñar** (regla 7 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas): lo que funcionó y
dónde chocaron otros).

- **El progreso como premio.** Se extingue con lo aprendido y no paga el ruido
  ([Schmidhuber 2010](https://www.ece.uvic.ca/~bctill/papers/ememcog/Schmidhuber_2010.pdf)). Tiene que medirse por
  zona: comparar errores de situaciones distintas premia cambiar de actividad y no aprender
  ([Oudeyer, Kaplan y Hafner 2007](https://adapt.informatik.hu-berlin.de/pub/papers/ims.pdf)). Las personas lo usan para
  elegir qué estudiar, junto con el porcentaje de aciertos ([Ten et al. 2021](https://www.nature.com/articles/s41467-021-26196-w)).
  Dirige bien la atención de un modelo del mundo ([Kim et al. 2020](https://arxiv.org/abs/2007.07853)), y una forma
  reciente aprende el error que se esperaba en cada situación ([Hou, An y Du 2025](https://arxiv.org/abs/2509.25438v2)).
- **Dónde chocó.** El premio llega tarde respecto del acto (Schmidhuber 2010). En MountainCar ya había fallado: el modelo
  aprende la dinámica demasiado pronto y el premio queda casi en cero
  ([Achiam y Sastry 2017](https://arxiv.org/abs/1703.01732)).
- **Separar los críticos.** Da robustez a la escala del premio cuando también se separan las políticas
  ([Schäfer et al. 2022](https://arxiv.org/abs/2107.08966)). Dos salidas de valor, por sí solas, no mostraron ventaja en
  el caso episódico ([Burda et al. 2018b](https://arxiv.org/abs/1810.12894)). Con críticos lineales sobre los mismos
  rasgos y con las mismas constantes, no puede haberla: la suma de los dos aprende igual que uno solo con los dos premios.
- **Bonos que dañan.** Pasa en los juegos donde explorar no es el problema
  ([Taïga et al. 2019](https://arxiv.org/abs/1908.02388)). Regular su peso según el premio externo lo reduce
  ([Chen et al. 2022](https://cap.csail.mit.edu/sites/default/files/research-pdfs/Redeeming%20Intrinsic%20Rewards%20via%20Constrained%20Optimization.pdf)).
- **Un valor que nace alto.** Los valores E son un contador de visitas que se propaga: un segundo valor, sin premio, que
  nace alto y baja con la experiencia. Resuelven el MountainCar escaso, con episodios de 1 000 pasos
  ([Choshen, Fox y Loewenstein 2018](https://arxiv.org/abs/1804.04012)). Chocan con las redes profundas, donde la
  generalización borra el optimismo de lo no visitado ([Rashid et al. 2020](https://arxiv.org/abs/2002.12174)). Acá los
  rasgos son las líneas sensoriales, que son fijas.

**Diagnóstico 1: el progreso no da señal** (vidas del default; 10 en MountainCar, 6 en CartPole y 6 en Pong). Cada línea
sensorial lleva una media rápida y una lenta del error de anticipar, con el reloj de sus propias visitas; el progreso es
la lenta menos la rápida. Se midió con dos errores: el del símbolo que la red ya anticipa y el de la entrada completa,
con un modelo directo lineal.

- **En la entrada completa no hay nada que aprender en lo nuevo.** El error relativo es 0.002 desde el paso 4 000: el modelo
  generaliza a los lugares sin visitar. Si las medias nacen en 1 aparece una señal que apunta a la frontera, pero es
  idéntica a la que da un error constante: es un conteo de visitas, o sea novedad con otro nombre.
- **En el símbolo propio, la señal es un artefacto.** Apunta a los lugares de más energía mecánica, los útiles: +0.035, IC
  [0.030, 0.041], entre el 10 % más alto y el 25 % más bajo, de 4 000 a 20 000 pasos. Pero la red final congelada, que no
  aprende, leída sobre la misma vida, da +0.039. La diferencia, el progreso real, es −0.004, IC [−0.009, 0.002]. Lo que se
  ve es mezcla de situaciones distintas dentro de una zona, el choque que describen Oudeyer, Kaplan y Hafner.
- **No es que al default le falte ver terreno nuevo.** En 6 vidas que sí recorren la montaña (C sin el premio del
  nacimiento), el progreso real tampoco apunta hacia arriba: −0.034, IC [−0.045, −0.022].
- **Se extingue, como se esperaba.** El progreso medio es +0.016 en los primeros 4 000 pasos de MountainCar y 0.0001 desde
  los 20 000. En CartPole y Pong no se distingue de cero desde los 20 000.

**La pieza: el valor de lo desconocido.** Un segundo crítico lleva cuánto queda por conocer desde cada lugar. Nace en
1 en cada línea sensorial y aprende, con la regla y las constantes del primero, que ahí no hay nada más que hallar: baja con las
visitas y queda alto en lo que lleva a lo no visitado. El actor aprende con δ + w · N · δ_u, donde δ_u = γ V_u(x′) − V_u(x) es
el cambio de lo que queda por conocer y N, la necesidad de 6.28. El crítico de la vida aprende solo con δ. No paga por
estar en un lugar, y al nacer δ_u vale apenas γ − 1. El único parámetro es w.

**Diagnóstico 2: esta señal sí existe** (las mismas vidas). En el paso 10 000, V_u va de 0.06 en el fondo del valle a 0.9 en
las energías sin visitar. Entre lo visitado, la diferencia de alto a bajo es +0.068, IC [0.055, 0.081], contra +0.007 de la novedad
de C. En el último quinto de la vida, |δ_u| es 0.0003 en Pong y 0.0019 en CartPole, contra 0.16 y 0.029 del error de TD.

**Calibración en MountainCar** (semillas 210 a 219, 100 000 pasos). Cumplir es llegar a una media de −160 en 100
episodios. El control por energía de [6.21](#621-batería-de-juegos-breakout-mountaincar-y-cartpole), sin aprendizaje, saca −129.0.

| Condición | Cumplen | Llegan a la cima | Retorno final | Pasos hasta −160 | Primera cima, episodio (mediana) | Spikes por paso |
|---|---|---|---|---|---|---|
| Default | 0 de 10 | 0 | −200.0 | — | — | 949 |
| Default con 38 + 38 ocultas | 0 | 0 | −200.0 | — | — | 1 057 |
| Valor de lo desconocido, w 3 | 3 | 3 | −181.4 | 93 316 | — | 1 014 |
| w 10 | 8 | 10 | −144.4 | 49 405 | 55 | 955 |
| w 30 | **10** | 10 | **−128.4** | 21 078 | 26 | 804 |
| w 100 | 10 | 10 | −128.8 | 17 144 | 16 | 763 |
| w 30, repartido al azar en el tiempo | 0 | 0 | −200.0 | — | — | 975 |
| C, la novedad como premio (6.28) | 6 | 7 | −157.0 | 72 092 | 259 | 934 |
| C sin el premio del nacimiento | 10 | 10 | −132.7 | 38 862 | 117 | 958 |

- Con w 30, contra el default: +71.6 de retorno, IC [65.6, 77.5]. Contra C: +28.6, IC [1.0, 56.2]. Contra C sin nacimiento
  empata el final (+4.3, IC [−8.2, 16.8]) y llega 17 784 pasos antes, IC [9 073, 26 495].
- La dirección es lo que cuenta: el mismo δ_u repartido al azar no lleva a ninguna vida a la cima. Agrandar la red, tampoco.

**La compuerta de no daño** (20 vidas piloto pareadas con el default, semillas 210 a 229). Una medida se da por dañada si
el IC queda entero del lado malo o si la media empeora más de medio desvío entre semillas del default. Diferencia con el
default; en negrita, las dañadas:

| Medida | w 10 | w 30 | w 100 |
|---|---|---|---|
| Pong, sesión: golpes por peloteo | −0.14 [−0.53, 0.24] | **−0.39 [−0.67, −0.11]** | **−0.52 [−0.77, −0.27]** |
| Pong, tasa final | **−0.070 [−0.143, 0.002]** | **−0.129 [−0.224, −0.035]** | **−0.273 [−0.399, −0.147]** |
| CartPole, retorno final | +9 [−13, 32] | −9 [−37, 20] | **−178 [−246, −110]** |
| CartPole, pasos ganados hasta 110 | +3 324 [1 025, 5 623] | +4 114 [2 059, 6 169] | **−15 448 [−20 734, −10 163]** |
| W4, vida | +1 241 [−1 083, 3 566] | −877 [−3 000, 1 245] | **−3 960 [−8 165, 246]** |
| W4, anticipación | −0.001 [−0.010, 0.009] | **−0.015 [−0.023, −0.007]** | **−0.060 [−0.083, −0.037]** |

**Veredicto.** Ningún w pasa. Con w 3 no llegan a cumplir 5 de 10 vidas en MountainCar, el mínimo fijado. Con w 10 falla una sola de las seis medidas,
la tasa final de Pong, por la regla del medio desvío y con un IC que toca el cero; dos de las 20 vidas quedan en 0.43 y 0.44,
y la peor del default, en 0.89. La regla estaba fijada y no se tocó: sin w elegido no hubo medición, y Breakout
no se corrió. Queda como candidata fuera del default, con tests.

**Causa del daño en Pong** (descriptivo, w 30, 20 semillas piloto, 50 000 pasos). Cada variante cambia una sola cosa.

| Variante | Tasa final contra el default | Vidas bajo 0.8 |
|---|---|---|
| Default (0.975) | | 0 de 20 |
| La pieza | −0.129 [−0.224, −0.035] | 6 |
| Repartida al azar en el tiempo | −0.136 [−0.252, −0.020] | 5 |
| Solo los primeros 4 000 pasos | −0.036 [−0.101, 0.029] | 1 |
| Solo los primeros 10 000 pasos | −0.087 [−0.167, −0.007] | 3 |
| Solo desde el paso 4 000 | −0.170 [−0.268, −0.073] | 7 |
| Los primeros 10 000, y después se resta del actor lo que δ_u le enseñó | −0.115 [−0.227, −0.003] | 4 |

- **Apunta al tamaño de la señal y no a lo que señala:** sin dirección también daña, y no se distingue de la pieza (−0.007, IC
  [−0.151, 0.137]). Es el mismo resultado que en 6.28 con otro mecanismo.
- **No es el nacimiento.** Apagarla en los primeros 4 000 pasos no evita el daño, y dejarla solo ahí lo reduce (+0.093 contra
  la pieza, IC [0.012, 0.175]).
- **Llega cuando se forma la política.** Entre los pasos 4 000 y 10 000, lo que recibe el actor de la pieza mide 0.16 por
  paso, casi lo mismo que el error de TD, 0.18. Es una segunda enseñanza del tamaño de la primera, sin relación con
  golpear la pelota.
- **Restar del actor lo escrito, en el paso 10 000, no rescata a estas 20 vidas** (−0.028 contra no restarlo, IC
  [−0.178, 0.121]). El intervalo es ancho y la lectura cambió: con 60 vidas y un control directo, lo escrito sí es la causa
  ([6.33](#633-explorar-en-la-elección-y-no-en-el-aprendizaje)).
- **La necesidad no distingue los dos casos.** N mira si la energía baja, y en Pong baja mientras la red todavía aprende.
  En MountainCar el error de TD es 0.02 y no hay nada que interferir; en Pong es diez veces mayor.

**Siguiente forma candidata** (propuesta, sin medir; mecanismo distinto). **Explorar en la elección y no en el
aprendizaje.** El valor de lo desconocido se lleva por acto, y sesga qué acto se elige; el actor aprende solo del error
de TD de la vida, con lo que pasó. Las formas probadas hasta ahora, C, C sin nacimiento y esta, le enseñan al actor con una
señal ajena a la vida, y las tres dañan Pong. Así, lo que explora no se escribe en ningún peso de la conducta y desaparece cuando no
queda nada por conocer. Riesgo: un sesgo mayor que las preferencias del actor manda igual, así que el acto elegido deja de
ser el de la política que aprende. Pruebas que la refutarían: que la tasa final de Pong siga cayendo, o que el auto no llegue a la
cima cuando el actor no aprende a explorar.

**Video** (semilla piloto 210, la primera de la calibración).

- [MountainCar, primera llegada a la cima](../../results/progreso/montana/videos/montana_primera_llegada_desconocido_s210.mp4)
  con el valor de lo desconocido, episodio 26, y el default en la misma semilla y los mismos pasos.
- [MountainCar, final de la vida](../../results/progreso/montana/videos/montana_comparacion_desconocido_s210.mp4).

**Limitaciones.**

- No hay semillas de medición: los números de MountainCar son de 10 vidas piloto, las mismas con las que se calibró w.
- La compuerta es estricta con las medidas de vidas bimodales: dos vidas trabadas de 20 alcanzan para cerrarla.
- La red congelada es la del final de la vida. En Pong anticipa algo peor que la viva, así que ahí el progreso real es menos
  exacto.
- El progreso se midió con zonas de una línea sensorial y dos errores. Otro mundo, con cosas que se tarden en aprender,
  podría dar señal.
- Quedan sin usar las semillas reservadas para medir: 4200 a 4229 en los juegos y 5000 a 5135 en W4.
- Los controles de MountainCar y las variantes de Pong se corrieron después de cerrada la compuerta, y no deciden nada.

### 6.30 Modo de bajo consumo: la deuda baja la actividad de las ocultas

En los juegos la red vive con hambre. La hipótesis es que, si la deuda baja la actividad de las ocultas sin tocar la
política ni la temperatura, la red gasta menos por la misma conducta, sale antes de la deuda y no rinde menos.
**La pieza no entra al default.** Gasta entre 18 y 33 % menos de spikes y ningún juego empeora, pero en el Pong que
evoluciona no se pudo descartar una pérdida, y no se distingue de una red más chica con el mismo gasto. **La causa de fondo
es que la deuda no limita el rendimiento:** el default sin pagar ni un spike no juega mejor en ningún mundo, y juega
peor en dos. Criterios en `experiments/bajo_consumo_criterios.json`, preinscritos antes de calibrar (c6dcdb81); banco en
`experiments/exp_bajo_consumo.py`; diagnósticos en `experiments/diag_bajo_consumo.py` y
`experiments/diag_energia_gratis.py`; resultados en `results/bajo_consumo/`; tests en `tests/test_bajo_consumo.py`.
Metadato: 2026-12-26.

**Lo que se leyó antes de diseñar.**

- **Corteza.** Con restricción de alimento, la corteza visual del ratón usa 29 % menos ATP en sus corrientes excitatorias
  y pierde precisión: la sintonía se ensancha 32 %. La tasa de spikes no cambia, y la leptina, la señal de reserva, lo
  revierte ([Padamsey et al. 2022](https://doi.org/10.1016/j.neuron.2021.10.024)). Un modelo de código óptimo con
  presupuesto de energía y tasa fija reproduce ese ensanchamiento
  ([Hung et al. 2025](https://arxiv.org/abs/2507.07874)).
- **Drosophila.** En ayuno, la mosca deja de formar la memoria aversiva de largo plazo, que es cara, y conserva una más
  barata; forzarle la cara le acorta la supervivencia
  ([Plaçais y Preat 2013](https://www.bio.espci.fr/sites/www.bio.espci.fr/IMG/pdf/placaispreat2013_.pdf)). Aprender una
  asociación le cuesta unos 100 mJ, con mucha incertidumbre
  ([Girard et al. 2023](https://nottingham-repository.worktribe.com/OutputFile/16497270)).
- **Diferencia declarada.** En la corteza baja el costo por spike y no la cantidad. Acá el mundo cobra spikes, así que
  la misma función, gastar menos con deuda, se hace bajando la actividad.

**Diagnóstico previo** (semillas piloto 100 a 105). La necesidad de energía es mayor que 0 en el 99.7 % de los pasos de
Pong, en el 100 % de Breakout y de MountainCar y en el 58 % de CartPole. Subir una unidad el umbral de las ocultas de una
red madura baja el gasto entre 11 y 18 % sin una pérdida clara en 20 000 pasos. Las unidades tónicas, que disparan
casi constante, son el 16 % del gasto de las ocultas en Breakout, el 8 % en CartPole y menos del 1 % en los otros dos. Que la corteza deje de
aprender ahorra más, entre 17 y 41 %.

**La pieza** (`CerebroTasas(bajo_consumo={"kappa", "tau"})`). La necesidad de energía de g3, filtrada con 1 000 pasos, da m
entre 0 y 1, y el umbral de todas las ocultas sube κ m en la entrada de su sigmoide, al percibir y al aprender. Con la
reserva llena es el default bit a bit. La calibración (semillas 100 a 105) eligió κ 1 por la regla preinscrita:
puntaje de rendimiento −0.04 y 21 % menos de gasto variable; con κ 0.5, −0.16; con κ 2, −0.81.

**Medición** (semillas 7000 a 7019, y 7000 a 7009 en MountainCar; default corrido de nuevo en la misma máquina). El ahorro de
spikes gana por construcción, así que solo cuenta como mejora si el rendimiento es no inferior, con un margen de un desvío
entre semillas del default. Controles con las mismas semillas: el default con 25 unidades por oculta, que iguala el
gasto en las piloto, y el mismo umbral más alto desde el nacimiento, sin mirar la energía.

| Medida | Default | Bajo consumo | Diferencia con el default | Red de 25 | Umbral fijo |
|---|---|---|---|---|---|
| Pong, sesión: golpes por peloteo | 0.99 | 1.14 | +0.15 [−0.13, 0.42] | 1.25 | 1.19 |
| Pong, vida: tasa final | 0.937 | 0.953 | +0.015 [−0.071, 0.102] | 0.980 | 0.977 |
| Pong que evoluciona: nivel final (margen 0.995) | 14.40 | 13.85 | −0.55 [**−1.35**, 0.25] | 13.45 | 13.45 |
| Breakout: ladrillos por episodio | 3.69 | 5.29 | +1.60 [−0.50, 3.71] | 3.97 | 3.50 |
| CartPole: pasos en pie | 406.8 | 421.8 | +14.9 [−10.6, 40.5] | 413.2 | 426.0 |
| MountainCar: retorno | −200 | −200 | 0 | — | — |
| Pong: spikes por paso | 762 | 512 | −250 [−287, −213] | 604 | 445 |
| Breakout: spikes por paso | 957 | 756 | −201 [−250, −152] | 761 | 786 |
| CartPole: spikes por paso | 809 | 662 | −147 [−193, −101] | 612 | 545 |
| MountainCar: spikes por paso | 917 | 658 | −259 [−295, −223] | — | — |
| Pong: fracción de la vida con E < 0 | 0.51 | 0.33 | −0.18 [−0.26, −0.09] | 0.36 | 0.27 |
| CartPole: fracción de la vida con E < 0 | 0.40 | 0.19 | −0.21 [−0.29, −0.12] | 0.21 | 0.14 |

- **Contra el default.** Ningún juego empeora. Breakout, CartPole y MountainCar mejoran por energía. Pong queda **no
  concluyente**: el nivel puede haber bajado hasta 1.35, más que el margen. La decisión exigía que ningún mundo quedara
  así, y no se amplían semillas.
- **Contra la red de 25 unidades.** Empata en las cinco medidas de rendimiento, con el mismo gasto en Breakout y CartPole y 92
  spikes menos en Pong. No queda probado que aporte algo que no se obtenga achicando la red.
- **Contra el umbral fijo.** Gana Breakout (+1.79, IC [0.03, 3.55]), una de cinco medidas y por poco, y empata las demás.
- **Veredicto preinscrito: no entra.** La enmienda 3 habilitaba una confirmación en 100 semillas nuevas solo si la pieza se
  distinguía de los dos controles; no se distinguió, y no se corrió. W4 tampoco: la decisión ya no podía cambiar
  (enmienda 2). Queda como candidata fuera del default, con tests.

**Causa: la deuda no es lo que limita a la red** (descriptivo, semillas piloto 190 a 199, vidas enteras). El mismo default,
pagando sus spikes y sinapsis o sin pagarlos. Es el techo de cualquier pieza que solo ahorre energía.

| Medida | Paga | Gratis | Gratis − paga |
|---|---|---|---|
| Pong, dificultad fija: tasa de golpe, pasos 10 000 a 50 000 | 0.951 | 0.857 | −0.094 [−0.215, 0.026] |
| Pong que evoluciona: nivel final | 14.8 | 11.4 | **−3.4 [−6.7, −0.1]** |
| Breakout: ladrillos por episodio | 4.93 | 4.92 | −0.01 [−3.55, 3.53] |
| CartPole: pasos en pie | 427 | 411 | **−16 [−28, −5]** |

- **Con energía gratis la red no aprende mejor, y en dos mundos aprende peor.** Es lo que se espera de una recompensa que es la
  reducción del impulso: con la reserva llena, acertar no premia. Esa explicación no está aislada: la necesidad
  también abre la compuerta g3.
- Cierra una hipótesis que venía de [6.19.1](#6191-prueba-de-maestría): la deuda acompaña a las vidas malas, y sacarla no las
  mejora. Ahorrar vale por el tercer nivel de la prioridad, la energía, y por la vida donde la deuda mata, como en W4.

**¿Es el default más grande de lo que necesita?** Depende del mundo. Con 25 unidades por oculta en lugar de 32, Breakout y
CartPole empatan con 20 a 24 % menos de spikes. El Pong que evoluciona pierde 0.95 niveles (IC [−1.79, −0.11]): ahí la
capacidad se usa. Achicar el default no es gratis.

**Siguiente forma candidata** (propuesta, sin medir; mecanismo distinto). **Que la deuda no pague aprendizaje que no hace
falta.** Hoy g3 abre la plasticidad de la corteza con hambre aunque la anticipación ya sea buena, y aprender es hasta el
41 % del gasto. La mosca hace lo contrario: con hambre corta la memoria cara. La forma es que la necesidad de energía
abra la plasticidad solo si además queda error de anticipación por bajar. Se juzga por no inferioridad en los juegos y
por vida en W4, no por rendimiento. Prueba que la refutaría: que la anticipación se deteriore, como cuando se congeló la
corteza en 6.24.

**Limitaciones.** 20 semillas, con vidas bimodales en Breakout. El ancho de la red chica se igualó en 3 semillas piloto, y en
la medición gasta 18 % más que la pieza en Pong. El diagnóstico del techo tiene 10 semillas.

### 6.31 Actor de dos vías con el vínculo sujeto a la necesidad: diagnóstico previo

En [6.27](#627-consolidación-en-la-sinapsis-variables-lentas-en-el-actor-el-crítico-y-toda-la-red), una vía lenta que
retiene a la rápida cancela el ruido de una política madura y atrasa a la red cuando el mundo cambia. Hipótesis: si el
vínculo es firme cuando a la red le va bien y se suelta cuando no, queda la mejora sin el atraso. **No pasó la compuerta del
diagnóstico, cumple una de cuatro condiciones, y no se llevó al cerebro.** La mejora con dificultad fija se repite en
semillas nuevas, y el atraso también: la señal elegida mide si la red se sostiene, no si le queda algo por aprender.
Criterios en `experiments/dos_vias_criterios.json`, preinscritos antes de correr (e68e5712); script en
`experiments/diag_dos_vias.py`; resultados en `results/dos_vias/diagnostico/`. Metadato: 2026-12-26.

**Mecanismo.** Cada peso del actor y del crítico tiene una vía lenta u, y un vínculo s, uno para toda la red, regula las dos
direcciones. Con s = 1 la lenta atrae a la rápida (tau 1 000 pasos) y la sigue despacio (30 000); con s = 0 no la atrae y
la sigue rápido (1 000).

**La señal** se eligió fuera de línea, en las semillas ya usadas 100 a 103. Fracción de pasos con el vínculo suelto:

| Señal | Al nacer | Dificultad fija, ya aprendida | Mundo que evoluciona |
|---|---|---|---|
| El balance de energía cae respecto de su propia media lenta | — | 0.17 | 0.22 |
| El balance es negativo: la red no se sostiene con lo que gana | 0.88 | 0.06 | 0.24 |

La primera casi no separa los casos. Se preinscribió la segunda: s = clip(1 + b / (0.25 G), 0, 1), con b el balance propio
por paso (tau 1 000) y G el gasto propio (tau 20 000), y s = 1 con la reserva llena. Usa la misma información que g3.

**Diagnóstico** (Pong, 20 semillas nuevas, 170 a 189). Desde el paso 100 000 de una vida del default, la misma red sigue en
tres condiciones y cuatro copias. «Siempre suelto» es el default. «Al azar» repite la serie de s de la pieza corrida en el
tiempo: la misma frecuencia, sin relación con la necesidad.

| Condición y medida | Siempre suelto | Siempre firme | Según la necesidad | Al azar | Necesidad − suelto | Necesidad − azar |
|---|---|---|---|---|---|---|
| Dificultad fija, 20 000 pasos: errores por vida | 4.00 | 1.15 | **1.00** | 1.55 | **−3.0 [−4.7, −1.3]** | −0.6 [−1.1, 0.0] |
| Mundo que evoluciona, 50 000 pasos: nivel final | **10.50** | 9.15 | 9.65 | 9.30 | −0.85 [−1.64, −0.06] | +0.35 [−0.16, 0.86] |
| Salto de golpe al nivel 8, 50 000 pasos: errores por vida | **217** | 292 | 263 | 252 | +46 [24, 68] | +11 [−3, 24] |
| Fracción media de vínculo firme en las tres | 0 | 1 | 0.95, 0.83 y 0.76 | las mismas | | |

| Compuerta preinscrita | Resultado |
|---|---|
| 1. Conserva al menos la mitad de la mejora con dificultad fija | Cumple: toda |
| 2. No pierde niveles: media de −0.5 o más, y límite inferior mayor que −1 | No cumple: −0.85, y −1.64 |
| 3. No empeora con el mundo recién cambiado | No cumple: 46 errores más por vida |
| 4. Le gana al azar en alguna condición y no pierde en ninguna | No cumple: empata en las tres |

- **La mejora con dificultad fija se repite** en semillas independientes: 80 errores en 20 vidas del default contra 23 con
  el vínculo firme. En 6.27, 82 contra 14 en 10 vidas.
- **El atraso también:** el vínculo firme pierde 1.35 niveles (IC [−2.16, −0.54]) y suma 75 errores tras el salto. La pieza
  recupera algo más de un tercio, y no se distingue de soltar el vínculo al azar con la misma frecuencia.
- **Causa: sostenerse no es haber terminado de aprender.** Un mundo más rápido también paga más seguido. La pelota llega cada 90
  pasos en el nivel 0 y cada 40 en el nivel 8. Con el gasto de la red, de 1.0 a 1.25 × 10⁻³ por paso, el punto de
  equilibrio baja de una tasa de golpe de 0.76 a 0.85 en el nivel 0 a una de 0.56 a 0.60 en el nivel 8. La red juega ahí a
  0.79: gana energía, el vínculo queda firme el 76 % del tiempo, y todavía tenía de dónde mejorar.
- Es la tercera señal propia que no distingue «ya sé» de «me falta»: tampoco sirvieron la sorpresa del error de TD
  ([6.24](#624-regulación-compuerta-de-la-acción-y-temperatura-por-la-tendencia)) ni la consistencia de los cambios en cada
  sinapsis (6.27).

**Siguiente forma candidata** (se probó después, en [6.32](#632-elegir-entre-la-red-que-aprende-y-su-promedio-diagnóstico-previo-y-cierre-de-la-línea), y no pasó). **Elegir en lugar de atraer.** La vía rápida aprende
siempre y sin freno, y es el default intacto. La lenta es su promedio y no la toca. Las dos se turnan para actuar en
tramos, cada una lleva la cuenta de lo que rinde, y actúa más la que rinde más, como en el arbitraje entre el hábito y el
sistema dirigido ([Daw, Niv y Dayan 2005](https://doi.org/10.1038/nn1560)). No hace falta detectar cambios ni saber si
queda por aprender: basta comparar dos conductas en el mismo mundo. El diagnóstico de 6.27 dice que hay qué elegir: con
dificultad fija el promedio erra 11 veces contra 64, y en un nivel recién alcanzado juega 0.084 peor. Riesgo: distinguirlas
pide cientos de llegadas, y el turno de la vía mala se paga. Prueba que la refutaría: que las llegadas necesarias para
decidir superen lo que dura un nivel.

**Limitaciones.** Un solo mundo. Las copias salen de una política madura del default, no de una vida entera con las dos vías. La
fracción que suelta el vínculo se eligió en cuatro semillas.

### 6.32 Elegir entre la red que aprende y su promedio: diagnóstico previo y cierre de la línea

Después de [6.31](#631-actor-de-dos-vías-con-el-vínculo-sujeto-a-la-necesidad-diagnóstico-previo) quedaba una forma: no atraer
la vía rápida hacia su promedio, sino dejar que actúe la que rinde más. Antes de construirla se preguntó si la red puede saber
a tiempo cuál es. **No puede, y la pieza no se construyó.** Por los errores hacen falta 9 veces más pasos de los que dura un
nivel, y ninguna de cuatro señales propias alcanza. Además, cuando el mundo cambia no apareció una diferencia que elegir. **Con
esto se cierra la línea del filtro del actor.** Criterios en `experiments/eleccion_vias_criterios.json`, preinscritos antes de
correr (1389b484); script en `experiments/diag_eleccion_vias.py`; resultados en `results/eleccion_vias/`. Metadato: 2026-12-26.

**Lo que se leyó.**

- **Arbitraje.** El control pasa al sistema más confiable ([Daw, Niv y Dayan 2005](https://doi.org/10.1038/nn1560)). En personas, la
  confianza en el sistema de hábitos se sigue con la media del error de recompensa sin signo, y el control se reparte en forma
  graduada ([Lee, Shimojo y O'Doherty 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC3968946)). Son dos sistemas distintos, cada
  uno con su propio error; acá las dos vías comparten el crítico.
- **Elegir entre algoritmos que aprenden.** Un bandido puede ganarle al mejor algoritmo del conjunto, y los que se parecen
  mucho cuestan de distinguir ([Laroche y Féraud 2018](https://arxiv.org/abs/1701.08810)). Al que actúa poco le llega poca
  experiencia, y sin supuestos de estabilidad ningún árbitro tiene garantías
  ([Agarwal et al. 2017](https://arxiv.org/abs/1612.06246)).
- **Comparar políticas con confianza** pide cientos de trayectorias en tareas chicas, y las razones de probabilidad traen colas
  pesadas ([Thomas, Theocharous y Ghavamzadeh 2015](https://people.cs.umass.edu/%7Epthomas/papers/Thomas2015b.pdf)).

**La cuenta con los errores** (datos de 6.27, potencia 0.8):

| Situación | Vía rápida | Promedio de 30 000 pasos | Llegadas por vía | Pasos para las dos |
|---|---|---|---|---|
| Dificultad fija | 0.971 | 0.995 | 445 | 81 000 |
| En el nivel alcanzado | 0.701 | 0.618 | 507 | 32 000 |

Un nivel dura 3 579 pasos de mediana, con cuartiles de 2 301 y 8 505.

**Señales más ricas que el error** (10 semillas nuevas, 300 a 309). Sobre una política madura de Pong, las dos vías se turnan al
azar en tramos de 500 pasos, en las tres condiciones de 6.31. Las señales son de la red, y ninguna dice qué mirar en el juego.
Regla preinscrita: el signo correcto en las tres condiciones, con el IC sin tocar el 0, y decidir en 20 000 pasos con
dificultad fija y en 3 579 cuando el mundo cambia.

| Señal | Dificultad fija: pasos para decidir | Mundo que evoluciona | Salto al nivel 8 | Alcanza |
|---|---|---|---|---|
| Balance de energía | 336 000 | signo contrario | más de 10⁸ | no |
| Valor medio que da el crítico | 834 000 | signo contrario | más de 10⁸ | no |
| Error de TD medio | 3.0 × 10⁶ | signo contrario | signo contrario | no |
| Ventaja estimada de la lenta, con el error de TD y la razón de probabilidades | signo contrario | 1.3 × 10⁶ | 324 000 | no |

- **Ningún signo es confiable:** en ninguna señal y condición el IC queda del lado correcto.
- **Cuando el mundo cambia, no hay qué elegir.** La regla suponía que ahí rinde más la rápida, y turnándose no se vio:

| Tasa de golpe por turnos | Vía rápida | Vía lenta | Lenta − rápida, por vida |
|---|---|---|---|
| Dificultad fija | 0.960 | 0.985 | +0.023 [−0.003, 0.049] |
| Mundo que evoluciona | 0.825 | 0.829 | +0.003 [−0.028, 0.035] |
| Salto al nivel 8 | 0.793 | 0.789 | −0.004 [−0.026, 0.019] |

- El promedio que jugaba 0.084 peor en 6.27 estaba quieto y venía de 100 000 pasos de niveles cambiantes. Acá sigue
  a la rápida desde una política madura. El atraso de 6.27 y 6.31 aparece cuando la lenta retiene a la rápida; que venga de lo que
  se deja de aprender, y no de quién actúa, es una lectura, no una causa aislada.
- **Tampoco hay ganancia a la vista fuera de Pong** (datos de 6.27). En Breakout el promedio de 30 000 pasos rinde menos en 8 de
  10 vidas (−0.46 ladrillos por pelota, IC [−1.04, 0.11]). En CartPole la diferencia, +19 pasos (IC [−24, 63]), sale de una
  sola vida.

**Qué queda de la línea** (6.27, 6.31 y 6.32).

- **Firme:** con el mundo quieto, promediar el actor y el crítico baja los errores de Pong entre 3 y 6 veces, medido con el
  vínculo firme en dos grupos de semillas independientes.
- **Por qué no es una pieza:** cuando el mundo cambia, retener atrasa. La red no tiene una señal propia que diga a tiempo en qué caso
  está: no sirvieron la sorpresa, la consistencia por sinapsis, la caída de la utilidad, el sustento ni las cuatro de acá. La
  información para saberlo son los errores, y son raros justo cuando la red juega bien.
- **Y ganaría en un solo mundo**, que por la regla 8 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas) no alcanza.

**Limitaciones.** 10 semillas y un mundo. En los turnos la rápida aprende también de lo que hace la lenta. Tramos de 500 pasos: con
tramos más largos la diferencia podría crecer, y decidir tardaría más.

### 6.33 Explorar en la elección y no en el aprendizaje

El valor de lo desconocido ([6.29](#629-curiosidad-por-progreso-al-aprender-y-el-valor-de-lo-desconocido)) resolvía
MountainCar y dañaba Pong. Quedaba una duda: si el daño es lo que la señal escribe en el actor o el mundo distinto
que produce una conducta distinta. **Es lo escrito.** La pieza de esta sección lleva la señal a unas preferencias aparte, que
solo sesgan qué acto se elige. **El daño en la tasa final de Pong es menor y no desaparece, y queda otro: explorar
donde no hace falta atrasa a la red casi 12 000 pasos. No pasó la compuerta, no se midió y no entra al default.** Criterios
en `experiments/explorar_criterios.json`, preinscritos antes de calibrar (1cb9e1cb), con una enmienda; mecanismo en
`CerebroTasas(explorar=w)`; banco en `experiments/exp_progreso.py` (`PIEZA=exp`); diagnósticos en
`experiments/diag_yugo_pong.py`, `diag_senal_por_acto.py`, `diag_tamano_explorar.py` y `diag_silencio_vida.py`; tests en
`tests/test_progreso.py`. Metadato: 2026-12-26. **Todo sale de semillas piloto (230 a 449, y 210 a 229 donde se dice).**

**Lo que se leyó antes de diseñar** (regla 7 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas): lo que funcionó y
dónde chocaron otros).

- **El bono en la regla de decisión.** Las personas suman un bono a la opción más informativa cuando les quedan
  decisiones por delante, y además deciden con más ruido
  ([Wilson et al. 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC5635655)). El bono de incertidumbre, como en UCB, corre el
  punto de indiferencia; el muestreo de Thompson cambia la pendiente. Una mezcla de los dos es la que mejor ajusta
  ([Gershman 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC5801139)). **Límite:** son bandidos de dos opciones, sin crédito
  diferido.
- **Separar la conducta de la política que aprende.** Con una política de tarea que solo ve el premio y otra de
  exploración, multiplicadas al actuar, se explora sin dañar con premio denso, donde el bono dentro del premio sí daña
  ([Whitney et al. 2021](https://arxiv.org/abs/2101.09458)). **Dónde chocan:** en que las dos políticas divergen
  ([Schäfer et al. 2022](https://arxiv.org/abs/2107.08966)). El actor-crítico fuera de política corrige con un peso de
  importancia, y su garantía con aproximación de funciones fue retirada en la fe de erratas
  ([Degris, White y Sutton 2012](https://arxiv.org/abs/1205.4839)). Whitney et al. repiten la experiencia de una memoria, que
  esta red no tiene.
- **Aprender de lo que vivió otro.** Una red profunda que aprende de los mismos datos que otra, sin actuar, suele fallar
  donde la otra acierta. En los juegos fáciles, Pong entre ellos, casi se igualan
  ([Ostrovski, Castro y Dabney 2021](https://arxiv.org/abs/2110.14020)). Es el diseño del diagnóstico que sigue.

**Diagnóstico 1: el daño es lo escrito** (Pong, semillas 230 a 289, 60 vidas, w 30). Factorial en yugo: en los primeros
10 000 pasos una red actúa y un segundo actor, nacido igual, aprende de esos mismos pasos, con el mismo crítico y la misma
corteza. En el paso 10 000 toma el mando, la señal se apaga y la vida sigue 40 000 pasos. Trabada es la vida que termina con una tasa
menor que 0.8.

| El actor que hereda | Tasa final | Contra el default | Vidas trabadas | McNemar |
|---|---|---|---|---|
| Vivió como el default, aprendió de la vida (el default) | 0.972 | | 0 de 60 | |
| Vivió con la pieza, aprendió de la vida | 0.956 | −0.016 [−0.042, 0.010] | 2 | 2 a 0 |
| Vivió como el default, aprendió de la vida y de la señal | 0.746 | −0.227 [−0.295, −0.158] | 25 | 25 a 0 |
| Vivió con la pieza, aprendió de la vida y de la señal | 0.829 | −0.143 [−0.209, −0.078] | 17 | 17 a 0 |
| Como la segunda, con la elegibilidad de su propia probabilidad | 0.895 | −0.077 [−0.129, −0.026] | 10 | 10 a 0 |

- Efecto de lo escrito: −0.177, IC [−0.222, −0.132]. Efecto de vivir distinto: +0.033, IC [−0.018, 0.085].
- **Corrige una lectura de 6.29.** Ahí, restar lo escrito en 20 vidas no las rescataba, y se leyó que lo escrito no
  alcanzaba como causa. Con el factorial repetido en esas mismas 20 semillas, la segunda fila deja 2 vidas trabadas contra 4 de aquella
  variante: con 20 vidas el azar de las bimodales tapa el efecto.
- **Vivir distinto sí atrasa.** Entre los pasos 10 000 y 20 000 la segunda fila golpea 0.676 contra 0.801 del default.

**Diagnóstico 2: con qué probabilidad aprende el actor.** Si la conducta lleva un sesgo, la elegibilidad del actor puede usar
la probabilidad con que se eligió o la suya propia.

- **Argumento.** Con la de la conducta, la elegibilidad media sobre los actos es 0: un error de TD que no depende del acto
  no escribe nada. Con la propia queda escrita la diferencia entre las dos políticas por el error medio, o sea que la
  exploración entra al actor por otra puerta.
- **Medida.** La última fila de la tabla: 10 vidas trabadas contra 2, y −0.061 de tasa, IC [−0.112, −0.010]. Se usa la de la conducta. Su
  precio es que el actor compensa el sesgo mientras dura.

**Diagnóstico 3: qué forma señala qué hacer** (MountainCar, sondeos de diseño de 1 o 2 vidas, semillas 230 y 231).

- **El valor por acto no alcanza.** Un acto cambia poco el estado en un paso, así que entre actos el valor de lo
  desconocido difiere en centésimas y en una vida del default acierta el sentido del empuje como el azar. Como sesgo, recién
  con w 3 000 llega a la cima, 12 y 14 veces en 250 episodios (código en 772a350c).
- **Las preferencias aprendidas sí.** Integran esa diferencia en el tiempo. El sesgo tiene que durar: si se olvida en 1 000
  pasos no alcanza, y con 4 000 llega 149 y 92 veces con w 100.

**La pieza.** El crítico sin premio es el de 6.29. Su δ_u, por w, enseña a unas preferencias aparte, W_x, con la regla del
actor. La conducta usa las preferencias del actor más N · W_x φ. W_x se olvida en 4 000 pasos, los del período crítico, y sin
nada nuevo por conocer se borra. El actor y el crítico de la vida aprenden solo con el error de TD de la vida. El
único parámetro libre es w.

**Calibración en MountainCar** (semillas 290 a 299, 100 000 pasos).

| Condición | Cumplen el criterio | Llegan a la cima | Retorno final | Primera cima, episodio (mediana) | Spikes por paso |
|---|---|---|---|---|---|
| Default | 0 de 10 | 0 | −200.0 | — | 918 |
| Default con 38 + 38 ocultas | 0 | 0 | −200.0 | — | 1 002 |
| Explorar en la elección, w 100 | 5 | 10 | −165.9 | 18 | 970 |
| w 300 | **7** | 10 | **−145.2** | 20 | 1 005 |
| w 1 000 | 7 | 10 | −150.4 | 22 | 1 016 |
| w 300, repartido al azar en el tiempo | 0 | 1 | −200.0 | — | 967 |
| w 300, apagado en el paso 10 000 | 0 | 10 | −200.0 | 20 | 905 |
| C, la novedad como premio (6.28) | 8 | 8 | −144.5 | 177 | 981 |
| C sin el premio del nacimiento | 10 | 10 | −140.6 | 100 | 940 |

- Todas las vidas llegan a la cima, y pronto. Con w 300, +54.8 de retorno contra el default, IC [27.6, 82.0]. La dirección hace falta:
  al azar no sirve.
- **Llegar no es quedarse.** Si el sesgo se apaga en el paso 10 000, cada vida ya llegó unas 15 veces y ninguna cumple. El actor
  de la vida aprende despacio de un premio escaso y necesita el sesgo mientras tanto. Es el costo de no escribir la exploración en
  él: el valor de lo desconocido, que sí escribe, cumplía en 10 de 10 (otras semillas).

**La compuerta** (Pong, 50 000 pasos, vidas pareadas). El tamaño sale de las vidas trabadas: el default deja 10 de 280, el 3.6 %, en las
mediciones previas. Con 150 vidas, el McNemar exacto unilateral detecta un 12 % con potencia 0.84. Falla si algún IC queda
entero del lado malo, si no se descarta una pérdida de 0.05 de tasa o de 0.20 golpes por peloteo, o si hay más vidas
trabadas. La regla vale solo para esta pieza.

| Medida | w 100 (n 150) | w 300 (n 40) | w 1 000 (n 40) |
|---|---|---|---|
| Tasa final | **−0.036 [−0.059, −0.013]** | | |
| Vidas trabadas, contra el default | **13 a 4, p 0.025** | | |
| Sesión: golpes por peloteo | **−0.50 [−0.64, −0.37]** | **−0.45 [−0.66, −0.24]** | **−0.46 [−0.65, −0.27]** |
| Pasos de atraso hasta el criterio | **11 883 [10 156, 13 611]** | **16 438 [12 361, 20 514]** | **23 563 [19 870, 27 255]** |

Con w 300 y 1 000 se cortó a las 40 vidas por futilidad, una enmienda registrada antes de leer ninguna de esas vidas: un corte puede
adelantar un rechazo y no un pase. CartPole y W4 no se corrieron, porque Pong va primero.

**Veredicto.** Ningún w pasa. No hubo medición y las semillas reservadas siguen sin usar. Queda como candidata fuera del
default, con tests.

**Causa aislada** (Pong, w 100, 60 de las mismas vidas). Lo que queda no es lo escrito: es el tiempo gastado en explorar.

| Variante | Tasa final contra el default | Vidas trabadas (default, 2) | Atraso hasta el criterio |
|---|---|---|---|
| La pieza | −0.020 [−0.056, 0.016] | 5 | 11 417 [8 530, 14 303] |
| Apagada en el paso 10 000 | −0.003 [−0.036, 0.030] | 3 | 6 000 [2 872, 9 128] |
| Repartida al azar en el tiempo | −0.029 [−0.067, 0.009] | 5 | 8 958 [6 355, 11 561] |

- **El atraso es el costo de actuar con sesgo,** apunte a donde apunte. Apagarlo antes lo baja a la mitad (5 417 pasos menos, IC
  [3 053, 7 780]).
- **Los dos mundos piden lo contrario.** MountainCar necesita que el sesgo dure más de 10 000 pasos, y Pong, que no
  exista. Ninguna duración ni ningún peso fijo sirve a los dos.
- **La necesidad usada no los distingue.** N mide si la energía baja, y en Pong vale 0.46 de media: la energía baja mientras
  la red ya está aprendiendo de su propia vida.
- **Parte de la falta la causó un cambio propio.** En un factorial en curso (rama `agent/bateria`, 40 semillas de
  MountainCar), la red sin velocidad por modo y con la tasa 0.1 llega a la cima en 14 vidas; el default, en 2; con uno solo de los dos
  cambios, en 3 y en 0. Es la configuración anterior a [6.14](06a-resultados-6.1-a-6.18.md#614-velocidad-propia-por-modo-local-prueba-formal).
  Estas piezas le agregan desde afuera algo que la red en parte tenía. No lo explica todo: aun así, 26 de 40 no llegan.

**Siguiente forma candidata** (propuesta, sin medir).

1. **Primero, la causa propia:** qué quitó la velocidad por modo con la tasa 0.3, y si se recupera sin perder W4 ni los bancos.
   Una exploración agregada se mide mejor sobre una red que no perdió la suya.
2. **Después, otra necesidad: el silencio de la vida.** Explorar hace falta cuando la vida no enseña nada, y eso se lee en el error de
   TD. Diagnóstico barato, 10 vidas del default por mundo y 10 000 pasos, |δ| medio por ventana:

| Mundo | 0 a 1 000 | 1 000 a 2 000 | 2 000 a 4 000 | 4 000 a 10 000 |
|---|---|---|---|---|
| MountainCar | 0.018 | 0.017 | 0.021 | 0.022 |
| Pong | 0.063 | 0.097 | 0.138 | 0.197 |
| CartPole | 0.227 | 0.170 | 0.136 | 0.090 |
| W4 | 0.125 | 0.133 | 0.087 | 0.068 |
| Breakout | 0.873 | 1.191 | 1.196 | 1.175 |

   La vida más ruidosa de MountainCar (0.034) queda debajo de la más callada de los otros cuatro (0.046) en todas las ventanas. La señal
   existe, es local y ya está en la red. Es otro mecanismo: no regula cuánto ni cuánto tiempo se explora, sino si la vida ya está
   enseñando. Riesgo: con la primera cima el error sube, la exploración se apaga y la red no vuelve, como en la fila apagada en
   el paso 10 000. Lo refutaría que las vidas lleguen y no se queden, o que un mundo nuevo tenga premios chicos y el silencio lo confunda.

**Limitaciones.**

- MountainCar son 10 vidas piloto, y la forma y el olvido de 4 000 pasos se eligieron con sondeos de 1 o 2 vidas.
- El factorial en yugo usa la señal de 6.29 con w 30, no la pieza de esta sección.
- La separación por el silencio está leída en cinco mundos y sin umbral fijado: hace falta otro mundo para probarla.
- El entorno se reinició a mitad de los diagnósticos. El procesador es el mismo y una vida repitió bit a bit.

### 6.34 Velocidad por modo y tasa por separado: qué quitó cada cambio

En 6.14 entraron juntos al default dos cambios: la velocidad por modo (de 0 a 0.3) y la tasa (de 0.1 a 0.3). Desde la batería
de juegos ([6.21](#621-batería-de-juegos-breakout-mountaincar-y-cartpole)) quedaba la duda de si alguno había empeorado a la
red en los juegos. **Sí, en uno. En MountainCar, cualquiera de los dos cambios alcanza para que la red casi deje de encontrar la
cima: llegan 14 de 40 vidas sin ninguno, y 3, 0 y 2 con uno o con los dos. En W4 pasa lo contrario: el default vive más y
anticipa mejor que las otras tres combinaciones. En Breakout no se separan. El default no cambia.** Criterios en
`experiments/factorial_criterios.json`, preinscritos antes de medir (9e452074), con cuatro adendas; banco en
`experiments/exp_factorial.py`; diagnósticos en `experiments/diag_factorial.py` y `experiments/diag_divergencia.py`;
resultados en `results/factorial/`; tests en `tests/test_factorial.py`. Metadato: 2026-12-26.

**Diseño.** Factorial 2 × 2, con todo lo demás igual al default. Las cuatro celdas se corren pareadas por semilla, en la misma
máquina y sin usar la caché del examen. **La medición se cortó antes de terminar:** con W4 leído, ninguna celda podía
reemplazar al default. Quedaron sin medir CartPole, Pong y los tres bancos, y Breakout quedó en 47 semillas de 60. Sobre la
rapidez en CartPole, entonces, esta prueba no dice nada.

| Medida (media) | n | Sin modos, 0.1 | Sin modos, 0.3 | Modos, 0.1 | Default: modos, 0.3 |
|---|---|---|---|---|---|
| MountainCar: vidas que llegan a la cima | 40 | **14** | 3 | 0 | 2 |
| MountainCar: vidas que llegan a −160 | 40 | 4 | 0 | 0 | 1 |
| MountainCar: retorno final | 40 | −189.1 | −199.7 | −200.0 | −198.3 |
| MountainCar: energía mecánica máxima por episodio, segunda mitad de la vida (1 es la meta) | 40 | 0.53 | 0.31 | 0.15 | 0.15 |
| W4: vida | 40 | 16 027 | 13 713 | 23 014 | **27 846** |
| W4: anticipación | 40 | 0.811 | 0.779 | 0.905 | **0.944** |
| Breakout: ladrillos por episodio | 47 | 4.50 | 3.74 | 4.13 | 4.19 |
| Breakout: vidas que siguen la pelota (6 ladrillos o más) | 47 | 10 | 7 | 11 | 8 |

Efectos, IC del 95 %, pareados por semilla:

| Medida | Modos, con la tasa 0.1 | Modos, con la tasa 0.3 | Tasa, sin modos | Tasa, con modos |
|---|---|---|---|---|
| MountainCar: energía mecánica | **−0.38 [−0.52, −0.24]** | **−0.16 [−0.27, −0.05]** | **−0.22 [−0.35, −0.09]** | 0.00 [−0.07, 0.08] |
| MountainCar: retorno final | **−10.9 [−17.1, −4.6]** | +1.4 [−1.6, 4.3] | **−10.5 [−16.8, −4.3]** | +1.7 [−1.1, 4.5] |
| W4: vida | **+6 988 [2 673, 11 303]** | **+14 134 [10 519, 17 748]** | −2 314 [−7 086, 2 457] | **+4 832 [1 497, 8 166]** |
| W4: anticipación | **+0.094 [0.063, 0.126]** | **+0.165 [0.136, 0.194]** | −0.032 [−0.071, 0.007] | **+0.039 [0.022, 0.057]** |
| Breakout: ladrillos | −0.37 [−1.75, 1.02] | +0.45 [−0.85, 1.75] | −0.75 [−1.96, 0.46] | +0.06 [−1.25, 1.37] |

- **MountainCar.** El default llega en 2 vidas contra 14 de la versión anterior (McNemar 13 a 1, p 0.002). El par sin modos
  con la tasa 0.1 le gana al default en el retorno: +9.2, IC [3.2, 15.1]. La hipótesis decía que la causa eran los modos y no la tasa: **es
  incorrecta.** Sin modos, subir la tasa también quita la exploración (12 a 1, p 0.003).
- **Breakout.** La bimodalidad está en las cuatro celdas, así que no la trajo ninguno de los dos cambios.
- **W4.** La versión anterior vive 11 819 pasos menos que el default, IC [8 560, 15 079]: volver a ella no es una opción.
- **La tasa 0.3 sin modos satura a la red** (dos semillas piloto). Los pesos crecen toda la vida en MountainCar y CartPole y entre el 22 y el 66 % de
  la segunda oculta queda clavado al final. No diverge a infinito: los avisos de desborde son sigmoides que dan 0 exacto. El efecto de la
  tasa sin modos mezcla, entonces, tasa y saturación.

**Por qué** (descriptivo, MountainCar, semillas piloto 410 a 419). Cada variante saca un eslabón. La medida es la energía mecánica.

| Variante | Sin modos, 0.1 (0.43): diferencia | Default (0.12): diferencia | Vidas que llegan |
|---|---|---|---|
| El crítico no lee las ocultas | **+0.42 [0.24, 0.60]** | **+0.46 [0.22, 0.70]** | 8 y 4 de 10, contra 2 y 0 |
| El mundo cobra siempre lo mismo por paso | +0.06 [−0.22, 0.34] | **+0.30 [0.11, 0.49]** | 2 y 2 |
| El actor no lee las ocultas | **−0.31 [−0.56, −0.07]** | 0.00 [−0.07, 0.08] | 0 y 0 |
| La corteza deja de aprender en el paso 4 000 | +0.03 [−0.14, 0.20] | +0.09 [−0.02, 0.21] | 3 y 1 |

- **Las ocultas en el crítico frenan la exploración, en las dos redes.** La lectura propuesta, sin aislar: el valor baja donde la red ya
  estuvo, y lo no visitado queda más alto y atrae; las ocultas reparten esa baja a los lugares que no visitó.
- **El costo de los spikes frena solo al default.** Entre los estados visitados, los de más energía mecánica cuestan menos spikes en la
  versión anterior (correlación de −0.10 a −0.30 en la vida) y casi lo mismo en el default (de 0.00 a −0.10).
- **No es que los rasgos se muevan.** Congelar la corteza no quita la exploración de la versión anterior.
- **Qué vía separa a las dos redes no quedó aislado.** El cruce, con el actor, el crítico y el costo leyendo de una u otra corteza, se
  cortó con 4 de 10 semillas y ningún efecto se separa de cero.

**Siguiente forma candidata: el crítico lee solo la entrada y el actor sigue leyendo todo.** No toca la corteza, los modos ni la
tasa, así que puede devolver la exploración sin perder W4. Está medida solo en MountainCar y en semillas piloto; falta ver
qué hace en los otros mundos. La refutaría que baje la vida en W4 o el juego en Pong.

### 6.35 El silencio de la vida: explorar solo cuando nada de lo que pasa enseña

La pieza de [6.33](#633-explorar-en-la-elección-y-no-en-el-aprendizaje), con las preferencias de explorar aparte, más una señal que decide
cuándo se expresan. **Gana en dos mundos de premio escaso: MountainCar, y Acrobot, que no se usó para diseñarla. Daña W4: vive 2 922
pasos menos, un 10 %, y el daño está en los 4 000 pasos que siguen al destete. La forma corregida, que además se calla mientras lo que sabe la sustenta, conserva las dos
ganancias y no daña ninguno de los siete mundos: entra a la versión que junta las piezas que ayudan.** Las dos están apagadas, con tests
(`CerebroTasas(explorar=1000.0, silencio=True)`, y con `sustento=True`). Criterios en
`experiments/silencio_criterios.json`, `silencio_medicion.json` y `sustento_medicion.json`; banco en `experiments/medir_silencio.py`; diagnósticos en
`diag_silencio_S.py`, `diag_quedarse.py`, `w4_controles.py`, `diag_w4.py` y `diag_w4_muertes.py`; mundos nuevos en
`bioelastic/mundo/acrobot.py` y `atrapar.py`; resultados en `results/progreso/`. Metadato: 2026-12-26 y 2026-12-27.

**Lo que se leyó antes de diseñar** (regla 7 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas)).

- **Cuándo explorar.** Cuando la utilidad de la tarea decae, el locus coeruleus pasa al modo tónico, que desengancha y busca otra
  conducta ([Aston-Jones y Cohen 2005](https://pages.ucsd.edu/~jpineda/COGS260/monoamines/LC-NE%20review.pdf)); es ruido sin dirección, y sus
  autores no lo dan por demostrado. El aburrimiento se modeló como el costo de no explorar
  ([Agrawal et al. 2022](https://swh.princeton.edu/~ndaw/amcd021.pdf)).
- **Dónde chocan.** Un disparador por la sorpresa del valor depende de la escala del premio, y fijarle un umbral a mano no es práctico
  ([Pîslar et al. 2021](https://arxiv.org/abs/2108.11811)). Y la novedad se gasta: quien se aleja de una frontera ya no tiene motivo
  para volver ([Ecoffet et al. 2019](https://arxiv.org/abs/1901.10995)).

**La señal.** S = b² / q: b es la media del balance de energía por paso que ya usa g3, con su ventana de 100 pasos, y q, la de su cuadrado. Es la
parte de lo que le pasa que explica un gasto constante. Vale 1 si cada paso le hace lo mismo, y cerca de 0 si unos pasos le hacen algo
muy distinto que otros. No tiene unidades ni umbral: multiplicar los premios por un número no la cambia. El sesgo se multiplica por N · S.
La definición se fijó antes de leerla en ningún mundo (d8c9b1d5). En 10 vidas del default por mundo, desde el paso 2 000:

| | MountainCar | Pong | CartPole | Breakout | W4 |
|---|---|---|---|---|---|
| N · S | 0.995 | 0.003 | 0.000 | 0.012 | 0.023 |

**Piloto.** Con w 1 000 llegan a la cima 10 de 10 vidas de MountainCar y cumplen el criterio 4. El mínimo preinscrito era 5; la regla 9
de [2.5](02-principios.md#25-plan-de-investigación-por-etapas) reemplazó ese corte y la pieza pasó a medirse con semillas nuevas. En 139 vidas piloto de Pong no se ve
daño: tasa final −0.004 [−0.024, 0.016].

**Medición** (preinscrita en 15b3654e; semillas nuevas, default pareado). Dos miradas como máximo, IC del 97.5 %. Dañar es una pérdida
demostrada del 10 % o más.

| Mundo | n | Medida | Pieza | Default | Diferencia [IC 97.5 %] | |
|---|---|---|---|---|---|---|
| MountainCar | 40 | Retorno final | −173.9 | −200.0 | **+26.1 [15.5, 36.6]** | gana |
| | | Vidas que llegan a la cima / cumplen el criterio | 40 / 13 | 0 / 0 | McNemar 13 a 0 en el criterio | |
| Acrobot | 30 | Retorno final | −95.0 | −218.1 | **+123.1 [42.1, 204.1]** | gana |
| | | Pasos hasta el criterio | 37 956 | 102 350 | **−64 394 [−92 803, −35 985]** | gana |
| | | Vidas que cumplen el criterio | 30 | 21 | McNemar 9 a 0 | |
| W4 | 136 | Vida | 25 829 | 28 750 | **−2 922 [−4 641, −1 203]** | daña |
| | | Anticipación | 0.941 | 0.951 | −0.010 [−0.017, −0.003] | un 1 %, menor |

- **En Acrobot** el control programado, el bombeo de energía, saca −91.3 y el azar llega en el 2 % de los episodios. La pieza llega por primera vez en el
  episodio 5 y el default en el 35, de media; en los últimos 100 episodios llega siempre, y el default en el 73 %.
- **En MountainCar llega y tarda en quedarse:** primera cima en el episodio 23, 25 % de llegadas en los 100 siguientes y 43 % en los últimos 100.
- **Se detuvo ahí.** Con W4 dañado esta forma no puede entrar. Pong, CartPole, atrapar y Breakout quedan sin medir en semillas nuevas.

**Por qué llega y tarda en quedarse** (piloto, 10 vidas de MountainCar). Cada 20 000 pasos, una copia de la red juega sin el sesgo: el actor
de la vida llega solo en el 0, 0, 12, 38 y 52 % de los episodios. Aprende despacio de un premio raro, y la pieza le da menos llegadas que la misma
sin silencio (0, 4, 25, 66 y 89 %). El repaso despierto de 6.25 lo empeora: ninguna cumple.

**El daño en W4** (hipótesis escritas antes de ver las 136 vidas, 0924775e; tres resultaron falsas).

- **Dónde está.** Antes del paso 8 000 mueren 17 vidas con la pieza y 1 con el default. En las 118 parejas que pasan de ahí, −383 pasos
  [−1 210, 444] al 95 % y 13 muertes contra 13. El corte en 8 000 se eligió después de mirar: falta confirmarlo.
- **No es el gasto ni son actos inútiles,** como se había apostado. La pieza cambia el 1.7 % de los actos después del destete, hacia atender y
  apostar. En las 24 vidas que mueren solo con ella, acierta 0.072 menos al apostar y cobra menos.
- **Se enciende con hambre y no saciada,** al revés de lo supuesto: solo el 12 % de la necesidad de explorar cae con la reserva llena. Lectura propuesta: a
  la recién destetada que no cobra por un rato, la energía le baja siempre igual, eso se lee como silencio, y explora cuando debería comer
  con lo que ya sabe.
- **La suficiencia** (regla 10) no lo apagaría: está cerrada el 0.9 % del tiempo.

**¿Falla el mundo?** (regla 6). Controles programados, sin red, con el gasto por paso del default:

| Control | Mueren | Vida |
|---|---|---|
| Conoce la regla | 0 de 30 | 30 000 |
| Deja de aprender en el paso 15 000, sin estaciones nuevas | 0 de 60 | 30 000 |
| Deja de aprender en el paso 15 000, con estaciones nuevas | 56 de 60 | 19 587 |
| Aprende en línea | 1 de 60 | 29 928 |
| Aprende en línea y desvía al azar la mitad de sus pasos saciados | 0 de 60 | 30 000 |

- **No.** W4 permite vivir de lo sabido: con la regla conocida el balance posible es +0.0011 por paso, el 61 % del gasto. Y explorar no mata
  por diseño: el control que explora saciado no muere. El daño es de la pieza.
- **Pero W4 mide el daño de explorar y no su valor.** Todo lo que paga está a la vista. Ninguna dosis de exploración sube la vida ni el acierto de
  los controles, e ir a mirar la otra fuente en la mitad de los pasos saciados lo baja 0.016. Lo máximo que una pieza puede ganar en vida es 1 250 pasos, un 4 %.

**La forma corregida: explorar solo si lo que sabe no la sustenta.** El hambre se saca usando lo que se
sabe. La red lleva la cuenta de lo cobrado que todavía no gastó, C: suma el ingreso, resta el gasto y no baja de 0. El sesgo se
expresa solo con C = 0. Un premio la calla los pasos que ese premio paga, 214 en MountainCar, y C no pasa de la reserva que la red busca
tener, para que haber cobrado mucho no la deje sin explorar para siempre. No hay umbral y no nombra ningún mundo.
`CerebroTasas(explorar=1000.0, silencio=True, sustento=True)`; `experiments/sustento_medicion.json`. La refutaría que W4 siga dañado o que MountainCar y
Acrobot dejen de ganar.

**Medición de la forma corregida: entra** (preinscrita; semillas nuevas, contra el default 0.3.0, que duerme, pareado). Dos miradas como máximo, IC del 97.5 %.

| Mundo | n | Medida | Pieza | Default | Diferencia [IC 97.5 %] | |
|---|---|---|---|---|---|---|
| W4 | 136 | Vida | 28 498 | 28 056 | +443 [−905, 1 790] | no daña |
| | | Anticipación | 0.950 | 0.949 | +0.001 [−0.003, 0.006] | no daña |
| MountainCar | 40 | Retorno final | −179.3 | −200.0 | **+20.7 [12.4, 28.9]** | gana |
| | | Vidas que llegan a la cima / cumplen el criterio | 40 / 8 | 0 / 0 | McNemar 8 a 0 en el criterio | |
| Acrobot | 60 | Retorno final | −99.1 | −146.8 | **+47.7 [9.1, 86.3]** | gana |
| | | Pasos hasta el criterio | 37 726 | 81 841 | **−44 115 [−59 550, −28 680]** | gana |
| | | Vidas que cumplen el criterio | 60 | 53 | McNemar 7 a 0 | |
| Pong | 80 | Sesión, largo medio | 1.403 | 1.228 | +0.175 [−0.041, 0.392] | no daña |
| | | Tasa final | 0.961 | 0.964 | −0.003 [−0.026, 0.020] | no daña |
| | | Nivel final | 14.08 | 14.01 | +0.06 [−0.49, 0.61] | no daña |
| CartPole | 30 | Retorno final | 391.4 | 389.7 | +1.7 [−27.0, 30.5] | no daña |
| Atrapar | 40 | Atrapadas | 0.981 | 0.954 | +0.027 [−0.007, 0.060] | no daña |
| Breakout | 60 | Retorno final | 4.11 | 4.21 | −0.10 [−1.61, 1.41] | en duda |

- **Las dos predicciones que la refutaban no se cumplieron.** W4 no queda dañada y los dos mundos de premio escaso siguen ganando, también con el IC del
  98.75 % que pedía la preinscripción. En Acrobot la primera mirada, con 30 pares, no alcanzaba (+66.3 [0.3, 132.3]) y la segunda sí.
- **El daño del destete no aparece.** Antes del paso 8 000 mueren 1 con la pieza y 2 con el default; en la forma anterior eran 17 y 1.
- **W4 confirmado aparte,** con otras 136 semillas, 272 pares en total: vida +102 pasos [−706, 910], anticipación +0.001 [−0.002, 0.004], muertes tempranas 3 y 2.
- **Lo que sigue en duda con el máximo de vidas.** Breakout, retorno final: si la pieza no cambia nada, demostrarlo pide unos 1 400 pares. La rapidez hasta el criterio:
  Pong −563 pasos [−3 097, 1 972], atrapar −4 706 [−11 997, 2 584] y Breakout +10 889 [−19 245, 41 022]; las dos primeras, a favor de la pieza en la media.
- **Cerca del techo.** Con el corte por error de la regla 9, posterior a esta preinscripción, la anticipación y atrapar no dañan, y la tasa final de Pong queda en duda: el
  margen es 0.018 y el IC llega a −0.026. Hay una vida trabada con cada red.
- **Llegar y quedarse en MountainCar no mejoró.** Primera cima en el episodio 23, 24 % de llegadas en los 100 siguientes y 38 % en los últimos 100.

**Controles,** en las semillas de los mundos que gana.

| | MountainCar, retorno final | Cumplen | Acrobot, retorno final | Cumplen | Pasos hasta el criterio en Acrobot |
|---|---|---|---|---|---|
| Forma corregida | −179.3 | 8 de 40 | −99.1 | 60 de 60 | 37 726 |
| Sin la cuenta de sustento | −179.2 | 9 de 40 | −106.5 | 60 de 60 | 39 298 |
| Default con 38 + 38 ocultas | −200.0 | 0 de 40 | −209.7 | 43 de 60 | 102 227 |
| Forma corregida, con la dirección al azar | −200.0 | 0 de 40 | −258.8 | 36 de 60 | 136 362 |
| Default | −200.0 | 0 de 40 | −146.8 | 53 de 60 | 81 841 |

- **No es la capacidad.** La red agrandada gasta más que la pieza, 1 % en MountainCar y 21 % en Acrobot, y no llega nunca a la cima de MountainCar.
- **La cuenta de sustento se justifica por W4, no por los mundos que gana.** En MountainCar y Acrobot la forma anterior gana parecido: agregarla suma
  −0.1 [−5.6, 5.4] y +7.4 [1.7, 13.2] de retorno. En W4, con las tres redes durmiendo y 272 semillas compartidas:

| W4, 272 pares | Vida | Mueren antes del paso 8 000 | Anticipación |
|---|---|---|---|
| Default | 28 671 | 2 | 0.950 |
| Sin la cuenta de sustento | 27 099 | 19 | 0.946 |
| Forma corregida | 28 774 | 3 | 0.951 |
| Corregida − sin la cuenta [IC 97.5 %] | **+1 674 [617, 2 732]** | McNemar 2 a 18 | +0.006 [0.002, 0.010] |
| Sin la cuenta − default [IC 97.5 %] | −1 572 [−2 707, −438] | McNemar 19 a 2 | −0.005 [−0.009, −0.001] |

  Contra el default que duerme, la forma sin la cuenta pierde un 5.5 % de vida, demostrado y menor que el 10 % que cuenta como daño; el 10 % de la primera medición era
  contra el default sin sueño. El daño sigue en el mismo lugar, después del destete, y la cuenta lo saca. Este control se agregó después de la medición, y se
  extendió de 136 a 272 semillas porque con 136 la vida quedaba en duda: es descriptivo.
- **Lo que ayuda es la dirección del sesgo, no mover la elección.** Con el mismo cambio de incertidumbre repartido al azar entre los últimos 1 000 pasos, ninguna vida cumple en
  MountainCar y en Acrobot cumplen 36 de 60, con menos retorno que el default (−112.0 [−189.2, −34.9]). La forma corregida le saca +20.7 [12.4, 28.9] y +159.7 [100.9, 218.6] de retorno.

**Cómo se corrió.** Los juegos, con el núcleo en Rust ([4.6](04-arquitectura.md#46-la-vida-entera-en-rust)), mezclados con las vidas ya corridas en Python. Antes se comprobó que da la misma vida bit a bit en
82 vidas del largo real, con las dos condiciones y en cinco mundos, y en 6 de Breakout de 20 000 pasos. Breakout se corrió con la versión del núcleo que lo tenía
(18806ada); después salió, por la licencia de MinAtar, y repetirlo pide la referencia en Python. En W4, las 272 vidas de la medición, corridas en Python, y las mismas en el núcleo dan igual la vida, la anticipación, los spikes y las sinapsis.

**Limitaciones y desvíos.**

- La ampliación de Pong y de atrapar no la pedía el corte preinscrito: se hizo por el corte del error de la regla 9, dentro del máximo de vidas y de miradas fijado.

- El texto de la preinscripción ampliaba solo lo que estaba en duda y el código ampliaba además W4. Valió el texto.
- La señal se leyó en los mismos cinco mundos para los que se pensó; Acrobot es el único que la prueba afuera.
- El default de la primera medición es el anterior a 0.3.0, que no duerme. La forma corregida se midió contra el que duerme: las dos tablas no se restan entre sí.
- La tabla de control que aprende en línea se corrigió dos veces: las primeras morían mucho más que el default.
- En 10 vidas piloto de W4 con registro por paso el daño no se ve (+245 [−3 446, 3 936]): el mecanismo sale de las vidas guardadas.

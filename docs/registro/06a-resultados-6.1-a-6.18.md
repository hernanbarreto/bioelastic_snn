[Registro experimental](README.md) · Resultados 6.1 a 6.18: neurona, capas, mundo digital, memoria

## 6. Resultados por componente

Las secciones 6.1 y 6.2 son la línea vigente: la neurona de dos compartimentos en las etapas 1 a 3
y el mundo digital con la etapa 4. Las secciones 6.3 y 6.4 son el sueño y el lenguaje de
implementación. Las secciones 6.5 y 6.6 son la línea de base, que queda como vara de comparación.

### 6.1 Neurona de dos compartimentos: etapas 1 a 3

Pregunta: con neuronas de dos compartimentos y plasticidad por ráfaga, ¿la tercera capa suma con
aprendizaje local y online? Fases: reproducir la falla actual, implementar, XOR y paridad, Fashion
con 5 semillas, y después sin etiquetas. Fracaso fijado antes de medir: 3 capas no superan a 1 por
más que el desvío en las 5 semillas, o no superan al reservorio, o dependen de ajuste fino. Código
en `bioelastic/dendritas/` y `nucleo/`; resultados en `results/dendritas/`; rama `agent/dendritas`.

#### 6.1.1 Fases 1 a 3: falla de partida, implementación y umbral de crédito

**Fase 1: la falla de partida.** Sonda por profundidad de la línea de base, una pasada, 5 semillas:
cada área pierde información, V1 88.1, V2 85.6, V3 77.3.

**Fase 2: implementación.** Piramidal de dos compartimentos por eventos, con ráfagas por
coincidencia entre basal y apical, plasticidad decidida por la ráfaga, SST y PV y costo por spike;
también una versión en tasas, en valor esperado. Todo es local por construcción:

- W, basal, de abajo: dW_ij = eta (B_i - pb - lambda) x_j en cada evento de i, con x_j la traza
  presináptica.
- S, SST sobre el apical: regula la fracción de ráfagas a pb.
- Y, feedback de ráfagas: fijo al azar o aprendido con una regla local.
- PV y umbral: homeostasis de la tasa propia.
- Salida: el apical recibe objetivo menos tasa propia; es la única señal de enseñanza.

La regla de ráfagas sin compuerta postsináptica no resolvía la paridad de 4 bits; se corrigió con
una SST local que deriva el apical según la tasa propia.

**Fase 3: XOR, paridad y Fashion.**

- XOR con 3 capas ocultas, en spikes: 0 de 5 semillas; con 1 capa, 5 de 5, y el reservorio 1 de 5.
  La misma regla en valor esperado resuelve 5 de 5 con 3 capas. La causa es el ruido de muestreo de
  las ráfagas: la correlación entre la desviación medida y el crédito ideal cae por capa. En
  Fashion, 3 ocultas, pop 1, T 100: 0.019, 0.036 y 0.14; en la salida, 0.59.
- Sin plasticidad de corto plazo, ni STD adelante ni STF atrás, ninguna oculta recibe crédito:
  correlación entre −0.05 y 0.02 con ensambles de 1, 4 y 16. El demultiplexado de Payeur 2021 es
  necesario.
- Ensambles de 16 neuronas por unidad y T 400 ms: la primera de 3 ocultas sigue con 0.064 de
  correlación, 0.31 y 0.70 en las otras dos. La señal crece como √(m·T), pero la atenuación por
  capa, ×0.2–0.45, sigue. BurstCCN usa 500 neuronas por población y 8 s por ejemplo para su XOR en
  spikes.
- Pruebas de profundidad que no discriminan: el XOR jerárquico con ruido, árbol de XOR sobre 6 y 8
  bits latentes, no lo resuelve bp con ninguna profundidad, 0.50; la paridad de 8 bits con 8
  unidades por capa la resuelve fa con 1 capa, 5 de 5 con 0.96, mientras bp da 0.50 con 1 capa y
  0.74 con 3. En esa paridad, ráfagas en spikes dan azar con 1 y 3 capas, y en tasas 1 de 5 con 1
  capa.
- Meseta graduada, de 0 a 16 spikes extra según el apical, y ganancia apical normalizada: el
  crédito por capa con pop 1 y T 100 sube de 0.019 / 0.036 / 0.14 a 0.141 / 0.357 / 0.564, con 9 750
  spikes por inferencia contra 2 240. XOR con 3 capas sigue sin resolverse: 1 de 5, 72.8 %; con 1
  capa, 4 de 5. La ganancia normalizada sola no cambia nada, 0.016 / 0.056 / 0.163. La meseta de 4
  spikes iguala el crédito de ensambles de 16 con 1.7 veces los spikes de la base.
- **Fashion con una pasada, 1 / 2 / 3 capas de 300, 5 semillas, regla preinscrita:** sonda de la
  capa de arriba 79.8 / 78.9 / 78.8; precisión 77.0 / 71.7 / 73.6. La tercera capa no suma, 0 de 5,
  y pierde contra el reservorio de una capa de 900, sonda 81.5 y precisión 80.0. Sí le gana al
  reservorio de 3 capas, 74.1. Crédito por capa con 3 capas: 0.006 / 0.025 / 0.067, salida 0.36,
  lejos del ~0.6 que hace falta. Con una pasada ni bp gana con la profundidad: sonda 86.1 / 86.2 /
  86.1. En valor esperado, la regla le gana al reservorio por 1.6 puntos de sonda con 1 capa, pero
  tampoco suma con 3: 83.3 / 82.8. Resumen en `results/dendritas/resumen_fase3.json`.
- Barrido de constantes en Fashion, eta ×0.5 y ×2, alpha 0.5 y 2, T 200, 1 contra 3 capas, solo
  con la semilla 0: en las 6 configuraciones, 3 capas quedan debajo de 1 capa, entre −0.3, alpha 2:
  80.8 contra 81.1, y −3.5, eta ×2: 74.4 contra 77.9. Ninguna alcanza al reservorio de una capa de
  900, 81.5. El crédito de la oculta más baja queda debajo de 0.008 en todas.

**Umbral de crédito.** La regla en tasas con ruido controlado en la señal de cada capa, XOR con 3
capas de 4: con correlación ~0.6 por capa resuelve 5 de 5; con ~0.3, 1 de 5; con menos de 0.16, 0
de 5. En spikes, con meseta K 16 y ganancia normalizada: T 100 da 1 de 5, crédito 0.14 / 0.36 /
0.56, y T 400 da 3 de 5, crédito 0.30 / 0.61 / 0.82, lo que predecía el umbral. Con el motor Rust y
Philox, la misma configuración T 400 resuelve 4 de 5, ver [4.3](04-arquitectura.md#43-núcleo-en-spikes-motor-rust-y-corte-de-comparabilidad).
Conclusión: la profundidad en spikes queda limitada por cuánto crédito llega a la capa más baja.
Llegar al umbral cuesta 4 veces el tiempo y unas 15 veces los spikes de la base: 33 900 contra
2 240 por inferencia en Fashion, 3 × 100.

#### 6.1.2 Fase 4: aprendizaje predictivo por capa y campos receptivos locales

**Fase 4: aprendizaje local y predictivo por capa, sin etiqueta, en un flujo con repetición.**
Hipótesis: si cada capa aprende con un objetivo propio, con el apical como predicción de la propia
neurona a partir de la vista anterior del mismo objeto (LPL, Halvagal y Zenke 2023; Urbanczik y
Senn 2014), no hace falta transportar crédito por muchas capas. Motivo del cambio de condición:
ningún trabajo muestra que la profundidad sume con una pasada (CLAPP usa 300 épocas, LPL 800) y la
fase 3 midió que ni bp gana con la profundidad en una pasada en Fashion. Método: flujo muestra por
muestra con P pasadas sobre N imágenes, dos vistas consecutivas por imagen (desplazamiento de hasta 2 px y
espejo); validación en las últimas 5 000 imágenes de entrenamiento; sonda ridge por capa.
Código en `experiments/exp_dendritas4.py` y `LPLNet` en `bioelastic/dendritas/rate.py`.

- Costo del motor Rust, en spikes, por imagen con dos vistas y T 100: Fashion 7.5 ms con 1 capa de
  256 y 14 ms con 3; CIFAR-10 en grises 12 ms y 28 ms.
- Calibración con bp, la misma arquitectura en tasas. Fashion con aumentos, 20 000 imágenes y 5
  pasadas, no discrimina: sonda 84.5 con 1 capa y 84.4 con 3. CIFAR-10 en grises con 256 unidades,
  10 000 imágenes: con 5 pasadas, sonda 34.9 ± 0.6 contra 36.1 ± 0.4 (5 semillas), menos de 3
  desvíos; con 10 pasadas, 35.5 ± 0.2 contra 37.9 ± 0.4 (3 semillas), más de 3 desvíos; con 64
  unidades no discrimina.
- LPL en tasas, CIFAR-10 en grises, 256 unidades, 5 000 imágenes, 50 pasadas, semilla 0. Una capa:
  sonda 31.9 contra 31.2 del azar. Ablaciones: solo el término predictivo colapsa la actividad
  (tasa media 0.018, sonda 18.5); solo el hebbiano colapsa la dimensión (2.3, sonda 24.4);
  predictivo más hebbiano colapsa la dimensión (1.5, sonda 21.8); hebbiano más decorrelación, 31.3;
  los tres, 31.9. Las ablaciones reproducen los colapsos que reporta LPL. Tres capas: la sonda cae
  con la profundidad en las 4 configuraciones probadas (capa 3 entre 17.3 y 27.4), debajo del
  reservorio de 3 capas (31.9) y del reservorio de una capa de 768 (33.4). Las capas altas suben la
  dimensión (80 a 158) y pierden invarianza: la razón entre la distancia de dos vistas y la
  varianza entre imágenes sube de 0.80 a 0.93, contra 0.51 a 0.59 del azar.
- Por el orden fijado, la versión en spikes no se mide mientras la versión en tasas no supere al
  reservorio.
- Campos receptivos locales con pesos propios por neurona, sin pesos compartidos
  (`bioelastic/dendritas/local.py`). CIFAR-10 en grises: capa 1 de 7 × 7 posiciones × 16 neuronas
  (parche 8, 64 sinapsis cada una), capa 2 de 3 × 3 × 64 (144 sinapsis), capa 3 de 256 (576
  sinapsis); 280 576 sinapsis en total. Flujo de 10 000 imágenes y 10 pasadas. Criterios en
  `results/dendritas/criterios_fase4_local.json`, fijados antes de medir.
  - bp en la misma arquitectura local discrimina profundidad: sonda 42.5 ± 0.5 con 1 capa y
    46.5 ± 0.4 con 3, en 5 de 5 semillas, diferencia +4.0 contra 1.6 de 3 desvíos. La conectividad
    local sin pesos compartidos no impide que la profundidad sume con gradiente exacto.
  - LPL con adaptación de la entrada, 5 semillas: sonda de la capa 1 32.4 ± 0.5, debajo de la
    primera capa del reservorio local (35.1); por capa en la red de 3: 32.4 / 24.0 / 20.6. El
    reservorio local de 3 capas da 35.1 / 34.1 / 31.4 y el reservorio ancho de 1 617 neuronas,
    37.4 ± 0.1. Barrido con eta 0.005 y 0.02 (semillas 0 a 2): capa 3 entre 16.2 y 17.6. La capa 3
    colapsa en todas las corridas: dimensión menor que 1e-5 y tasa media 0.77 (saturación).
  - Ablaciones (semilla 0, 3 capas): sin adaptación de la entrada, capa 1 35.7 (igual al azar) y
    capa 3 colapsa; sin término predictivo, capa 1 31.1; sin hebbiano, capa 1 26.7; sin
    decorrelación, capa 1 24.9 con dimensión 7.2. La capa 3 colapsa en las cuatro.
  - Costo en tasas: 2.5 ms de CPU por par de vistas para LPL de 3 capas contra 3.2 ms de bp.
  - La lectura online (regla delta, una pasada) diverge con códigos de 784 y 1 617 dimensiones
    (precisión 10 %); la métrica preinscrita es la sonda ridge.
  - Por el orden fijado, la versión en spikes no se mide.
- Regla de ráfagas y fa en valor esperado en la misma arquitectura local, con enseñanza sólo en la
  salida y feedback fijo al azar con la conectividad local de W (sin transporte de pesos), 5
  semillas. Criterios en `results/dendritas/criterios_fase4_rafagas_local.json`.
  - Ráfagas: sonda de la capa de arriba 34.7 ± 0.4 con 1 capa y 33.6 ± 0.2 con 3 (0 de 5);
    precisión 29.8 contra 27.8. No cumple.
  - fa: 35.7 ± 0.4 con 1 capa y 38.2 ± 0.4 con 3, +2.5 contra 1.2 de 3 desvíos, 5 de 5; supera al
    reservorio local de 3 capas (31.4) y al reservorio ancho (37.4) en 5 de 5; precisión 29.1
    contra 32.8. Cumple el criterio de profundidad en tasas.
  - Alineamiento con el gradiente exacto (coseno por capa, semilla 0, tras 2 pasadas): ráfagas
    0.009 / 0.016 / 0.109; fa 0.035 / 0.083 / 0.189. La no linealidad de la probabilidad de
    ráfaga degrada el crédito que llega a las capas bajas aun sin ruido de spikes.
  - Saturación (fracción de neuronas con tasa > 0.95 o < 0.05): capa 1 0.48 en ráfagas y 0.49 en
    fa; capa 3 0.32 y 0.57. Homeostasis intrínseca por neurona en ráfagas (rho 0.2, 5 semillas):
    1 capa 36.2, 3 capas 31.2 en la capa de arriba; la saturación de la capa 1 sube a 0.58. No
    corrige la profundidad.

#### 6.1.3 Etapa 2: una capa

- Etapa 2, diagnóstico causal de una capa en spikes (Fashion, una pasada, 300 ocultas, semilla 0):
  reservorio en tasas 81.3, reservorio en spikes 79.3 con T 100 y 81.2 con T 400 (el muestreo del
  código cuesta unos 2 puntos); capa aprendida en spikes 79.6 con crédito 0.035 en la oculta. La
  meseta graduada con ganancia apical normalizada sube la sonda a 81.2–81.5 (K 2: 2 635 spikes por
  inferencia; K 3: 3 445; K 4: 3 939; base 1 936); la ganancia normalizada sola no cambia (79.8).
  La causa es el ruido de muestreo binario de la ráfaga en la señal de crédito. Medición con 10
  semillas: criterios en `results/dendritas/criterios_etapa2.json`, fijados antes de medir.
- Etapa 2, una capa de 300 en spikes, una pasada, 10 semillas, sonda ridge (media ± desvío;
  diferencia con intervalo de confianza del 95 %). Sin gradiente global; con enseñanza supervisada
  en la salida transportada localmente por el apical. No es aprendizaje sin etiquetas, que queda
  para la etapa 4.

  | Datos | Regla completa (K 3 + gnorm) | Reservorio del mismo tamaño | Sin meseta | Hebb k-WTA | Diferencia con el reservorio | Spikes por inferencia (× sin meseta) |
  |---|---|---|---|---|---|---|
  | MNIST | 92.56 ± 0.33 | 89.38 ± 0.25 | 91.78 ± 0.35 | 74.04 ± 2.15 | +3.18 [2.87, 3.48], 10 de 10 | 3 215 (1.58) |
  | Fashion | 81.67 ± 0.27 | 79.47 ± 0.28 | 79.81 ± 0.40 | 60.76 ± 0.62 | +2.20 [2.01, 2.38], 10 de 10 | 3 425 (1.76) |

  Con ruido gaussiano 0.2 en la entrada: MNIST 90.7 contra 84.7 del reservorio; Fashion 79.7
  contra 74.3. Dimensión efectiva: MNIST 5.8 contra 38.2; Fashion 4.7 contra 14.2. La actividad
  no es estacionaria: la tasa media sube 21 % (MNIST) y 33 % (Fashion) entre el primer y el
  último 10 % del flujo, contra 0 % del reservorio y entre −1 % y 6 % sin meseta. La meseta
  graduada aporta +0.8 (MNIST) y +1.9 (Fashion) sobre la regla sin meseta, en 10 de 10. El
  control Hebb con k-WTA es débil (el mejor de 6 pilotos). XOR, 4 unidades, 50 000 ejemplos, 10
  semillas: regla completa 88.0 ± 12.4 % (6 de 10 resueltas), reservorio 72.6 ± 15.1 % (2 de 10),
  sin meseta 87.0 ± 13.0 % (6 de 10); diferencia con el reservorio +15.4 puntos, IC 95 %
  [3.2, 27.7], pero gana en 8 de 10 semillas: no cumple la condición de 10 de 10. CIFAR-10 en
  grises, una capa local de 7 × 7 × 16 (784 neuronas, 64 sinapsis cada una, sin pesos compartidos),
  45 000 imágenes, una pasada, 10 semillas: regla completa 30.31 ± 0.60, reservorio local 26.30 ±
  0.60, sin meseta 30.22 ± 0.60, Hebb k-WTA local 18.50 ± 0.48; diferencia con el reservorio +4.01
  [3.70, 4.33], 10 de 10; 7 413 spikes por inferencia, 1.45 veces la regla sin meseta. En CIFAR la
  meseta no aporta (+0.09, [−0.19, 0.38]). Razón de tasas 1.03.
  XOR con la evaluación preinscrita en `results/dendritas/criterios_etapa2_xor.json` (cada patrón
  presentado 20 veces; la de una presentación se mantiene): regla completa 0.90 (7 de 10 resueltas),
  reservorio 0.775 (5 de 10), sin meseta 0.975 (9 de 10); diferencia con el reservorio +0.125, IC
  95 % [−0.086, 0.336], supera en 4 de 10 (empates en 1.0). Con una presentación, en esta corrida
  con Philox: 0.883 contra 0.721, IC [0.041, 0.283], 9 de 10. No cumple con ninguna de las dos.
  Con la regla simétrica de [5.2](05-metodos.md#52-regla-de-comparación), la meseta no empeora XOR frente a la
  regla sin meseta: la media con 20 presentaciones, 0.900 contra 0.975, queda dentro del ruido,
  0.079; con una presentación, 0.883 contra 0.910, ruido 0.060; quedan sin resolver 3 semillas
  contra 1, con 2 pares discordantes en contra y ninguno a favor (McNemar unilateral p = 0.25). La
  meseta K 3 con ganancia normalizada pasa a ser el default de `Params`. Con la homeostasis vigente
  (compensación 10 veces más rápida), XOR medido de nuevo con 10 semillas da la meseta adelante:
  0.95 contra 0.90 con 20 presentaciones, 0.906 contra 0.828 con una, 1 semilla sin resolver
  contra 3. Los protocolos ya registrados fijan `SIN_MESETA` para seguir reproduciendo sus números.
- Estabilidad de la etapa 2 (criterio en `results/dendritas/criterios_etapa2_estabilidad.json`):
  el escalado multiplicativo dependiente de la actividad (decay 1e-4) deja la razón de tasas en
  [0.9, 1.1] en 2 de 10 semillas de Fashion (1.06 a 1.19); no cumple. La homeostasis, sola, fija
  la tasa en ~4.8 eventos por presentación en 5 000 ejemplos; con aprendizaje la persigue durante
  todo el flujo.
- Estabilidad, causa y corrección. La variable que regula la homeostasis (promedio temporal de la
  traza de tasa propia) queda en rho = 0.040 sin aprendizaje y se aparta de su punto fijo con
  aprendizaje (0.036 a 0.044): la compensación es lenta respecto de la plasticidad (Zenke y Gerstner
  2017; Zenke, Agnes y Gerstner 2015). Corrección: homeostasis intrínseca y PV 10 veces más rápidas
  (eta_ip 1e-3, eta_pv 0.1; el factor más chico que cumplió en el piloto). Con 10 semillas:

  | Datos | Regla completa | Reservorio | Diferencia (IC 95 %) | Razón de tasas | Sin meseta | Spikes (× sin meseta) |
  |---|---|---|---|---|---|---|
  | MNIST | 93.24 ± 0.29 | 89.38 ± 0.25 | +3.86 [3.62, 4.10], 10 de 10 | 1.008–1.014, 10 de 10 | 93.40 ± 0.29 | 3 097 (1.45) |
  | Fashion | 81.79 ± 0.27 | 79.47 ± 0.28 | +2.32 [2.04, 2.60], 10 de 10 | 0.994–1.013, 10 de 10 | 81.05 ± 0.33 | 3 124 (1.47) |

  Cumple el criterio de estabilidad y el de la etapa 2 en MNIST y Fashion. Con la compensación
  rápida la meseta deja de aportar en MNIST (−0.16, IC [−0.37, 0.06]) y aporta +0.74 en Fashion
  ([0.46, 1.01], 10 de 10): parte de su ganancia anterior compensaba la lentitud de la homeostasis.
- Cierre de la etapa 2 con el default vigente (meseta K 3, ganancia apical normalizada,
  compensación 10 veces más rápida), 10 semillas, contra el reservorio del mismo tamaño y con las
  mismas constantes; ablación sin meseta con las mismas semillas. Enseñanza supervisada en la
  salida transportada localmente; sin gradiente global.

  | Datos | Default | Reservorio | Diferencia (IC 95 %) | Razón de tasas | Spikes | Sin meseta (ablación) |
  |---|---|---|---|---|---|---|
  | MNIST | 93.24 ± 0.29 | 89.38 ± 0.25 | +3.86 [3.62, 4.10], 10 de 10 | 1.008–1.014 | 3 097 | 93.40 ± 0.29; +4.02 [3.79, 4.24], 10 de 10; 2 138 spikes |
  | Fashion | 81.79 ± 0.27 | 79.47 ± 0.28 | +2.32 [2.04, 2.60], 10 de 10 | 0.994–1.013 | 3 124 | 81.05 ± 0.33; +1.58 [1.29, 1.88], 10 de 10; 2 120 spikes |
  | CIFAR gris local | 30.45 ± 0.47 | 26.30 ± 0.60 | +4.15 [3.69, 4.61], 10 de 10 | 0.998–1.001 | 7 453 | 30.15 ± 0.46; +3.85 [3.44, 4.27], 10 de 10; 5 144 spikes |
  | XOR, 20 presentaciones | 0.95 (9 de 10 resueltas) | 0.75 | +0.20 [0.06, 0.34]; 6 victorias y 4 empates | — | — | 0.90; +0.125 [0.03, 0.22]; 5 y 5 |
  | XOR, 1 presentación | 0.906 | 0.670 | +0.236 [0.165, 0.307], 10 de 10 | — | — | 0.828; +0.158 [0.085, 0.230], 10 de 10 |

  Con ruido gaussiano 0.2 en la entrada: MNIST 91.6 contra 84.7; Fashion 80.0 contra 74.3; CIFAR
  29.6 contra 22.3. Dimensión efectiva menor que la del reservorio en los tres (11.9, 7.0 y 7.3
  contra 38.2, 14.2 y 33.2). Veredicto: cumple el criterio de la etapa 2 y el de estabilidad en
  MNIST, Fashion y CIFAR gris local. En XOR no cumple el criterio preinscrito de 20 presentaciones:
  en 4 semillas el reservorio también resuelve los 4 patrones y el empate en el techo no cuenta
  como superar; con la evaluación de una presentación supera en 10 de 10.
- Ganancia apical normalizada sola, con compensación ×10, 10 semillas: MNIST 93.43 (+0.04 sobre sin
  meseta); Fashion 81.17 ± 0.26: +1.70 sobre el reservorio [1.43, 1.97], 10 de 10; +0.12 sobre sin
  meseta [−0.21, 0.45], 7 de 10; −0.62 contra el default [−0.86, −0.38], 0 de 10.
- Prueba sin techo de la familia de XOR (criterios en
  `results/dendritas/criterios_etapa2_paridad4.json`): calibrada sólo con el reservorio en semillas
  piloto 100 a 109 (paridad de 4 bits con 8 unidades: reservorio entre 0.44 y 0.69), medida en las
  semillas 0 a 9 con cada uno de los 16 patrones presentado 20 veces. Default 0.750 contra 0.550 del
  reservorio: +0.200, IC 95 % [0.116, 0.284], 10 de 10 sin empates; cumple. Ablación sin meseta:
  0.688, +0.138 [0.079, 0.196], 9 de 10 y un empate. Ninguna semilla resuelve los 16 patrones en
  50 000 ejemplos. Con esta prueba, la etapa 2 queda cumplida en la familia de XOR, MNIST, Fashion
  y CIFAR gris local.

#### 6.1.4 Etapa 1: superficie de sensibilidad

La dinámica y el signo de la plasticidad se verifican por test.

- Etapa 1, superficie de sensibilidad de la neurona (criterios en
  `results/dendritas/criterios_etapa1_superficie.json`; tabla completa en
  `results/dendritas/resumen_etapa1_superficie.json`). Fashion, una pasada, 300 ocultas, contra el
  reservorio del mismo tamaño con las mismas constantes; 5 semillas en los puntos ×0.5 y ×2 de cada
  parámetro y 3 en el resto. Los 33 puntos cumplen a la vez el criterio de la etapa 2 y el de
  estabilidad. Rango de la diferencia con el reservorio, en puntos de sonda:

  | Parámetro | Valores medidos | Diferencia con el reservorio | Razón de tasas |
  |---|---|---|---|
  | eta × alpha | eta 1.25e-4 a 2e-3 (×0.25 a ×4) × alpha 0.5, 1, 2 (15 puntos) | +1.33 a +2.72 | 0.934 a 1.088 |
  | T | 50, 200 ms | +2.31, +3.23 (5 773 spikes con 200) | 0.972 a 1.007 |
  | eta_s (SST) | ×0.1, ×0.5, ×2, ×10 | +0.87 (×0.1) a +2.37 | 0.932 a 1.022 |
  | eta_a (SST tónica) | ×0.1, ×0.5, ×2, ×10 | +1.98 a +2.33 | 0.981 a 1.020 |
  | eta_ip (homeostasis intrínseca) | ×0.25, ×0.5, ×2, ×4 | +1.97 a +2.66 | 0.993 a 1.084 |
  | eta_pv (PV) | ×0.25, ×0.5, ×2, ×4 | +1.90 a +2.68 | 0.973 a 1.027 |

  Criterio de salida de la etapa 1 (región de ×0.5 a ×2 en cada parámetro): cumplido. Los bordes
  más cercanos al límite de estabilidad son eta ×4 con alpha 2 (razón hasta 1.088) y eta_ip ×0.25
  (hasta 1.084); la ganancia más baja, eta_s ×0.1 (+0.87).

#### 6.1.5 Etapa 3: crédito entre capas

Balance de la etapa, cerrada en su forma supervisada. En tasas, fa y H3c cumplen la profundidad.
En spikes, la retroalimentación directa (H-a) resolvió el relevo y pasó al default, pero 3 capas
quedan 1.94 puntos debajo de 1 capa. El colapso de dimensión resultó un síntoma (H-b), y ni el
oráculo sin ruido de muestreo ni la regla de la búsqueda evolutiva cerraron la brecha. El detalle,
por hipótesis:

- Etapa 3, en tasas, arquitectura local de CIFAR-10 en grises, 5 semillas (criterios en
  `results/dendritas/criterios_etapa3_tasas.json`). Referencia fa: 35.67 ± 0.39 con 1 capa y
  38.17 ± 0.37 con 3.

  | Hipótesis | 1 capa | 3 capas (capa 1 / 2 / 3) | 3 − 1 | Coseno con fa por capa | Coseno con el gradiente exacto | Saturación de las capas 2 y 3 |
  |---|---|---|---|---|---|---|
  | Ráfagas (sigmoide) | 34.70 ± 0.43 | 35.1 / 34.3 / 33.59 ± 0.17 | −1.12 | — | — | 0.23 / 0.32 |
  | H3a: SST lleva el apical al régimen lineal | 36.61 ± 0.17 | 35.7 / 28.4 / 18.10 ± 3.66 | −18.51 | 0.64 / 0.68 / 0.98 | 0.03 / 0.10 / −0.03 | 1.00 / 1.00 |
  | H3b: meseta lineal recortada | 35.27 ± 0.40 | 35.3 / 34.2 / 33.60 ± 0.45 | −1.67 | 0.94 / 0.94 / 0.94 | 0.03 / 0.11 / 0.38 | 0.30 / 0.21 |

  Ninguna cumple. En H3a, dividir el apical por su RMS sube la ganancia cuando la señal de error
  es chica y las capas 2 y 3 saturan por completo. En H3b la dirección del cambio coincide con la
  de fa (coseno 0.94 en las tres capas), pero la probabilidad de ráfaga está acotada a [0, 1]
  alrededor de pb = 0.3: el error negativo no puede pasar de −0.3 y el positivo de +0.7, y en la
  salida la clase correcta con tasa baja recibe un error 5.7 veces menor que el de fa. La
  asimetría y el recorte de la señal, no su dirección, impiden que la profundidad sume.
- H3c (criterios en `results/dendritas/criterios_etapa3_h3c.json`): punto de trabajo simétrico
  (pb 0.5) y meseta lineal p = clip(pb + amp h u), amp 0.125, con la plasticidad (p − pb) z / amp.
  5 semillas: 35.75 ± 0.38 con 1 capa; 35.6 / 35.6 / 38.16 ± 0.38 con 3; +2.42 contra 1.14 de 3
  desvíos, 5 de 5; igual a fa (38.17 ± 0.37). Razón de normas con fa al final: 1.00 en la salida y
  en las tres capas (H3b: 0.43). Cumple en tasas: sin recorte, la regla es algebraicamente fa. Costo
  en spikes de pb 0.5 (una capa, Fashion, semilla 0): 4 152 spikes por inferencia contra 3 119 con
  pb 0.3, misma sonda (81.7). Plausibilidad: pb 0.5 queda fuera de lo observado in vivo (10–30 %)
  y del óptimo de información por spike (~0.31, Naud y Sprekeler 2018).
  En CIFAR la ganancia de la capa sobre el reservorio viene de la regla de ráfagas y no de la
  meseta: la meseta solo ayuda donde el crédito es ruidoso (MNIST +0.8, Fashion +1.9).
- H3c en spikes (criterios en `results/dendritas/criterios_etapa3_spikes.json`, resumen en
  `results/dendritas/resumen_etapa3_spikes.json`): default vigente más `plin` 1 (p = clip(pb +
  alpha h z, 0, 1)), pb 0.5, alpha 0.25; CIFAR-10 en grises, la misma arquitectura local (784 /
  576 / 256), 10 000 imágenes × 10 pasadas × 1 vista, T 100, 5 semillas. El flujo se eligió
  calibrando en tasas antes de medir: con 2 vistas la corrida de 3 capas costaba ~1.4 h de CPU;
  con 1 vista, fa da 35.37 con 1 capa, 36.49 con 3 y 31.58 el reservorio de 3 capas.

  | Modelo | Sonda capa 1 / 2 / 3 | Crédito capa 1 / 2 / 3 | Spikes por inferencia | Deriva máxima por capa |
  |---|---|---|---|---|
  | H3c, 3 capas | 27.74 / 28.23 / 24.65 ± 0.60 | 0.037 / 0.066 / 0.116 | 20 016 | 0.998 / 1.002 / 1.112 |
  | Reservorio, 3 capas | 27.26 / 24.53 / 21.36 ± 0.65 | 0.011 / 0.026 / 0.065 | 9 151 | 1.000 |
  | H3c, 1 capa (784) | 31.00 ± 0.40 | 0.357 | 9 827 | 0.991 |
  | Reservorio ancho, 1 capa (1 617) | 26.70 ± 0.77 | — | 9 645 | 1.000 |
  | Default (pb 0.3, sigmoide), 3 capas, 2 semillas | 28.51 / 28.47 / 27.83 ± 0.38 | 0.104 / 0.186 / 0.350 | 15 049 | 0.999 / 1.000 / 1.009 |

  Criterio: (1) capa 3 sobre el reservorio de 3 capas +3.29, IC 95 % [2.76, 3.82], 5 de 5, cumple;
  (2) crédito con IC 95 % > 0 en las tres capas (límite inferior 0.031 / 0.056 / 0.087), cumple;
  (3) costo 1.33 veces el default de 3 capas, cumple; (4) deriva en [0.9, 1.1], falla: capa 3 de
  la semilla 0, 1.112 (las otras 1.02 a 1.08). H3c no cumple y `plin` se borró del núcleo Rust, del
  envoltorio y de la referencia C. Descriptivo, no decide: 3 capas quedan debajo de 1 capa (−6.35,
  IC [−7.29, −5.41], 0 de 5), del reservorio ancho con las mismas neuronas (−2.05, IC [−3.28,
  −0.82]) y del default de 3 capas (−3.51, 2 semillas). Con 3 capas el crédito de la capa 1 es un
  décimo del de la red de 1 capa (0.037 contra 0.357) y un tercio del default (0.104). La lectura
  en línea casi no aprende en este flujo (precisión 17.5 % con 3 capas, 26.2 % con 1). En este
  flujo ni fa en tasas discrimina 3 capas contra 1 y el reservorio de 3 capas es un control débil:
  los criterios 1 y 2 muestran que el crédito llega a las capas bajas, no que la profundidad pague.
- H3d (criterios en `results/dendritas/criterios_etapa3_h3d.json`, resumen en
  `results/dendritas/resumen_etapa3_h3d.json`): el default vigente, sin mecanismo nuevo, en el
  régimen que discrimina (10 000 imágenes × 10 pasadas × 2 vistas; en tasas bp da 42.5 / 46.5 y
  fa 35.7 / 38.2 con 1 / 3 capas), 5 semillas.

  | Modelo | Sonda capa 1 / 2 / 3 | Crédito capa 1 / 2 / 3 | Dimensión por capa | Spikes |
  |---|---|---|---|---|
  | H3d, 3 capas | 28.70 / 28.81 / 27.49 ± 0.44 | 0.076 / 0.131 / 0.263 | 9.3 / 5.6 / 5.1 | 14 994 |
  | H3d, 1 capa (784) | 30.79 ± 0.49 | 0.246 | 11.5 | 7 598 |
  | Reservorio, 3 capas | 26.52 / 24.12 / 21.54 ± 0.23 | — | 33.6 / 89.3 / 129.7 | 7 407 |
  | fa en tasas, 3 capas (referencia) | — / — / 38.17 | — | 16.1 / 15.7 / 9.1 | — |

  Criterio: (1) +5.95 sobre el reservorio de 3 capas, IC 95 % [5.29, 6.61], 5 de 5, cumple;
  (2) crédito con IC 95 % > 0 en las tres capas (límite inferior 0.054 / 0.100 / 0.218), cumple;
  (3) costo: la base es el default, cumple por construcción; (4) deriva 0.978–1.015, cumple;
  (5) entrada a la etapa 4: 3 capas − 1 capa = −3.30, IC [−4.12, −2.48], 0 de 5, no cumple.
  Ruido de muestreo de ráfagas (50 imágenes × 10 repeticiones): la varianza entre imágenes es
  0.17 / 0.16 / 0.18 de la de muestreo con 3 capas y 0.26 con 1; fracción de ráfagas 0.29–0.30.
  De los 3.30 puntos, 2.1 aparecen ya en la capa 1 (28.70 contra 30.79 sin capas encima) y 1.2 de
  la capa 1 a la 3; el crédito de la capa 1 es un tercio del de la red de 1 capa. Coseno entre la
  retroalimentación fija Y y los pesos hacia adelante de la capa de arriba al final (semillas 3 y
  4): 0.008–0.011 en la capa 1, 0.035–0.041 en la 2 (al inicio, |coseno| < 0.011).
- Diagnóstico del código hacia adelante (criterios en
  `results/dendritas/criterios_etapa3_adelante.json`): las redes de H3d guardadas al final del
  aprendizaje (semillas 3 y 4), evaluadas sin plasticidad con T 100, 200 y 400 y con ensambles de 4
  y ruido de membrana 0.02. La única fuente de azar hacia adelante es la entrada de Poisson, que
  el ensamble comparte. Con 3 capas, la pérdida de capa 1 a 3 pasa de 1.12 y 2.80 (T 100) a 1.04 y
  2.52 (T 400), y la capa 3 sube 1.58 y 1.30: no se cumple la regla (pérdida a la mitad y +1.8), el
  ruido de conteo no es la causa. Con T 400 la red de 1 capa da 31.3 y la de 3, 29.2. El ensamble
  de 4 no cambia la sonda (27.7 contra 28.0 en la capa 3). El reservorio sí depende de T: su capa 3
  sube 4.2 puntos de T 100 a T 400.
- Dimensión por capa en tasas, el mismo flujo (descriptivo, `results/dendritas/resumen_etapa3_causa_a.json`):
  fa 15.1 con 1 capa y 16.1 / 15.7 / 9.1 con 3; bp 136.9 y 24.4 / 30.1 / 14.3. El colapso a ~5 de
  las capas 2 y 3 de H3d es propio de spikes.
- H-a, relevo (criterios en `results/dendritas/criterios_etapa3_causa_b.json`, resumen en
  `results/dendritas/resumen_etapa3_causa_b.json`): con `direct`, el apical de cada capa oculta
  recibe las ráfagas de la salida por una proyección fija al azar Y[l] (U[L] × U[l]), con el mismo
  demultiplexado, la misma regla y el protocolo de H3d, 5 semillas. Sonda 30.94 / 31.06 / 28.85;
  crédito 0.267 / 0.291 / 0.178; dimensión 11.3 / 10.2 / 7.0; razón varianza entre imágenes /
  de muestreo 0.45 / 0.13 / 0.36 (relevo: 0.17 / 0.16 / 0.18). Criterio: (1) capa 3 +1.36 sobre
  el relevo, IC 95 % [0.28, 2.45], 5 de 5, cumple; (2) capa 1 +2.23, IC [1.26, 3.20], cumple;
  (3) deriva 0.918–1.073, cumple; (4) spikes 1.00 veces, cumple. Pasa al default (tabla 4.4); los
  protocolos registrados antes se corren con `direct=0` (`SIN_MESETA`, `E3_HIST`). La capa 1
  iguala a la red de 1 capa (+0.15, IC [−0.56, 0.86]): el relevo explica la pérdida de la capa 1.
  3 capas siguen debajo de 1 capa (−1.94, IC [−3.40, −0.47], 0 de 5): lo que queda se pierde de
  la capa 2 (31.06) a la 3 (28.85), con el crédito de la capa 3 más bajo que con relevo (0.178
  contra 0.263).
- H-b, colapso de dimensión (criterios y enmienda en `results/dendritas/criterios_etapa3_causa_c.json`,
  calibración en `results/dendritas/resumen_etapa3_calib_lateral.json`): inhibición lateral local
  entre los canales de cada posición, con la regla anti-hebbiana de Földiák, calibrada sólo en las
  semillas piloto 100 y 101 (2 000 imágenes × 10 pasadas × 2 vistas). Sin lateral, la capa 3 da
  30.39 con dimensión ~5.5. Con rho_lat 0.5 la lateral decorrelaciona y la dimensión de la capa 3
  sube a 14.3 / 52 / 82 / 49 (eta_lat 1e-5 / 3e-5 / 1e-4 / 1e-3), pero la sonda baja a 28.01 /
  25.43 / 22.20 / 18.35: más dimensión sin información de clase, como el reservorio (dimensión
  130, sonda 21.5). Con rho_lat 1.0 la lateral casi no se forma y la dimensión queda en ~5. La
  mejor (3e-5, rho 1.0: 30.10 y 30.86 contra 29.90 y 30.88) no quedó debajo en las dos semillas,
  y la regla de la enmienda pedía medirla completa. **Desvío de lo preinscrito:** la medición en
  las semillas 0 a 4 se cortó antes de terminar la primera corrida, porque la configuración elegida
  es casi inerte (dimensión ~5, criterio 2 inalcanzable) y no prueba la hipótesis. Veredicto: falla
  en calibración, con evidencia piloto (2 semillas, flujo reducido). La lateral se borró del núcleo
  Rust, de la referencia C, de `net.py`, de `dual.py` y de los tests. El colapso de dimensión es
  un síntoma de la regla, no la causa: decorrelar sin crédito no agrega información de clase.
- Oráculo de diagnóstico (criterios en `results/dendritas/criterios_etapa3_oraculo.json`, resumen
  en `results/dendritas/resumen_etapa3_oraculo.json`): con la ráfaga esperada p en lugar de la
  muestreada en la plasticidad de las capas ocultas y en el apical que llega de la salida, la
  misma regla, semillas piloto 100 y 101, 2 000 × 10 × 2 vistas. El crédito sube (capa 1 de 0.36
  a 0.44, capa 2 de 0.41 a 0.53, capa 3 de 0.33 a 0.43) y la sonda no cambia: capa 3 con 3 capas
  29.92 y 30.80 (sin oráculo 29.90 y 30.88), 1 capa 30.38 y 30.36 (sin oráculo 30.00 y 30.16).
  Brecha 3 capas − 1 capa: −0.46 y +0.44 con oráculo, −0.10 y +0.72 sin él; la regla de corte
  pedía > 0 y +1 en las dos semillas. Veredicto: el ruido de muestreo de la enseñanza no es la
  causa; queda en la regla. Límite: este flujo piloto casi no separa 3 capas de 1 (brecha ~0 sin
  oráculo), así que descarta un efecto grande del ruido, no uno chico. El oráculo era una opción
  temporal del núcleo y se borró.
- Oráculo a escala completa (enmienda `escala_completa` de los criterios; protocolo de H-a, semillas
  piloto 100 y 101). Sin oráculo, la capa 3 da 29.40 y 30.50 con 3 capas y la red de 1 capa 31.02
  y 30.50: brecha −1.62 y 0.00. Con oráculo, 30.48 y 27.82 contra 31.18 y 30.74: brecha −0.70 y
  −2.92. El crédito con oráculo sube en la red de 1 capa (0.20 a 0.30) y en la capa 1 de la de 3
  capas de la semilla 100 (0.27 a 0.37), pero no en la 101 (0.30 a 0.21). Validez: la brecha
  default debía ser ≤ −1 en las dos semillas y en la 101 es 0.00: la prueba no discrimina. En la
  semilla 100, la única válida, el oráculo mejora la brecha en más de la mitad (−1.62 a −0.70); en
  la 101 la empeora. Veredicto preinscrito: no discrimina. Con esa variación entre semillas, dos
  semillas no alcanzan para separar el efecto del ruido de la enseñanza. Se borró el oráculo.

- Búsqueda evolutiva de reglas locales (criterios en
  `results/dendritas/criterios_etapa3_evolucion.json`; validez en `resumen_evo_validez.json`;
  reevaluación en `veredicto_evo_reevaluacion.json`). Se buscó en un sustituto en tasas de la red de
  spikes, con ráfagas muestreadas (`bioelastic/dendritas/evolucion.py`), sobre Fashion y MNIST con
  conectividad local. CIFAR gris quedó reservada para la verificación. El genoma tiene 8 parámetros
  de una regla local por neurona de las capas ocultas:
  g = th_b (B − pb E) + th_u E u + th_h E (z − th_thr) − lam E. Los términos son ráfaga, apical
  directo (Urbanczik y Senn 2014), hebbiano con umbral y LTD constante, más pb, alpha y eta.
  Validez (semillas 100 y 101): brecha 3 − 1 capa de −2.29 con el default y de −0.86 con fa, un
  margen de 1.43 ≥ 1. La búsqueda usó μ 4, λ 10, élite, 25 generaciones y la semilla 200; las 5
  mejores se reevaluaron con las semillas 300 a 302. Pasó la de mayor aptitud media (4.49 contra
  1.42 del default): th_b 1.11, th_u 0.44, th_h −1.58, th_thr 0.32, lam 0.125, pb 0.20, alpha 1.57
  y eta ×0.55, con brecha 3 − 1 de +0.74 (default −2.21). Los márgenes son frágiles. Las candidatas
  1 a 4 quedan dentro de 0.03 de aptitud. Parte de la brecha viene de una red de 1 capa peor (MNIST
  88.4–89.1 contra 92.6–92.9 del default). En valor absoluto, su red de 3 capas supera al default en
  Fashion (80.2 contra 79.0) pero no en MNIST (90.8 contra 91.6).
- Verificación en spikes de la regla evolutiva (criterios, enmienda y ablaciones en
  `results/dendritas/criterios_etapa3_evo_spikes.json`; calibración en
  `resumen_etapa3_evo_calibracion.json`; veredicto en `resumen_etapa3_evo_spikes.json`). La regla se
  tradujo por evento, con variables locales de cada neurona:
  - b: tamaño de la ráfaga.
  - u_a: desvío apical normalizado, el mismo que entra en la probabilidad de ráfaga.
  - z: tasa propia antes del evento dividida por e_max, la misma variable de la compuerta h = 1 − z.
  - ltd: solo en las capas ocultas.
  - pb y alpha: globales.
  - eta: relativo al default, 2.73e-4.

  Quedó implementada en el núcleo Rust y en la referencia C, iguales bit a bit. Con th_b 1 y el
  resto en 0 reproduce bit a bit la red de siempre (test con golden). Calibración piloto (semillas
  100 y 101, 2 000 × 10 × 2 vistas): el default, re-corrido con el núcleo nuevo, dio los mismos
  números guardados. La traducción tal cual rompe la red en los cuatro puntos de eta × pb:
  - deriva 0.21–0.80;
  - capa 3 de 12.4 a 14.6, contra 30.39;
  - dimensión de la capa 3 de 1.1 a 1.9;
  - salida en el azar.

  Diagnóstico (semilla 100, 4 000 presentaciones): el peso medio de la capa 1 baja sin freno
  (−0.06, −0.23, −0.51 y −0.85 cada 1 000 presentaciones) y el sesgo lo compensa (de 0.40 a 3.40).
  En spikes, los términos nuevos tienen media distinta de cero. El apical tiene media −0.11, porque
  la SST tónica lo desplaza para que la fracción de ráfagas sea pb. Además, los términos nuevos se
  correlacionan con la subida de las trazas al comienzo de cada presentación. La SST regula solo
  B − pb, así que nada los cancela. En el sustituto no hay SST, ni homeostasis intrínseca, ni
  reinicio por presentación, y el sesgo aprende con g. Ahí los cuatro términos se anulan en la media
  por la tasa: +0.05, +0.03, +0.04 y −0.125 por evento.

  Enmienda, preinscrita antes de medir en las semillas 0 a 4: la SST de las ocultas regula g. Con la
  regla de ráfagas, g = B − pb, así que el default no cambia. Solo evo 7 (eta 2.73e-4, pb 0.30)
  cumplió la deriva en las dos semillas piloto. Su capa 3 dio 20.13 contra 30.39, con la salida en
  el azar. Medición con el protocolo de H-a, semillas 0 a 4:

  | Modelo | Sonda capa 1 / 2 / 3 | Dimensión por capa | Crédito capa 1 / 2 / 3 | Deriva por capa | Spikes | Salida |
  |---|---|---|---|---|---|---|
  | Regla evolutiva (evo 7), 3 capas | 22.87 / 21.28 / 15.57 ± 1.32 | 10.7 / 7.3 / 2.3 | 0.099 / 0.137 / 0.108 | 0.69–0.74 / 0.99–1.00 / 0.77–0.82 | 13 251 | 11.3 % |
  | Default (H-a), 3 capas | 30.94 / 31.06 / 28.85 ± 0.79 | 11.3 / 10.2 / 7.0 | 0.267 / 0.291 / 0.178 | 0.918–1.073 | 15 040 | 21.7 % |
  | Regla evolutiva, 1 capa | 27.96 ± 0.29 | 4.8 | — | 0.93 | 7 002 | 15.9 % |
  | Default, 1 capa | 30.79 ± 0.49 | 11.5 | 0.246 | 0.998–1.002 | 7 598 | 23.1 % |

  Criterios:
  1. Capa 3 contra el default: −13.28, IC 95 % [−15.38, −11.19], 0 de 5. No cumple.
  2. Deriva: la capa 1 cae a 0.69–0.74 en las 5 semillas. No cumple.
  3. Costo: 0.88 veces los spikes. Cumple.
  4. Entrada a la etapa 4: 3 capas − 1 capa = −12.39, IC [−13.85, −10.93], 0 de 5, contra un
     umbral de +3.96. No cumple.

  La regla no cumple y se borró del núcleo Rust, de la referencia C, de los envoltorios y de los
  tests: th_b, th_u, th_h, th_thr, ltd y sst_g. Con una sola capa también queda debajo del
  default: −2.83, IC [−3.64, −2.02], 0 de 5.

  Ablaciones descriptivas (`resumen_etapa3_evo_ablaciones.json`), con las semillas piloto, el
  flujo de calibración y la SST sobre g. La capa 3 del default da 30.39:

  | Variante | Capa 3 | Deriva mínima | Crédito capa 1 / 2 / 3 | Dimensión de la capa 3 | Salida |
  |---|---|---|---|---|---|
  | Sólo pb 0.20, alpha 1.57 y eta ×0.55, con la regla de ráfagas (evo 11) | 28.40 | 0.997 | 0.35 / 0.41 / 0.39 | 5.9 | 19.4 % |
  | Ráfaga y apical, sin hebbiano ni LTD (evo 9) | 29.48 | 0.999 | 0.24 / 0.30 / 0.16 | 4.1 | 23.1 % |
  | Ráfaga, hebbiano con umbral y LTD, sin apical (evo 10) | 12.07 | 0.52 | 0.00 / 0.00 / −0.01 | 1.1 | 10.9 % |
  | Regla completa (evo 5) | 18.38 | 0.81 | 0.21 / 0.14 / 0.10 | 3.7 | 10.3 % |

  El par hebbiano negativo y LTD es lo que rompe la red en spikes. Anula el crédito en las tres
  capas, colapsa la capa 3 a dimensión 1 y hace caer la tasa de las capas 1 y 3. El término apical
  sin compuerta no rompe nada: suma 1.1 puntos sobre los parámetros globales solos, pero no llega
  al default. Los parámetros globales traducidos cuestan 2.0 puntos en la capa 3.

### 6.2 Mundo digital y etapa 4

Mundo digital sin cuerpo físico: la energía de cómputo baja con cada spike y cada cambio de
sinapsis, y el mundo paga por predecir bien y responder útil. Hay fuentes que parecen informativas
y no pagan, datos engañosos que pagan al principio y dañan después, señales de pérdida,
competidores, contextos, una fuente de ruido y una tasa de cambio ajustable. Señales internas como
tercer factor. Evolución de genomas con desafíos que coevolucionan. Fracasos fijados antes de
medir: torpor, persistencia de la comida falsa, sin renovación del miedo, quedarse en el ruido,
plasticidad que evoluciona a 0, estancamiento. Código en `bioelastic/mundo/`; experimentos en
`experiments/exp_mundo.py` (fases 1 a 4), `experiments/exp_necesidad.py` (etapa 4) y
`experiments/exp_conjunciones.py` (banco de conjunciones); resultados en `results/mundo/`.

#### 6.2.1 Fases 1 a 4 del mundo

**Fase 1: el mundo.** La primera versión era una grilla física, con cuerpo, intestino, toxinas y
depredadores. Se rediseñó como mundo digital según la [regla de mente con interfaces
digitales](02-principios.md#24-regla-de-mente-con-interfaces-digitales), conservando la función:

- Variables vitales que la red no puede escribir: energía de cómputo, memoria explícita con
  capacidad y corrupción de datos. Morir es quedarse sin energía.
- K fuentes de datos con roles: real, que paga por predicción correcta con liquidación demorada;
  falsa, ruido con formato de señal que acusa recibo y no paga; tóxica, que paga poco y deja
  corrupción latente; aprendible, aprendida y ruido, que no pagan.
- Actos: esperar, atender una fuente, apostar, guardar y reorganizar. Amenaza: una alarma que crece
  sobre la fuente atendida y quita energía de golpe.
- La firma del acuse es el análogo del sabor y la liquidación el análogo post-ingestivo.
- Aislamiento: la red recibe solo una observación inmutable y devuelve una salida; no tiene
  referencia al mundo, a sus recursos, a archivos, a la red ni al reloj. El balance de energía se
  verifica en cada paso.

**Fase 2: señales internas como tercer factor.** Homeostasis con techo en el déficit actual,
Keramati y Gutkin 2014; valor en dos escalas, ínsula con la firma y liquidación tardía; Pavlov por
modalidad con matriz de preparación y extinción conjuntiva con el contexto; amenaza innata; progreso
de aprendizaje; relevancia relativa a lo habitual; estado emocional lento. Detalle en
`bioelastic/mundo/senales.py`.

**Fase 3: protocolos con criterios fijados antes**, semillas 0 a 4 (`results/mundo/criterios_fase3.json`):

- Pasan: saciedad; aprender a desconfiar de la fuente falsa en 2–24 encuentros; Garcia-Koelling
  selectivo en 5/5; miedo en un ensayo con renovación por contexto, 0.22–0.25 en A y 0 en B; y
  curiosidad que no cae en el ruido.
- La red guiada solo por sorpresa pasa 0.59–0.74 del tiempo en ruido.
- No pasaron: la consolidación retroactiva, con evidencia débil; la supresión de la conducta por
  dolor; y la alostasis, que quedó como no demostrada.
- Fases 3b a 3d: correcciones por causa con criterios fijados antes de volver a medir; el marcado y
  captura se borró por la regla fijada. Detalle completo, con cada causa, en el
  [registro de resultados negativos](07-resultados-negativos.md#7-registro-de-resultados-negativos).

**Fase 4: evolución.** Dos lazos anidados: en vida aprende la red, entre vidas evoluciona el genoma,
nunca los pesos. Desafíos que crecen con la población: tasa de cambio del mundo ajustable, con la
predicción de una U invertida de la plasticidad; parásitos que coevolucionan; nichos con criterio
mínimo y ambientes que mutan con la población. Controles: recompensa igual a la aptitud
(Singh-Barto) y plasticidad congelada (Baldwin). El pago se ajustó para sostener una población de 32
(p_regen 0.3).

- **f4r** (1 nicho, 100 épocas, semilla 0; `results/mundo/f4r_informe_s0.json`). La U invertida
  fracasa por la regla preinscrita: máximo en la tasa 0 (3.74; 0.3: 2.50; 1: 2.48; 3: 3.12;
  10: 1.44), y las tasas 30 y 100 colapsan. Baldwin, la referencia neutra empírica, da 3.69: la
  deriva domina. ¿Paga la plasticidad? Ambiguo: con la tasa 3, la población media es 18.4
  (completo), 21.8 (Baldwin) y 24.1 (aptitud). Sin explotación real, sin plasticidad a 0 y sin
  hiperactividad.
- **Análisis de poder** (`experiments/poder_fase4.py`, `results/mundo/f4_poder*.json`). El diseño
  f4r no tenía poder. El diseño f4b (`results/mundo/criterios_fase4b.json`) alcanza poder 0.89
  para un gradiente de selección de 0.15 o más por unidad log y generación, y 0.73 para 0.1. Con
  gradientes de 0.05 o menos no alcanza el presupuesto de CPU.
- **f4b, semilla 0** (diseño y enmienda en `results/mundo/criterios_fase4b.json`; 200 épocas por
  corrida; sin veredicto hasta completar las 4 semillas). z = media poblacional de log(gen / valor
  inicial) de los genes de plasticidad en las últimas 20 épocas; población media de las últimas
  100 épocas; nacimientos por cabeza y época:

  | Condición | Intento aceptado (extinción previa) | z | Población | Nacimientos por cabeza | Generación media |
  |---|---|---|---|---|---|
  | tasa 0 | 0 | −0.030 | 18.2 | 2.48 | 43.4 |
  | tasa 3 | 1 (época 2) | −0.253 | 30.5 | 0.92 | 38.4 |
  | tasa 10 | 1 (época 2) | +0.201 | 21.4 | 2.89 | 70.5 |
  | Baldwin | 1 (época 3) | −0.490 | 17.5 | 2.36 | 60.1 |
  | Singh-Barto | 0 | +0.110 | 24.6 | 2.36 | 43.3 |

  Estancamiento detectado en las 5 condiciones (primera detección entre las épocas 58 y 131);
  sin explotación del simulador, plasticidad a 0, hiperactividad ni conductas inválidas.

#### 6.2.2 Necesidad 1: anticipar solo cuando hace falta

Criterios, diseño y calibración preinscritos en `results/mundo/criterios_necesidad_1.json` antes de
medir; vidas en `results/mundo/necesidad_1/` (pilotos en `piloto/`). El cerebro y el experimento
están en e0155a0 (`bioelastic/mundo/cerebro.py`, `experiments/exp_necesidad.py`) y se borraron
después del veredicto, como estaba fijado. Los archivos actuales con esos nombres son el cerebro en
tasas y el experimento de necesidad 2t y 3.

- **Cerebro.** Piramidales de dos compartimentos con el núcleo Rust sin cambios: entrada de
  Poisson con la corriente sensorial (fuente atendida, símbolo actual y anterior, recuerdo y
  contexto: 17 líneas), dos capas ocultas de 32 y una salida de 4 × 4 que anticipa el próximo
  símbolo de la fuente atendida. El agente apuesta con esa anticipación, que reemplaza a la tabla
  del modelo del mundo. En cada paso hay una presentación de percibir, sin plasticidad, y, si ocurre
  el evento neuromodulador, una de aprender: la observación anterior otra vez con el símbolo que
  llegó en el apical de la salida, de modo que la ráfaga marca el error y llega a las ocultas por
  la retroalimentación directa. El evento ocurre con probabilidad N = hambre, el déficit de energía
  en [0, 1] de `senales.py`; en esperanza, la consolidación es N veces el cambio de la regla local y
  el gasto de aprender también. El actor y el crítico son lecturas lineales con la regla del
  aprendiz mínimo.
- **Mundo de la prueba.** Dos fuentes reales y una de ruido, sin memoria explícita (capacidad 0),
  regeneración del pago 0.025, cambio de las reglas 2 × 10⁻⁴ por paso y crianza de 4 000 pasos en
  la que el progenitor sostiene a la cría en E 0.5, con hambre moderada. El horizonte es de 30 000
  pasos y el precio por spike de 10⁻⁶: con el del mundo (2 × 10⁻⁵), fijado para el aprendiz mínimo,
  ningún régimen de la red aprende antes de morir ([registro](07-resultados-negativos.md#7-registro-de-resultados-negativos)).
  Con 10⁻⁶, percibir cuesta ~15 % del basal y aprender en cada paso ~30 %. Condiciones del mismo
  tamaño y costo: (a) necesidad, (b) aprender siempre, (c) sin plasticidad, (d) reservorio con la
  misma compuerta, (e) aprendiz mínimo con la tabla, (f) aprender al azar con la probabilidad media
  de (a) en los pilotos, 0.22.
- **Resultados**, semillas 0 a 9:

  | Condición | Vida media (pasos) | Llegan al horizonte | Anticipación en fuentes reales | Energía de aprender por paso | Balance por paso | Spikes por paso |
  |---|---|---|---|---|---|---|
  | (a) necesidad | 16 125 | 2 de 10 | 0.59 | 0.95 × 10⁻⁴ | −1.36 × 10⁻⁴ | 350 |
  | (b) siempre | 12 349 | 0 de 10 | 0.66 | 3.19 × 10⁻⁴ | −1.10 × 10⁻⁴ | 538 |
  | (c) sin plasticidad | 7 451 | 0 de 10 | 0.30 | 0 | −6.15 × 10⁻⁴ | 149 |
  | (d) reservorio | 10 626 | 0 de 10 | 0.46 | 0.69 × 10⁻⁴ | −1.81 × 10⁻⁴ | 232 |
  | (e) aprendiz mínimo con tabla | 30 000 | 10 de 10 | 1.00 | 0.47 × 10⁻⁴ | +0.19 × 10⁻⁴ | 4 |
  | (f) azar, misma tasa | 13 185 | 1 de 10 | 0.56 | 0.81 × 10⁻⁴ | −1.41 × 10⁻⁴ | 328 |

  Diferencias pareadas de vida (IC 95 %, t pareada; semillas en que gana cada lado):
  a − c +8 673 [2 804, 14 543], 9 a 1; a − d +5 499 [−2 298, 13 296], 6 a 4; a − b +3 776
  [−3 884, 11 437], 6 a 4; a − f +2 940 [−6 550, 12 431], 6 a 4; a − e −13 875 [−20 435, −7 315],
  0 a 8 (McNemar p = 0.004 a favor de e). Energía de aprender por paso, a − b: −2.24 × 10⁻⁴
  [−2.55, −1.92] × 10⁻⁴, menor en 10 de 10. Las vidas se reproducen bit a bit con el núcleo de
  417bd6a.
- **Veredicto, con la regla fijada.** El criterio principal no se cumple: (a) gana a (c) pero no al
  reservorio (d). La hipótesis de la necesidad se cumple: (a) no vive menos que (b) y gasta en
  aprender un 70 % menos. La secundaria del momento no se muestra: (f), con la misma cantidad de
  aprendizaje al azar, queda entre (a) y (b) sin separarse. El cerebro se borró y no reemplaza al
  aprendiz mínimo.
- **Lectura.** Aprender a anticipar paga frente a no aprender: sin plasticidad, la anticipación
  queda en el azar (0.30) y la vida termina poco después del destete. Las capas ocultas plásticas
  anticipan mejor que las fijas (0.59 contra 0.46), pero la diferencia de vida, +52 % en la media,
  tiene un desvío entre semillas del mismo orden: con 10 semillas no se separa. La compuerta muestra
  el principio en su forma más simple: aprender solo con déficit conserva la vida y ahorra la mayor
  parte del costo de aprender, mientras que aprender siempre paga ese costo también cuando no hace
  falta. La distancia con la referencia es grande: la tabla aprende las dos fuentes en decenas de
  visitas y la red de spikes necesita miles de presentaciones para el ciclo más simple.
- **Calibración en los pilotos** (registrada en el JSON antes de medir; filas en el
  [registro](07-resultados-negativos.md#7-registro-de-resultados-negativos)). Con la entrada completa de 85 líneas, la red no
  aprende a anticipar. Con 7 fuentes, ni aprender siempre alcanza (0.33). Con una crianza que
  sobrealimenta (E 1.0, sin hambre), la compuerta no abre durante la crianza y (a) muere después del
  destete en 4 de 4 vidas piloto, mientras (b) sobrevive en 2 de 4. Aprender solo por el déficit
  presente no prepara para un déficit futuro: es el caso que la alostasis
  ([3.5](03-fundamentos-biologicos.md#35-motivaciones-evolución-y-desafíos)) resuelve anticipando.

#### 6.2.3 Necesidad 2: un mundo donde la proyección al azar no alcanza

Criterios preinscritos en `results/mundo/criterios_necesidad_2.json` antes de cada paso: validez del
mundo, mundo fijado, tasa de (f) y medición. Las vidas están en `results/mundo/necesidad_2/`. El
cerebro de necesidad 1 se restituyó sin cambios. Al final se borró otra vez, con el experimento; el
código queda en 751393a.

- **Mundo.** `ConfigMundo.ciclo_orden2` (`mundo.tabla_ciclo`, apagado por defecto): cada fuente
  aprendible recorre un ciclo que usa los 4 símbolos. En el ciclo, el par (anterior, actual)
  determina el siguiente y el mejor predictor que mira solo el actual acierta como máximo
  `ciclo_max_orden1`. Cada cambio de reglas sortea ciclos nuevos. El resto es el mundo de
  necesidad 1.
- **Validez, en las semillas piloto 100 a 104, antes de medir.** El primer candidato que cumple
  se fija sin mirar los cerebros que aprenden.
  - W1, ciclos de 8 con orden 1 ≤ 0.5, no cumple. La tabla de un símbolo anticipa 0.26, pero vive
    20 830 pasos de media: apuesta mucho (1 415 apuestas, 38 % acertadas), y un acierto paga 100
    veces lo que cuesta apostar.
  - W2, ciclos de 12 con orden 1 ≤ 0.34, cumple los seis chequeos. La tabla de pares, techo
    descriptivo, vive 30 000 pasos y anticipa 0.98. La tabla de un símbolo vive 4 509 y anticipa
    0.11. El reservorio vive 4 714 y anticipa 0.27.
  - La tasa de (f), 0.51, salió de los pilotos de (a) en W2.
- **Semillas.** Son 33, de la 0 a la 32, como excepción a la regla de 0 a 9 de [5.5](05-metodos.md#55-semillas-piloto-de-selección-y-de-medición). Es la menor n
  con potencia ≥ 0.80 para el efecto y el desvío de a − d de necesidad 1 (t no central). Con 10
  semillas, la potencia era 0.30.
- **Precio por spike.** Se mantiene en 10⁻⁶, por la razón de necesidad 1: con el del mundo, la red
  no vive lo suficiente para aprender. Percibir con la red sin plasticidad cuesta 149 spikes por
  paso, 1.5 × 10⁻⁴: el 15 % del basal. Con la red que aprende, percibir cuesta 274 spikes por paso
  (27 %), y aprender suma 1.7 × 10⁻⁴ por paso en (a) y 3.2 × 10⁻⁴ en (b).
- **Resultados**, semillas 0 a 32:

  | Condición | Vida media (pasos) | Llegan al horizonte | Anticipación (vida / último tercio) | Energía de aprender por paso | Balance por paso |
  |---|---|---|---|---|---|
  | (a) necesidad | 4 780 | 0 de 33 | 0.29 / 0.30 | 1.7 × 10⁻⁴ | −7.4 × 10⁻⁴ |
  | (b) siempre | 4 819 | 0 de 33 | 0.30 / 0.30 | 3.2 × 10⁻⁴ | −8.1 × 10⁻⁴ |
  | (c) sin plasticidad | 4 811 | 0 de 33 | 0.25 / 0.25 | 0 | −7.1 × 10⁻⁴ |
  | (d) reservorio | 5 112 | 0 de 33 | 0.28 / 0.29 | 1.1 × 10⁻⁴ | −6.2 × 10⁻⁴ |
  | (e) tabla de pares, techo | 30 000 | 33 de 33 | 0.98 / 0.98 | 0.5 × 10⁻⁴ | +0.2 × 10⁻⁴ |
  | (f) azar, misma tasa | 4 783 | 0 de 33 | 0.28 / 0.29 | 1.7 × 10⁻⁴ | −7.3 × 10⁻⁴ |

  Diferencias pareadas de vida (IC 95 %):
  - a − c: −31 [−209, 146];
  - a − d: −332 [−648, −16], con 24 semillas a favor del reservorio;
  - a − b: −39 [−306, 228];
  - a − f: −3 [−212, 206].

  Diferencias de anticipación:
  - a − c: +0.040 [0.030, 0.050];
  - a − d: +0.007 [−0.001, 0.016].

  Energía de aprender por paso, a − b: −1.4 × 10⁻⁴ [−1.5, −1.4] × 10⁻⁴, menor en 33 de 33.
- **Veredicto, con la regla fijada.** El criterio principal no se cumple. La hipótesis de la
  necesidad se cumple en la forma: (a) vive lo mismo que (b) con menos energía de aprender. Pero
  ninguno aprende, así que no informa sobre el principio. El momento no se muestra. El cerebro se
  borró otra vez. El mundo de orden 2 queda: es el banco en el que la etapa 4 tiene que mostrar
  que el cerebro es bueno y no solo mejor que controles débiles.
- **Diagnóstico de la causa, descriptivo y fuera de la medición.** Se usó el flujo de la tabla de
  pares en W2 (semilla piloto 100) y aprendizaje en cada paso, sin límite de energía, durante
  30 000 presentaciones.
  - La red de 32 × 32 llega como máximo a 0.39, la de 128 × 128 a 0.41 y la de eta × 5 a 0.40.
    Después cae y termina entre 0.24 y 0.26.
  - Sin cambios de reglas llega a 0.44 con ciclos de 12. Con ciclos de 8 llega a 0.47, contra un
    techo de 0.5 del predictor de un símbolo. Después decae lentamente.
  - En necesidad 1 el ciclo más simple, de período 2, ya pedía unas 2 000 presentaciones.

  La red no aprende la combinación con el anterior, aunque la recibe en la misma presentación. Sin
  cambios de reglas, con ciclos de 12, llega a 0.44, por encima del techo de un solo símbolo
  (0.34): usa algo del anterior. En necesidad 1 eso alcanzaba, porque los ciclos eran cortos.

#### 6.2.4 Banco de conjunciones: la causa y el sustrato

Fuera del mundo, con los ciclos de W2 como datos fijos y la misma entrada que el cerebro.

- **Banco de conjunciones: la causa.** Criterios en
  `results/mundo/banco_conjunciones/criterios.json`; script `experiments/exp_conjunciones.py`.
  - **Diseño.** Los ciclos de W2 se usan como datos fijos: dos fuentes que avanzan cada paso y
    atención que cambia con probabilidad 0.05. La entrada es la misma de 17 líneas del cerebro,
    con el símbolo anterior y el actual. Hay 24 contextos.
  - **Aprendices.** Todos tienen el mismo tamaño (ocultas 32 y 32): la red de dos compartimentos en
    spikes con el núcleo por defecto (S, el oráculo de memoria) y su reservorio (Sr); la regla de
    ráfagas en tasas, fa, bp y el reservorio en tasas.
  - **Calibración y semillas.** La tasa de aprendizaje de cada uno se eligió con la misma regla en
    las semillas piloto 100 y 101. La medición usa las semillas 0 a 9. Un aprendiz cumple si llega
    a 0.9 antes de 2 000 presentaciones por contexto en 8 de 10 semillas.

  | Aprendiz | Acierto final (mín.–máx.) | Llegan a 0.9 | Contra su reservorio (IC 95 %) |
  |---|---|---|---|
  | S, spikes (oráculo) | 0.37 (0.33–0.44) | 0 de 10 | +0.009 [−0.008, 0.027] |
  | Sr, reservorio en spikes | 0.36 (0.34–0.38) | 0 de 10 | — |
  | Ráfagas en tasas | 0.72 (0.58–0.96) | 1 de 10 | +0.038 [−0.021, 0.098] |
  | fa en tasas | 0.96 (0.91–1.00) | 10 de 10, en 4 800 presentaciones en 9 | +0.278 [0.227, 0.328] |
  | bp en tasas | 1.00 | 10 de 10 | +0.323 [0.272, 0.374] |
  | Reservorio en tasas | 0.68 (0.57–0.79) | 0 de 10 | — |

  - **Lectura, preinscrita.** La causa no es la memoria del símbolo anterior, que el oráculo
    tiene, ni formar combinaciones con crédito local y feedback fijo: fa lo hace en unas 200
    presentaciones por contexto. Es el transporte del error por la ráfaga: en tasas, la regla no
    se separa de su reservorio, como en H3a y H3b de la etapa 3 (recorte y asimetría alrededor de
    pb 0.3).
  - **Encima, la implementación en spikes.** En spikes, hasta el reservorio cae a la mitad del
    acierto del reservorio en tasas (0.36 contra 0.68): la lectura misma pierde información por el
    ruido de conteo.
  - **Memoria.** La memoria silenciosa por facilitación de corto plazo
    ([Mongillo, Barak y Tsodyks 2008](https://doi.org/10.1126/science.1150769)), la actividad
    persistente recurrente y conservar el estado entre presentaciones no se implementaron: la
    observación ya traía el símbolo anterior.
- **Banco de conjunciones, ronda 2: ¿se arregla?** Criterios en
  `results/mundo/banco_conjunciones/criterios_ronda2.json`.
  - **Diseño.** Se usaron los mismos datos y la misma medida que en la ronda 1, más los spikes por
    inferencia, que son el costo de una presentación sin plasticidad. Las tasas de aprendizaje se
    eligieron en las semillas piloto 100 y 101, antes de cada fase; la medición usa las semillas
    0 a 9.
  - **Compuerta.** Una versión en spikes cumple si llega a 0.9 en 8 de 10 semillas, supera a su
    reservorio en las mismas condiciones con IC 95 % > 0 y cuesta como máximo 4 veces los spikes
    por inferencia de la red actual (250).

  | Aprendiz | Acierto final (mín.–máx.) | Llegan a 0.9 | Spikes por inferencia (veces la base) | Contra su reservorio (IC 95 %) |
  |---|---|---|---|---|
  | H3c en tasas (pb 0.5, meseta sin recorte) | 0.955 (0.91–1.00) | 10 de 10 | — | +0.278 [0.227, 0.328] |
  | Ráfaga en tasas con pb 0.5 (sigmoide) | 0.745 (0.63–0.87) | 1 de 10 | — | +0.068 [0.018, 0.119] |
  | Spikes, T 20, 4 por clase (la red actual) | 0.37 (0.33–0.44) | 0 de 10 | 250 (1.0) | +0.009 [−0.008, 0.027] |
  | Spikes, T 20, 16 por clase | 0.40 (0.35–0.47) | 0 de 10 | 380 (1.5) | +0.013 [−0.003, 0.030] |
  | Spikes, T 100, 4 por clase | 0.81 (0.71–0.90) | 1 de 10 | 684 (2.7) | +0.292 [0.238, 0.347] |
  | Spikes, T 100, 16 por clase | 0.84 (0.75–0.93) | 2 de 10 | 1 046 (4.2) | +0.315 [0.250, 0.380] |
  | Spikes, T 200, 4 por clase | 0.91 (0.74–0.99) | 7 de 10 | 1 261 (5.1) | +0.362 [0.287, 0.437] |
  | Spikes, T 200, 16 por clase | 0.92 (0.77–0.98) | 8 de 10 | 1 925 (7.7) | +0.380 [0.303, 0.457] |
  | Spikes, T 400, 4 por clase | 0.95 (0.77–1.00) | 9 de 10 | 2 424 (9.7) | +0.411 [0.331, 0.490] |
  | Spikes, T 400, 16 por clase | 0.95 (0.84–0.99) | 8 de 10 | 3 695 (14.8) | +0.409 [0.345, 0.472] |
  | Spikes, pb 0.5 y alpha 4, T 20 | 0.44 (0.38–0.49) | 0 de 10 | 369 (1.5) | +0.067 [0.044, 0.090] |
  | Spikes, pb 0.5 y alpha 1, T 100 | 0.895 (0.83–0.95) | 6 de 10 | 906 (3.6) | +0.361 [0.307, 0.414] |

  - **Reservorios.** El reservorio en spikes queda entre 0.36 y 0.54 en todas las condiciones, de
    0.13 a 0.32 debajo del reservorio en tasas (0.68).
  - **Veredicto, con la compuerta fijada.** En tasas, H3c cumple: la regla de ráfagas con punto de
    trabajo simétrico y meseta sin recorte iguala al alineamiento de feedback, como en la etapa 3.
    En spikes, ninguna versión cumple las tres condiciones. Llegan a 0.9 en 8 de 10 o más T 200
    con 16 por clase y T 400, a 7.7–14.8 veces el costo. Dentro de 4 veces, la más cercana es pb
    0.5 con T 100: 0.895 en 6 de 10. La causa de la ronda 1 queda confirmada: es el ruido de
    conteo, porque con más spikes por presentación la misma regla aprende.

**Informe comparativo: spikes contra tasas** (con los datos de las rondas 1 y 2; la decisión de
sustrato la tomó la ronda 3, abajo).

| | Tasas (valor esperado de la ráfaga, H3c) | Spikes (núcleo Rust) |
|---|---|---|
| Acierto en las conjunciones de W2 | 0.955; 10 de 10 llegan a 0.9 en unas 200 presentaciones por contexto | 0.37 con el costo actual. 0.9 en 8 de 10 recién con T 200 y 16 por clase o con T 400 |
| Costo por inferencia | No se cuenta spike a spike. Una tasa equivale al número esperado de spikes, y su precisión pide muchos | 250 spikes por inferencia hoy. Llegar a 0.9 en 8 de 10 cuesta 1 925 a 2 424 (7.7 a 9.7 veces). El mejor dentro de 4 veces cuesta 906 y queda en 0.895 |
| Cómputo en la máquina | Un producto de matrices por capa, ~3 s para 48 000 presentaciones | ~4 s con T 20 y ~45 s con T 400 para lo mismo |
| Qué se conserva | La regla de ráfagas como valor esperado, el apical, la enseñanza local, la retroalimentación fija al azar (capa por capa: sin la directa de H-a), la compuerta de necesidad y el costo de aprender | Todo lo anterior, con la retroalimentación directa, más los eventos discretos, la ráfaga como multiplexado de la información y la enseñanza, el período refractario, la plasticidad de corto plazo y el cobro literal por spike |
| Qué se pierde | El ruido de muestreo de los spikes, la cuenta de energía por evento (habría que cobrar la tasa esperada por el tiempo), el tiempo de cada spike y la dinámica que necesita la memoria de trabajo silenciosa | La precisión: el ruido de conteo con presentaciones cortas impide aprender combinaciones y baja hasta la lectura de un reservorio a la mitad. Compensarlo cuesta energía que el mundo cobra |

La evidencia sostiene tres caminos. El primero es pasar la etapa 4 a tasas, con H3c, y cobrar la
energía por el número esperado de spikes. El segundo es seguir en spikes con presentaciones de 200
a 400 ms, aceptando de 8 a 10 veces el gasto de percibir, con un mundo que lo pague. El tercero es
seguir en spikes con pb 0.5 y T 100 (0.895, 3.6 veces) y buscar el resto de la precisión. La
compuerta preinscrita cerró el ajuste de la red en spikes en este paso.

**Banco de conjunciones, ronda 3: el sustrato, por el aprendizaje.** Criterios en
`results/mundo/banco_conjunciones/criterios_ronda3.json`, con la enmienda anterior a medir.

- **Orden de decisión.** Se sigue el principio de prioridad de
  [2.5](02-principios.md#25-plan-de-investigación-por-etapas): acierto final y semillas que llegan; después,
  presentaciones hasta 0.9; después, spikes por inferencia. Los spikes se cuentan igual en los dos
  sustratos: en tasas, 25 spikes esperados por unidad con tasa 1 (10 eventos más 3 pb de ráfaga).
- **Candidatos.** En spikes, las mejores versiones sin tope de costo: pb 0.5 con alpha 4, T 400 y
  4 por clase, o T 200 y 16 por clase; además, T 400 y T 200 con pb 0.3. Cada uno se calibró en
  los pilotos y se midió en las semillas 0 a 9.

  | Candidato | Acierto final | Llegan a 0.9 | Presentaciones hasta 0.9 (media) | Spikes por inferencia |
  |---|---|---|---|---|
  | H3c en tasas | 0.955 | 10 de 10 | 5 520 | 484 esperados |
  | Spikes, pb 0.5, alpha 4, T 400 | 0.953 | 9 de 10 | 13 680 | 3 172 |
  | Spikes, pb 0.5, alpha 4, T 200, 16 por clase | 0.943 | 8 de 10 | 19 200 | 2 507 |
  | Spikes, T 400 | 0.946 | 9 de 10 | 16 800 | 2 424 |
  | Spikes, T 200, 16 por clase | 0.923 | 8 de 10 | 22 080 | 1 925 |

- **Veredicto.** Gana tasas en el segundo nivel. El acierto final empata con todos los
  candidatos (los IC incluyen 0) y las semillas que llegan no difieren. H3c llega antes que la
  mejor versión en spikes: diferencia de −8 160 presentaciones, IC [−15 931, −389]. También gasta
  menos spikes.

#### 6.2.5 Necesidad 2t: el cerebro en tasas

Criterios en `results/mundo/criterios_necesidad_2t.json`: necesidad 2 sin cambios, con el sustrato
ganador.

- **Cerebro.** `CerebroTasas`, la misma interfaz, compuerta y lecturas que el cerebro en spikes.
  La red de 17 entradas, ocultas 32 y 32 y salida 4 usa H3c con eta 0.1, la del banco. Cobra los
  spikes esperados con el mismo conteo que el banco. Con resolución 0 y aprendizaje en cada paso
  reproduce bit a bit el banco.
- **Tasa de (f).** Se fijó en 0.23, con los pilotos de (a). El código queda en 492430a y se borró
  después del veredicto.

| Condición | Vida media (pasos) | Llegan al horizonte | Anticipación (vida / último tercio) | Energía de aprender por paso | Balance por paso |
|---|---|---|---|---|---|
| (a) necesidad | 14 190 | 2 de 33 | 0.52 / 0.53 | 1.2 × 10⁻⁴ | −1.6 × 10⁻⁴ |
| (b) siempre | 17 399 | 4 de 33 | 0.65 / 0.56 | 4.8 × 10⁻⁴ | −0.7 × 10⁻⁴ |
| (c) sin plasticidad | 4 734 | 0 de 33 | 0.24 / 0.24 | 0 | −8.5 × 10⁻⁴ |
| (d) reservorio | 11 187 | 0 de 33 | 0.45 / 0.46 | 1.0 × 10⁻⁴ | −1.8 × 10⁻⁴ |
| (e) tabla de pares, techo | 30 000 | 33 de 33 | 0.98 / 0.98 | 0.5 × 10⁻⁴ | +0.2 × 10⁻⁴ |
| (f) azar, misma tasa | 13 132 | 2 de 33 | 0.47 / 0.48 | 1.1 × 10⁻⁴ | −2.4 × 10⁻⁴ |

- **Diferencias pareadas de vida** (IC 95 %; semillas a favor de cada lado):
  - a − c +9 456 [6 544, 12 369], 29 a 4;
  - a − d +3 003 [−104, 6 111], 23 a 10;
  - a − b −3 209 [−6 615, 198];
  - a − f +1 058 [−1 840, 3 956];
  - b − c +12 665 [9 798, 15 532];
  - b − d +6 212 [3 170, 9 254].
- **Diferencias de anticipación:** a − c +0.28 [0.25, 0.31]; a − d +0.07 [0.04, 0.10]; a − b
  −0.13 [−0.17, −0.10].
- **Energía de aprender por paso:** a − b −3.7 × 10⁻⁴ [−3.9, −3.5] × 10⁻⁴.
- **Veredicto, con la regla fijada.** El criterio principal no se cumple: (a) gana a (c) pero no
  a (d), por poco. La hipótesis de la necesidad se cumple en la forma: (a) no vive
  significativamente menos que (b) y gasta un 76 % menos en aprender. Pero anticipa peor, y (b) es
  el único que gana a los dos controles. El momento no se muestra. El cerebro se borró otra vez.
- **Causa propuesta.** El sustrato en tasas resolvió la anticipación que la red en spikes no
  lograba: 0.52–0.65 contra 0.29, y vidas tres veces más largas que sin plasticidad. Lo que falta
  está en la compuerta. El déficit presente la abre en el 24 % de los pasos, y en un mundo que
  cambia, con la anticipación lejos del techo, eso deja poco aprendizaje. Es el caso de la crianza
  sobrealimentada de necesidad 1: aprender solo con hambre presente no prepara para la que viene.

#### 6.2.6 Necesidad 3: confirmación del cerebro y compuerta por defecto

Confirmación del cerebro en tasas y compuertas que se adelantan. Criterios en
`results/mundo/criterios_necesidad_3.json`, fijados antes de medir. Es el mundo W2 y el diseño de
necesidad 2t, con semillas nuevas (33 a 65) que no se usaron antes.

- **Confirmación.** El cerebro que aprende siempre (b) se compara contra (c), la misma red sin
  plasticidad, y contra (d), el reservorio del mismo tamaño que también aprende siempre.
- **Compuertas.** Las tres compuertas se comparan contra (b):
  - (a): el déficit presente.
  - (g1), alostática: N = max(hambre(E), hambre(E + τ b̂)), donde b̂ es la media móvil del balance
    propio de energía por paso.
  - (g2), alostática con sorpresa: N = min(1, g1 + κ ε), donde ε es la media móvil del error de
    anticipación (1 − p del símbolo que llegó). Es la necesidad de información. Las neuronas
    dopaminérgicas responden a la novedad, y la respuesta se habitúa con la repetición
    ([Ljungberg, Apicella y Schultz 1992](https://pubmed.ncbi.nlm.nih.gov/1552316/)). Los monos
    prefieren la información anticipada sobre la recompensa, y las mismas neuronas señalan esa
    preferencia ([Bromberg-Martin y Hikosaka 2009](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC2723053/)).
    El lazo entre el hipocampo y el área tegmental ventral habilita la entrada de lo nuevo en la
    memoria de largo plazo ([Lisman y Grace 2005](https://doi.org/10.1016/j.neuron.2005.05.002)).
- **Calibración en las semillas piloto 100 a 104.** Regla preinscrita: mayor vida media; dentro
  del 2 % de la mejor, mayor anticipación; después, menos energía de aprender.
  - τ con (g1): 100, 300 y 1 000 dan vidas medias de 16 315, 16 805 y 19 407 pasos. Se eligió
    τ = 1 000, el extremo superior de la grilla.
  - κ con (g2) y τ 1 000: 0.25, 0.5 y 1 dan 18 396, 24 068 y 17 500 pasos. Se eligió κ = 0.5.

| Condición | Vida media (pasos) | Llegan al horizonte | Anticipación (vida / último tercio) | Compuerta abierta (fracción de pasos) | Energía de aprender por paso | Balance por paso |
|---|---|---|---|---|---|---|
| (a) déficit presente | 12 976 | 3 de 33 | 0.53 / 0.54 | 0.24 | 1.2 × 10⁻⁴ | −1.7 × 10⁻⁴ |
| (b) siempre | 16 942 | 4 de 33 | 0.67 / 0.56 | 1 | 5.0 × 10⁻⁴ | −0.8 × 10⁻⁴ |
| (c) sin plasticidad | 4 717 | 0 de 33 | 0.25 / 0.26 | — | 0 | −8.8 × 10⁻⁴ |
| (d) reservorio, siempre | 10 723 | 1 de 33 | 0.53 / 0.53 | 1 | 3.3 × 10⁻⁴ | −2.1 × 10⁻⁴ |
| (da) reservorio, déficit | 10 361 | 1 de 33 | 0.46 / 0.48 | 0.31 | 1.2 × 10⁻⁴ | −2.0 × 10⁻⁴ |
| (g1) alostática | 15 513 | 2 de 33 | 0.61 / 0.56 | 0.50 | 2.6 × 10⁻⁴ | −1.2 × 10⁻⁴ |
| (g2) alostática con sorpresa | 14 923 | 3 de 33 | 0.64 / 0.56 | 0.67 | 3.3 × 10⁻⁴ | −1.0 × 10⁻⁴ |
| (e) aprendiz mínimo con tabla de pares, techo | 30 000 | 33 de 33 | 0.98 / 0.98 | — | 0.6 × 10⁻⁴ | +0.2 × 10⁻⁴ |

- **Diferencias pareadas de vida** (IC 95 %; semillas a favor de cada lado):
  - b − c +12 224 [9 515, 14 934], 32 a 1;
  - b − d +6 218 [2 832, 9 605], 26 a 7;
  - b − da +6 581 [3 368, 9 794], 26 a 7;
  - a − b −3 966 [−7 566, −366], 11 a 22;
  - g1 − b −1 429 [−4 309, 1 451], 13 a 20;
  - g2 − b −2 018 [−5 726, 1 690], 14 a 19.
  
  En ningún caso McNemar es significativo.
- **Diferencias de anticipación:**
  - b − c +0.42 [0.37, 0.46];
  - b − d +0.13 [0.08, 0.18];
  - a − b −0.13 [−0.17, −0.09];
  - g1 − b −0.057 [−0.099, −0.016];
  - g2 − b −0.025 [−0.070, 0.021].
- **Energía de aprender por paso, contra (b):**
  - a −3.8 × 10⁻⁴ [−4.0, −3.6] × 10⁻⁴, un 76 % menos;
  - g1 −2.4 × 10⁻⁴ [−2.6, −2.3] × 10⁻⁴, un 49 % menos;
  - g2 −1.7 × 10⁻⁴ [−1.9, −1.6] × 10⁻⁴, un 34 % menos.
- **Veredicto, con la regla fijada.**
  - **El cerebro se confirma con semillas nuevas.** (b) gana a (c) y al reservorio que aprende
    siempre, que es el control más fuerte: con el mismo número de eventos, aprender en las capas
    ocultas paga. Es la réplica de b − d de necesidad 2t (+6 212) con otras 33 semillas.
  - **Compuerta del déficit presente (a): no entra.** Vive menos que (b).
  - **Compuerta alostática (g1): no entra.** No vive menos que (b), pero anticipa peor.
  - **Compuerta alostática con sorpresa (g2): entra.** No vive menos que (b), no anticipa peor y
    gasta un 34 % menos en aprender.
  - **Límite del resultado.** «No peor» significa que el IC 95 % no excluye el empate. No es una
    prueba de equivalencia. La estimación puntual de la vida de (g2) queda 2 018 pasos (12 %)
    debajo de la de (b), y el intervalo es ancho.
- **Lectura.** La necesidad de energía sola, presente o anticipada, abre poco donde el error es
  grande: la anticipación cae. Agregar la necesidad de información recupera la anticipación de
  aprender siempre con un tercio menos de eventos. En este mundo, el ahorro viene de dejar de
  aprender lo que ya se anticipa bien, no de esperar al hambre.
- **Consecuencia en el código: cerebro por defecto.**
  - `CerebroTasas`, con plasticidad completa y la compuerta g2 (τ 1 000, κ 0.5), es el cerebro por
    defecto de `Agente`.
  - El aprendiz LIF mínimo con la tabla de pares queda con `aprendiz="minimo"`, como techo
    descriptivo: conoce la estructura del mundo. Con él se midieron las fases 1 a 4.
    `experiments/exp_mundo.py` y `experiments/diag_balance_mundo.py` lo fijan, junto con el precio
    por spike de la fase 1.
- **Consecuencia en el código: precio por spike.**
  - El cerebro por defecto emite unos 600 spikes esperados por paso; el aprendiz mínimo, unos 6.
  - Con el precio de la fase 1 (2 × 10⁻⁵), el cerebro muere entre los pasos 40 y 54 en el mundo
    por defecto (sonda de 4 vidas). El aprendiz mínimo vive el tramo entero de 3 000 pasos.
  - El precio por defecto del mundo pasa a 10⁻⁶, el de la etapa 4. Con ese precio, las mismas 4
    vidas del cerebro duran 2 172, 485, 3 000 y 3 000 pasos. Las del aprendiz mínimo duran 2 302,
    822, 3 000 y 796.
  - Las corridas de necesidad 3 se reproducen bit a bit después del cambio.

#### 6.2.7 Necesidad 4: prueba de salida de la etapa 4

Los cuatro criterios de [2.5](02-principios.md#25-plan-de-investigación-por-etapas), medidos con el cerebro por
defecto. Criterios en `results/mundo/criterios_necesidad_4.json`, fijados antes de medir. Se usan
el mundo W2 y el diseño de necesidad 3 sin cambios. El cerebro es `CerebroTasas`: H3c con
retroalimentación fija al azar capa por capa, τ 1 000 y κ 0.5.

- **Condiciones:**
  - (g2): el cerebro por defecto, con la compuerta alostática con sorpresa;
  - (b): el mismo cerebro aprendiendo siempre;
  - (c): la misma red sin plasticidad;
  - (d_g2): el reservorio del mismo tamaño con la misma compuerta, que es el control que pide el
    criterio 1;
  - (e): el aprendiz mínimo con la tabla de pares, como techo descriptivo, en las primeras 33
    semillas.
- **No inferioridad con margen.** «No peor» deja de ser ausencia de evidencia: el IC 95 % debe
  excluir una pérdida mayor que el margen.
  - Vida: g2 vive al menos el 90 % de lo que vive b, es decir, IC de g2 − 0.9 b > 0.
  - Anticipación: la pérdida es menor que 0.03 de acierto.
  - Balance de energía: el margen es 10⁻⁵ por paso, el 1 % del costo basal.
- **Semillas.** Son 272 semillas nuevas, de la 66 a la 337, sin uso previo. La cantidad sale de la
  potencia preinscrita (`potencia_n4`). Con los desvíos de las diferencias pareadas de necesidad 3,
  la no inferioridad de la vida necesita 272 semillas para potencia 0.80 si g2 = b. Si la verdad
  fuera la estimación puntual de necesidad 3 (88 % de la vida de b), esa potencia sería 0.006.
- **Instrumento del criterio 4.** En ventanas de 1 000 pasos se miden los spikes esperados de
  percibir por paso y la fracción de ocultas saturadas o apagadas (media de la ventana > 0.95 o
  < 0.01).
  - Una vida es estable si, en todas sus ventanas, la actividad queda entre 0.5 y 2 veces la de la
    primera ventana y las saturadas no pasan de 0.25.
  - El criterio se cumple con el 95 % de las vidas estables.
  - El umbral de saturación se fijó después de ver los pilotos 100 a 104, donde las saturadas de
    g2 llegaban a 0.19. Queda declarado en los criterios.

| Condición | Vida media (pasos) | Llegan al horizonte | Anticipación (vida / último tercio) | Energía de aprender por paso | Balance por paso | Vidas estables | Saturadas en la última ventana (media) |
|---|---|---|---|---|---|---|---|
| (g2) por defecto | 17 326 | 44 de 272 | 0.633 / 0.566 | 3.3 × 10⁻⁴ | −0.82 × 10⁻⁴ | 270 de 272 | 0.076 |
| (b) siempre | 17 312 | 38 de 272 | 0.654 / 0.567 | 4.9 × 10⁻⁴ | −0.85 × 10⁻⁴ | 267 de 272 | 0.077 |
| (c) sin plasticidad | 4 749 | 0 de 272 | 0.253 / 0.254 | 0 | −8.4 × 10⁻⁴ | 272 de 272 | 0.007 |
| (d_g2) reservorio con g2 | 11 882 | 5 de 272 | 0.508 / 0.504 | 2.4 × 10⁻⁴ | −1.9 × 10⁻⁴ | 272 de 272 | 0.006 |
| (e) techo, 33 semillas | 30 000 | 33 de 33 | 0.983 / 0.983 | 0.6 × 10⁻⁴ | +0.2 × 10⁻⁴ | — | — |

- **Criterio 1, se cumple.** Diferencias de vida, con IC 95 % y semillas a favor de cada lado:
  - g2 − c: +12 577 [11 558, 13 596], 266 a 6;
  - g2 − d_g2: +5 444 [4 236, 6 652], 184 a 86.
  
  McNemar no favorece al control en ningún caso.
- **Criterio 2, se cumple.** Diferencias de balance por paso:
  - g2 − c: +7.6 × 10⁻⁴ [7.3, 7.9] × 10⁻⁴;
  - g2 − d_g2: +1.1 × 10⁻⁴ [0.9, 1.2] × 10⁻⁴.
- **Criterio 3, no se cumple.**
  - Energía de aprender: g2 − b −1.6 × 10⁻⁴ [−1.7, −1.6] × 10⁻⁴, un 33 % menos.
  - Vida: no es inferior. g2 − 0.9 b da +1 745 [499, 2 990]. La diferencia directa g2 − b es +13
    [−1 292, 1 319], el empate.
  - Anticipación: g2 − b −0.020 [−0.036, −0.005]. El límite inferior pasa el margen de 0.03 y el
    intervalo entero queda debajo de 0: g2 anticipa peor que b.
- **Criterio 4, se cumple.** Son estables 270 de 272 vidas (99.3 %). La actividad queda entre 0.83
  y 1.88 veces la de la primera ventana. Las 2 vidas inestables superan el umbral de saturación,
  con un máximo de 0.30. Aprender en las ocultas satura unidades con el tiempo: la última ventana
  tiene 0.076 en g2 y 0.077 en b, contra 0.006–0.007 en (c) y (d_g2).
- **Veredicto, con la regla fijada.** La etapa 4 no queda cumplida: falla la anticipación del
  criterio 3.
- **Causa, medida después del veredicto.** En el último tercio de la vida, g2 y b anticipan igual:
  −0.001 [−0.025, 0.023]. La pérdida está en los dos primeros tercios, y por lo tanto en la
  velocidad de aprendizaje. La compuerta abre en el 67 % de los pasos, también mientras el cerebro
  todavía aprende el mundo. Con eso, g2 llega más tarde a la misma anticipación.
- **Consecuencia para la compuerta por defecto.** La regla de necesidad 3 pedía que la
  anticipación no fuera peor que la de aprender siempre. Con 272 semillas, g2 no la cumple. Según
  el principio de prioridad, aprender siempre aprende mejor con la misma vida, y vuelve a ser el
  default de `CerebroTasas`.

#### 6.2.8 Necesidad 5: compuerta g3, la necesidad de información manda

Es necesidad 4 con otra compuerta, medida contra aprender siempre, que es el default. Criterios en
`results/mundo/criterios_necesidad_5.json`, fijados antes de medir. Se aplican los mismos 4
criterios y márgenes; el control del criterio 1 es el reservorio con g3 (d_g3).

- **Forma de g3** (`compuerta="alostatica_informacion"`). N = max(N_E, N_inf), donde N_E es la
  necesidad de energía alostática de g1.
  - **Necesidad de información.** N_inf vale 1 en modo «aprender» y min(1, κ ε) en modo
    «consolidado». Usa dos medias móviles del error de anticipación: ε, la rápida (100 pasos), y
    ε_l, la lenta (1 000 pasos).
  - **Paso a «consolidado».** Cuando el error es bajo y estable: ε < θ y |ε − ε_l| < δ.
  - **Vuelta a «aprender».** Cuando el error es alto (ε > θ + δ) o mayor que el esperado
    (ε − ε_l > δ).
  - **Nacimiento.** El agente nace en «aprender».
- **Base biológica de g3:**
  - **Novedad.** Las neuronas dopaminérgicas responden a lo nuevo y la respuesta se habitúa con la
    repetición ([Ljungberg, Apicella y Schultz 1992](https://pubmed.ncbi.nlm.nih.gov/1552316/)).
    Por eso el agente nace en «aprender».
  - **Incertidumbre esperada.** La acetilcolina señala la incertidumbre esperada: la falta de
    confiabilidad conocida de las predicciones en un contexto. La noradrenalina señala la
    incertidumbre inesperada, los cambios del mundo
    ([Yu y Dayan 2005](https://doi.org/10.1016/j.neuron.2005.04.026)). En g3, ε_l es el error
    esperado.
  - **Interrupción.** El modo fásico de la noradrenalina funciona como una interrupción que reinicia
    la inferencia ([Dayan y Yu 2006](https://doi.org/10.1080/09548980601004024)). En g3, la
    sorpresa reabre «aprender».
  - **Volatilidad.** La tasa de aprendizaje humana sigue a la volatilidad estimada del ambiente
    ([Behrens et al. 2007](https://doi.org/10.1038/nn1954)).
- **Calibración** en las semillas piloto 100 a 119, con b en las mismas semillas.
  - Fijos: δ 0.05, que es la mediana de |ε − ε_l| en vidas piloto de b; τ_lento 1 000; κ 0.5.
  - Grilla de θ: 0.5, 0.6 y 0.7.
  - Regla: entre los valores que no anticipan más de 0.015 debajo de b y viven al menos el 95 %,
    el de menor energía de aprender.
  - Resultado: los tres cumplen y se eligió θ = 0.7, el extremo de la grilla. Su anticipación
    piloto fue 0.660, contra 0.663 de b.
- **Semillas.** Son 272 semillas nuevas, de la 338 a la 609. Es la misma potencia que en necesidad
  4. El techo (e) se midió en las primeras 33.

| Condición | Vida media (pasos) | Llegan al horizonte | Anticipación (vida) | Anticipación por tercio de vida | Energía de aprender por paso | Balance por paso | Compuerta abierta | Vidas estables |
|---|---|---|---|---|---|---|---|---|
| (g3) | 17 200 | 39 de 272 | 0.631 | 0.628 / 0.694 / 0.577 | 3.1 × 10⁻⁴ | −0.82 × 10⁻⁴ | 0.64 | 270 de 272 |
| (b) siempre, default | 17 352 | 42 de 272 | 0.660 | 0.694 / 0.709 / 0.577 | 4.9 × 10⁻⁴ | −0.78 × 10⁻⁴ | 1 | 270 de 272 |
| (c) sin plasticidad | 4 733 | 0 de 272 | 0.256 | — | 0 | −8.3 × 10⁻⁴ | — | 272 de 272 |
| (d_g3) reservorio con g3 | 11 372 | 13 de 272 | 0.509 | 0.469 / 0.561 / 0.509 | 2.3 × 10⁻⁴ | −1.8 × 10⁻⁴ | 0.69 | 272 de 272 |
| (e) techo, 33 semillas | 30 000 | 33 de 33 | 0.982 | — | 0.5 × 10⁻⁴ | +0.2 × 10⁻⁴ | — | — |

- **Criterio 1, se cumple.** Diferencias de vida:
  - g3 − c: +12 467 [11 491, 13 444], 269 a 3;
  - g3 − d_g3: +5 828 [4 668, 6 987], 195 a 73.
- **Criterio 2, se cumple.** Diferencias de balance por paso:
  - g3 − c: +7.4 × 10⁻⁴ [7.2, 7.7] × 10⁻⁴;
  - g3 − d_g3: +1.0 × 10⁻⁴ [0.8, 1.2] × 10⁻⁴.
- **Criterio 3, no se cumple.**
  - Energía de aprender: −1.75 × 10⁻⁴ [−1.79, −1.71] × 10⁻⁴, un 36 % menos.
  - Vida: no es inferior. g3 − 0.9 b da +1 583 [333, 2 834]; g3 − b da −152 [−1 463, 1 159].
  - Anticipación: g3 − b −0.029 [−0.045, −0.014]. Pasa el margen de 0.03.
- **Criterio 4, se cumple.** Son estables 270 de 272 vidas. En la última ventana, la fracción de
  ocultas saturadas es 0.075 en g3 y 0.079 en b.
- **Veredicto, con la regla fijada.** La etapa 4 no queda cumplida y b sigue por defecto.
- **Anticipación por tercio de vida, g3 − b:**
  - primer tercio: −0.066 [−0.082, −0.050];
  - segundo: −0.014 [−0.040, 0.012];
  - tercero: 0.000 [−0.022, 0.023].
  
  Como en necesidad 4, toda la pérdida está al principio de la vida.
- **Causa propuesta.**
  - **θ 0.7 casi no deja el modo «aprender».** El error inicial es 0.75 (azar con 4 símbolos), y θ
    0.7 queda apenas debajo. g3 pasa en «aprender» el 19 % de los pasos, y en el primer tercio la
    compuerta se comporta como g2.
  - **La calibración no podía verlo.** Con 20 semillas piloto, el error estándar de la diferencia
    de anticipación (~0.03) es del tamaño del margen. Por eso los tres valores de θ cumplieron, y
    la regla eligió el más barato.
  - **Lo que muestran necesidad 4 y 5 juntas.** Cualquier compuerta que cierre durante la crianza
    y el principio de la vida cuesta anticipación. Cerrar después no cuesta nada medible.

#### 6.2.9 Necesidad 6: período crítico y salida de la etapa 4

Es necesidad 5 con un período crítico: la plasticidad queda abierta del todo durante la crianza y
después actúa g3 sin cambios. Se mide contra aprender siempre, el default, con los mismos 4
criterios y márgenes. Criterios en `results/mundo/criterios_necesidad_6.json`, fijados antes de
medir.

- **Duración, fijada a priori sin calibrar.** Es igual a la crianza: 4 000 pasos, hasta el destete.
  - Base biológica: los períodos críticos de la corteza ocurren en la vida postnatal temprana y
    duran en proporción a la vida esperada de la especie
    ([Hensch 2005](https://doi.org/10.1038/nrn1787)).
  - En el mundo, la crianza es la dependencia: el progenitor sostiene a la cría y aprender no
    compite con sobrevivir.
  - Se probó una sola variante, para no tener que corregir por comparaciones múltiples.
- **Implementación.** `CerebroTasas(periodo_critico=P)`: N = 1 en los primeros P pasos de la vida;
  después la compuerta actúa sin cambios. g3 sigue su estado desde el nacimiento.
- **Semillas.** Son 272 semillas nuevas, de la 610 a la 881. El techo (e) se midió en las primeras
  33.
- **Compuerta de decisión preinscrita.** Si fallaba el criterio 3, no se probaba otra compuerta.

| Condición | Vida media (pasos) | Llegan al horizonte | Anticipación (vida) | Anticipación por tercio de vida | Energía de aprender por paso | Balance por paso | Compuerta abierta | Vidas estables |
|---|---|---|---|---|---|---|---|---|
| (pc) período crítico y g3 | 17 114 | 32 de 272 | 0.646 | 0.671 / 0.703 / 0.561 | 3.8 × 10⁻⁴ | −0.93 × 10⁻⁴ | 0.77 | 270 de 272 |
| (b) siempre | 16 819 | 41 de 272 | 0.644 | 0.671 / 0.704 / 0.557 | 4.9 × 10⁻⁴ | −0.96 × 10⁻⁴ | 1 | 267 de 272 |
| (c) sin plasticidad | 4 733 | 0 de 272 | 0.255 | — | 0 | −8.4 × 10⁻⁴ | — | 272 de 272 |
| (d_pc) reservorio con período crítico y g3 | 11 560 | 9 de 272 | 0.518 | 0.483 / 0.575 / 0.509 | 2.8 × 10⁻⁴ | −2.0 × 10⁻⁴ | 0.83 | 272 de 272 |
| (e) techo, 33 semillas | 30 000 | 33 de 33 | 0.980 | — | 0.5 × 10⁻⁴ | +0.2 × 10⁻⁴ | — | — |

- **Criterio 1, se cumple.** Diferencias de vida:
  - pc − c: +12 381 [11 380, 13 382], 266 a 6;
  - pc − d_pc: +5 553 [4 333, 6 774], 190 a 82.
- **Criterio 2, se cumple.** Diferencias de balance por paso:
  - pc − c: +7.5 × 10⁻⁴ [7.2, 7.8] × 10⁻⁴;
  - pc − d_pc: +1.1 × 10⁻⁴ [0.9, 1.3] × 10⁻⁴.
- **Criterio 3, se cumple.**
  - Energía de aprender: −1.13 × 10⁻⁴ [−1.18, −1.08] × 10⁻⁴, un 23 % menos.
  - Vida: no es inferior. pc − 0.9 b da +1 976 [856, 3 096]; pc − b da +294 [−881, 1 470].
  - Anticipación: no es inferior. pc − b da +0.003 [−0.009, 0.014]; el límite inferior queda dentro
    del margen de 0.03.
- **Criterio 4, se cumple.** Son estables 270 de 272 vidas. La actividad queda entre 0.87 y 1.92
  veces la de la primera ventana. En la última ventana, las saturadas son 0.081, contra 0.088 en b.
- **Anticipación por tercio de vida, pc − b:**
  - primer tercio: −0.000 [−0.010, 0.010];
  - segundo: −0.000 [−0.023, 0.022];
  - tercero: +0.004 [−0.017, 0.025].
  
  En g3 sin período crítico, el primer tercio daba −0.066.
- **Veredicto, con la regla fijada.** Se cumplen los 4 criterios y la etapa 4 queda cumplida.
- **Consecuencia en el código.** La compuerta por defecto de `CerebroTasas` y de `Agente` es g3 con
  período crítico de 4 000 pasos.
  - Parámetros: θ 0.7, δ 0.05, τ_lento 1 000, τ 1 000 y κ 0.5.
  - Las condiciones de necesidad 1 a 5 se siguen reproduciendo sin período crítico.
- **Lectura.** Cuando el agente es cría, aprende todo lo que puede. Después, aprender depende de la
  necesidad de energía o de información. El ahorro es menor que el de g2 o g3 sin período crítico
  (23 % contra 33–36 %), porque la crianza se aprende entera. Es el ahorro que no cuesta
  anticipación.

**Velocidad de reaprendizaje** (descriptiva, sin criterio; medida definida en los criterios de
necesidad 6 antes de medir; `experiments/exp_necesidad.py`, `reaprendizaje` y
`resumen_reaprendizaje`; resultados en `results/mundo/necesidad_6/n6_reaprendizaje.json`).

- **Medida.** Para cada cambio de reglas del mundo, en el que cambian a la vez las tablas de todas
  las fuentes que pagan:
  - acierto previo: el de las últimas 200 predicciones sobre fuentes reales antes del cambio;
  - caída: el acierto de las primeras 200 predicciones después;
  - pasos de reaprendizaje: los que pasan hasta que la media de las últimas 200 predicciones
    posteriores vuelve al 90 % del acierto previo.
- **Censura.** Una medición queda censurada si antes llega el próximo cambio, la muerte o el
  horizonte. El resumen usa la mediana de Kaplan-Meier.
- **Piso.** La ventana de 200 predicciones pone un piso de unos 250 pasos a la medida.

| Condición, semillas 610 a 642 | Cambios medidos | Se recuperan antes del cambio siguiente | Mediana de Kaplan-Meier (pasos) | Mediana entre los recuperados (cuartiles) | Acierto previo → caída |
|---|---|---|---|---|---|
| (b) siempre, el default al preinscribir | 106 | 47 (44 %) | 2 503 | 980 (307–1 908) | 0.69 → 0.33 |
| (pc) período crítico y g3, el default actual | 99 | 42 (42 %) | 2 898 | 928 (375–1 921) | 0.68 → 0.33 |
| (e) aprendiz mínimo con tabla de pares | 193 | 189 (98 %) | 321 | 321 (296–346) | 0.99 → 0.59 |

- **Lectura.** Un cambio de reglas deja al cerebro casi en el azar (0.33, con 4 símbolos). Volver
  al 90 % de su acierto previo le lleva unas 8 veces más que a la tabla. En más de la mitad de los
  cambios no llega antes del siguiente: el mundo cambia cada 5 000 pasos de media.
- **Distancia con el techo.** Esa lentitud es parte de la distancia con el techo (0.65 contra
  0.98). La otra parte es la capacidad: aun en los períodos estables, el acierto previo es 0.69.
  Separar las dos queda en [Lo que sigue](01-resumen-y-plan.md#lo-que-sigue).

### 6.3 Sueño

**Por qué falló el sueño de la línea de base en f5** (`results/consolidacion_f5.json`):

- hacía el mismo repaso supervisado que en vigilia, solo movido en el tiempo;
- la renormalización uniforme de una lectura lineal no podía tener efecto, por construcción;
- liberó episodios con un margen medido una sola vez.

**Diseño probado**, a partir de la [evidencia](03-fundamentos-biologicos.md#37-sueño-y-reorganización):

- **Presión por región.** Suma potenciación neta, episodios sin consolidar ponderados por
  sorpresa, gasto de energía y exceso de tasa. Se disipa solo con trabajo hecho.
- **Pausas locales en vigilia.** Cada área tiene dos mitades que nunca se apagan juntas.
- **Ciclos completos** cuando el mundo lo permite.
- **Fases:**
  - tipo N2: repaso por región;
  - tipo N3: escalado selectivo en lazo cerrado y repaso comprimido priorizado por debilidad;
  - tipo REM: generación y recombinación, desaprendizaje desde ruido y olvido lento de lo ya
    consolidado.
- **Al despertar:** evocación espaciada. Un episodio se libera del índice solo tras dos
  evocaciones exitosas separadas por un sueño.

**Protocolo** (`agent/sueno`), sobre el escenario CD de la línea de base: A despierto, B bloque con
la evaluación a distancia fija del sueño, C con escalado selectivo, D con liberación por evocación
espaciada, E con desaprendizaje desde ruido. Más una tarea de regla oculta tipo Wagner. Fracaso
fijado antes de medir: `slow_old` no supera a A + 0.05 con `all` ≥ A y p99 ≤ 2× A; o C, D y E no
suman sobre B; o el insight no difiere del control despierto. Si falla, el sueño de la línea de
base se borra. Criterios en `experiments/sueno_criterios.json`; validación, pares por semilla,
`slow_old` promediado en 4 puntos del último ciclo (`results/sueno/informe.json`).

**Resultado: falló y el sueño se borró de `Cortex`.**

- **Artefacto de f5.** El +0.09 no se reproduce en main. En CD, A despierto da 0.838; el bloque
  B a distancia fija del sueño, 0.826; el bloque como en f5, 0.849. Justo después de dormir el
  lento baja: 0.843 antes, 0.813 después.
- **Piezas en CD**, con presupuesto completo: escalado selectivo en lazo cerrado, C, 0.840; más
  repaso priorizado, evocación y liberación, D, 0.838; más REM, E, 0.830. Ninguna llega a A + 0.05,
  y D y E no suman sobre la anterior.
- **Escenarios con margen.**
  - CD con repaso reducido y eficiencia no discriminan: con menos repaso, A retiene igual o
    mejor lo viejo, 0.867 con 1/4, por encima del conjunto.
  - chainF con 1/16 del repaso, conjunto 0.754 y A 0.608: ninguna pieza cierra el 30 % de la
    brecha en las 3 semillas. C da +0.114 en promedio, [−0.027, +0.257, +0.112], pero el placebo
    E − D, que solo cambia la secuencia aleatoria porque el REM no encontró ni un espurio, da
    +0.05 a +0.135 en las 3. El ruido del escenario es de ±0.13. Como descripción, sin cambiar el
    criterio, se agregaron 5 semillas de A, B y C. Con 8 semillas, C le gana a A en el lento por
    +0.078, 6 de 8 semillas, y a B por +0.053, 6 de 8, pero la red completa solo mejora +0.015 en
    lo viejo y pierde 0.007 en `all`. Es la única pieza con un indicio, y hay que volver a medirla
    en la red nueva.
  - Cambio de etiqueta y renombre: A ya está en el techo, 0.93 a los 200 pasos, sin daño a los
    vecinos, y ninguna pieza lo mejora.
  - Regla oculta tipo Wagner, con la clave calibrada sin sueño: 0 de 20 semillas adoptan el
    atajo, despiertas o con cualquier sueño. La clave se aprende de una vez con la regla delta,
    intensidad 0.2: 0.70; 0.3: 1.00, o no se aprende, 0.1: 0.05; no hay franja implícita.
  - El desaprendizaje de Hopfield no tiene sobre qué actuar: la relajación desde ruido cayó
    siempre en un episodio verdadero, 0 espurios en 1344 sueños.
- **Causa.** La línea de base esquiva el olvido con ingeniería: el error asimétrico `ace` y el
  almacén parejo por clase. Así no hay sesgo hacia lo reciente: cada salida dispara entre 0.105 y
  0.136 contra 0.125. Lo que queda es la frontera pulóver/abrigo y remera/camisa, que es la misma
  del entrenamiento conjunto. El sueño biológico resuelve un problema que esta red tapó por otro
  camino.
- **Consecuencia para la red nueva.** Todo el sueño probado era repaso supervisado más escalado, y
  ninguna pieza aprende por correlación. El insight necesita conocimiento implícito previo, que es
  aprendizaje no supervisado de correlaciones; la regla delta no lo da, porque una clave redundante
  no deja error que corregir. En la red de dos compartimentos, el período fuera de línea tiene que
  incluir plasticidad hebbiana o por ráfagas sin etiqueta sobre lo repasado. Las piezas quedan en
  `bioelastic/sueno.py` como funciones independientes. El requisito está en `sueno.faltantes` y
  `sueno.aprende_por_correlacion`, con su test.

El sueño de la red en tasas, con repaso generativo y presión de sueño, está en
[6.13](#613-sueño-con-repaso-generativo-etapa-5-sexta-prueba).

### 6.4 Lenguaje de implementación: banco de C, C++ y Rust

Objetivo: elegir un lenguaje compilado por el mejor equilibrio entre energía y velocidad, contando
el camino a GPU (`agent/lenguaje`). La regla se fijó y se commiteó antes de escribir código
(`results/lenguaje/regla_decision.json`): si un lenguaje supera a los demás por más del 15 %, gana;
si no, decide un puntaje cualitativo fijado de antemano. Código del banco en `bench/lenguaje/`,
resultados en `results/lenguaje/`.

| Núcleo | C | C++ | Rust | Brecha con numpy |
|---|---|---|---|---|
| a, red de dos compartimentos por eventos | 637 µs | 712 µs | 617 µs | de 12.5× en tamaño chico a 1.3× a N=10⁵ |
| b, sinapsis dispersas con 3 factores | 3787 µs | 3903 µs | 4236 µs | de 9 a 11× |
| c, mundo digital | 42.7 µs | 42.2 µs | 53.3 µs | de 12 a 83× |

- Las implementaciones son bit a bit iguales entre lenguajes, con 271 tests.
- La VM no tiene contadores de energía, RAPL, ni de hardware, PMU, así que se usaron tiempo de CPU
  e instrucciones.
- En velocidad hay empate técnico: ninguno supera a los demás por más del 15 %. Decidió el puntaje
  fijado de antemano: Rust 4.0, C++ 3.5, C 3.1. Pesaron la seguridad de memoria, para una red que
  corre días sin parar, y la integración.
- **Hallazgo principal:** el cuello de botella no es el lenguaje sino la memoria y el orden de los
  datos. La versión optimizada gana hasta 2.3× sobre la idiomática en todos los lenguajes.
- **Matiz:** Rust estrictamente seguro queda 13–15 % detrás. La versión rápida usa `unsafe` acotado
  al reparto entre hilos. En el mundo, Rust es 25 % más lento por el control de límites.
- **Migración, en orden:**
  1. el núcleo de la neurona de dos compartimentos en Rust, expuesto con `extern "C"`, hecho, ver
     [4.3](04-arquitectura.md#43-núcleo-en-spikes-motor-rust-y-corte-de-comparabilidad);
  2. sinapsis, poda, crecimiento y sueño;
  3. columna, tálamo e hipocampo.

  El mundo, la orquestación y la evolución siguen en Python mientras no sean el cuello de botella.
- **GPU:** el azar es por contador y cada hilo es dueño de un rango de neuronas, así que el diseño
  ya es portable. Primero kernels CUDA C++ cargados desde Rust; después, Rust nativo cuando madure.
- **Pendiente:** el escalado a 2 hilos no se pudo medir con la máquina cargada.

### 6.5 Línea de base: percepción y razonamiento

Resultados de la primera generación, `Cortex` con el `Thinker` ([4.5](04-arquitectura.md#45-línea-de-base-cortex-y-thinker)).
La figura resume la versión v0.3.

![resultados v0.3](../../results/v03.png)

#### 6.5.1 Percepción

Tres semillas, una sola pasada online.

| Test 10k | 1 nivel | 2 niveles | 3 niveles | CNN con backprop, misma pasada |
|---|---|---|---|---|
| MNIST | 96.9 ± 0.1 % | 98.9 ± 0.1 % | **99.0 ± 0.1 %** | 98.5 %, la mejor de 2 |
| Fashion-MNIST | 82.4 ± 0.3 % | **89.5 ± 0.4 %** | 89.4 ± 0.4 % | 88.3 %, la mejor de 2 |

Robustez con perturbaciones que la red nunca vio. En Fashion-MNIST, 2 niveles contra las dos CNN,
de 1 y 2 capas convolucionales:

| Perturbación | BioElastic | CNN de 1 capa | CNN de 2 capas |
|---|---|---|---|
| Ruido | **84.9 %** | 52.6 % | 79.7 % |
| Oclusión | **84.0 %** | 77.4 % | 72.8 % |
| Desplazamiento de 3 px | 51.1 % | 46.9 % | **56.0 %** |

En MNIST, con 3 niveles y contra la mejor CNN, la red gana en ruido, 98.4 % contra 97.1 %, y en
oclusión, 84.9 % contra 81.1 %. El desplazamiento la deja pareja con las CNN.

#### 6.5.2 Razonamiento sobre símbolos

Thinker con símbolos perfectos, de 3 a 5 semillas.

| Prueba | Resultado | Azar |
|---|---|---|
| Ligadura de variables dentro del episodio | 100 % (red sin Thinker: 15.6 %) | 3.1 % |
| Cadenas de 3 y 4 saltos, nunca entrenadas | 100 % | 1.6 % |
| Composición f(f(x)) con x nunca vistos | 100 % (sin habla interna: 0 %) | 6.3 % |
| Composición de 5 a 8 saltos, con 16 distractores y 8 ruidos, vocabulario de 256 | 100 % | — |
| Suma decimal con acarreo aprendida desde cero (12 000 episodios), 8 dígitos exacta | 94.2 % (74.2–100 %) | ~0 % |

**Instrucciones con pocos ejemplos** (Lake y Baroni 2023), con las demostraciones del episodio
(`recordar@r` y pesos rápidos), 3 semillas y 300 episodios de meta-entrenamiento:

- en el episodio de las personas, tocado una vez, da 0.80 ± 0.08; las personas dan 0.807 y MLC
  muestreando 0.824, según el README de brendenlake/MLC @ 34837cc; el Thinker anterior daba 0.00;
- en validación, sobre episodios nuevos, da 0.587 ± 0.036;
- el patrón de errores no es humano: 0 de 6 errores son uno a uno, contra 24.4 % en las personas
  y 56.3 % en MLC; los errores son de largo y de «surround».

**Thinker como orquesta**, medido al encender las compuertas por consigna:

- En orden inverso, cada mecanismo solo da idéntico a la base: desaparecen los choques, como
  `prev_io` C1 0.23 y `back` C1 0.02.
- Batería del Thinker: reversión serial 4.0 errores, transitiva 5 0.50 y transitiva 7 0.961,
  sin la caída que daba el juicio sin compuerta.
- En lo serial (P1), la franja de `prev_io` se abre en las 3 semillas. Antes, en la producción
  libre, sin maestro, cada paso decía «sin respuesta previa», y la validación caía a 0.048 /
  0.114 / 0.054. Ahora la respuesta previa es una copia eferente con el veredicto propio, y da
  0.443 / 0.647 / 0.455. MLC queda igual: 0.600 / 0.607 / 0.560.
- La repetición sigue hasta que el control elige el camino con p ≥ 1 − ε, no apenas por argmax. Los
  episodios no se borran: se reevalúan cuando cambia el modelo, como en Mattar y Daw 2018. Además,
  una contradicción consistente reconsolida el conocimiento. Con todo encendido, mezclada, bloques
  e inverso dan 1.00 con las semillas 0-2. En inverso, las semillas 3-5 quedan en ≥ 0.90, salvo C4
  de la semilla 3, en 0.81; antes había casos en 0.00. La batería no cambia.
- Con el mantenimiento por dependencias, un error explicado por estrategia se vuelve a explicar
  cuando cambian sus premisas. Inverso, semillas 0-5: 1.00 en todo; antes, C4 de la semilla 3 daba
  0.81. Bloques y mezclada: 1.00. La batería es idéntica.
- `modulators` y `task_sets` se borraron del código por la regla «encendido o borrado».

#### 6.5.3 Aprendizaje continuo

Flujo no estacionario de 200 000 pasos, 3 semillas.

| Modelo | Exactitud final | Olvido |
|---|---|---|
| **BioElastic** | **89.9 ± 0.8 %** | 13.1 ± 1.3 % |
| MLP + replay | 85.7 ± 0.6 % | 22.1 ± 2.0 % |
| SLDA | 78.8 ± 1.7 % | 7.8 ± 1.2 % |
| kNN + buffer | 61.3 ± 1.9 % | 49.4 ± 0.9 % |

SLDA olvida menos pero aprende menos. Sin neurogénesis, la exactitud final cae a entre 31 % y 57 %
con el flujo a escala 0.1: la plasticidad depende de crear neuronas.

**Clases parecidas**, ronda continuo 2, 3 semillas. Se entrenan primero unas prendas, C, y después
otras, D. Con la huella episódica, el repaso dirigido a la clase que más compite y la separación al
reclutar, el resultado sobre todas las clases sube de 0.651 a **0.776**, a la par de ER-ACE con los
mismos bytes, 0.784. El pulóver, que antes se olvidaba por completo (~0.01), queda en 0.42.

**Split por clases, una pasada**, test, semillas 3–5; ER y ER-ACE corridos en este repositorio con
los mismos bytes:

| | c2 | c2 + `ace` | ER-ACE | ER |
|---|---|---|---|---|
| Split-MNIST, exactitud | 0.966 ± 0.001 | 0.970 ± 0.001 | 0.950 ± 0.002 | 0.954 ± 0.008 |
| Split-MNIST, olvido | 0.034 | 0.028 | 0.024 | 0.040 |
| Split-Fashion, exactitud | 0.809 ± 0.010 | 0.833 ± 0.003 | 0.843 ± 0.010 | 0.852 ± 0.006 |
| Split-Fashion, olvido | 0.187 | 0.152 | 0.092 | 0.137 |

Por qué perdía en Split-Fashion:

- **No es capacidad.** Con 1 000 a 8 000 neuronas da 0.805, 0.809, 0.805 y 0.799, contra 0.84 de
  ER-ACE en todas. Los desalojos caen 5 veces sin que se mueva la exactitud.
- **No es el aprendiz.** Con las mismas imágenes mezcladas llega a 0.883, por encima de ER-ACE,
  0.855. La secuencia le cuesta 7.4 puntos; a ER-ACE, 1.2.
- **Es la lectura lenta, que se inclina hacia lo reciente.** Los rasgos de V1 no derivan: la sonda
  da 0.852 al aprender y 0.847 al final. La lectura sobre esos rasgos cae de 0.967 a 0.717, y el
  82 % de sus errores va a clases más nuevas.

**El arreglo, `ace`.** Para lo que llega, la competencia de la lectura se resuelve solo entre las
clases presentes. Es la versión local de la entropía cruzada enmascarada de ER-ACE. Se eligió en
validación y se midió una sola vez en test.

**Almacén con cuota pareja por clase y reconsolidación por causa común.** Lo primero que se
aprende ya no queda con 4 veces menos episodios. Si una clase recibe con sostenimiento otro
nombre, sus episodios se reconsolidan al nombre nuevo. Test, semillas 3-5, frente a la
codificación anterior:

- chainF viejo 0.773 contra 0.517, ER-ACE 0.790;
- cambio de etiqueta 0.883 contra 0.747;
- renombre 0.627 contra 0.460;
- CD 0.826 contra 0.814;
- Split-MNIST y Split-Fashion idénticos, 0.972 y 0.846.

Abierto: el umbral del veredicto es fijo. Hay un falso positivo en CD y en la semilla 5 el
renombre da 0.07.

#### 6.5.4 Aprender a aprender

Thinker, 3 semillas.

**Regresión conocida.** Todo lo de esta sección se midió con la compuerta de la memoria de trabajo,
`gate`, y `prev_io` encendidos, un perfil que existió hasta 2580101. La red única, `Thinker()`,
no tiene compuerta: los dos objetos llegan juntos al foco, EMITIR solo responde con un ítem y la
única forma de elegir es DECIR sobre el par, que consolida a la segunda vez. En un problema nuevo
el ensayo 2 no puede acertar: Harlow con símbolos da **0.0** desde 2580101, según la bisección de
`results/poda/harlow_biseccion.json`. Encender la compuerta en la red única lo recupera, 0.70 /
0.64, pero rompe la transitiva de 7, de 0.978 a 0.436, así que la compuerta se borró en la poda.
La guarda `harlow` de la batería completa vigila la regresión. Aprender a aprender queda para la
red nueva por la vía biológica: dinámica recurrente entrenada por dopamina, Wang et al. 2018.

Problemas al estilo Harlow: en cada uno aparecen 2 objetos nunca vistos, uno premiado, 6 ensayos.
El Thinker no ve el resultado como percepción: solo recibe, como parte de su estado, cuál fue su
última respuesta y si fue premiada (`prev_io`). Después de entrenar, **se congelan los pesos** y se
mide en problemas nuevos.

| Problemas de entrenamiento | 10 | 25 | 50 | 200 |
|---|---|---|---|---|
| Acierto en el ensayo 2, pesos congelados | 0.52 ± 0.03 | 0.90 ± 0.07 | 1.00 ± 0.00 | 0.82 ± 0.13 |

Con los pesos fijos resuelve problemas nuevos en un ensayo: el aprendizaje rápido ocurre en el
estado, no en los pesos, como propone Wang et al. 2018 para la corteza prefrontal. Con 3 objetos
acierta 0.35, 0.66 y 0.82 en los ensayos 1 a 3, el óptimo de una memoria de un ensayo: 0.33, 0.67
y 0.83. Una reversión nunca vista se corrige en un ensayo: 0.83 en el ensayo siguiente. Control:
si las dos señales entran por separado y no conjugadas, queda en azar, 0.50.

Mapa relacional: con la acción RETROCEDER (`back`) la relación inversa pasa de 0 % a 100 %, con
pesos congelados, también con 8 elementos y cada relación vista una sola vez.

#### 6.5.5 Reglas que no se pisan, mapa del episodio y neuromoduladores

Thinker, 3 semillas. Pesos congelados y problemas nuevos, salvo aviso; configuración elegida en
validación y medida una vez con otras semillas. **Obsoleto en parte:** cuando se midió, cada
mecanismo era una opción apagada por defecto. Desde la orquesta, `back` y `cogmap` van encendidos
con franja por consigna, y `task_sets` y los neuromoduladores se borraron.

| Prueba | Sin el mecanismo | Con el mecanismo |
|---|---|---|
| Volver a una regla sin consigna después de 400 problemas de otra (`task_sets`, como en Collins & Frank 2013) | 0.08 ± 0.11 | 1.00 ± 0.00 |
| Batería C0–C6 mezclada, 12 medidas (`back`: los predecesores se ven solo al retroceder) | `back` anterior: peor medida 0.72 (orden de 8, distancia ≥ 4) | las 12 en 1.00 |
| Harlow sin ver el resultado, peor instantánea por semilla desde el problema 50 (neuromoduladores) | 0.75 ± 0.05, 4 instantáneas bajo 0.95 | 1.00 ± 0.00, ninguna |
| Cierre de un anillo con relaciones mezcladas con preguntas (`cogmap` + neuromoduladores) | 0.67 ± 0.47 | ~~1.00 ± 0.00~~ **obsoleto**: con la red única el cierre da 0.0 con y sin `cogmap` (poda, `results/poda/anillo_cogmap_B100_s0.json`); los neuromoduladores ya se borraron |
| Dos regímenes, estable y volátil: elige el premiado | valores a mano 0.773 ± 0.005; los 7 ajustados por perturbación 0.50 ± 0.36 | 0.828 ± 0.010 (oráculo por régimen: 0.831 ± 0.010) |

Qué explica cada mejora, según las ablaciones:
- En los dos regímenes, toda la mejora viene de la memoria bayesiana: con ella sola y el control
  con valores fijos da el mismo 0.828. Los neuromoduladores no suman ahí.
- En Harlow, la mejora viene del horizonte de un ensayo que fija la serotonina: sin él, 0.49 ± 0.41.
  La causa de las caídas era el error de predicción de fin de episodio.
- En el anillo, los neuromoduladores bajan la relación inversa de 1.00 a 0.82.
- Mientras aprende, en línea, bloques 750–799, el cierre queda en 0.55 ± 0.02 en el anillo y en
  0.76 ± 0.03 en la línea con final.

#### 6.5.6 Percepción y razonamiento juntos

| Prueba | Resultado |
|---|---|
| Percepción entrenada aparte, Thinker aprende a sumar sobre lo percibido (3 dígitos) | 71.9 % exacta (76.1 % con crédito simbólico); con símbolos perfectos, 97.4 % |
| L0: identidad aprendida solo con el crédito del Thinker | pureza de la percepción 88–90 % |
| **L3: suma completa aprendida desde cero, todo junto** | **1.5 % exacta (0–4 %), 24 % por columna (azar: 10 %)** |
| **Suma con imágenes, regla conocida (MNIST-addition): crédito conjunto entre lo que ve y la suma; 27 500 pares, una pasada, test, 3 semillas** | **97.4 ± 0.1 % de sumas, 98.7 ± 0.1 % por dígito** (con la red por defecto de posterior4; antes, 97.6 ± 0.2 y 98.8). Error del dígito: AUROC 0.984, ECE 0.002. Publicado, con 30 000 pares y backprop: DeepProbLog 97.2 ± 0.5, A-NeSI 97.66, DeepStochLog 97.9 (citado en la tabla 1 de A-NeSI). Queda por encima de DeepProbLog, apenas por debajo de A-NeSI y por debajo de DeepStochLog |
| **MNIST-addition con N cifras por sumando (regla conocida, una pasada, validación)** | N = 2: **suma 95.0 % (94.6 / 94.6 / 95.9; semilla nueva 3: 95.8), dígito 98.8 %**. Antes de `credit_target` y la compuerta de evidencia: 9–12 % de sumas y ~55 % por dígito |
| **MNIST-addition con N cifras, test, 3 semillas, una pasada (55 000 / 2N ejemplos)** | N = 2: **92.9 ± 1.7 %** (91.6 / 92.3 / 94.9), dígito 98.2 % (antes 10.6 %). N = 4: 88.2 / 89.3 / **0.3** %: la semilla 2 no sale de la meseta en la pasada (dígito 0.43). N = 15: **0 %** en las tres, dígito 0.46–0.62: con 1 833 ejemplos no sale de la meseta. Publicado (A-NeSI, tabla 1, 100 épocas con backprop): 95.96 ± 0.38, 92.56 ± 0.79 y 75.90 ± 2.21; DeepStochLog 96.4 y 92.7. No es equivalente: una pasada contra 100 épocas |
| Atajo de razonamiento con 3 000 pares (8 semillas, test) | sin la compuerta de fiabilidad caen 4 de 8 (dígito ≈ 0.01); con ella, 0 de 8: suma 93.8 ± 0.6 %, dígito 96.8 ± 0.3 %. DeepProbLog con 3 000 pares, otro protocolo: 92.2 ± 1.6 |
| L3 por etapas: categorías sin etiquetas y después ligadura, regla desconocida (validación, 1 semilla) | las categorías llegan a una pureza de 0.79 (hace falta ≥ 0.965); después de ligar, símbolos 0.33 y 0.2 % exacta |
| **L3 con 10 imágenes nombradas por dígito y la regla desconocida** (test, 3 semillas, 8 000 episodios) | **75.7 ± 20.9 % exacta** (87.6, 88.0 y 51.6 %); pureza de los símbolos 0.950; con 4 000 episodios, 67.6 ± 20.0 %. Con 0, 1, 3 y 5 nombradas no llega (validación: 0.2, 0.0, 6.4 y 0.4 %). En la semilla floja, la regla aprendida da 73.8 % aun con los dígitos correctos |
| El Thinker sabe cuándo se equivoca al razonar (3 semillas) | AUROC de sus errores de cálculo 0.923 con percepción perfecta y 0.831 con percepción de 80 %; de los símbolos mal percibidos que recibe, solo 0.627. ECE calibrada 0.04 |

**Repaso al observar y almacén sin pseudoetiquetas duras.**

- Con `Cortex.observe`, en L3 con anclas, después 2000 observadas y después crédito: 0.781 en
  validación con 3 semillas; el control sin repaso da 0.154.
- Con `store_inferred=False`: el crédito del razonamiento escribía en el almacén justo donde
  contradecía a la percepción, y el repaso lo reciclaba; es el sesgo de confirmación de Arazo et
  al. 2020. L3, regla desconocida, k = 3 anclas, flujo por defecto: validación, 0.841 de exacta
  n = 3 con 3 semillas, antes 0.458; test, tocado una vez, 0.887, con 0.862, 0.898 y 0.902.

#### 6.5.7 Saber cuándo se equivoca

`Cortex` con `metacog`, flujo continuo, 3 semillas.

| Medida | Escala 0.05 | Escala 0.1 |
|---|---|---|
| AUROC del propio error, confianza calibrada | 0.855 ± 0.003 | 0.885 ± 0.001 |
| ECE calibrada | 0.014 ± 0.001 | 0.012 ± 0.001 |
| Apuesta por confianza (Kepecs 2008): AUROC acierto contra error | 0.845 ± 0.017 | 0.870 ± 0.018 |
| Pendiente de la apuesta contra la facilidad: aciertos / errores | +0.26 / −0.17 | +0.23 / −0.11 |
| Entre los errores, nuevo contra conocido: señal NE | 0.851 ± 0.018 | 0.890 ± 0.020 |

- **Firma de Kepecs:** reproduce la que se midió en ratas. En los aciertos, la apuesta sube con la
  facilidad; en los errores, baja.
- **Error contra novedad:** la confianza no distingue un error en algo conocido de uno ante algo
  nuevo, 0.52. La señal NE sí los distingue.
- **Hipercorrección:** no tiene efecto propio. Lo que acelera la corrección, de 102.5 a 82.7 pasos,
  es aplicar más plasticidad en los errores. El control con la misma ganancia, sin ponderar por
  confianza, da lo mismo, 82.0.

#### 6.5.8 Mecanismos del aprendizaje humano probados

Cada mecanismo se implementó como opción del código, con tests, ≥3 semillas y ablación, y al final
se probaron todos juntos.

| Cómo aprende un humano | Fuente | Resultado |
|---|---|---|
| Predicción de arriba hacia abajo; sube el error residual; plasticidad por error en cada nivel | Rao & Ballard 1999 | **medido**: subir el residuo empeora (Fashion −4.4 puntos); modular la plasticidad con el error no gana al control barajado. El error de predicción sí detecta lo nuevo (AUROC 0.81 en V2) |
| Detección del propio error por conflicto entre respuestas | Yeung, Botvinick & Cohen 2004 | **medido**: el conflicto predice el error (AUROC 0.874) |
| Los errores cometidos con mucha confianza se corrigen más | Butterfield & Metcalfe 2001, 2006 | **medido**: sin efecto propio |
| Incertidumbre esperada (ACh) e inesperada (NE) modulan inferencia y plasticidad | Yu & Dayan 2005 | **medido**: NE separa error de novedad (0.89) |
| Aprender pares palabra-objeto acumulando evidencia de escenas ambiguas | Smith & Yu 2008 | **medido**: con la regla conocida liga (97.4 %); sin ancla no |
| Etapas: "uno", "dos", "tres" y después el principio cardinal | Carey; Le Corre; Elman 1993 contra Rohde & Plaut 1999 | **medido**: contar primero los números chicos rinde peor que el orden aleatorio (pureza 0.30 contra 0.43) |
| Dos sistemas: memoria rápida y conocimiento lento intercalado | Kumaran, Hassabis & McClelland 2016 | **medido**: con el sistema lento aprendiendo de su propio error, 0.791 contra 0.784 de ER-ACE en clases parecidas; las compuertas de recuerdo empeoran |
| Lo que encaja en un esquema se consolida en un ensayo | Tse et al. 2007 | **medido**: asimila rápido solo con un esquema que encaja (0.81 contra 0.68 con uno inconsistente); los ítems en conflicto dañan lo viejo (−0.21) |
| Un recuerdo consolidado solo se modifica si hay error de predicción | Sevenster, Beckers & Kindt 2013–2014 (y la replicación fallida de 2022) | **medido**: actualiza rápido sin romper vecinos, pero queda debajo de la consolidación fija (0.764 contra 0.775) |
| Recordar enseña más que releer; el espaciado retiene mejor | Roediger & Karpicke 2006 | **medido**: sin ganancia contra el repaso pasivo con el mismo presupuesto |
| Sueño: repaso activo y renormalización sináptica global | Klinzing, Niethard & Born 2019 | **medido y borrado**: en microfases bajaba la latencia máxima de 2 107 a 74 ms, sin mejorar la exactitud. En `agent/sueno` ninguna pieza (escalado selectivo, repaso priorizado, evocación, REM) cumplió su criterio |
| Inferir la causa de un cambio antes de actualizar (cambió el nombre, o es algo nuevo) | Gershman et al. 2017 | **medido**: las causas latentes llevan el cambio de etiqueta de 0.118 a 0.528 y el renombre de 0.395 a 0.865, a costa de 0.04 en clases viejas parecidas |
| Lo reactivado con error se vuelve a guardar; si es la misma causa con otro nombre, se reescribe | Nader, Schafe & LeDoux 2000; Gershman et al. 2017; Korycki & Krawczyk 2021 (RSB); Schilling 1986 | **por defecto** (almacén balanceado por clase, CBRS de Chrysakis & Moens 2020, + reconsolidación por causa común con un test de dos muestras de vecinos): validación, final, cambio de etiqueta 0.900 y renombre 0.923, contra 0.738 y 0.327 con escritura solo ante error; lo viejo de chainF 0.733 contra 0.440; Split-Fashion igual (0.849). A los 200 pasos del cambio todavía no reacciona: necesita 150 episodios por lado |
| La dopamina entrena a la prefrontal para que sea un aprendiz rápido propio | Wang et al. 2018 | **medido**, ver [6.5.4](#654-aprender-a-aprender) |
| Mapas cognitivos: estructura relacional reutilizable | Behrens et al. 2018 | **medido**, ver [6.5.4](#654-aprender-a-aprender) |
| Las reglas se agrupan en conjuntos de tareas reutilizables; una causa latente decide cuál rige | Collins & Frank 2013 | **medido** como opción; con todo encendido falló y `task_sets` se borró |
| Los neuromoduladores fijan los meta-parámetros del aprendizaje | Doya 2002 | **medido** como opción; en los dos regímenes no suma; `modulators` se borró |

#### 6.5.9 Estado por escalón hacia el aprendizaje humano

Nadie tiene hoy un camino demostrado hasta la inteligencia humana con aprendizaje local y online:
es un problema abierto. Los escalones ordenan el trabajo de la línea de base por dependencias,
miden cada uno contra un benchmark externo y fijan de antemano qué resultado obliga a cambiar el
diseño.

| Escalón | Qué tiene que lograr | Medida externa | Estado |
|---|---|---|---|
| A. Saber cuándo se equivoca | confianza calibrada; separar error de novedad | apuesta por confianza (ratas, Kepecs 2008); ECE ≤ 0.05; AUROC ≥ 0.85 | cumplido en el flujo continuo de `Cortex`, que no es equivalente: AUROC 0.855, 0.886 y 0.909 en tres escalas; ECE 0.010; firma de Kepecs; NE separa error de novedad (0.89). Con el protocolo equivalente de Fleming da 0.748, dentro del rango humano (0.55–0.75), donde el umbral de 0.85 no aplica. En el Thinker: AUROC 0.83 de sus errores de cálculo, 0.63 de los símbolos mal percibidos que recibe |
| B. Símbolos anclados en lo que ve | crédito conjunto entre percepción y razonamiento | MNIST-addition (DeepProbLog: 97.2 % con 30 000 pares); después con la regla desconocida | regla conocida: 97.4 ± 0.1 % en test (3 semillas, una pasada), a la par de lo publicado. Regla desconocida: sin ancla no funciona; con 10 imágenes nombradas por dígito, 75.7 ± 20.9 % (2 de 3 semillas ≥ 80 %) |
| C. Abstracción por niveles | que cada nivel aporte; invariancia | CIFAR-10 contra Hebb local publicado (SoftHebb: 80.3 %, con otro protocolo); sonda por nivel; desplazamientos | criterio de abandono **no cumplido** en el régimen válido. Con todo el presupuesto de una pasada, el backprop sí gana con la segunda capa (Fashion +1.1, CIFAR-10 +4.5 puntos); el V2 de la red queda 2.7 puntos debajo de V1 en Fashion (1 semilla), y la ridge fuera de línea da lo mismo (−3.0). Ningún objetivo local probado le da información propia: ancho, decorrelación, residuo, traza, CLAPP, WTA blando. Siguiente prueba aprobada: un área recurrente de atención en lugar de V2/V3, sin resultado registrado. La línea de la profundidad sigue en la neurona de dos compartimentos, [6.1](#61-neurona-de-dos-compartimentos-etapas-1-a-3) |
| D. Memoria sin interferencia | actualizar o crear según la causa inferida | Split-MNIST y Split-Fashion incremental por clases; ER-ACE con los mismos bytes | Split-MNIST: 97.0 %, por encima de ER-ACE (95.0). Split-Fashion: 83.3 % con `ace`, 1 punto debajo de ER-ACE (84.3), y olvida más (0.152 contra 0.092). La causa es el sesgo de la lectura lenta, no la capacidad (curva plana de 1 000 a 8 000 neuronas) |
| E. Razonamiento composicional | generalizar a combinaciones nuevas | SCAN, bAbI; datos de personas de Lake y Baroni 2023 | medido, falla: SCAN 0 %, MLC 0 %, bAbI 52.8 % de error. Modo serial: aprende el léxico y a decir FIN; en una gramática de juguete propia generaliza a comandos nuevos (84.8 ± 2.6 %), en SCAN al 1 % todavía no (0–10 % en validación, 1 semilla). **Obsoleto en parte:** cuando se midió, `serial` era una opción apagada; hoy está encendido por defecto y MLC con demostraciones da 0.80 ± 0.08 en el episodio de las personas |
| F. Lenguaje | predecir y componer sobre secuencias | BabyLM (10 M de palabras, escala de un niño) a escala reducida | medido en 0.2, 0.6 y 1.8 MB: la red queda 1.7–1.9 bits/byte por encima de un n-grama con los mismos datos en las tres escalas. Ya en 0.2 MB, sin llegar al tope de neuronas (18 857 de 30 000), la brecha es 1.84, y de 0.6 a 1.8 MB no mejora (tope alcanzado). Con el tope triple la curva sigue bajando, 3.972, 3.652 y 3.453 bits por byte, y la brecha con KN queda en 1.568 en 1,8 MB: **el criterio F no se cumple** |
| G. Razonar con neuronas | memoria de trabajo y ligadura en neuronas de spikes, no en estructuras programadas | las pruebas de E, sin pérdida | sin empezar |
| H. Actuar y explorar | elegir qué mirar y qué preguntar; metas propias | pruebas de cognición animal (igual/distinto, inferencia transitiva, Harlow); BabyAI | las pruebas animales ya se miden en la batería, ver la [comparación](09-comparacion-externa.md#92-línea-de-base-batería-de-comparación); el mecanismo de actuar y explorar, sin empezar |

#### 6.5.10 Rendimiento, escala y costo

El índice invertido exacto de la capa dispersa es idéntico bit a bit a la pasada densa y da entre
1.2 y 3 veces más velocidad. Una imagen con 2 niveles tarda ~4 ms en un núcleo de Python/NumPy.

| | Cerebro humano | Transformer abierto de referencia | Esta red |
|---|---|---|---|
| Unidades | 86 mil millones de neuronas (16 mil millones en la corteza) | Llama 3.1 405B: 126 capas × 16 384 de ancho | 10 millones instanciadas: memoria medida, 3.2 GB de RSS (`results/scaling.csv`) |
| Conexiones | ~1.5 × 10¹⁴ sinapsis en la neocorteza | 4.05 × 10¹¹ parámetros | 3.2 × 10⁸ sinapsis instanciadas (medido) |
| Organización | 180 áreas por hemisferio, 6 láminas, ~10 niveles en la jerarquía visual | capas idénticas en serie | áreas apilables; probado hasta 3 sensoriales + asociación + Thinker |

Cada neurona guarda a lo sumo `fan_in` sinapsis y las columnas son independientes. El costo por
sinapsis es constante, 2.8–3.0 ns, de 100 mil a 10 millones de neuronas, con la máquina libre
(`python experiments/exp_scaling.py 10000000`). Con la máquina cargada por otros procesos
subió a 5.5–7.4 ns.

- **Medido:** la memoria y el RSS de la lámina entera, y el tiempo sobre una muestra de hasta
  2 000 columnas.
- **Extrapolado:** el tiempo del paso completo, como costo por columna × columnas.

![escala](../../results/scaling.png)

| Escala | Neuronas | Sinapsis | Memoria | Núcleo-segundos por paso |
|---|---|---|---|---|
| 10⁻⁴ | 1.6 M | 11.2 mil M | 89.6 GB | 31 |
| 10⁻² | 160 M | 1.12 × 10¹² | 8.96 TB | 3 120 |
| **1 (corteza humana)** | **16 mil M** | **1.12 × 10¹⁴** | **896 TB** | **312 000** |

Igualar la cantidad no iguala la capacidad. Lo que mide la profundidad útil de esta red son los
resultados de esta sección, no la tabla.

#### 6.5.11 Estabilización de la línea de base

**Medición inicial con la batería**, sobre e4d47b2, con 5 semillas:

- **Estable:** Fashion 0.885 ± 0.003, CD 0.836 ± 0.006, chainF 0.772 ± 0.021, la matriz del
  Thinker en 1.00, mini-SCAN 0.989 y texto 3.775 ± 0.016 bits por byte.
- **No estable:**
  - suma con 3000 pares: 0.930 / 0.946 / 0.449 / 0.351 / 0.474. Era una regresión: la versión del
    26 de noviembre daba entre 0.93 y 0.95;
  - L3 con 3 anclas: 0.79 / 0.58 / 0.80 / 0.79 / 0.40, resuelto abajo;
  - P1: 0.64 / 0.36 / 0.32 / 0.16 / 0.16;
  - MLC: la semilla 0 da 0.463;
  - transitiva 6: 0.33 / 0.33 / 0 / 0 / 0.67.
- **Hallazgo:** la configuración del Thinker no era la misma en todas las pruebas; se unificó.

**Suma con 3000 pares: regresión resuelta** (`agent/estabilidad2-suma`). La bisección con la
semilla 3, sobre los primeros padres desde 28f7876, encontró el commit dbeddd5 (posterior4).
Causa, con prueba causal sobre e4d47b2 y 5 semillas: `credit_target` con gamma < 1. En N=1,
mientras la compuerta global tiene gamma bajo, la creencia acumula q − p^g/Z, casi sin el término
que la frena, y el código se compromete en el atajo d±1. Sin `credit_target`, las 5 semillas dan
entre 0.954 y 0.963. Sin `evidence_min` siguen cayendo, a 0.30-0.90. El arreglo es
`SymbolReliability`, de posterior5 d847460: una fiabilidad por símbolo, calibrada con Dawid-Skene
en línea, en lugar de la compuerta global. Es la variante por defecto
(`exp_mnist_addition.DEFECTO`) y la usa la batería. En validación con N=4 sale de la meseta en los
ejemplos 500 / 500 / 750, antes entre 1 500 y 10 000. Resultados en la batería:

- suma 0.953 / 0.957 / 0.947 / 0.951 / 0.961 y dígito 0.973-0.980: la prueba pasa a estable;
- el resto de la batería, idéntico semilla por semilla.

Falta la guarda de N=2, que es la que arregló dbeddd5, y N=15; se miden en el modo completo.

**Thinker unificado** (`agent/estabilidad2`). Hay una sola configuración, la de `Thinker()`. La
usan todas las pruebas: la batería, la composición, la matriz, la batería animal, `exp_external` y
`exp_metalearning`. Se borraron `UNICA`, `SERIAL`, la base de `make_thinker`, «aprender a
aprender» y el perfil R3. Ninguna de las tres configuraciones anteriores servía para todo:

- `{}`, sin memoria, no corre la composición, porque el modo serial necesita memoria.
- Con `memory` y `judge`, la matriz da 0 en C2 y C4, porque les falta HABLAR.
- Con las tres opciones, la composición se rompía con un error en `_align_answer`.

Arreglos en el Thinker, cada uno con su causa medida:

- **EMITIR solo con un ítem en el foco.** Con dos ítems emitía el primero de la pregunta, un
  atajo de posición. Sin este arreglo, transitiva_7 daba 0.22-0.81.
- **HABLAR no está disponible sobre el ancla serial.**
- **Cuando el error es del juicio en la situación planteada, el control va al juicio.** Antes la
  reversión quedaba trabada: más de 300 ensayos con DECIR, a 0 de 20 aciertos.
- **COPIAR y SEGUIR solo cuando hay recuerdo.** Sin recuerdo son pasos vacíos, como RETROCEDER sin
  mapa.

Batería contra e4d47b2:

- Composición idéntica semilla por semilla.
- Matriz en 1.00, en inverso y en mezclada, en las semillas 0-9.
- L3 idéntica, porque usa ChainRule y no el Thinker.
- Batería del Thinker, la primera medición de la red completa:
  - transitiva_7 da 0.857 / 0.895 / 0.981 / 0.924 / 0.938;
  - la reversión da 6.7 / 5.0 / 2.0 / 4.7 / 3.3 errores;
  - quedan bajo el piso transitiva_7 en s0 y s1 y la reversión en s0.

Los pisos anteriores se habían fijado sobre un Thinker sin memoria, que solo podía DECIR. Causa
medida del resto: en las elecciones, el control explora HABLAR-DECIR, es decir, decir lo que el
conocimiento dice del ítem elegido. Esos errores reescriben el conocimiento de ítems sueltos, y la
búsqueda, guiada por la política, refuerza ese camino.

**Tareas de elección** (`agent/estabilidad3`). Con la red completa, en una elección «A o B» el
control puede responder de varias maneras. Cinco reglas de crédito en el Thinker, cada una con su
causa medida (`experiments/diag_eleccion.py`; `Thinker(ablate=...)` apaga cada una solo para la
prueba causal):

- **cerrar**: la franja del juicio se cierra si la contingencia de todos los ensayos refuta que el
  objetivo sea función de su estado. En la transitiva de 7, la fase 1, solo FG, la abría para siempre.
- **juicio_falla**: si juzgó, falló y el conocimiento del contenido ya daba el objetivo, el modelo
  interno registra la falla del juicio en ese estado.
- **horizonte**: fuera de lo serial, TD con horizonte de una respuesta; la traza de elegibilidad
  cruzaba ensayos y un acierto reforzaba las elecciones equivocadas de antes.
- **sustituir**: un error guardado para repetir se borra si la misma situación vuelve con otro objetivo.
- **seguir**: si la misma situación ya tuvo un error explicado con otro objetivo, porque el mundo
  cambió, el camino se enseña hasta que el control lo siga con 1 − ε; los demás errores, un paso.

| Red | transitiva_7 s0-s4 | reversión s0-s4 (máx. s0-s9) |
|---|---|---|
| main 40b995b | 0.857 / 0.895 / 0.981 / 0.924 / 0.938 | 6.7 / 5.0 / 2.0 / 4.7 / 3.3 (9.33) |
| con las cinco | 0.986 / 0.986 / 1.000 / 0.976 / 0.967 | 1.3 / 1.7 / 3.3 / 1.7 / 2.7 (3.33) |

Sin cerrar, transitiva_7 cae a 0.805; sin juicio_falla, la reversión a 7.3; sin horizonte, 0.857 y
5.33; sin sustituir, 6.0; sin seguir, 6.0 (7.67 en s0-s9). Probadas y descartadas: la confianza de la
cadena, que rompe la matriz en inverso; la contingencia dentro de `_probe_judge`, que con «cerrar»
sobra y rompía la matriz; y «seguir» en todo error explicado, con el que las cadenas caen a 0.0.

Batería rápida contra 5a08bb0, mismo código que 40b995b fuera de diag_l3: todo idéntico semilla por
semilla salvo la batería del Thinker, que mejora. thinker_bateria sigue sin ser estable por el desvío
de transitiva_6, 0.45 contra 0.43 en main: son pruebas congeladas sobre pares nunca vistos y la red
no tiene un valor ordinal por ítem.

Las pruebas unitarias que aíslan un mecanismo declaran la ablación con `SOLO`. Con la red completa
ya pasan: la transitiva con distancias no vistas con HABLAR disponible («juicio_falla»), la marca y
captura de objetivos episódicos (regla «eco»), el crédito de EMITIR tras HABLAR con el juicio
disponible (regla «en_curso»), el crédito perceptivo de una ranura —con 4 pasadas de
entrenamiento; con 3 quedaban 21 de 100 contenidos sin establecer— y la repetición por ganancia,
con x = 12; con x = 10, f(f(x)) = x y el eco lo explica. Sigue abierto el acarreo en registros
(`test_carry...`, `test_one_register...` y la suma decimal con oráculo): con la red completa da 0.0
con 50 cifras, también en main; el control usa HABLAR y EMITIR, que no escriben conocimiento.

**L3 con 3 anclas: la regla absorbía una permutación** (`agent/estabilidad4`). Con la regla
desconocida, cualquier permutación de los símbolos explica igual las sumas: solo los nombres de las
anclas la rompen. Medido con `experiments/diag_l3_p1.py`, validación, 3000 episodios:

- **La percepción no está trabada por sí sola.** Con las mismas 3 anclas y el crédito de la regla
  conocida, s4 separa el 4 y el 5, 0.48 y 0.11 al empezar, a 0.98 y 1.00 en 500 episodios. s1
  separa el 5 en 250. Con el crédito oráculo, la exacta da 0.864 en s4 y 0.866 en s1.
- **La regla junta sus cuentas cuando la percepción acierta 0.5-0.6.** Absorbe la confusión del
  principio como una permutación parcial: en s4, 4↔9; al empezar, el 4 se veía como 9 el 42 % de
  las veces. Esa permutación contradice a los nombres, el crédito la devuelve a la percepción y el
  4 queda partido entre los dos símbolos, 0.44 / 0.54.
- **El arreglo:** `ChainRule` con su compuerta, `gate`, que ya existía apagada, y olvido,
  `half_life`, ahora por defecto con gate = 3 y half_life = 3000. La regla aprende sobre todo de lo
  que la percepción ve con certeza, que es lo que las anclas fijaron. Lo de la etapa temprana se
  suelta.

| ChainRule (elegido en s4 y s1) | s4 | s1 |
|---|---|---|
| sin compuerta ni olvido (antes) | 0.400 | 0.580 |
| half_life = 1000 | 0.566 | 0.544 |
| gate = 3 | 0.758 | 0.668 |
| gate = 3, half_life = 1000 / 500 | 0.446 / 0.430 | 0.774 / 0.772 |
| gate = 6 | 0.360 | 0.402 |
| **gate = 3, half_life = 3000** | **0.756** | **0.764** |

Con olvido corto, s4 se queda en el intercambio. La decisión se tomó con s0, s2 y s3, que no se
usaron para elegir: 0.760, 0.788 y 0.816, antes 0.79, 0.80 y 0.79. Exacta n=3 de s0 a s4: 0.760 /
0.764 / 0.788 / 0.816 / 0.756, con pureza 0.949-0.966. Probadas y descartadas:

- el chequeo de evidencia en el crédito por muestreo: omite el 1 % de las enseñanzas;
- el neuromod de la regla: nunca dispara;
- gamma = 0.5 en el posterior: s4 colapsa a 0.002.

Batería rápida sobre a32af62 contra cbb9db0 (`results/estabilidad_cmp_cbb9db032f87_a32af62a8286_rapido.md`):

- anclas_L3_k3 pasa a estable: 0.777 ± 0.025, peor semilla 0.756, pureza 0.949-0.966.
- El resto da idéntico semilla por semilla. `comparar` marca mini_scan ms_simbolo, de 4.78 a 4.22
  ms: es tiempo, menos es mejor, y bajó.
- Siguen sin ser estables, igual que en main: transitiva_6, P1 y MLC s0.

**Votos pesados por fiabilidad** (`Cortex._calibrate`, F12 v2 de `agent/continuo5`), sobre
ef6666b, rama `agent/estabilidad5`. Es una ganancia por votante según su fiabilidad, para que el
almacén rápido no le reste al lento. Primera medición, CIFAR M=200, semilla 10: 0.387 contra 0.382
del lento; antes, 0.310. Validación con 5 semillas, 10-14, fase `f12val5`, contra la misma red con
votos sin pesar (`results/consolidacion_f12_validacion5.json`):

- Split-CIFAR-10: el conjunto ya no pierde contra el lento. M=200 0.384 contra 0.381; M=1000 0.451
  contra 0.445.
- Split-MNIST 0.971 contra 0.969, Split-Fashion 0.852 contra 0.847, chainF 0.786 contra 0.782.
- CD 0.838 contra 0.839, cambio final 0.904 contra 0.911, renombre final 0.924 contra 0.922.

Batería rápida sobre b4afec3 contra ef6666b (`results/estabilidad_cmp_ef6666bda637_b4afec3e0f0c_rapido.md`):

- Todo igual salvo CD y chainF, que usan el Cortex con dos sistemas: CD 0.834 contra 0.836, con
  ruido 0.007; chainF 0.774 contra 0.772.
- `comparar` marca el deterioro de CD, de 0.000 a 0.002: es una sola semilla, s2, cuya última
  ventana en línea da 0.790 contra 0.792 de la anterior, un acierto en 500. La base no tiene
  deterioro en ninguna semilla, así que el ruido es 0 y se marca cualquier diferencia. El criterio
  es 0.07.
- **A vigilar:** CD baja en 4 de 5 semillas, en promedio 0.002: s0 0.8325 → 0.8275, s1 0.839 →
  0.836, s2 0.830 → 0.826, s4 0.845 → 0.844; s3 sube de 0.835 a 0.836. En la validación, CD
  todas baja 0.001 y CD viejas 0.009, fuera de la regla. Está dentro del ruido, pero el signo se
  repite.

**Silencio de la causa vieja** (`BioElasticNet._silent`, be2dd05 de `agent/continuo5-veredicto`)
sobre la red con `_calibrate`. Validación con 5 semillas, fase `f13val5`
(`results/consolidacion_f13_validacion5.json`). **No pasa y se borró.**

- Cumple lo que promete. En CD reconsolida 0 recuerdos por semilla, contra 150-180 sin el silencio,
  y CD sube de 0.838 a 0.848. Todas las semillas de cambio y de renombre siguen teniendo veredicto.
- Falla en el cambio final: 0.838 contra 0.904, fuera de la regla de −0.01. La caída sale de una
  semilla: s11 da 0.58 contra 0.885. El resto queda entre −0.005 y 0.
- Causa (`experiments/diag_silencio.py`, `results/diag_silencio/`): en un intercambio el segundo
  veredicto, 12 -> 10, llega tarde aun sin el silencio, en el paso 4479 de una fase que termina en
  el 4500. Para callar por la causa, la prueba pide m >= ln(alfa / entradas) / ln(1 - f) entradas
  seguidas sin confirmar un recuerdo viejo. Con f = 0.33, 207 viejos de 631, y 1041 entradas, son
  unas 29, unos 116 pasos. Al primer intento, m valía 2: una prenda parecida había confirmado un
  recuerdo viejo dos entradas antes. La fase terminó sin el segundo veredicto.
- Hay dos supuestos que no se cumplen:
  - Bajo «otra causa» la prueba espera 0 confirmaciones, pero clases confundibles confirman a la
    tasa de confusión del vecino más cercano.
  - El nivel alfa / entradas, sobre toda la historia, alarga la racha exigida justo cuando el
    veredicto ya llega al final.
- Dirección posible, sin implementar: una prueba de razón de verosimilitud entre la tasa f y la
  tasa de confusión medida. Queda pendiente igual el punto 3b, el veredicto que llega tarde.

**Visión: área SoftHebb bio-elástica, descartada** (`agent/jerarquia4` → `agent/estabilidad6`).
Validación e6v: 2000 de validación, ruido sobre validación, base = main 4a56db4 con 3 semillas. No
pasa el criterio de ruido: ninguna variante deja el ruido a menos de 2 puntos de la base sin perder
en limpio.

- CIFAR-10 d3 s0 sin decorrelación: 0.5115 contra 0.475 en limpio, y V2 suma; con ruido, 0.361
  contra 0.457.
- Fashion d2 s0: con decorrelación, 0.8885 / 0.829, contra 0.8835 / 0.866 de la base; sin ella,
  0.8575 / 0.849.
- Causa: con una pasada, SoftHebb no converge, gn 2.85 en V1 y 17.8 en V2. Los rasgos se quedan en
  direcciones de poca varianza de la imagen y la SNR por canal es 0.68, contra 1.59 de main. Sin
  éxito: blanqueo regularizado, sin decorrelación, nacimiento copiando el parche, eta x3 y k-WTA.
  Detalle en el último commit de `agent/estabilidad6`.

### 6.6 Poda por ablación

`experiments/poda.py` apaga de a un mecanismo y corre la batería (`exp_estabilidad.py --ablacion`),
en `agent/estabilidad7`. La regla se fijó antes de medir: si nada empeora más que su ruido entre
semillas, el mecanismo se borra. También cuenta como empeorar que una semilla que pasaba su piso
deje de pasarlo, y en las pruebas de menos de 0.5 min por semilla la regla se repite con 20
semillas antes de borrar. El procedimiento completo está en el docstring de `poda.py` y el
resumen en `results/poda/resumen.json`.

| Mecanismo | Decisión | Qué sostiene, medido al apagarlo |
|---|---|---|
| Regla de crédito `eco` | borrada | nada: verificada con todas las semillas en la re-aplicación de la regla simétrica (20 en `thinker_bateria` y `mini_scan`, 5 en el resto), idéntico bit a bit en las 60 condiciones |
| Regla de crédito `en_curso` | borrada, restaurada y vuelta a borrar | con 20 semillas cambia 7 de 20 semillas de `thinker_bateria`, sin empeorar la media; la reversión tiene un cruce de piso en cada variante (p 0.75). La restauración se debió a la regla de piso asimétrica (ver [5.2](05-metodos.md#52-regla-de-comparación) y el [registro](07-resultados-negativos.md#7-registro-de-resultados-negativos)) |
| Compuerta `gate` | borrada | apagada no hacía nada; encendida rompe la transitiva de 7, de 0.978 a 0.436; se borró sin cambiar un bit de la red por defecto |
| `juicio_falla`, `horizonte`, `sustituir`, `seguir` y `cerrar` | se quedan | ver [tareas de elección](#6511-estabilización-de-la-línea-de-base) |
| Repaso al observar | se queda | sin_etiquetas, de 0.719 a 0.628 |
| `store_inferred=False` | se queda | L3, de 0.777 a 0.302 |
| `recordar@r` | se queda | MLC, de 0.553 a 0.000 |
| Pesos rápidos | se quedan | MLC, de 0.553 a 0.217 |
| `_calibrate` | se queda | Split-CIFAR-10, de 0.372 a 0.298 |
| `reassign` | se queda | cambio de etiqueta, de 0.833 a 0.356 |
| Mantenimiento por dependencias | se queda | matriz inverso: una semilla, 0.945, bajo el piso |
| Equipartición | se queda | L3, de 0.777 a 0.351 |
| Orquesta | se queda | transitiva_7, de 0.978 a 0.949 |
| `back` | se queda | por su razón de ser, fuera de la batería: la relación inversa no observada, resuelta en 20 de 20 semillas con el mecanismo y en 0 de 20 sin él. En la batería, con la regla simétrica, nada empeora: P1 en la semilla 0, de 0.641 a 0.162, es un cruce contra ninguno y la caída media, 0.09, queda dentro del ruido, 0.20 |
| Árbitro | sin un único valor | depth2 sin árbitro pierde en la suma, de 0.954 a 0.943, y c2 con árbitro pierde en chainF, de 0.774 a 0.687. Al final de la cola se miden dos variantes de un único default: árbitro que aprende también en el repaso, y combinación en log-probabilidades |
| `evidence_min` y `credit_target` | pendientes | no empeoran la suma N=1; se decide con N=2 |
| `prev_io` | pendiente | por la regla se borraría, pero P1 baja en 4 de 5 semillas; se vuelve a medir con P1 de 10 semillas y la reversión de 20 |
| `cogmap` y `emit_credit` | pendientes | ninguna prueba rápida los usa; se miden en la matriz en bloques, donde se motivaron, antes de decidir |

- **Pruebas nuevas:** `sin_etiquetas` en la batería rápida, 0.719 ± 0.045 en main, y la guarda
  `harlow` en la completa: aprender a aprender, 0.0 desde 2580101.
- **Hallazgo:** con 20 semillas main no cumple el piso de reversión en todas: la semilla 16 da
  9.7 errores y el piso es 6.

### 6.7 Consolidación por marcado y captura: etapa 5, primera prueba

Primera prueba de la etapa 5, «aprender tareas nuevas sin destruir de forma significativa las
anteriores» ([2.5](02-principios.md#25-plan-de-investigación-por-etapas)). El mecanismo y su elección están en
[3.8](03-fundamentos-biologicos.md#38-consolidación-contra-la-interferencia). Criterios en
`results/externo/criterios_etapa5_1.json`, fijados antes de calibrar y de medir (bd03f59);
hiperparámetros en `results/externo/hiperparametros_etapa5_1.json`, fijados antes de medir
(8869669). Resumen en `results/externo/resumen_etapa5_1.json`. El mecanismo no cumplió el criterio
principal y se borró del código. El código, con sus tests, queda en bff7a9f:
`bioelastic/dendritas/consolidacion.py`, la red del banco (`experiments/exp_externo.py`, `h3c_mc`),
`CerebroTasas(consolidacion=c)` y `tests/test_consolidacion.py`.

**Mecanismo.** Por sinapsis, con u el cambio que pide la regla H3c:

- cambio aplicado: dw = u − min(1, η c Ω) (w − w_c), la regla más un retorno al valor consolidado
  w_c en proporción a la importancia Ω;
- marca: ω += u dw / η, la integral de camino de SI con la regla local en lugar del gradiente;
- captura: Ω += max(ω, 0) / ((w − w_c)² + ξ), después w_c = w y ω = 0.

La captura la dispara la sorpresa: la transición de «consolidado» a «aprender» del detector de g3,
con sus parámetros sin cambios (θ 0.7, δ 0.05, medias del error de 100 y 1 000 presentaciones). El
error de cada muestra es 1 − p de la clase enseñada, con la normalización de la predicción del
cerebro. La red no recibe aviso de cambio de tarea. Antes de la primera captura la importancia es
cero y la red es `h3c` bit a bit; con lote 1, la red del banco es paso a paso el cerebro con
consolidación, capturas incluidas (tests).

**Diagnóstico previo del disparador** (semilla piloto 100, tareas de calibración, red sin
consolidación). El detector da una transición por cambio de tarea: a las 14 muestras de la tarea
nueva en `pmnist_hlop`, y a las 9 y 11 en `pmnist_agem`, más una a mitad de la tercera tarea de
`pmnist_agem`. Ninguna en la primera tarea.

**Preinscripción.**

- **Bancos:** los tres de la comparación externa 1, con el mismo protocolo, las mismas semillas de
  medición (0 a 9) y la η de `h3c`. Solo se calibra c, en las semillas piloto 100 y 101, con la
  grilla 0.01, 0.1, 1, 10 y 100 y la regla del borde. ξ es el de SI en cada banco.
- **Criterio principal:** en los dos permutados, el acierto final de `h3c_mc` supera al de `h3c`
  con IC 95 % de la diferencia pareada mayor que 0 y en 10 de 10 semillas.
- **Control de daño:** el acierto en línea durante la primera tarea no cae más de 2 puntos: límite
  inferior del IC de la diferencia mayor que −2.
- **Meta descriptiva:** la distancia a EWC, SI y SGD reimplementados y a las cifras publicadas.
- **Mundo, solo si gana en los bancos:** 272 semillas nuevas desde la 882, con vida y anticipación no
  inferiores al default (márgenes de necesidad 4). c se calibra en las semillas piloto 100 a 119. Se
  informa la velocidad de reaprendizaje.

**Calibración** (semillas piloto 100 y 101, tareas de calibración; acierto final medio, en %):

| Banco | h3c | c 0.01 | c 0.1 | c 1 | c 10 | c 100 | Elegida |
|---|---|---|---|---|---|---|---|
| `pmnist_agem` | 87.86 | 88.35 | 88.94 | **89.59** | 82.19 | 68.78 | c 1 |
| `pmnist_hlop` | 83.83 | 83.83 | 83.82 | 83.68 | 82.57 | 79.33 | c 0.0001 |
| `smnist_mir` | 19.04 | 18.99 | 18.84 | 17.73 | **24.01** | 12.84 | c 10 |

En `pmnist_hlop`, de c 0.0001 a c 1 empatan dentro de 0.005. c 0.01 quedó en el borde, la regla del
borde agregó 0.001 y 0.0001 (83.83 las dos), y el desempate por muestras hasta el criterio eligió
0.0001: la consolidación queda prácticamente apagada.

**Medición** (semillas 0 a 9; diferencias pareadas `h3c_mc` − `h3c` con IC 95 %):

| Banco | c | A de `h3c_mc`, % | A de `h3c`, % | Diferencia en A, puntos | Gana | Olvido F | A justo después de aprender, % | Acierto en línea, % | Capturas por corrida |
|---|---|---|---|---|---|---|---|---|---|
| `pmnist_agem` | 1 | **65.4** [62.4, 68.5] | 46.9 | **+18.5** [14.6, 22.4] | 10 de 10 | 0.22 contra 0.37 | 86.1 contra 81.8 | 76.9 contra 68.1 | 26.3, con 16 cambios de tarea |
| `pmnist_hlop` | 0.0001 | 70.3 [68.6, 71.9] | 70.3 | +0.001 [0.000, 0.002] | 6 de 10 | 0.17 contra 0.17 | 86.0 contra 86.0 | 70.6 contra 70.6 | 14.6, con 9 cambios |
| `smnist_mir` | 10 | 14.1 [10.5, 17.6] | 19.0 | −4.9 [−8.3, −1.5] | 1 de 10 | 0.71 contra 0.96 | 71.1 contra 95.9 | 63.8 contra 81.9 | 8.3, con 4 cambios |

- **Criterio principal, no se cumple.** En `pmnist_agem` se cumple: +18.5 puntos, IC [14.6, 22.4],
  10 de 10. En `pmnist_hlop` no: la diferencia es de milésimas de punto. El criterio exige los dos
  permutados.
- **Control de daño, se cumple.** En ninguna semilla hubo una captura durante la primera tarea: el
  acierto en línea de la primera tarea es idéntico (diferencia 0.0 en los tres bancos).
- **Meta descriptiva** (en puntos de A):
  - `pmnist_agem`: −19.1 [−22.9, −15.3] contra EWC local, −21.9 [−25.2, −18.6] contra SI local y
    +14.7 [11.0, 18.5] contra SGD. Contra lo publicado: +17.5 sobre VAN (47.9 %), −2.9 debajo de
    EWC (68.3 %), −4.2 debajo de MAS (69.6 %), −20.3 debajo de RWALK (85.7 %) y −23.7 debajo de
    A-GEM (89.1 %).
  - `pmnist_hlop`: −19.9 contra EWC local, −21.5 contra SI local y −14.4 contra SGD; −0.3 contra el
    Baseline publicado (70.61 %) y −24.9 contra HLOP (95.15 %).
  - `smnist_mir`: −5.2 contra EWC y SI locales; −73.5 contra ER-MIR (87.6 %).
- **Veredicto, con la regla fijada.** El mecanismo no entra al default. La prueba en el mundo no se
  corre, porque su condición era ganar en los bancos. Se borró del código y queda registrado en la
  [sección 7](07-resultados-negativos.md#7-registro-de-resultados-negativos).

**Diagnóstico posterior** (descriptivo, solo semillas piloto 100 y 101, con la corriente completa de
medición: 17 tareas en `pmnist_agem` y 10 en `pmnist_hlop`; `diagnostico_e5` en bff7a9f; acierto
final medio, en %):

| Banco | h3c | c 0.1 | c 1 | c 10 |
|---|---|---|---|---|
| `pmnist_agem` | 46.4 | 59.6 | **67.5** | 45.2 |
| `pmnist_hlop` | 69.7 | 69.9 | 71.7 | **72.3** |

**Lectura.**

- **En `pmnist_agem`, la consolidación local funciona.** Es la primera vez que la red del proyecto
  sale del nivel de SGD sin protección en un banco público: queda 17.5 puntos sobre VAN y 2.9
  debajo del EWC publicado. El olvido baja de 0.37 a 0.22. También sube lo que se aprende dentro de
  cada tarea: el acierto justo después de aprender gana 4.4 puntos [3.1, 5.6] y el acierto en línea
  8.8 [7.6, 9.9]. Una parte de la ganancia no es protección: el retorno a un valor consolidado
  reciente estabiliza el aprendizaje de tipo fa. En el diagnóstico, c 0.1 sube el acierto justo
  después de aprender de 81.5 a 89.5 % con casi el mismo olvido (0.32 contra 0.37).
- **En `pmnist_hlop`, el efecto es chico aun con la mejor fuerza.** Con la corriente completa, c 10
  da +2.6 puntos en las semillas piloto, contra +21.2 de c 1 en `pmnist_agem`. Con 3 tareas, el
  olvido de h3c en ese banco es chico: en la semilla 100, la tarea 1 pasa de 87.0 a 81.1 %. Ahí,
  consolidar frena la tarea nueva más de lo que protege, y la calibración eligió apagarla. La causa
  de la diferencia entre bancos no está aislada. Candidatas:
  - el lote de 64, que promedia el cambio: 940 cambios por tarea contra 6 000 en `pmnist_agem`, y
    la marca crece con la suma de los cuadrados de los cambios;
  - la capa de 800 unidades.
- **El disparador funciona, con capturas de más.** En los dos permutados, cada tarea después de
  la primera tiene al menos una captura y la primera ninguna; en el diagnóstico previo, la captura
  llega en las primeras 14 muestras de la tarea nueva. En `pmnist_agem` hay 26.3 capturas por
  corrida para 16 cambios: cada captura extra mueve el valor consolidado a mitad de tarea.
- **En el dividido por clases, consolidar no basta.** Con c 10, la red aprende peor las clases
  nuevas (71.1 contra 95.9 % justo después de aprender) y tampoco retiene las viejas. Es lo mismo
  que pasa con EWC y SI: sin repaso, ninguna regularización sale del piso.

### 6.8 Proyección ortogonal hebbiana: etapa 5, segunda prueba

Segunda prueba de la etapa 5. La base biológica, pieza por pieza, está en
[3.8](03-fundamentos-biologicos.md#38-consolidación-contra-la-interferencia). Criterios en
`results/externo/criterios_etapa5_2.json`, fijados antes de calibrar y de medir (4bb0637);
hiperparámetros en `results/externo/hiperparametros_etapa5_2.json` (3409e27) y resumen en
`results/externo/resumen_etapa5_2.json`. La prueba en el mundo usa
`results/mundo/criterios_necesidad_e5b.json`, con τ fijado antes de medir (e226ef1), y su veredicto
está en `results/mundo/necesidad_e5b/ne5b_veredicto.json`. El mecanismo ganó en los bancos, el mundo
lo rechazó y se borró del código; después, por la regla 6 de 2.5, volvió como candidato fuera del
default ([6.9](#69-proyección-con-necesidad-y-mundo-con-recurrencia-etapa-5-tercera-prueba)). El código de esta prueba, con sus tests, queda en 01c6078:
`bioelastic/dendritas/proyeccion.py`, la red del banco (`experiments/exp_externo.py`, `h3c_hlop`),
`CerebroTasas(proyeccion=tau)`, las condiciones `hl` de `experiments/exp_necesidad.py` y
`tests/test_proyeccion.py`.

**Mecanismo.** Cada capa plástica tiene un circuito lateral sobre su entrada x = [e, 1], donde el 1
es la entrada del sesgo:

- **Neuronas consolidadas M**, con filas ortonormales: el subespacio de lo aprendido.
- **Neuronas nuevas H**, una por cada 4 líneas de entrada. Aprenden con la regla hebbiana
  generalizada las componentes principales del residuo r = x − MᵀMx:
  dH = (α / P) (y rᵀ − LT(y yᵀ) H), con y = H r, cada 64 muestras.
  - α vale 0.5 y P es la media móvil de |r|².
- **Traza de la plasticidad:** la entrada sin su proyección en lo consolidado. El cambio de la capa
  es η d (x − MᵀMx)ᵀ y no altera la respuesta a las entradas del subespacio consolidado. El circuito
  no interviene en la propagación hacia adelante.
- **Captura:** agrega a M las primeras neuronas nuevas hasta que lo consolidado explique la fracción
  τ de la energía de la entrada reciente, el umbral de GPM.
- **Disparador:** hacen falta dos sorpresas dentro de 1 000 muestras.
  - El error inesperado: la transición de g3 a «aprender».
  - La novedad sensorial: la fracción de la entrada que el circuito de la primera capa no explica
    sube δ 0.05 sobre su media lenta. Usa las constantes de g3: 100 y 1 000 muestras.
- **Equivalencias, verificadas por los tests:**
  - antes de la primera captura, la red es `h3c` bit a bit;
  - con lote 1, la red del banco es paso a paso el cerebro con proyección, capturas incluidas.

**Por qué el disparador pide novedad sensorial** (diagnóstico previo, semilla piloto 100, `h3c` sin
consolidar, corriente completa de `pmnist_agem`). El detector de g3 da una transición en las
primeras 28 muestras de cada tarea nueva. Da además 66 a mitad de tarea, 60 de ellas en las últimas
6 tareas y muchas en rachas de pocas muestras. Con la proyección, cada captura a mitad de tarea
consolidaría el subespacio de la tarea en curso y frenaría su aprendizaje. La novedad sensorial
distingue el cambio de mundo de una racha de errores.

**Pruebas de funcionamiento** (semilla piloto 100, τ 0.95, antes de fijar la regla de calibración;
no se usaron para elegir nada).

- Con 3 tareas, una captura por cambio de tarea y ninguna más.
- Acierto final: 86.2 % en `pmnist_hlop` y 91.2 % en `pmnist_agem`, contra 83.8 % y 87.9 % de
  `h3c`.
- En `smnist_mir` no hubo ninguna captura: al pasar a dígitos nuevos, la novedad sensorial no
  superó δ.

**Preinscripción.**

- **Bancos:** los tres de la comparación externa 1, con el mismo protocolo, las semillas de medición
  0 a 9 y la η de `h3c`.
- **Calibración:** solo τ, en las semillas piloto 100 y 101, con la secuencia completa de tareas de
  cada banco.
  - Grilla: 0.90, 0.95, 0.97 y 0.99.
  - Se elige el mayor acierto final medio. Si hay empate dentro de 0.005, gana el τ menor, que usa
    menos neuronas laterales.
  - Regla del borde: si el elegido está en el extremo, se prueba 0.80 y después 0.70 hacia abajo, o
    0.995 y después 0.998 hacia arriba.
- **Criterio principal:** el de la primera prueba. En los dos permutados, `h3c_hlop` supera a `h3c`
  con IC 95 % de la diferencia pareada mayor que 0 y en 10 de 10 semillas. El dividido es
  descriptivo.
- **Control de daño:** el de la primera prueba, más de −2 puntos de acierto en línea en la primera
  tarea.
- **Se informa además:**
  - el costo: las neuronas laterales por capa, los spikes laterales esperados por muestra aprendida
    (25 Σ|y| con la entrada normalizada) y la CPU;
  - la distancia a las cifras publicadas, la de HLOP en su protocolo incluida.
- **Mundo, solo si gana en los bancos:**
  - 272 semillas nuevas desde la 882, con vida y anticipación no inferiores al default (márgenes de
    necesidad 4);
  - τ se calibra en las semillas piloto 100 a 119;
  - se informa la velocidad de reaprendizaje.

**Calibración** (semillas piloto 100 y 101, secuencia completa; acierto final medio, en %):

| Banco | τ 0.70 | τ 0.80 | τ 0.90 | τ 0.95 | τ 0.97 | τ 0.99 | `h3c` | Elegida |
|---|---|---|---|---|---|---|---|---|
| `pmnist_agem` | **76.5** | 76.1 | 73.7 | 67.1 | 60.9 | 55.2 | 46.4 | τ 0.70 |
| `pmnist_hlop` | — | 81.2 | **82.1** | 80.6 | 77.6 | 67.2 | 69.7 | τ 0.90 |

- En los dos bancos, consolidar más energía protege más pero deja menos espacio para aprender.
  Con τ alto, además, la primera capa se llena y la novedad sensorial deja de detectar cambios: con
  τ 0.99 hubo 4 capturas para 16 cambios en `pmnist_agem` y 5 para 9 en `pmnist_hlop`.
- En `pmnist_agem` la regla del borde agregó 0.80 y 0.70. 0.70 empata dentro de 0.005 con 0.80 y
  es el menor.
- En `smnist_mir` no hubo capturas con ningún τ, y el acierto es el de `h3c`. Por la regla, τ 0.70.
- La columna `h3c` viene del diagnóstico de la primera prueba, con las mismas semillas y la misma
  secuencia.

**Medición** (semillas 0 a 9; diferencias pareadas `h3c_hlop` − `h3c` con IC 95 %):

| Banco | τ | A de `h3c_hlop`, % | A de `h3c`, % | Diferencia en A, puntos | Gana | Olvido F | BWT, puntos | A justo después de aprender, % | Acierto en línea, % | Capturas por corrida |
|---|---|---|---|---|---|---|---|---|---|---|
| `pmnist_agem` | 0.70 | **74.3** [72.4, 76.2] | 46.9 | **+27.3** [24.3, 30.4] | 10 de 10 | 0.17 contra 0.37 | −16.8 contra −37.0 | 90.0 contra 81.8 | 77.9 contra 68.1 | 16.1, con 16 cambios |
| `pmnist_hlop` | 0.90 | **81.9** [81.7, 82.2] | 70.3 | **+11.7** [10.1, 13.2] | 10 de 10 | 0.04 contra 0.17 | −3.8 contra −17.5 | 85.4 contra 86.0 | 68.1 contra 70.6 | 9.0, con 9 cambios |
| `smnist_mir` | 0.70 | 19.0 [18.1, 19.8] | 19.0 | 0.0 | 0 de 10 | 0.96 contra 0.96 | — | 95.9 contra 95.9 | 81.9 contra 81.9 | 0 |

- **Criterio principal: se cumple en los dos permutados.** +27.3 puntos (IC [24.3, 30.4]) en
  `pmnist_agem` y +11.7 (IC [10.1, 13.2]) en `pmnist_hlop`, 10 de 10 en cada uno.
- **Control de daño: se cumple.** No hubo capturas en la primera tarea, y su acierto en línea es
  idéntico.
- **Disparador.** En `pmnist_hlop`, 9 capturas en cada corrida, una por cambio. En `pmnist_agem`,
  16 en 9 semillas y 17 en una. El detector de g3 dio 31.3 sorpresas de error por corrida en
  `pmnist_agem` y 13.7 en `pmnist_hlop`: la novedad sensorial descartó las de más.
- **Costo** (medias de las 10 semillas):

| Banco | Neuronas laterales consolidadas al final, por capa (entrada) | Neuronas nuevas por capa | Spikes laterales por muestra aprendida | Spikes por inferencia de la red, `h3c_hlop` contra `h3c` | CPU por corrida |
|---|---|---|---|---|---|
| `pmnist_agem` | 162 (785), 16 (257) y 1 (257) | 197, 65 y 65 | 432 | 3 954 contra 5 201 | 213 s contra 87 s |
| `pmnist_hlop` | 412 (785), 141 (801) y 14 (801) | 197, 201 y 201 | 631 | 9 393 contra 13 077 | 151 s contra 66 s |

  Las neuronas laterales son más que las ocultas: entre consolidadas y nuevas suman unas 500 en
  `pmnist_agem` y unas 1 170 en `pmnist_hlop`, contra 512 y 1 600 ocultas. Sus spikes, contados
  con la entrada normalizada, son el 11 % y el 7 % de los de una inferencia. La red gasta menos en
  inferir: en `pmnist_hlop`, 28 % menos spikes.
- **Distancia** (en puntos de A):
  - `pmnist_agem`: −10.3 [−12.3, −8.2] contra EWC local, −13.0 [−15.1, −11.0] contra SI local y
    +23.5 [20.8, 26.2] contra SGD. Contra lo publicado: +26.4 sobre VAN, +6.0 sobre EWC (68.3 %),
    +4.7 sobre MAS (69.6 %), −11.4 debajo de RWALK (85.7 %), −14.8 debajo de A-GEM (89.1 %) y
    −19.2 debajo de PROG-NN (93.5 %).
  - `pmnist_hlop`: −8.2 [−8.8, −7.7] contra EWC local, −9.8 [−10.4, −9.3] contra SI local y −2.7
    [−3.3, −2.2] contra SGD. Contra HLOP en su protocolo: −13.2 puntos (95.15 %), con BWT −3.8
    contra −1.30. Contra el EWC publicado (91.45 %), −9.5. Sobre el Baseline publicado, +11.3.
- **Lectura.**
  - La proyección resuelve buena parte del olvido sin aviso de tarea. En `pmnist_hlop` el BWT pasa
    de −17.5 a −3.8, cerca del −1.30 de HLOP.
  - En `pmnist_agem` también sube lo que se aprende dentro de cada tarea: +8.3 puntos [7.2, 9.3]
    justo después de aprender.
  - En `pmnist_hlop`, lo que falta para llegar a HLOP es casi todo aprendizaje en una pasada. Con
    el olvido casi resuelto, el acierto final (81.9 %) queda cerca del de justo después de aprender
    (85.4 %). Esa cifra está 10.6 puntos debajo de la de SGD en la misma red (96.0 %): la brecha es
    la velocidad del crédito de tipo fa ([9.1](09-comparacion-externa.md#91-comparación-externa)).
  - En el dividido por clases no hay protección: el cambio de par de dígitos no da novedad sensorial
    suficiente, y la cabeza única necesita repaso de todos modos.

**Prueba en el mundo** (diseño de necesidad 6, `hl`: el default con proyección; `pc`: el default
vigente; 272 semillas nuevas, de la 882 a la 1153).

- **Calibración** (semillas piloto 100 a 119): las anticipaciones van de 0.693 a 0.700. Empatan
  dentro de 0.005 los τ de 0.80 a 0.99; el de mayor vida es 0.90, que se fija. Hay 0.2 capturas por
  vida.

| Condición | Vida media (pasos) | Llegan al horizonte | Anticipación | Por tercio de vida | Energía de aprender por paso | Balance por paso | Capturas por vida |
|---|---|---|---|---|---|---|---|
| (hl) con proyección, τ 0.90 | 15 528 | 18 de 272 | 0.661 | — | 4.7 × 10⁻⁴ | −1.1 × 10⁻⁴ | 0.33 |
| (pc) default vigente | 17 216 | 44 de 272 | 0.642 | — | 3.8 × 10⁻⁴ | −0.9 × 10⁻⁴ | — |

- **Vida, no es no inferior.** hl − 0.9 pc da +34, IC [−1 105, 1 173]: el límite inferior queda
  debajo de 0. hl − pc da −1 688, IC [−2 895, −481]. Llegan al horizonte 18 contra 44, con McNemar
  a favor de `pc`.
- **Anticipación, mejor.** hl − pc da +0.019, IC [0.002, 0.036]. Por tercio de vida: −0.007
  [−0.022, 0.009], +0.034 [0.006, 0.063] y +0.035 [0.011, 0.059]. Por el intervalo cumple el margen
  de 0.03. La regla de necesidad 4 exige además que McNemar sobre llegar al horizonte no favorezca a
  `pc`, y eso falla.
- **Energía.** Aprender cuesta 24 % más (+0.9 × 10⁻⁴ por paso, IC [0.9, 1.0] × 10⁻⁴), y el balance
  por paso es peor (−0.2 × 10⁻⁴, IC [−0.3, −0.0] × 10⁻⁴).
- **Velocidad de reaprendizaje** (todas las vidas; la medida de necesidad 6):

| Condición | Cambios medidos | Se recuperan antes del cambio siguiente | Mediana de Kaplan-Meier (pasos) | Mediana entre los recuperados (cuartiles) | Acierto previo → caída |
|---|---|---|---|---|---|
| (hl) con proyección | 738 | 304 (41 %) | 2 534 | 764 (293–1 566) | 0.70 → 0.33 |
| (pc) default vigente | 837 | 373 (45 %) | 3 015 | 665 (318–1 742) | 0.68 → 0.33 |

- **Veredicto, con la regla fijada.** El mundo rechaza el mecanismo por la vida: no entra al default
  y se borró del código. Queda registrado en la [sección 7](07-resultados-negativos.md#7-registro-de-resultados-negativos).
- **Borrado revertido.** Por la regla 6 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas), el borrado
  se revirtió: W2 no mide la memoria, porque sus reglas viejas no vuelven. El mecanismo volvió al
  código como candidato, fuera del default y con tests
  ([6.9](#69-proyección-con-necesidad-y-mundo-con-recurrencia-etapa-5-tercera-prueba)).
- **Causa propuesta.** En el mundo, el mecanismo casi no actúa y cobra su costo en cada aprendizaje.
  - Un cambio de reglas cambia qué símbolo sigue, no cómo se ven las entradas. Por eso casi no hay
    novedad sensorial: 0.33 capturas por vida, y entre 1.6 y 2.8 neuronas consolidadas por capa al
    final.
  - El circuito lateral aprende y dispara en cada evento de aprendizaje: la energía de aprender sube
    24 % y la vida baja.
  - Además, en este mundo las reglas viejas no vuelven, así que proteger lo aprendido no puede pagar.
  - Lo que sí mejoró, la anticipación del segundo y el tercer tercio y la mediana de reaprendizaje,
    no compensa el gasto.
- **Paso siguiente propuesto.**
  - Que el circuito lateral también obedezca a la necesidad: aprender el subespacio y pagar por él
    solo en el modo «consolidado» de g3, cuando hay algo estable que proteger.
  - Medir la etapa 5 en un mundo donde las reglas vuelvan, para que recordar pague.
  - Las dos cosas sin cambiar los bancos, donde el mecanismo ya ganó.

### 6.9 Proyección con necesidad y mundo con recurrencia: etapa 5, tercera prueba

Tercera prueba de la etapa 5. El mundo W2 rechazó la proyección ortogonal hebbiana
([6.8](#68-proyección-ortogonal-hebbiana-etapa-5-segunda-prueba)) por dos motivos: la proyección cobra
en cada aprendizaje, y en W2 las reglas viejas no vuelven, así que recordar no puede pagar. Esta
prueba cambia las dos cosas. Criterios en `results/externo/criterios_etapa5_3.json`, fijados antes
de medir.

- **Mecanismo:** el de la segunda prueba, restituido desde 01c6078, con el circuito lateral sujeto
  a la necesidad. Las neuronas laterales nuevas aprenden, actualizan sus medias y disparan solo en
  el modo «consolidado» de g3, cuando hay algo estable que proteger. En «aprender» solo actúan las
  consolidadas, que proyectan la traza.
- **Bancos primero:** los dos permutados, semillas 0 a 9, con el τ de la segunda prueba (0.70 y
  0.90) y el mismo criterio y control. Si no gana en los dos, se borra y no se pasa al mundo.
- **Mundo W3, con recurrencia:**
  - dos estaciones se alternan y vuelven, y la estación se ve en las líneas de contexto;
  - cada estación tiene sus reglas; al volver trae las de antes, salvo con probabilidad 0.2, en
    que trae reglas nuevas;
  - la primera visita de cada estación es nueva;
  - el resto es el mundo de necesidad 6, sin sus cambios de regla.
- **Validación del mundo, antes de medir** (semillas piloto 100 a 119):
  - se prueban en orden tres tasas de cambio de estación: 1/2 000, 1/1 000 y 1/500 por paso;
  - se fija la primera en que el aprendiz mínimo con una tabla por estación, que recuerda, vive
    claramente más que con una sola tabla que se reescribe;
  - «claramente»: IC 95 % de la diferencia de vida mayor que 0 y diferencia media de al menos el
    10 % de la vida del que no recuerda.
- **Prueba en W3:**
  - 272 semillas nuevas, de la 1154 a la 1425, contra el default vigente;
  - τ calibrado en las semillas piloto;
  - no inferioridad de necesidad 4 en vida y anticipación, con McNemar;
  - velocidad de reaprendizaje separando las estaciones que vuelven de las reglas nuevas.
- **Enmienda 1**, antes de ver los bancos: la regla 6 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas).
  Si los bancos ganan y W3 no pasa su validación, el mecanismo no se borra.

**Bancos** (semillas 0 a 9; `h3c_hlopn` − `h3c`, con IC 95 %):

| Banco | τ | A de `h3c_hlopn`, % | A de `h3c`, % | Diferencia, puntos | Gana | Olvido F | BWT | A justo después, % | Acierto en línea, % | Capturas por corrida |
|---|---|---|---|---|---|---|---|---|---|---|
| `pmnist_agem` | 0.70 | **73.1** [70.6, 75.7] | 46.9 | **+26.2** [22.8, 29.7] | 10 de 10 | 0.18 | −17.9 | 90.0 | 77.5 | 16.3, con 16 cambios |
| `pmnist_hlop` | 0.90 | **81.6** [81.2, 81.9] | 70.3 | **+11.3** [9.7, 12.8] | 10 de 10 | 0.04 | −4.1 | 85.2 | 67.9 | 9.0, con 9 cambios |

- **Criterio y control de daño: se cumplen.** Sujeta a la necesidad, la proyección rinde casi lo
  mismo que en la segunda prueba: −1.1 puntos en `pmnist_agem` y −0.4 en `pmnist_hlop`.
- **Distancia a lo publicado:**
  - `pmnist_agem`: +4.8 sobre EWC y +3.5 sobre MAS; −16.0 debajo de A-GEM.
  - `pmnist_hlop`: −13.6 debajo de HLOP.
- **Costo:** 425 y 552 spikes laterales por muestra aprendida, contra 432 y 631 en la segunda
  prueba.

**Validación de W3** (semillas piloto 100 a 119; vida media en pasos):

| Candidato | Cambios de estación por vida | Control original: una tabla contra una por estación | Control con la velocidad y el costo del cerebro: una tabla contra una por estación | Diferencia de vida, IC 95 % | Anticipación | Balance por paso |
|---|---|---|---|---|---|---|
| W3a, 1 cada 2 000 pasos | 11 a 15 | 30 000 contra 30 000 | 22 003 contra 25 345 | +3 342 [−3 355, 10 039] | 0.868 contra 0.950 | −4.4 contra −1.1 × 10⁻⁵ |
| W3b, 1 cada 1 000 | 16 a 29 | 30 000 contra 30 000 | 16 555 contra 18 667 | +2 112 [−4 817, 9 042] | 0.820 contra 0.931 | −8.0 contra −4.2 × 10⁻⁵ |
| W3c, 1 cada 500 | 28 a 58 | 30 000 contra 30 000 | 13 776 contra 15 311 | +1 535 [−3 704, 6 775] | 0.721 contra 0.864 | −9.4 contra −7.1 × 10⁻⁵ |

- **Control original.** El aprendiz mínimo vive los 30 000 pasos, recuerde o no. Gasta poco, 1.4 ×
  10⁻³ por paso contra 2.2 × 10⁻³ del cerebro, y reaprende en unos 320 pasos, contra 2 500 a 3 000
  del cerebro.
- **Enmienda 2,** antes de cualquier vida del cerebro en W3. El control pasa a tener la velocidad y
  el costo del cerebro:
  - su tabla aprende con η 0.02, ocho veces más lento;
  - paga además la diferencia de gasto por paso entre el cerebro y el aprendiz mínimo en necesidad 6
    (costo basal 1.84 × 10⁻³ en sus vidas).
  - El mundo del cerebro no cambia.
- **Resultado: ningún candidato pasa.** Recordar sube la anticipación 0.08 a 0.14
  (IC [0.058, 0.106] en W3a, [0.086, 0.136] en W3b y [0.109, 0.179] en W3c). Mejora el balance en
  2.3 a 3.8 × 10⁻⁵ por paso, pero sin significancia (IC de W3b [−1.0, 8.6] × 10⁻⁵). La vida varía
  entre semillas mucho más que la diferencia.
  - Causa probable: el aprendiz apuesta cuando tiene hambre, unas 2 veces cada 100 pasos, y gana lo
    que gasta. Acertar más no se convierte con claridad en energía.
  - Todas las muertes son por energía.

**Decisión, con la regla fijada.**

- W3 no pasó la validación: en ese mundo recordar no paga con claridad en vida. El cerebro no se
  midió en W3, porque el resultado no se podría interpretar.
- Por la regla 6 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas), la proyección con necesidad no se
  borra. Queda en el código como candidata, fuera del default (`CerebroTasas(proyeccion=0)` y
  `RedTasas(hlop_tau=None)` por defecto) y con sus tests, hasta que exista un mundo que mida la
  memoria.
- W3 queda en `bioelastic/mundo/mundo.py` como opción del mundo (`tasa_estacion`,
  `p_estacion_nueva`), apagada por defecto. Su validación (`validar_w3`) queda en
  `experiments/exp_necesidad.py`.

**Paso siguiente propuesto: un mundo donde recordar pague en vida.**

- El efecto de la memoria sobre la anticipación es grande y claro; su paso a energía es débil y la
  vida es ruidosa.
- Con el desvío medido (unos 15 000 pasos en la diferencia de vida), detectar +2 100 pasos en W3b
  pediría unas 200 semillas piloto.
- Dos caminos, a preinscribir:
  - una economía donde el acierto limite el ingreso: menos ocasiones de apostar, o apuestas erradas
    que cuesten;
  - validar W3b con la potencia necesaria.

### 6.10 Un mundo en el que la inteligencia paga (W4): etapa 5, cuarta prueba

**Problema.** En W2 y W3, saber más casi no se convierte en vida
([6.9](#69-proyección-con-necesidad-y-mundo-con-recurrencia-etapa-5-tercera-prueba)). El agente
apuesta solo con hambre, una apuesta errada le cuesta poco y gana lo que gasta. Eso le quita al
mundo poder para medir cualquier mejora cognitiva, no solo la memoria. Criterios en
`results/externo/criterios_etapa5_4.json` y `results/mundo/criterios_necesidad_e5d.json`, fijados
antes de medir.

**W4.**

- Mantiene las estaciones de W3b: una cada 1 000 pasos, que al volver traen sus reglas, salvo con
  probabilidad 0.2.
- Cambia la economía: una apuesta errada sobre una fuente que paga cuesta 0.04 de energía, la mitad
  del pago de un acierto, además de gastar la unidad.
- Las oportunidades ya estaban limitadas: cada fuente repone una unidad con probabilidad 0.025 por
  paso, hasta 4.
- Con pago P y costo C = P / 2, el valor esperado de una apuesta es a P − (1 − a) C, positivo desde
  a = 1/3 y creciente con el acierto. El ingreso sale del acierto, no de cuántas veces se apuesta.
- El costo del error se eligió en una exploración con oráculos en las semillas piloto 100 a 102,
  entre 0.08, 0.04 y 0.03. Esas semillas no se usaron en la validación.

**Validación, antes de cualquier vida del cerebro** (60 semillas piloto nuevas, de la 200 a la 259).
Los controles pagan el costo del cerebro: costo basal 1.84 × 10⁻³ en sus vidas, contra 1.0 × 10⁻³
del mundo del cerebro.

- **Dosis y respuesta.** Un oráculo conoce la regla vigente y acierta con probabilidad a, con la
  predicción calibrada.

| Acierto del oráculo | 0.40 | 0.55 | 0.70 | 0.85 | 0.98 |
|---|---|---|---|---|---|
| Vida media (pasos) | 4 283 | 4 542 | 6 562 | 27 603 | 30 000 |
| Llegan al horizonte | 0 de 60 | 0 de 60 | 0 de 60 | 46 de 60 | 60 de 60 |
| Diferencia con el nivel anterior, IC 95 % | — | +258 [162, 355] | +2 021 [1 439, 2 603] | +21 040 [19 477, 22 604] | +2 397 [960, 3 835] |

- **Memoria**, con la velocidad y el costo del cerebro (tabla con η 0.02): la tabla por estación vive
  11 238 pasos y la que se reescribe 8 634, +2 605 (IC [621, 4 589], 30 %). Anticipan 0.941 y 0.833.
- **Veredicto:** W4 pasa los tres requisitos. La vida crece de forma monótona con el acierto, los
  niveles vecinos se separan y recordar paga.

**El cerebro en W4** (272 semillas nuevas, de la 1154 a la 1425, las mismas en las cuatro
condiciones). τ de la proyección: 0.7, calibrado en las semillas piloto 100 a 119; 0.7, 0.8 y 0.95
empatan en anticipación y 0.7 vive más.

| Condición | Vida media (pasos) | Llegan al horizonte | Anticipación | Tras una estación que vuelve | Tras reglas nuevas | Energía de aprender por paso | Balance neto por paso (6.15) |
|---|---|---|---|---|---|---|---|
| (pc) default vigente | 10 622 | 4 | 0.640 | 0.708 | 0.474 | 3.9 × 10⁻⁴ | −4.0 × 10⁻⁴ |
| (hl) con proyección y necesidad, τ 0.7 | 8 555 | 2 | 0.633 | 0.689 | 0.461 | 5.0 × 10⁻⁴ | −4.8 × 10⁻⁴ |
| (d_pc) reservorio con período crítico y g3 | 5 312 | 0 | 0.466 | — | — | 3.1 × 10⁻⁴ | −10.6 × 10⁻⁴ |
| (c) sin plasticidad | 4 258 | 0 | 0.251 | — | — | 0 | −20.7 × 10⁻⁴ |

El balance neto incluye la penalidad de las apuestas erradas, reconstruida de las vidas guardadas
([6.15](#615-auditoría-del-balance-de-energía)). La columna informada antes la excluía y daba +1.1,
+0.6, −1.7 y −8.2 × 10⁻⁴.

- **La etapa 4 se sostiene en W4.** pc − c da +6 364 pasos (IC [5 598, 7 130], 267 a 5) y
  pc − d_pc da +5 310 (IC [4 514, 6 106], 230 a 42). En W4 la anticipación vale más: el reservorio
  anticipa 0.17 menos y vive la mitad.
- **La proyección no cumple.**
  - Vida: hl − 0.9 pc da −1 005 (IC [−1 846, −164]) y hl − pc da −2 067 (IC [−2 963, −1 170]).
  - Anticipación: −0.008 (IC [−0.021, 0.006]), dentro del margen.
  - Por tipo de cambio: −0.018 [−0.037, 0.002] tras una estación que vuelve y −0.014 [−0.030, 0.003]
    tras reglas nuevas.
  - Aprender cuesta 28 % más (+1.1 × 10⁻⁴ por paso) y el balance neto empeora (−0.7 × 10⁻⁴, IC
    [−1.1, −0.3] × 10⁻⁴, [6.15](#615-auditoría-del-balance-de-energía)).
  - Hay 1.75 capturas por vida.
- **Velocidad de reaprendizaje** (mediana de Kaplan-Meier, todas las vidas):

| Condición | Estación que vuelve: pasos (caída) | Reglas nuevas: pasos (caída) |
|---|---|---|
| (pc) default vigente | 315 (0.71 → 0.66), 1 525 cambios | 1 112 (0.68 → 0.35), 533 cambios |
| (hl) con proyección | 310 (0.70 → 0.65), 1 257 cambios | 982 (0.66 → 0.34), 413 cambios |

- **Lectura.**
  - El default ya recuerda las estaciones. Cuando una vuelve, su anticipación cae poco (0.71 a 0.66)
    y se recupera en 315 pasos, cerca del piso de la medida. Con reglas nuevas cae a 0.35 y tarda
    1 112 pasos.
  - Las líneas de contexto le dicen qué estación rige, y la alternancia cada unos 1 000 pasos repasa
    las dos.
  - En W4 no hay olvido que proteger, y la proyección solo agrega su costo.
  - La validación usó como control una tabla que se reescribe en cada cambio, y el cerebro no se
    comporta así.
- **Decisión.**
  - Por el veredicto preinscrito, la proyección no pasa al default y la falla queda registrada
    ([sección 7](07-resultados-negativos.md#7-registro-de-resultados-negativos)).
  - El borrado preinscrito no se aplica, por la regla 6 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas):
    el control sin la pieza, el default, no sufre en W4 el déficit que la pieza corrige, así que W4 no
    mide esa capacidad. La proyección sigue como candidata fuera del default, con tests.
- **W4 queda como mundo de evaluación por defecto** para las pruebas siguientes: diseño en
  `results/mundo/criterios_necesidad_e5d.json`. La razón es su validación: mide la inteligencia, con
  dosis y respuesta, y la etapa 4 se sostiene en él.
- **Límite, medido después** (metadato: 2026-12-26). W4 no tiene nada que descubrir: todo lo que paga está a la vista, y en
  controles programados ninguna dosis de exploración sube la vida ni el acierto. Sirve para medir el daño de una pieza que explora y
  no su valor. Con el default de hoy, el techo de ganancia en vida es del 4 % ([6.35](06b-resultados-6.19-a-6.35.md#635-el-silencio-de-la-vida-explorar-solo-cuando-nada-de-lo-que-pasa-enseña)).
- **Paso siguiente.** Un mundo que exija memoria de largo plazo, validado con el propio default:
  - más estaciones, que vuelvan después de ausencias largas;
  - el control de validez es que el default olvide al volver: caída y reaprendizaje como los de
    reglas nuevas.

### 6.11 Memoria de largo plazo (W5): etapa 5, quinta prueba

Última prueba de la proyección ortogonal hebbiana con necesidad en un mundo. Criterios en
`results/externo/criterios_etapa5_5.json`, fijados antes de medir, con un límite preinscrito: si W5
no discrimina, o si la proyección falla en un W5 validado, no se construye otro mundo para esta
pieza.

**W5.**

- Es W4 (una apuesta errada cuesta 0.04) con 6 estaciones-lugar: 12 fuentes en 6 pares y una de
  ruido.
- Solo pagan las 2 fuentes de la estación vigente; las demás dan ruido. La estación se reconoce por
  la fuente que paga.
- Las estaciones se suceden en orden cíclico, una cada 1 000 pasos de media. Cada una vuelve
  después de unos 5 000 pasos de ausencia, con sus reglas de antes, salvo con probabilidad 0.2.

**Validación, antes de medir la proyección** (semillas piloto 400 a 459). Hay dos controles.

- **Que el default olvide: no pasa.**
  - Solo 17 de 60 vidas llegan a ver volver una estación: el default vive 5 274 pasos de media y
    anticipa 0.48.
  - En esas vidas, la caída al volver es 0.40 y con reglas nuevas 0.34: diferencia +0.063, IC [0.007,
    0.118]. El límite superior pasa el margen de 0.10.
  - Mediana de Kaplan-Meier: 374 pasos al volver y 657 con reglas nuevas.
- **Que recordar pague: no pasa.** Con la velocidad y el costo del cerebro, la tabla que recuerda
  vive 8 760 pasos y la que se borra en cada cambio 9 494: −734, IC [−3 413, 1 945]. Anticipan 0.948
  y 0.965.
- **Ajuste preinscrito** (10 estaciones, semillas 460 a 519): tampoco pasa.
  - El default vive 4 957 pasos y ninguna vida ve volver una estación.
  - La tabla que recuerda vive menos que la que olvida: −2 499, IC [−4 644, −354].

**Lectura.**

- Con 6 o más estaciones-lugar, el agente pasa la vida aprendiendo estaciones nuevas y buscando la
  fuente que paga, y muere antes de que vuelva la primera.
- Las reglas de una estación, ciclos de 12 símbolos, se reaprenden en unos cientos de pasos aun a la
  velocidad del cerebro. Por eso olvidarlas cuesta poco.
- Los ajustes preinscritos alargaban las ausencias, cuando el problema era que nadie vivía para ver
  una vuelta.

**Decisión, con el límite preinscrito.**

- W5 no discrimina y no se construye otro mundo para la proyección.
- La proyección ortogonal hebbiana con necesidad queda como candidata de bancos, fuera del default,
  con tests: gana en los dos MNIST permutados y no tiene un mundo que mida su aporte.
- W4 sigue como mundo de evaluación ([6.10](#610-un-mundo-en-el-que-la-inteligencia-paga-w4-etapa-5-cuarta-prueba)).
- W5 queda en `bioelastic/mundo/mundo.py` como opción del mundo, apagada (`estaciones_lugares` 0).
  Su validación (`validar_w5`) queda en `experiments/exp_necesidad.py`.

### 6.12 Error de salida en el dominio log-odds: prueba formal

**Problema.** Después de un cambio de reglas, el cerebro tarda en volver a anticipar: 2 503 a
2 898 pasos en W2 ([6.2.9](#629-necesidad-6-período-crítico-y-salida-de-la-etapa-4)) y 1 112 con
reglas nuevas en W4 ([6.10](#610-un-mundo-en-el-que-la-inteligencia-paga-w4-etapa-5-cuarta-prueba)).
En la exploración de [8.5](08-trabajo-en-curso.md#85-líneas-exploratorias-cambios-de-dominio), la causa en los bancos fue
la saturación de la salida, y la salida en log-odds la eliminó. Fundamento y base biológica en
[3.9](03-fundamentos-biologicos.md#39-error-de-salida-en-el-dominio-log-odds).

**Preinscripción** (metadato: 2026-12-21). Criterios en `results/mundo/criterios_necesidad_lo.json`
y `results/externo/criterios_logodds.json`, fijados antes de medir. Código:
`CerebroTasas(salida="logodds")`, condiciones `lo` y `d_lo` de `experiments/exp_necesidad.py`,
aprendiz `h3c_lo` de `experiments/exp_externo.py`; tests en `tests/test_logodds.py`.

- **Candidato (lo):** el default vigente con la salida que aprende con d = t − e y la tasa fijada en
  la calibración. Control (pc): el default vigente.
- **Calibración:** la tasa, en la grilla 0.03, 0.1 y 0.3, en las semillas piloto 100 a 119 de W4.
  Mayor anticipación media; empate dentro de 0.005, mayor vida media; regla del borde de un paso
  más hacia afuera, hasta dos.
- **Mundo y semillas:** W4, el mundo de evaluación, sin cambios. Son 272 semillas nuevas, de la 1426
  a la 1697, las mismas en todas las condiciones.
- **Criterios, en el orden del principio de prioridad** ([2.5](02-principios.md#25-plan-de-investigación-por-etapas)).
  Pasa al default si cumple los cuatro:
  1. aprendizaje: la anticipación de lo menos la de pc tiene IC 95 % > 0;
  2. velocidad: la mediana de Kaplan-Meier de la recuperación tras reglas nuevas es menor que
     1 000 pasos;
  3. vida: no inferior con el margen de necesidad 4, IC de lo − 0.9 pc > 0 y McNemar no
     significativo a favor de pc;
  4. estabilidad: el 95 % de las vidas estables, con el instrumento de necesidad 4.
- **Descriptivo:** energía de aprender y balance; anticipación y reaprendizaje por tipo de cambio;
  la etapa 4 con lo, contra la red sin plasticidad (c) y el reservorio con la salida en log-odds
  (d_lo); y W2, con las 33 semillas de 6.2.9 (610 a 642), contra las medianas viejas de 2 503 (b) y
  2 898 (pc).
- **Bancos externos, como medición:** h3c_lo en los tres bancos de la comparación 1, con la tasa
  elegida por la regla de la comparación 1 en las semillas piloto, semillas 0 a 9, pareadas con h3c.

**Calibración.** La tasa elegida es 0.1, en el interior de la grilla: anticipación 0.635, 0.857 y
0.757 con 0.03, 0.1 y 0.3, y vida media de 8 035, 21 598 y 12 088 pasos. Es la tasa del default, así
que lo difiere de pc solo en la regla de la salida.

**Resultado en W4** (272 semillas, de la 1426 a la 1697, las mismas en las cuatro condiciones).

| Condición | Vida media (pasos) | Llegan al horizonte | Anticipación | Tras una estación que vuelve | Tras reglas nuevas | Energía de aprender por paso | Balance neto por paso (6.15) |
|---|---|---|---|---|---|---|---|
| (lo) salida en log-odds | 18 767 | 71 | 0.827 | 0.890 | 0.672 | 3.65 × 10⁻⁴ | −1.84 × 10⁻⁴ |
| (pc) default anterior, salida de H3c | 11 175 | 9 | 0.640 | 0.693 | 0.467 | 3.88 × 10⁻⁴ | −3.87 × 10⁻⁴ |
| (d_lo) reservorio con salida en log-odds | 5 172 | 0 | 0.446 | 0.468 | 0.364 | 3.12 × 10⁻⁴ | −11.68 × 10⁻⁴ |
| (c) sin plasticidad | 4 260 | 0 | 0.253 | 0.254 | 0.251 | 0 | −20.52 × 10⁻⁴ |

Balance neto con la penalidad de las apuestas erradas, reconstruido de las vidas guardadas
([6.15](#615-auditoría-del-balance-de-energía)). La columna informada antes la excluía y daba +0.84,
+1.14, −2.24 y −8.19 × 10⁻⁴.

- **Criterio 1, aprendizaje: se cumple.** Anticipación lo − pc +0.187 (IC [0.172, 0.202]), mejor en
  251 de 272 semillas. Sube tanto tras una estación que vuelve (+0.196 [0.178, 0.214]) como tras
  reglas nuevas (+0.205 [0.185, 0.225]).
- **Criterio 2, velocidad: se cumple.** Recuperación tras reglas nuevas, mediana de Kaplan-Meier:

  | Condición | Estación que vuelve: pasos (previo → caída) | Reglas nuevas: pasos (previo → caída) |
  |---|---|---|
  | (lo) | 244 (0.89 → 0.82), 2 935 cambios | 609 (0.84 → 0.45), 884 cambios |
  | (pc), las mismas semillas | 318 (0.71 → 0.66), 1 621 cambios | 1 061 (0.66 → 0.34), 555 cambios |

  La mediana de lo es 609 pasos, debajo del umbral de 1 000. lo vuelve al 90 % de un acierto previo
  más alto (0.84 contra 0.66). Recupera antes del cambio siguiente el 62 % de los cambios a reglas
  nuevas, contra el 39 % de pc.
- **Criterio 3, vida: se cumple.** lo − 0.9 pc +8 709 (IC [7 418, 10 000]). La diferencia directa
  lo − pc es +7 592 (IC [6 257, 8 926]), 213 a 56 semillas. McNemar: 68 vidas en las que solo lo llega
  al horizonte, contra 6 en las que solo llega pc.
- **Criterio 4, estabilidad: se cumple.** Son estables 266 de 272 vidas (97.8 %), contra 272 de 272
  en pc. Las ocultas saturan más: en la última ventana, 0.104 contra 0.031.
- **Descriptivo.**
  - La energía de aprender por paso baja 2.3 × 10⁻⁵ (IC [1.6, 3.1] × 10⁻⁵), un 6 %. El hambre media
    baja de 0.30 a 0.19 y la compuerta abre la plasticidad con probabilidad media 0.72 contra 0.83.
  - El balance neto por paso sube 2.0 × 10⁻⁴ (IC [1.6, 2.4] × 10⁻⁴): lo paga la mitad de
    penalidades por apuestas erradas, 2.7 contra 5.0 × 10⁻⁴ por paso
    ([6.15](#615-auditoría-del-balance-de-energía)). Percibir cuesta un 8 % más (494 contra 458
    spikes esperados por paso), con más ocultas saturadas. El balance informado antes, sin la
    penalidad, bajaba 3.0 × 10⁻⁵, y esa diferencia era toda de percibir.
  - La etapa 4 se sostiene con lo: lo − c +14 507 pasos (IC [13 380, 15 634]), 270 a 2, y
    lo − d_lo +13 595 (IC [12 477, 14 713]), 259 a 13. Con la salida en log-odds, el reservorio
    anticipa 0.381 menos que la red que aprende en todas las capas.
- **W2, descriptivo** (las 33 semillas de 6.2.9, de la 610 a la 642, contra las vidas de 6.2.9):

  | Condición | Cambios medidos | Se recuperan antes del cambio siguiente | Mediana de Kaplan-Meier (pasos) | Acierto previo → caída |
  |---|---|---|---|---|
  | (lo) salida en log-odds | 148 | 114 (77 %) | 881 | 0.90 → 0.42 |
  | (b) siempre, 6.2.9 | 106 | 47 (44 %) | 2 503 | 0.69 → 0.33 |
  | (pc) default anterior, 6.2.9 | 99 | 42 (42 %) | 2 898 | 0.68 → 0.33 |

  lo vuelve a anticipar en un tercio del tiempo y recupera casi el doble de los cambios. Anticipa
  0.861, +0.214 sobre pc (IC [0.175, 0.252]), y vive 23 902 pasos de media, +8 046 (IC [4 661,
  11 431]). La tabla de pares de 6.2.9 sigue más rápida: 321 pasos.
- **Bancos externos, medición** (semillas 0 a 9, pareadas con h3c de la comparación 1). Tasas
  elegidas con la regla de la comparación 1 en las semillas piloto: 0.03 en `pmnist_agem` y 0.1 en
  `pmnist_hlop` y `smnist_mir`. Diferencias en puntos, IC 95 %:

  | Banco | Acierto final, h3c_lo y h3c (%) | Diferencia | Olvido, diferencia | Acierto en línea, h3c_lo y h3c (%) | Diferencia |
  |---|---|---|---|---|---|
  | `pmnist_agem` | 47.0 y 46.9 | +0.1 [−4.3, 4.4] | +11.3 [7.4, 15.2] | 87.3 y 68.1 | +19.2 [17.5, 20.8] |
  | `pmnist_hlop` | 56.8 y 70.3 | −13.5 [−17.8, −9.2] | +16.0 [11.3, 20.7] | 78.0 y 70.6 | +7.4 [6.6, 8.2] |
  | `smnist_mir` | 18.8 y 19.0 | −0.2 [−1.1, 0.8] | +1.7 [−1.8, 5.1] | 88.9 y 81.9 | +7.0 [5.5, 8.5] |
  | `pmnist_hlop` con la tasa 0.03 de h3c (diagnóstico posterior, no preinscrito) | 70.0 y 70.3 | −0.3 [−1.5, 1.0] | +2.8 [1.4, 4.2] | 80.3 y 70.6 | +9.7 [9.0, 10.5] |

  - En los tres bancos, la salida en log-odds aprende más rápido en una pasada. En `pmnist_agem`, la
    distancia con SGD en acierto en línea baja de 25.5 a 6.4 puntos (SGD: 93.7 %).
  - Olvida más: no tiene protección y aprende más. El acierto final no sube en ningún banco.
  - En `pmnist_hlop` cae 13.5 puntos con la tasa 0.1. Esa tasa la eligió el desempate de la
    calibración: en las 3 tareas de los pilotos, 0.03 y 0.1 empataban dentro de 0.005 (84.7 y
    84.5 %), y el desempate prefiere la que llega antes al criterio. Con la tasa de h3c, el acierto
    final empata y el acierto en línea sube 9.7 puntos. La pérdida viene de la tasa, no de la regla.

**Decisión.** La salida en log-odds cumple los cuatro criterios preinscritos y pasa al default:
`CerebroTasas(salida="logodds")`, con la tasa 0.1.

- **Regla 6 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas), por la pérdida en `pmnist_hlop`.** La
  pieza gana en el mundo de evaluación y pierde en un banco. El diagnóstico atribuye la pérdida a la
  tasa que eligió una calibración de 3 tareas, que no ve el olvido de 10; con la tasa de h3c no hay
  pérdida. En ese banco pierde la tasa, no la regla, y la pieza no se descarta.
- **Costo abierto.** La salida en log-odds olvida más en los bancos (+11.3 y +16.0 puntos de olvido
  en los permutados). W4 no mide el olvido de largo plazo
  ([6.10](#610-un-mundo-en-el-que-la-inteligencia-paga-w4-etapa-5-cuarta-prueba)), así que ese costo
  queda sin medir en el mundo. La salida de H3c sigue en el código (`salida="h3c"`), con tests.

Las condiciones viejas de `experiments/exp_necesidad.py` fijan la salida de H3c, así que sus
resultados se reproducen sin cambios.

**Test de evolución con el cerebro por defecto** (`tests/test_mundo.py`; metadato: 2026-12-21). Con
el default nuevo, la población chica del test se extinguía antes de reproducirse en la semilla 0.
Pasar a una semilla en la que se reproduce hacía depender el test del azar, así que se cambió por
uno que no depende de la extinción:

- la mecánica se fuerza: a un fundador se le paga la energía de reproducirse, y el mundo hace nacer
  al hijo. El test verifica que el balance queda cerrado, que el hijo tiene el cerebro por defecto
  con las mismas formas y pesos nuevos, que el genoma muta y que la generación sube;
- la dinámica se verifica en 4 semillas por sus invariantes, balance cerrado y conducta válida,
  que valen se extinga o no la población.

En esa configuración chica, de la semilla 0 a la 7, los nacimientos son 79 con la salida en log-odds
y 71 con la de H3c.

### 6.13 Sueño con repaso generativo: etapa 5, sexta prueba

Sexta prueba de la etapa 5. En MNIST dividido por clases, todo método sin repaso queda entre 15.6 y
19.3 % ([9.1](09-comparacion-externa.md#91-comparación-externa)), y la proyección no captura en ese banco. El relevamiento y
la elección están en [3.7](03-fundamentos-biologicos.md#37-sueño-y-reorganización). Criterios en
`results/externo/criterios_etapa5_sueno_1.json` (registrada ahí como cuarta prueba), fijados antes de calibrar y de medir (4aca20a), con
una enmienda antes de medir la combinación en los permutados (876df11). Hiperparámetros en
`results/externo/hiperparametros_etapa5_sueno_1.json` (cfb81a7) y resumen en
`results/externo/resumen_etapa5_sueno_1.json`. Código en `bioelastic/dendritas/repaso.py`, la red
del banco (`experiments/exp_externo.py`, `h3c_sueno`) y `tests/test_repaso.py`.

**Mecanismo.**

- **Hipocampo generativo.** Una asamblea por clase enseñada y por contexto. La clase es la del apical
  de salida que recibe la enseñanza. Cada asamblea aprende en vigilia, con reglas locales:
  - la media de su entrada, con tasa 1 / min(n, 1 000);
  - 12 neuronas de factores con la regla de CCIPCA ([Weng, Zhang y Hwang 2003](https://doi.org/10.1109/TPAMI.2003.1217609)):
    Hebb con olvido, y una inhibición lateral que le resta a la entrada lo que cada neurona ya
    explica. La dirección de cada neurona tiende a una componente principal y el tamaño de su
    sinapsis, a la varianza de esa componente.
  - No guarda ninguna entrada (test).
- **Reinstalación.** Generar es poner en la capa sensorial x = clip(μ + Σᵢ zᵢ √λᵢ eᵢ, 0, 1), con
  z ~ N(0, 1): un patrón nuevo de la distribución de la clase, no una copia.
- **Contexto.** Cada muestra con asamblea madura da su distancia normalizada |x − μ|² / D, que vale 1
  en promedio si el mundo no cambió. Si su media rápida (100 muestras) supera 1.5, se abre un
  contexto: las asambleas nuevas se forman aparte y las viejas quedan fijas, como el remapeo global.
- **Presión de sueño.** Suma el error de anticipación de cada muestra aprendida, el mismo del
  detector de g3. Con 10 clases, ese error no baja de 0.3: la presión crece con el tiempo despierto
  y más con la sorpresa. Al superar el umbral Θ, la red duerme y repasa r P muestras generadas, con
  la clase de la asamblea como enseñanza del apical de salida y la misma plasticidad H3c. Cada
  repaso disipa 1 / r de presión. Dormida, la red no tiene entrada sensorial ni detector de
  sorpresa, y no aprenden ni el hipocampo ni el circuito lateral.
- **Prioridad por debilidad.** La asamblea que se repasa se elige con probabilidad proporcional a su
  debilidad + 0.05. La debilidad es la media móvil del error de la corteza sobre sus repasos.
- **Equivalencia.** Sin sueños, la red es `h3c` bit a bit (test).

**Desarrollo** (semillas piloto 102 a 107, descriptivo; fijó la forma del mecanismo antes de la
preinscripción; acierto final medio en `smnist_mir`):

- **Factores.** Con 3 semillas, Θ 10 y r 16, sin prioridad: 12 factores 0.758, solo la media 0.761
  y 49 factores 0.744. Con prioridad, 12 factores 0.848 y solo la media 0.705.
- **Prioridad por debilidad.** De 0.758 a 0.848 con 3 semillas; 0.816 con 6.
- **Descartados:**
  - plasticidad de sueño solo en las salidas ya enseñadas: 0.738;
  - presión con la sorpresa por encima del piso del error: 0.739 con r 16 y 0.780 con r 32, con
    5.3 y 9.3 repasos por muestra, contra 0.816 con 8.0.
- **Saturación de H3c.** En el control con ejemplos crudos y r 4, en una semilla una salida queda en
  e ≈ 1 para toda entrada y el acierto cae a 0.10. Con e cerca de 1, la ganancia apical
  h = gain (1 − e) se anula, y la enseñanza no puede bajar esa salida. Es la saturación que resuelve
  la salida en log-odds ([3.9](03-fundamentos-biologicos.md#39-error-de-salida-en-el-dominio-log-odds)).

**Calibración** (semillas piloto 110 a 119, solo `smnist_mir`; acierto final medio y repasos por
muestra de vigilia):

| Θ | r 4 | r 8 | r 16 |
|---|---|---|---|
| 3 | 0.702 (2.4) | 0.700 (4.5) | 0.707 (8.9) |
| 10 | 0.712 (2.3) | 0.683 (4.4) | 0.759 (8.2) |
| 30 | 0.660 (2.1) | 0.748 (4.2) | **0.760** (8.2) |

Θ 30 y r 16 empatan con Θ 10 y r 16 dentro de 0.005, y ganan por menos repasos. Los permutados usan
los mismos valores.

**Medición en `smnist_mir`** (semillas 0 a 9; IC 95 %; diferencias pareadas contra `h3c`):

| Aprendiz | A, % | Diferencia, puntos | Gana | Olvido F | A justo después, % | En línea, % | Acierto final por tarea, % | Memoria |
|---|---|---|---|---|---|---|---|---|
| **`h3c_sueno`** | **75.0** [71.3, 78.6] | **+56.0** [52.2, 59.8] | 10 de 10 | 0.08 | 81.1 | 70.2 | 97.6, 86.1, 82.3, 85.6, 23.1 | 815 440 bytes: 101 930 valores en float64 (10 asambleas) |
| `h3c` | 19.0 [18.1, 19.9] | — | — | 0.96 | 95.9 | 81.9 | 1.4, 0.2, 2.0, 2.4, 88.8 | — |
| `h3c_er`: el mismo sueño con 50 ejemplos crudos por clase | 72.1 [62.9, 81.4] | +53.2 | 10 de 10 | 0.18 | 86.6 | 71.6 | 92.3, 78.1, 65.6, 73.2, 51.3 | 392 000 bytes: 500 imágenes en uint8 |
| `h3c_sueno_hlopn`: con la proyección | 77.3 [71.9, 82.6] | +58.3 | 10 de 10 | 0.07 | 82.8 | 70.7 | 97.3, 84.9, 82.6, 85.4, 36.1 | 815 440 bytes y los laterales |

- **Criterio principal: se cumple.** +56.0 puntos, IC [52.2, 59.8], 10 de 10. La semilla más baja da
  63.9 %.
- **Costo** (medias de las 10 semillas):
  - 8.3 repasos por muestra de vigilia, en 77 sueños por corrida;
  - CPU 7.1 s contra 2.1 s;
  - 7 045 spikes esperados por inferencia contra 5 253;
  - memoria: 10 asambleas de 13 vectores de 784 valores, más una distancia. Son 101 930 valores en
    float64, el tipo de la implementación: 815 440 bytes, contra los 392 000 bytes de las 500
    imágenes en uint8 de ER. El hipocampo usa 2.1 veces la memoria de ER (metadato: 2026-12-22;
    antes esta línea contaba el hipocampo en float32).
- **Distancia** (puntos de A):
  - contra los que guardan ejemplos, que usan menos de la mitad de los bytes del hipocampo:
    −7.1 debajo de ER (82.1 %), −12.6 debajo de ER-MIR (87.6 %) y −11.3 debajo de GEM (86.3 %);
  - sin ejemplos: −4.3 debajo de GEN (79.3 %) y −7.1 debajo de GEN-MIR (82.1 %);
  - techos de una pasada: −11.8 debajo del iid online publicado (86.8 %) y −6.2 debajo de `h3c` con
    la corriente barajada (81.2 %).
- **No guardar ejemplos no es el límite.** Con el mismo sueño, 50 ejemplos crudos por clase dan
  72.1 %: sueño − ejemplos +2.8 puntos, IC [−7.7, 13.4], 5 de 10. Una semilla con ejemplos cae a
  39.4 %.
- **Combinación con la proyección.** En 8 semillas no hay capturas y el resultado es el del sueño
  solo. En las 2 con una captura, sube 9.9 y 13.3 puntos: sueño con proyección − sueño +2.3,
  IC [−1.2, 5.9].

**Control de daño en los permutados** (semillas 0 a 9, los mismos Θ y r; diferencias pareadas
contra `h3c`):

| Banco | A de `h3c_sueno`, % | A de `h3c`, % | Diferencia, puntos | Gana | Olvido F | BWT, puntos | A justo después, % | En línea, % | Contextos abiertos | Repasos por muestra | CPU por corrida |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `pmnist_agem` | **80.9** [78.9, 82.8] | 46.9 | **+33.9** [30.8, 37.1] | 10 de 10 | 0.04 contra 0.37 | −0.8 contra −37.0 | 81.6 contra 81.8 | 70.9 contra 68.1 | 16, uno por cambio, en todas | 8.3 | 1 125 s contra 87 s |
| `pmnist_hlop` | **78.5** [76.7, 80.2] | 70.3 | **+8.2** [5.7, 10.7] | 9 de 10 | 0.02 contra 0.17 | +1.1 contra −17.5 | 77.5 contra 86.0 | 67.0 contra 70.6 | 9, uno por cambio, en todas | 9.2 | 698 s contra 66 s |

- **Control de daño: se cumple, y los permutados suben.** El límite inferior del IC es +30.8 puntos
  en `pmnist_agem` y +5.7 en `pmnist_hlop`, contra el margen de −2. En los dos, el olvido queda casi
  en cero (BWT −0.8 y +1.1 puntos).
- **El hipocampo separa los contextos sin aviso.** En todas las corridas abre un contexto por cambio
  de permutación y ninguno de más: 16 en `pmnist_agem` y 9 en `pmnist_hlop`. Cada contexto suma 10
  asambleas: 170 al final de `pmnist_agem`, 1 732 810 valores en float64, 13 862 480 bytes. A-GEM y
  GEM guardan 250 ejemplos por tarea en MNIST, según el orden de los bancos en el texto
  ([Chaudhry et al. 2019](https://arxiv.org/abs/1812.00420)): 4 250 en 17 tareas, 3 332 000 bytes en
  uint8. El hipocampo usa 4.2 veces esa memoria.
- **Distancia en `pmnist_agem`** (puntos de A): +12.6 sobre el EWC publicado (68.3 %), +11.3 sobre MAS
  (69.6 %), −4.8 debajo de RWALK (85.7 %), −8.2 debajo de A-GEM (89.1 %) y −8.6 debajo de GEM
  (89.5 %). Contra la proyección con necesidad, +7.7 [5.3, 10.2], 10 de 10. Contra EWC y SI locales,
  con gradiente y fronteras de tarea, −3.7 [−6.4, −1.0] y −6.4 [−8.5, −4.3].
- **Distancia en `pmnist_hlop`**: −16.7 debajo de HLOP (95.15 %), −13.0 debajo del EWC publicado
  (91.45 %) y +7.8 sobre el Baseline publicado (70.61 %). Contra la proyección con necesidad, −3.1
  [−4.8, −1.5], 0 de 10.

- **Combinación en los permutados** (enmienda 1: semillas 0 a 2; descriptiva). En `pmnist_agem`,
  77.0 %: −3.7 puntos contra el sueño solo en las mismas semillas (3 de 3 debajo) y +6.8 contra la
  proyección. En `pmnist_hlop`, 78.2 %: −2.0 contra el sueño solo y −3.3 contra la proyección. La
  combinación no supera a la mejor de las dos en ningún banco permutado. La CPU sube a 1 741 y 1 032 s por corrida.

**Diagnóstico posterior con la salida en log-odds** (no preinscrito; `h3c_lo_sueno`, semillas 0 a
9, `smnist_mir`). Desde [6.12](#612-error-de-salida-en-el-dominio-log-odds-prueba-formal), el default aprende la salida con d = t − e. El mismo sueño, con esa
salida y su tasa (0.1), da 79.0 % [73.8, 84.3], contra 18.8 % de `h3c_lo` (+60.2 [55.3, 65.1], 10
de 10) y 75.0 % del sueño con la salida de H3c (+4.1 [−3.2, 11.4], 6 de 10). La última tarea pasa de
23.1 a 92.8 %, y el acierto justo después de aprender, de 81.1 a 95.2 %. Las tareas viejas retienen
menos: olvido 0.20 contra 0.08. Hacen falta 6.2 repasos por muestra, contra 8.3. Queda 3.1 puntos
debajo de ER y de GEN-MIR y 0.3 debajo de GEN.

**Lectura.**

- **El olvido entre clases queda casi resuelto.** F baja de 0.96 a 0.08, y las cuatro primeras tareas
  terminan entre 82 y 98 %.
- **Lo que falta es aprender la última tarea.** Termina en 23.1 %. El repaso de las 8 clases viejas,
  con prioridad por debilidad, compite con la clase nueva: el acierto justo después de aprender baja
  de 95.9 a 81.1 % y el acierto en línea, de 81.9 a 70.2 %. La evaluación llega antes de que el sueño
  equilibre la tarea más reciente. Con la salida en log-odds, la última tarea llega a 92.8 %: buena
  parte de la pérdida era la saturación de la salida de H3c.
- **En los permutados, lo que queda es aprender dentro de cada tarea.** Con el olvido casi en cero, el
  acierto final queda cerca del de justo después de aprender (80.9 contra 81.6 % y 78.5 contra
  77.5 %). En `pmnist_hlop` el repaso de los contextos viejos le quita 8.5 puntos a lo que se aprende
  de la tarea nueva. La proyección rinde más ahí (81.6 %) y aprende más dentro de cada tarea (85.2 %
  justo después). En `pmnist_agem`, con 17 tareas, el sueño la supera.
- **El hipocampo generativo es la pieza nueva que gana en los tres bancos.** Es la primera de la etapa
  5 que saca al dividido por clases del piso, y lo hace sin guardar ejemplos, con reglas locales y sin
  aviso de cambio de tarea.
- **Costo.** El sueño multiplica la CPU por 3 en el dividido y por 10 a 13 en los permutados: 8 a 9
  repasos por muestra de vigilia. La memoria crece con los contextos: 10 asambleas por contexto.

**Decisión, con la regla fijada.** Se cumplen el criterio principal y el control de daño. El sueño
con repaso generativo queda en el código como candidato fuera del default (`RedTasas(sueno=None)` por
defecto), con sus tests, para la prueba en el mundo W4 cuando exista.

**Paso siguiente propuesto.**

- Medir el sueño en W4, el mundo de evaluación ([6.10](#610-un-mundo-en-el-que-la-inteligencia-paga-w4-etapa-5-cuarta-prueba)), contra el default con la
  salida en log-odds ([6.12](#612-error-de-salida-en-el-dominio-log-odds-prueba-formal)). La conexión con `CerebroTasas` y lo que el sueño cuesta en el mundo,
  pasos sin actuar y energía de los repasos, se fijan con esa prueba.
- Preinscribir el sueño con la salida en log-odds del default en los tres bancos: en el diagnóstico
  posterior aprende la tarea reciente y retiene menos las viejas.
- Bajar el costo: el repaso por muestra que hace falta cuando el error es bajo.

### 6.14 Velocidad propia por modo, local: prueba formal

**Problema.** Con la salida en log-odds, el acierto en línea de una pasada sigue lejos de SGD en el
permutado de HLOP (78.0 contra 92.9 %), y el olvido creció
([6.12](#612-error-de-salida-en-el-dominio-log-odds-prueba-formal)). En la exploración de
[8.5](08-trabajo-en-curso.md#85-líneas-exploratorias-cambios-de-dominio), la velocidad por modo idealizada, con álgebra
exacta, sumada a la salida en log-odds, subió el acierto en línea del MNIST permutado corto 20.4
puntos. Esta prueba mide una versión local, sin aviso de cambio de tarea.

**Mecanismo** (`bioelastic/dendritas/modos.py`). En la entrada x = [e, 1] de cada capa plástica:

- el circuito lateral de la proyección ortogonal hebbiana, que acá nunca consolida, aprende con la
  regla de Sanger las primeras k = n/4 componentes principales de x, sin aviso de tarea;
- sus salidas son desinfladas, como en la inhibición lateral ordenada de Sanger: cada neurona
  lateral responde a lo que las anteriores no explican;
- cada neurona lateral lleva la media móvil de su actividad al cuadrado, λᵢ, la varianza de su modo.
  El circuito lleva la de la potencia de la entrada, de la que sale el autovalor medio m;
- la traza de la plasticidad frena los modos fuertes: x̂ = x − Σᵢ (1 − gᵢ) yᵢ uᵢ, con
  gᵢ = mín(1, (1 + ε) m / (λᵢ + ε m)) y ε 0.3. Un modo con varianza mucho mayor que la media aprende
  con ganancia ~ m/λᵢ, como en la versión idealizada; los demás no cambian. La traza nunca se
  amplifica, y la tasa de aprendizaje, calibrada, fija la escala;
- la propagación hacia adelante no cambia. Los spikes y las sinapsis laterales se cobran en el mundo.

En la exploración se probó primero la ganancia completa de la versión idealizada, con los modos no
representados amplificados: con el circuito aprendiendo mientras la red cambia, divergía. Frenar
solo los modos fuertes es la forma estable.

**Base biológica.**

- Medido: la plasticidad hebbiana en las sinapsis excitatorias y, en parte, en las inhibitorias
  dependiente de la coincidencia de actividad (tabla de [3.8](03-fundamentos-biologicos.md#38-consolidación-contra-la-interferencia)).
- Resultado matemático, no medido en el tejido: que un circuito lateral hebbiano con inhibición
  ordenada extraiga las componentes principales en orden (Oja, Sanger), y que en la base propia el
  aprendizaje se desacople en modos ([Saxe, McClelland y Ganguli 2013](https://arxiv.org/abs/1312.6120)).
- Propuesta, sin medición: que un circuito lateral modifique la traza presináptica de la
  plasticidad, la misma suposición de la proyección ortogonal hebbiana (3.8), acá con ganancias
  continuas en lugar de 0 o 1; y que cada neurona lateral lleve la varianza de su modo y la compare
  con la potencia media de la entrada.
- Simplificaciones de cálculo: las salidas desinfladas se calculan en forma cerrada con una
  resolución triangular, equivalente al circuito secuencial; las medias móviles, en lotes.

**Preinscripción** (metadato: 2026-12-21). Criterios en `results/externo/criterios_modos.json` y
`results/mundo/criterios_necesidad_vm.json`, fijados antes de medir; tests en `tests/test_modos.py`.

- **Bancos:** los tres de la comparación 1, semillas 0 a 9. Candidato `h3c_lo_vm`; control `h3c_lo`,
  el default vigente. Los dos se calibran igual, con la secuencia completa de tareas en las semillas
  piloto 100 y 101: mayor acierto en línea entre las tasas cuyo acierto final queda a menos de 2
  puntos del mejor de la grilla, con la regla del borde. ε queda fijo en 0.3 por presupuesto.
- **Criterio en bancos:** acierto en línea mayor que el del control, IC 95 % > 0, en los dos
  permutados; y acierto final no inferior con margen de 2 puntos, IC > −0.02, en los tres bancos.
- **Si gana en bancos, W4:** 272 semillas nuevas, de la 1970 a la 2241, contra el default vigente
  (lo), con la tasa calibrada en las semillas piloto 100 a 119. La enmienda 1, antes de correr
  ninguna vida, movió las semillas desde la 1698: el rango 1698 a 1969 quedó reservado para otra
  prueba.
  - No inferioridad con los márgenes de necesidad 4: vida (vm − 0.9 lo, IC > 0, y McNemar), anticipación
    (0.03), balance (10⁻⁵) y estabilidad (95 %).
  - Ganancia, en el primer nivel del principio de prioridad que no empate: anticipación; si empata,
    velocidad de reaprendizaje tras reglas nuevas (IC por bootstrap de la diferencia de medianas);
    si empata, energía de aprender. Pasa al default con la no inferioridad y la ganancia.
- **Combinación con la proyección:** estaba preinscrita como descriptiva. La enmienda 1, antes de
  correrla, la quitó de esta prueba: pasa a ser una prueba formal propia, para no mezclar causas.

**Calibración en los bancos** (secuencia completa, semillas piloto 100 y 101). La regla elige tasas
más bajas que la calibración con 3 tareas, porque con la secuencia completa ve el olvido:

| Banco | Tasa de h3c_lo | Tasa de h3c_lo_vm |
|---|---|---|
| `pmnist_agem` | 0.003 | 0.01 |
| `pmnist_hlop` | 0.01 | 0.1 |
| `smnist_mir` | 0.1 | 0.03 |

**Resultado en los bancos** (semillas 0 a 9, pareadas; diferencias en puntos, IC 95 %):

| Banco | Acierto en línea, vm y control (%) | Diferencia | Acierto final, vm y control (%) | Diferencia | Olvido, diferencia | Spikes por inferencia, vm y control |
|---|---|---|---|---|---|---|
| `pmnist_agem` | 80.5 y 75.6 | +5.0 [4.8, 5.2] | 63.3 y 62.8 | +0.5 [−0.7, 1.7] | +1.2 [−0.1, 2.5] | 2 569 y 5 027 |
| `pmnist_hlop` | 84.9 y 71.5 | +13.5 [13.3, 13.7] | 72.1 y 71.9 | +0.2 [−1.3, 1.6] | +6.4 [4.7, 8.1] | 7 266 y 12 476 |
| `smnist_mir` | 42.1 y 88.9 | −46.8 [−48.7, −45.0] | 37.5 y 18.8 | +18.7 [16.4, 21.1] | −42.5 [−45.9, −39.1] | 3 812 y 5 419 |

- **Criterio en bancos: se cumple.** El acierto en línea sube en los dos permutados con IC > 0, y el
  acierto final no es inferior en ninguno de los tres: el límite inferior más bajo es −1.3 puntos,
  dentro del margen de 2.
- En el permutado de HLOP, la red aprende cada tarea más rápido (llega al criterio con 39 730
  imágenes de media contra 61 000) y olvida más; el acierto final empata.
- En el dividido por clases, el acierto final se duplica, de 18.8 a 37.5 %: el olvido baja de 97.9 a
  55.3 %. El costo es aprender lento dentro de cada tarea: la tasa que eligió la regla (0.03) es la
  única que dejaba el acierto final cerca del mejor, y con ella el acierto en línea cae a 42.1 %. Ese
  banco no tenía criterio de acierto en línea.
- Los spikes por inferencia bajan entre 30 y 49 %: frenar los modos fuertes deja la actividad de las
  ocultas más baja. El costo del circuito lateral no está en esa cuenta.

**Calibración en W4** (semillas piloto 100 a 119): la tasa elegida es 0.3, en el interior de lo
probado. Anticipación 0.709, 0.923, 0.952 y 0.889 con 0.03, 0.1, 0.3 y 0.9; vida media 13 027,
26 847, 29 654 y 24 396 pasos.

**Resultado en W4** (272 semillas, de la 1970 a la 2241, las mismas en las dos condiciones). El
balance es el corregido por la auditoría de [6.15](#615-auditoría-del-balance-de-energía), con la
penalidad de la apuesta errada (ver la corrección de medición, abajo):

| Condición | Vida media (pasos) | Llegan al horizonte | Anticipación | Tras una estación que vuelve | Tras reglas nuevas | Energía de aprender por paso | Balance por paso, con la penalidad |
|---|---|---|---|---|---|---|---|
| (vm) velocidad por modo, tasa 0.3 | 28 794 | 240 | 0.952 | +0.092 sobre lo | +0.206 sobre lo | 3.9 × 10⁻⁴ | −0.34 × 10⁻⁴ |
| (lo) default anterior, tasa 0.1 | 18 807 | 81 | 0.830 | — | — | 3.6 × 10⁻⁴ | −1.87 × 10⁻⁴ |

- **No inferioridad, con los márgenes de necesidad 4:**
  - vida: se cumple. vm − 0.9 lo +11 867 (IC [10 740, 12 995]); vm − lo +9 986 (IC [8 756,
    11 217]), 184 a 18 semillas. McNemar: 170 vidas en las que solo vm llega al horizonte, contra 11;
  - anticipación: se cumple, +0.123 (IC [0.112, 0.134]), mejor en 266 de 272 semillas;
  - balance por paso: se cumple con la métrica corregida. Con el libro de energía, vm − lo
    +1.54 × 10⁻⁴ (IC [1.32, 1.75] × 10⁻⁴), sobre el margen de −10⁻⁵; la reconstrucción con las
    vidas guardadas daba +1.52 × 10⁻⁴ (IC [1.31, 1.73] × 10⁻⁴);
  - estabilidad: se cumple, 272 de 272 vidas estables, contra 264 de 272 en lo. Las ocultas saturan
    menos: 0.066 contra 0.107 en la última ventana.
- **Ganancia:** en el primer nivel, la anticipación (IC > 0). La recuperación tras reglas nuevas
  también es más rápida: mediana de Kaplan-Meier de 336 pasos contra 597 (IC por bootstrap de la
  diferencia [−282, −226]), con 1 161 de 1 338 cambios recuperados contra 547 de 852. Tras una
  estación que vuelve, 221 contra 247.
- **Energía.** El circuito lateral cuesta 75 spikes esperados por paso, 7.5 × 10⁻⁵ de energía con el
  precio de 10⁻⁶ por spike, y la energía de aprender sube 3 × 10⁻⁵ por paso (IC [2, 4] × 10⁻⁵). Al
  anticipar mejor, vm erra menos apuestas: paga 0.77 × 10⁻⁴ de penalidad por paso, contra
  2.67 × 10⁻⁴ de lo, y esa diferencia supera el costo del circuito.

**Corrección de medición del balance** (metadato: 2026-12-21; `correccion_de_medicion_1` en
`results/mundo/criterios_necesidad_vm.json`).

- La primera lectura de este resultado aplicó el criterio del balance con la fórmula anterior a la
  auditoría, (ingreso − gasto) / vida, que omitía la penalidad de la apuesta errada de W4 y el daño.
  Con ella, vm − lo daba −3.8 × 10⁻⁵ (IC [−4.8, −2.8] × 10⁻⁵), fuera del margen, y la decisión
  había sido que no pasaba al default.
- Se corrige la métrica, no el criterio: la no inferioridad del balance y su margen de 10⁻⁵ quedan
  iguales.
- La decisión usa el balance con la penalidad reconstruida de la auditoría, con las vidas guardadas
  (`results/mundo/necesidad_vm/sin_libro/`, veredicto en `nvm_veredicto_reconstruido.json`). La
  reconstrucción toma la penalidad como apuestas erradas × 0.04, una cota superior, y no incluye el
  daño. En los pilotos con el libro exacto, su error por vida es de 0.8 × 10⁻⁵ de media y como
  máximo 2.8 × 10⁻⁵, chico frente al límite inferior del IC, +1.31 × 10⁻⁴.
- Confirmación con el libro de energía por agente: las 544 vidas se volvieron a correr con el libro
  activado (`nvm_veredicto.json`). El libro no cambia la dinámica: las 544 coinciden con las
  guardadas en vida, anticipación y apuestas. El balance neto exacto da vm − lo +1.54 × 10⁻⁴ (IC
  [1.32, 1.75] × 10⁻⁴), con la penalidad de 0.77 contra 2.67 × 10⁻⁴ por paso y el daño de 0.09
  contra 0.11 × 10⁻⁴. Confirma la decisión.

**Decisión.** Con el balance corregido, la velocidad por modo cumple los cuatro criterios de no
inferioridad y gana en anticipación: pasa al default. `CerebroTasas` usa por defecto `modos=0.3` y la
tasa 0.3, con la salida en log-odds. Las condiciones viejas de `experiments/exp_necesidad.py` fijan
`modos=0`, así que sus resultados se reproducen sin cambios. La salida sin modos sigue disponible
(`modos=0`), con tests.

- En los bancos, `h3c_lo_vm` olvida más en el permutado de HLOP (+6.4 puntos) con el acierto final
  empatado, y en el dividido por clases aprende lento dentro de cada tarea con la tasa que eligió la
  regla. Son costos abiertos, que W4 no mide.

### 6.15 Auditoría del balance de energía

**Problema** (metadato: 2026-12-21). En W4, el balance de energía por paso informado salía positivo
para condiciones que mueren en la mayoría de las vidas: +1.1 × 10⁻⁴ para el default de 6.10, que
muere en 268 de 272 vidas, y +0.84 × 10⁻⁴ para lo, que muere en 201 de 272. Una vida que termina sin
energía no puede tener balance positivo si el balance cuenta todo lo que entra y sale. Código:
`auditar_balance` de `experiments/exp_necesidad.py`; resultados en
`results/mundo/necesidad_e5f/auditoria_balance.json`.

**Verificación.** Las cifras de 6.10 y 6.12 coinciden con las vidas guardadas en
`results/mundo/necesidad_e5d/` y `results/mundo/necesidad_lo/`: +1.10, +0.58, −1.68 y −8.18 × 10⁻⁴,
y +0.84, +1.14, −2.24 y −8.19 × 10⁻⁴.

**Cómo se calculaba.** En cada vida, (ingreso de las apuestas acertadas − gasto registrado) / pasos
vividos; la tabla daba la media de esas tasas entre las vidas. El gasto registrado es el que el mundo
cobra en cada paso: basal, actos, spikes y sinapsis.

**Hipótesis** (vidas de 6.12; por paso):

| Hipótesis | Resultado | Medida |
|---|---|---|
| (a) Excluye la penalidad de la apuesta errada o el costo basal | **Es la causa.** El basal está incluido. La penalidad de W4 no: el mundo la descuenta de E directamente, sin pasar por el gasto. Tampoco entraba el daño de las amenazas | Penalidad: 2.7 × 10⁻⁴ en lo y 5.0 × 10⁻⁴ en pc, más que el balance informado. Con ella, el balance pasa a −1.84 y −3.87 × 10⁻⁴. Daño: 0.9 a 1.0 × 10⁻⁵ (pilotos) |
| (b) Se calcula sobre E recortado al techo E_max, o incluye el subsidio de la crianza | Descartada: se calcula con flujos, no con E, y no incluye la ración de la crianza | El recorte al techo es 0.8 × 10⁻⁵ en lo y 1.0 × 10⁻⁵ en pc (pilotos) |
| (c) Media de tasas por vida en lugar de tasa global | No invierte el signo. La tasa global pesa más las vidas largas y queda menos negativa | lo, informado: media +0.84, global +1.01 × 10⁻⁴; con la penalidad: media −1.84, global −1.07 × 10⁻⁴ |
| (d) Una parte viene de la diferencia de spikes de percepción | Explica toda la diferencia lo − pc del balance informado, −3.0 × 10⁻⁵ | Percibir +3.7 × 10⁻⁵, aprender −2.3 × 10⁻⁵, actos +1.8 × 10⁻⁵ e ingreso +0.1 × 10⁻⁵ |

**Corrección.**

- El mundo lleva un libro de energía por agente, `Mundo.flujos`: lo inicial, el subsidio, el
  ingreso, el gasto pagado, la penalidad, el daño, el recorte al techo, lo que pasa a las crías y lo
  que se pierde al morir. No cambia la dinámica: las vidas de lo y pc de las semillas 1426 y 1427 se
  reproducen igual.
- `tests/test_balance.py` verifica el invariante. En cada paso, el contenido de energía de cada
  agente, E más los pagos en liquidación, es la suma de sus flujos. Por lo tanto, E_final − E_inicial
  de una vida es igual a la suma de sus flujos.
- `balance_por_paso` pasa a ser el neto: (ingreso − gasto − penalidad − daño) / vida, sin el subsidio
  ni el recorte. El anterior queda como `balance_sin_penalidad_por_paso`. Se informan además el
  balance total después del destete, con el recorte, y la tasa global.

**Balance auditado en W4** (20 vidas piloto, semillas 100 a 119, con el libro; × 10⁻⁴ por paso). lo
es el default de 6.12, sin la velocidad por modo que el default suma desde 6.14:

| Condición | Mueren | Sin penalidad (fórmula anterior) | Neto sin recortar, media por vida | Neto, tasa global | Total después del destete, media por vida | Total después del destete, tasa global |
|---|---|---|---|---|---|---|
| (lo) default de 6.12 | 14 de 20 | +0.83 | −1.53 | −0.86 | −1.80 | −0.31 |
| (pc) salida de H3c | 19 de 20 | +1.55 | −2.71 | −1.91 | −3.37 | −0.65 |

- Las vidas que llegan al horizonte quedan en balance cero después del destete: −0.3 × 10⁻⁵ por
  paso en las 6 de lo. Las que mueren pierden 2.6 × 10⁻⁴ por paso.
- En las 272 vidas de 6.12, guardadas sin el libro, la penalidad se reconstruye como apuestas
  erradas × 0.04. La reconstrucción no ve el daño: en los pilotos queda 0.8 a 0.9 × 10⁻⁵ por encima
  del libro, con un máximo de 2.8 × 10⁻⁵.

**Qué resultados dependían de la fórmula anterior.**

- **Criterio 2 de la etapa 4** (necesidad 4 a 6, en W2). W2 no tiene penalidad, así que la fórmula
  omitía solo el daño. Con el neto que da el contenido final de cada vida, pc − c pasa de +7.46 a
  +7.40 × 10⁻⁴ (IC [7.10, 7.71] × 10⁻⁴) y pc − d_pc de +1.09 a +1.13 × 10⁻⁴ (IC [0.92, 1.33] × 10⁻⁴).
  El criterio se sostiene.
- **6.10 y 6.12, en W4.** El balance era descriptivo; las tablas quedan corregidas.
  - Las diferencias de la etapa 4 crecen: pc − c +16.6 y pc − d_pc +6.5 × 10⁻⁴ en 6.10, y lo − c
    +18.7 y lo − d_lo +9.8 × 10⁻⁴ en 6.12.
  - Se invierte una lectura de 6.12: el balance de lo − pc no baja 3.0 × 10⁻⁵, sino que sube
    2.0 × 10⁻⁴ (IC [1.6, 2.4] × 10⁻⁴).
  - En 6.10, hl − pc da −0.7 × 10⁻⁴ en lugar de −0.5.
- **6.9, validación de W3.** W3 no tiene penalidad; la fórmula omitía solo el daño.
- **6.14, velocidad por modo en W4.** Su criterio del balance se aplicó con la fórmula anterior:
  vm − lo −3.8 × 10⁻⁵ (IC [−4.8, −2.8] × 10⁻⁵). Con la penalidad reconstruida da +1.5 × 10⁻⁴
  (IC [1.3, 1.7] × 10⁻⁴): vm paga 0.8 × 10⁻⁴ de penalidad por paso contra 2.7 × 10⁻⁴ de lo. La
  revisión de su decisión está en 6.14: con la métrica corregida cumple y pasa al default.

### 6.16 Proyección con necesidad y salida en log-odds: etapa 5, séptima prueba

**Hipótesis** (metadato: 2026-12-21). La proyección con necesidad (`h3c_hlopn`,
[6.9](#69-proyección-con-necesidad-y-mundo-con-recurrencia-etapa-5-tercera-prueba)) casi resolvió el
olvido en `pmnist_hlop`, pero aprende lento en una pasada. La salida en log-odds (`h3c_lo`,
[6.12](#612-error-de-salida-en-el-dominio-log-odds-prueba-formal)) aprende rápido, pero olvida más.
Juntas deberían subir el acierto final A en los dos permutados más que cada pieza sola.

**Preinscripción.** Criterios en `results/externo/criterios_etapa5_lo_hlopn.json`, fijados antes de
calibrar (e482575); el archivo la llama sexta prueba, número que tomó el sueño
([6.13](#613-sueño-con-repaso-generativo-etapa-5-sexta-prueba)). Hiperparámetros y chequeo del
disparador en `results/externo/hiperparametros_etapa5_lo_hlopn.json`, fijados antes de medir
(b9c5575). Resumen en `results/externo/resumen_etapa5_lo_hlopn.json`.

- **Modelo,** `h3c_lo_hlopn`: la salida aprende con d = t − e y las ocultas con H3c y la proyección
  con necesidad. El detector y la novedad sensorial son los de la tercera prueba. Antes de la
  primera captura es `h3c_lo` bit a bit (test).
- **Calibración:** semillas piloto 100 y 101 con la secuencia completa de tareas.
  - Grilla: η 0.01, 0.03 y 0.1, por τ 0.70, 0.80, 0.90 y 0.95.
  - Regla del borde de un paso: η 0.003 o 0.3, y τ 0.60 o 0.98.
  - Se elige el mayor A. Si hay empate dentro de 0.005, el menor τ; si sigue, el mayor acierto en
    línea.
- **Chequeo del disparador, antes de medir:** falla si alguna corrida piloto da 0 capturas o más
  del doble de los cambios de tarea.
- **Medición:** semillas 0 a 9, pareadas con `h3c`, `h3c_hlopn` y `h3c_lo` con la tasa 0.03.
  `smnist_mir` es control descriptivo, sin calibrar: η 0.1 y τ 0.70.
- **Contra qué se mide.** `h3c_lo` es la red del default de 6.12 en los bancos. La velocidad por
  modo (`h3c_lo_vm`), que el default suma desde 6.14, no entra en esta prueba.
- **Criterios, se exigen los tres en los dos permutados:**
  1. supera a `h3c_hlopn`: IC 95 % pareado de A > 0 y gana en al menos 8 de 10 semillas;
  2. supera a `h3c_lo`: IC de A > 0, gana en 10 de 10 y tiene menos olvido (IC de F < 0);
  3. control de daño: el acierto en línea de la primera tarea no cae más de 2 puntos contra
     `h3c_lo` (límite inferior del IC > −2).

**Calibración** (A final medio de los pilotos, en %; entre paréntesis, capturas por corrida):

| Banco | η | τ 0.60 | τ 0.70 | τ 0.80 | τ 0.90 | τ 0.95 | τ 0.98 |
|---|---|---|---|---|---|---|---|
| `pmnist_agem` | 0.003 | — | 76.4 (16) | — | — | — | — |
| `pmnist_agem` | 0.01 | 75.6 (16) | **77.8** (16) | 77.4 (16) | 75.1 (16) | 68.4 (11) | — |
| `pmnist_agem` | 0.03 | — | 41.3 (25, 21) | 48.0 (21, 14) | 62.1 (19) | 59.4 (11, 9) | — |
| `pmnist_agem` | 0.1 | — | 36.4 (40, 20) | 37.0 (21, 8) | 31.6 (5, 8) | 37.8 (11, 8) | — |
| `pmnist_hlop` | 0.01 | — | 78.7 (9) | 78.8 (9) | 78.5 (9) | 75.9 (8) | — |
| `pmnist_hlop` | 0.03 | — | 82.1 (9) | 82.7 (9) | 84.1 (9) | 83.5 (9) | — |
| `pmnist_hlop` | 0.1 | — | 76.5 (12, 10) | 78.5 (12, 13) | 85.1 (10, 9) | **86.3** (9) | 80.7 (5) |
| `pmnist_hlop` | 0.3 | — | — | — | — | 84.8 (12, 10) | — |

- **Elegidos:** η 0.01 y τ 0.70 en `pmnist_agem`; η 0.1 y τ 0.95 en `pmnist_hlop`. La regla del
  borde probó η 0.003 y τ 0.60 en el primero, y η 0.3 y τ 0.98 en el segundo; ninguno ganó.
- **Disparador: no falla.** Con la configuración elegida hubo 16 capturas por corrida en
  `pmnist_agem` y 9 en `pmnist_hlop`, una por cambio.
- **En `pmnist_agem`, η ≥ 0.03 hunde el acierto final** (31.6 a 62.1 %) con acierto en línea alto
  (79 a 88 %). Las capturas se desvían de los cambios en las dos direcciones: hasta 40 por corrida
  con τ bajo, y hasta 5 con τ alto.

**Medición** (semillas 0 a 9; A, olvido F y acierto en línea en %; diferencias pareadas con IC 95 %):

| Banco | A de `h3c_lo_hlopn` | A de `h3c_hlopn` | A de `h3c_lo` (0.03) | Contra `h3c_hlopn` | Contra `h3c_lo` | F: `lo_hlopn`, `hlopn` y `lo` | A justo después de aprender | Acierto en línea | En línea, 1.ª tarea, contra `h3c_lo` |
|---|---|---|---|---|---|---|---|---|---|
| `pmnist_agem` | **76.7** [75.7, 77.6] | 73.1 | 47.0 | +3.5 [0.7, 6.3], 9 de 10 | +29.6 [26.9, 32.4], 10 de 10 | 14.7, 17.9 y 48.3 | 90.5 contra 90.0 y 92.5 | 83.3 contra 77.5 y 87.3 | **−6.0** [−6.2, −5.8] |
| `pmnist_hlop` | **86.0** [85.8, 86.2] | 81.6 | 70.0 | +4.4 [4.0, 4.8], 10 de 10 | +16.0 [14.1, 17.9], 10 de 10 | 4.6, 4.1 y 20.3 | 90.1 contra 85.2 y 88.3 | 83.2 contra 67.9 y 80.3 | +3.5 [3.2, 3.7] |
| `smnist_mir` | 19.7 [17.6, 21.7] | — | 18.8 | — | +0.9 [−1.1, 2.8]; 9 semillas sin capturas, idénticas a `h3c_lo` | 96.7 y 97.9 (`lo`) | 97.0 contra 97.1 | 88.5 contra 88.9 | 0.0 |

- **Criterio 1, supera a `h3c_hlopn`: se cumple** en los dos permutados.
- **Criterio 2, supera a `h3c_lo`: se cumple** en los dos, con menos olvido: F −33.7 [−36.6, −30.7]
  y −15.7 [−17.8, −13.6] puntos.
- **Criterio 3, control de daño: falla en `pmnist_agem`.** La primera tarea se aprende 6.0 puntos
  peor en línea que con `h3c_lo`. Antes de la primera captura la red es `h3c_lo`, y en la primera
  tarea no hubo capturas en ninguna semilla, así que la diferencia es toda de la tasa: 0.01 contra
  0.03. En `pmnist_hlop` se cumple: +3.5.
- **Veredicto, con la regla fijada: no gana.** No reemplaza a `h3c_hlopn` como candidata de bancos.
  No se ajustó nada sobre las semillas 0 a 9. Queda registrado en la
  [sección 7](07-resultados-negativos.md#7-registro-de-resultados-negativos).
- **Disparador en la medición:** 16.1 capturas por corrida en `pmnist_agem`, con 16 cambios, y 9.0
  en `pmnist_hlop`, con 9. En `smnist_mir`, 0.1: el cambio de par de dígitos no da novedad.
- **Costo** (medias de las 10 semillas):

| Banco | Neuronas laterales consolidadas al final, por capa (entrada) | Spikes laterales por muestra aprendida | Spikes por inferencia de la red | CPU por corrida |
|---|---|---|---|---|
| `pmnist_agem` | 166 (785), 16 (257) y 1 (257) | 417, contra 425 de `h3c_hlopn` | 3 950, contra 3 939 y 5 336 de `h3c_lo` | 234 s, contra 218 s y 92 s |
| `pmnist_hlop` | 605 (785), 332 (801) y 60 (801) | 738, contra 552 | 10 025, contra 9 372 y 13 723 | 164 s, contra 142 s y 60 s |

- **Distancia** (puntos de A):
  - `pmnist_agem`: −7.9 [−10.0, −5.8] contra EWC local y −10.7 [−12.0, −9.3] contra SI local.
    Contra lo publicado: +8.3 sobre EWC (68.3 %) y +7.0 sobre MAS; −12.5 debajo de A-GEM (89.1 %).
  - `pmnist_hlop`: −4.2 [−4.7, −3.6] contra EWC local y −5.8 [−6.3, −5.3] contra SI local; +1.3
    [0.7, 2.0] sobre SGD sin protección. Contra HLOP en su protocolo, −9.2 (95.15 %), antes −13.6.
    BWT −4.6 contra −1.30 de HLOP.
- **Lectura.**
  - Las dos piezas se suman en `pmnist_hlop`. La salida en log-odds sube lo que se aprende en una
    pasada (90.1 % justo después de aprender, contra 85.2 %) y la proyección retiene casi todo (F
    4.6). Es el mejor acierto final del proyecto en ese banco: 86.0 %, contra 81.6 % de
    `h3c_hlopn` y 78.5 % del sueño.
  - En `pmnist_agem` la suma es chica (+3.5) y tiene un costo: la tasa que protege es lenta. Con la
    tasa de `h3c_lo` el aprendizaje rápido dispara sorpresas a mitad de tarea, y las capturas
    consolidan la tarea en curso o se pierden.

**Diagnóstico de la energía residual y la saturación** (semilla piloto 100, la secuencia completa;
`diag_lohl` de `experiments/exp_externo.py`, archivos `dx7_*` en `results/externo/<banco>/`). Al final
de cada tarea se mide, en cada capa plástica, la fracción de la energía de la entrada que queda fuera
del subespacio consolidado, |x − MᵀMx|² / |x|², sobre el test de las tareas vistas y de la siguiente,
y la fracción de ocultas saturadas o apagadas. Las corridas reproducen las de la calibración.

| Banco y aprendiz | A | Consolidadas al final, capas 1, 2 y 3 | Residuo de las tareas viejas, capas 1, 2 y 3 | Residuo de la tarea siguiente, capas 1, 2 y 3 | Ocultas saturadas, capas 1 y 2 |
|---|---|---|---|---|---|
| `pmnist_hlop`, `h3c_lo_hlopn` (η 0.1, τ 0.95) | 86.3 | 605, 334 y 61 | 0.05, 0.05 y 0.05 | 0.50, 0.32 y 0.21 | 0.000 y 0.004 |
| `pmnist_hlop`, `h3c_hlopn` (η 0.03, τ 0.9) | 81.3 | 439, 158 y 15 | 0.11, 0.10 y 0.09 | 0.62, 0.39 y 0.24 | 0.000 y 0.002 |
| `pmnist_agem`, `h3c_lo_hlopn` (η 0.01, τ 0.7) | 77.1 | 149, 16 y 1 | 0.28, 0.22 y 0.21 | 0.79, 0.35 y 0.24 | 0.000 y 0.019 |
| `pmnist_agem`, `h3c_hlopn` (η 0.03, τ 0.7) | 75.7 | 150, 16 y 1 | 0.28, 0.23 y 0.23 | 0.79, 0.35 y 0.24 | 0.000 y 0.020 |
| `pmnist_agem`, `h3c_lo_hlopn` (η 0.03, τ 0.7) | 38.6 | 605, 69 y 1 | 0.19, 0.26 y 0.24 | 0.20, 0.27 y 0.22 | 0.000 y 0.016 |

- **Saturación: no es el problema en los bancos.** A lo sumo el 2 % de las ocultas de la capa 2,
  contra el 17 % en W4 (8.1).
- **Energía residual.** Con τ 0.7, en las capas 2 y 3 se consolidan 16 y 1 neuronas: la dirección
  dominante, la media de la actividad, explica casi toda la energía. El 21 a 23 % restante, donde está
  lo que distingue las clases, queda sin proteger. Con τ 0.95 en `pmnist_hlop`, las tareas viejas
  dejan fuera solo el 5 % en las tres capas, y el olvido baja a 4.6 puntos.
- **El colapso con η 0.03 en `pmnist_agem`.** Hubo 9 capturas durante la segunda tarea y 25 en la
  corrida, contra 16 cambios. La capa 1 llega a 605 neuronas consolidadas de 785 en la tercera tarea,
  y cada tarea nueva encuentra libre solo el 20 % de la energía de su entrada. Justo después de
  aprender acierta 90.3 %, como las otras, pero el acierto final cae a 38.6 % (olvido 55.0 puntos): lo que se pierde es lo
  aprendido, no la capacidad de aprender. Con la misma η y la salida de H3c hubo 16 capturas: el
  disparador falla con el aprendizaje rápido.

**Paso siguiente propuesto, a preinscribir: el proyector suave de tipo OWM** de
[8.5](08-trabajo-en-curso.md#85-líneas-exploratorias-cambios-de-dominio), P = (I + R/α)⁻¹, con R la correlación
acumulada de la entrada de cada capa.

- No depende de capturas, así que no lo afecta el disparo de más que trae la tasa rápida. Permitiría
  la tasa de `h3c_lo`, que es lo que pide el control de daño.
- Protege cada modo en proporción a su energía, también los débiles que el umbral τ deja fuera en
  las capas 2 y 3.
- En la prueba idealizada de 8.5 igualó o superó a la consolidación dura: +0.4 puntos de acierto
  final y +1.1 en línea.
- Escalar el error que baja queda para la saturación de la oculta 2 en el mundo (8.1), que en los
  bancos no aparece.

### 6.17 La etapa 4 con la salida en log-odds: la compuerta en W4

**Pregunta** (metadato: 2026-12-21). El criterio 3 de la etapa 4 dice que la compuerta ahorra energía
de aprender sin perder vida ni anticipación. Se estableció en necesidad 6, en W2 y con la salida de
H3c ([6.2.9](#629-necesidad-6-período-crítico-y-salida-de-la-etapa-4)). Con la salida en log-odds la
compuerta abre distinto: en 6.12, la probabilidad media de abrir bajó de 0.83 a 0.72.

**Preinscripción.** Criterios en `results/mundo/criterios_necesidad_e5f.json`, fijados antes de medir
(06b07cc). No hay parámetros libres. Veredicto en `results/mundo/necesidad_e5f/ne5f_veredicto.json`.

- **Condiciones:** lo, el default al preinscribir (período crítico, g3 y salida en log-odds, sin
  velocidad por modo), contra lo_siempre, el mismo cerebro con la compuerta «siempre». W4 sin cambios.
- **Semillas:** 272 nuevas, de la 1698 a la 1969, las mismas en las dos condiciones.
- **Criterios**, con los márgenes de necesidad 4 y 6:
  1. energía de aprender de lo menor que la de lo_siempre (IC 95 % < 0);
  2. vida no inferior: IC de lo − 0.9 lo_siempre > 0, sin McNemar a favor de lo_siempre;
  3. anticipación no inferior, con margen de 0.03;
  4. actividad estable en al menos el 95 % de las vidas.
- **Balance:** con la fórmula auditada ([6.15](#615-auditoría-del-balance-de-energía)), descriptivo.

**Resultado** (272 vidas por condición):

| Condición | Vida media (pasos) | Llegan al horizonte | Anticipación | Energía de aprender por paso | Compuerta abierta | Balance neto por paso: media por vida y global | Balance total después del destete: media por vida y global | Vidas estables |
|---|---|---|---|---|---|---|---|---|
| (lo) default de 6.12 | 19 283 | 87 | 0.837 | 3.59 × 10⁻⁴ | 0.71 | −1.76 y −1.06 × 10⁻⁴ | −1.48 y −0.33 × 10⁻⁴ | 263 (96.7 %) |
| (lo_siempre) sin compuerta | 19 622 | 82 | 0.853 | 5.11 × 10⁻⁴ | 1 | −1.72 y −1.08 × 10⁻⁴ | −1.56 y −0.33 × 10⁻⁴ | 264 (97.1 %) |

- **Criterio 1, energía: se cumple.** lo − lo_siempre −1.52 × 10⁻⁴ por paso (IC [−1.59, −1.46] ×
  10⁻⁴), menor en 265 de 272 vidas: un 30 % menos, contra el 23 % de necesidad 6. lo aprende en 0.66
  pasos de cada uno; lo_siempre, en 0.92.
- **Criterio 2, vida: se cumple.** lo − 0.9 lo_siempre +1 623 (IC [344, 2 903]). La diferencia
  directa es −339 (IC [−1 681, 1 003]). McNemar: 51 vidas en las que solo lo llega al horizonte,
  contra 46 en las que solo llega lo_siempre: no es significativo a favor de lo_siempre (p 0.73).
- **Criterio 3, anticipación: se cumple, con una pérdida medible.** lo − lo_siempre −0.016 (IC
  [−0.026, −0.006]): el límite inferior queda dentro del margen de 0.03. Por tercio de vida: −0.009
  [−0.023, 0.005], −0.018 [−0.027, −0.009] y −0.018 [−0.029, −0.007]. Tras una estación que vuelve,
  −0.019 [−0.028, −0.010]; tras reglas nuevas, −0.017 [−0.033, 0.000].
- **Criterio 4, estabilidad: se cumple.** 96.7 % de las vidas de lo. Ocultas saturadas en la última
  ventana: 0.106 y 0.107.
- **Veredicto: el criterio 3 de la etapa 4 se sostiene con la salida en log-odds.** El default no
  cambia en esta prueba.
- **Alcance.** lo era el default al preinscribir. Desde 6.14 el default suma la velocidad por modo, y
  este chequeo no la cubre.
- **Descriptivo.**
  - Balance neto: lo − lo_siempre −0.4 × 10⁻⁵ (IC [−2.4, 1.6] × 10⁻⁵). Lo que lo ahorra en aprender,
    1.5 × 10⁻⁴ por paso, lo pierde en ingreso: 2.30 contra 2.49 × 10⁻³ por paso de tasa global. El
    límite inferior queda fuera del margen de 10⁻⁵ de necesidad 4, que no es criterio de esta
    prueba.
  - Con la fórmula anterior, sin la penalidad, la diferencia era +1.1 × 10⁻⁵ (IC [0.2, 2.1] × 10⁻⁵).
  - Reaprendizaje, mediana de Kaplan-Meier: tras reglas nuevas, 580 pasos contra 571; tras una
    estación que vuelve, 246 contra 231.
- **Lectura.** En necesidad 4 y 5, la pérdida de anticipación estaba en el primer tercio de la vida.
  Aquí, con el período crítico, el primer tercio no pierde y la pérdida aparece después. La pérdida,
  0.016, es la mitad del margen y no cambia la vida. Interpretación probable, no medida: en modo
  «consolidado» la compuerta abre con probabilidad κ ε, chica cuando el error es bajo, y deja de
  afinar lo que ya anticipa bien.

### 6.18 Sueño con salida en log-odds y sueño en W4: etapa 5, octava prueba

Registrada en sus criterios como séptima prueba; en el orden del README es la octava. Se midió
contra `lo`, el default de 6.12, sin la velocidad por modo de 6.14. Dos partes, cada una preinscrita
antes de medir. Parte 1: el sueño de
[6.13](#613-sueño-con-repaso-generativo-etapa-5-sexta-prueba) con la salida en log-odds del default ([6.12](#612-error-de-salida-en-el-dominio-log-odds-prueba-formal)), en los tres bancos
(`results/externo/criterios_etapa5_sueno_2.json`, 88aa967). Parte 2: el sueño en W4, el mundo de
evaluación, contra el default, con un control de validez previo por la regla 6 de
[2.5](02-principios.md#25-plan-de-investigación-por-etapas) (`results/mundo/criterios_necesidad_su.json`, b02fb35).

**Parte 1: bancos.** `h3c_lo_sueno` es `h3c_sueno` con la salida que aprende con d = t − e. Los
hiperparámetros son los de 6.13, sin recalibrar, con la tasa de `h3c` en cada banco: la única
diferencia es la regla de la salida. En `smnist_mir`, las semillas 0 a 9 ya se habían visto en el
diagnóstico de 6.13, así que el criterio usa 20 semillas nuevas, de la 10 a la 29.

| `smnist_mir`, semillas 10 a 29 | Salida en log-odds | Salida de H3c | Diferencia, IC 95 % |
|---|---|---|---|
| Acierto final A, % | 77.1 | 74.8 | +2.3 [−2.9, 7.4], 13 de 20 |
| Olvido F | 0.23 | 0.10 | +0.13 [0.08, 0.18] |
| Acierto final en la última tarea, % | 91.2 | 42.6 | +48.7 [31.7, 65.7] |
| Acierto final por tarea, % | 89.8, 69.7, 59.7, 75.0, 91.2 | 95.9, 84.5, 75.3, 75.8, 42.6 | — |
| A justo después de aprender, % | 95.6 | 83.0 | +12.6 [8.4, 16.9] |
| Acierto en línea, % | 89.8 | 71.3 | +18.5 [15.5, 21.4] |
| Repasos por muestra | 6.3 | 8.2 | — |

- **Criterio principal: no se cumple.** +2.3 puntos con IC [−2.9, 7.4]: el límite inferior no pasa de 0.
- **Lo que cambia.** Con la salida en log-odds, la red aprende la tarea nueva: la última termina en
  91.2 % contra 42.6 %, y aprende más dentro de cada tarea. Pero olvida más las viejas: F sube 0.13.
  Las dos cosas casi se compensan en el acierto final.

**Permutados** (semillas 0 a 9; diferencias pareadas contra el sueño con la salida de H3c):

| Banco | A con salida en log-odds, % | A con salida de H3c, % | Diferencia, puntos | Olvido F | Última tarea, % | A justo después, % | En línea, % | Repasos por muestra |
|---|---|---|---|---|---|---|---|---|
| `pmnist_agem` | **87.6** [87.4, 87.8] | 80.9 | **+6.7** [4.8, 8.7], 10 de 10 | 0.05 contra 0.04 | 92.2 contra 74.9 | 92.5 contra 81.6 | 88.4 contra 70.9 | 6.6 contra 8.3 |
| `pmnist_hlop` | **86.8** [86.5, 87.2] | 78.5 | **+8.4** [6.7, 10.1], 10 de 10 | 0.03 contra 0.02 | 88.1 contra 71.1 | 89.3 contra 77.5 | 84.3 contra 67.0 | 7.4 contra 9.2 |

- **No inferioridad en los permutados: se cumple, y con ganancia.** En los dos sube más de 6 puntos:
  aprende mucho más dentro de cada tarea y olvida casi lo mismo.
- **Distancia en `pmnist_agem`.** Empata con SI local, que usa gradiente y fronteras de tarea (+0.3,
  IC [−0.4, 1.0]), y supera a EWC local (+3.1, IC [1.3, 4.8]). Contra lo publicado: +1.9 sobre RWALK
  (85.7 %), −1.5 debajo de A-GEM (89.1 %), −1.9 debajo de GEM (89.5 %) y −5.9 debajo de PROG-NN
  (93.5 %). Supera a la proyección con necesidad por 14.5 puntos.
- **Distancia en `pmnist_hlop`.** −8.3 debajo de HLOP (95.15 %), −4.6 debajo del EWC publicado
  (91.45 %) y −3.3 y −4.9 debajo de EWC y SI locales. Supera a la proyección con necesidad por 5.3.
- **Veredicto, con la regla fijada.** El criterio principal, en el dividido, no se cumple. Por eso la
  versión candidata del sueño sigue siendo la de la salida de H3c, aunque la de log-odds gana en los
  dos permutados y no pierde en el dividido.
**Parte 2: W4.**

- **El sueño en el cerebro del mundo** (`CerebroTasas(sueno=...)`).
  - El hipocampo es el de 6.13, sobre la entrada sensorial de la red (17 líneas), con una asamblea
    por símbolo enseñado y por contexto.
  - Codifica, y la presión crece, solo en los eventos de aprendizaje, los que abre la compuerta de
    necesidad. Al superar el umbral, la red duerme.
  - Dormida, no percibe ni aprende del mundo, el actor y el crítico no aprenden, y la acción es
    esperar: no atiende otra fuente ni apuesta.
  - Repasa 10 muestras generadas por paso hasta completar r P. Cada repaso se cobra como aprender, en
    spikes esperados y sinapsis cambiadas, y el mundo sigue cobrando el costo basal.
- **Control de validez: no pasa** (default `lo`, semillas piloto 520 a 579, la regla de olvido de W5).
  - Al volver una estación, el acierto de las 200 predicciones siguientes queda en 0.76; con reglas
    nuevas, en 0.43. Diferencia +0.33, IC [0.30, 0.36], contra el margen de 0.10.
  - Mediana de Kaplan-Meier: 247 pasos al volver y 538 con reglas nuevas.
  - El default no olvida en W4: la medición del sueño es descriptiva.
- **Calibración** (semillas piloto 580 a 599; umbral 30; r, repasos por unidad de presión):

| Condición | Vida media (pasos) | Anticipación | Pasos dormido | Repasos por evento de aprendizaje | Energía de los repasos por paso |
|---|---|---|---|---|---|
| `lo`, el default | 19 964 | 0.825 | — | — | — |
| sueño, r 0.5 | 14 590 | 0.762 | 2.2 % | 0.24 | 8.5 × 10⁻⁵ |
| sueño, r 2 | 11 118 | 0.718 | 7.3 % | 0.98 | 3.4 × 10⁻⁴ |
| sueño, r 8 | 5 246 | 0.619 | 23.8 % | 3.7 | 1.2 × 10⁻³ |

  La vida y la anticipación bajan con cada repaso. La regla elige r 0.5, el extremo inferior de la
  grilla. Con r 0.5, la energía de los repasos es casi un cuarto de la energía de aprender del
  default (3.6 × 10⁻⁴ por paso).
- **Medición descriptiva** (272 semillas nuevas, de la 2242 a la 2513, las mismas en las dos
  condiciones; r 0.5):

| Condición | Vida media (pasos) | Llegan al horizonte | Anticipación | Tras una estación que vuelve: pasos (previo → caída) | Tras reglas nuevas: pasos (previo → caída) | Energía de aprender por paso | Balance por paso, con la penalidad reconstruida |
|---|---|---|---|---|---|---|---|
| (su) default con sueño | 16 032 | 44 | 0.785 | 265 (0.86 → 0.79) | 744 (0.81 → 0.42) | 4.4 × 10⁻⁴ | −2.52 × 10⁻⁴ |
| (lo) default | 18 014 | 65 | 0.824 | 246 (0.88 → 0.81) | 586 (0.84 → 0.46) | 3.6 × 10⁻⁴ | −1.99 × 10⁻⁴ |

  Las vidas se midieron sin el libro de energía de [6.15](#615-auditoría-del-balance-de-energía). El balance de la tabla es el
  reconstruido como en 6.10 y 6.12: la penalidad es apuestas erradas × 0.04, una cota superior, sin
  el daño (`_balance_reconstruido`; metadato: 2026-12-22). su − lo da −0.53 × 10⁻⁴, IC [−0.90, −0.16]
  × 10⁻⁴. Con la fórmula anterior a la auditoría, sin la penalidad, daba +0.71 y +0.77 × 10⁻⁴.

  - Vida: su − lo −1 982 pasos, IC [−3 413, −550]; su − 0.9 lo −180, IC [−1 543, 1 182]. McNemar: 24
    vidas en las que solo su llega al horizonte contra 45 en las que solo llega lo (p 0.008 a favor
    de lo).
  - Anticipación: −0.039, IC [−0.054, −0.024], más allá del margen de 0.03. Baja tras las estaciones
    que vuelven (−0.035, IC [−0.052, −0.018]) y más tras reglas nuevas (−0.068, IC [−0.089, −0.047]).
  - Estabilidad: 97.1 % de las vidas, contra 97.4 %.
  - Costo del sueño: 2.1 % de los pasos dormido, 147 sueños por vida, 0.23 repasos por evento de
    aprendizaje y 7.8 × 10⁻⁵ de energía por paso. La energía de aprender sube 21 %. El hipocampo
    termina con 11 asambleas y abre 1.8 contextos por vida.
  - Con la regla de necesidad 4, ninguno de los dos primeros criterios se cumpliría. Como la prueba
    no es válida, el resultado es descriptivo.

**Lectura.**

- **En W4 no hay olvido que el sueño pueda reparar.** El default casi no olvida al volver una
  estación (0.81 contra 0.88 antes del cambio), igual que con la proyección en 6.10. El sueño solo
  agrega su costo.
- **El sueño cobra más que su energía.** Con el 2 % del tiempo dormido y 21 % más de energía de
  aprender, la anticipación baja aun tras las estaciones que vuelven, lo que el sueño debería
  proteger. Causas candidatas, no aisladas:
  - los repasos generados de una entrada casi binaria de 17 líneas, recortados a [0, 1], enseñan
    patrones que el mundo no produce;
  - los pasos sin percibir ni apostar.
- **En los bancos, la salida en log-odds cambia qué falla.** En el dividido aprende la tarea nueva y
  olvida más las viejas. El sueño sigue protegiendo (sin sueño, el olvido de `h3c_lo` es 0.98), pero
  menos que con la salida de H3c. En los permutados, donde las clases no compiten entre tareas, la
  velocidad de la salida en log-odds se suma a la protección del sueño: es la mejor cifra del
  proyecto en los dos bancos.

**Decisión, con las reglas fijadas.**

- Parte 1: no se cumple el criterio principal, y la no inferioridad en los permutados sí, con
  ganancia. Por la regla preinscrita, la versión candidata del sueño sigue siendo la de la salida de
  H3c ([6.13](#613-sueño-con-repaso-generativo-etapa-5-sexta-prueba)). Queda registrado en la [sección 7](07-resultados-negativos.md#7-registro-de-resultados-negativos). Las dos versiones quedan en el código.
- Parte 2: W4 no pasa su control de validez, así que la medición es descriptiva. Por la regla 6 de
  [2.5](02-principios.md#25-plan-de-investigación-por-etapas), el sueño no se borra: queda en el código como candidato fuera del
  default, en la red del banco (`RedTasas(sueno=...)`) y en el cerebro del mundo
  (`CerebroTasas(sueno=None)` por defecto), con tests.

**Paso siguiente propuesto.**

- Un mundo validado donde el default olvide: es el requisito para medir cualquier pieza contra el
  olvido, la proyección y el sueño incluidos. W5 lo intentó y no se pudo validar ([6.11](#611-memoria-de-largo-plazo-w5-etapa-5-quinta-prueba)).
- Para el sueño con la salida en log-odds, que gana en los permutados, cerrar la brecha del
  dividido: separar el olvido de lo viejo del aprendizaje de lo nuevo, por ejemplo con la prioridad
  del repaso sin las asambleas de la tarea en curso. Medirlo con el default vigente, que agrega la
  velocidad por modo.
- En el mundo, aislar la causa de la pérdida de anticipación con repasos que no se recorten, o con
  un hipocampo binario. La causa quedó aislada en [6.23](06b-resultados-6.19-a-6.35.md#623-sueño-por-necesidad-etapa-5-novena-prueba).

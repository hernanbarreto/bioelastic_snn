[Registro experimental](README.md) · Trabajo en curso y limitaciones

## 8. Trabajo en curso y limitaciones

### 8.1 Trabajo en curso

- **Etapa 4, anticipar por necesidad, cumplida** ([6.2](06a-resultados-6.1-a-6.18.md#62-mundo-digital-y-etapa-4)). Recorrido: necesidad 1
  y 2, con el cerebro en spikes, no ganaron al reservorio; el banco de conjunciones ubicó la causa
  en el transporte del error por la ráfaga y en el ruido de conteo, y su ronda 3 eligió el sustrato
  en tasas; necesidad 2t no cumplió por poco contra el reservorio; necesidad 3 confirmó el cerebro
  con semillas nuevas; necesidad 4, la prueba de salida, cumplió 3 de 4 criterios con g2 y el
  default volvió a aprender siempre; necesidad 5, con la compuerta g3, dio el mismo resultado, con
  la pérdida de anticipación en el primer tercio de la vida; necesidad 6, con un período crítico
  igual a la crianza y después g3, cumplió los 4 criterios. Con la salida en log-odds, en W4, el
  criterio 3 se sostiene: 30 % menos de energía de aprender que aprender siempre, con la vida no
  inferior y la anticipación 0.016 más baja, dentro del margen
  ([6.17](06a-resultados-6.1-a-6.18.md#617-la-etapa-4-con-la-salida-en-log-odds-la-compuerta-en-w4)). Los pasos propuestos están
  en [Lo que sigue](01-resumen-y-plan.md#lo-que-sigue).
- **Pendiente: saturación de las ocultas con la plasticidad.** En necesidad 4, la fracción de
  unidades ocultas saturadas o apagadas (media de la ventana de 1 000 pasos > 0.95 o < 0.01) crece
  con la vida. En la última ventana es 0.076 en g2 y 0.077 en aprender siempre, contra 0.007 sin
  plasticidad y 0.006 en el reservorio. El máximo es 0.30 en g2 y 0.36 en aprender siempre. Pasa
  el criterio de estabilidad (≤ 0.25 en el 95 % de las vidas), pero en vidas más largas sería
  pérdida de capacidad ([6.2.7](06a-resultados-6.1-a-6.18.md#627-necesidad-4-prueba-de-salida-de-la-etapa-4)). En necesidad 6 la
  última ventana da 0.081 con el período crítico y 0.088 aprendiendo siempre, con máximos de 0.30 y
  0.28. Con la salida en log-odds, el default desde 6.12, en W4 la última ventana da 0.104 contra
  0.031 con la salida de H3c, y 6 de 272 vidas superan el umbral
  ([6.12](06a-resultados-6.1-a-6.18.md#612-error-de-salida-en-el-dominio-log-odds-prueba-formal)).
  - **Diagnóstico** (metadato: 2026-12-21; 20 vidas piloto de W4, semillas 100 a 119, lo, el default
    de 6.12, sin la velocidad por modo de 6.14, contra pc,
    ventanas de 1 000 pasos después del destete; `diag_saturacion` de `experiments/exp_necesidad.py`,
    resumen en `results/mundo/necesidad_e5f/ne5f_saturacion_resumen.json`). Sin cambiar la regla.
  - **Dónde.** La saturación está en la oculta 2, la que recibe el error de la salida: 0.167 de
    media contra 0.023 en la oculta 1 con lo, y 0.056 contra 0.016 con pc. Con lo, la oculta 2 llega
    a 0.32 en la última ventana de las vidas que llegan al horizonte.
  - **Congeladas o vivas.** El 91 % de las ocultas saturadas con lo, y el 93 % con pc, no cambia de
    estado (h > 0.5 o h ≤ 0.5) en los 1 000 pasos. El 9 % y el 7 % conmuta con la entrada. Unas 4 de
    cada 5 saturadas están apagadas (media < 0.01); entre las no saturadas, el 80 % conmuta.
  - **Señal que baja.** La norma RMS de la señal que llega al apical de la oculta 2, Y d, en los
    eventos de aprendizaje, es 0.058 con lo y 0.036 con pc, 1.6 veces más. A la oculta 1 llegan 0.017
    y 0.014. En la crianza, 0.099 y 0.061. El error de salida en log-odds, t − e, no tiene el factor
    gain e (1 − e) ≤ 1 que achica el de H3c. La ráfaga no recorta: p queda dentro de [0, 1] en todos los
    eventos.
  - **Lectura.** Las saturadas son, casi todas, ocultas de la capa 2 que quedaron apagadas y no
    responden a la entrada: capacidad perdida, no codificación binaria. Con la salida en log-odds
    son 2.6 veces más, 3 veces en la oculta 2, que recibe una señal 1.6 veces más grande.
- **Salida en log-odds, en el default** ([6.12](06a-resultados-6.1-a-6.18.md#612-error-de-salida-en-el-dominio-log-odds-prueba-formal)).
  Cumplió los cuatro criterios preinscritos en W4. Queda abierto su costo: más olvido en los bancos,
  que W4 no mide.
- **Velocidad por modo local, en el default** ([6.14](06a-resultados-6.1-a-6.18.md#614-velocidad-propia-por-modo-local-prueba-formal)).
  Ganó en los bancos y, en W4, en vida, anticipación y reaprendizaje, con el balance corregido por la
  auditoría de 6.15. Quedan abiertos sus costos en los bancos: más olvido en el permutado de HLOP y
  aprendizaje lento dentro de cada tarea en el dividido por clases.
- **Etapa 5, memoria y aprendizaje continuo, en curso.**
  - La primera prueba, marcado y captura ([6.7](06a-resultados-6.1-a-6.18.md#67-consolidación-por-marcado-y-captura-etapa-5-primera-prueba)), ganó en el permutado de A-GEM y no en el de HLOP.
  - La segunda ([6.8](06a-resultados-6.1-a-6.18.md#68-proyección-ortogonal-hebbiana-etapa-5-segunda-prueba)) y la tercera ([6.9](06a-resultados-6.1-a-6.18.md#69-proyección-con-necesidad-y-mundo-con-recurrencia-etapa-5-tercera-prueba)), proyección ortogonal hebbiana, ganan en los dos.
  - W4, validado, es el mundo de evaluación ([6.10](06a-resultados-6.1-a-6.18.md#610-un-mundo-en-el-que-la-inteligencia-paga-w4-etapa-5-cuarta-prueba)). Ahí el default ya recuerda las estaciones
    y la proyección solo agrega costo. W5, con ausencias largas, no se pudo validar ([6.11](06a-resultados-6.1-a-6.18.md#611-memoria-de-largo-plazo-w5-etapa-5-quinta-prueba)): la
    proyección queda como candidata de bancos.
  - La proyección queda como candidata fuera del default (regla 6 de
    [2.5](02-principios.md#25-plan-de-investigación-por-etapas)).
  - La séptima ([6.16](06a-resultados-6.1-a-6.18.md#616-proyección-con-necesidad-y-salida-en-log-odds-etapa-5-séptima-prueba)),
    la proyección con la salida en log-odds, supera a cada pieza sola en los dos permutados y falla
    el control de daño en el de A-GEM: no reemplaza a `h3c_hlopn`.
  - La sexta, sueño con repaso generativo ([6.13](06a-resultados-6.1-a-6.18.md#613-sueño-con-repaso-generativo-etapa-5-sexta-prueba)), gana en los tres bancos. La octava ([6.18](06a-resultados-6.1-a-6.18.md#618-sueño-con-salida-en-log-odds-y-sueño-en-w4-etapa-5-octava-prueba)):
    con la salida en log-odds no mejora con claridad, y en W4, que no pasó su control de validez,
    dormir cuesta vida. El sueño queda como candidato fuera del default.
  - La novena ([6.23](06b-resultados-6.19-a-6.35.md#623-sueño-por-necesidad-etapa-5-novena-prueba)), sueño por necesidad, gana en los bancos y daña W4 con memorias falsas. La décima
    ([6.26](06b-resultados-6.19-a-6.35.md#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)), con episodios reales y ratos seguros,
    gana en los bancos y no daña W4 ni, con 90 vidas nuevas, el Pong que evoluciona. La primera queda como candidata y la segunda es el
    default desde 0.3.0.
- **Balance de energía auditado** ([6.15](06a-resultados-6.1-a-6.18.md#615-auditoría-del-balance-de-energía)). El balance por
  paso incluye desde ahí la penalidad de las apuestas erradas y el daño; las vidas nuevas llevan el
  libro de energía por agente.
- **Comparación externa** ([9.1](09-comparacion-externa.md#91-comparación-externa)), ronda 1 medida: en MNIST permutado
  y dividido de una pasada, la red queda al nivel de SGD sin protección. Las brechas medidas son,
  en este orden, el olvido, la velocidad en una pasada y, en el dividido por clases, la falta de
  repaso. Con la salida en log-odds, la velocidad en una pasada se acerca a SGD (6.4 puntos en el
  permutado de A-GEM, antes 25.5) y el olvido crece.
- **Batería de juegos** ([6.21](06b-resultados-6.19-a-6.35.md#621-batería-de-juegos-breakout-mountaincar-y-cartpole)): Breakout,
  MountainCar y CartPole medidos. En curso, la prueba de maestría de Breakout
  ([6.22](06b-resultados-6.19-a-6.35.md#622-breakout-prueba-de-maestría)), con vidas de hasta 3 millones de pasos, y el
  diagnóstico con moldeado en MountainCar.
- **En pausa:**
  - Mundo digital, fase 4b (`agent/mundo`): evolución de genomas, en la época 123 de
    `f4b_tasa0_s1`; la semilla 0 está completa. Se retoma con `experiments/lanzar_fase4b.sh`
    (caché reanudable) cuando se cumplan las etapas previas del plan. Diseño preinscrito y enmienda en
    `results/mundo/criterios_fase4b.json`.
  - Las líneas de la línea de base, en [8.4](#84-líneas-de-la-línea-de-base-en-pausa).

**El camino: volver a lo corto y querer lo corto** (rama `agent/eficiente`; diseño, sin confirmar; regla 15 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas)). Un pasillo con la llegada en las dos puntas, a 4 pasos por un lado y a 12 por el
otro; llegar paga lo mismo. La red ve en qué casilla está y una de dos líneas, corto abierto o corto cerrado, sin que nada le diga qué significan. Cerrado, hay una pared en la mitad del tramo corto. Código en `bioelastic/mundo/camino.py` y
`nucleo/tasas/src/mundos/camino.rs`, iguales bit a bit; banco en `experiments/exp_camino.py`. 30 vidas por fila, semillas 42000 a 42029.

| Vida y red | Llega, al final | Va por el corto al recibir la señal: primer intento | Primeros 10 | Al final | Pasos por llegada, 1 es el mínimo |
|---|---|---|---|---|---|
| Ya lo conocía, 0.6.0 | 1.000 | 7 de 30 | 0.81 | **1.00** | 1.16 |
| Ya lo conocía, con el mapa y los actos | 1.000 | 14 de 30 | 0.93 | **1.00** | 1.27 |
| Solo conoce el largo, 0.6.0 | 0.998 | 0 de 30 | 0.00 | **0.00** | 3.37 |
| Solo conoce el largo, con el mapa y los actos | 0.999 | 0 de 30 | 0.02 | **0.00** | 3.34 |

- **Recuerda y vuelve.** Si ya usó el corto, al recibir la señal lo retoma en el segundo intento, mediana, y las 30 vidas terminan yendo siempre por ahí. Ve que la situación es la de antes y abre lo que había guardado.
- **No quiere.** Si solo conoce el largo, ninguna vida se pasa al corto en unos 1 100 intentos, y gasta 0.011 de energía por llegada contra 0.004. No es que no pueda: recién nacidas, con los dos abiertos, las 30 terminan por el corto.
- **Probarlo no alcanza.** 10 y 13 de las 30 lo tomaron alguna vez, hasta 24 veces en una vida, y siguieron por el largo. La causa se buscó en esas mismas vidas:
    - **No es solo que el aprendizaje esté cerrado.** De 68 llegadas por el corto, 46 fueron con el aprendizaje abierto, y al intento siguiente volvieron al largo en 63. Una llegada no alcanza para cambiar lo que ya tiene muy aprendido.
    - **Con la reserva llena casi no nota la diferencia.** Lo que cobra se corta en el tope, así que recupera justo lo que gastó: el premio al llegar por el corto es 0.007 y por el largo 0.043, contra 0.74 en los dos a media reserva.
    - **El hambre sola no lo arregla.** Con el largo dominado, si llegar paga apenas lo que cuesta, ninguna de 120 vidas se pasa al corto, y la energía cae por debajo de cero. Sigue llegando siempre, así que no cuenta ningún fallo: lo que sabe «alcanza» aunque se esté quedando sin reserva.
    - **Sin haber dominado el largo, sí.** Si la señal llega antes de que domine, 55 de 60 vidas terminan por el corto. Lo que la fija es haberse dado por satisfecha.
- **Querer lo mejor cuando lo encuentra: la sorpresa a favor** (`ramas.ahorra`, apagada; diseño, las mismas 30 vidas que solo conocían el largo, sobre la 0.7.0). Compara lo que gastó en cobrar con lo que le cuesta cuando en todo el intento hace lo que
  prefiere, desde esa salida. Si haciendo otra cosa gastó menos, ensaya lo que hizo en una copia, la prueba quieta y la adopta con evidencia de 20 a 1.
    - **Terminan por el corto 5 o 6 de 30, contra 0.** De las 11 que lo probaron alguna vez, 6 se quedan con él. Las otras 19 nunca lo probaron: a esas les falta salir a buscar, y esta pieza no busca.
    - **La referencia decidía todo.** Contra el promedio de sus intentos, 80 de 81 avisos eran vueltas en que no se había equivocado, por el camino de siempre, y ninguna vida cambiaba. En Pong esa forma perdía casi un nivel.
    - **No cuesta donde no hay nada mejor.** 20 vidas publicadas de la 0.7.0 por mundo: en Pong, la secuencia y Acrobot no avisa nunca y ninguna medida cambia; en MountainCar avisa 7 veces en las 20 y ninguna medida cambia de forma demostrada.
- **Asegurarse de que no hay una manera mejor** (`ramas.busca`, junto con la sorpresa a favor; rama `agent/busca`, apagada, diseño). Cuando lo que sabe alcanza y le sobra reserva, prueba a propósito, una sola vez por situación y acto, lo que casi nunca hizo ahí, y se sigue
  apartando mientras ignore lo que viene. Empieza una búsqueda solo si vivió mil intentos por cada fallo que buscar ya le costó, y por el que puede costar. Si lo que encuentra le sale más barato, lo adopta la sorpresa a favor.
    - **Semillas nuevas, 455000 a 455029, vidas que solo conocían el largo:** terminan por el corto 25 de 30, contra 0 de la 0.7.0; lo prueban 29 contra 11. La energía por llegada baja de 0.011 a 0.006. Buscar costó 6 fallos en 92 256 intentos, 0.07 cada mil, y los fallos de la
      última fase no cambian, 57 contra 58. Si ya conocía el corto, lo retoma igual que antes, 30 de 30, con 16 fallos por buscar en 170 563 intentos.
    - **Qué destrabó cada paso.** Un solo acto distinto no llega: hay que seguir apartándose. Lo que el azar hizo suelto una vez no cuenta como probado. Volver por donde vino no es buscar: encontraba el corto dando un rodeo, y así no le salía barato. La referencia va por situación de
      salida: con una cuenta lineal, al cambiar la señal esperaba gastar la cuarta parte. Y con la reserva llena el pago se recorta: cuanto más barato llegaba, menos notaba haber cobrado.
    - **Su límite: solo actúa en tareas cortas que empiezan siempre parecido.** Pide 19 intentos en que hizo siempre lo que prefiere, desde la misma salida. En Pong, CartPole, Acrobot y la secuencia nunca los junta, y en MountainCar casi nunca: no busca, y por eso no daña (12 a 20 vidas
      publicadas por mundo, ninguna medida cambia de forma demostrada). No dice que ahí buscar sea gratis: no está probado.
- **¿Y en las tareas largas, tramo por tramo?** (diagnóstico, sin pieza; `experiments/diag_tramos*.py`, datos en `results/busca/tramos`). Con la red congelada y sin azar, en vidas ya leídas de la 0.7.0, se la aparta 2, 5 o 12 pasos en un lugar y después sigue como prefiere. Como el mundo se
  copia, se sabe cuánto ganó de verdad, y se compara con lo que diría cada estimación: lo que faltaba donde se apartó, menos lo que gastó, menos lo que falta donde volvió.
    - **Acrobot, dos vidas trabadas: no hay qué aprender de un tramo.** Del 7 al 22 % de los desvíos acortan el intento un 10 % o más, pero el mismo desvío desde el lugar más parecido de otro intento no gana nada (correlación de −0.05 a 0.07). La ganancia es suerte.
    - **MountainCar, seis vidas: depende de cómo anda.** En las dos que peor andan, el 7 al 22 % de los desvíos ganan un 10 % o más y se repiten (0.48 a 0.91). En dos casi no hay qué ganar, 1 % o menos. En las otras dos hay ganancias y no se repiten en el lugar más parecido.
    - **La estimación que la red ya tiene no sirve para esto.** La correlación del crítico con lo ganado va de −0.18 a 0.70, según la vida. Con recuerdos de lo que de verdad le faltó desde lugares parecidos, entre 0.38 y 0.95 en cinco de las seis vidas; en la que peor anda tampoco lo reconoce.
      Con una tabla por situación o una neurona más, bastante menos. Hacen falta unos 3 000 recuerdos; con 1 000 se pierde una parte.
    - **El riesgo.** En cuatro de las seis vidas, entre 0 y 1 % de los desvíos hacen fallar un intento que llegaba. En las dos que peor andan, hasta 4.5 y 9 %.

### 8.2 Limitaciones

- Ningún proyecto con arquitectura cerebral llegó a razonar como una persona; este camino no tiene
  el éxito garantizado.
- Con 2 CPU se prueba el principio a escala chica. Aun pagando solo por spike, un cerebro humano
  en tiempo real necesita entre 10⁷ y 10⁹ veces más eventos por segundo que esta máquina.
- Las firmas de acceso consciente se pueden medir; la experiencia subjetiva, no.
- El cerebro vigente se midió en W2, W4, tres bancos externos y cuatro juegos (Pong, Breakout de
  MinAtar, MountainCar y CartPole), siempre con ocultas chicas, de 32 a 128 unidades. Su
  comportamiento a escalas mayores no está medido.
- La velocidad por modo ([6.14](06a-resultados-6.1-a-6.18.md#614-velocidad-propia-por-modo-local-prueba-formal)) compara cada modo con la
  potencia media de la entrada de la capa, una estadística de población, y resuelve la inhibición
  lateral ordenada en forma cerrada: es un análogo funcional del circuito, no una regla estrictamente
  por neurona. En los bancos externos el ahorro de spikes de inferencia no descuenta el costo del
  circuito lateral; en W4 sí se cobra.
- El examen único ([5.9](05-metodos.md#59-examen-único)) usa pocas semillas por mundo, 5, y 2
  en dos bancos. Con la regla simétrica de 5.2, McNemar exacto no puede marcar con n = 2 (p mínimo
  0.25) y con n = 5 solo marca 5 de 5 (p = 0.031). Es un filtro de regresiones groseras: «sin
  efecto» quiere decir «no detectado», no equivalencia, y «inducida» puede ser falta de potencia en
  los otros mundos. Las decisiones de default salen de pruebas preinscritas con más semillas.
- **Localidad del crédito.** No hay retropropagación global, pero el error de la salida llega a las
  ocultas por matrices de retroalimentación propias, que nacen al azar y desde la 0.4.0 aprenden: es transporte de crédito sin gradiente,
  no ausencia de una señal de error que nace en el sistema completo. Con pb = 0.5, la regla H3c en
  las ocultas opera como alineación por retroalimentación en régimen casi lineal.
- **Etiquetas.** En los bancos externos de clasificación hay enseñanza supervisada con etiquetas. El
  aprendizaje sin etiquetas se demuestra en los mundos digitales, donde la red anticipa su propia
  experiencia, y en los juegos, donde aprende de las consecuencias.
- **La energía es un modelo de costo.** Se cobran spikes esperados y sinapsis modificadas, lo que
  sirve para comparar arquitecturas dentro del mismo modelo. No es consumo eléctrico medido en
  hardware.
- **Escala.** Las cifras de millones de neuronas que aparecen en otras secciones son extrapolaciones
  o estructuras que no ejecutan la tarea cognitiva completa. El cerebro que actúa tiene dos ocultas
  de 32.
- **Codificación de los juegos.** Pong, Breakout, MountainCar y CartPole usan codificadores fijos con
  entradas vectoriales, no percepción desde píxeles.
- **Sin reproducción externa.** El repositorio es reproducible en principio, con goldens y
  automatización, pero ningún laboratorio ajeno lo reprodujo todavía.

### 8.3 Fallas medidas de la línea de base

- **Aprender a ver y a razonar a la vez desde cero, L3, no funciona.** Por separado anda: la
  percepción supervisada y el Thinker con símbolos perfectos. Juntos, con el resultado final como
  única señal, el crédito no se reparte entre las imágenes y la regla.
  - **Con la regla conocida, el crédito conjunto sí funciona:** 97.4 % en MNIST-addition.
  - **Con números de varias cifras, el crédito por cifra se trababa:** N = 2, 10 % de sumas. La
    cifra de las unidades, mod 10, no dice nada de la imagen mientras la percepción es insegura, y
    el objetivo templado q^g la empujaba hacia el uniforme. Ahora la percepción aprende lo que la
    evidencia movió su creencia (`posterior.credit_target`), y sin evidencia no aprende nada
    (`Cortex(evidence_min=1/(2C))`). Validación N = 2: 95.0 %. Lo frágil es la salida de la meseta
    de ~0.5 por dígito: según la semilla, ocurre entre los ejemplos 1 500 y 10 000. Test: N = 2,
    92.9 %, contra A-NeSI 95.96 con 100 épocas; N = 4, 2 de 3 semillas cerca de 89 %; N = 15, 0 %.
    Con `SymbolReliability`, en validación con N=4 la salida de la meseta pasa a los ejemplos 500
    / 500 / 750.
  - **Con la regla desconocida y sin ningún ejemplo nombrado, tampoco funciona por etapas.** Las
    categorías sin etiquetas no son lo bastante puras, 0.79 contra 0.965, y ligarlas a símbolos
    no llega a la cota.
  - **El mecanismo de ligadura se aplana:** con 3 prototipos por dígito da 0.60, 0.73 y 0.71 con
    10 000, 40 000 y 160 000 columnas. Es un límite de diseño, no de datos.
  - **Salir de un atajo ya consolidado es lento:** la identidad llega a 0.47 en 7 500 pares.
  - **Con 10 imágenes nombradas por dígito sí funciona, pero no siempre:** 75.7 ± 20.9 % en test,
    2 de 3 semillas pasan el 80 %. Lo que decide es cuán buena es la percepción cuando empieza
    el aprendizaje conjunto. Medido en el Cortex: desde cero, enseñar una imagen generaliza igual
    a su dígito que a los demás, g = h = 1; con 10 anclas, g = 0.335 contra h = 0.153.
- **La profundidad no suma: la pila de áreas hacia adelante es el diseño equivocado.**
  - Con una pasada y 5–10k muestras, tampoco suma en una CNN con backprop: en ese régimen la
    prueba no discrimina.
  - Con el presupuesto completo, la segunda capa de la CNN sí gana: +1.1 puntos en Fashion y +4.5
    en CIFAR-10. Ahí el V2 de la red queda 2.7 puntos debajo de V1 en Fashion, 1 semilla, y una
    sonda ridge fuera de línea da lo mismo. La información no está en V2; no es la lectura.
  - Probados sin éxito: ancho 256–2048, decorrelación, predicción descendente con residuo, regla
    de traza con micro-sacadas, CLAPP y WTA blando tipo SoftHebb, este además 17 veces más
    lento con 1024 neuronas.
  - ~~En CIFAR-10 con 45k imágenes, el V2 por defecto terminó con código nulo: es un fallo numérico
    sin diagnosticar.~~ **Obsoleto:** `nonneg` en V2 lo saca de cero, sonda 0.5735 contra 0.0005.
    Con V2 sano, queda −4.7 puntos debajo de V1 en la sonda de CIFAR-10.
  - El V1 de la red queda por encima de la capa 2 de la CNN en la sonda lineal: 0.906 contra 0.893
    en Fashion.
  - Con el diccionario lleno, la poda solo libera rasgos jóvenes: la neurogénesis queda detenida
    para siempre, y la elasticidad muere.
- **Olvido de clases parecidas.** En Split-Fashion, aun con `ace`, la red queda 1 punto debajo de
  ER-ACE y olvida más: 0.152 contra 0.092. La causa medida es el sesgo de la lectura lenta hacia
  lo reciente, no la capacidad ni los rasgos. Falta medir `ace` en el flujo de 200 000 pasos.
  Probados sin ganancia:
  - compuertas de recuerdo;
  - reconsolidación por error de predicción: 0.764 contra 0.775 con la consolidación fija;
  - autoexamen y espaciado;
  - sueño en microfases: baja la latencia máxima de 2 107 a 74 ms, pero no mejora la exactitud, y
    liberar neuronas es catastrófico, 0.554;
  - todo junto: 0.723, peor que lo mejor de cada fase.
- **Costo.** Con 2 niveles, entrenar tarda entre 16 veces, en MNIST, y 30 veces, en Fashion, más
  que la CNN de referencia, y usa más sinapsis que un MLP.
- **Desplazamientos.** La CNN de 2 capas tolera mejor un desplazamiento de 3 px: 56.0 % contra
  51.1 % en Fashion.
- **Texto.** Predice peor que un n-grama de Kneser-Ney con los mismos datos, línea base local,
  en las tres escalas medidas: la brecha es de 1.84, 1.70 y 1.86 bits por byte con 0.2, 0.6 y
  1.8 MB. Ya en 0.2 MB, sin llegar al tope de neuronas, la brecha es la misma, y de 0.6 a 1.8 MB
  no mejora, con 30 000 neuronas, el tope, y 50 628 desalojadas. Es evidencia contra el
  mecanismo de secuencias, criterio F. ~~Falta la serie con el tope triplicado para descartar la
  capacidad.~~ **Obsoleto:** la serie con el tope triple ya se midió; la curva sigue bajando,
  3.972, 3.652 y 3.453 bits por byte, y la brecha con KN es 1.568 en 1,8 MB, 1.57 redondeado: el
  criterio F no se cumple.
- **Razonamiento composicional con benchmarks externos: cero.** SCAN, MLC y la mitad de bAbI
  fallan, ver la [comparación](09-comparacion-externa.md#92-línea-de-base-batería-de-comparación). Las causas medidas son
  de diseño:
  - no ajusta ni los comandos que vio;
  - casi nunca decide terminar la respuesta;
  - guarda prototipos de comandos enteros, no significados por palabra;
  - pierde el orden de las palabras.

  La curva es plana entre 1 y 8 % de los datos. El Thinker razona sobre tareas formales chicas;
  no hay evidencia de razonamiento en lenguaje natural ni en dominios abiertos. MLC con
  demostraciones del episodio llegó después a 0.80 ± 0.08, ver [6.5.2](06a-resultados-6.1-a-6.18.md#652-razonamiento-sobre-símbolos).
- **Aprender a aprender tiene límites medidos.** Ajustar por recompensa los meta-parámetros de la
  memoria rápida no escala: con 7 a la vez rinde peor que los valores elegidos a mano, 0.50 ± 0.36.
  Lo que mejora los dos regímenes es la memoria bayesiana, no ese ajuste. Entre familias de reglas
  opuestas no hay aceleración. Sin las opciones nuevas, la regla nueva **sobrescribe la vieja**
  y el anillo no cierra. Con ellas, la vieja vuelve a 1.00 y el anillo cierra con los pesos
  congelados, pero mientras aprende el cierre queda en 0.55. En la red única el cierre del anillo
  da 0.0, ver el registro.
- **Todo encendido a la vez no funcionaba**, en `agent/razonamiento3`, 3 semillas, antes de la red
  única. **Obsoleto en parte:** la orquesta resolvió los choques de `prev_io`, `back`, `cogmap` y el
  juicio con franjas por consigna, y `task_sets` y `modulators` se borraron. Lo medido entonces:
  - En la multitarea en bloques en orden inverso, C1 cae de 1.00 a 0.52, C4 a 0.68, C2 a 0.78 y
    C0 a 0.85: lo compuesto antes de aprender f no se repara cuando f llega.
  - C1 con 256 símbolos queda en 0.805 y 0.835, con 1–2 y 3–4 saltos. La v0.3 da 0.835 y 0.888.
  - Con `task_sets`, fallan tres pruebas de multitarea con consignas. Volver a una tarea vieja
    queda entre 0.0 y 0.75.
  - Cada paso tarda 2.09 veces lo de la v0.3; el tope fijado es 2.
- **Selección de hiperparámetros.** Parte de la exploración previa miró subconjuntos del test de
  MNIST y Fashion: esas cifras son algo optimistas. Los resultados de la v0.3 usan validación
  separada.
- **Escala.** La mayor instancia medida tiene 10 millones de neuronas y 3.2 × 10⁸ sinapsis, en una
  lámina de columnas independientes que cuenta el costo, sin hacer ninguna tarea. Su tiempo por paso
  se extrapola de 2 000 columnas. La escala humana es una extrapolación de costo, ~0.9 PB, no un
  experimento.

### 8.4 Líneas de la línea de base en pausa

La línea principal pasó a la arquitectura de dos compartimentos y la línea de base quedó como vara
de comparación. Lo que estaba abierto en ella queda como registro, sin trabajo en curso.

- **Puntos abiertos:**
  - poda por ablación: decisiones pendientes sobre `evidence_min`, `credit_target`, `prev_io`,
    `cogmap`, `emit_credit` y el árbitro ([6.6](06a-resultados-6.1-a-6.18.md#66-poda-por-ablación));
  - la guarda de N=2 y N=15 de la suma con imágenes;
  - el veredicto que llega tarde en el silencio de la causa vieja;
  - la inestabilidad de P1 entre semillas;
  - volver a medir SCAN simple, add jump y length, y el conflicto de la L1 entre SCAN y MLC sobre
    la red única;
  - la tensión entre C5 y las cadenas, en las reglas del actor;
  - el acarreo en registros.
- **Sin empezar:** el escalón G, el Thinker en neuronas de spikes, y el reemplazo del mecanismo de
  secuencias del escalón F, que el criterio F ya exige.
- **GPU.** El plan era pasar la red completa de la línea de base a GPU, sin dejar partes en CPU: un
  solo backend para todas las áreas, el Thinker, el almacén y el aprendizaje en línea, verificado
  contra la versión de CPU con los golden, con tolerancia, antes de medir nada nuevo.
- **Prioridades que se habían fijado**, de mayor a menor:
  1. **Núcleo de aprendizaje continuo.**
     - Split-CIFAR-10 y Split-CIFAR-100 en una pasada, con los tamaños de memoria estándar del
       aprendizaje continuo en línea y cifras publicadas de ER y ER-ACE.
     - Presupuestos de memoria idénticos a los publicados.
     - `ace` en el flujo de 200 000 pasos.
     - El olvido de Split-Fashion por debajo del de ER-ACE.
  2. **Crédito posterior entre percepción y razonamiento**, escalón B.
     - Bajar de 10 a 3 o menos imágenes nombradas por dígito, atacando la causa medida: desde
       cero, enseñar una imagen generaliza igual a su dígito que a los demás, g = h.
     - MNIST-addition con N cifras: salir antes de la meseta de ~0.5 por dígito. Salía entre el
       ejemplo 1 500 y el 10 000 según la semilla, así que N = 4 a veces y N = 15 nunca llegaban
       en una pasada.
     - Reglas desconocidas que no sean la suma, y conceptos nuevos.
  3. **Lenguaje:** la serie con tope triple decidía el criterio F; ya medida, el criterio F no se
     cumple, así que corresponde reemplazar el mecanismo de secuencias.
  4. **Jerarquía:** no se agregan niveles. El área recurrente de atención, solo como prueba barata
     en MNIST y después en el régimen válido. Si no pasa su criterio, la línea se cierra por ahora.
  5. **Razonamiento:** se congela el Thinker y se mide con benchmarks externos, SCAN, MLC y bAbI,
     con prioridad en la transferencia a reglas nuevas. Después, las regresiones con todo
     encendido.

### 8.5 Líneas exploratorias: cambios de dominio

Relevamiento exploratorio (metadato: 2026-12-21). Laplace, Fourier y los números complejos vuelven
simple en otro dominio un problema difícil en el original: la convolución pasa a ser un producto y la
ecuación integrodiferencial, una algebraica. La pregunta es si un cambio de dominio de ese tipo ataca
alguno de los problemas abiertos medidos:

- (a) el olvido en los bancos externos: la proyección con necesidad lleva el MNIST permutado de A-GEM
  de 46.9 a 73.1 %, lejos del 89 a 95 % publicado ([6.9](06a-resultados-6.1-a-6.18.md#69-proyección-con-necesidad-y-mundo-con-recurrencia-etapa-5-tercera-prueba), [9.1](09-comparacion-externa.md#91-comparación-externa));
- (b) la velocidad en una pasada: el acierto en línea queda 22 a 26 puntos debajo de SGD;
- (c) el reaprendizaje lento después de un cambio de reglas: mediana de 2 503 pasos contra 321 de la
  tabla ([6.2.9](06a-resultados-6.1-a-6.18.md#629-necesidad-6-período-crítico-y-salida-de-la-etapa-4));
- (d) anticipar con historia: la entrada trae solo el símbolo actual y el anterior;
- (e) el MNIST dividido por clases sin repaso: 19 %.

**Método.** Cada concepto tiene una prueba de concepto chica, de minutos, fuera del mundo y fuera del
default, contra el default y contra un control del mismo tamaño. Semillas piloto: 100 y 101 eligen
la tasa de cada aprendiz en su grilla, extendida hacia el lado de la elegida cuando quedaba en el
borde; 102 a 121 miden (102 a 111 en el banco de modos). Los IC son de 95 %, t pareados por semilla.
Script `experiments/exploracion_dominios.py`, tests `tests/test_exploracion_dominios.py` y
resultados en `results/exploracion/dominios/`. Nada de esta sección pasa al default: lo que vale la
pena va a una prueba formal preinscrita.

| Concepto | Problema | Base biológica | Prueba de concepto | Resultado | Veredicto |
|---|---|---|---|---|---|
| 1. Historia en el dominio de Laplace | (d), (c) | Medida en parte: espectro de constantes de tiempo en la corteza entorrinal lateral de la rata y en la entorrinal del mono; el circuito que invierte la transformada es una propuesta | Secuencias de orden 2 con reglas que cambian cada 3 000 pasos: entrada vigente, retardos exactos y trazas de Laplace con el mismo número de líneas | Con H3c, la historia paga: +10 a +23 puntos en línea con 68 líneas. Con el mismo número de líneas, los retardos ganan en las 6 comparaciones, una al borde del IC. Con la salida en log-odds, la entrada vigente llega a 0.97 y la historia agrega a lo sumo 0.7 puntos | No vale tal cual. La historia por retardos, solo en un mundo con dependencias más largas y largo de ciclo variable |
| 2. Diagonalizar el aprendizaje en modos | (b), (a) | Matemática. Extraer modos con un circuito lateral hebbiano es un resultado matemático (3.8); usarlos para cambiar la traza de la plasticidad no está medido | MNIST permutado corto: la traza presináptica en la base propia de la entrada, con velocidad propia por modo o con consolidación por modo, dura o suave | Velocidad por modo: +16.9 puntos en línea sobre la mejor tasa escalar, el 93 % de la distancia a SGD. Consolidación suave: +3.9 de acierto final, +0.4 sobre la dura | Vale: prueba formal de la velocidad por modo en los bancos externos. La consolidación suave, como variante de la proyección vigente |
| 3. Multiplexación en frecuencia y en fase | (c), enrutamiento | Medida: ráfagas y precesión de fase. La comunicación por coherencia tiene correlatos medidos y su papel causal está en discusión | Sin prueba propia en tasas: la unión por suma de fases se midió en el concepto 4 | — | No se puede decir en tasas. Se reabre si el sustrato vuelve a spikes |
| 4. Expansión a más dimensiones | (b), (d), composición | Medida para la expansión rala del cerebelo y del cuerpo de los hongos y para las subunidades dendríticas; la unión holográfica es matemática | Banco de conjunciones: 128 unidades fijas (densa, rala o por fases) o ramas dendríticas, contra H3c y una oculta de 128 que aprende | Rala: +5.6 puntos en línea, 0.9 en 2 880 presentaciones contra 13 320; fases: +5.0; ramas: +3.0; densa al azar y oculta de 128: sin diferencia | Vale: prueba formal de una capa rala fija en el cerebro, con la energía contada |
| 5. Hallazgo derivado: error de salida en log-odds | (c), (b) | Parcial: la plasticidad por meseta dendrítica no necesita spikes somáticos coincidentes | Los tres bancos, con la salida que aprende con d = t − e en lugar de la regla de H3c | Tras un cambio de tablas, el cerebro vuelve a aprender en 20 de 20 semillas, mediana de 725 presentaciones, contra 6 de 20 con H3c; +10.6 puntos en línea en MNIST | Vale, primera en el orden |

**1. Historia en el dominio de Laplace.**

- **Qué es.** Un banco de integradores con fuga de muchas constantes de tiempo. Cada línea es la
  transformada de Laplace real de la historia de un símbolo en un valor de s, y una lectura lineal
  aproxima la inversa: qué pasó hace cuánto, con una resolución que empeora en proporción al tiempo
  transcurrido, es decir, invariante de escala ([Shankar y Howard 2012](https://doi.org/10.1162/NECO_a_00212);
  [Howard et al. 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC3965792)).
- **Base biológica, medida en parte.** La población de la corteza entorrinal lateral de la rata
  codifica el tiempo de la experiencia, de segundos a horas ([Tsao et al. 2018](https://doi.org/10.1038/s41586-018-0459-6)).
  En la corteza entorrinal del mono, neuronas que responden al inicio de una imagen vuelven a su
  línea de base con un espectro de constantes de tiempo, como la transformada real de Laplace
  ([Bright et al. 2020](https://doi.org/10.1073/pnas.1917197117)). Las células de tiempo del
  hipocampo, la inversa, están medidas; el circuito que invierte, no.
- **Predicción que podía fallar.** Con el mismo número de líneas, las trazas superan a los retardos
  exactos cuando la historia necesaria excede lo que cubren los retardos.
- **Prueba.** Una fuente con reglas de orden 2 cuyo atractor es un ciclo, generadas con el algoritmo
  de W2. La regla cambia cada 3 000 pasos, 60 000 pasos por vida. Condiciones: «nuevas12», ciclos
  nuevos de largo 12 como en W2; «nuevasL», largo al azar entre 8 y 16; «vuelven», tres tablas que se
  repiten en orden. El mismo H3c de ocultas 32 y 32 recibe la entrada vigente (símbolo actual y
  anterior, 8 líneas), los últimos D símbolos (retardoD, 4D líneas) o el símbolo actual más N trazas
  por símbolo con τ geométricas de 1 a 64 pasos (laplaceN, 4 + 4N líneas). Pares del mismo tamaño:
  retardo5 contra laplace4 (20 líneas) y retardo17 contra laplace16 (68). Referencia: la tabla de
  pares. Medida: acierto en línea; la recuperación (pasos hasta volver al 90 % del acierto previo al
  cambio) solo se lee donde el acierto previo es alto.

  | Entrada (tasa) | Líneas | Nuevas, largo 12 | Nuevas, largo 8 a 16 | Vuelven |
  |---|---|---|---|---|
  | Vigente: actual y anterior (0.003) | 8 | 0.525 | 0.531 | 0.674 |
  | Retardos, 5 símbolos (0.003) | 20 | 0.579 | 0.594 | 0.872 |
  | Laplace, 4 trazas (0.003) | 20 | 0.561 | 0.561 | 0.756 |
  | Retardos, 17 símbolos (0.1) | 68 | 0.991 | 0.755 | 0.977 |
  | Laplace, 16 trazas (0.01) | 68 | 0.624 | 0.627 | 0.908 |
  | Vigente con salida en log-odds (0.1) | 8 | 0.971 | 0.968 | 0.982 |
  | Laplace, 16 trazas, con salida en log-odds (0.1) | 68 | 0.970 | 0.970 | 0.989 |
  | Tabla de pares (referencia) | — | 0.997 | 0.997 | 0.997 |

  Acierto en línea, media de 20 semillas. Diferencias pareadas en puntos, IC 95 %:

  | Comparación | Nuevas, largo 12 | Nuevas, largo 8 a 16 | Vuelven |
  |---|---|---|---|
  | Laplace 4 − retardos 5 (20 líneas) | −1.8 [−3.5, −0.0] | −3.3 [−5.6, −1.0] | −11.6 [−13.4, −9.8] |
  | Laplace 16 − retardos 17 (68 líneas) | −36.7 [−39.1, −34.3] | −12.8 [−16.0, −9.6] | −6.9 [−8.7, −5.2] |
  | Laplace 16 − vigente | +9.8 [7.3, 12.4] | +9.6 [7.8, 11.4] | +23.4 [20.3, 26.4] |
  | Laplace 16 − vigente, ambas con salida en log-odds | 0.0 [−0.3, 0.3] | +0.3 [−0.2, 0.8] | +0.7 [0.3, 1.0] |

- **Lectura.** La predicción falla: con el mismo número de líneas, los retardos exactos ganan a las
  trazas en las 6 comparaciones, una de ellas con el IC al borde del 0, también cuando la historia
  necesaria (hasta 15 pasos) excede lo que cubren 5 retardos. La compresión invariante de escala no
  paga en horizontes de 16 pasos o menos; su ventaja esperada está en horizontes mucho más largos que
  el número de líneas. Con H3c, la historia ayuda sobre todo cuando las reglas vuelven (+23.4
  puntos): la historia identifica qué tabla rige.
  Con la salida en log-odds (concepto 5), la entrada vigente ya llega a 0.97 y la historia agrega a
  lo sumo 0.7 puntos: en reglas de orden 2, la historia compensaba sobre todo la lentitud de la regla
  de salida.
- **Hallazgo sobre los mundos.** Los ciclos de W2 a W4 tienen largo fijo 12
  (`results/mundo/criterios_necesidad_e5d.json`), así que el próximo símbolo es el de 11 pasos
  atrás, cualquiera sea la tabla: 17 retardos dan 0.991 aunque las reglas cambien, y bajan
  a 0.755 con largo variable. Una memoria de 12 pasos volvería invisible el cambio de reglas del
  mundo. Toda prueba de historia en el mundo necesita largo de ciclo variable; si no, mide el
  artefacto.
- **Veredicto.** Las trazas de Laplace tal cual no valen una prueba formal. La historia por retardos,
  como las células de tiempo, vale solo en un mundo con dependencias más largas que el par actual y
  anterior y con largo de ciclo variable.

**2. Diagonalizar el aprendizaje en modos.**

- **Qué es.** En una red lineal, en la base de los vectores singulares de la correlación entre
  entrada y salida, el aprendizaje se desacopla en modos independientes, y cada modo aprende en un
  tiempo inversamente proporcional a su intensidad ([Saxe, McClelland y Ganguli 2013](https://arxiv.org/abs/1312.6120)).
  El cambio de base hace lo que Fourier con un sistema lineal invariante: diagonaliza. Tres usos:
  - velocidad propia por modo: la traza presináptica x pasa a x P, con P = m (S + ε m I)⁻¹, S la
    covarianza móvil de la entrada y m su autovalor medio; los modos débiles dejan de ser lentos;
  - consolidación dura por modo: P = I − U Uᵀ, con U los modos de las tareas anteriores que
    explican la fracción τ de su energía, como la proyección de HLOP y GPM;
  - consolidación suave por modo: P = (I + R/α)⁻¹, R la correlación acumulada de las tareas
    anteriores y α en unidades de su autovalor medio; en la base propia, cada modo se protege con el factor 1 / (1 + λ/α), como OWM
    ([Zeng et al. 2019](https://doi.org/10.1038/s42256-019-0080-x)).
- **Base biológica, matemática.** Un circuito lateral hebbiano extrae los modos (Oja y Sanger,
  [3.8](03-fundamentos-biologicos.md#38-consolidación-contra-la-interferencia)) y la inhibición lateral antihebbiana decorrela
  ([Földiák 1990](https://link.springer.com/doi/10.1007/BF02331346)); que esa información cambie la
  traza de la plasticidad no está medido.
- **Predicciones que podían fallar.** La velocidad por modo sube el acierto en línea al menos
  3 puntos sobre la mejor tasa escalar. Con la misma información, la consolidación suave no queda
  debajo de la dura.
- **Prueba.** MNIST permutado corto: 5 tareas de 10 000 imágenes, una pasada, lotes de 10, red
  784-256-256-10 con la regla H3c en lotes y 2 000 imágenes de test por tarea. Versión idealizada:
  álgebra lineal exacta y el fin de cada tarea como dato para las dos consolidaciones, para separar
  el concepto del disparo por sorpresa y del circuito hebbiano. Control de velocidad: H3c con la
  tasa de su grilla de mejor acierto en línea (0.1). Referencia no bioplausible: SGD con ReLU y
  softmax.

  | Aprendiz | Acierto en línea | Acierto final | BWT | Contra H3c, IC 95 % |
  |---|---|---|---|---|
  | H3c, tasa 0.03 (mejor acierto final) | 0.668 | 0.772 | −0.057 | — |
  | H3c, tasa 0.1 (mejor acierto en línea) | 0.683 | 0.749 | −0.083 | — |
  | Velocidad por modo (ε 0.3, tasa 0.3) | 0.853 | 0.776 | −0.136 | en línea +16.9 [15.6, 18.3] contra H3c 0.1 |
  | Consolidación dura (τ 0.9; 226, 48 y 11 modos) | 0.658 | 0.807 | −0.009 | final +3.5 [2.8, 4.3] contra H3c 0.03 |
  | Consolidación suave (α 10) | 0.669 | 0.811 | −0.013 | final +3.9 [3.3, 4.6]; contra la dura +0.4 [0.1, 0.7] final y +1.1 [1.0, 1.3] en línea |
  | Salida en log-odds (concepto 5) | 0.789 | 0.773 | −0.103 | en línea +10.6 [9.1, 12.1] contra H3c 0.1 |
  | Velocidad por modo con salida en log-odds | 0.887 | 0.787 | −0.146 | en línea +20.4 [18.9, 21.9] contra H3c 0.1 |
  | SGD con ReLU y softmax (referencia) | 0.864 | 0.836 | −0.085 | en línea +18.1 [16.6, 19.6] contra H3c 0.1 |

- **Lectura.** La velocidad por modo cierra 16.9 de los 18.1 puntos que separan a H3c de SGD en
  acierto en línea. Con la salida en log-odds sube 20.4 y queda 2.3 [2.1, 2.5] sobre SGD en línea,
  pero 4.9 [3.3, 6.5] debajo en acierto final. El acierto final no acompaña y el olvido crece:
  aprende más rápido sin proteger más. La consolidación suave iguala a la
  dura en acierto final y no frena lo nuevo en los modos débiles: la dura baja 1.0 punto el acierto en
  línea y la suave no lo mueve.
- **Veredicto.** La velocidad por modo vale una prueba formal en los bancos externos, primero
  idealizada y después con un circuito local de decorrelación. La consolidación suave vale como
  variante del proyector de la proyección vigente
  ([6.9](06a-resultados-6.1-a-6.18.md#69-proyección-con-necesidad-y-mundo-con-recurrencia-etapa-5-tercera-prueba)), con una
  ganancia esperada chica.

**3. Multiplexación en frecuencia y en fase.**

- **Qué es.** Una misma población transmite varias señales separadas en el tiempo fino: ráfagas
  contra spikes aislados ([Naud y Sprekeler 2018](https://doi.org/10.1073/pnas.1720995115)), la fase
  respecto de una oscilación, como la precesión de fase theta
  ([O'Keefe y Recce 1993](https://doi.org/10.1002/hipo.450030307)), y la comunicación por coherencia:
  una vía es eficaz cuando emisor y receptor oscilan en fase
  ([Fries 2005](https://doi.org/10.1016/j.tics.2005.08.011); [Fries 2015](https://doi.org/10.1016/j.neuron.2015.09.034)).
- **Base biológica.** Las ráfagas y la precesión de fase están medidas. La coherencia está medida;
  que cause el enrutamiento está en discusión. La separación de las fases theta en codificación y
  recuperación, para revertir lo aprendido, es un modelo
  ([Hasselmo, Bodelón y Wyble 2002](https://doi.org/10.1162/089976602317318965)).
- **En el sustrato vigente.** La red en tasas no tiene tiempo fino: la ráfaga ya es un valor esperado
  calculado junto con la tasa de eventos ([4.1](04-arquitectura.md#41-arquitectura-vigente-el-cerebro-en-tasas)). Lo
  que la fase agregaría se reduce a tres operaciones:
  - enrutar multiplicando una vía, lo mismo que las compuertas de contexto de
    [3.8](03-fundamentos-biologicos.md#38-consolidación-contra-la-interferencia), que necesitan inferir el contexto;
  - unir conceptos sumando fases, medido en el concepto 4 (fase128);
  - que la predicción vieja no bloquee el aprendizaje de la nueva, la función propuesta para las
    fases theta. En tasas, ese bloqueo existe y tiene una causa concreta: la saturación de la salida
    (concepto 5).
- **Veredicto.** No se puede decir en tasas: no hay una prueba de minutos que separe la fase de lo
  que ya miden los conceptos 4 y 5. Se reabre si el sustrato vuelve a spikes
  ([4.3](04-arquitectura.md#43-núcleo-en-spikes-motor-rust-y-corte-de-comparabilidad)), donde la fase es un canal real.

**4. Expansión a más dimensiones.**

- **Qué es.** Llevar la entrada a un espacio de más dimensiones donde el problema es lineal: las
  conjunciones pasan a ser separables por un hiperplano
  ([Cover 1965](https://doi.org/10.1109/PGEC.1965.264137)). Variantes:
  - ramas dendríticas como subunidades no lineales dentro de la neurona, que hacen de la piramidal
    una red de dos capas ([Poirazi, Brannon y Mel 2003](https://doi.org/10.1016/s0896-6273(03)00149-1));
  - expansión al azar y rala, como la de los granos del cerebelo y las células de Kenyon
    ([Litwin-Kumar et al. 2017](https://doi.org/10.1016/j.neuron.2017.01.030));
  - representaciones holográficas o hiperdimensionales, donde unir dos conceptos es una convolución
    circular, un producto en el dominio de Fourier ([Plate 1995](https://doi.org/10.1109/72.377968);
    [Kanerva 2009](https://doi.org/10.1007/s12559-009-9009-8)). En la versión por fases, unir es
    sumar fases, y con entrada one-hot los rasgos cos y sin de Θx son rasgos de Fourier al azar
    ([Rahimi y Recht 2007](https://papers.nips.cc/paper/3182-random-features-for-large-scale-kernel-machines)).
    Fasores como tiempos de spike respecto de una oscilación:
    [Frady y Sommer 2019](https://arxiv.org/abs/1901.07718).
- **Base biológica.** Medida para la expansión rala: la conectividad de granos y células de Kenyon y
  su dimensión. Las ramas como subunidades salen de simulaciones biofísicas con propiedades
  dendríticas medidas. La unión holográfica es matemática y su versión por fases, una propuesta
  teórica.
- **Predicción que podía fallar.** 128 unidades fijas con solo la salida aprendiendo llegan a 0.9
  en menos presentaciones que H3c con dos ocultas que aprenden; una expansión densa al azar no.
- **Prueba.** El banco de conjunciones ([6.2.4](06a-resultados-6.1-a-6.18.md#624-banco-de-conjunciones-la-causa-y-el-sustrato)),
  48 000 presentaciones, con las tablas fijas o cambiadas a la mitad. Todos con la regla de salida
  de H3c. Control de tamaño: una oculta de 128 que aprende y la expansión densa al azar de 128.

  | Aprendiz | Tasa | Acierto en línea | Llegan a 0.9 | Presentaciones hasta 0.9 | Contra H3c, en línea (IC 95 %) | Con cambio: recuperan, mediana |
  |---|---|---|---|---|---|---|
  | H3c, ocultas 32 y 32 (default) | 0.1 | 0.926 | 17 de 20 | 13 320 | — | 6 de 20; mediana censurada en 24 000 |
  | Una oculta de 128 que aprende | 0.01 | 0.919 | 17 de 20 | 13 560 | −0.7 [−3.8, 2.4] | 1 de 20 |
  | Expansión densa al azar, 128 | 0.01 | 0.901 | 15 de 20 | 18 120 | −2.5 [−5.7, 0.7] | 1 de 20 |
  | Expansión rala, 16 de 128 activas | 0.1 | 0.982 | 20 de 20 | 2 880 | +5.6 [3.2, 8.1] | 3 de 20 |
  | Ramas dendríticas, 4 × 32 | 0.01 | 0.956 | 20 de 20 | 6 480 | +3.0 [0.9, 5.1] | 2 de 20 |
  | Unión por fases, 64 fasores | 0.1 | 0.976 | 20 de 20 | 4 320 | +5.0 [2.8, 7.2] | 10 de 20, 20 235 |
  | Código tabular, una línea por conjunción (referencia) | 1.0 | 0.999 | 20 de 20 | 2 400 | +7.4 [5.1, 9.6] | 12 de 20, 10 832 |

  Las presentaciones cuentan ventanas de 2 400; la que no llega cuenta 50 400.
- **Lectura.** La ganancia viene del código ralo o conjuntivo, no del tamaño: la expansión densa y la
  oculta de 128 que aprende no se separan de H3c. La rala aprende las conjunciones 4.6 veces más
  rápido. Después del cambio de tablas, ninguna representación por sí sola vuelve a aprender: ni el
  código tabular, que tiene una línea por conjunción, recupera en 8 de 20 semillas. El límite está
  en la regla de salida (concepto 5). La energía no se midió: la rala tiene 16 unidades activas, y
  una prueba formal debe contarlas.
- **Veredicto.** Vale una prueba formal: una capa rala fija en el cerebro, en el mundo, con la
  energía contada y con la salida del concepto 5.

**5. Hallazgo derivado: el error de salida en el dominio log-odds.**

- **Observación.** Con la regla de H3c, el cambio de una salida es d = (p − pb) e / amp ≈
  gain e (1 − e) (t − e). Una salida saturada no cambia: si e → 1 cuando la respuesta correcta es
  otra, la ganancia gain (1 − e), el análogo de la SST local, se anula; si e → 0 cuando debía
  responder, se anula el factor e. En el dominio log-odds el error es lineal: d = t − e, el cambio
  del potencial que pide la entropía cruzada. Es el cambio de dominio de la salida que vuelve lineal
  el error.
- **Base biológica, parcial.** En CA1, las mesetas dendríticas potencian entradas que no coincidieron
  con spikes ni con despolarización somática ([Bittner et al. 2017](https://doi.org/10.1126/science.aan3846)),
  en las dos direcciones ([Milstein et al. 2021](https://elifesciences.org/articles/73046)): la
  plasticidad no necesita la tasa propia como factor. Que la enseñanza apical compare en log-odds no
  está medido.
- **Resultados.** Solo cambia la salida; las ocultas siguen con H3c y retroalimentación fija.
  - Conjunciones con cambio de tablas: el mismo cerebro recupera en 20 de 20 semillas, mediana de
    725 presentaciones, contra 6 de 20 con H3c; acierto en línea +23.6 puntos [19.7, 27.4]. Con la
    expansión rala o por fases, 289 y 214 presentaciones, como el código tabular (242).
  - Conjunciones con tablas fijas: +6.6 puntos en línea [4.4, 8.8]; 20 de 20 llegan a 0.9, en
    4 800 presentaciones.
  - Secuencias con reglas que cambian cada 3 000 pasos (concepto 1), con la entrada vigente: el
    acierto en línea pasa de 0.525 a 0.971, +44.5 puntos [43.4, 45.6], y vuelve al 90 % del acierto
    previo en una mediana de 237 pasos en todos los cambios, contra 1 811 pasos y el 71 % de los
    cambios con H3c. La tabla de pares da 0.997.
  - MNIST permutado corto: +10.6 puntos en línea [9.1, 12.1] contra la mejor H3c.
- **Lectura.** El reaprendizaje lento de (c) tiene, en estos bancos, una causa concreta: lo aprendido
  satura la salida y la regla no puede desaprenderlo. Los aprendices H3c del banco de secuencias
  eligen la tasa más baja de la grilla aun después de extenderla dos veces (0.003, con la curva casi
  plana hasta 0.01), coherente con evitar la saturación; los de salida en log-odds tienen el óptimo
  adentro (0.1).
- **Veredicto.** Vale una prueba formal, primera en el orden: es el cambio más chico, una línea de la
  regla, con el efecto mayor. La prueba formal está en
  [6.12](06a-resultados-6.1-a-6.18.md#612-error-de-salida-en-el-dominio-log-odds-prueba-formal): cumplió y pasó al default. Predicción a preinscribir: la mediana de pasos para volver al 90 % del
  acierto previo baja de 2 503 a menos de 1 000 en W2
  ([6.2.9](06a-resultados-6.1-a-6.18.md#629-necesidad-6-período-crítico-y-salida-de-la-etapa-4)) y de 1 112 con reglas nuevas en
  W4 ([6.10](06a-resultados-6.1-a-6.18.md#610-un-mundo-en-el-que-la-inteligencia-paga-w4-etapa-5-cuarta-prueba)), sin acortar la
  vida.

**Orden propuesto para las pruebas formales.**

1. Salida en log-odds en el cerebro, en W2 y en W4, el mundo de evaluación: (c); y en los bancos
   externos: (b). **Hecha** ([6.12](06a-resultados-6.1-a-6.18.md#612-error-de-salida-en-el-dominio-log-odds-prueba-formal)):
   cumplió los cuatro criterios en W4 y pasó al default.
2. Velocidad por modo con salida en log-odds en los bancos externos de una pasada: (b). **Hecha**
   en versión local ([6.14](06a-resultados-6.1-a-6.18.md#614-velocidad-propia-por-modo-local-prueba-formal)): ganó en los
   bancos y en W4, y pasó al default con el balance corregido por la auditoría de 6.15.
3. Capa rala fija en el cerebro, con la energía contada: (b) y composición. **Hecha**
   ([6.20](06b-resultados-6.19-a-6.35.md#620-capa-rala-fija-en-el-cerebro-prueba-formal)): en W4 anticipa +0.014 y vive 3 624
   pasos menos, porque la capa cuesta más energía de la que devuelve; no pasa al default y queda como
   candidata.
4. Consolidación suave por modo como proyector de la proyección vigente, con el disparo por
   sorpresa: (a).
5. Historia por retardos, solo en un mundo con dependencias más largas que el par actual y anterior y
   con largo de ciclo variable: (d).

Quedan fuera: las trazas de Laplace tal cual, que no ganaron a los retardos del mismo tamaño en los
horizontes medidos, y la fase en tasas. Ninguna prueba de esta sección atacó (e).

### 8.6 Revisión de lo descartado

Relectura de lo que quedó fuera del default, de 6.7 a 6.34, en el [registro negativo](07-resultados-negativos.md#7-registro-de-resultados-negativos) y entre
las piezas borradas del código, con la regla 9 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas). Metadato: 2026-12-26. No se corrió nada
nuevo. Una pérdida cuenta como daño si su IC del 95 % queda entero del lado malo y su media llega al 10 % del valor del default. Ganar
en una prueba vieja no garantiza ganar hoy: donde el control era un default anterior, se dice.

**Grupo 1. Quedaron fuera por un corte, por la exigencia de dos mundos o por falta de vidas: vuelven a la cola.** En orden de
ganancia esperada y costo. El costo es de CPU en la máquina actual.

| Pieza | Qué gana [IC 95 %] | Qué pierde o queda en duda [IC 95 %] | Por qué quedó fuera | Qué falta y costo |
|---|---|---|---|---|
| 1. Sueño de episodios ([6.26](06b-resultados-6.19-a-6.35.md#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)) | Acierto final en los tres bancos: +41.2 [38.6, 43.8], +20.4 [18.9, 21.8] y +16.2 [15.1, 17.3] puntos | Pong que evoluciona: −1.85 niveles [−3.48, −0.22] en 20 vidas, un 13 %, que contaría como daño; en 40 piloto, −0.30 [−0.98, 0.38] | Un mundo que empeora en el examen | Nada: con 90 vidas nuevas, −0.12 niveles [−0.61, 0.36]. **En el default desde 0.3.0** |
| 2. Silencio de la vida, explorar solo cuando nada enseña ([6.35](06b-resultados-6.19-a-6.35.md#635-el-silencio-de-la-vida-explorar-solo-cuando-nada-de-lo-que-pasa-enseña)) | MountainCar: +26.1 de retorno [15.5, 36.6]; Acrobot: +123.1 [42.1, 204.1] (IC 97.5 %) | W4: −2 922 pasos [−4 641, −1 203], un 10 %, después del destete | Mínimo de 5 de 10; medida después con la regla 9 | Nada: la forma corregida, que no explora mientras lo que sabe la sustenta, gana en los dos y no daña W4 (+443 [−905, 1 790]) ni otro mundo. **Entra a la versión nueva** |
| 3. El crítico lee solo la entrada ([6.34](06b-resultados-6.19-a-6.35.md#634-velocidad-por-modo-y-tasa-por-separado-qué-quitó-cada-cambio)) | MountainCar, piloto: 4 de 10 llegan, contra 0 | Sin medir en otros mundos | No se rechazó: es nueva | Piloto en cuatro mundos, 1 h; prueba, unas 9 h |
| 4. Modo de bajo consumo ([6.30](06b-resultados-6.19-a-6.35.md#630-modo-de-bajo-consumo-la-deuda-baja-la-actividad-de-las-ocultas)) | 18 a 33 % menos de spikes en los juegos | Pong que evoluciona: −0.55 niveles [−1.35, 0.25]; el extremo es un 9.4 %, dentro del margen. En duda la sesión de Pong y Breakout | Un mundo no concluyente y empate con una red más chica | W4, 136 pares: 1.6 h. No mejora el aprendizaje |
| 5. Retroalimentación que aprende (Kolen-Pollack), hoy fija al azar | Nunca se midió con un criterio | Nunca se midió | Borrada del núcleo en spikes por la regla de red única; la red en tasas la conserva sin usar | Llevarla al cerebro; piloto en W4 y dos bancos: 1 h |
| 6. Tercer factor en las ocultas ([6.25](06b-resultados-6.19-a-6.35.md#625-velocidad-de-aprendizaje-repaso-despierto-y-tercer-factor-en-las-ocultas)) | Breakout: +1.10 ladrillos [−0.50, 2.70], en duda | Nada demostrado: Pong, tasa final +0.001 [−0.025, 0.027] con 100 vidas; W4, vida +14 [−791, 819]. Gasta 6 % más en Breakout | No ganó en ningún mundo con 20 vidas en Breakout | Breakout, 60 pares: 2.5 h |
| 7. Predicción larga ([6.28](06b-resultados-6.19-a-6.35.md#628-curiosidad-y-memoria-temporal-la-novedad-como-premio-y-la-predicción-larga)) | Pong que evoluciona: +0.83 niveles [−0.07, 1.73], en duda | W4: anticipación −0.004 [−0.008, −0.000], menor. Gasta 11 a 36 % más | No ganó en ningún mundo con 30 vidas | Pong, 90 pares: 3 h |
| 8. Valor de lo desconocido, peso 10 ([6.29](06b-resultados-6.19-a-6.35.md#629-curiosidad-por-progreso-al-aprender-y-el-valor-de-lo-desconocido)) | MountainCar, piloto: 8 de 10; CartPole: llega 3 324 pasos antes [1 025, 5 623] | Pong, tasa final −0.070 [−0.143, 0.002], en duda | Una de seis medidas bajo el corte | Reserva de la 2, que hace lo mismo sin escribir en el actor |
| 9. Temperatura por la tendencia ([6.24](06b-resultados-6.19-a-6.35.md#624-regulación-compuerta-de-la-acción-y-temperatura-por-la-tendencia)) | MountainCar: 16.7 spikes menos por paso [7.1, 26.3] | Pong que evoluciona: −1.24 niveles [−2.77, 0.29], en duda | Ganaba en un solo mundo | Pong, 90 pares: 3 h. Ganancia esperada casi nula |

**Compatibles para ir juntas en la versión nueva: 1, 2, 3, 4 y 5.** Actúan en lugares distintos: el sueño, la elección del acto, el
crítico, el umbral de las ocultas y la retroalimentación. Están comprobadas juntas en el código solo la 1 y la 2. La 6 también cabe, pero escribe en las
mismas ocultas que el sueño. La 7 hoy no se combina con el sueño, y la 8 no se combina con la 2.

**Grupo 2. Sirven en ciertas condiciones, o se midieron contra una red que ya no es el default.**

| Pieza | Dónde sirve | Dónde falla | Qué haría falta |
|---|---|---|---|
| Consolidación en la sinapsis ([6.27](06b-resultados-6.19-a-6.35.md#627-consolidación-en-la-sinapsis-variables-lentas-en-el-actor-el-crítico-y-toda-la-red)) | Política madura y mundo quieto: de 82 a 14 errores en 10 vidas de Pong | Mundo que evoluciona: −1.4 niveles [−2.2, −0.6], un 14 %. Desde el nacimiento, peor en 6 piloto, sin IC | Saber cuándo el mundo está quieto. Cuatro señales propias no alcanzaron ([6.32](06b-resultados-6.19-a-6.35.md#632-elegir-entre-la-red-que-aprende-y-su-promedio-diagnóstico-previo-y-cierre-de-la-línea)). Sirve donde se sepa de antemano |
| Dos vías con vínculo sujeto a la necesidad ([6.31](06b-resultados-6.19-a-6.35.md#631-actor-de-dos-vías-con-el-vínculo-sujeto-a-la-necesidad-diagnóstico-previo)) | Mundo quieto: 3.0 errores menos por vida, de 4 [1.3, 4.7] | Tras un salto de 8 niveles, 21 % más de errores. Cuando evoluciona, −0.85 niveles [−1.64, −0.06], un 8 %: menor que el margen | Una vida entera, no desde una copia madura |
| Repaso despierto ([6.25](06b-resultados-6.19-a-6.35.md#625-velocidad-de-aprendizaje-repaso-despierto-y-tercer-factor-en-las-ocultas)) | W4: anticipa +0.006 [0.002, 0.011]. Breakout: +2.43 ladrillos [−0.09, 4.94], en duda | W4: −3 385 pasos [−4 633, −2 136], un 12 %, por energía: sin cobrarlo, +346 en piloto. Pong, tasa final: −4 %, menor | Que cueste menos: repasar menos, o solo donde la energía sobra |
| Curiosidad, la novedad como premio ([6.28](06b-resultados-6.19-a-6.35.md#628-curiosidad-y-memoria-temporal-la-novedad-como-premio-y-la-predicción-larga)) | MountainCar: +41.9 de retorno [26.3, 57.5], 13 de 20 vidas | Sesión de Pong: −0.57 [−0.86, −0.28], un 43 %. CartPole: −56 [−96, −15], un 13 % | No escribir el premio en el actor: es lo que hace el silencio de la vida |
| Explorar en la elección, sin silencio ([6.33](06b-resultados-6.19-a-6.35.md#633-explorar-en-la-elección-y-no-en-el-aprendizaje)) | MountainCar, piloto: 10 de 10 llegan | Sesión de Pong: −0.50 [−0.64, −0.37], con 11 883 pasos de atraso | El silencio de la vida, que en Pong no muestra daño en piloto (6.35) |
| Proyección ortogonal con necesidad ([6.9](06a-resultados-6.1-a-6.18.md#69-proyección-con-necesidad-y-mundo-con-recurrencia-etapa-5-tercera-prueba), [6.16](06a-resultados-6.1-a-6.18.md#616-proyección-con-necesidad-y-salida-en-log-odds-etapa-5-séptima-prueba)) | Los dos permutados: +26.2 y +11.3 puntos; 86.0 % en el de HLOP con la salida en log-odds | W4: −2 067 pasos [−2 963, −1 170], un 19 %, contra el default anterior a 6.12. No sirve en el dividido | Escribirla junto con la velocidad por modo: las dos cambian la misma traza y hoy se excluyen. Los permutados ya los cubre el sueño |
| Marcado y captura ([6.7](06a-resultados-6.1-a-6.18.md#67-consolidación-por-marcado-y-captura-etapa-5-primera-prueba)), borrada, en bff7a9f | Permutado de A-GEM: +18.5 puntos [14.6, 22.4], contra un default viejo | Dividido: −4.9 [−8.3, −1.5], un 26 % | Nada por ahora: la proyección y el sueño ganan más en el mismo banco |
| Sueño por presión ([6.18](06a-resultados-6.1-a-6.18.md#618-sueño-con-salida-en-log-odds-y-sueño-en-w4-etapa-5-octava-prueba)) | Permutado de A-GEM: 87.6 %, 4 puntos más que el de episodios, sin parear y con 20 veces más repasos | W4: −1 982 pasos [−3 413, −550], un 11 %, contra el default anterior a 6.14 | Dar más repasos al sueño de episodios |
| Unión por fases y ramas dendríticas ([8.5](#85-líneas-exploratorias-cambios-de-dominio)) | Banco de conjunciones: +5.0 [2.8, 7.2] y +3.0 [0.9, 5.1] puntos en línea, contra la salida de H3c | Nunca estuvieron en el cerebro ni se contó su energía | Medirlas con el default de hoy y con la energía contada, que fue lo que frenó a la capa rala |
| Consolidación suave por modo (8.5) | Final +3.9 puntos [3.3, 4.6] en un permutado corto, con álgebra exacta | Sin versión local | Un proyector incremental y local |
| Historia por retardos (8.5) | Reglas que vuelven | En W2 a W4 aprende el largo fijo del ciclo | Un mundo con ciclos de largo variable |
| Sin modos y tasa 0.1, el default de 6.12 (6.34) | MountainCar: 14 de 40 llegan, contra 2 | W4: −11 819 pasos [−15 079, −8 560], un 42 % | No volver: recuperar esa exploración con la pieza 3 |

**Grupo 3. Daño demostrado y grande: siguen fuera.**

| Pieza | Cifra |
|---|---|
| Sueño por necesidad con hipocampo de factores ([6.23](06b-resultados-6.19-a-6.35.md#623-sueño-por-necesidad-etapa-5-novena-prueba)) | W4: −7 093 pasos, un 25 %, y −0.065 de anticipación [−0.079, −0.050]. La reemplaza el sueño de episodios |
| Capa rala fija, sumada a las ocultas ([6.20](06b-resultados-6.19-a-6.35.md#620-capa-rala-fija-en-el-cerebro-prueba-formal)) | W4: −3 624 pasos [−4 677, −2 570], un 13 %; permutados: −15.1 y −11.3 puntos. Anticipa +0.014 en W4. En lugar de la primera oculta no se midió |
| Valor de lo desconocido con peso 100 | Pong, tasa final: −0.273 [−0.399, −0.147]; CartPole: −178 pasos [−246, −110] |
| Aprender solo con hambre (necesidad 3, [6.2.6](06a-resultados-6.1-a-6.18.md#626-necesidad-3-confirmación-del-cerebro-y-compuerta-por-defecto)) | −3 966 pasos de vida [−7 566, −366] y −0.13 de anticipación. La reemplaza g3 |
| Regla de la búsqueda evolutiva, en spikes ([6.1.5](06a-resultados-6.1-a-6.18.md#615-etapa-3-crédito-entre-capas)) | −13.3 puntos en la tercera capa [−15.4, −11.2] |
| Inhibición lateral local contra el colapso de dimensión, en spikes | De 30.4 a entre 28.0 y 18.4 puntos, en piloto y sin IC |

**Ni ganan ni dañan.** La compuerta de la acción (6.24) empata en los cinco mundos, porque casi nunca cierra. El progreso al aprender
(6.29) y elegir entre la red y su promedio (6.32) no se construyeron: la señal que necesitan no está. Las piezas borradas del núcleo en spikes
para frenar la deriva, la heterosináptica de suma cero y el escalado de los pesos, no cumplieron esa función. Las de la primera
generación, `Cortex` y el `Thinker`, son de otra red y no se trasladan.

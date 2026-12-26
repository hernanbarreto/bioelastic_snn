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

**Lo que se leyó antes de diseñar** (regla 7 de [2.5](#25-plan-de-investigación-por-etapas): lo que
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
  cota no actuó. @PAR@

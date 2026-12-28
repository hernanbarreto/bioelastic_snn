# bioelastic_snn

## 1. Resumen

BioElastic es una red neuronal bioinspirada que aprende online, muestra por muestra, con reglas
locales y sin gradientes globales. El objetivo, con plazo en diciembre de 2027, es la mejor red de
aprendizaje online bioinspirada: una mente sin cuerpo que vive en un mundo digital, movida por la
necesidad, que se regula, duerme y aprende sola. El aprendizaje lo gobierna la necesidad: ningún
organismo aprende porque sí, y la etapa en curso se evalúa por la vida en el mundo digital.

**Principio rector: inteligencia persistente y suficiente** (metadato: 2026-12-26; reglas completas en
[2.5](#25-plan-de-investigación-por-etapas), regla 10). Es la referencia para diseñar y juzgar cada pieza.

1. **El riesgo vital es que lo que se sabe deje de alcanzar,** porque aparece un desafío nuevo o porque cambia el
   entorno. Ese riesgo abre el aprendizaje.
2. **Alcanzado el máximo nivel que puede, y sin cambios, no hay riesgo.** La red deja de aprender eso, vive de lo
   que sabe y sigue atenta. Si todavía puede mejorar, sigue mejorando.
3. **Lo aprendido se conserva.** Lo nuevo no pisa lo anterior; si cambia una parte, se reaprende esa parte.
4. **No hay hambre de aprender.** Una necesidad permanente de aprender para vivir es incompatible con existir.
5. **Inteligencia es usar lo que se sabe en lo que nunca se vio** (metadato: 2026-12-27). Ante un problema nuevo, la red entiende qué
   tipo de problema es, ve qué herramientas propias sirven, de uno o de varios dominios, y juzga si alcanzan. Si alcanzan, las usa o
   las combina; si no, aprende solo lo que falta. Prueba y controles en el punto 23 de «Lo que sigue».

Estado: es el objetivo de diseño. La red actual no lo cumple todavía: sigue aprendiendo lo que ya domina. En los bancos externos
olvida mucho menos desde que duerme, y todavía olvida. Lo aprendido le sirve en un problema que se ve distinto solo si el mundo le da un rótulo común; hay una pieza, apagada, que lo logra sin él
([6.39](#639-usar-lo-aprendido-en-otro-problema-de-dónde-sale-lo-común)).

**En medición** (metadato: 2026-12-27). Todavía no forma parte de la red; cada línea entra a esta rama cuando se cierra.

| Línea | Qué busca | Qué se sabe hasta ahora | Rama |
|---|---|---|---|
| Capas | Que agregar capas mejore a la red | **Tres ejercicios, 100 semillas nuevas, iguales sinapsis:** tres capas con la vuelta que aprende y velocidad por modo dan 1.00, 0.82 y 0.81; una ancha, 0.75, 0.74 y 0.76; la regla vigente con tres, 0.46, 0.60 y 0.62. En W4, 1 000 vidas: +1 439 pasos, por la regla y no por más capas. En los juegos gana en CartPole, Pong y atrapar, y **sola daña Acrobot** (−466 contra −206). Con la exploración corregida gana en Acrobot, MountainCar, CartPole y Pong y no daña ninguno: las dos son el default desde la 0.4.0. Sigue la prueba de más capas ([6.37](#637-capas-que-pagan-la-vuelta-del-error-que-aprende)) | en el default; nacer en columna, apagada; sigue en `agent/capas` |
| Recuerdos que conviven | Que lo nuevo no pise lo anterior | **Calle cerrada, 430 pares nuevos:** domina el cambio en 13 130 pasos contra 17 260 y, al volver lo de antes, acierta 0.963 contra 0.859. Después de otros desafíos conserva CartPole entre 0.66 y 0.78, contra 0.01 sin ramas. **La forma completa no reemplaza al default 0.3.0:** gana en eso, en la calle, en la quietud de Pong y en energía, y daña las visitas a Pong bajo, el Pong alto (10 810 pasos después), el Pong que evoluciona (12.1 niveles contra 13.9) y la quietud en CartPole (0.969 contra 0.990). Buscando una forma que siga mejorando lo que sabe ([6.36](#636-una-vida-de-desafíos-olvidar-descansar-y-recordar-antes-de-aprender)) | fusionada, apagada; sigue en `agent/restituir` |
| Dormir | Si hace falta, o si alcanza con repasar en reposo | El repaso está demostrado en los bancos; que haga falta dormir para hacerlo, no | `agent/restituir` |
| Explorar solo si hace falta | Encontrar lo que nunca vio sin arriesgar lo que ya sostiene | **Entra a la versión que junta las piezas.** MountainCar, 40 pares: llega a la cima en 40 vidas contra 0. Acrobot, 60 pares: cumple en 60 contra 53 y 44 115 pasos antes. No daña W4 en 136 y otros 272 pares; Breakout queda en duda ([6.35](#635-el-silencio-de-la-vida-explorar-solo-cuando-nada-de-lo-que-pasa-enseña)) | fusionada, apagada |
| Necesidad de cada función | Sacar lo que sobra (regla 11) | Medida: cuatro piezas sobran solas, y sacarlas juntas atrasa el aprendizaje. La causa: a la red que ahorra, con la reserva llena, acertar casi no la premia. Abrir la compuerta por el fallo no alcanza; sigue el premio del propio desafío (24) ([6.38](#638-qué-es-necesario-auditoría-del-default)) | `agent/necesaria` |
| Usar lo que sabe en lo nuevo | Punto 5 del principio rector | **La red vigente solo lo hace porque el mundo le da un rótulo común; sin él, nada.** Una pieza lo logra sin rótulo ni premio, el marco propio, que separa su cuerpo del mundo: transfiere de atrapar a Pong (0.830 de acierto en los primeros 100 intentos contra 0.702 de la recién nacida, y domina en 9 396 pasos contra 17 414) y de Pong a atrapar (0.376 contra 0.296), 120 semillas sobre la 0.4.0. Soltar el hábito saturado resuelve el espejo sobre la 0.4.0: 3 163 pasos contra 35 414; costo, 1.8 % del nivel final de Pong. En medición, la red entera con los recuerdos ([6.39](#639-usar-lo-aprendido-en-otro-problema-de-dónde-sale-lo-común)) | fusionada, apagada |

El sustrato se elige por evidencia, en este orden: la red que mejor aprende, después la que aprende
más rápido y después la que menos energía consume ([2.5](#25-plan-de-investigación-por-etapas)).
Hoy es una red en tasas de piramidales de dos compartimentos, con plasticidad local por ráfagas en
valor esperado (H3c) en las ocultas, una retroalimentación que aprende (desde la 0.4.0), una salida que aprende con el
error en el dominio log-odds, un circuito lateral por capa que frena la plasticidad de los modos
fuertes de su entrada (velocidad propia por modo), una compuerta de necesidad, un sueño de episodios que
repasa lo que detecta que olvidó (desde la 0.3.0) y una exploración que solo actúa cuando nada de lo que pasa enseña (desde la 0.4.0)
([4.1](#41-arquitectura-vigente-el-cerebro-en-tasas)). En el banco de conjunciones iguala en acierto
a la mejor versión en spikes (0.955 contra 0.953), llega a 0.9 en 5 520 presentaciones de media
contra 13 680 y gasta 484 spikes esperados por inferencia contra 3 172
([6.2.4](#624-banco-de-conjunciones-la-causa-y-el-sustrato)). El nombre del repositorio, *snn*
(*spiking neural network*), es de cuando el sustrato era de spikes; el núcleo en spikes, en Rust,
sigue en `nucleo/` ([4.3](#43-núcleo-en-spikes-motor-rust-y-corte-de-comparabilidad)).

Las etapas 0 a 2 están cumplidas, la 3 quedó cerrada en su forma supervisada y la 4 está cumplida.
Necesidad 3 confirmó el cerebro: aprendiendo siempre vive más que la misma red sin plasticidad
(+12 224 pasos, IC 95 % [9 515, 14 934]) y que el reservorio que también aprende siempre (+6 218,
IC [2 832, 9 605]). En la prueba de salida, con 272 semillas nuevas, la plasticidad queda abierta
del todo durante la crianza, el período crítico, y después la gobierna la necesidad de energía o
de información (g3). Así cumple los 4 criterios: vive y anticipa igual que aprender siempre, con un
23 % menos de energía de aprender ([6.2.9](#629-necesidad-6-período-crítico-y-salida-de-la-etapa-4)).
Las compuertas que cierran desde el nacimiento (g2 y g3) anticipaban peor, y toda la pérdida estaba
en el primer tercio de la vida. La distancia con el techo sigue grande: el cerebro anticipa 0.65 y
vive 17 114 pasos de media, contra 0.98 y 30 000 de una tabla que conoce la estructura del mundo.
Después de un cambio de reglas, la mediana para volver al 90 % del acierto previo era de 2 500 a
2 900 pasos, contra 321 de la tabla. La causa resultó ser la saturación de la salida: la regla de H3c
no desaprende una salida saturada. Con el error de la salida en el dominio log-odds, que pasó al
default con 272 semillas nuevas en W4, el cerebro anticipa 0.827 contra 0.640, vive 18 767 pasos
contra 11 175 y vuelve a anticipar tras reglas nuevas en 609 pasos contra 1 061; en W2, en 881
pasos contra 2 503 ([6.12](#612-error-de-salida-en-el-dominio-log-odds-prueba-formal)). En los
bancos externos aprende más rápido en una pasada, olvida más y el acierto final no cambia. Con la
velocidad propia por modo, también en el default desde 6.14, anticipa 0.952 contra 0.830 y vive
28 794 pasos contra 18 807, con otras 272 semillas nuevas; tras reglas nuevas vuelve a anticipar en
336 pasos ([6.14](#614-velocidad-propia-por-modo-local-prueba-formal)).

Contra el estado del arte externo, en tres bancos públicos de aprendizaje continuo de una pasada
(MNIST permutado con los protocolos de A-GEM y de HLOP, y MNIST dividido por clases con el de
MIR), la red queda al nivel del aprendizaje sin protección y lejos de los métodos con
consolidación o memoria: 70.3 % contra 95.15 % de HLOP en el permutado de 10 tareas
([9.1](#91-comparación-externa)). La etapa 5 está en curso. Su primera prueba, consolidación local
por marcado y captura disparada por la sorpresa, subió el permutado de A-GEM de 46.9 a 65.4 % y no
movió el de HLOP. No cumplió su criterio ([6.7](#67-consolidación-por-marcado-y-captura-etapa-5-primera-prueba)). La segunda, proyección ortogonal hebbiana,
ganó en los dos permutados: 74.3 % en el de A-GEM, sobre el EWC publicado, y 81.9 % en el de HLOP.
En el mundo W2 acortó la vida. W2 no mide la memoria, porque sus reglas viejas no vuelven, así que
por la regla 6 de 2.5 la proyección no se borró. La tercera prueba la sujetó a la necesidad: volvió
a ganar en los dos permutados (+26.2 y +11.3 puntos). Para el mundo se diseñó W3, con estaciones que
vuelven, pero no pasó su validación: recordar sube la anticipación y no paga con claridad en vida.
W4 cambia la economía: una apuesta errada cuesta. Pasó la validación: la vida crece con el acierto
y recordar paga. Desde ahí es el mundo de evaluación, y en él la etapa 4 se sostiene. En W4 el
default ya recuerda las estaciones que vuelven, y la proyección solo agrega costo: vive 2 067 pasos
menos. W5, con estaciones que vuelven tras ausencias largas, no se pudo validar. La proyección
queda como candidata de bancos ([6.11](#611-memoria-de-largo-plazo-w5-etapa-5-quinta-prueba)).
La sexta prueba es un sueño con repaso generativo. Un hipocampo de asambleas hebbianas, sin guardar
ejemplos, reinstala patrones nuevos de cada clase y contexto; la red duerme cuando la presión de
sueño, que crece con el error de lo aprendido, supera un umbral. Saca al dividido por clases del
piso: 75.0 % contra 19.0 % (+56.0 puntos, 10 de 10), 7.1 debajo de ER, con el doble de memoria en bytes. En los
permutados sube a 80.9 % (+33.9) en el de A-GEM y a 78.5 % (+8.2) en el de HLOP. Con la salida en
log-odds del default, en la octava prueba, sube a 87.6 % en el permutado de A-GEM, a la par de SI
con gradiente, y a 86.8 % en el de HLOP; en el dividido aprende la tarea nueva y olvida más las
viejas, y el acierto final no sube con claridad (+2.3 puntos, IC [−2.9, 7.4]). En W4 el default no
olvida al volver una estación, así que W4 no mide lo que el sueño aporta, y dormir le cuesta 1 982
pasos de vida. Ese sueño, el generativo, queda como candidato fuera del default ([6.13](#613-sueño-con-repaso-generativo-etapa-5-sexta-prueba), [6.18](#618-sueño-con-salida-en-log-odds-y-sueño-en-w4-etapa-5-octava-prueba)).
La novena prueba es el sueño por necesidad, la primera que se decide con la regla 8 de 2.5. La red
duerme cuando detecta, sondeándose con su hipocampo, que olvidó lo que no está viendo. En el dividido
llega a 81.2 % contra 36.7 % del default, el mejor acierto del proyecto en ese banco, con un tercio
de los repasos, y gana también en los dos permutados (80.9 y 86.1 %). En W4 no cumple la no inferioridad: vive 7 093 pasos menos y anticipa 0.065 menos.
El daño está en las vidas que duermen. El diagnóstico previo aisló la causa: el hipocampo genera
conjunciones de orden 2 falsas, y cada sueño enseña lo que el mundo no produce. Queda como candidato
([6.23](#623-sueño-por-necesidad-etapa-5-novena-prueba)).
La décima prueba corrige esa causa: el hipocampo guarda episodios reales y la red duerme solo en ratos
seguros. Gana en los tres bancos (79.8, 83.5 y 87.6 %; +41.2, +20.4 y +16.2 puntos) y en W4 ya no daña: la
vida y la anticipación cumplen la no inferioridad. En el examen único, con 20 semillas, baja 1.85 niveles
en el Pong que evoluciona (IC [−3.48, −0.22]). En 90 vidas nuevas esa caída no se repite: −0.12 niveles (IC [−0.61, 0.36]).
**Es parte del default desde la versión 0.3.0.** No mejora ningún juego, y en CartPole gasta 20 % más de spikes
([6.26](#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)).
La séptima prueba suma la salida en log-odds a la proyección con necesidad. Supera a cada pieza sola
en los dos permutados: 86.0 % en el de HLOP, el mejor acierto final del proyecto en ese banco, y
76.7 % en el de A-GEM. Pero falla el control de daño en el de A-GEM: la tasa que protege allí aprende
la primera tarea 6.0 puntos más lento que la salida en log-odds sola, y no gana
([6.16](#616-proyección-con-necesidad-y-salida-en-log-odds-etapa-5-séptima-prueba)).
La capa rala fija de la exploración de 8.5, 128 unidades con 8 activas entre la entrada y las
ocultas, anticipa mejor en W4, 0.964 contra 0.950, pero cuesta 3.2 × 10⁻⁴ de energía por paso y
vive 3 624 pasos menos. No pasa al default y queda como candidata
([6.20](#620-capa-rala-fija-en-el-cerebro-prueba-formal)).

El balance de energía de W4 se auditó. El informado excluía la penalidad de las apuestas erradas y
salía positivo en condiciones que mueren en casi todas las vidas. Corregido, ninguna condición gana
energía después del destete; las conclusiones de la etapa 4 no cambian
([6.15](#615-auditoría-del-balance-de-energía)).

Pong es el primer banco de vida real ([6.19](#619-pong-banco-de-vida-real)). Usa el juego, la
codificación y la duración de DishBrain, con el azar calibrado a su control in silico. En los
minutos 6 a 20, el default hace 1.34 golpes por peloteo (IC [1.23, 1.45]), sobre los 1.14 de las
neuronas humanas, con la misma mejora. Un DQN chico con la misma entrada y el mismo presupuesto
hace 7.04: la red pierde la velocidad. A la larga gana la tasa final con dificultad fija, 0.965
contra 0.86 a 0.91 del RL. En un mundo que se vuelve más difícil en la misma vida llega al nivel 14,
contra 3.6 del DQN; el techo de ese tramo lo pone el código de 8 sitios.

La batería de juegos mide cada mejora contra externos y contra las versiones pasadas
([6.21](#621-batería-de-juegos-breakout-mountaincar-y-cartpole)). En Breakout de MinAtar, el default
rompe 4.68 ladrillos por episodio a los 200 000 pasos, a la par de los DQN y AC(0.8) publicados. Con
la misma entrada, un AC(λ) chico llega a 16.1 en todas las vidas, y el default solo aprende a seguir
la pelota en 8 de 30. En MountainCar, con el premio escaso, no explora: llega a la cima en 1 de 20
vidas, contra 8 y 9 de sus versiones pasadas y 20 del DQN. En CartPole gana al DQN y al AC(λ).

Con curiosidad, la novedad como premio cuando la energía baja, 13 de 20 vidas llegan a la cima de MountainCar, contra
ninguna del default con las mismas semillas. No pasa al default, porque empeora Pong, CartPole y W4
([6.28](#628-curiosidad-y-memoria-temporal-la-novedad-como-premio-y-la-predicción-larga)).

El progreso al aprender, como premio, no da señal en estos mundos. Un segundo crítico sin premio, que lleva cuánto queda por
conocer, resuelve MountainCar en 10 de 10 vidas piloto, y tampoco entra: con el mismo peso empeora Pong
([6.29](#629-curiosidad-por-progreso-al-aprender-y-el-valor-de-lo-desconocido)). El daño es lo que la señal escribe en el
actor; llevada solo a la elección del acto, daña menos el final y atrasa el aprendizaje ([6.33](#633-explorar-en-la-elección-y-no-en-el-aprendizaje)).
Expresada solo cuando nada de lo que pasa enseña, las 40 vidas de MountainCar llegan a la cima, contra ninguna del default. Así dañaba W4 después
del destete. Si además se calla mientras lo que la red sabe la sustenta, no daña ningún mundo y conserva la ganancia: en Acrobot, un juego que no se usó
para diseñarla, llega al dominio en 37 726 pasos contra 81 841. Entra a la versión que junta las piezas que ayudan ([6.35](#635-el-silencio-de-la-vida-explorar-solo-cuando-nada-de-lo-que-pasa-enseña)).

La primera generación, `Cortex` con el `Thinker`, queda como vara de comparación
([4.5](#45-línea-de-base-cortex-y-thinker)).

### Videos

Fragmentos cortos en GIF; cada uno enlaza al video completo. Las galerías completas están en
[6.19](#619-pong-banco-de-vida-real), [6.19.1](#6191-prueba-de-maestría) y
[6.21](#621-batería-de-juegos-breakout-mountaincar-y-cartpole).

**Versión 0.4.0** ([6.37](#637-capas-que-pagan-la-vuelta-del-error-que-aprende)), contra la 0.3.0 y el azar en la misma vida. La semilla no se eligió mirando: en cada juego es la vida de la 0.4.0 más cercana a la mediana de la
prueba de versión, y la vida grabada da el mismo número que la medida. En esa vida, la 0.3.0 rinde igual en Pong y en CartPole; en Acrobot y MountainCar no llega a la meta ni una vez en el último quinto de la vida.

| | |
|---|---|
| [![Pong: 0.4.0, 0.3.0 y azar](results/galeria/v040_pong_comparacion.gif)](results/version04/videos/pong_comparacion_s41002.mp4)<br>Pong: las dos redes terminan en el nivel 15 | [![CartPole: 0.4.0, 0.3.0 y azar](results/galeria/v040_carro_comparacion.gif)](results/version04/videos/carro_comparacion_s41106.mp4)<br>CartPole: 482 y 483 pasos en pie al final; 22 al azar |
| [![Acrobot: 0.4.0, 0.3.0 y azar](results/galeria/v040_acrobot_comparacion.gif)](results/version04/videos/acrobot_comparacion_s41046.mp4)<br>Acrobot: llega en 95 pasos; la 0.3.0 no llega | [![MountainCar: 0.4.0, 0.3.0 y azar](results/galeria/v040_montana_comparacion.gif)](results/version04/videos/montana_comparacion_s41021.mp4)<br>MountainCar: llega en parte de los intentos, 187 pasos de media; la 0.3.0 no llega |

**Versiones anteriores**

| | |
|---|---|
| [![Pong: final de la racha de 1 000 golpes seguidos sin errar](results/galeria/pong_racha_mil.gif)](results/pong/videos/maestria/racha_completa_8_s500.mp4)<br>Pong, maestría: la racha de 1 000 golpes seguidos sin errar (video completo de 80 s) | [![Pong: nivel 25 del mundo que evoluciona](results/galeria/pong_nivel25.gif)](results/pong/videos/maestria/maestria_8_s500_nivel25_maximo.mp4)<br>Pong, mundo que evoluciona: nivel 25, pelota 4,75 por paso y paleta de 6 |
| [![Pong: red actual, versión anterior y azar](results/galeria/pong_comparacion.gif)](results/pong/videos/medicion/comparacion_default_h3c_azar_s0.mp4)<br>Pong: red actual, versión anterior y paleta al azar en la misma vida | [![Breakout: red actual, versión anterior y AC(λ)](results/galeria/breakout_comparacion.gif)](results/juegos/breakout/videos/breakout_comparacion_s0.mp4)<br>Breakout de MinAtar: red actual, versión anterior y AC(λ) |
| [![MountainCar: comparación](results/galeria/montana_comparacion.gif)](results/juegos/montana/videos/montana_comparacion_s0.mp4)<br>MountainCar con premio escaso: comparación | [![CartPole: comparación](results/galeria/carro_comparacion.gif)](results/juegos/carro/videos/carro_comparacion_s0.mp4)<br>CartPole: comparación |
| [![MountainCar: primera llegada a la cima con curiosidad](results/galeria/curiosidad_montana.gif)](results/curiosidad/montana/videos/montana_primera_llegada_curiosidad_s4002.mp4)<br>MountainCar: primera llegada a la cima con curiosidad (candidata), junto a la red actual | [![Breakout: red actual y con curiosidad](results/galeria/curiosidad_breakout.gif)](results/curiosidad/breakout/videos/breakout_comparacion_curiosidad_s4000.mp4)<br>Breakout: red actual y con curiosidad (candidata), semilla 4000 |
| [![MountainCar: primera llegada a la cima con el valor de lo desconocido](results/galeria/desconocido_montana.gif)](results/progreso/montana/videos/montana_primera_llegada_desconocido_s210.mp4)<br>MountainCar: primera llegada a la cima con el valor de lo desconocido (candidata, semilla piloto 210), en el episodio 26, junto a la red actual | |

### Nivel de evidencia de cada mecanismo

| Mecanismo | Evidencia | Estado | Secciones |
|---|---|---|---|
| Piramidal de dos compartimentos con H3c; retroalimentación fija hasta la 0.4.0 | Prueba formal | Default | 6.1 |
| Sustrato en tasas | Prueba formal | Default | 4.1 |
| Salida en log-odds | Prueba formal, W4 con 272 semillas | Default | 6.12 |
| Velocidad propia por modo, local | Prueba formal, W4 con 272 semillas | Default | 6.14 |
| Período crítico y compuerta g3 por necesidad | Prueba formal, etapa 4 | Default | 6.2, 6.17 |
| Sueño con repaso generativo | Prueba formal: gana en los bancos, falla en W4 | Candidato | 6.13, 6.18 |
| Sueño por necesidad | Prueba formal: gana en los tres bancos, falla la no inferioridad en W4 | Candidato | 6.23 |
| Sueño de episodios, por necesidad y seguro | Prueba formal: gana en los tres bancos y no daña W4 ni, con 90 vidas nuevas, el Pong que evoluciona | Default desde 0.3.0 | 6.26 |
| Vuelta del error que aprende | Prueba formal junto con la exploración: gana en W4, Pong, CartPole, Acrobot, MountainCar y la vida de desafíos, y no daña Atrapar ni el MNIST dividido | Default desde 0.4.0 | 6.37 |
| Exploración en silencio, con la cuenta de sustento | Prueba formal, sola y junto con la vuelta | Default desde 0.4.0 | 6.35, 6.37 |
| Proyección ortogonal hebbiana | Prueba formal en los bancos | Candidato | 6.8, 6.16 |
| Capa rala fija | Prueba formal: no entra | Candidato | 6.20 |
| Compuerta de la acción | Prueba formal: sin efecto | Candidato | 6.24 |
| Temperatura por la tendencia de la utilidad | Prueba formal: inducida | Candidato | 6.24 |
| Trazas de Laplace, ramas dendríticas, unión por fases | Prueba de concepto | Exploratorio | 8.5 |
| Multiplexación por fase | Hipótesis: necesita sustrato en spikes | Objetivo | 8.5 |
| Repaso despierto | Prueba formal: no entra | Candidato | 6.25 |
| Tercer factor en las ocultas | Prueba formal: no gana en ningún mundo | Candidato | 6.25 |
| Consolidación en la sinapsis | Calibración: no pasa la compuerta, no se midió. Diagnóstico: filtra una política madura y atrasa a la red cuando el mundo cambia | Candidato | 6.27 |
| Dos vías con vínculo sujeto a la necesidad | Diagnóstico con compuerta, 20 semillas: conserva la mejora con dificultad fija y no evita el atraso. No está en el cerebro | Descartada en esta forma | 6.31 |
| Elegir entre la red y su promedio | Diagnóstico con compuerta, 10 semillas: ninguna señal propia decide a tiempo. No se construyó | Descartada; línea cerrada | 6.32 |
| Modo de bajo consumo | Prueba formal en los juegos: gasta 18 a 33 % menos, no concluyente en Pong y no se distingue de una red más chica | Candidato | 6.30 |
| Curiosidad: la novedad como premio | Prueba formal: explora en MountainCar y empeora Pong, CartPole y W4 | Candidato | 6.28 |
| Predicción larga: grupos prospectivos | Prueba formal: no gana en ningún mundo | Candidato | 6.28 |
| Curiosidad por progreso al aprender | Diagnóstico: sin señal, no se construyó | Descartado en estos mundos | 6.29 |
| Valor de lo desconocido: un segundo crítico sin premio | Calibración: resuelve MountainCar y no pasa la compuerta, empeora Pong; no se midió | Candidato | 6.29 |
| Explorar en la elección: preferencias aparte que solo sesgan el acto | Calibración: 7 de 10 vidas cumplen en MountainCar y no pasa la compuerta, 150 vidas: atrasa Pong; no se midió | Candidato | 6.33 |
| Silencio de la vida: explorar solo cuando nada enseña | Prueba formal en siete mundos. Con la cuenta de sustento gana en MountainCar y Acrobot y no daña ninguno; sin ella daña W4 | Entra a la versión que junta las piezas | 6.35 |
| El crítico lee solo la entrada | Diagnóstico en MountainCar, 10 semillas piloto. No está en el cerebro | Candidato, sin medir en otros mundos | 6.34 |
| Suficiencia: dejar de aprender lo que alcanza | Prueba formal, 20 pares: conserva Pong y en CartPole acierta 0.978 contra 0.991 | Candidato, en medición | 6.36 |
| Ramas: recordar antes de aprender | Prueba formal, 30 pares: conserva CartPole, 0.80 contra 0.03, y pierde en las visitas de Pong. Calle cerrada, 430 pares: gana en las tres medidas | Candidato, en medición | 6.36 |
| Notar al ver, sin esperar los fallos | Prueba formal, 100 a 400 pares: domina la vida de desafíos 14 420 pasos antes con la mitad del gasto, y en W4 vive 12 % menos | No entra sola; sigue sobre la 0.4.0 | 6.36 |
| Ramas que reconocen por lo que se ve | Prueba formal, 60 pares: gana a las ramas solas en las visitas de los tres desafíos; contra el default daña Pong bajo y atrasa el Pong alto | No reemplaza al default: con mantenimiento, 200 a 800 pares por mundo, daña seis medidas | 6.36 |
| Ramas solo en la acción | Prueba formal, 60 pares: conserva CartPole; con reconocer pierde 0.10 contra las ramas en toda la red | Candidato apagado; falta la transferencia | 6.36 |
| Soltar el hábito cuando pierde más de lo que cobra | Prueba formal sobre la 0.4.0: el espejo en 3 163 pasos contra 35 414; atrapar y la sesión de Pong mejoran, el nivel final de Pong baja 1.8 %, W4 igual en 1 000 vidas | Candidato a la versión que junta las piezas; falta Breakout; con los recuerdos, en medición | 6.39 |
| Marco propio: lo común sale del efecto de los actos | Prueba formal, 120 semillas sin símbolo sobre las dos bases: con ejes transfiere de Pong a atrapar y de atrapar a Pong, y la recién nacida domina antes | Candidato; con los recuerdos, en medición | 6.39 |
| Leer lo que anticipa | Prueba formal: acelera Pong, atrapar, MountainCar y Acrobot, y daña CartPole. La ventaja es del rótulo que da el mundo | No entra | 6.39 |
| Capas con la vuelta del error que aprende | Piloto, 3 semillas | Candidato, en medición | Lo que sigue, 19 |
| Herencia entre generaciones | Diseño | Posterior | Lo que sigue |

### Estado del plan

Una etapa empieza solo cuando la anterior cumple su criterio de salida, preinscrito antes de medir
([2.5](#25-plan-de-investigación-por-etapas)). Estado al 2026-12-27:

| Etapa | Estado | Resultado que la cierra o la bloquea |
|---|---|---|
| 0. Referencia reproducible | **Cumplida** | Se reproducen desde cero 128 de 131 comparaciones; las 3 restantes tienen la causa registrada ([10.5](#105-reproducción-de-la-referencia-etapa-0)) |
| 1. Neurona | **Cumplida** | Los 33 puntos de la superficie de sensibilidad, de ×0.5 a ×2 por parámetro, cumplen la etapa 2 y la estabilidad ([6.1.4](#614-etapa-1-superficie-de-sensibilidad)) |
| 2. Una capa | **Cumplida** | Una capa en spikes supera al reservorio en 10 de 10 semillas: MNIST +3.86, Fashion +2.32, CIFAR gris local +4.15, paridad de 4 bits +0.20 ([6.1.3](#613-etapa-2-una-capa)) |
| 3. Crédito entre capas | **Cerrada en su forma supervisada** | La retroalimentación directa resolvió el relevo; el colapso de dimensión fue un síntoma; el oráculo y la regla evolutiva no sirvieron. 3 capas quedan 1.94 puntos debajo de 1 capa ([6.1.5](#615-etapa-3-crédito-entre-capas)) |
| 4. Anticipar por necesidad | **Cumplida** | Necesidad 6, prueba de salida con 272 semillas nuevas: el cerebro en tasas con período crítico igual a la crianza y después la compuerta g3 cumple los 4 criterios de 2.5 contra aprender siempre. Vive más que la red sin plasticidad y que el reservorio con la misma compuerta (+5 553 pasos, IC [4 333, 6 774]), con balance no inferior, la misma vida y anticipación (+0.003, IC [−0.009, 0.014]) con 23 % menos de energía de aprender, y actividad estable en 270 de 272 vidas ([6.2.9](#629-necesidad-6-período-crítico-y-salida-de-la-etapa-4)). Antes: necesidad 1 y 2 en spikes, el banco que eligió tasas, 2t y 3 que confirmaron el cerebro, y 4 y 5, que fallaron la anticipación ([6.2](#62-mundo-digital-y-etapa-4)). Con la salida en log-odds, el default desde 6.12, la etapa 4 se sostiene en W4: vive 14 507 pasos más que la red sin plasticidad y 13 595 más que su reservorio ([6.12](#612-error-de-salida-en-el-dominio-log-odds-prueba-formal)), y con ese default la compuerta ahorra un 30 % de energía de aprender contra aprender siempre, con vida no inferior y anticipación −0.016 (IC [−0.026, −0.006]), dentro del margen; el default con la velocidad por modo de 6.14 no tiene ese chequeo ([6.17](#617-la-etapa-4-con-la-salida-en-log-odds-la-compuerta-en-w4)) |
| 5. Memoria y aprendizaje continuo | **En curso** | La proyección ortogonal hebbiana con necesidad gana en los dos MNIST permutados (+26.2 y +11.3 puntos) y queda como candidata de bancos: en W4, el mundo de evaluación, el default ya recuerda las estaciones, y W5, de memoria de largo plazo, no se pudo validar ([6.11](#611-memoria-de-largo-plazo-w5-etapa-5-quinta-prueba), [6.10](#610-un-mundo-en-el-que-la-inteligencia-paga-w4-etapa-5-cuarta-prueba)). El sueño con repaso generativo, sexta prueba, gana en los tres bancos: 75.0 % contra 19.0 % en el dividido por clases, 80.9 % contra 46.9 % en el permutado de A-GEM y 78.5 % contra 70.3 % en el de HLOP; queda como candidato para W4 ([6.13](#613-sueño-con-repaso-generativo-etapa-5-sexta-prueba)). La proyección con la salida en log-odds, séptima prueba, supera a cada pieza sola (86.0 % en el de HLOP, 76.7 % en el de A-GEM) y falla el control de daño en el de A-GEM ([6.16](#616-proyección-con-necesidad-y-salida-en-log-odds-etapa-5-séptima-prueba)). En W4, el mundo de evaluación, el default no olvida al volver una estación: W4 no mide el sueño, y dormir le cuesta vida (−1 982 pasos) y anticipación (−0.039). Sigue como candidato ([6.18](#618-sueño-con-salida-en-log-odds-y-sueño-en-w4-etapa-5-octava-prueba)). Con la regla 8, el sueño por necesidad, novena prueba, gana en los tres bancos (81.2 % contra 36.7 % en el dividido) y no cumple la no inferioridad en W4 (vida −7 093 pasos, anticipación −0.065): sigue como candidato ([6.23](#623-sueño-por-necesidad-etapa-5-novena-prueba)). El sueño de episodios, por necesidad y seguro, décima prueba, gana en los tres bancos (79.8, 83.5 y 87.6 %), cumple la no inferioridad en W4 (vida −454 pasos, IC [−1 124, 215]; anticipación −0.002) y empeora el Pong que evoluciona en el examen (−1.85 niveles, IC [−3.48, −0.22]), pero no en 90 vidas nuevas (−0.12, IC [−0.61, 0.36]): es el default desde 0.3.0 ([6.26](#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)) |
| 6. Regulación y acción | Bloqueada | Espera la etapa 5 |
| 7. Vida autónoma | Bloqueada | Espera la etapa 6. Referencia: el aprendiz mínimo con tabla vive 30 000 de 30 000 pasos |
| 8. Evolución de la arquitectura | Bloqueada | La regla evolutiva de la etapa 3 no se trasladó a spikes ([6.1.5](#615-etapa-3-crédito-entre-capas)) |
| Banco de vida real: Pong | **Medido** | Con el juego, la codificación y la duración de DishBrain, el default hace 1.34 golpes por peloteo en los minutos 6 a 20 (IC [1.23, 1.45]), sobre los 1.14 del cultivo humano, con la misma mejora. Pierde la sesión contra DQN, A2C y PPO con el mismo presupuesto, y les gana la tasa final con dificultad fija (0.965) y el nivel en el mundo que evoluciona (14.0 contra 3.6, 12.5 y 10.5). Contra sus versiones pasadas gana la tasa final y empata el nivel con menos energía ([6.19](#619-pong-banco-de-vida-real)). Maestría: 8 de 10 vidas llegan a 1 000 golpes seguidos sin errar; en el mundo que evoluciona llegan al nivel 23 a 28 de 30 ([6.19.1](#6191-prueba-de-maestría)) |
| Batería de juegos | **Medida** | Breakout de MinAtar, 30 semillas: el default rompe 4.68 ladrillos por episodio a los 200 000 pasos, a la par de DQN y AC(0.8) publicados; con la misma entrada pierde contra DQN en rapidez y contra AC(λ) en el final (16.1), y contra sus versiones pasadas gana solo en energía. MountainCar con premio escaso, 20 semillas: no explora y pierde contra sus versiones pasadas y contra DQN. CartPole, 10 semillas: gana a DQN y AC(λ). La prueba de maestría de Breakout está en curso ([6.21](#621-batería-de-juegos-breakout-mountaincar-y-cartpole), [6.22](#622-breakout-prueba-de-maestría)) |
| Meta transversal: comparación externa | **Ronda 1 medida** | Meta: superar la mejor cifra publicada en bancos públicos de aprendizaje continuo de una pasada. Sin sueño ni la velocidad por modo, la red queda al nivel de SGD sin protección: 46.9 % en MNIST permutado de A-GEM (mejor publicada 93.5 %), 70.3 % en el de HLOP (95.15 %) y 19.0 % en MNIST dividido de MIR (87.6 %). El default de hoy, con el sueño de episodios: 83.5 %, 87.6 % y 79.8 %, por encima de EWC publicado en el primero y debajo de la mejor cifra en los tres ([9.1](#91-comparación-externa)) |

### Lo que sigue

Pasos propuestos; cada criterio se preinscribe antes de medir.

1. **Velocidad inicial.** La brecha que dejó Pong
   ([6.19](#619-pong-banco-de-vida-real)): la red aprende mejor que el RL profundo a la larga y se
   readapta mejor en un mundo que cambia, pero en la sesión de 20 minutos pierde con los tres
   (7.04 golpes por peloteo del DQN contra 1.34) y tarda 18 900 pasos hasta el criterio contra
   9 450. Con la regla de muerte de W4, toda vida de la red terminaría a los 441 pasos de mediana,
   antes de aprender. La batería de juegos confirma la brecha
   ([6.21](#621-batería-de-juegos-breakout-mountaincar-y-cartpole)): en Breakout, DQN llega al punto
   de equilibrio de la energía 110 000 pasos antes, y el AC(λ) con la misma entrada aprende en las
   30 vidas, contra 8 del default. Las dos primeras formas de cerrarla, repasar despierto y llevar el
   error de TD a las ocultas, no entraron
   ([6.25](#625-velocidad-de-aprendizaje-repaso-despierto-y-tercer-factor-en-las-ocultas)).
   Formas siguientes, sin medir: la velocidad por modo en el actor y el crítico, para sacar más de cada
   experiencia sin repetirla; y que la red anticipe también su propio cambio de energía, para que las
   ocultas aprendan de las consecuencias.
2. **Exploración dirigida por la necesidad de información.** La primera forma, premiar lo nuevo cuando la energía
   baja, hace que la red explore: en MountainCar con el premio escaso, 13 de 20 vidas llegan a la cima, contra ninguna
   del default. No entró, porque empeora Pong, CartPole y W4 ([6.28](#628-curiosidad-y-memoria-temporal-la-novedad-como-premio-y-la-predicción-larga)).
   Premiar el progreso al aprender no sirve en estos mundos: no hay progreso que medir en lo nuevo. Un segundo crítico sin
   premio, que lleva cuánto queda por conocer, resuelve MountainCar en 10 de 10 vidas piloto y empeora Pong, así que no se
   midió ([6.29](#629-curiosidad-por-progreso-al-aprender-y-el-valor-de-lo-desconocido)). El daño es lo que esas
   señales escriben en el actor. Llevada a unas preferencias aparte, que solo sesgan la elección, la exploración daña menos el
   final de Pong y lo atrasa 11 900 pasos: tampoco pasó la compuerta ([6.33](#633-explorar-en-la-elección-y-no-en-el-aprendizaje)).
   Con una señal que la expresa solo cuando nada de lo que pasa enseña, gana en MountainCar y en Acrobot, que no se usó para diseñarla, y
   daña W4 después del destete: −2 922 pasos, un 10 % ([6.35](#635-el-silencio-de-la-vida-explorar-solo-cuando-nada-de-lo-que-pasa-enseña)).
   Corregida, con la exploración callada mientras lo que sabe la sustenta, gana en los dos y no daña ninguno de los siete mundos: entra a la versión nueva (16).
3. **Herencia entre generaciones.** Que una red que muere deje lo aprendido a la siguiente, para
   que la evolución no empiece cada vida desde cero en un mundo que ya evolucionó. Cuatro formas,
   comparadas en el Pong que evoluciona con la misma regla del entrenador: desde cero; clon exacto
   de la red que caduca; clon rejuvenecido, con los pesos achicados, ruido y un período crítico
   nuevo ([Ash y Adams 2020](https://arxiv.org/abs/1910.08475), achicar y perturbar); y enseñanza
   del padre al hijo, en la que el hijo nace de cero y aprende viendo jugar al padre. Literatura a
   leer en los dos sentidos: la herencia de lo adquirido en redes que aprenden y evolucionan
   ([Sasaki y Tokoro 1999](https://www.sonycsl.co.jp/publications/id21648/), Artificial Life 5:203;
   [2000](https://www.sonycsl.co.jp/?p=21716), Knowledge and Information Systems 2:201), que comparan
   la herencia lamarckiana con la darwiniana y distintas tasas de herencia en mundos que cambian; y la pérdida de
   plasticidad de las redes que aprenden siempre ([Dohare et al. 2024](https://doi.org/10.1038/s41586-024-07711-7)),
   que el clon exacto heredaría.
4. **Costo de moverse en Pong.** Un costo de energía por acto y una inercia motora, como reglas del
   mundo, contra el temblor de la paleta. Se mide el temblor, la tasa de golpe y la energía.
5. **Un mundo donde el default olvide.** Es el requisito para medir cualquier pieza contra el olvido,
   la proyección y el sueño incluidos: en W4 el default no olvida
   ([6.18](#618-sueño-con-salida-en-log-odds-y-sueño-en-w4-etapa-5-octava-prueba)) y W5 no se pudo
   validar ([6.11](#611-memoria-de-largo-plazo-w5-etapa-5-quinta-prueba)). **Hecho:** en la vida de desafíos el default pierde CartPole
   entero al aprender Pong ([6.36](#636-una-vida-de-desafíos-olvidar-descansar-y-recordar-antes-de-aprender)).
6. **Lo que dejó la maestría de Pong** ([6.19.1](#6191-prueba-de-maestría)). La primera forma de
   frenar el actor-crítico que ya sabe y de cortar la espiral de deuda no entró
   ([6.24](#624-regulación-compuerta-de-la-acción-y-temperatura-por-la-tendencia)).
   El actor de dos vías, en su forma de variables lentas en cada sinapsis, tampoco pasó
   ([6.27](#627-consolidación-en-la-sinapsis-variables-lentas-en-el-actor-el-crítico-y-toda-la-red)):
   filtra el ruido de una política madura y atrasa a la red cuando el mundo cambia. Sujetar el vínculo entre
   las dos vías a la necesidad tampoco alcanzó ([6.31](#631-actor-de-dos-vías-con-el-vínculo-sujeto-a-la-necesidad-diagnóstico-previo)):
   la red puede sostenerse y no haber terminado de aprender. Elegir
   entre la red y su promedio tampoco se puede a tiempo
   ([6.32](#632-elegir-entre-la-red-que-aprende-y-su-promedio-diagnóstico-previo-y-cierre-de-la-línea)). La línea
   del filtro del actor queda cerrada: con el mundo quieto el promedio juega mejor, y la red no tiene cómo saber que lo está. El modo de bajo
   consumo ([6.30](#630-modo-de-bajo-consumo-la-deuda-baja-la-actividad-de-las-ocultas)) ahorra energía y no
   rinde más: la deuda no es lo que limita a la red. Forma siguiente para el gasto, sin medir: que el hambre no abra la
   plasticidad de la corteza cuando la anticipación ya es buena. Predecir el futuro descontado no alcanzó ([6.28](#628-curiosidad-y-memoria-temporal-la-novedad-como-premio-y-la-predicción-larga));
   la forma siguiente, sin medir, es un modelo directo encadenado, con el acto como entrada. Queda además anticipar con más de un cuadro, la capacidad que falta para pasar del nivel
   26 cuando la información alcanza.
7. **Etapa 5, siguiente pieza.** La proyección ortogonal hebbiana cerró su ciclo de pruebas en el
   mundo y queda como candidata de bancos ([6.11](#611-memoria-de-largo-plazo-w5-etapa-5-quinta-prueba)). W4 sigue como mundo de evaluación
   ([6.10](#610-un-mundo-en-el-que-la-inteligencia-paga-w4-etapa-5-cuarta-prueba)). El sueño con repaso generativo gana en los tres bancos
   ([6.13](#613-sueño-con-repaso-generativo-etapa-5-sexta-prueba)). En W4 el default no olvida y el sueño solo cuesta ([6.18](#618-sueño-con-salida-en-log-odds-y-sueño-en-w4-etapa-5-octava-prueba)): queda como
   candidato hasta un mundo validado donde el default olvide, el requisito que comparten la proyección
   y el sueño. Marcado
   y captura sigue como candidata a retomar, calibrada con la secuencia completa (código en bff7a9f).
   La proyección con la salida en log-odds (séptima prueba) supera a cada pieza sola y falla el
   control de daño en el permutado de A-GEM
   ([6.16](#616-proyección-con-necesidad-y-salida-en-log-odds-etapa-5-séptima-prueba)). Siguiente
   hipótesis para los bancos: el proyector suave de tipo OWM, sin capturas, con la tasa de la salida en
   log-odds.
8. **Contra el olvido, sin repaso.** El hipocampo de episodios resolvió las memorias falsas de
   [6.23](#623-sueño-por-necesidad-etapa-5-novena-prueba) y no daña W4 ni, con 90 vidas nuevas, el Pong que evoluciona: es el default desde 0.3.0
   ([6.26](#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)). Consolidar en cada sinapsis con
   variables lentas no pasó la calibración
   ([6.27](#627-consolidación-en-la-sinapsis-variables-lentas-en-el-actor-el-crítico-y-toda-la-red)): baja el
   olvido en `pmnist_agem` y frena todo lo demás. Las formas siguientes del punto 6 no
   pasaron su diagnóstico, y no hay otra propuesta con variables lentas. Como los tres bancos cuentan como un solo mundo, una pieza que solo repare el olvido necesita
   además el mundo del punto 5.
9. **Profundidad sin etiquetas.** La etapa 3 dejó abierta la pregunta de si la profundidad paga.
   En el mundo: dos capas ocultas contra una con el mismo número de neuronas.
10. **Distancia con el techo.** Con la salida en log-odds
   ([6.12](#612-error-de-salida-en-el-dominio-log-odds-prueba-formal)), el cerebro vuelve al 90 % de
   su acierto previo tras un cambio de reglas de W2 en una mediana de 881 pasos, contra 2 503 antes
   y 321 de la tabla, y anticipa 0.86 contra 0.98 de la tabla. Lo que queda de la distancia: capacidad
   y velocidad. Pasos propuestos en la exploración de
   [8.5](#85-líneas-exploratorias-cambios-de-dominio): la velocidad por modo, ya en el default
   ([6.14](#614-velocidad-propia-por-modo-local-prueba-formal)), y la capa rala fija, que en W4
   anticipa +0.014 y vive 3 624 pasos menos por su energía
   ([6.20](#620-capa-rala-fija-en-el-cerebro-prueba-formal)). Siguiente hipótesis para la capa: el mismo
   código con el mismo presupuesto de spikes que el default, en lugar de la primera oculta y no
   además de ella.
   El costo de la salida en log-odds, más olvido en los bancos, queda sin medir en el mundo.
11. **Olvido y velocidad, medidos contra el estado del arte.** En la comparación externa
   ([9.1](#91-comparación-externa)), la red queda al nivel de SGD sin protección en tres bancos
   públicos de una pasada, 20 a 40 puntos debajo de EWC y SI y 25 debajo de HLOP. La brecha
   mayor es el olvido. La consolidación local de tipo SI ([6.7](#67-consolidación-por-marcado-y-captura-etapa-5-primera-prueba)) cerró 18.5 puntos en el
   permutado de A-GEM y ninguno en el de HLOP. La proyección ortogonal hebbiana ([6.8](#68-proyección-ortogonal-hebbiana-etapa-5-segunda-prueba)) cerró 27.3 y
   11.7: en el de HLOP, lo que queda hasta HLOP (13.2 puntos) es casi todo aprender en una pasada. El sueño con repaso
   generativo ([6.13](#613-sueño-con-repaso-generativo-etapa-5-sexta-prueba)) deja el olvido casi en cero en el permutado de A-GEM (BWT −0.8
   puntos). Lo que queda es la velocidad en una pasada: justo después de cada tarea, 81.6 % contra
   96.3 % de SGD. Al 2026-12-27, con el sueño de episodios en el default, los tres bancos dan 83.5 % en el permutado de A-GEM,
   87.6 % en el de HLOP y 79.8 % en el dividido ([6.26](#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)): 10, 7.5 y 8 puntos debajo de la mejor cifra publicada de cada uno.
12. **Deudas abiertas del default con la velocidad por modo** (revisión externa del 2026-12-22):
   - la caída en MountainCar viene de los dos cambios, cada uno alcanza, y la bimodalidad de Breakout, de ninguno
     ([6.34](#634-velocidad-por-modo-y-tasa-por-separado-qué-quitó-cada-cambio)). Quedan sin medir la lentitud de CartPole y, en los
     otros mundos, el crítico que lee solo la entrada;
   - repetir el criterio 3 de la etapa 4 en W4 con la velocidad por modo;
   - revisar por qué en Breakout el seguidor sin aprendizaje, con 8.34, supera al interceptor, con
     7.13, y verificar que DQN y AC(λ) no colapsen en CartPole, donde quedan debajo del default;
   - en la memoria del sueño, comparar bytes reales con el mismo tipo de dato;
   - si se retoma la capa rala en lugar de la primera oculta: centrada y con conectividad rala real,
     de 4 a 7 entradas por neurona como en Litwin-Kumar y otros 2017;
   - si se implementa el proyector suave tipo OWM: con una actualización incremental local, por
     ejemplo Sherman-Morrison, y no con una inversión exacta, que viola el filtro de
     [2.2](#22-filtro-de-diseño).
13. **Saturación de las ocultas** (revisión externa del 2026-12-22). La segunda oculta tiene la mayor
   fracción de unidades saturadas, casi todas congeladas ([8.1](#81-trabajo-en-curso)). Con vidas más largas y
   mundos más complejos puede volverse un techo de capacidad. Hay que medirla en las vidas largas de
   la maestría y en el examen, y atacarla si crece.
14. **Control de capacidad.** Toda pieza nueva se compara también contra el default con más unidades,
   con el mismo gasto de energía o de parámetros. Así queda probado que aporta algo que no se obtiene
   solo agrandando la red.
   Medido en 6.30: con 25 unidades por oculta en lugar de 32, Breakout y CartPole empatan con 20 a 24 % menos de spikes,
   y el Pong que evoluciona pierde 0.95 niveles. El default es más grande de lo que piden dos mundos y no de lo que
   pide el tercero.
15. **Cota del circuito lateral: hecha.** La regla de Sanger de la velocidad por modo podía divergir si las ocultas se
   saturaban de golpe ([6.25](#625-velocidad-de-aprendizaje-repaso-despierto-y-tercer-factor-en-las-ocultas)). La norma de cada
   fila lateral está acotada en 1.5, y el default es idéntico bit a bit donde no divergía
   ([6.27](#627-consolidación-en-la-sinapsis-variables-lentas-en-el-actor-el-crítico-y-toda-la-red)).

16. **Versión nueva de la red.** El default más las piezas que ayudan, comparada entera con el default en todos los mundos y bancos,
   con semillas nuevas (regla 9 de [2.5](#25-plan-de-investigación-por-etapas)). El sueño de episodios ya es el default. La versión siguiente le suma el
   silencio de la vida con la cuenta de sustento, ya medido, el crítico que lee solo la entrada y, si su piloto promete, la retroalimentación que aprende, y se compara contra el default
   que duerme. Está armada en la rama `agent/bateria`. La cola completa está en [8.6](#86-revisión-de-lo-descartado).
   Del sueño queda por resolver un tope para la memoria, que hoy crece con los contextos, y el costo de sondearse donde no hay olvido
   ([6.26](#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)). La pieza está escrita, apagada y con tests
   (`bioelastic/dendritas/tope.py`), y su prueba preinscrita (`experiments/tope_criterios.json`), sin medir: el hipocampo no ocupa más
   que los pesos de la corteza, suelta primero lo que la corteza demostró sostener sola, reconoce los contextos que vuelven y revisa el
   olvido con el propio repaso.
17. **Un mundo con varias redes y recursos compartidos** (después de la vida de desafíos). Dos entornos con la
   misma red y sin avisarle en cuál está: uno tranquilo, sola y con recursos que alcanzan, y otro con competidoras
   que agotan lo conocido. Predicción: en el tranquilo descansa, y en el otro explora. La refutaría que explore igual en
   los dos, o que en el segundo reaccione cuando ya no le queda reserva. Con herencia entre generaciones, el mundo podría
   además seleccionar cuánto explora por gusto cada linaje.
18. **Dominios que no son juegos en la misma vida** (metadato: 2026-12-27). El diseño no es para juegos: tiene que
   dominar dominios distintos, y después imágenes, voz, texto y código. Primer paso: agregar a la vida de desafíos uno de
   percepción, con dígitos escritos o hablados, en la misma red que juega, y medir si conviven. Requisito para lo que sigue: capacidad
   y profundidad. La red tiene dos capas de 32 unidades. En spikes, apilar capas no
   pagó; en tasas, el sustrato actual, tres capas con la misma regla local (H3c) superaron a una en CIFAR gris, +2.42 puntos
   ([6.1.5](#615-etapa-3-crédito-entre-capas)), pero con 5.6 veces más sinapsis: ese dato mezcla profundidad con capacidad. La
   medición a igual número de sinapsis en el cerebro vigente está en curso (punto 19).
19. **Capas, con la corteza como guía** (metadato: 2026-12-27; rama `agent/capas`). Tres hipótesis, medidas por separado y
   juntas: pocas capas, de 4 a 10, y más anchas que las 32 unidades actuales; varias vueltas por las mismas capas cuando el
   problema es difícil, con la cantidad decidida por la red; y que cada capa anticipe a la de abajo y aprenda de ese error
   local. Antecedentes en contra: en la red en spikes la predicción descendente no hizo que la profundidad sumara, y LPL
   colapsó en la tercera capa. Control: la red ancha con las mismas sinapsis y la misma energía. Dominios: imágenes,
   sonido y un juego.
20. **¿Hace falta dormir?** (metadato: 2026-12-27). En un ser vivo dormir cumple funciones biológicas; acá solo se justifica por lo que
   le hace a lo aprendido. Cada función se prueba por separado y se queda en la forma más simple que la cumpla. Repasar:
   si las ramas solas igualan al sueño en los bancos, sobra. Un estado aparte: si repasar en reposo, sin dejar de percibir, da lo mismo,
   sobra. Ordenar y eliminar: hoy no lo hace, y es lo que falta, porque la red guarda ramas de más y el hipocampo no tiene tope.
   El default no cambia hasta medirlo: la ganancia en los bancos está demostrada, y que estorbe a las ramas es una sospecha.
21. **Creatividad: combinar lo que ya sabe para resolver lo que nunca vio** (metadato: 2026-12-27). Definición medible: una solución nueva,
   que resuelve, y que sale de lo aprendido. Hoy no existe: explorar es probar acciones al azar, y las ramas se eligen
   pero no se combinan. Hace falta anticipar varias consecuencias seguidas, armar por dentro combinaciones de ramas,
   ensayarlas sin actuar y probar en el mundo solo la mejor. La enciende la necesidad (regla 10): cuando lo que sabe no alcanza.
   Prueba: aprende A y B por separado y después enfrenta un desafío que ninguna resuelve sola y las dos juntas sí. Controles:
   red sin combinar, combinaciones al azar, y red que nunca aprendió A o B. Gana si lo resuelve con menos intentos que las tres.
   Requiere ramas que convivan y capas que anticipen (puntos 19 y 20). Riesgo: si la anticipación es mala, ensaya fantasías.
22. **Mejorarse a sí misma, por niveles** (metadato: 2026-12-27). (a) Mejora lo que hace: practica sobre una copia y adopta solo si mejora;
   construido, sin medir. (b) Mejora cómo aprende: ajusta sus propias velocidades, umbrales y repaso. (c) Mejora su forma: agrega capas,
   neuronas o ramas donde faltan y saca lo que no aporta (regla 11). (d) Mejora sus reglas: propone reglas de aprendizaje nuevas y las
   prueba en copias. Un nivel empieza cuando el anterior está demostrado. En todos: el cambio se prueba en una copia, se adopta solo si gana
   en desafíos que no usó para elegirlo y no daña lo que ya sabía, se puede deshacer, y la red no puede tocar la vara con la que se la mide.
   Prueba propia del nivel (b) en adelante: el décimo desafío nuevo le cuesta menos que el primero, contra la misma red sin mejorarse.
23. **Usar lo que sabe en problemas que nunca vio** (metadato: 2026-12-27). Es la capacidad que ordena a las otras. Cuatro pasos: entender
   qué tipo de problema es; ver qué herramientas propias sirven; juzgar si alcanzan; y si no, aprender solo lo que falta. Se resuelve
   nuevo con lo viejo, no solo se recuerda.
   - **Medido en [6.39](#639-usar-lo-aprendido-en-otro-problema-de-dónde-sale-lo-común).** Con otra apariencia, la red usa lo que sabe solo si el mundo da el mismo símbolo en los dos problemas.
     El marco propio, cuando separa el cuerpo del mundo, transfiere sin símbolo en los dos sentidos. El problema que se ve igual y pide lo contrario se resuelve soltando el hábito. Falta el que combina dos.
   - **Tensión de diseño.** Las ramas separadas evitan el olvido porque aíslan, y lo aislado no se aprovecha en otro lado. Hipótesis: lo
     común a varios problemas vive en las capas compartidas y lo propio de cada uno en las ramas. Depende de los puntos 19 y 20.
   - **Prueba, por distancia creciente.** El mismo problema con otra apariencia (Pong y después atrapar: ir adonde va a caer la pelota);
     un problema que comparte una parte; uno que combina dos (punto 21); y uno sin relación, donde debe notar que no le alcanza.
     Controles: red recién nacida, y red con la misma experiencia en un desafío sin relación. Medidas: acierto en los
     primeros intentos, pasos hasta dominarlo, si juzgó bien que le alcanzaba, y cuánto cambió para lograrlo.
   - **Riesgo:** usar una herramienta equivocada porque el problema se parece por fuera. Se mide con dos que se ven igual y piden lo contrario.
24. **Qué premia al actor cuando no le falta nada** (metadato: 2026-12-27; revisión externa). Hoy la recompensa es la reducción del impulso de energía: con
   la reserva llena, acertar no premia ([6.30](#630-modo-de-bajo-consumo-la-deuda-baja-la-actividad-de-las-ocultas)). La regla 10 pide las dos cosas, no tener hambre de aprender y
   llegar al máximo, y con ese premio una red satisfecha no tiene con qué mejorar. Hay que medir si alcanza con el resultado del propio
   desafío, acertar o fallar, como premio aparte de la energía.
   Medido en [6.38](#638-qué-es-necesario-auditoría-del-default): una red que gasta 63 % menos tiene la reserva llena la mitad del tiempo, acertar la premia cinco veces menos y tarda 19 130 pasos más
   en dominar la secuencia. Es lo que impide sacar lo que sobra.
25. **Sacar lo que sobra** (metadato: 2026-12-27; rama `agent/necesaria`). La regla 11 aplicada al default: 15 de sus 27 funciones y partes nunca se probaron
   sacándolas. Las tandas 1 a 3 están medidas; las cuatro que sobran solas, sacadas juntas, atrasan el aprendizaje ([6.38](#638-qué-es-necesario-auditoría-del-default)).
26. **Guardado y a mano son dos cosas distintas** (metadato: 2026-12-27). Lo que se usa seguido está más presente; lo que se aprendió hace mucho
   queda, menos accesible, y vuelve con poco refuerzo.
   - **Antecedentes.** La teoría del desuso separa cuánto está guardado algo de cuán fácil es encontrarlo
     ([Bjork y Bjork](https://bjorklab.psych.ucla.edu/research/)). La facilidad para recordar sigue a la frecuencia y a lo reciente, igual que la
     probabilidad de volver a necesitar algo en el ambiente ([Anderson y Schooler 1991](https://doi.org/10.1111/j.1467-9280.1991.tb00174.x)).
     En la corteza visual del ratón, las espinas que deja una experiencia persisten, y repetirla cambia las respuestas más rápido sin agregar
     otras ([Hofer et al. 2009](https://pmc.ncbi.nlm.nih.gov/articles/PMC6485433)). Hay engramas silenciosos: la memoria está y las claves naturales no la encuentran
     ([Roy et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5699085/)).
   - **En la red.** La vigente no tiene ese ahorro: volver a dominar CartPole le cuesta 11 493 pasos contra 8 426 la primera vez. Con ramas, 2 290 contra 8 448
     ([6.36](#636-una-vida-de-desafíos-olvidar-descansar-y-recordar-antes-de-aprender)).
   - **Hipótesis.** Cada rama lleva dos valores: cuán completa está, que decide si se conserva, y cuán a mano está, que sube con el uso y baja con el
     tiempo, y solo ordena cuál se prueba primero. No borra ni degrada. Tendría que bajar el costo de encontrar en las visitas frecuentes.
   - **Qué no se copia.** Perder destreza por no usarla puede ser un límite del cerebro y no una ventaja: se agrega solo si mejora algo.
   - **Prueba.** Desafíos que vuelven con frecuencias distintas, unos seguido y otros muy de vez en cuando. Controles: orden al azar y orden por lo que se ve.
     La refuta que no baje los pasos a prueba, o que lo raro deje de volver.

**Orden y alcance** (metadato: 2026-12-27). Los puntos 17, 21 y 22, salvo la práctica en copia ya construida, no empiezan hasta cerrar tres preguntas: si los recuerdos
conviven con el sueño o sin él, si las capas pagan, y si lo aprendido sirve en un problema distinto (19, 20 y 23).

**Calendario previsto** (metadato: 2026-12-27; son estimaciones, y cada tramo empieza cuando el anterior cierra).

| Tramo | Qué se cierra | Cómo se sabe |
|---|---|---|
| Enero de 2027 | Recuerdos que conviven, si hace falta dormir, capas que pagan, lo que sobra se saca; núcleo compilado rápido | Una versión nueva que gana a la vigente sin dañar ningún mundo |
| Febrero y marzo | La red entera en placa gráfica; las mismas mediciones con más vidas y redes de 4 a 6 capas | Mismos resultados que en CPU; escala con la profundidad |
| Abril a junio | Una sola vida con juegos, imágenes y voz; usar lo que sabe en problemas nuevos (23) | Aprende el problema nuevo antes que la recién nacida |
| Julio a septiembre | Creatividad (21), mejorarse a sí misma, niveles (b) y (c) (22), texto | El décimo desafío cuesta menos que el primero |
| Octubre y noviembre | Mundo con varias redes y herencia (17 y 3); primeras tareas de código | Explorar y heredar pagan donde el entorno lo pide |
| Diciembre | Comparación con las mejores publicadas en sus propias pruebas | Resultado que cualquiera puede repetir |

El orden de trabajo vigente (metadato: 2026-12-26): primero la vida de desafíos y el aprendizaje según la suficiencia
(regla 10 de [2.5](#25-plan-de-investigación-por-etapas)), junto con la versión que reúne las piezas que ayudan
(regla 9); después el mundo con varias redes (punto 17) y la herencia entre generaciones (punto 3).

Todo lo que figura abajo está medido con los scripts de `experiments/`, y los archivos de cada
corrida están en `results/`. El documento separa lo **medido** de lo que sigue siendo
**hipótesis**, y la sección [Registro de resultados negativos](#7-registro-de-resultados-negativos)
tiene el mismo peso que los resultados positivos.

**Contenido**

1. [Resumen](#1-resumen)
2. [Objetivo, hipótesis, principios y plan por etapas](#2-objetivo-hipótesis-y-principios)
3. [Fundamentos biológicos](#3-fundamentos-biológicos)
4. [Arquitectura: vigente, objetivo, núcleo en spikes y línea de base](#4-arquitectura)
5. [Métodos](#5-métodos)
6. [Resultados por componente](#6-resultados-por-componente)
7. [Registro de resultados negativos](#7-registro-de-resultados-negativos)
8. [Trabajo en curso y limitaciones](#8-trabajo-en-curso-y-limitaciones)
9. [Comparación con referencias publicadas](#9-comparación-con-referencias-publicadas)
10. [Reproducibilidad y uso](#10-reproducibilidad-y-uso)
11. [Referencias](#11-referencias)

## 2. Objetivo, hipótesis y principios

### 2.1 Objetivo e hipótesis

**Objetivo** (metadato: plazo diciembre de 2027). La mejor red de aprendizaje online bioinspirada: una
mente sin cuerpo que vive en un mundo digital, movida por la necesidad de seguir existiendo, que se
regula, duerme, aprende sola y se mejora a sí misma. El orden de las capacidades es el del
[plan por etapas](#25-plan-de-investigación-por-etapas).

**Hipótesis.** Un aprendizaje local, online y sin maestro puede repartir el crédito en profundidad y
en el tiempo si se apoya en las piezas que el cerebro conserva entre especies: la piramidal de dos
compartimentos, la plasticidad decidida por ráfagas, los tipos de inhibición, el bucle con el
tálamo, un índice hipocampal y un lazo con el mundo. Ningún proyecto con arquitectura cerebral
logró todavía ese aprendizaje ni un razonamiento comparable al humano; la hipótesis puede fallar.

### 2.2 Filtro de diseño

Todo mecanismo debe cumplir las cinco condiciones a la vez. Si viola una, no entra aunque pase una
prueba.

1. Cada neurona usa solo información local: no hay error global.
2. Pagar por spike, real o esperado: casi siempre en silencio.
3. Sin etiquetas: aprende prediciendo y por las consecuencias de sus actos sobre sus propios recursos.
4. Lo que se diseña son reglas, impulsos y calendario, no la red adulta.
5. Aprende toda la vida sin borrar lo anterior, reorganizando.

### 2.3 Reglas de evidencia

- **Regla de evidencia.** Ningún mecanismo permanece sin evidencia medida; los resultados negativos
  se registran con su causa. Nada permanece en la arquitectura porque se decidió incorporarlo: lo
  que no tiene evidencia se borra. Un resultado negativo tiene el mismo valor informativo que uno
  positivo, y cada uno queda en el [registro](#7-registro-de-resultados-negativos).
- **Regla del reservorio.** Todo mecanismo debe ganarle a un reservorio al azar del mismo tamaño.
- **Red única.** La red es una sola. Los mecanismos no se agregan como opciones apagadas: cada
  bloque de trabajo termina con el mecanismo encendido en la red por defecto o borrado, y las
  pruebas miden la red completa. Una pieza nueva reemplaza a una vieja solo cuando le gana en la
  prueba preinscrita de su etapa; en la línea de base, en la batería de estabilidad.
- **Regla de atribución de crédito**, derivada de lo medido en la línea de base. Antes de cambiar un
  peso, inferir qué causó el resultado —qué módulo, qué recuerdo, qué causa latente, error o
  novedad— y aplicar la plasticidad local en proporción a esa responsabilidad. Lo que funcionó la
  cumple: error local por área, crédito conjunto en la suma con imágenes, conjuntos de tareas,
  búsqueda contrafáctica que separa estrategia de conocimiento. Lo que falló la viola: crédito
  casilla por casilla, reconsolidación ante cualquier error, compuertas gobernadas por una
  confianza sin calibrar.

### 2.4 Regla de mente con interfaces digitales

La mente sigue los mismos principios que la de un cerebro, pero sus interfaces son digitales.

- Los sentidos y los órganos son la interfaz de un cerebro con el mundo **físico**:
  - oír y ver para entender el entorno y detectar peligros;
  - el gusto para saber qué se ingiere;
  - los órganos para procesar el alimento y el oxígeno;
  - el tacto para manipular con precisión.
- Esta red vive en un mundo **digital**:
  - **Sentidos:** sus canales de entrada, como imágenes, sonido, texto o números, cada uno con
    su codificador.
  - **«Gusto»:** saber si lo que recibe la nutre, es decir, si una fuente paga o engaña.
  - **«Órganos»:** la gestión de sus propios recursos, que son la energía de cómputo, la memoria y
    la reorganización.
  - **Manos:** sus salidas, es decir, qué responde, a qué atiende y qué pregunta.
- **No se copia el cuerpo humano.** Se conserva su función: variables vitales que la red no puede
  escribir, actos con consecuencias, y la evolución sobre reglas e impulsos.
- **Respaldo:** la misma corteza procesa la entrada que le llegue. En hurones con la vía visual
  desviada a la corteza auditiva, esta aprende a ver ([Sharma, Angelucci y Sur 2000](https://doi.org/10.1038/35009043)). En
  ciegos, la corteza visual procesa lenguaje ([Bedny et al. 2011](https://doi.org/10.1073/pnas.1014818108)).

### 2.5 Plan de investigación por etapas

**Principio rector.** No se implementa una capacidad nueva hasta que la anterior esté demostrada
experimentalmente, tenga una explicación causal y supere controles competitivos. El objetivo
científico no es construir una arquitectura parecida al cerebro, sino demostrar un principio:
que una red puede aprender, organizar conocimiento, transmitir crédito, adaptarse y conservar lo
aprendido mediante mecanismos locales, con estabilidad y un costo computacional medible. La
eficiencia energética, la estabilidad y el aprendizaje permanente son condiciones de aceptación
desde la primera etapa, no métricas finales.

**Principio de prioridad** (metadato: 2026-12-20). La red correcta es la que mejor aprende,
después la que más rápido aprende y después la que menos energía consume. Ningún sustrato se
prefiere por identidad: los spikes valen si ganan con este orden.

- Mejor aprendizaje: acierto final y fracción de semillas que llegan al criterio.
- Aprendizaje más rápido: presentaciones hasta el criterio.
- Menor energía: spikes por inferencia, reales en spikes y esperados en tasas, contados con el
  mismo criterio.

Cada nivel decide solo si el anterior queda empatado dentro del IC 95 %. En el mundo digital, el
precio por spike se fija para que la energía no domine la evaluación del aprendizaje.

**Principio de necesidad** (metadato: 2026-12-19). El aprendizaje está gobernado por la necesidad:
nadie aprende porque sí. La plasticidad se habilita cuando una necesidad interna lo pide, cuesta
energía que el mundo cobra, y las etapas 4 y 7 se evalúan por la vida en el mundo digital
([3.5](#35-motivaciones-evolución-y-desafíos)).

**Orden de dependencias.** Una etapa no empieza hasta que se cumple el criterio de salida de la
anterior. El estado de cada etapa está en [Estado del plan](#estado-del-plan).

| Etapa | Objetivo | Criterio de salida |
|---|---|---|
| 0. Referencia reproducible | Congelar el estado y etiquetarlo; separar línea de base, prototipos y arquitectura objetivo; documentar datos, preprocesamiento, semillas, hiperparámetros, hardware, métricas y tiempos | Los resultados principales se reproducen desde cero y se comparan contra una referencia inmutable |
| 1. Neurona | Validar la dinámica basal y apical, spikes y ráfagas, plasticidad basal, modulación SST y PV y señal apical de enseñanza; estabilidad, sensibilidad a hiperparámetros y ablaciones | Aprendizaje estable y reproducible, no solo dinámica plausible |
| 2. Una capa | Representaciones útiles sin supervisión global, contra un reservorio aleatorio y contra Hebb convencional, en XOR, MNIST, Fashion-MNIST y CIFAR-10 en grises | Superar al reservorio del mismo tamaño en todas las semillas, con 10 semillas e intervalos de confianza en los resultados importantes |
| 3. Crédito entre capas (supervisado) | Transmisión del crédito por capa, conservación de información, estabilidad dimensional y escalabilidad, con bp, fa, reservorio y la regla con y sin componente predictivo como controles | Tres capas superan al reservorio de tres capas y la señal de aprendizaje sigue informativa hasta la capa inferior |
| 4. Anticipar por necesidad | Cada capa de piramidales de dos compartimentos aprende sola a anticipar su entrada siguiente, sin etiquetas: el apical recibe la anticipación y la ráfaga marca el error. La consolidación la gobierna un tercer factor que fabrican las señales internas: déficit de las variables vitales, amenaza y sorpresa que afecta la supervivencia. Cada spike y cada cambio sináptico se cobran. Se evalúa solo por la vida en el mundo digital | En el mundo de la prueba, con la regla simétrica y las semillas de medición: (1) vida media mayor que la de la misma red sin plasticidad y que la del reservorio del mismo tamaño con la misma compuerta, que exige que las capas ocultas plásticas paguen; (2) balance de energía por paso no menor que el de esos controles; (3) energía gastada en aprender por paso menor que la del mismo aprendizaje sin compuerta, sin vida menor; (4) actividad estable durante toda la vida |
| 5. Memoria y aprendizaje continuo | Memoria asociativa y episódica, consolidación, recuperación contextual, aprendizaje incremental, protección contra la interferencia, en secuencias de tareas | Aprender tareas nuevas sin destruir de forma significativa las anteriores |
| 6. Regulación y acción | Tálamo, ganglios basales, cerebelo y neuromoduladores, cada uno con una función y una hipótesis propias | Cada componente mejora de forma cuantificable su función y el sistema integrado |
| 7. Vida autónoma | Una mente sin cuerpo que vive en el mundo digital movida por la necesidad de seguir existiendo: se regula, duerme, aprende sola y se mejora a sí misma; percepción, predicción de consecuencias, exploración y acción con el cerebro de la etapa 4, sin tablas ni memorias hechas a mano para la tarea | Con cambio de las reglas del mundo y sin crianza después del destete: (1) vida media no menor que la del aprendiz mínimo con la tabla del modelo del mundo, la referencia vigente; (2) balance de energía ≥ 0 por paso desde el destete; (3) energía de aprender que baja cuando el mundo no cambia y sube cuando cambia |
| 8. Evolución de la arquitectura | Primero parámetros y reglas locales; después conectividad, columnas, recursos, plasticidad, topología y estrategias, con selección multiobjetivo | Arquitecturas que superen sistemáticamente diseños de referencia, no solo en una tarea |

**Excepción a la secuencia.** La evolución de reglas de plasticidad, no de arquitectura, es un
método para resolver la etapa 3: el genoma codifica reglas y no conexiones
([Zador 2019](https://www.nature.com/articles/s41467-019-11786-6)), y la búsqueda evolutiva redescubre reglas biológicas
([Jordan et al. 2021](https://elifesciences.org/articles/66273)). Si las reglas diseñadas a mano no cumplen la etapa 3, se
habilita esa búsqueda dentro de la misma etapa. Se usó en la etapa 3: la regla elegida en un
sustituto de tasas no se trasladó a spikes ([6.1.5](#615-etapa-3-crédito-entre-capas)).

**Reglas científicas para todo el proyecto.**

1. **Hipótesis antes que implementación.** Cada mecanismo responde a una limitación concreta y
   tiene una predicción que puede resultar falsa.
2. **Controles antes que conclusiones.** Siempre contra reservorios, ablaciones y controles de
   capacidad equivalente.
3. **Separar evidencia de interpretación.** Una mejora de precisión no demuestra que el mecanismo
   funcione como su equivalente biológico.
4. **No esconder resultados negativos.** Un mecanismo que falla se documenta, se explica y queda en
   el [registro](#7-registro-de-resultados-negativos).
5. **No aumentar complejidad para ocultar una limitación.** Si una capa no aprende, agregar
   hipocampo, neuromoduladores o cerebelo no resuelve el problema.
6. **Validez del mundo antes de borrar** (metadato: 2026-12-20). Antes de borrar una pieza que gana
   en una prueba válida, por ejemplo en los bancos externos, y falla en el mundo, se verifica que el
   mundo mida la capacidad que la pieza aporta, con un control de validez del mundo. Si el mundo no
   la mide, la pieza no se borra: queda en el código como candidata, fuera del default y con tests,
   hasta que exista un mundo que la mida. Es una excepción a la regla de red única
   ([2.3](#23-reglas-de-evidencia)).
7. **Cambiar de enfoque antes que empujar contra la pared** (metadato: 2026-12-21). Cuando un
   problema resiste dentro de su formulación, se busca la representación en la que se vuelve
   simple, como hacen Laplace, Fourier o los números complejos con problemas intratables en su
   dominio original. Las herramientas acumuladas de la matemática, de la electrónica digital y
   analógica, del procesamiento de señales y del control son analogías a explorar antes de diseñar
   desde cero. La literatura se lee en los dos sentidos: lo que funcionó y, con el mismo peso, dónde
   chocaron otros, para no repetir el mismo intento. Los avances medidos que salieron de un cambio
   de dominio, como la salida en log-odds ([6.12](#612-error-de-salida-en-el-dominio-log-odds-prueba-formal))
   y la proyección ortogonal ([6.8](#68-proyección-ortogonal-hebbiana-etapa-5-segunda-prueba)), se
   registran como tales en [8.5](#85-líneas-exploratorias-cambios-de-dominio).
8. **Una mejora entra si gana donde se puede medir y no daña donde no se puede** (metadato:
   2026-12-22). Una pieza pasa al default si gana en una prueba válida, sean los bancos externos, un
   juego u otro mundo, y no empeora la vida ni la anticipación en el mundo de evaluación W4, por no
   inferioridad con un margen fijado antes de medir. El mundo ya no tiene que demostrar una ganancia
   que no puede medir: solo tiene que demostrar que la pieza no daña. Origen: el sueño con repaso
   ([6.13](#613-sueño-con-repaso-generativo-etapa-5-sexta-prueba), [6.18](#618-sueño-con-salida-en-log-odds-y-sueño-en-w4-etapa-5-octava-prueba))
   ganaba en los bancos y solo costaba en W4, porque en W4 el default no olvida; con la regla
   anterior no podía entrar nunca. Desde el examen único ([5.9](#59-examen-único)),
   una pieza que mejora un solo mundo se considera inducida y no entra: tiene que mejorar dos o más
   sin empeorar ninguno.

   **Qué cuenta como un mundo** (metadato: 2026-12-25). Los tres bancos externos (`smnist_mir`,
   `pmnist_agem` y `pmnist_hlop`) cuentan juntos como un solo mundo: miden la misma capacidad, el
   olvido, y sobre los mismos dígitos. Una pieza que gana solo en los bancos es inducida. Vale para
   toda prueba, también si su preinscripción contaba los bancos por separado.

   **Causa de la pérdida de vida** (metadato: 2026-12-22). Cuando una pieza acorta la vida en W4, se
   separa la causa con el libro de energía ([6.15](#615-auditoría-del-balance-de-energía)) y con la
   anticipación, en línea con el orden de prioridad: primero aprender mejor, después más rápido y
   después gastar menos energía.
   - **Vive menos porque aprende peor:** baja la anticipación o el acierto en algún mundo. La pieza
     no entra.
   - **Aprende mejor y vive menos solo por el costo de energía:** el libro atribuye las muertes a la
     energía, y la anticipación y el acierto no empeoran en ningún mundo. La pieza no se descarta:
     queda como candidata con deuda de energía, y la tarea siguiente es bajar ese costo.

   Los dos rechazos previos por vida se sostienen con esta lectura. El sueño por necesidad, novena prueba de la etapa 5
   ([6.23](#623-sueño-por-necesidad-etapa-5-novena-prueba)),
   vive menos porque aprende conjunciones falsas: la anticipación baja 0.065. La capa rala
   ([6.20](#620-capa-rala-fija-en-el-cerebro-prueba-formal)) muere por energía en W4, pero aprende
   entre 11 y 15 puntos peor en los bancos.

9. **Los umbrales ordenan el trabajo, no descartan piezas** (metadato: 2026-12-26). Corrige cómo se
   aplicó la regla 8 y reemplaza su exigencia de mejorar dos mundos o más, y la de no empeorar ninguna
   medida.
   - **Por qué.** Varias piezas quedaron fuera por un corte y no por un daño demostrado. Con 10 vidas y un
     mínimo de 5, una pieza que cumple la mitad de las veces se rechaza el 38 % de las veces. Con 20 vidas y el corte de
     medio desvío en seis medidas, una pieza inocua se rechaza cerca del 30 % (cálculo con medidas
     independientes). El caso que lo mostró: el silencio de la vida cumplió 4 de 10 en MountainCar, con un mínimo de
     5, y en 139 vidas piloto pareadas de Pong no muestra daño.
   - **Las piloto eligen el ajuste y nada más.** No rechazan una pieza, salvo por un daño grande y claro.
   - **Tres resultados, no dos.** Entra; daña; o faltan vidas. Con duda se corren más vidas, con el
     máximo y la corrección por mirar varias veces fijados antes. La duda no descarta.
   - **Qué es dañar.** Una pérdida demostrada, con el IC entero del lado malo, y que importa: 10 % o más del
     valor del default, el margen que ya usa W4, el mismo en todos los mundos. Una pérdida menor se informa y no veta.
     El 10 % se lee en la media y el IC solo dice de qué lado está.
   - **Cerca del techo manda el error** (metadato: 2026-12-27; rige para lo que se mida desde ahora). En una proporción, perder 10 % desde 0.96 multiplica
     los errores por 3.4. También es daño que la parte que falla, 1 − acierto, crezca la mitad o más, con el IC entero del lado
     malo. Los dos cortes coinciden en un acierto de 0.83; por encima el del error es el más exigente. El valor es una convención, fijada
     antes de usarla.
   - **Las pérdidas chicas no se acumulan sin que se vea.** Cada versión nueva se compara con la vigente y también, en cada mundo, con
     la mejor versión anterior. Lo que cada una perdió sin llegar a daño se suma en una tabla; si la suma llega al margen, es daño.
   - **Qué es ganar.** Una ganancia demostrada en un mundo alcanza, si no daña los otros. Los bancos
     externos cuentan como un mundo, y ganar ahí vale.
   - **Las piezas que ayudan se prueban juntas.** Se arma una versión con todas ellas y se compara entera con el default
     vigente, con semillas nuevas. Si gana, es el default nuevo.
   - **Lo que no cambia.** El criterio se escribe antes de medir, se mide con semillas nuevas, y los datos que
     sugirieron una pieza no la confirman.

10. **La suficiencia es el estado de reposo** (metadato: 2026-12-26). La red aprende cuando lo que sabe no
    alcanza para el desafío que enfrenta. Cuando alcanza, deja de cambiar lo que ya sabe y lo conserva.
    - **Qué es el riesgo vital.** Que lo que sabe deje de alcanzar para el objetivo, por un desafío nuevo o por un
      cambio del entorno. Ese riesgo abre el aprendizaje; la energía baja, por sí sola, no. Logrado el objetivo, y
      sin cambios, no hay riesgo. Para que valga, el mundo tiene que permitir vivir de un desafío dominado.
    - **Suficiente es el máximo alcanzable, no lo justo para vivir** (metadato: 2026-12-27). Mientras pueda mejorar, la red
      sigue mejorando. Descansa cuando ya no falla, o cuando practicar dejó de mejorarla. Mejora sobre una copia y la adopta
      solo si demuestra ser mejor, para no arruinar lo que ya sabe. Origen: en la prueba de quietud, la forma que descansaba al
      alcanzarle para vivir acertó 0.978 en CartPole contra 0.991 del default, que seguía aprendiendo; en Pong pasó lo contrario,
      0.992 contra 0.970.
    - **Reposo atento.** Con el desafío dominado sigue percibiendo y anticipando. El aprendizaje se reabre si
      cambia el desafío, o si el desafío es el mismo y cambió el entorno.
    - **Convivencia.** Aprender algo nuevo no pisa lo anterior. Si cambia una parte de lo conocido, se
      reaprende esa parte.
    - **Sin hambre de aprender.** Si nada cambia y el objetivo está logrado, lo que sabe es suficiente para
      vivir. La energía se repone actuando con lo que sabe: una red que necesita aprender siempre para
      sobrevivir no es viable.
    - **Explorar premia; no explorar no mata.** Hay dos motivos para explorar. Por necesidad: lo que sabe no alcanza
      y no mejora. Por gusto: con reserva de sobra y sin riesgo, da un premio chico que se agota con lo
      conocido. No hacerlo no cuesta energía ni abre el aprendizaje de lo dominado, y se corta apenas baja la reserva o
      aparece un riesgo. Estado: hipótesis, sin construir; va después de la suficiencia.
    - **El entorno decide cuánto hay que explorar.** Sola y sin amenaza, una red quieta no pierde nada. Con otras que
      compiten por los mismos recursos, la que explora los acapara y la quieta pierde capacidad de vivir: ahí
      explorar es necesidad. No pide una regla aparte: es el mismo riesgo vital, lo que sabe deja de alcanzar porque cambió el
      entorno. Lo que sí pide es notarlo a tiempo, por la caída de lo que obtiene y antes de quedarse sin reserva.
    - **Cómo se mide.** Una vida larga sin cambios después de dominar un desafío: el cambio de los pesos y la
      energía de aprender tienden a cero, y el rendimiento se sostiene. Estado: sin medir; ninguna versión
      actual lo cumple por diseño.

11. **Cada función tiene que ser necesaria** (metadato: 2026-12-27). Una función está en la red solo si al sacarla la red
    empeora o pierde una capacidad.
    - **La prueba es sacarla,** no recordar que ganó al entrar: las piezas que llegaron después pueden haberla vuelto
      innecesaria. Se repite cada vez que cambia el default.
    - **En qué se mira.** En todos los dominios y también en capacidades: no olvidar, reposar, explorar, aprender rápido, gastar
      menos. Alcanza con que haga falta en uno.
    - **Que no se note no es que sobre.** Se saca cuando está demostrado que sin ella no se pierde nada que importe, con el
      margen de la regla 9. Con duda, más vidas.
    - **Piezas que se cubren entre sí.** Si sacar una no cambia nada, se prueba también sacar las dos.
    - **Lo que sobra se borra del default** y queda en el historial con su medición.

12. **Cada pieza se juzga también por lo que deja aprovechar** (metadato: 2026-12-27). Conservar lo aprendido no alcanza si queda aislado. Las piezas
    de memoria y de capas se miden, además, por si lo aprendido ayuda en un problema distinto (punto 5 del principio rector).

13. **Decide el balance contra la red vigente, en la vida entera** (metadato: 2026-12-27). Corrige cómo se usan los cortes que fija el propio proyecto.
    - **La pregunta es una:** con la pieza, ¿la red es mejor que la vigente? Se responde sobre la vida completa: cuánto tarda en dominar todo, cuánto acierta,
      cuánto conserva y cuánto gasta, en ese orden de prioridad.
    - **Un corte escrito de antemano no deja afuera a una pieza.** Sirve para saber cuántas vidas hacen falta y para refutar una explicación. Que una pieza no funcione
      como se predijo cambia lo que se sabe de ella, no lo que aporta.
    - **La comparación es con la vigente.** Ser peor que otra candidata, o fallar donde la vigente también falla, no es un daño.
    - **Una pérdida chica se informa y se pesa.** También la del corte por tasa de error de la regla 9: avisa, no veta. Queda afuera lo que empeora el balance, o lo que
      hace perder una capacidad.
    - **El caso que lo mostró:** notar el cambio al ver se dio por refutado porque en el espejo cambia de rama en más del 20 % de las vidas, un límite elegido a mano. Contra la
      vigente, en el espejo no pierde: vuelve a dominar en 24 631 pasos contra 25 618, IC [−3 165, 5 138].

**Reorientación: necesidad, plasticidad y supervivencia** (metadato: 2026-12-19). La etapa 3
enseñó cada capa con la etiqueta de la respuesta correcta transportada por reglas locales, el
problema clásico del campo. El avance fue chico: la sonda de la capa 3 pasó de 27.49 % (H3d) a
28.85 % (H-a) en CIFAR gris local, tres capas siguen debajo de una, y fallaron cuatro hipótesis
causales: el ruido hacia adelante, la inhibición lateral, el oráculo sin ruido y la regla
evolucionada en el sustituto de tasas. Los datos propios sugieren que el límite está en la fuente
de la enseñanza: con 10 clases como único maestro, las capas colapsan a pocas dimensiones, y una
enseñanza sin ruido de muestreo no mejora nada. Desde entonces el plan se ordena alrededor del lazo
necesidad → plasticidad → supervivencia:

- la etapa 3 queda cerrada en su forma supervisada; su pregunta, si la profundidad paga, pasa a la
  etapa 4 sin etiquetas;
- la etapa 4 es anticipar por necesidad: el objetivo de cada capa es su propia entrada siguiente y
  el tercer factor es la necesidad;
- la etapa 7 es la vida autónoma, y su criterio se fija contra la referencia que ya vive en el
  mundo;
- las etapas 4 y 7 se evalúan con tres medidas en el mundo: vida media, balance de energía por paso
  y energía gastada en aprender por paso.

La etapa 4 se mide en el mundo digital con controles del mismo tamaño y el mismo costo por spike:
la misma red sin plasticidad, el reservorio con la misma compuerta y el mismo aprendizaje sin
compuerta. Las pruebas, de necesidad 1 a necesidad 3, están en [6.2](#62-mundo-digital-y-etapa-4).

## 3. Fundamentos biológicos

Síntesis de nueve revisiones con fuentes primarias. Las conclusiones de diseño que salen de cada
punto están en la [arquitectura objetivo](#42-arquitectura-objetivo).

### 3.1 Corteza y tálamo

- La pieza central es la piramidal de **dos compartimentos**:
  - la zona basal recibe lo que viene de abajo y la apical recibe contexto y feedback;
  - cuando coinciden, la neurona dispara una **ráfaga** ([Larkum 2013](https://www.projekte.hu-berlin.de/en/larkum/research/larkum_tins_2013)).
- La ráfaga decide la plasticidad: ráfaga con traza presináptica da LTP y spike aislado da LTD
  ([Payeur et al. 2021](https://www.biorxiv.org/content/10.1101/2020.03.30.015511.full.pdf)). La misma neurona lleva la información y la señal de
  enseñanza, sin error global.
- En 2026 se midió que el apical de L5 recibe una señal de error propia de cada neurona
  ([Francioni et al., Nature 2026](https://mcgovern.mit.edu/2026/02/25/neurons-learn)).
- Tres inhibiciones por compartimento:
  - PV estabiliza;
  - SST decide cuándo se puede aprender;
  - VIP desinhibe según la tarea.
- La memoria de corto plazo necesita el bucle con el tálamo ([Guo et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/6431254)).
- La STDP de pares no induce cambios con calcio fisiológico ([Inglebert et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7777146)).
- Las seis láminas literales, las oscilaciones como mecanismo central y la biofísica de canales
  parecen secundarias. El circuito y las reglas se conservan entre especies.

### 3.2 Memoria, razonamiento y aprender a aprender

- El hipocampo guarda un **índice**, no el contenido. Aprende en un ensayo con BTSP
  ([Bittner et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC7289271)) y enseña a la corteza repasando: si se bloquea el repaso, el
  recuerdo se pierde ([Girardeau et al. 2009](https://pubmed.ncbi.nlm.nih.gov/19749750/)).
- El cerebro separa **estructura de contenido** ([Whittington et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7707106)).
- No hay módulo simbólico: una persona con afasia grave sigue razonando
  ([Fedorenko et al. 2024](https://doi.org/10.1038/s41586-024-07522-w)).
- El cerebelo tiene 69 de los 86 mil millones de neuronas y predice lo que viene, también en
  cognición ([Buckner 2013](https://nmr.mgh.harvard.edu/publications/journal_articles/3592)).
- Un niño aprende con unas mil veces menos datos que un modelo de lenguaje
  ([Frank 2023](https://doi.org/10.1016/j.tics.2023.08.007)).

### 3.3 Otros intentos de cerebro artificial

- Copiar la estructura no dio función: Blue Brain, Human Brain Project, la corteza de ratón en
  Fugaku.
- Donde hubo capacidad, vino de diseño a mano por tarea (Spaun), de entrenamiento clásico por
  fuera (V1 del Allen con BPTT) o de un módulo repetido en un dominio chico (Monty).
- Hebb solo tiene techo bajo ([SoftHebb](https://arxiv.org/abs/2209.11883): 27 % en ImageNet). Con una señal local de predicción
  o de error, avanza ([Halvagal y Zenke 2023](https://doi.org/10.1038/s41593-023-01460-y), [e-prop](https://pmc.ncbi.nlm.nih.gov/articles/PMC7367848)).
- **La pared común:** nadie logró un aprendizaje local, online y sin maestro que reparta el crédito
  en profundidad y en el tiempo. Ningún proyecto con arquitectura cerebral llegó a razonar como una
  persona.

### 3.4 Cómo construye la naturaleza

La naturaleza no diseña el circuito adulto; especifica cuatro cosas, y la estructura es su punto
fijo.

- **Un costo.** El presupuesto de energía obliga a la escasez: menos del 1 % de neuronas activas a
  la vez ([Lennie 2003](https://www2.bcs.rochester.edu/sites/plennie/pdfs/Lennie03a.pdf)). Minimizando error más costo por spike emergen el balance
  E/I, la escasez y las unidades de error ([Denève y Machens 2016](https://doi.org/10.1038/nn.4243)).
- **Reglas, no conexiones.** El genoma no alcanza para las sinapsis: codifica reglas de crecimiento
  y de aprendizaje ([Zador 2019](https://www.nature.com/articles/s41467-019-11786-6)).
- **Un calendario.** Actividad espontánea antes de la experiencia, conectar de más, poda con tasa
  decreciente y cierre de períodos críticos por la inhibición ([Petanjek 2011](https://doi.org/10.1073/pnas.1105108108),
  [Hensch 2005](https://doi.org/10.1038/nrn1787)).
- **Un lazo con el mundo.** Aprender prediciendo las consecuencias de las propias acciones, con
  copia eferente ([Held y Hein 1963](https://doi.org/10.1037/h0040546), [Keller 2012](https://doi.org/10.1016/j.neuron.2012.03.040)).

### 3.5 Motivaciones, evolución y desafíos

- El cerebro no recibe la recompensa: **la fabrica** a partir de un cuerpo que no puede escribir.
  - La recompensa es acercarse al equilibrio interno, con techo en lo que falta
    ([Keramati y Gutkin 2014](https://elifesciences.org/articles/04811)). Así la saciedad evita que se engañe a sí mismo.
  - El cuerpo confirma tarde si lo comido sirvió ([Grove et al. 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9365689)).
- **Miedo.** Hay defensa innata ante lo que se acerca ([Yilmaz y Meister 2013](https://pmc.ncbi.nlm.nih.gov/articles/PMC3809337)) y aprendizaje en
  un ensayo. La extinción tapa el recuerdo, no lo borra ([Milad y Quirk 2012](https://pmc.ncbi.nlm.nih.gov/articles/PMC4942586)).
- **Instinto.** El genoma fija qué se puede asociar con qué ([Garcia y Koelling 1966](https://link.springer.com/article/10.3758/BF03342209)).
- **Curiosidad.** Atrae el progreso al aprender, no la sorpresa ([Gottlieb y Oudeyer 2018](https://dx.doi.org/10.1038/s41583-018-0078-0)).
- **Emoción.** Decide qué se consolida ([McGaugh 2004](https://pubmed.ncbi.nlm.nih.gov/15217324/)).
- **Existir y reproducirse.** Es el objetivo único de la evolución, pero el individuo no lo siente:
  ejecuta aproximaciones como hambre, dolor, miedo, apego y curiosidad, que la selección calibró
  ([Singh, Lewis y Barto 2009](https://escholarship.org/content/qt2v29r0b6/qt2v29r0b6.pdf)). De ahí salen **dos lazos anidados**:
  - afuera, la selección hereda reglas e impulsos, nunca conexiones;
  - adentro, cada vida aprende guiada por esos impulsos.
- **Sin desafíos no hay desarrollo.** La capacidad de aprender evoluciona solo con cambio
  intermedio del mundo: con estabilidad gana el instinto, con caos no hay nada que aprender
  ([Dunlap y Stephens 2009, Proc R Soc B](https://doi.org/10.1098/rspb.2009.0602)). Los desafíos tienen que crecer con la población
  ([POET, Wang et al. 2019](https://arxiv.org/abs/1901.01753)).

**La plasticidad gobernada por la necesidad.** Ningún organismo aprende sin motivo: el aprendizaje
se mantuvo en la evolución porque sin él el organismo muere antes o se reproduce menos, y su costo
se paga con la misma energía que lo mantiene vivo. La evidencia sostiene cinco afirmaciones de
diseño.

1. **Tres factores.** La coincidencia de actividad pre y postsináptica deja una marca transitoria en
   la sinapsis, la traza de elegibilidad; el cambio duradero ocurre solo si un tercer factor
   llega mientras la marca existe ([Frémaux y Gerstner 2016](https://doi.org/10.3389/fncir.2015.00085);
   [Gerstner et al. 2018](https://doi.org/10.3389/fncir.2018.00053)). En la corteza, la marca
   de LTP la convierte en cambio la noradrenalina y la de LTD la serotonina, dentro de una ventana de
   segundos ([He et al. 2015](https://doi.org/10.1016/j.neuron.2015.09.037)). En CA1, una meseta
   dendrítica potencia en un solo ensayo entradas que llegaron segundos antes o después
   ([Bittner et al. 2017](https://doi.org/10.1126/science.aan3846)).
2. **El neuromodulador habilita la plasticidad cortical.** Los mismos tonos reorganizan el mapa de la
   corteza auditiva solo si se aparean con la activación del núcleo basal, la fuente de acetilcolina
   ([Kilgard y Merzenich 1998](https://doi.org/10.1126/science.279.5357.1714)). La acetilcolina
   actúa sobre el compartimento que produce las ráfagas: modula la electrogénesis de calcio del
   dendrito apical de L5 ([Williams y Fletcher 2019](https://doi.org/10.1016/j.neuron.2018.11.035)).
   En la propuesta de [Yu y Dayan 2005](https://doi.org/10.1016/j.neuron.2005.04.026), la
   acetilcolina señala la incertidumbre esperada y la noradrenalina la inesperada, que ocurre
   cuando el mundo cambia.
3. **La necesidad decide qué se procesa.** En la corteza insular, las respuestas a una señal que
   predice comida existen con hambre y desaparecen con saciedad; activar las neuronas AgRP del
   hipotálamo las restituye a través del tálamo paraventricular y la amígdala basolateral
   ([Livneh et al. 2017](https://doi.org/10.1038/nature22375)).
4. **Aprender cuesta, y el cerebro lo regula según la energía.** En *Drosophila*, formar memoria de
   largo plazo, que requiere síntesis de proteínas, acorta la supervivencia ante la falta de comida
   y agua: 17 h contra 21 h con la memoria resistente a la anestesia, que no la requiere
   ([Mery y Kawecki 2005](https://doi.org/10.1126/science.1111331)). Con hambre, el cerebro de la
   mosca desactiva la memoria aversiva de largo plazo; forzarla acorta la supervivencia, y el mismo
   estado es el que permite la memoria apetitiva de largo plazo
   ([Plaçais y Preat 2013](https://doi.org/10.1126/science.1226018)). Un ayuno leve facilita la
   memoria de largo plazo después de un solo ensayo, por una vía propia (CRTC)
   ([Hirano et al. 2013](https://doi.org/10.1126/science.1227170)). La necesidad abre la
   plasticidad que sirve para cubrirla y cierra la que no paga en la escasez. La señalización es la
   mayor parte del gasto del cerebro, lo que favorece códigos eficientes
   ([Attwell y Laughlin 2001](https://doi.org/10.1097/00004647-200110000-00001)).
5. **Regular es anticipar.** La alostasis propone que la regulación eficiente anticipa las
   necesidades y se prepara para cubrirlas antes de que aparezcan
   ([Sterling 2012](https://doi.org/10.1016/j.physbeh.2011.06.004)). La corteza visceromotora
   emite predicciones del estado del cuerpo y la ínsula granular devuelve el error
   ([Barrett y Simmons 2015](https://doi.org/10.1038/nrn3950)). En la corteza sensorial, la
   coincidencia del apical, que lleva contexto y predicción, con la entrada basal produce la ráfaga
   ([Larkum 2013](https://doi.org/10.1016/j.tins.2012.11.006)), y la predicción con sus errores
   positivos y negativos aparece como cómputo canónico de la corteza
   ([Keller y Mrsic-Flogel 2018](https://doi.org/10.1016/j.neuron.2018.10.003)).

**Consecuencia de diseño.** La elegibilidad la da el error de predicción local de cada neurona de dos
compartimentos: la ráfaga frente a su probabilidad de referencia. El tercer factor lo fabrican las
señales internas a partir de las variables vitales: el déficit, la amenaza y la sorpresa que
afecta la supervivencia. Cada spike y cada cambio sináptico se cobran. La única evaluación es la
vida en el [mundo digital](#62-mundo-digital-y-etapa-4). Sobre la forma de la compuerta, necesidad
3 midió que ni el déficit presente ni el anticipado bastan: la compuerta que entra suma al déficit
anticipado la necesidad de información, el error de anticipación reciente
([6.2.6](#626-necesidad-3-confirmación-del-cerebro-y-compuerta-por-defecto)). Con 272 semillas,
esa compuerta anticipa peor que aprender siempre, porque frena el aprendizaje temprano
([6.2.7](#627-necesidad-4-prueba-de-salida-de-la-etapa-4)). Con un período crítico igual a la
crianza, en el que la plasticidad queda abierta del todo, la necesidad de energía o de información
gobierna después sin costo de anticipación
([6.2.9](#629-necesidad-6-período-crítico-y-salida-de-la-etapa-4)). Queda abierto si se cierra
cuando el déficit es grave, como en *Drosophila*.

### 3.6 Consciente, preconsciente, subconsciente e inconsciente

Medible es el acceso, no la experiencia subjetiva.

- **Consciente:** la ignición todo o nada que difunde el contenido a toda la corteza
  ([Del Cul et al. 2007](https://doi.org/10.1371/journal.pbio.0050260)).
- **Preconsciente:** contenido local fuerte que espera atención y puede rescatarse hasta unos
  400 ms después ([Sergent et al. 2013](https://doi.org/10.1016/j.cub.2012.12.006)).
- **Subconsciente:** influye sin reporte, como la visión ciega o la memoria procedimental.
- **Inconsciente:** nunca accesible, como el hábito, el aprendizaje estadístico y las reglas mismas.
- **Puente con la neurona de dos compartimentos:** tres anestésicos distintos desacoplan el apical
  del soma en L5 ([Suzuki y Larkum 2020](https://doi.org/10.1016/j.cell.2020.01.024)). La misma pieza sostendría aprendizaje y acceso.
- Sin acceso se ejecuta una operación pero no dos encadenadas ([Sackur y Dehaene 2009](https://doi.org/10.1016/j.cognition.2009.01.010)).
- Cogitate 2025 refutó partes de las dos teorías principales
  ([Nature](https://doi.org/10.1038/s41586-025-08888-1)). El inconsciente freudiano no tiene apoyo.

### 3.7 Sueño y reorganización

- **Es anterior al cerebro.** La medusa Cassiopea, sin sistema nervioso central, duerme con rebote
  tras privación ([Nath 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5653286)). La función ancestral sería pagar el costo de estar activo
  ([Aguillon et al. 2026](https://doi.org/10.1038/s41467-025-67400-5)); la memoria se montó encima.
- **Fase lenta.**
  - Rebaja las sinapsis de forma **selectiva**: ~18 % en proporción a su tamaño, respetando las
    grandes ([de Vivo 2017](https://pubmed.ncbi.nlm.nih.gov/28154076/)). Bajar la tasa de disparo ocurre solo durmiendo
    ([Torrado Pacheco 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC7864886)).
  - El hipocampo repasa en ráfagas acopladas a husos y oscilaciones lentas. Suprimirlo empeora la
    memoria ([Girardeau 2009](https://doi.org/10.1038/nn.2384)); reactivarlo con sonidos la mejora, según el meta-análisis de [Hu 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7144680).
    Beneficia más a lo débil ([Petzka 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC7805594)).
- **Fase REM.**
  - Recombina con la corteza desacoplada. Sin REM, la corteza sobrescribe lo viejo
    ([Singh, Norman y Schapiro 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9636926)).
  - Poda espinas nuevas y fortalece otras ([Li 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5535798)).
  - Olvida activamente ([Izawa 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC7378274)).
  - Desaprende atractores falsos ([Hopfield, Feinstein y Palmer 1983](https://doi.org/10.1038/304158a0)).
  - El 59 % descubre una regla oculta tras dormir, contra el 25 % despierto ([Wagner 2004](https://pubmed.ncbi.nlm.nih.gov/14737168/)).
- **Presión.** Se acumula con el uso y se disipa con el trabajo hecho, no con el tiempo
  ([Borbély 2016](https://pubmed.ncbi.nlm.nih.gov/26762182/)). Sin dormir, lo nuevo se codifica un 19 % peor ([Yoo 2007](https://pubmed.ncbi.nlm.nih.gov/17293859/)).
- **Después hay que fijar.**
  - A una semana, evocar gana a releer: 61 % contra 40 % ([Roediger y Karpicke 2006](https://pubmed.ncbi.nlm.nih.gov/16507066/)).
  - El espaciado óptimo es ~20 % del horizonte de retención ([Cepeda 2008](https://doi.org/10.1111/j.1467-9280.2008.02209.x)).
  - Dormir entre sesiones reduce a la mitad la práctica necesaria ([Mazza 2016](https://www.psychologicalscience.org/journals/psychological-science/0956797616659930/)).
- **Sin apagar la máquina.** Delfines y aves duermen con medio cerebro ([Lyamin 2008](https://doi.org/10.1016/j.neubiorev.2008.05.023)). En
  ratas despiertas privadas de sueño, regiones sueltas se apagan un momento
  ([Vyazovskiy 2011](https://doi.org/10.1038/nature10009)). Hace falta redundancia: dos subpoblaciones que se turnan.
- **Lección común de los modelos de sueño que sí ganaron** ([Tadros 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9755223/), [González 2020](https://elifesciences.org/articles/51005),
  [van de Ven 2020](https://doi.org/10.1038/s41467-020-17866-2)): el período fuera de línea tiene que hacer algo que la vigilia no hace.
  Puede ser repasar sin entrada que compita, aplicar otra regla —escalado selectivo, generación,
  desaprendizaje— o respetar el orden de las fases.
- **El insight necesita conocimiento implícito previo** ([Verleger et al. 2013](https://doi.org/10.2478/v10053-008-0143-8): el sueño profundo actúa sobre quienes ya habían adquirido la regularidad de forma implícita).

**Repaso contra el olvido entre clases** (metadato: 2026-12-20). Relevamiento para la sexta prueba
de la etapa 5 ([6.13](#613-sueño-con-repaso-generativo-etapa-5-sexta-prueba)).

- **Biología del repaso.**
  - En el sueño de ondas lentas, las secuencias de disparo de la vigilia se repiten en la corteza
    visual y en el hipocampo, coordinadas para reflejar la misma experiencia
    ([Ji y Wilson 2007](https://doi.org/10.1038/nn1825)).
  - Reforzar con estimulación la coordinación entre ondas agudas con ripples, ondas delta y husos
    reorganiza la corteza prefrontal y mejora la memoria. Es la primera evidencia causal del diálogo
    entre hipocampo y corteza ([Maingret et al. 2016](https://pubmed.ncbi.nlm.nih.gov/27182818/)).
  - La reactivación repetida en el sueño de ondas lentas transforma e integra de a poco las
    representaciones en la neocorteza, dentro de una rebaja sináptica global
    ([Klinzing, Niethard y Born 2019](https://www.nature.com/articles/s41593-019-0467-3)).
  - Sistemas complementarios: el hipocampo aprende rápido, y su reinstalación intercala lo nuevo con
    lo viejo para integrarlo en la corteza, que aprende despacio
    ([McClelland, McNaughton y O'Reilly 1995](https://pubmed.ncbi.nlm.nih.gov/7624455/)). El hipocampo
    guarda un índice que reinstala el patrón cortical, no el patrón
    ([Teyler y DiScenna 1986](https://neomed.omeka.net/items/show/7313)).
  - El repaso no es una copia. Incluye trayectorias nunca recorridas y repite más las poco vividas
    ([Gupta et al. 2010](https://pmc.ncbi.nlm.nih.gov/articles/PMC4460981)). En humanos, lo peor
    aprendido se repasa más ([Schapiro et al. 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6156217)).
  - Ante un ambiente nuevo, el hipocampo forma un código independiente, el remapeo global
    ([Leutgeb et al. 2005](https://doi.org/10.1126/science.1114037)).
- **Modelos y cifras.** En MNIST dividido por clases, 5 tareas de 2 dígitos y cabeza única:

| Modelo | Qué es biológico | Qué no | Qué guarda | Costo | Cifra |
|---|---|---|---|---|---|
| Seudorrepaso ([Robins 1995](https://typeset.io/pdf/catastrophic-forgetting-rehearsal-and-pseudorehearsal-4e9ku43sdc.pdf)) | Repasar sin el original | Entradas al azar etiquetadas por la propia red | Nada | Un paso por seudoítem | Sin cifra en este banco |
| Repaso generativo profundo, DGR ([Shin et al. 2017](https://arxiv.org/abs/1705.08690)) | El hipocampo como modelo generativo | Generador y resolvedor por retropropagación | El generador | Entrenar un segundo modelo | — |
| FearNet ([Kemker y Kanan 2018](https://arxiv.org/abs/1711.10563)) | Hipocampo, corteza prefrontal y amígdala; fase de sueño | Retropropagación | Media y covarianza por clase en el espacio latente | Muestrea gaussianas y decodifica | Probado en CIFAR-100, CUB-200 y AudioSet |
| Repaso inspirado en el cerebro, BI-R ([van de Ven, Siegelmann y Tolias 2020](https://doi.org/10.1038/s41467-020-17866-2)) | Repaso por la retroalimentación, repaso condicionado, compuerta de contexto, repaso interno | Destilación; VAE por retropropagación | El modelo; ningún dato | 2 000 iteraciones por tarea | 94.41 % con varias pasadas ([van de Ven, Tuytelaars y Tolias 2022](https://doi.org/10.1038/s42256-022-00568-3)) |
| Sueño con repaso no supervisado, SRC ([Tadros et al. 2022](https://doi.org/10.1038/s41467-022-34938-7)) | Plasticidad hebbiana local sobre actividad espontánea, sin entradas de memorias concretas | Umbrales elegidos por un algoritmo genético; red con retropropagación en vigilia | La media de la entrada | 10 épocas por tarea, 2×1200 | 48.47 % solo, contra 19.49 % sin sueño; 86.47 % con 0.75 % de los datos viejos guardados |
| GEN y GEN-MIR ([Aljundi et al. 2019](https://arxiv.org/abs/1908.04742)) | — | VAE por retropropagación | El generador | Una pasada | 79.3 y 82.1 % |
| ER y ER-MIR ([Aljundi et al. 2019](https://arxiv.org/abs/1908.04742)) | — | Ejemplos crudos | 50 imágenes por clase | Una pasada; 10 repasos por lote de 10 | 82.1 y 87.6 % |

- **Lectura.** En una pasada, lo que sale del piso de 19 % guarda ejemplos o entrena un generador
  con retropropagación; ningún generador publicado aprende con reglas locales. Del lado biológico,
  el hipocampo guarda índices y reinstala patrones que no son copias, condicionados por lo que se
  necesita: el contexto y la debilidad del recuerdo.
- **Elección.** Hipocampo generativo con reglas hebbianas. Cada asamblea, por clase enseñada y por
  contexto, aprende la media y las direcciones principales de su entrada, y reinstala en la capa
  sensorial patrones nuevos de la misma distribución. El repaso tiene tres rasgos biológicos: lo
  condiciona la clase, lo prioriza la debilidad y lo gobierna una presión de sueño que crece con
  el error de lo aprendido. Si no fuera competitivo, el control con 50 ejemplos crudos por clase,
  el presupuesto de ER, mide cuánto cuesta no guardar ejemplos.

**Cuándo dormir: el sueño por necesidad** (metadato: 2026-12-21). Relevamiento para la novena
prueba de la etapa 5 ([6.23](#623-sueño-por-necesidad-etapa-5-novena-prueba)). Lo que funcionó y
dónde chocaron otros, por la regla 7 de [2.5](#25-plan-de-investigación-por-etapas).

- **Dos procesos** ([Borbély et al. 2016](https://pubmed.ncbi.nlm.nih.gov/26762182/)). La presión S
  crece en vigilia y baja durmiendo. Se pasa de la vigilia al sueño en un umbral alto y del sueño a
  la vigilia en uno bajo, que modula el reloj circadiano
  ([Skeldon, Dijk y Derks 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4118955)). Es un oscilador
  de relajación con histéresis. La presión mide el uso, no lo que se perdió.
- **Homeostasis sináptica** ([Tononi y Cirelli 2014](https://pubmed.ncbi.nlm.nih.gov/24411729/)). El
  sueño es el precio de la plasticidad: la vigilia potencia sinapsis y el sueño las renormaliza. La
  presión tiene un componente local: aprender una tarea sube la actividad lenta del sueño en las
  áreas que la aprendieron ([Huber et al. 2004](https://doi.org/10.1038/nature02663)). Como
  disparador, la presión por cambio sináptico crece con todo aprendizaje, haya o no olvido.
- **Sueño en redes artificiales.**
  - SRC ([Tadros et al. 2022](https://doi.org/10.1038/s41467-022-34938-7)) duerme después de cada
    tarea: necesita conocer el borde de la tarea.
  - El repaso generativo de [van de Ven, Siegelmann y Tolias 2020](https://doi.org/10.1038/s41467-020-17866-2)
    repasa en cada iteración, con costo fijo, y escalar el generador a entradas complejas es
    difícil.
  - Ninguno de los dos decide cuándo dormir.
- **Sin bordes de tarea** ([Aljundi, Kelchtermans y Tuytelaars 2019](https://arxiv.org/abs/1812.03596)).
  Consolida cuando la pérdida de una ventana de 5 lotes forma una meseta, con media y varianza bajo
  umbral, después de un pico. Dónde chocó:
  - con umbrales bajos no consolida nunca; con altos, consolida de más y aprende peor;
  - necesita un búfer de muestras difíciles reales;
  - la ganancia se achica cuando la corriente se acerca a lo iid.
- **Cuándo repasar importa.** El momento del repaso cambia el acierto final
  ([Klasson et al. 2023](https://arxiv.org/abs/2209.08660)). Hay calendarios por curva de olvido en
  los que el tiempo es el tamaño acumulado de los cambios de parámetros
  ([Feng et al. 2026](https://arxiv.org/abs/2601.03938)): un reloj, no una medida de la necesidad.
- **Detección de deriva** ([Gama et al. 2014](https://doi.org/10.1145/2523813)). CUSUM, Page-Hinkley y
  ADWIN comparan una estadística reciente con una de referencia. Todos cambian detección rápida por
  falsas alarmas, y en ninguno el umbral es independiente del ruido de la señal.
- **Recuerdos que el mundo ya cambió.** Reactivar un recuerdo lo vuelve modificable solo si hay error
  de predicción ([Sevenster, Beckers y Kindt 2013](https://pubmed.ncbi.nlm.nih.gov/23413355/)). Un
  repaso que reinstala lo viejo sin esa comparación supone que lo viejo sigue siendo verdad.
- **Analogías de otros dominios (regla 7).**
  - Control: el disparo de Schmitt, con umbrales alto y bajo, evita el castañeteo; el muestreo
    disparado por eventos mira solo cuando el estado pudo cambiar.
  - Señales: la detección de deriva compara lo rápido con lo lento, como el detector de g3.
  - Comunicaciones: el silenciador (*squelch*) de un receptor corta la salida cuando la calidad de
    la señal baja de un umbral, en lugar de amplificar ruido.
- **Elección.** Tres candidatos de señal de necesidad:
  - presión acumulada, la integral del cambio sináptico;
  - detección directa del olvido: el hipocampo genera muestras de lo que no se está viendo y la
    corteza dice si todavía las reconoce;
  - las dos combinadas.

  La medición de desarrollo de 6.23 descarta la primera como disparador: por muestra, crece mucho
  más en W4, que no olvida, que en el MNIST dividido. Queda la segunda, con el disparo de Schmitt y
  un control de realidad del tipo del silenciador: no se sondea ni se repasa si la corteza no
  reconoce lo que genera el hipocampo de lo que sí está viendo.

### 3.8 Consolidación contra la interferencia

Relevamiento de los mecanismos biológicos que protegen lo aprendido de la interferencia de lo nuevo
usando información local (metadato: 2026-12-20). Para cada candidato: base biológica, qué
información usa cada sinapsis o neurona, si necesita saber cuándo cambia la tarea y qué cifras hay
en los bancos de la comparación externa ([9.1](#91-comparación-externa)) o en los más cercanos.

| Mecanismo | Base biológica | Información que usa | ¿Necesita el aviso de cambio de tarea? | Cifras publicadas |
|---|---|---|---|---|
| Marcado y captura sináptico ([Frey y Morris 1997](https://doi.org/10.1038/385533a0); [Redondo y Morris 2011](https://doi.org/10.1038/nrn2963)) | La potenciación temprana dura menos de tres horas; un estímulo débil la vuelve tardía, dependiente de síntesis de proteínas, si otra entrada de las mismas neuronas recibió un estímulo fuerte. La marca es local, no necesita síntesis de proteínas y decae en menos de tres horas. Se reproduce en la rata viva ([Shires et al. 2012](https://doi.org/10.1038/ncomms2250)) y en la conducta: un entrenamiento débil, que solo deja memoria de corto plazo, pasa a largo plazo si cerca en el tiempo el animal explora un ambiente nuevo, no uno conocido ([Moncada y Viola 2007](https://doi.org/10.1523/JNEUROSCI.1083-07.2007); [Wang, Redondo y Morris 2010](https://doi.org/10.1073/pnas.1008638107)). Las neuronas del locus coeruleus responden a la novedad y su activación imita el efecto, que depende de los receptores D1/D5 del hipocampo ([Takeuchi et al. 2016](https://doi.org/10.1038/nature19325)) | La marca: la huella del cambio reciente de cada sinapsis. Los productos de plasticidad: comunes a la neurona, los dispara un evento fuerte o nuevo por neuromodulación | No: lo dispara la novedad | No se encontró ninguna en MNIST permutado ni dividido |
| Metaplasticidad y sinapsis en cascada ([Fusi, Drew y Abbott 2005](https://doi.org/10.1016/j.neuron.2005.02.001); [Benna y Fusi 2016](https://doi.org/10.1038/nn.4401)) | Cada sinapsis tiene estados con distinta plasticidad, procesos bioquímicos de escalas de tiempo distintas. En la cadena de Benna y Fusi, las variables ocultas se equilibran con sus vecinas y la capacidad de memoria crece casi lineal con el número de sinapsis, contra la raíz cuadrada de la cascada | Solo las variables propias de la sinapsis | No | En redes binarias con la variable oculta como estado metaplástico ([Laborieux et al. 2021](https://doi.org/10.1038/s41467-021-22768-y)): MNIST permutado con varias épocas por tarea, cerca de EWC adaptado; cifras en figura. No necesita las fronteras de tarea |
| Importancia sináptica, SI ([Zenke, Poole y Ganguli 2017](https://arxiv.org/abs/1703.04200)) | Abstracción de la complejidad sináptica; los autores no afirman que las sinapsis biológicas se comporten así | La integral de camino del gradiente por el cambio de cada peso, calculable en la sinapsis; el gradiente es global | Sí: la importancia y el ancla se actualizan al terminar cada tarea | En el protocolo de A-GEM no entrenó con los hiperparámetros de su validación ([Chaudhry et al. 2019](https://arxiv.org/abs/1812.00420)). Con 100 tareas y varias épocas, 82.3 % ([Masse et al. 2018](https://doi.org/10.1073/pnas.1803839115)). Reimplementada aquí con gradiente y fronteras: 87.3 % en `pmnist_agem` y 91.8 % en `pmnist_hlop` |
| Proyección ortogonal hebbiana con lateral, HLOP ([Xiao et al. 2024](https://arxiv.org/abs/2402.11984)) | Conexiones laterales con aprendizaje hebbiano y antihebbiano que extraen el subespacio principal de la actividad. Que un circuito lateral proyecte las trazas de plasticidad es una propuesta, sin medición directa | La traza presináptica menos su proyección en el subespacio de las tareas viejas, x − HᵀHx, que calcula el circuito lateral; neuronas de subespacio por capa: 80, 200 y 100 en la primera tarea y 70 más por tarea, 20 menos cada 3 tareas | Sí: el subespacio nuevo se consolida al terminar cada tarea | `pmnist_hlop`: 95.15 %, BWT −1.30 (red de spikes con DSR); 95.25 % en una red sin spikes. GPM 94.80 %, EWC 91.45 %, sin protección 70.61 %, todo junto 96.15 %. Con alineamiento de feedback y de signo, cifras solo en figura |
| Compuertas de contexto dendríticas ([Masse et al. 2018](https://doi.org/10.1073/pnas.1803839115); [Iyer et al. 2022](https://doi.org/10.3389/fnbot.2022.846219)) | Segmentos dendríticos que reconocen un contexto y habilitan a la neurona, con inhibición local que deja pocas activas | Un vector de contexto que llega a las dendritas: la identidad de la tarea (XdG) o un prototipo de la tarea, que puede formarse en línea con una prueba t entre lotes | XdG sí; los prototipos en línea, no | MNIST permutado, 100 tareas: XdG + SI 95.4 %, XdG sola 61.4 %. Dendritas activas, promedio de 8 semillas: 10 tareas 94.6 % con el contexto dado y 94.3 % con prototipos en línea; con SI, 97.2 %; 100 tareas: 81.4, 76.9 y 91.6 % |

Para consolidar sin aviso externo, [Aljundi, Kelchtermans y Tuytelaars 2019](https://arxiv.org/abs/1812.03596)
deciden cuándo actualizar la importancia mirando la pérdida: una meseta indica que lo actual está
aprendido y un pico, que llegó algo distinto.

**Elección para la primera prueba de la etapa 5: marcado y captura con importancia local.** Cada
sinapsis lleva una marca, la huella de sus propios cambios: la integral de camino de SI con el
cambio de la regla local en lugar del gradiente. Una captura convierte la marca en importancia
consolidada y fija el valor consolidado, hacia el que la sinapsis tiende a volver en proporción a
su importancia. La captura la dispara la sorpresa: el mismo detector de error inesperado de la
compuerta g3. Diseño en [6.7](#67-consolidación-por-marcado-y-captura-etapa-5-primera-prueba).

- **Base biológica.** Es el candidato con más evidencia experimental. Marca local, productos
  comunes a la neurona y captura por novedad están medidos en el corte, en la rata viva y en la
  conducta, y su desencadenante, la novedad que activa el locus coeruleus, también. Encaja en el
  esquema de tres factores de [3.5](#35-motivaciones-evolución-y-desafíos): la marca es la
  elegibilidad y la sorpresa es el tercer factor.
- **Compatibilidad con la necesidad.** Consolidar queda gobernado por la sorpresa que ya mide el
  cerebro: el error de anticipación inesperado que en g3 reabre la plasticidad. La sorpresa que
  reabre el aprendizaje consolida lo anterior. No hace falta un aviso de cambio de tarea, que la
  red no recibe. No agrega spikes: consolidar es estado sináptico, y cada sinapsis capturada se
  cobra como un cambio, como la memoria de largo plazo que cuesta vida en *Drosophila*
  ([Mery y Kawecki 2005](https://doi.org/10.1126/science.1111331)).
- **Potencial medido.** La misma forma de cálculo, con el gradiente y las fronteras, sube el acierto
  final de los bancos 36.6 puntos en `pmnist_agem` (SI 87.3 % contra 50.7 % de SGD) y 7.2 en
  `pmnist_hlop` (91.8 contra 84.6 %). HLOP tiene la mejor cifra publicada, 95.15 %, pero necesita
  neuronas laterales que disparan y aprenden en cada paso, las fronteras de tarea y un circuito sin
  medición directa. Queda como candidato siguiente y es combinable. Las compuertas de contexto
  necesitan la identidad de la tarea o una inferencia aparte. La metaplasticidad sola no tiene cifras
  en el texto.
- **Predicción que puede fallar.** Con la regla local en lugar del gradiente, la marca puede no
  señalar las sinapsis de las que depende lo aprendido: en las capas ocultas, el cambio de tipo fa
  se alinea poco con el gradiente.
- **Resultado** ([6.7](#67-consolidación-por-marcado-y-captura-etapa-5-primera-prueba)). Sube 18.5 puntos el permutado de A-GEM y no mueve el de HLOP, donde la
  calibración la dejó apagada. No cumple y se borró. HLOP pasa a ser el candidato siguiente.

**Segunda prueba: proyección ortogonal hebbiana** ([6.8](#68-proyección-ortogonal-hebbiana-etapa-5-segunda-prueba)). Es HLOP sin aviso de cambio de tarea: la
captura del subespacio la dispara la sorpresa. Qué parte del circuito tiene base medida y qué parte
no:

| Pieza del circuito | Estado de la evidencia |
|---|---|
| Plasticidad hebbiana en las sinapsis excitatorias | Medida ([3.1](#31-corteza-y-tálamo), [3.5](#35-motivaciones-evolución-y-desafíos)) |
| Plasticidad en las sinapsis inhibitorias, dependiente de la coincidencia de actividad | Medida: en cortes de corteza auditiva, la sincronía de pre y post modifica las sinapsis inhibitorias sobre neuronas de L5, en interacción con las excitatorias coactivadas ([D'amour y Froemke 2015](https://doi.org/10.1016/j.neuron.2015.03.014)) |
| Un circuito lateral con plasticidad hebbiana y antihebbiana que extrae el subespacio principal de la actividad | Resultado matemático, no medido en el tejido: una neurona con la regla de Oja extrae la componente principal ([Oja 1982](https://doi.org/10.1007/BF00275687)); varias, con la regla generalizada, las componentes en orden ([Sanger 1989](https://doi.org/10.1016/0893-6080(89)90044-0)); las redes con aprendizaje hebbiano hacia adelante y antihebbiano lateral optimizan objetivos de proyección en el subespacio principal ([Pehlevan, Sengupta y Chklovskii 2018](https://arxiv.org/abs/1703.07914)) |
| La inhibición controla la señal de plasticidad de una sinapsis concreta | Medido en parte: las interneuronas SST suprimen el Ca²⁺ de una espina sin afectar a las vecinas, con sinapsis sobre la cabeza de la espina ([Chiu et al. 2013](https://doi.org/10.1126/science.1234274)). Que esa inhibición reste de la traza presináptica su proyección sobre lo ya aprendido, la operación de HLOP, no está medido |
| Representaciones ortogonales que evitan la interferencia | Observado como resultado, no como mecanismo: en la corteza auditiva del ratón, la representación sensorial rota hacia una de memoria ortogonal ([Libby y Buschman 2021](https://doi.org/10.1038/s41593-021-00821-9)) |
| Captura disparada por la novedad | Medida, la misma base que el marcado y captura (tabla de arriba). La novedad «distinta», sin relación con lo vivido, activa el locus coeruleus y dispara una consolidación fuerte; la parecida actúa por el área tegmental ventral ([Duszkiewicz et al. 2019](https://doi.org/10.1016/j.tins.2018.10.002)) |

Resultado ([6.8](#68-proyección-ortogonal-hebbiana-etapa-5-segunda-prueba), [6.9](#69-proyección-con-necesidad-y-mundo-con-recurrencia-etapa-5-tercera-prueba)): gana en los dos permutados (+27.3 y +11.7 puntos; con necesidad, +26.2 y
+11.3). W2 la rechazó por la vida, pero no mide la memoria. W3, con estaciones que vuelven, no pasó su
validación. Queda como candidata fuera del default, por la regla 6 de 2.5. Diferencias con HLOP publicado: la regla lateral es la generalizada de Sanger, que ordena las
componentes, en lugar de la de subespacio. Cuántas neuronas se consolidan lo decide un umbral de
energía, como en GPM, en lugar de un número fijo por tarea. La captura la disparan el error
inesperado y la novedad sensorial, en lugar del fin de cada tarea.

### 3.9 Error de salida en el dominio log-odds

Fundamento de la prueba formal de [6.12](#612-error-de-salida-en-el-dominio-log-odds-prueba-formal)
(metadato: 2026-12-21). El origen es la exploración de
[8.5](#85-líneas-exploratorias-cambios-de-dominio).

- **Qué cambia.** La unidad de salida es logística: e = σ(gain z − 2), con z = W x + b y gain 4.
  - Con la regla de H3c, d = (p − pb) e / amp. Con pb 0.5, amp 0.125 y gain 4, el recorte de p no
    actúa en la salida, y d = gain e (1 − e) (t − e). Es exactamente menos el gradiente del error
    cuadrático (t − e)² / 2 respecto de z.
  - La alternativa es d = t − e. Es menos el gradiente respecto de z de la entropía cruzada binaria
    de cada unidad logística, −[t ln e + (1 − t) ln(1 − e)], dividido por gain, una constante que
    absorbe la tasa de aprendizaje.
  - Es la entropía cruzada de 4 unidades logísticas independientes, no la de una softmax: las
    salidas no se normalizan entre sí al aprender. La predicción las normaliza después, al apostar.
  - Es el enlace canónico de la variable de Bernoulli: en el dominio log-odds, el error es lineal en
    el potencial. `tests/test_logodds.py` verifica las dos equivalencias con gradientes numéricos.
- **Por qué importa.** El factor e (1 − e) se anula cuando la salida satura. Una salida que dice 1
  cuando la respuesta es otra, o 0 cuando debía responder, casi no cambia. Lo aprendido no se puede
  desaprender, y el reaprendizaje después de un cambio de reglas se vuelve lento.
- **Qué no cambia.** Las ocultas siguen con H3c y retroalimentación fija al azar; en su régimen
  lineal, el cerebro pasa a ser alineamiento de feedback con entropía cruzada en la salida. El
  período crítico, la compuerta g3, el actor y el crítico no cambian.
- **Base biológica, parcial.**
  - Medido: las mesetas dendríticas inducen plasticidad sin spikes somáticos. En la corteza
    somatosensorial del ratón, la estimulación de los bigotes potencia sinapsis de piramidales de
    L2/3 en ausencia de spikes somáticos, mediante mesetas dependientes de NMDA
    ([Gambino et al. 2014](https://doi.org/10.1038/nature13664)). En CA1, una meseta potencia
    entradas que no coincidieron con potenciales de acción ni con despolarización somática
    ([Bittner et al. 2017](https://doi.org/10.1126/science.aan3846)). Esa plasticidad es
    bidireccional ([Milstein et al. 2021](https://elifesciences.org/articles/73046)). La
    plasticidad no necesita la tasa propia como factor, que es lo que el término e (1 − e) exige.
  - No medido: que la enseñanza apical compare el objetivo con la tasa propia en el dominio
    log-odds, es decir, que el cambio sea proporcional a t − e. Tampoco está medido en las piramidales
    de L5 que el modelo representa.

## 4. Arquitectura

### 4.1 Arquitectura vigente: el cerebro en tasas

El cerebro por defecto del agente es `CerebroTasas` (`bioelastic/mundo/cerebro.py`, sobre `RateNet`
de `bioelastic/dendritas/rate.py`). Lo eligió la ronda 3 del banco de conjunciones con el principio
de prioridad, y necesidad 3 lo confirmó con semillas nuevas
([6.2](#62-mundo-digital-y-etapa-4)). Su plasticidad la gobierna un período crítico igual a la
crianza y después la compuerta g3, que pasaron la prueba de salida de la etapa 4
([6.2.9](#629-necesidad-6-período-crítico-y-salida-de-la-etapa-4)). Vive en el mundo digital (`bioelastic/mundo/`) dentro de
`Agente`. Con `Agente(aprendiz="minimo")`, el agente usa el aprendiz mínimo con la tabla de pares,
que conoce la estructura del mundo: es el techo descriptivo y reproduce las fases 1 a 4 del mundo.
Desde la versión 0.4.0 la vuelta del error aprende, la red explora cuando nada de lo que pasa enseña y la tasa es 0.1 ([6.37](#637-capas-que-pagan-la-vuelta-del-error-que-aprende)). «Default» en lo medido antes del
2026-12-27 es la 0.3.0 o una anterior; se reproducen bit a bit con `CerebroTasas(**DEFECTO_030)` y, sin sueño, sumando `sueno=None`.
Desde la versión 0.3.0 el default duerme. Toda cifra «del default» medida antes del 2026-12-26 en este documento es de la red sin sueño.

```mermaid
flowchart LR
    M["Mundo digital: W2, W4 o un juego<br/>cobra cada spike esperado y cada sinapsis cambiada"]
    subgraph C["CerebroTasas: piramidales de dos compartimentos en tasas"]
        H1["Oculta 1 (32)"] --> H2["Oculta 2 (32)"] --> S["Salida (4)<br/>anticipa el próximo símbolo"]
        V["Circuito lateral: velocidad propia por modo<br/>(Sanger local, 0.3)"] -. "frena los modos fuertes" .-> H1
        V -. "ídem" .-> H2
        S -. "error t − e (log-odds), feedback que aprende" .-> H2
        H2 -. "ídem" .-> H1
    end
    M -- "corriente sensorial: 17 líneas" --> H1
    M -- "símbolo que llegó, al apical de la salida" --> S
    S --> AP["Apuesta con la anticipación"]
    H1 --> L["Actor y crítico<br/>lecturas lineales, TD(λ)"]
    H2 --> L
    L --> A["Acto"]
    AP --> M
    A --> M
    G["Compuerta: período crítico (crianza) abierto del todo<br/>después g3: necesidad de energía o de información"]
    M -- "energía y balance" --> G
    S -- "error de anticipación" --> G
    G -. "habilita la plasticidad con probabilidad N" .-> C
    HI["Hipocampo de episodios<br/>hasta 50 entradas reales por símbolo y contexto"]
    C -- "lo que aprende despierta" --> HI
    HI -. "si detecta olvido, y en un rato seguro: repaso dormida" .-> C
```

| Pieza | Implementación | Evidencia |
|---|---|---|
| Neurona | Piramidal de dos compartimentos en valor esperado: el basal integra la capa de abajo y da la tasa de eventos e (sigmoide); el apical recibe la enseñanza en la salida y la retroalimentación en las ocultas | [Larkum 2013](https://doi.org/10.1016/j.tins.2012.11.006), [3.1](#31-corteza-y-tálamo) |
| Red | Entrada sensorial de K + 14 líneas, 17 en el mundo W2 con sus 3 fuentes (fuente atendida, símbolo actual y anterior, recuerdo y contexto); ocultas de 32 y 32; salida de 4. La interocepción y el resto de la observación van al actor y al crítico | El mismo tamaño que el cerebro en spikes de necesidad 1 y 2 |
| Objetivo de aprendizaje | Anticipar el próximo símbolo de la fuente atendida. El símbolo que llega es la enseñanza del apical de la salida; no hay etiquetas externas. Solo la salida anticipa: las ocultas aprenden con el error de anticipación que baja por la retroalimentación. Que cada capa anticipe su propia entrada sigue como objetivo de la etapa 4 | [6.2.2](#622-necesidad-1-anticipar-solo-cuando-hace-falta) |
| Plasticidad local por ráfagas (H3c) en las ocultas; salida en log-odds | Ocultas: ráfaga esperada p = clip(pb + amp h u, 0, 1), con pb 0.5, amp 0.125 y ganancia apical h = gain (1 − e), el análogo de la SST local. ΔW = eta (p − pb) e / amp · e_abajo, con eta 0.1 (0.3 entre 6.14 y la 0.4.0). Salida: d = t − e, el error en el dominio log-odds, en lugar de la regla de ráfagas, que en la salida es d = gain e (1 − e) (t − e) y no desaprende lo saturado ([3.9](#39-error-de-salida-en-el-dominio-log-odds)) | En tasas, 3 capas dan 38.16 en CIFAR gris local, igual a fa ([6.1.5](#615-etapa-3-crédito-entre-capas)); en el banco, 0.955 ([6.2.4](#624-banco-de-conjunciones-la-causa-y-el-sustrato)). La salida en log-odds, en W4: anticipación +0.187, vida +7 592 pasos y reaprendizaje tras reglas nuevas en 609 pasos contra 1 061, 272 semillas ([6.12](#612-error-de-salida-en-el-dominio-log-odds-prueba-formal)) |
| Velocidad propia por modo | El circuito lateral de cada capa (el de la proyección, sin consolidar) aprende con la regla de Sanger las primeras n/4 componentes de su entrada; la traza de la plasticidad frena cada modo fuerte con la ganancia mín(1, (1 + ε) m / (λᵢ + ε m)), ε 0.3. La norma de cada fila lateral está acotada en 1.5. Los spikes y las sinapsis laterales se cobran | En W4, contra la salida en log-odds sola: anticipación +0.123, vida +9 986 pasos, reaprendizaje tras reglas nuevas en 336 pasos contra 597, 272 semillas ([6.14](#614-velocidad-propia-por-modo-local-prueba-formal)) |
| Retroalimentación que aprende (desde 0.4.0) | De cada capa a la de abajo: la oculta 2 la recibe de la salida y la oculta 1 de la oculta 2. Nace al azar, y cada sinapsis que baja cambia lo mismo que la que sube entre las mismas dos neuronas, así que el error llega con la dirección correcta. No se copia ningún peso. Se cobra cada sinapsis que cambia. `CerebroTasas(retro=None)` la deja fija, como hasta la 0.3.0 | [Akrout et al. 2019](https://arxiv.org/abs/1904.05391); W4: +1 338 [+1 001, +1 675] pasos, 1 000 pares ([6.37](#637-capas-que-pagan-la-vuelta-del-error-que-aprende)) |
| Exploración en silencio (desde 0.4.0) | Un crítico aparte, sin premio, aprende el valor de lo desconocido y sesga la elección; no enseña al actor. Solo se expresa cuando nada de lo que pasa cambia la energía, y se calla mientras lo cobrado alcance para vivir (`explorar=1000, silencio=True, sustento=True`) | MountainCar y Acrobot; sin ella la vuelta daña Acrobot ([6.35](#635-el-silencio-de-la-vida-explorar-solo-cuando-nada-de-lo-que-pasa-enseña), [6.37](#637-capas-que-pagan-la-vuelta-del-error-que-aprende)) |
| Compuerta de necesidad con período crítico | En los primeros 4 000 pasos de la vida, igual a la crianza, el evento que habilita la plasticidad ocurre en cada paso. Después, g3 (`alostatica_informacion`): N = max(N_E, N_inf), con N_E = max(hambre(E), hambre(E + τ b̂)), τ 1 000, donde b̂ es la media móvil del balance de energía por paso; N_inf = 1 en modo «aprender» y κ ε en modo «consolidado» (κ 0.5), con histéresis sobre el error de anticipación (θ 0.7, δ 0.05). Otras compuertas, como condiciones de prueba: `siempre`, `deficit`, `alostatica`, `alostatica_sorpresa` (g2) | Necesidad 6: la misma vida y anticipación que aprender siempre con 23 % menos de energía de aprender, 272 semillas ([6.2.9](#629-necesidad-6-período-crítico-y-salida-de-la-etapa-4)); sin período crítico, g2 y g3 anticipaban peor ([6.2.7](#627-necesidad-4-prueba-de-salida-de-la-etapa-4), [6.2.8](#628-necesidad-5-compuerta-g3-la-necesidad-de-información-manda)) |
| Sueño de episodios, por necesidad y seguro (desde 0.3.0) | El hipocampo guarda hasta 50 entradas reales por símbolo y contexto. Cada 100 eventos de aprendizaje la red se sondea con episodios de lo que no está viendo; si el error subió 0.02 o más, duerme en ratos de 2 pasos, solo con la energía llena y sin racha en juego, y repasa. `CerebroTasas(sueno=None)` es el default anterior, bit a bit | Bancos, acierto final: +41.2, +20.4 y +16.2 puntos. W4: vida −454 pasos [−1 124, 215], 272 semillas. Pong que evoluciona: −0.12 niveles [−0.61, 0.36], 90 semillas ([6.26](#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)) |
| Energía | Spikes esperados: 25 por unidad con tasa 1 (10 eventos y 3 pb de ráfaga), al percibir y al aprender, más cada sinapsis cambiada. Precio por spike: 10⁻⁶ | El mismo conteo que los spikes del núcleo en el banco |
| Actor y crítico | Lecturas lineales sobre la observación y las ocultas, con TD(λ) | Las del aprendiz mínimo del mundo |

**Qué conserva y qué pierde respecto del núcleo en spikes.** Conserva la regla de ráfagas como
valor esperado, el apical, la enseñanza local, la retroalimentación por un camino propio, la ganancia apical
de la SST local, la compuerta de necesidad con período crítico y el costo de aprender. Pierde los eventos discretos y su
ruido de muestreo, la ráfaga como multiplexado de información y enseñanza, el período refractario,
la plasticidad de corto plazo, la PV, la homeostasis intrínseca y la retroalimentación directa.
Plausibilidad: pb 0.5 queda fuera de lo observado in vivo (10–30 %).

### 4.2 Arquitectura objetivo

Diagrama de la red hacia la que se trabaja. Los bloques marcados «objetivo, no implementado» no
tienen código todavía.

```mermaid
flowchart TB
    EV["Evolución: se heredan reglas e impulsos, nunca conexiones"] --> G["Genoma compacto<br/>reglas de plasticidad · impulsos · calendario"]
    G --> V
    subgraph V["Una vida"]
        M["Mundo digital con desafíos que cambian<br/>fuentes de datos y problemas"] <--> C["Interfaces digitales y recursos propios<br/>energía de cómputo · memoria"]
        C --> N["Neuromoduladores: recompensa, sorpresa, incertidumbre"]
        M --> R["Corteza: columna repetida de neuronas de dos compartimentos<br/>ráfaga · inhibición PV/SST/VIP"]
        R <--> T["Tálamo: enruta y sostiene<br/>objetivo, no implementado"]
        R <--> H["Hipocampo: índice rápido en un ensayo<br/>objetivo, no implementado"]
        R <--> B["Ganglios basales: compuerta y hábito<br/>objetivo, no implementado"]
        R <--> CB["Cerebelo: predicción<br/>objetivo, no implementado"]
        N --> R
        R --> A["Acción y copia eferente"] --> M
        H -. "reorganización local por presión" .-> R
    end
    V -->|"sobrevivir y reproducirse"| EV
```

| Bloque | Estado | Dónde |
|---|---|---|
| Evolución de genomas con desafíos que coevolucionan | prototipo; la fase 4b está en pausa hasta la etapa 8 | `bioelastic/mundo/evolucion.py`, [6.2.1](#621-fases-1-a-4-del-mundo) |
| Mundo digital, interfaces y recursos propios | en uso: el mundo W2 es la evaluación de la etapa 4 | `bioelastic/mundo/`, [6.2](#62-mundo-digital-y-etapa-4) |
| Neuromoduladores como señales internas fabricadas por los recursos | en uso como tercer factor: la compuerta de necesidad del cerebro, con período crítico y después necesidad de energía o de información (g3); las demás señales internas son el prototipo de las fases 2 y 3 del mundo | `bioelastic/mundo/cerebro.py`, `bioelastic/mundo/senales.py` |
| Neurona de dos compartimentos y ráfagas | en uso, en tasas: es el cerebro por defecto del agente ([4.1](#41-arquitectura-vigente-el-cerebro-en-tasas)). El núcleo en spikes, con PV y SST, se usó en las etapas 1 a 3 y en el banco de conjunciones | `bioelastic/mundo/cerebro.py`, `bioelastic/dendritas/`, `nucleo/` |
| Columna repetida e inhibición VIP | objetivo, no implementado | — |
| Tálamo, hipocampo como índice, ganglios basales, cerebelo | objetivo, no implementado | — |
| Proyección ortogonal hebbiana con necesidad (consolidación de la etapa 5) | candidata de bancos, fuera del default: gana en los bancos; en W4 el default no olvida y W5 no se pudo validar | `bioelastic/dendritas/proyeccion.py`, `CerebroTasas(proyeccion=tau)`, [6.9](#69-proyección-con-necesidad-y-mundo-con-recurrencia-etapa-5-tercera-prueba) |
| Sueño con presión por región | piezas como funciones independientes, sin red que las use; la etapa 5 está en curso | `bioelastic/sueno.py`, [6.3](#63-sueño) |

### 4.3 Núcleo en spikes: motor Rust y corte de comparabilidad

El núcleo de la red de dos compartimentos en spikes (`nucleo/`, envuelto por
`bioelastic/dendritas/net.py`) sigue en el repositorio. Se usó en las etapas 1 a 3 y en el banco de
conjunciones; la ronda 3 del banco eligió el sustrato en tasas para la etapa 4
([6.2.4](#624-banco-de-conjunciones-la-causa-y-el-sustrato)).

**Desde el corte a Rust del núcleo de dendritas (`agent/corte-rust`), los resultados de dendritas
no son bit a bit comparables con los anteriores.** Cambiaron tres cosas a la vez, en un solo corte:

| | Antes | Desde el corte |
|---|---|---|
| Motor | C | Rust (`nucleo/`), misma API C y mismo struct |
| Punto flotante | `-ffast-math` | IEEE estricto, sin contracción a FMA |
| Azar | xorshift secuencial | Philox4x32-10 por contador |

Motivos:

- **Reproducibilidad.** Con `-ffast-math` gcc reordena las operaciones a su criterio, y ningún
  otro compilador ni otra combinación de banderas da lo mismo. El test lo confirma: el comparador
  encuentra diferencias entre el C fast-math y el C estricto.
- **GPU.** Con el contador, cada número depende solo de la semilla, la presentación, el paso, la
  capa y la neurona, y no del orden de las llamadas. Así una GPU puede dar exactamente lo mismo que
  la CPU. Philox es el generador de cuRAND y de JAX.

Verificación:

- El C quedó congelado como referencia de test en `nucleo/ref/` (main 25e1c64, `_core.c`
  9e5d4bd). Hay dos versiones: la original con xorshift y la derivada con Philox.
- En cada llamada, el Rust y el C dan lo mismo bit a bit, con los dos azares: 86 tests y un
  control negativo en el corte; hoy `nucleo/` reúne 102 tests. Se corre con
  `python nucleo/sync.py`.
- Lo único inseguro del cálculo es la columna de plasticidad: entró porque ganó 19 % de CPU,
  según la regla fijada antes de medir (`results/rust_nucleo/regla_unsafe.json`).
- Control de la tarea con el motor nuevo: XOR con 3 capas, meseta K 16, ganancia normalizada y
  T 400. Antes del corte resolvía 3 de 5 semillas, con media 84.4 %; con Rust y Philox resuelve
  4 de 5, con media 94.9 %, dentro del criterio fijado de 2 a 4
  (`results/corte_rust/xor_t400_resumen.json`).

Costo: con el mismo azar, el Rust y el C están a la par. Philox cuesta más que el xorshift: entre
−1 y +33 % de tiempo contra el C fast-math, y el peor caso es el ruido por neurona.

Compilación: `bioelastic/dendritas/net.py` compila `nucleo/` con cargo. Si no hay cargo ni la
biblioteca, falla con un mensaje claro.

Cambio en los tests: `test_plasticity_sign` pasó a ser estadístico, sobre 40 semillas. Hubo un
desvío del criterio fijado; está en el registro de resultados negativos y en
`results/corte_rust/criterios.json`.

### 4.4 Clasificación de los mecanismos de la red de dos compartimentos en spikes

Clasificación de cada mecanismo encendido por defecto en el núcleo en spikes, `bioelastic/dendritas`
(`Params` de `net.py`), con el mismo criterio que la auditoría de la línea de base. Lo que el
cerebro en tasas conserva de esta tabla está en [4.1](#41-arquitectura-vigente-el-cerebro-en-tasas).

- **B, biológico con evidencia:** existe en el cerebro y opera de forma parecida.
- **A, análogo funcional:** resuelve el mismo problema que el cerebro con otro mecanismo o con una
  simplificación fuerte.
- **I, ingeniería:** no tiene correlato biológico.
- **S, abstracción de la simulación:** necesaria para correr en una computadora; no es una
  afirmación sobre el cerebro.

| Mecanismo | Clase | Evidencia o comentario |
|---|---|---|
| Soma de integración y disparo con fuga (`tau_m`), período refractario | B | Modelo estándar de neurona puntual; simplifica la biofísica de canales |
| Compartimento apical separado del basal (`tau_a`, punto fijo `c`) | B | Piramidal de L5 con dos zonas de integración ([Larkum 2013](https://www.projekte.hu-berlin.de/en/larkum/research/larkum_tins_2013)) |
| Ráfaga por coincidencia de evento somático y apical despolarizado | B | Disparo por acoplamiento BAC ([Larkum 2013](https://www.projekte.hu-berlin.de/en/larkum/research/larkum_tins_2013)) |
| Plasticidad decidida por la ráfaga: ráfaga con traza presináptica da LTP y spike aislado da LTD | B | [Payeur et al. 2021](https://www.biorxiv.org/content/10.1101/2020.03.30.015511.full.pdf); la regla exacta es un modelo |
| Traza de elegibilidad presináptica (`tau_pre`) | B | Reglas de tres factores ([Gerstner et al. 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6079224)) |
| Adaptación del umbral por spike (`thr_inc`, `tau_thr`) | B | Adaptación de frecuencia de disparo ([Benda y Herz 2003](https://doi.org/10.1162/089976603322385063)); además funciona como costo por spike |
| Plasticidad de corto plazo: depresión hacia adelante, facilitación hacia atrás (`stp`) | A | La STP depende del tipo de sinapsis ([Tsodyks y Markram 1997](https://doi.org/10.1073/pnas.94.2.719)); el demultiplexado está implementado en su límite ideal |
| Interneuronas SST que cancelan la parte predecible del feedback | A | Propuesta de [Sacramento et al. 2018](https://proceedings.neurips.cc/paper/2018/hash/1dc3a89d0d440ba31729b0ba74b93a33-Abstract.html); modelo, no hecho establecido |
| SST tónica que lleva la fracción media de ráfagas a `pb` | A | Regulación de la probabilidad de ráfaga ([Payeur et al. 2021](https://www.biorxiv.org/content/10.1101/2020.03.30.015511.full.pdf)) |
| SST local que reduce la ganancia apical según la tasa propia (`e_max`) | A | Cumple el papel de la derivada f' de la regla; es un sustituto local, sin evidencia directa de que la SST lo haga |
| Inhibición PV con plasticidad inhibitoria (`eta_pv`, `rho`) | B | Plasticidad inhibitoria que balancea excitación e inhibición ([Vogels et al. 2011](https://doi.org/10.1126/science.1211095)) |
| Plasticidad intrínseca hacia una tasa objetivo (`eta_ip`) | B | Regulación homeostática de la excitabilidad ([Desai, Rutherford y Turrigiano 1999](https://doi.org/10.1038/9165)) |
| Compensación homeostática 10 veces más rápida que la plasticidad | A, hipótesis | La predicen [Zenke y Gerstner 2017](https://doi.org/10.1098/rstb.2016.0259), pero la homeostasis medida en la corteza actúa en horas o días ([Turrigiano 2008](https://doi.org/10.1016/j.cell.2008.10.008)). Es una hipótesis, no un hecho |
| Meseta graduada de hasta 3 spikes extra (`graded`) | A | Inspirada en las mesetas de calcio graduadas ([Bittner et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC7289271)); en la red son niveles enteros fijos |
| Normalización del apical por su propio desvío (`gnorm`) | A | Parecida a la normalización divisiva ([Carandini y Heeger 2012](https://doi.org/10.1038/nrn3136)), aplicada a una señal de enseñanza |
| Retroalimentación directa: el apical de cada capa oculta recibe las ráfagas de la salida (`direct`) | A | Las áreas altas y el tálamo de orden superior (pulvinar) proyectan a la capa 1 de muchas áreas a la vez (Shipp 2003; Sherman y Guillery 2011); en la red, una proyección fija al azar, como la alineación directa de [Nøkland 2016](https://arxiv.org/abs/1609.01596). Por defecto desde H-a (etapa 3) |
| Pesos de feedback fijos al azar hacia el apical (`Y`, `y0`) | A | Alineamiento por feedback ([Lillicrap et al. 2016](https://doi.org/10.1038/ncomms13276)); no hay simetría de pesos. La existencia de esa vía como tal no está demostrada |
| Enseñanza en el apical de salida con tasas objetivo por clase (`g`, `r_hi`, `r_lo`) y empuje somático (`g_soma`) | I | Etiqueta supervisada en la salida. El empuje somático sigue a [Urbanczik y Senn 2014](https://doi.org/10.1016/j.neuron.2013.11.030), pero la fuente de la etiqueta no tiene correlato. Es la parte más alejada de la biología |
| Conectividad local sin pesos compartidos (`conn`) | B | Campos receptivos locales; la corteza no comparte pesos ([Pogodin et al. 2021](https://arxiv.org/abs/2106.13031v2)) |
| Codificador de Poisson por tasa desde los píxeles (`rate_in`) | A | Código de tasa; la retina usa además latencia y otros códigos ([Gollisch y Meister 2008](https://resolver.caltech.edu/CaltechAUTHORS:20170405-064514516)) |
| Presentación de imágenes estáticas, una por vez, con reinicio de estado | S | El cerebro recibe un flujo continuo y activo |
| Pasos de tiempo discretos de 1 ms, aritmética IEEE, azar Philox | S | Implementación |
| Sonda ridge para evaluar las capas | S | Instrumento de medición, no forma parte de la red |

**Recuento:** de los 23 mecanismos, 9 son B, 10 son A (uno de ellos marcado como hipótesis), 1
es I y 3 son S. En la línea de base, 4 de 37 eran biológicos. El único mecanismo de clase I, la
enseñanza por etiquetas en la salida, no está en el cerebro en tasas: su enseñanza es el próximo
símbolo, y su tercer factor es la compuerta de necesidad. Las ausencias respecto de la
[arquitectura objetivo](#42-arquitectura-objetivo) son el tálamo, el hipocampo, los ganglios
basales y el cerebelo; según el [plan por etapas](#25-plan-de-investigación-por-etapas), el
hipocampo corresponde a la etapa 5 y el resto a la 6.

### 4.5 Línea de base: Cortex y Thinker

La línea de base es la primera generación del repositorio. Queda como vara de comparación: no se
desarrolla más, sus resultados están en [6.5](#65-línea-de-base-percepción-y-razonamiento) y
[6.6](#66-poda-por-ablación) y su comparación con referencias publicadas en
[9.2](#92-línea-de-base-batería-de-comparación). Dentro de la línea de base, una pieza nueva
reemplazaba a una vieja solo cuando le ganaba en la batería de estabilidad.

```mermaid
flowchart LR
    X["Dato crudo<br/>imagen · audio · texto · sensores"] --> E["Encoder<br/>un spike por aferente<br/>(más fuerte = más temprano)"]
    E --> A1["Área sensorial 1<br/>L4: diccionario elástico<br/>L2/3: k-WTA + pooling<br/>readout local de error"]
    A1 --> A2["Área sensorial 2 … n"]
    E --> M["Memoria asociativa<br/>neuronas TTFS de fan-in acotado<br/>neurogénesis · poda · consolidación<br/>huella episódica"]
    A1 --> P["Proyección directa (L5)<br/>regla de 3 factores"]
    A2 --> P
    M --> AR(("Árbitro"))
    P --> AR
    A1 --> AR
    AR --> T["Thinker<br/>espacio de trabajo · memoria rápida<br/>registros · actor-crítico TD(λ)"]
    T --> O(("Respuesta"))
    M -. "repaso dirigido<br/>a la confusión" .-> P
    O -. "error o recompensa" .-> T
    T -. "crédito simbólico<br/>(qué símbolo explicaría el error)" .-> AR
```

Red de spikes **bio-elástica**: crea y elimina neuronas según lo que recibe, nunca deja de aprender
y el mismo núcleo procesa imagen, voz, texto o sensores; solo cambia el encoder. Sobre la
percepción corre el **Thinker**, un lazo de razonamiento sobre símbolos con memoria rápida,
registros y aprendizaje por refuerzo. Implementación en NumPy, con SciPy para el encoder de imagen.

**Correspondencia entre cerebro y código.** La columna «Estado» está corregida con respecto a la
versión anterior de esta tabla, que daba como opciones apagadas mecanismos que hoy están
encendidos o borrados.

| Cerebro | En el código | Estado |
|---|---|---|
| Retina, cóclea, tálamo | `encoders.py`: código de latencia | hecho |
| Corteza sensorial, lámina 4 | `FeatureArea`: diccionario elástico de rasgos locales | hecho |
| Láminas 2/3: inhibición lateral, salida al área siguiente | k-WTA + pooling en `FeatureArea` | hecho |
| Error local por área | readout de 3 factores por área, estilo Nøkland | hecho |
| Lámina 5: salida hacia la decisión | `Cortex.proj` | hecho |
| Hipocampo: memoria rápida, y repaso | `BioElasticNet` + huella episódica + repaso dirigido | hecho |
| Dopamina: error de predicción de recompensa | TD(λ) con trazas en el Thinker; tercer factor en la percepción | hecho |
| Corteza prefrontal: memoria de trabajo | registros del Thinker, aprendidos en retrospectiva | hecho |
| Ligadura rápida tipo cabeza de inducción | `FastMemory`, por eventos y conjuntiva | hecho |
| Láminas 6 y 1: predicción descendente | `predictive` de `FeatureArea`, `feedback` de `Cortex` | opción apagada; no hace que la profundidad sume |
| Cingulado anterior: detección del propio error; ACh/NE | `Cortex.signals()`, `metacog` en `metacog.py`, fiabilidad por símbolo `SymbolReliability` en `posterior.py` | `metacog`: opción medida; `SymbolReliability`: por defecto en la suma con imágenes |
| Reconsolidación, esquemas, causas latentes | almacén con cuota pareja por clase y `reassign` en `BioElasticNet`; el resto, opciones de `Cortex`, `BioElasticNet` y `Readout` | almacén y `reassign` por defecto; el resto, opción medida |
| Consolidación en sueño | `bioelastic/sueno.py`: funciones; ya no están en `Cortex` | borrado de la red el 2026-12-11, ver [6.3](#63-sueño) |
| Aprender a aprender: prefrontal como meta-RL | `prev_io` del Thinker, `MetaThinker` | `prev_io` por defecto con franja por consigna; Harlow con símbolos da 0.0 en la red única, ver [6.5.4](#654-aprender-a-aprender) |
| Mapa cognitivo recorrible en ambos sentidos | `back` del Thinker | por defecto con franja por consigna; ya no daña la transitiva |
| Prefrontal: conjuntos de tareas y causa latente de cada regla | `task_sets` del Thinker, `tasksets.py` | **borrado** por la regla de red única: con todo encendido fallaba |
| Estructura del mapa separada de lo sensorial: entorrinal | `cogmap` del Thinker, `cogmap.py` | por defecto con franja por consigna; ninguna prueba rápida lo usa |
| Dopamina, serotonina, acetilcolina y noradrenalina como meta-parámetros | `modulators` del Thinker, `modulators.py` | **borrado** por la regla de red única |
| Cerebelo: 69 de los 86 mil millones de neuronas | — | no modelado |

**Mecanismos encendidos en la red por defecto** desde a182324, con su efecto medido:

- **`center=0.001`:** lecturas centradas, con la media estimada en línea. Corrige la fuga entre
  dígitos de la lectura lineal sobre un código de V1 todo positivo.
- **`ace`:** competencia entre las clases presentes, con ventana 200. Baja el olvido en Split-MNIST,
  Split-Fashion, CD y chainF.
- **`serial` con imitación de la trayectoria entera:** se activa por episodio, sobre oraciones
  leídas. En mini-SCAN, no vistos 0.998 ± 0.002 contra 0.848 paso a paso.
- **Juicio y COPIAR:** crédito del juicio por contenido, y el actor por TD fuera de lo serial.
- **`nonneg` en V2:** proyecta el diccionario a pesos ≥ 0. Saca a V2 de cero en CIFAR-10, con sonda
  0.5735 contra 0.0005 y V1 en 0.6205.
- **Thinker:** `max_steps=10` y `budget=128`. La batería del Thinker da idéntico semilla por semilla.
- **Crédito del conocimiento:** EMITIR justo después de HABLAR se acredita como DECIR. En la semilla
  3, en orden inverso, C0 pasa de 0.61 a 1.00 y C4 de 0.06 a 1.00.
- **Demostraciones del episodio:** `recordar@r` toma de la memoria episódica el significado de una
  palabra nueva, y pesos rápidos del control imitan las demostraciones y se borran al cerrar el
  episodio. Resultados en [6.5.2](#652-razonamiento-sobre-símbolos).
- **Repaso también al observar** (`Cortex.observe`): lo nombrado se recodifica con el V1 actual.
- **El almacén no escribe pseudoetiquetas duras** (`store_inferred=False`).
- **Thinker como orquesta:** `prev_io`, `back`, `cogmap` y el juicio quedan encendidos, cada uno con
  una compuerta por consigna que nace cerrada. Se basa en Miller y Cohen 2001, PBWM de O'Reilly y
  Frank 2006 y CompoNet de 2024. Cada compuerta se abre solo cuando el mecanismo explica errores
  que la consigna no explica sin él; con todas cerradas, la red es idéntica a la red sin
  mecanismos. Incluye el mantenimiento por dependencias, como en Doyle 1979: cada afirmación guarda
  las consultas que la sostienen y se retira si alguna cambia.
- **Almacén con cuota pareja por clase y reconsolidación por causa común:** `encoding="balanced"`
  más `reassign`, según CBRS de Chrysakis y Moens 2020 y Gershman et al. 2017.
- **Una sola configuración del Thinker**, la de `Thinker()`, con memoria, habla interna y juicio
  por defecto; ver [6.5.11](#6511-estabilización-de-la-línea-de-base).
- **`SymbolReliability`**, fiabilidad por símbolo en la suma con imágenes, y **`Cortex._calibrate`**,
  votos pesados por fiabilidad.

**Auditoría de la línea de base (main 58ddf63).** La pregunta fue si el diagrama en bloques de la
red corresponde, en esencia, al cerebro humano. No corresponde.

- **Origen de los mecanismos.** De los 37 mecanismos encendidos por defecto:
  - 4 son biológicos con respaldo, y ninguno sin reservas;
  - 10 son análogos funcionales: resuelven el problema del cerebro con otro método;
  - 16 son algoritmos de ingeniería sin correlato: mantenimiento de dependencias (Doyle 1979),
    Dawid-Skene, árbitro, búsqueda en heap, reglas de crédito simbólicas;
  - 7 se agregaron para pasar una prueba concreta.
- **Razonamiento.** Todo el que funciona sale de esos 23 mecanismos de ingeniería o de prueba.
- **Código.** El 74 % del núcleo es maquinaria especializada y el 26 % es sustrato genérico.
  Solo `thinker.py` supera a todo el sustrato junto. En el cerebro la proporción es la inversa.
- **«Red única».** No es un solo objeto: cada experimento une las piezas por su cuenta.
- **Falta lo esencial:** microcircuito repetido con recurrencia, tálamo, ganglios basales como
  compuerta, cerebelo, dendritas activas, tipos de inhibición y tiempo interno.
- **Inversión.** La red aprende creando neuronas, cuando la corteza adulta no crea neuronas: cambia
  sinapsis.

Conclusión: la línea de base es un programa con partes que aprenden, no un cerebro. Agregar una
caja por cada falla lleva a una colección de soluciones, no a un principio.

### 4.6 La vida entera en Rust

La vida de la red en tasas (cerebro, señales internas, sueño y mundos) corre también en Rust, en `nucleo/tasas/`. La referencia sigue siendo
Python: el núcleo da **los mismos números bit a bit**, y lo que no tiene da un error y no un número distinto. Metadato: 2026-12-27.

**Dónde se va el tiempo.** En Python, una vida cuesta de 0.5 a 1 ms de CPU por paso (perfil de 6 000 pasos en Pong, CartPole y W4). La red es chica
(2 624 sinapsis en CartPole) y casi todo ese tiempo es el costo fijo de unas 230 llamadas cortas a NumPy por paso, no la aritmética. En los bancos
externos (784 entradas, lotes de 10 a 64) es al revés: domina la aritmética de matrices.

**Diseño.**

- **Una vida es una estructura cerrada.** No comparte nada con otra, así que muchas corren a la vez, una por hilo.
- **Sin reservas de memoria en el cálculo.** Solo reserva lo que se guarda: episodios del juego y recuerdos del hipocampo. En MountainCar, menos de una reserva
  cada 20 pasos (test).
- **Pesos contiguos.** Los de todas las capas van en un arreglo por clase, y una tabla de desplazamientos (`Forma`) dice dónde empieza cada
  capa, para cualquier cantidad y tamaño de capas. Un lote de vidas en la placa es una dimensión más de esos arreglos.
- **Precisión.** Hoy cada cuenta usa la de la referencia: pesos en 32 bits; actor, crítico, trazas y modos en 64. Elegirla queda para la placa.

**Cómo se logra la igualdad.** El azar de NumPy está reescrito número por número. Los productos siguen el orden de sumas de los núcleos Haswell de OpenBLAS. exp,
tanh y arcotangente son los lazos del propio NumPy, llamados por puntero. El empate en el borde de las k mayores del giro dentado, que ocurre una vez cada
muchos miles de eventos, se le pregunta a NumPy.

**Fidelidad, por mundo.** «Guardadas» son vidas que ya había medido Python, rehechas enteras.

| Mundo o banco | Guardadas, iguales | Comparado paso a paso, con todos los pesos |
|---|---|---|
| Pong, también el que evoluciona (150 000 pasos) | 180 de 180; 90 con sueño | vidas cortas |
| CartPole (50 000) | 40 de 40 | 60 000 pasos |
| MountainCar (100 000) | 20 de 20 | vidas cortas |
| Acrobot (200 000) | 30 de 30 | 9 000 pasos |
| atrapar | sin comparar | 3 000 pasos |
| Vida de desafíos, con suficiencia y ramas | 294 de 294 | seis condiciones en guiones cortos |
| W4 | ver abajo | 16 vidas, 7 de 30 000 pasos |
| Transferencia entre juegos | — | 9 pruebas acortadas |
| Corteza profunda dentro del cerebro | — | 8 vidas, una de 30 000 pasos |
| Bancos de capas: árbol, habla y cifras | 147 de 147 | 19 condiciones por banco |
| Bancos con tiempo: relato y ventanas | — | 2 corridas enteras y 8 cortas |
| Capas de campo local y lotes | — | 2 corridas enteras de CIFAR y una acortada; 56 combinaciones cortas de red, regla y lote |
| Bancos externos | — | smnist_mir entero con sueño; los otros dos, acortados |

**Condiciones de uso.** La igualdad vale con `OPENBLAS_CORETYPE=Haswell` y `OPENBLAS_NUM_THREADS=1`, puestos antes de arrancar Python. Otro orden de sumas cambia los
últimos bits, y con ellos la vida. El núcleo compara sus productos con los de NumPy y SciPy la primera vez, en menos de un segundo, y si difieren da
`OrdenDistinto`. En los bancos externos no hace falta: ahí los productos los hace el OpenBLAS de ese mismo proceso.

**Vidas guardadas que Haswell no reproduce.** Ni la referencia en Python ni el núcleo repiten las de W4 de `results/` que se probaron (0 de 544 de la décima prueba) ni las 20 del default de
Breakout en `results/curiosidad`. Con `OPENBLAS_CORETYPE=SkylakeX`, Python sí repitió las que se probaron: una de W4 entera y 12 000 pasos de una de Breakout. Se midieron con otro orden de sumas. Las
conclusiones no cambian, porque cada comparación se hizo dentro de un mismo entorno; lo que no se puede es mezclar esas vidas, semilla por semilla, con vidas nuevas.

**Velocidad.** CPU por paso, una semilla, con la máquina ocupada por otras mediciones. Python, 6 000 pasos; Rust, la vida entera.

| Mundo | Python, µs | Rust, µs | Veces |
|---|---|---|---|
| Pong | 570 | 9.7 | 59 |
| CartPole | 718 | 6.5 | 110 |
| MountainCar | 748 | 13.3 | 56 |
| Acrobot | 822 | 12.3 | 67 |
| atrapar | 591 | 3.3 | 178 |

- **W4 y desafíos.** Una vida de W4 de 30 000 pasos, 0.30 s contra 29; una vida de desafíos (secuencia), 1.2 s contra 79.
- **Bancos de capas.** De 7 a 45 veces en tramos cortos, según la condición; 28 y 15 en las dos corridas enteras con tiempo.
- **Capas de campo local, por lotes de 10 imágenes.** De 1.7 a 2.8 veces, porque manda OpenBLAS; de a una muestra, de 3 a 11. Aprender las 45 000 imágenes de CIFAR
  pasa de 9.0 a 3.9 s con tres capas y de 5.2 a 2.6 s con una ancha.
- **Bancos externos.** Solo de 1.1 a 1.5 veces. OpenBLAS ya corre ahí cerca del máximo del procesador, y con sus núcleos de 512 bits cada producto gana a lo sumo 1.4 veces.
- **Dos vidas a la vez.** El CPU por vida no sube (diferencia máxima, 3 %). La ganancia en tiempo de reloj no se pudo medir: con los 2 procesadores ocupados por
  otros procesos, dos hilos y uno tardan lo mismo.

**Uso.** `BIOELASTIC_NUCLEO=1` activa el núcleo en `exp_desafios.py`, `exp_necesidad.py`, `exp_transferencia.py` y `exp_externo.py`; con una pieza que el núcleo no
tiene, los tres primeros avisan y siguen en Python. La primera vez compila con cargo.

```python
from bioelastic.mundo import nucleo
r = nucleo.vida("pong", semilla=7000, pasos=50_000)                       # lo que devuelve pong.jugar, más la cuenta del cerebro
R = nucleo.vidas([nucleo.pedido("carro", s, 50_000) for s in range(20)], hilos=2)
```

`exacto=False` usa las funciones propias del núcleo y no llama a NumPy. Es otra vida, equivalente en distribución (abajo, «Muchas vidas juntas»).

**Lo que no tiene.** En el cerebro: consolidación en la sinapsis, sueño acotado o con restitución, capa rala, proyección, grupos prospectivos, curiosidad, repaso
despierto, tercer factor, compuerta de la acción y modo de bajo consumo. En W4: memoria de largo plazo, parásitos, reproducción y lugares. En los bancos de capas, con campo local o por
lotes: velocidad por modo, capa de abajo, vueltas, control y estado que viene. No calcula el cambio sináptico por muestra del sueño, que es descriptivo.

**Muchas vidas juntas (el lote).** En `nucleo/lote/`, un motor en C++ hace avanzar a la vez muchas vidas que solo difieren en la semilla. La misma fuente compila para
CPU, donde 16 vidas van en los registros, y para una placa de NVIDIA, donde cada hilo es una vida y los datos de 64 van entretejidos. Las vidas nacen y se resumen en
Rust, con el código de siempre. Cubre los cinco juegos con el default 0.3.0 y con la candidata 0.4.0 (vuelta que aprende, exploración corregida y tasa 0.1), el sueño, los modos y
la corteza profunda.

*Fidelidad.* La placa se valida en eslabones:

| Eslabón | Comparación | Resultado |
|---|---|---|
| Python y núcleo exacto | bit a bit | igual (tabla de arriba) |
| Núcleo exacto y funciones propias (`exacto=False`) | en distribución | equivalente en 38 de 38 medidas |
| Funciones propias y lote | bit a bit | igual en todas las vidas probadas; las más largas, de 60 000 pasos y con 58 680 repasos |
| Lote y camino de la placa, un hilo por vida, corrido en CPU | bit a bit | igual en los mismos casos, más cortos |
| Lote en CPU y placa real | bit a bit | **sin medir**: falta la placa |

El código intermedio para la placa ya sale con clang: no llama a ninguna biblioteca, todas sus operaciones redondean según IEEE y cada multiplicación con suma fusionada
está escrita. Falta compilarlo con `nvcc`.

La 0.4.0 da lo mismo, bit a bit, en los cinco juegos: 16 vidas por juego de 15 000 a 50 000 pasos, con 52 120 repasos en CartPole, y vidas más cortas por el camino de la placa.

*Equivalencia en distribución.* Medida solo con el default 0.3.0; con la 0.4.0 falta. 192 vidas por brazo y por juego, con las mismas semillas; 50 000 pasos en Pong y CartPole y 30 000 en los demás; default. Nueve medidas: rendimiento
final, episodios, spikes, sinapsis, repasos, eventos, recuerdos, alarmas y energía. Criterio fijado antes: el IC 95 % de la diferencia media tiene que caber en ±0.25 desvíos entre
semillas.

| Brazo | Dentro del margen | La que más se aleja |
|---|---|---|
| Funciones propias, contra el exacto | 38 de 38 | 0.09 desvíos |
| Todo en 32 bits, contra el exacto | 38 de 38 | 0.17 (alarmas de CartPole, 12.9 contra 13.6; su IC no incluye el cero) |
| Giro dentado común a cada 16 vidas, contra el propio | 32 de 38 | 0.33 (aciertos de Pong, 0.965 contra 0.959) |

Siete de las 45 no varían entre semillas y no se cuentan. En MountainCar ninguna vida llega a la cima, así que ahí la prueba no dice nada del aprendizaje. El giro común no
mostró un daño claro, pero tampoco quedó demostrado que sea equivalente: es una opción apagada (`semilla_giro` en el sueño). Su intervalo sale de 12 giros distintos.

*Velocidad en CPU.* Un hilo, µs de CPU por paso, mínimo de 5 rondas turnadas con la máquina ocupada. Entre paréntesis, la mediana del cociente contra la vida suelta.

| Mundo | Suelta | Lote | Lote, giro común | Lote de 32 bits, giro común |
|---|---|---|---|---|
| Pong | 4.3 | 4.9 (0.88) | 4.6 (0.95) | 3.9 (1.05) |
| CartPole | 7.4 | 10.8 (0.67) | 7.1 (1.02) | 7.1 (1.02) |
| MountainCar | 10.5 | 18.0 (0.59) | 10.6 (1.00) | 9.1 (1.15) |
| Acrobot | 8.4 | 10.3 (0.82) | 6.9 (1.21) | 6.7 (1.29) |
| atrapar | 4.9 | 5.4 (0.91) | 4.8 (1.06) | 4.1 (1.21) |

**En este procesador el lote no conviene**: con el giro propio rinde menos que las vidas sueltas. El giro ocupa de 94 a 172 KB por vida, y 16 juntos, de 1.5 a 2.8 MB, contra 2 MB de caché. El lote es
para la placa. Aparte, el giro de las vidas sueltas pasó a registros de 512 bits: las vidas son las mismas y, contra la versión anterior turnándose, cuestan de 1.2 a 1.3 veces menos, salvo
en MountainCar, donde da igual. La tabla de velocidad contra Python es de antes de ese cambio.

*Lo que todavía no corre por lotes.* El lote lo rechaza con un error. El tamaño es una estimación, a partir de lo que ocupa cada pieza en Rust.

| Pieza | Qué falta | Tamaño estimado | Costo por vida en la placa |
|---|---|---|---|
| `soltar` | dos medias de lo ganado y lo perdido y un término en el actor | 30 líneas | casi nulo |
| Marco propio (`marco`) | la coordenada de cada línea y tres rasgos más en la lectura | 80 líneas | de 2 a 4 KB; la lectura crece en tres columnas |
| Retomar una vida empezada | meter en el lote un hipocampo con recuerdos; hoy solo entran recién nacidas | 120 líneas en Rust, nada en el motor | ninguno |
| Suficiencia y ramas | la prueba de los fallos, guardar y abrir ramas, los casos y la práctica | 800 líneas, casi todas de vida en vida | con 8 ramas de la acción, de 21 a 38 KB; en toda la red, de 112 a 198 |
| Vida de desafíos | el guion, el ojo común y que cada vida esté en un juego distinto, porque pasan de fase a destiempo. Los exámenes pueden seguir en Rust si una vida se puede sacar a mitad de camino | 400 líneas, y lo de retomar; con ramas, también lo suyo | los hilos de un grupo se separan mientras juegan juegos distintos |
| W4 | el mundo y el agente enteros: ínsula, Pavlov, reflejos, apuesta y crianza | 900 líneas | las vidas terminan en momentos distintos: hay que reponer las que mueren o desperdiciar su lugar |

Conviene ese orden. W4 es la más cara y la que más vidas pide en las mediciones. Los bancos de capas y los externos no son vidas: necesitan su propio motor.

**La placa, cuando esté.** `python experiments/medir_lote.py --motor placa` compila con `nvcc`, comprueba en cada juego que las vidas sean iguales a las de CPU, se detiene si no lo son y mide
pasos por segundo según la cantidad de vidas, en 64 y en 32 bits, con giro propio y común. `--cerebro` cambia la configuración. Con `--motor cpu` corre el mismo recorrido como ensayo.

- **Memoria.** De 0.8 a 1.9 MB por vida de 50 000 pasos, según el juego: en 32 GB entran más de 16 000 vidas.
- **Placa.** Una de NVIDIA con mucha memoria y ancho de banda. De referencia, la [RTX 5090](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5090.html): 32 GB y
  [1 792 GB/s](https://www.tomshardware.com/uk/tag/rtx-5090). Las placas de consumo son lentas en 64 bits; por eso importa que los 32 bits sean equivalentes.
- **Ganancia esperada: una cota, no una medición.** Un paso con aprendizaje mueve del orden de 150 KB, y dos tercios son el giro dentado. A 1 792 GB/s son unos 12 millones de pasos por
  segundo entre todas las vidas, contra 100 000 a 230 000 de un hilo de CPU: de 50 a 120 veces un hilo. Lo real será menor. Compartir el giro bajaría el tráfico a un tercio; antes hay que
  medirlo con más giros.

Tests en `tests/test_nucleo_tasas.py`, `tests/test_nucleo_lote.py`, `tests/test_nucleo_locales.py`, `tests/test_nucleo_capas.py` y `tests/test_nucleo_externo.py`. Licencias de lo que se reescribió, en `nucleo/tasas/LICENCIAS.md`. Breakout
se deja en Python: usa el paquete MinAtar, con licencia GPL, y reescribir sus reglas acá podía arrastrar esa licencia al núcleo.

## 5. Métodos

### 5.1 Batería de estabilidad

`experiments/exp_estabilidad.py` corre la red por defecto en todas las áreas, con 5 semillas y
siempre en validación. Tiene dos modos: `rapido`, de unos 91 minutos, que se corre antes de cada
fusión, y `completo`. Los criterios están en `experiments/estabilidad_criterios.json` y fijan tres
cosas por prueba: un piso que tiene que pasar cada semilla, un desvío máximo entre semillas y un
deterioro máximo. Los pisos miden colapso de semillas, no la distancia con la referencia humana.
El inventario de las 30 pruebas está en `experiments/estabilidad_inventario.json`. Los criterios
se aprobaron el 2026-12-08 sobre la línea de base e4d47b2, en modo rápido y con 5 semillas.

### 5.2 Regla de comparación

`exp_estabilidad.py comparar` compara dos commits prueba por prueba, y `poda.py` usa la misma
regla. Para cada métrica, A es la línea de base y B la variante. La regla es simétrica desde el
2026-12-12 y se fijó en este documento antes de aplicarla. Una prueba empeora si se cumple (a), (b)
o (c):

- **(a) Diferencia de medias.** La caída media pareada por semilla, en el sentido de «peor»,
  supera k veces el desvío entre semillas de A, con un piso numérico para las pruebas
  deterministas, cuyo ruido es 0.
- **(b) Cruces de piso pareados por semilla.** Se cuentan, sobre las semillas medidas en A y en B,
  las que quedan bajo su piso de estabilidad (`experiments/estabilidad_criterios.json`) en cada
  una. Con b las semillas que pasan en A y cruzan en B, y c las que cruzan en A y pasan en B, hay
  empeoramiento solo si b > c y la prueba de McNemar exacta sobre los b + c pares discordantes da
  p < 0.05. La prueba es unilateral, porque la hipótesis tiene dirección: B cruza más que A. Su
  valor es p = P(X ≥ b), con X ~ Binomial(b + c, 1/2).
- **(c) Resuelve o no resuelve.** Lo mismo que (b) para las pruebas con un criterio binario de
  resolución por semilla: «cruza» es «no resuelve».

Consecuencias de la potencia de (b) y (c), calculadas antes de aplicar la regla:

- Con 5 semillas, la regla solo marca 5 cruces contra 0 (p = 0.031); 4 contra 0 da 0.0625.
- Con 20 semillas, marca, por ejemplo, 5 contra 0 (0.031) o 7 contra 1 (0.035), pero no 6 contra 1
  (0.0625).
- Un cruce aislado ya no basta: el colapso de una sola semilla tiene que verse en la media, por
  (a).

El ruido es el desvío de A y no el mayor de los dos desvíos: una semilla que colapsa en B inflaba
su propio ruido y escondía el colapso. Hasta ceb9208 se usaba el mayor de los dos.

**Regla anterior, hasta el 2026-12-11: asimétrica.** Empeoraba si alguna semilla que en A pasaba su
piso no lo pasaba en B, aunque otra semilla cruzara en A y no en B. Se agregó al medir
`juicio_falla`: la reversión de la semilla 0 pasaba de 1.3 a 7.3 errores, sobre el piso de 6. Con
20 semillas en `en_curso`, A y B tienen un cruce cada una, en semillas distintas, y la regla marcaba
empeoramiento. Es un defecto lógico: el resultado depende de qué semilla cruza y no de cuántas.

**Re-aplicación**, con el procedimiento fijado antes de aplicarla:

- Cada decisión de `results/poda/resumen.json` se vuelve a juzgar con la regla simétrica y los datos
  guardados, y también el re-veredicto de `en_curso` y el default de dendritas de la etapa 2.
- Se mantienen el atajo «sin uso» de `poda.py` (idéntico en las semillas 0 y 1) y el paso de 20
  semillas en las pruebas de menos de medio minuto por semilla.
- Dos excepciones: `eco`, que se verifica con todas las semillas, 20 en las pruebas cortas y 5 en
  el resto; y todo mecanismo cuya decisión pase a «se borra», al que, antes de borrarlo, se le miden
  todas las semillas de las pruebas «sin uso» o pendientes.
- Cada cambio se aplica al código, con tests verdes y goldens regenerados, y queda en el registro
  de resultados negativos con la causa «regla de piso asimétrica».
- Agregado el 2026-12-12, antes de medirla: si un mecanismo pasa a «se borra», también entra la
  prueba de su razón de ser cuando la batería no la tiene (paso 1 de `poda.py`). Para `back`, es la
  relación inversa que no se observó (`test_inverse_relation_is_inferred_only_with_the_bidirectional_map`):
  20 semillas, acierto con cadenas de 5 y de 9, con y sin el mecanismo, y la misma regla, con
  «resuelve» si el acierto es de al menos 0.95.
- Agregado el 2026-12-12, antes de medirlo: como main cambió la homeostasis por defecto (eta_ip
  1e-3, eta_pv 0.1) después de la medición de XOR, el default de la meseta se juzga también con
  XOR medido de nuevo con el código vigente: 10 semillas, meseta K 3 + gnorm contra sin meseta,
  la evaluación de 20 presentaciones y la de una, y la misma regla.

### 5.3 Repetición con 20 semillas en pruebas cortas

Antes de borrar un mecanismo por ablación, si la prueba cambia con el parche y cuesta menos de medio
minuto por semilla, la misma regla se repite con 20 semillas, de la 0 a la 19.

### 5.4 Preinscripción de criterios

- Todo criterio de éxito o de fracaso se fija y se commitea antes de medir: el JSON de criterios
  de cada experimento está en `experiments/` o en `results/<experimento>/`.
- Todo desvío del protocolo fijado se registra con su causa, en el JSON de criterios y en el
  registro de resultados negativos.
- No entra ningún mecanismo nuevo sin dos cosas fijadas antes de implementarlo: un criterio de
  abandono y un benchmark externo con cifra publicada o línea base local con los mismos datos.
- **Hardware o arquitectura.** Una capacidad solo se da por «limitada por el hardware» si su
  curva de escalado, exactitud contra neuronas y datos en 3 escalas o más, sigue subiendo. Si se
  aplana, el límite es de diseño y hay que corregirlo.

### 5.5 Semillas piloto, de selección y de medición

- En el mundo digital, los pilotos usan semillas desde la 100. Las fases 1 a 3 midieron con las
  semillas 0 a 4 (`results/mundo/criterios_fase3.json`).
- En la etapa 4, la calibración usa las semillas piloto 100 a 104. Necesidad 1 midió con las
  semillas 0 a 9; desde necesidad 2, la medición usa 33 semillas por potencia: 0 a 32 en
  necesidad 2 y 2t, y 33 a 65, nuevas, en necesidad 3.
- El banco de conjunciones calibra con las semillas 100 y 101 y mide con las semillas 0 a 9.
- En la línea de base, la configuración se elige en validación con unas semillas y se mide una sola
  vez en test con otras: por ejemplo, Split por clases en test con las semillas 3 a 5, la
  validación de votos calibrados con las semillas 10 a 14, y en L3 la elección con s4 y s1 y la
  decisión con s0, s2 y s3.
- Validación separada del test, con 3 semillas como mínimo.

### 5.6 Reglas de trabajo

- La red es una sola y todo va encendido.
- Cada bloque termina en un cambio por defecto o en borrar el mecanismo.
- Antes de cada cambio, leer los originales.
- Fijar el criterio antes de medir.
- Un proceso pesado a la vez, porque la máquina tiene 2 CPU. Todo se corre con
  `OMP_NUM_THREADS=1`; las corridas largas se reanudan con `--skip-existing`.
- Compuerta de integración: con todo encendido, la red rinde al menos lo mismo que con cada
  mecanismo solo, y el arbitraje elige solo. Elegir mecanismos a mano según la tarea no vale. El
  mecanismo que no pasa la compuerta se saca.
- Las líneas se prueban por separado antes de integrarlas: núcleo de aprendizaje continuo,
  sistema cognitivo e integración entre percepción y razonamiento.

### 5.7 Criterios de abandono de la línea de base

- C: si con ancho creciente por nivel y aprendizaje de invariancia por continuidad temporal la
  sonda del nivel 2 no supera a la del 1, la pila de áreas hacia adelante es el diseño
  equivocado y se reemplaza.
- F: si a escala reducida no supera a un modelo de n-gramas con los mismos datos, el mecanismo
  de secuencias es el equivocado.
- G: si al pasar la memoria de trabajo a neuronas se pierde el razonamiento ya logrado, el
  Thinker es un programa con control aprendido y no una red.

### 5.8 Registro de decisiones

Cada fila es una decisión de protocolo o de diseño de una prueba: qué se decidió, con qué evidencia y
por qué regla. Las filas van de la más reciente a la más antigua. La fecha es un metadato.

| Fecha | Decisión | Evidencia | Regla |
|---|---|---|---|
| 2026-12-27 | Soltar usa la señal que no depende del símbolo, y el marco queda en la forma con ejes. Las dos van a la red entera | Sobre la 0.4.0, soltar resuelve el espejo y su costo es 1.8 % del nivel de Pong. Los ejes ganan a la forma anterior en la suma, aunque son más lentos en atrapar ([6.39](#639-usar-lo-aprendido-en-otro-problema-de-dónde-sale-lo-común)) | Regla 13 de [2.5](#25-plan-de-investigación-por-etapas): decide el balance |
| 2026-12-27 | **La vuelta que aprende y la exploración corregida pasan al default (versión 0.4.0), con la tasa 0.1 para todos los mundos.** Lo que se mida desde ahora se compara con esta | W4 +1 338 [+1 001, +1 675] pasos, 1 000 pares; gana en Pong, CartPole, Acrobot, MountainCar y los desafíos; en Atrapar aprende antes y empata al final; en el MNIST dividido gana con la tasa del banco y empata con la única. Gasta 10 % más en MountainCar. Los permutados y Breakout, en curso ([6.37](#637-capas-que-pagan-la-vuelta-del-error-que-aprende)) | Reglas 9 y 13 de [2.5](#25-plan-de-investigación-por-etapas); criterios preinscritos |
| 2026-12-27 | Soltar el hábito es candidata a la versión que junta las piezas; leer lo que anticipa no entra. El default no cambia | Soltar gana en el espejo y en atrapar y no daña los mundos medidos; leer lo que anticipa daña CartPole ([6.39](#639-usar-lo-aprendido-en-otro-problema-de-dónde-sale-lo-común)) | Regla 9 de [2.5](#25-plan-de-investigación-por-etapas), preinscrita antes de medir |
| 2026-12-27 | Auditoría del default: una pieza sobra solo si se demuestra que sin ella no se pierde el 10 % en lo que aprende, en la rapidez ni en el gasto; con duda, queda. Las que sobren se sacan juntas en una prueba final | 15 de 27 funciones y partes nunca se probaron sacándolas ([6.38](#638-qué-es-necesario-auditoría-del-default)) | Regla 11 de [2.5](#25-plan-de-investigación-por-etapas), preinscrita antes de medir |
| 2026-12-26 | **El sueño de episodios pasa al default (versión 0.3.0).** Lo medido o en curso contra el default anterior no se mezcla con lo que se mida contra este | Gana en los tres bancos, cumple en W4 con 272 semillas y no daña Pong con 90 pares. CartPole, 20 pares, y MountainCar, 10, sin daño demostrado en el retorno ([6.26](#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)) | Regla 9 de [2.5](#25-plan-de-investigación-por-etapas): ganar en un mundo alcanza si no daña los otros |
| 2026-12-26 | El sueño de episodios entra en la versión nueva de la red. El default no cambia hasta comparar la versión entera | En 90 vidas nuevas del Pong que evoluciona, −0.12 niveles, IC [−0.61, 0.36]: queda excluida una pérdida del 10 % ([6.26](#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)) | Regla 9 de [2.5](#25-plan-de-investigación-por-etapas), preinscrita antes de medir |
| 2026-12-26 | Modos y tasa por separado: el default no cambia, y la medición se corta con W4, MountainCar y 47 semillas de Breakout | En W4 el default vive más y anticipa mejor que las otras tres combinaciones; CartPole, Pong y los bancos no podían cambiar la decisión ([6.34](#634-velocidad-por-modo-y-tasa-por-separado-qué-quitó-cada-cambio)) | Regla 8 y regla 9 de [2.5](#25-plan-de-investigación-por-etapas) |
| 2026-12-26 | Las piezas descartadas se releen con la regla 9: nueve vuelven a la cola o siguen en ella, y las que ayuden se prueban juntas en una versión nueva | [8.6](#86-revisión-de-lo-descartado) | Regla 9 de 2.5 |
| 2026-12-26 | Elegir entre la red que aprende y su promedio: no se construye, y se cierra la línea del filtro del actor, sin otra variante | Por errores harían falta 81 000 y 32 000 pasos, y un nivel dura 3 579; ninguna de cuatro señales propias decide en menos de 300 000 con el signo correcto; sin ganancia a la vista en Breakout ni en CartPole ([6.32](#632-elegir-entre-la-red-que-aprende-y-su-promedio-diagnóstico-previo-y-cierre-de-la-línea)) | Compuerta preinscrita; dos mundos o más (regla 8 de [2.5](#25-plan-de-investigación-por-etapas)) |
| 2026-12-26 | Dos vías con el vínculo sujeto a la necesidad: no se lleva al cerebro ni se mide. La función sigue abierta, con otra forma propuesta | Cumple 1 de 4 condiciones: pierde 0.85 niveles cuando el mundo evoluciona, suma 46 errores tras un salto y empata con el vínculo al azar ([6.31](#631-actor-de-dos-vías-con-el-vínculo-sujeto-a-la-necesidad-diagnóstico-previo)) | Compuerta preinscrita; sin reajustar la señal con las semillas que la juzgaron |
| 2026-12-26 | Modo de bajo consumo: no pasa al default y queda como candidata con tests (`CerebroTasas(bajo_consumo=...)`). Sin confirmación y sin W4. Las 20 semillas no se amplían | Ningún juego empeora y el gasto baja 18 a 33 %; el nivel en Pong puede haber bajado hasta 1.35, más que el margen de 0.995; empata con el default de 25 unidades, que gasta casi lo mismo ([6.30](#630-modo-de-bajo-consumo-la-deuda-baja-la-actividad-de-las-ocultas)) | Decisión preinscrita: ningún mundo no concluyente y ganarle a los dos controles; control de capacidad (Lo que sigue 14) |
| 2026-12-26 | Bajar la deuda deja de ser una vía para que la red rinda más. Una pieza que solo ahorra se juzga por energía, con el rendimiento no inferior | Sin pagar spikes ni sinapsis, el default no juega mejor en ningún mundo y pierde 3.4 niveles en Pong y 16 pasos en CartPole ([6.30](#630-modo-de-bajo-consumo-la-deuda-baja-la-actividad-de-las-ocultas)) | Principio de prioridad ([2.5](#25-plan-de-investigación-por-etapas)) |
| 2026-12-26 | Silencio de la vida: no entra al default en esta forma; queda apagada. La medición se detiene con W4 dañado y sigue la forma corregida | Gana en MountainCar y Acrobot; en W4, −2 922 pasos, IC 97.5 % [−4 641, −1 203] ([6.35](#635-el-silencio-de-la-vida-explorar-solo-cuando-nada-de-lo-que-pasa-enseña)) | Regla 9: daño demostrado del 10 % o más |
| 2026-12-27 | Silencio de la vida con la cuenta de sustento: entra a la versión que junta las piezas que ayudan. El default no cambia hasta medir esa versión entera | Gana en MountainCar y Acrobot; en W4, +443 pasos, IC 97.5 % [−905, 1 790]; ningún daño demostrado en siete mundos. Breakout sigue en duda ([6.35](#635-el-silencio-de-la-vida-explorar-solo-cuando-nada-de-lo-que-pasa-enseña)) | Regla 9: gana donde se puede medir, no daña y cumple la regla 8 |
| 2026-12-26 | W4 juzga el daño de una pieza que explora y no su valor | Los controles programados no ganan nada explorando ([6.35](#635-el-silencio-de-la-vida-explorar-solo-cuando-nada-de-lo-que-pasa-enseña)) | Regla 6: validez del mundo |
| 2026-12-26 | Explorar en la elección: no se mide y queda como candidata con tests (`CerebroTasas(explorar=w)`) | Ningún w pasa la compuerta: con 100, la tasa final de Pong cae −0.036, IC [−0.059, −0.013], y el criterio llega 11 883 pasos después ([6.33](#633-explorar-en-la-elección-y-no-en-el-aprendizaje)) | Compuerta de no daño con 150 vidas y conteo de vidas trabadas, preinscrita |
| 2026-12-26 | Explorar en la elección: la elegibilidad del actor usa la probabilidad con que se eligió el acto, con el sesgo | Con la propia, la exploración se escribe en el actor: 10 de 60 vidas trabadas contra 2 ([6.33](#633-explorar-en-la-elección-y-no-en-el-aprendizaje)) | Argumento y diagnóstico barato, antes de construir |
| 2026-12-26 | Compuertas de no daño en Pong: 150 vidas y las trabadas como medida propia | Las vidas son bimodales y el default traba el 3.6 %: con 20, dos vidas deciden ([6.33](#633-explorar-en-la-elección-y-no-en-el-aprendizaje)) | Potencia de 0.84 para un 12 % |
| 2026-12-26 | Curiosidad por progreso: no se construye. Se pasa al valor de lo desconocido, otro mecanismo | La red congelada, que no aprende, da la misma señal que la viva; y en la entrada completa lo que parecía progreso es un conteo de visitas ([6.29](#629-curiosidad-por-progreso-al-aprender-y-el-valor-de-lo-desconocido)) | Diagnóstico barato antes de construir |
| 2026-12-26 | Valor de lo desconocido: no se mide y queda como candidata con tests (`CerebroTasas(desconocido=w)`) | Ningún w pasa la compuerta. Con 10 falla solo la tasa final de Pong (−0.070, IC [−0.143, 0.002]); con 30 y 100, más medidas ([6.29](#629-curiosidad-por-progreso-al-aprender-y-el-valor-de-lo-desconocido)) | Compuerta de no daño en Pong, CartPole y W4, preinscrita antes de calibrar |
| 2026-12-26 | Circuito lateral de la velocidad por modo: la norma de cada fila se acota en 1.5. Entra al default como arreglo, no como pieza | La regla sin cota diverge ante un salto de potencia. En el default la cota no actúa: 18 vidas enteras idénticas bit a bit con y sin ella ([6.27](#627-consolidación-en-la-sinapsis-variables-lentas-en-el-actor-el-crítico-y-toda-la-red)) | Un arreglo no puede cambiar al default donde el defecto no aparece |
| 2026-12-25 | Curiosidad y predicción larga: no pasan al default y quedan como candidatas con tests (`CerebroTasas(curiosidad=9.0)`, `CerebroTasas(prospectiva=(0.8, 0.95))`). Las dos funciones siguen abiertas, con otra forma propuesta para cada una | La curiosidad corrige la exploración en MountainCar (12 de 20 vidas cumplen el criterio, contra 0) y empeora Pong, CartPole y W4; la predicción larga no gana en ningún mundo y gasta más ([6.28](#628-curiosidad-y-memoria-temporal-la-novedad-como-premio-y-la-predicción-larga)) | Mejorar dos o más mundos, no empeorar ninguno y regla 8 (preinscripción, enmienda 4) |
| 2026-12-25 | Curiosidad: se mide con peso 9, y no con el 27 que ganó la calibración | Con 27, las vidas piloto de W4 duran el 78 % de las del default; con 9, el 91 % ([6.28](#628-curiosidad-y-memoria-temporal-la-novedad-como-premio-y-la-predicción-larga)) | Chequeo de W4 preinscrito: anticipación y al menos el 90 % de la vida |
| 2026-12-25 | Curiosidad y predicción larga: la decisión sale de una batería propia, con la lógica del examen único, y no de sus 5 semillas | 6.24 y 6.25 mostraron que 5 semillas no detectan daños; fijado antes de medir ([6.28](#628-curiosidad-y-memoria-temporal-la-novedad-como-premio-y-la-predicción-larga)) | Preinscripción, enmienda 4 ([5.4](#54-preinscripción-de-criterios)) |
| 2026-12-25 | Consolidación en la sinapsis: no se mide, ni en el actor y el crítico ni en toda la red, y queda como candidata con tests (`CerebroTasas(consolidacion=...)`). La función sigue abierta, con otra forma propuesta | Ninguna de las 8 configuraciones supera al default en las semillas piloto (puntajes de −0.38 a −5.01), y el daño crece con el largo de la cadena ([6.27](#627-consolidación-en-la-sinapsis-variables-lentas-en-el-actor-el-crítico-y-toda-la-red)) | Compuerta preinscrita: sin una configuración que prometa, no se mide; regla 6 de [2.5](#25-plan-de-investigación-por-etapas) |
| 2026-12-25 | Las mediciones que siguen a un cambio de máquina corren el default pareado en la misma máquina, sin usar la caché del examen | Otro procesador redondea distinto: CartPole, semilla 7001, da 383.61 contra 388.84 en la caché | Comparación pareada ([5.2](#52-regla-de-comparación)) |
| 2026-12-25 | Sueño de episodios, por necesidad y seguro: no pasa al default y queda como candidato con tests (`CerebroTasas(sueno={"memoria": "episodica", "seguro": True, ...})`). La función sigue abierta, con otra forma propuesta | Gana en los tres bancos y cumple en W4, pero empeora el Pong que evoluciona: −1.85 niveles, IC [−3.48, −0.22], 20 semillas ([6.26](#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)) | La preinscripción pide un examen sin ningún mundo que empeore; regla 6 de [2.5](#25-plan-de-investigación-por-etapas) |
| 2026-12-25 | Sueño de episodios: Pong y Breakout del examen se amplían de 5 a 20 semillas, con la regla «daña, no daña o no concluyente» y un margen de un desvío del default, fijados antes de correr. No se vuelve a ampliar | Con 5 semillas las cuatro medidas empataban con medias más bajas: empatar con ese intervalo no muestra que la pieza no dañe ([6.26](#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)) | Preinscripción, enmienda 2 ([5.4](#54-preinscripción-de-criterios)) |
| 2026-12-25 | Velocidad de aprendizaje: el repaso despierto y el tercer factor en las ocultas no pasan al default y quedan como candidatas con tests (`CerebroTasas(repaso=...)`, `CerebroTasas(tercer_factor=...)`). La función sigue abierta, con otra forma propuesta para cada una | H1 baja la tasa final en Pong 0.041 (100 semillas) y la vida en W4 3 385 pasos (136 semillas); H2 empata Pong y gasta más en Breakout sin mejorar ([6.25](#625-velocidad-de-aprendizaje-repaso-despierto-y-tercer-factor-en-las-ocultas)) | Criterios preinscritos; regla 8 de 2.5; regla 6 |
| 2026-12-25 | Repaso despierto: no se lee como «deuda de energía» de la regla 8, aunque en W4 anticipe más y muera por energía | El acierto baja en Pong, y la regla exige que no empeore en ningún mundo ([6.25](#625-velocidad-de-aprendizaje-repaso-despierto-y-tercer-factor-en-las-ocultas)) | Regla 8 de 2.5, causa de la pérdida de vida |
| 2026-12-24 | Repaso despierto: se mide κ 2 y largo 8, y no la configuración que ganó la calibración | Al cobrar los spikes laterales, como el sueño, la ganadora (κ 3, largo 8) pasó de 0.825 a 0.746, debajo del default. La regla de reemplazo se fijó antes de ver las siguientes ([6.25](#625-velocidad-de-aprendizaje-repaso-despierto-y-tercer-factor-en-las-ocultas)) | Preinscripción, enmienda 4 ([5.4](#54-preinscripción-de-criterios)) |
| 2026-12-24 | Regulación: la compuerta de la acción y la temperatura por la tendencia no pasan al default y quedan como candidatas con tests (`CerebroTasas(compuerta_accion=...)`, `Emocion(tendencia=...)`). La función sigue abierta, con otra forma propuesta para cada una | En la batería, A empata en los cinco mundos y B mejora solo MountainCar, y solo en energía; las dos cumplen la regla 8 en W4 ([6.24](#624-regulación-compuerta-de-la-acción-y-temperatura-por-la-tendencia)) | Dos mundos o más (5.9 y regla 8 de 2.5); regla 6 |
| 2026-12-22 | Regulación: la decisión aplica la lógica del examen único a una batería propia con más semillas, y el examen de 5 semillas se informa. Los bancos externos no se miden: no tienen actor-crítico ni temperatura | Con 5 semillas, «sin efecto» es «no detectado» ([8.2](#82-limitaciones)). Las adendas se registraron antes de ver mediciones de las piezas ([6.24](#624-regulación-compuerta-de-la-acción-y-temperatura-por-la-tendencia)) | Preinscripción (5.4) |
| 2026-12-22 | Batería de juegos: diagnósticos de la revisión externa (Breakout, el seguidor contra el interceptor; CartPole, si el RL colapsa), descriptivos y en semillas piloto, sin cambiar la medición | El interceptor no ve los ladrillos y pierde 125 pelotas por cada 10 000 pasos aun sin acciones pegajosas; el seguidor no pierde ninguna sin ellas. En CartPole el AC(λ) sigue subiendo a los 50 000 pasos y el DQN es inestable en 5 de 10 vidas, sin colapso ([6.21](#621-batería-de-juegos-breakout-mountaincar-y-cartpole)) | Separar evidencia de interpretación (regla 3 de 2.5) |
| 2026-12-22 | Examen único (`experiments/examen.py`, [5.9](#59-examen-único)): toda corrección futura se juzga en la batería completa contra el default vigente, con semillas registradas, y la que mejora un solo mundo se considera inducida y no entra | Una corrección que mejora un juego puede estar hecha a medida de ese juego. La batería mostró mundos que tiran en sentidos opuestos: en Breakout el default gana a sus versiones pasadas en energía; en MountainCar pierde contra ellas en aprendizaje ([6.21](#621-batería-de-juegos-breakout-mountaincar-y-cartpole)) | Red única (2.3); regla 8 de 2.5 |
| 2026-12-22 | Pong, prueba de maestría: el ideal es una racha de 1 000 llegadas seguidas sin errar en el juego fijo y el nivel 30 en el mundo que evoluciona, en vidas de hasta 2 millones de pasos, con semillas nuevas: 500 a 509 con la entrada de DishBrain y 510 a 514 con una variante diagnóstica de 32 sitios relativos y la altura de la paleta en 32 sitios | Antes de correr se midió qué alcanza con la información de la red, con controles que ven lo mismo: con 8 sitios, el seguidor codificado no erra en el nivel 0 y los controles codificados no pasan del nivel 11; con 32 + 32 sitios, un interceptor de dos cuadros llega al 27 a 30. La variante va aparte de la comparación con DishBrain, que conserva sus 8 sitios | El ideal tiene que poder alcanzarse con la entrada que recibe la red; preinscripción antes de medir ([6.19.1](#6191-prueba-de-maestría)) |
| 2026-12-22 | Batería de juegos: la prueba de maestría de Breakout usa vidas de hasta 3 millones de pasos en 10 semillas nuevas, de la 30 a la 39. El ideal se juzga contra un control programado que recibe la misma información de un paso que la red | Con acciones pegajosas ningún control llega a cero pérdidas: el que ve el estado exacto pierde 0.9 pelotas por cada 10 000 pasos. Sin memoria, la dirección de la pelota queda ambigua tras algunos rebotes, y el control de un paso pierde 5.0, contra 1.0 del que recuerda el paso anterior (semillas piloto 100 a 109) | El ideal tiene que poder alcanzarse con la entrada que recibe la red ([6.22](#622-breakout-prueba-de-maestría)) |
| 2026-12-22 | Batería de juegos: el moldeado de MountainCar (que acercarse a la meta también pague) queda como diagnóstico en las semillas piloto 100 a 104, sin RL, fuera de la medición. Usa como potencial la energía mecánica | La medición tiene que ser comparable con lo publicado, que usa el premio escaso. El moldeado es una pista externa, como un entrenador. Sirve para separar la exploración del control. Con la energía mecánica como potencial, se paga el balanceo de ida y vuelta y un ciclo no deja ganancia ([Ng, Harada y Russell 1999](https://mlanthology.org/icml/1999/ng1999icml-policy/)) | Preinscripción (5.4); la mejora interna que sigue, la exploración por necesidad de información, se mide con el premio escaso |
| 2026-12-22 | Capa rala fija: no pasa al default y queda como candidata fuera del default, con tests (`CerebroTasas(rala=128, rala_activas=8)`). Diseño: la versión densa de la prueba de concepto de 8.5; k activas calibradas en las semillas piloto con la energía contada; la serie de la estabilidad sin la capa, constante por construcción; en los bancos, N = 1 024 por presupuesto de CPU | En W4, 272 semillas nuevas: anticipa +0.014 (IC [0.011, 0.017]) y vive 3 624 pasos menos (ra − 0.9 vm, IC [−1 792, 266]; McNemar 16 contra 87), por la energía de la capa, 3.2 × 10⁻⁴ por paso. Antes de decidir se verificaron el mundo, el código y la cuenta de energía ([6.20](#620-capa-rala-fija-en-el-cerebro-prueba-formal)) | Criterios preinscritos de necesidad 4; regla 8 de [2.5](#25-plan-de-investigación-por-etapas): gana en una prueba válida pero empeora la vida; regla 6: no se borra |
| 2026-12-22 | Sueño por necesidad: el sueño no pasa al default y queda como candidato | W4 no cumple la no inferioridad en vida ni en anticipación ([6.23](#623-sueño-por-necesidad-etapa-5-novena-prueba)); el dividido gana | Regla 8 y regla 6 de [2.5](#25-plan-de-investigación-por-etapas) |
| 2026-12-21 | Batería de juegos: los juegos son Breakout de MinAtar, MountainCar de Gymnasium y CartPole como chequeo rápido. Seaquest queda fuera | Cada juego pone a prueba algo que Pong no exige: Breakout, el crédito diferido y la estrategia; MountainCar, la exploración con premio escaso; CartPole, el control fino. En Seaquest, el DQN publicado sigue cerca del azar al millón de pasos (figura 3 de [Young y Tian 2019](https://arxiv.org/abs/1903.03176)): a esta escala no discriminaría | Regla 7 de 2.5: lo que funcionó y dónde chocaron otros |
| 2026-12-21 | Batería de juegos: la red recibe vectores con códigos de lugar, no píxeles, y el RL de control recibe el mismo vector | Es la decisión de Pong: la interfaz es delgada y vive en el mundo, sin piezas nuevas en el cerebro. Las cifras publicadas de Breakout usan la grilla completa, con la posición exacta de cada ladrillo, y la diferencia se declara | Red única (2.3) |
| 2026-12-21 | Batería de juegos: el umbral de cada juego es el punto de equilibrio de la energía de la red | Liga el criterio a la necesidad: con ese rendimiento, la vida se sostiene. Breakout: 3 ladrillos por episodio; MountainCar: −160; CartPole: 110 pasos. Los umbrales publicados (−110, 195 y 475) se informan sin veredicto | Principio de necesidad (2.5) |
| 2026-12-21 | Batería de juegos: DQN y AC(λ) chicos en numpy, como los ejemplos de MinAtar, con los hiperparámetros elegidos en las semillas piloto 100 a 102. Si el elegido caía en el borde de la grilla, se agregaba un punto más allá antes de elegir | Mismo presupuesto de pasos y misma entrada que la red. Con el elegido en el borde, no se sabe si el óptimo está afuera. Pasó con DQN y AC(λ) en Breakout y en CartPole | Semillas piloto (5.5) |
| 2026-12-21 | Batería de juegos: 30 semillas de medición en Breakout, 20 en MountainCar y 10 en CartPole; resultados en `results/juegos/` | Por el costo: unos 13 minutos por semilla en Breakout con las 8 condiciones, con la máquina compartida. MinAtar también usa 30 corridas. `results/bateria/` ya guarda la batería de la línea de base | Preinscripción (5.4) |
| 2026-12-21 | Sueño por necesidad: θ_on 0.02, el extremo inferior de la grilla, sin extenderla | Acierto final 0.812, 0.750 y 0.615 en `smnist_mir`, semillas piloto 120 a 129 | Regla del borde preinscrita en `criterios_etapa5_sn.json` |
| 2026-12-21 | Sueño por necesidad: sin calibración propia en W4; usa el θ_on de los bancos | La red es una sola | Red única ([2.3](#23-reglas-de-evidencia)) |
| 2026-12-21 | Sueño por necesidad: control de realidad, con un margen de 0.15 sobre la brecha entre el error en lo generado y el error real | Brecha de desarrollo: 0.05 en el dividido y de 0.26 a 0.30 en W4 (3 semillas). Sin el control, las sondas de W4 disparaban falsas alarmas | Regla 7 (el silenciador de un receptor) |
| 2026-12-21 | Sueño por necesidad: la señal es la detección directa del olvido de lo ausente; la presión por cambio sináptico queda como medida descriptiva | El cambio sináptico relativo por muestra es 23 veces mayor en W4, que no olvida, que en el dividido, que olvida | Principio de necesidad ([2.5](#25-plan-de-investigación-por-etapas)) y relevamiento de [3.7](#37-sueño-y-reorganización) |
| 2026-12-21 | Sueño en W4: el hipocampo conjuntivo no entra en la novena prueba | El diagnóstico aisló la causa (conjunciones falsas), pero arreglarla es una pieza nueva | Regla 1 de 2.5: cada mecanismo, con su hipótesis y su prueba |
| 2026-12-21 | Pong: el temblor de la paleta se registra y no se corrige en la medición. Línea futura: un costo energético de moverse como regla del mundo y una inercia motora | Causa: la política del actor es estocástica (softmax con temperatura) y el sensor es un código de lugar de 8 franjas de 5 unidades. Además, el acto es todo o nada con paso fijo. Es un control todo o nada con un sensor cuantizado: dentro de la franja central no hay error que corregir y la paleta oscila. En la semilla 0 del default, los cambios de sentido bajan de 35 cada 100 pasos al inicio a 10 al final, y la fracción de pasos quieta sube de 0.42 a 0.65 | Una sola red: no se agregan piezas para Pong. La medición preinscrita no se toca ([5.4](#54-preinscripción-de-criterios)) |
| 2026-12-21 | Pong: revisión externa del piloto daf10a5, punto por punto | Dos puntos fueron lecturas erradas, verificadas contra los datos. La paleta del nivel 1 mide 14.4 en el registro y en el video. Que la red esté adaptada al nivel 0 recién en el paso 53 447 se debe a que el mundo empieza a evolucionar en el 50 000. Los demás puntos son válidos y quedaron incorporados en [6.19](#619-pong-banco-de-vida-real): la deuda de energía por condición, con el paso en que habría muerto con la regla de W4; el bloque que dispara cada subida, en el registro y en el rótulo de los videos; la probabilidad de subir por suerte; lo explícito sobre la velocidad por modo local, la entrada y el actor-crítico; y el control sin capa oculta en la lectura | Separar evidencia de interpretación; resultados negativos y desvíos registrados ([2.5](#25-plan-de-investigación-por-etapas)) |
| 2026-12-21 | Pong: el mundo evoluciona dentro de la misma vida y sin reiniciar el cerebro. El tramo de dificultad fija (pasos 0 a 50 000) queda intacto para la comparación externa. Desde ahí, la pelota se acelera y la paleta se achica cuando se domina el nivel | Mide la adaptación en línea a un mundo que cambia. Con dificultad fija, los primeros pasos de cada vida son idénticos con y sin evolución (test). En las semillas piloto, el seguidor reactivo llega al nivel 17 a 22 y el interceptor al 30: la escala separa el control reactivo del anticipativo | Necesidad: la vida se evalúa en un mundo; preinscripción antes de medir |
| 2026-12-21 | Pong: regla de subida, un bloque de 40 llegadas con 90 % de golpes, por bloques sin solapamiento | Con ventana deslizante, el seguidor subía por azar hasta el nivel 20 (semillas piloto). Por bloques, la probabilidad de subir con un bloque es 63 % con una tasa real de 0.90, 26 % con 0.85, 7.6 % con 0.80 y 1.6 % con 0.75 (binomial). Una tasa de 0.80 sube en promedio cada 13 bloques: el nivel alcanzado mide la capacidad, con un margen de suerte declarado | Calibración con semillas piloto ([5.5](#55-semillas-piloto-de-selección-y-de-medición)) |
| 2026-12-21 | Pong: sin muerte en la vida medida. La energía puede quedar en deuda, y la deuda pesa en el impulso | La sesión de DishBrain dura 20 minutos fijos y mide el aprendizaje en ese tiempo. Con la regla de muerte de W4, todas las vidas del default habrían muerto en una mediana de 441 pasos, antes de aprender. Perder la pelota cuesta energía, así que la necesidad está. El paso en que cada vida habría muerto se informa por condición | Necesidad ([2.5](#25-plan-de-investigación-por-etapas)): perder cuesta. Honestidad de la comparación: igual duración que DishBrain |
| 2026-12-21 | Pong: qué recibe cada sistema. Todos reciben la codificación de DishBrain (8 sitios de lugar de la altura relativa a la paleta, con la tasa como distancia horizontal), sin imagen, sin punto de llegada y sin velocidad. La red recibe además la energía; el RL, +1 y −1 | La red no recibe más información que el RL ni que DishBrain. Su objetivo de anticipación es su propia entrada siguiente. Por eso no hace falta una variante con información comparable | Honestidad de la comparación; una sola red: la interfaz es delgada y queda en el mundo |
| 2026-12-21 | Pong: el protocolo comparable es el de DishBrain ([Kagan et al. 2022](https://doi.org/10.1016/j.neuron.2022.09.001)) con el presupuesto de [Khajehnejad et al. 2024](https://arxiv.org/abs/2405.16946): mismo juego, 20 minutos con unos 70 peloteos, ventanas de 0 a 5 y 6 a 20 minutos, y largo medio, aces y peloteos largos | Son las únicas mediciones publicadas de aprendizaje de Pong en tiempo real que comparan neuronas biológicas y RL profundo con el mismo presupuesto. El azar se calibró con las semillas piloto contra su control in silico (0.80 contra 0.80 a 0.83 golpes por peloteo), así que las cifras absolutas se comparan sin normalizar | Comparación contra controles competitivos y cifras publicadas; preinscripción |
| 2026-12-21 | Origen de la regla 8 de [2.5](#25-plan-de-investigación-por-etapas), que agrega la línea del sueño | En el sueño, la ganancia estaba en los bancos y el costo en el mundo. Con la regla vieja, una pieza que gana en un banco válido y cuesta en un mundo que no mide lo que aporta no podía entrar nunca al default | Regla 6 de 2.5 y su revisión |

### 5.9 Examen único

Toda corrección futura del cerebro se juzga con un solo comando, que corre la batería completa con un
presupuesto corto y fijo y la compara con el default vigente en las mismas semillas:

```
python experiments/examen.py correr '{"nombre": "mi_pieza", "cerebro": {"modos": 0.0, "eta": 0.1, "sueno": null}}'
python experiments/examen.py informe mi_pieza
```

- **Configuración.** Los argumentos de `CerebroTasas` que cambian respecto del default. El cerebro
  vacío es el default. Los bancos externos derivan su aprendiz de la salida, los modos, la capa rala y el
  sueño, con la tasa del default calibrada para cada banco. El sueño del default solo tiene equivalente ahí con la salida y los
  modos del default: para cambiar esos, se apaga con `"sueno": null`. Si la configuración cambia otra cosa, se pasa el
  aprendiz con la clave `externo`; si no se pasa, el banco queda «no aplica».
- **Mundos.**
  - Pong: la sesión comparable con DishBrain, la vida de 50 000 pasos y el mundo que evoluciona
    ([6.19](#619-pong-banco-de-vida-real)).
  - Breakout, MountainCar con el premio escaso y CartPole
    ([6.21](#621-batería-de-juegos-breakout-mountaincar-y-cartpole)).
  - W4, con la vida, la anticipación y el balance del libro de energía, los criterios de la regla 8.
  - El acierto en línea de los tres bancos externos de una pasada ([9.1](#91-comparación-externa)).
- **Semillas y caché.** Semillas registradas, de la 7000 a la 7019, separadas de todas las ya usadas
  (`experiments/examen_criterios.json`). Son 5 por mundo, y 5, 2 y 2 en los bancos externos;
  `--semillas` amplía. Caché por mundo y semilla en `results/examen/<nombre>/`. El default se corre una
  sola vez. Un nombre no admite dos configuraciones distintas. Con la versión 0.3.0, la caché del default anterior pasó a
  `default_sin_sueno`, y las configuraciones examinadas antes se siguen comparando con ella (clave `contra`). La del
  default nuevo la corre el examen cuando la necesita. En los bancos, la 0.4.0 lleva la tasa única de su cerebro, 0.1 (`eta_default`), y la 0.3.0 la calibrada en cada uno (`eta_030`).
- **Regla.** La regla simétrica de [5.2](#52-regla-de-comparación), pareada por semilla: cada medida
  mejora, empata o empeora contra el default. Contra las referencias de RL ya medidas en cada banco,
  se compara sin parear.
- **Juicio.** «Empeora» si empeora algún mundo. «Inducida» si mejora uno solo: no entra. «General» si
  mejora dos o más y no empeora ninguno. «Sin efecto» si todo empata.
- **Salida.** Tablas JSON y markdown en `results/examen/<nombre>/informe.*`.
- **Costo.** Unos 75 minutos de CPU por configuración.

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
Philox, la misma configuración T 400 resuelve 4 de 5, ver [4.3](#43-núcleo-en-spikes-motor-rust-y-corte-de-comparabilidad).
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
  Con la regla simétrica de [5.2](#52-regla-de-comparación), la meseta no empeora XOR frente a la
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
digitales](#24-regla-de-mente-con-interfaces-digitales), conservando la función:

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
  [registro de resultados negativos](#7-registro-de-resultados-negativos).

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
  ningún régimen de la red aprende antes de morir ([registro](#7-registro-de-resultados-negativos)).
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
  [registro](#7-registro-de-resultados-negativos)). Con la entrada completa de 85 líneas, la red no
  aprende a anticipar. Con 7 fuentes, ni aprender siempre alcanza (0.33). Con una crianza que
  sobrealimenta (E 1.0, sin hambre), la compuerta no abre durante la crianza y (a) muere después del
  destete en 4 de 4 vidas piloto, mientras (b) sobrevive en 2 de 4. Aprender solo por el déficit
  presente no prepara para un déficit futuro: es el caso que la alostasis
  ([3.5](#35-motivaciones-evolución-y-desafíos)) resuelve anticipando.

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
- **Semillas.** Son 33, de la 0 a la 32, como excepción a la regla de 0 a 9 de [5.5](#55-semillas-piloto-de-selección-y-de-medición). Es la menor n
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
  [2.5](#25-plan-de-investigación-por-etapas): acierto final y semillas que llegan; después,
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

Los cuatro criterios de [2.5](#25-plan-de-investigación-por-etapas), medidos con el cerebro por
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
  Separar las dos queda en [Lo que sigue](#lo-que-sigue).

### 6.3 Sueño

**Por qué falló el sueño de la línea de base en f5** (`results/consolidacion_f5.json`):

- hacía el mismo repaso supervisado que en vigilia, solo movido en el tiempo;
- la renormalización uniforme de una lectura lineal no podía tener efecto, por construcción;
- liberó episodios con un margen medido una sola vez.

**Diseño probado**, a partir de la [evidencia](#37-sueño-y-reorganización):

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
     [4.3](#43-núcleo-en-spikes-motor-rust-y-corte-de-comparabilidad);
  2. sinapsis, poda, crecimiento y sueño;
  3. columna, tálamo e hipocampo.

  El mundo, la orquestación y la evolución siguen en Python mientras no sean el cuello de botella.
- **GPU:** el azar es por contador y cada hilo es dueño de un rango de neuronas, así que el diseño
  ya es portable. Primero kernels CUDA C++ cargados desde Rust; después, Rust nativo cuando madure.
- **Pendiente:** el escalado a 2 hilos no se pudo medir con la máquina cargada.

### 6.5 Línea de base: percepción y razonamiento

Resultados de la primera generación, `Cortex` con el `Thinker` ([4.5](#45-línea-de-base-cortex-y-thinker)).
La figura resume la versión v0.3.

![resultados v0.3](results/v03.png)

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
| H. Actuar y explorar | elegir qué mirar y qué preguntar; metas propias | pruebas de cognición animal (igual/distinto, inferencia transitiva, Harlow); BabyAI | las pruebas animales ya se miden en la batería, ver la [comparación](#92-línea-de-base-batería-de-comparación); el mecanismo de actuar y explorar, sin empezar |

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

![escala](results/scaling.png)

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
| Regla de crédito `en_curso` | borrada, restaurada y vuelta a borrar | con 20 semillas cambia 7 de 20 semillas de `thinker_bateria`, sin empeorar la media; la reversión tiene un cruce de piso en cada variante (p 0.75). La restauración se debió a la regla de piso asimétrica (ver [5.2](#52-regla-de-comparación) y el [registro](#7-registro-de-resultados-negativos)) |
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
anteriores» ([2.5](#25-plan-de-investigación-por-etapas)). El mecanismo y su elección están en
[3.8](#38-consolidación-contra-la-interferencia). Criterios en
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
  [sección 7](#7-registro-de-resultados-negativos).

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
[3.8](#38-consolidación-contra-la-interferencia). Criterios en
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
    la velocidad del crédito de tipo fa ([9.1](#91-comparación-externa)).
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
  y se borró del código. Queda registrado en la [sección 7](#7-registro-de-resultados-negativos).
- **Borrado revertido.** Por la regla 6 de [2.5](#25-plan-de-investigación-por-etapas), el borrado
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
- **Enmienda 1**, antes de ver los bancos: la regla 6 de [2.5](#25-plan-de-investigación-por-etapas).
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
- Por la regla 6 de [2.5](#25-plan-de-investigación-por-etapas), la proyección con necesidad no se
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
    ([sección 7](#7-registro-de-resultados-negativos)).
  - El borrado preinscrito no se aplica, por la regla 6 de [2.5](#25-plan-de-investigación-por-etapas):
    el control sin la pieza, el default, no sufre en W4 el déficit que la pieza corrige, así que W4 no
    mide esa capacidad. La proyección sigue como candidata fuera del default, con tests.
- **W4 queda como mundo de evaluación por defecto** para las pruebas siguientes: diseño en
  `results/mundo/criterios_necesidad_e5d.json`. La razón es su validación: mide la inteligencia, con
  dosis y respuesta, y la etapa 4 se sostiene en él.
- **Límite, medido después** (metadato: 2026-12-26). W4 no tiene nada que descubrir: todo lo que paga está a la vista, y en
  controles programados ninguna dosis de exploración sube la vida ni el acierto. Sirve para medir el daño de una pieza que explora y
  no su valor. Con el default de hoy, el techo de ganancia en vida es del 4 % ([6.35](#635-el-silencio-de-la-vida-explorar-solo-cuando-nada-de-lo-que-pasa-enseña)).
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
En la exploración de [8.5](#85-líneas-exploratorias-cambios-de-dominio), la causa en los bancos fue
la saturación de la salida, y la salida en log-odds la eliminó. Fundamento y base biológica en
[3.9](#39-error-de-salida-en-el-dominio-log-odds).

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
- **Criterios, en el orden del principio de prioridad** ([2.5](#25-plan-de-investigación-por-etapas)).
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

- **Regla 6 de [2.5](#25-plan-de-investigación-por-etapas), por la pérdida en `pmnist_hlop`.** La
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
19.3 % ([9.1](#91-comparación-externa)), y la proyección no captura en ese banco. El relevamiento y
la elección están en [3.7](#37-sueño-y-reorganización). Criterios en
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
  la salida en log-odds ([3.9](#39-error-de-salida-en-el-dominio-log-odds)).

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
[8.5](#85-líneas-exploratorias-cambios-de-dominio), la velocidad por modo idealizada, con álgebra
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
  dependiente de la coincidencia de actividad (tabla de [3.8](#38-consolidación-contra-la-interferencia)).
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
  [sección 7](#7-registro-de-resultados-negativos).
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
[8.5](#85-líneas-exploratorias-cambios-de-dominio), P = (I + R/α)⁻¹, con R la correlación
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
[2.5](#25-plan-de-investigación-por-etapas) (`results/mundo/criterios_necesidad_su.json`, b02fb35).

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
  H3c ([6.13](#613-sueño-con-repaso-generativo-etapa-5-sexta-prueba)). Queda registrado en la [sección 7](#7-registro-de-resultados-negativos). Las dos versiones quedan en el código.
- Parte 2: W4 no pasa su control de validez, así que la medición es descriptiva. Por la regla 6 de
  [2.5](#25-plan-de-investigación-por-etapas), el sueño no se borra: queda en el código como candidato fuera del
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
  un hipocampo binario. La causa quedó aislada en [6.23](#623-sueño-por-necesidad-etapa-5-novena-prueba).

### 6.19 Pong: banco de vida real

Primer banco de vida real. Sirve para tres cosas: ubicar la red frente a laboratorios externos con
un protocolo comparable, seguir la mejora de la arquitectura contra sus versiones pasadas y exigirle
a la red en un mundo que cambia. Es una medición: la red no cambió. Mundo en
`bioelastic/mundo/pong.py`, controles de refuerzo profundo en `bioelastic/mundo/pong_rl.py`, banco en
`experiments/exp_pong.py`, criterios en `experiments/pong_criterios.json` (preinscritos en 7958354,
antes de medir), resumen en `results/pong/medicion/resumen.json` y tests en `tests/test_pong.py`.
Metadato: 2026-12-21.

**Lo que se leyó antes de diseñar** (regla 7 de [2.5](#25-plan-de-investigación-por-etapas): lo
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
  ([4.1](#41-arquitectura-vigente-el-cerebro-en-tasas)), con 3 actos: bajar, quedarse y subir.
  - **Quién mueve la paleta.** El actor-crítico lineal de tres factores del cerebro: TD(λ) con
    trazas de elegibilidad, que lee la entrada y las ocultas, igual que en W2 y W4. La recompensa es
    la reducción del impulso de energía, con la misma `Homeostasis` y la misma `Emocion` del mundo,
    que fijan también la temperatura de la política.
  - **Qué anticipan las ocultas.** El sitio de lugar del paso siguiente, agrupado en 4. La red no
    recibe imagen.
  - **La velocidad por modo del default** es la local: el circuito lateral de cada capa estima los
    modos de su entrada con la regla de Sanger y frena los fuertes
    ([6.14](#614-velocidad-propia-por-modo-local-prueba-formal)). No es la inversión global de la
    covarianza de la exploración de [8.5](#85-líneas-exploratorias-cambios-de-dominio).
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

- [default_s0_evolucion.mp4](results/pong/videos/medicion/default_s0/default_s0_evolucion.mp4): el
  default, semilla 0, en el tramo fijo: 10 s al inicio, a un cuarto, a la mitad y al final.
- [default_s0_evolucion_resumen.mp4](results/pong/videos/medicion/default_s0_evolucion/default_s0_evolucion_resumen.mp4):
  la misma vida en el mundo que evoluciona, 4 s adaptada a cada nivel del 0 al 13, con el bloque que
  disparó cada subida.
- [nivel 4](results/pong/videos/medicion/default_s0_evolucion/default_s0_nivel04_despues_del_escalon.mp4),
  [nivel 9](results/pong/videos/medicion/default_s0_evolucion/default_s0_nivel09_despues_del_escalon.mp4) y
  [nivel 12](results/pong/videos/medicion/default_s0_evolucion/default_s0_nivel12_despues_del_escalon.mp4):
  10 s justo después de subir, con los errores de la readaptación.
- [comparacion_default_h3c_azar_s0.mp4](results/pong/videos/medicion/comparacion_default_h3c_azar_s0.mp4):
  el default, la salida H3c sin modos y la paleta al azar, lado a lado, en los mismos pasos de la
  semilla 0.
- [default_s100_evolucion.mp4](results/pong/videos/piloto/vida40k/default_s100_evolucion.mp4): el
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

- [racha_completa_8_s500.mp4](results/pong/videos/maestria/racha_completa_8_s500.mp4): la racha
  ideal entera de la semilla 500, re-simulada y verificada en el mismo paso (637 277), en 80 s. Tiene
  el comienzo, la mitad (golpe 500), el final hasta el golpe 1 000 y dos tramos acelerados ×3, con
  el contador de golpes seguidos.
- [maestria_8_s500_racha_ideal.mp4](results/pong/videos/maestria/maestria_8_s500_racha_ideal.mp4):
  los últimos 30 s de esa racha.
- [maestria_8_s500_nivel25_maximo.mp4](results/pong/videos/maestria/maestria_8_s500_nivel25_maximo.mp4)
  y [maestria_32_32_s510_nivel26_maximo.mp4](results/pong/videos/maestria/maestria_32_32_s510_nivel26_maximo.mp4):
  la llegada al nivel máximo de cada vida, con la entrada de DishBrain y con la de 32 + 32 sitios.

### 6.20 Capa rala fija en el cerebro: prueba formal

**Hipótesis y origen.** Sale de la exploración de cambios de dominio de
[8.5](#85-líneas-exploratorias-cambios-de-dominio), concepto 4, expansión a más dimensiones. En el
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
    anticipación (0.03), balance neto del libro de energía de [6.15](#615-auditoría-del-balance-de-energía)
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
- Por la regla 8 de [2.5](#25-plan-de-investigación-por-etapas), que entra si gana en una prueba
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
línea de base ([9.2](#92-línea-de-base-batería-de-comparación)).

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

**Lo que dice la literatura, en los dos sentidos** (regla 7 de [2.5](#25-plan-de-investigación-por-etapas)):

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

- Breakout, la red actual: [inicio](results/juegos/breakout/videos/breakout_default_s0_v0.mp4),
  [un cuarto](results/juegos/breakout/videos/breakout_default_s0_v1.mp4),
  [mitad](results/juegos/breakout/videos/breakout_default_s0_v2.mp4) y
  [final](results/juegos/breakout/videos/breakout_default_s0_v3.mp4) de la vida, 30 s cada uno; y
  [evolucion](results/juegos/breakout/videos/breakout_default_s0_evolucion.mp4), 10 s de cada momento.
- [Breakout, comparación](results/juegos/breakout/videos/breakout_comparacion_s0.mp4): la red actual,
  la salida H3c sin modos y el AC(λ), lado a lado, en los mismos pasos.
- MountainCar, la red actual: [inicio](results/juegos/montana/videos/montana_default_s0_v0.mp4),
  [un cuarto](results/juegos/montana/videos/montana_default_s0_v1.mp4),
  [mitad](results/juegos/montana/videos/montana_default_s0_v2.mp4),
  [final](results/juegos/montana/videos/montana_default_s0_v3.mp4) y
  [evolucion](results/juegos/montana/videos/montana_default_s0_evolucion.mp4), con el plano de fase
  del episodio abajo.
- [MountainCar, comparación](results/juegos/montana/videos/montana_comparacion_s0.mp4): la red actual,
  la salida H3c sin modos y el DQN.
- CartPole, la red actual: [inicio](results/juegos/carro/videos/carro_default_s0_v0.mp4),
  [un cuarto](results/juegos/carro/videos/carro_default_s0_v1.mp4),
  [mitad](results/juegos/carro/videos/carro_default_s0_v2.mp4),
  [final](results/juegos/carro/videos/carro_default_s0_v3.mp4) y
  [evolucion](results/juegos/carro/videos/carro_default_s0_evolucion.mp4).
- [CartPole, comparación](results/juegos/carro/videos/carro_comparacion_s0.mp4): la red actual, la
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

**Problema.** Nadie aprende porque sí, y tampoco duerme porque sí. En [6.18](#618-sueño-con-salida-en-log-odds-y-sueño-en-w4-etapa-5-octava-prueba) la presión de
sueño suma el error de anticipación de cada muestra aprendida. Con 10 clases ese error no baja de
0.3, así que la red duerme por tiempo despierto, haya o no olvido. En W4, que no olvida, dormir costó
1 982 pasos de vida y 0.039 de anticipación. Esta prueba busca una señal de necesidad que el
organismo detecte solo: en W4 casi no dormiría, y en los bancos dormiría y protegería lo aprendido.
El relevamiento está en [3.7](#37-sueño-y-reorganización). Se mide contra el default vigente, con
la velocidad por modo ([6.14](#614-velocidad-propia-por-modo-local-prueba-formal)), y se decide con
la regla 8 de [2.5](#25-plan-de-investigación-por-etapas).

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
de [6.13](#613-sueño-con-repaso-generativo-etapa-5-sexta-prueba); cambia lo que dispara el sueño.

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
  [sección 7](#7-registro-de-resultados-negativos).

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
Por la regla 6 de [2.5](#25-plan-de-investigación-por-etapas) queda en el código como candidato,
con tests: `CerebroTasas(sueno={"theta_on": ...})`, `RedTasas(sueno={"theta_on": ...})` y
`h3c_lo_vm_sn`. Se registra en la [sección 7](#7-registro-de-resultados-negativos).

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

**Lo que se leyó antes de diseñar** (regla 7 de [2.5](#25-plan-de-investigación-por-etapas): lo que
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
  ([6.2.8](#628-necesidad-5-compuerta-g3-la-necesidad-de-información-manda)).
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
- **Examen único** ([5.9](#59-examen-único)), presupuesto corto de 5 semillas, informado. Con 5
  semillas, «sin efecto» es «no detectado» ([8.2](#82-limitaciones)); la decisión sale de la batería.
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

**Lo que se leyó antes de diseñar** (regla 7 de [2.5](#25-plan-de-investigación-por-etapas): lo que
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
- **Examen único** ([5.9](#59-examen-único)), 5 semillas: «sin efecto» para las dos. No contradice las pérdidas de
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
circuito de la velocidad por modo ([6.14](#614-velocidad-propia-por-modo-local-prueba-formal)), que es parte del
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
ratos seguros. Se decide con la regla 8 de [2.5](#25-plan-de-investigación-por-etapas), su nota sobre la causa de la pérdida de vida y el
examen único de [5.9](#59-examen-único).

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
([5.9](#59-examen-único)) los cuenta como uno. Las dos lecturas se escribieron en la enmienda 2 antes de
conocer el resultado:
- (A) cada banco es un mundo: la pieza mejora tres;
- (B) los tres bancos son un mundo: la pieza es «inducida».

La regla vigente es la (B), fijada después en la regla 8 de [2.5](#25-plan-de-investigación-por-etapas)
(metadato: 2026-12-25). No cambia este veredicto: con cualquiera de las dos, una pieza que empeora un
mundo no entra.

**Decisión del 2026-12-25, reemplazada por el veredicto vigente de abajo.** Hay victoria en los bancos y no inferioridad en W4, y falla la
tercera condición: el examen no puede tener ningún mundo que empeore. El sueño de episodios no pasa al
default. No se lee como «deuda de energía» de la regla 8, porque lo que baja en Pong es el nivel que
alcanza, y no solo la energía. Queda como candidato con tests (regla 6): `CerebroTasas(sueno={"memoria":
"episodica", "seguro": True, ...})` y `h3c_lo_vm_se`.

**Segunda medición en Pong: el sueño no daña el mundo que evoluciona, y entra en la versión nueva** (metadato: 2026-12-26). La regla 9 de
[2.5](#25-plan-de-investigación-por-etapas) pide separar una duda de un daño, y la caída del examen no se repetía en las piloto. Se midió de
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
- **Contra el principio rector ([regla 10](#25-plan-de-investigación-por-etapas)):** conserva mejor lo aprendido y no hace que la red deje de aprender lo que ya domina.


**Siguiente forma candidata para la misma función** (propuesta, sin medir; otro mecanismo, no otros
parámetros): **que la consolidación ocurra en la sinapsis, sin sondas, sin repaso y sin dormir.** No se
elige por la caída en Pong, cuya causa no se aisló, sino porque puede ganar fuera de los bancos.

- **Mecanismo.** Cada sinapsis lleva, además de su peso rápido, una o dos variables lentas acopladas en
  los dos sentidos. Lo consistente pasa a la lenta; lo pasajero se cancela, y la lenta tira del peso
  rápido hacia lo que sostuvo mucho tiempo. Es la cadena de
  [Benna y Fusi 2016](https://doi.org/10.1038/nn.4401), del relevamiento de
  [3.8](#38-consolidación-contra-la-interferencia).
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
ganar en los bancos ([lo que sigue](#lo-que-sigue), punto 5).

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

**Lo que se leyó antes de diseñar** (regla 7 de [2.5](#25-plan-de-investigación-por-etapas): lo que funcionó y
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
  [8.5](#85-líneas-exploratorias-cambios-de-dominio).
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
- **Examen único** ([5.9](#59-examen-único)), 5 semillas, informativo: C «empeora» (mejora MountainCar; empeora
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

- [MountainCar, primera llegada a la cima](results/curiosidad/montana/videos/montana_primera_llegada_curiosidad_s4002.mp4),
  episodio 113, con el default en la misma semilla y los mismos pasos. Es la semilla 4002, la primera de la medición
  que llega; en la 4000 y la 4001 no llega ninguna de las dos redes.
- [MountainCar, final de la vida](results/curiosidad/montana/videos/montana_comparacion_curiosidad_s4002.mp4), semilla 4002.
- [Breakout, comparación](results/curiosidad/breakout/videos/breakout_comparacion_curiosidad_s4000.mp4), semilla 4000, la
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

**Lo que se leyó antes de diseñar** (regla 7 de [2.5](#25-plan-de-investigación-por-etapas): lo que funcionó y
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

- [MountainCar, primera llegada a la cima](results/progreso/montana/videos/montana_primera_llegada_desconocido_s210.mp4)
  con el valor de lo desconocido, episodio 26, y el default en la misma semilla y los mismos pasos.
- [MountainCar, final de la vida](results/progreso/montana/videos/montana_comparacion_desconocido_s210.mp4).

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
- **Y ganaría en un solo mundo**, que por la regla 8 de [2.5](#25-plan-de-investigación-por-etapas) no alcanza.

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

**Lo que se leyó antes de diseñar** (regla 7 de [2.5](#25-plan-de-investigación-por-etapas): lo que funcionó y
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
  cambios, en 3 y en 0. Es la configuración anterior a [6.14](#614-velocidad-propia-por-modo-local-prueba-formal).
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

**Lo que se leyó antes de diseñar** (regla 7 de [2.5](#25-plan-de-investigación-por-etapas)).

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
de [2.5](#25-plan-de-investigación-por-etapas) reemplazó ese corte y la pieza pasó a medirse con semillas nuevas. En 139 vidas piloto de Pong no se ve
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

**Cómo se corrió.** Los juegos, con el núcleo en Rust ([4.6](#46-la-vida-entera-en-rust)), mezclados con las vidas ya corridas en Python. Antes se comprobó que da la misma vida bit a bit en
82 vidas del largo real, con las dos condiciones y en cinco mundos, y en 6 de Breakout de 20 000 pasos. Breakout se corrió con la versión del núcleo que lo tenía
(18806ada); después salió, por la licencia de MinAtar, y repetirlo pide la referencia en Python. En W4, las 272 vidas de la medición, corridas en Python, y las mismas en el núcleo dan igual la vida, la anticipación, los spikes y las sinapsis.

**Limitaciones y desvíos.**

- La ampliación de Pong y de atrapar no la pedía el corte preinscrito: se hizo por el corte del error de la regla 9, dentro del máximo de vidas y de miradas fijado.

- El texto de la preinscripción ampliaba solo lo que estaba en duda y el código ampliaba además W4. Valió el texto.
- La señal se leyó en los mismos cinco mundos para los que se pensó; Acrobot es el único que la prueba afuera.
- El default de la primera medición es el anterior a 0.3.0, que no duerme. La forma corregida se midió contra el que duerme: las dos tablas no se restan entre sí.
- La tabla de control que aprende en línea se corrigió dos veces: las primeras morían mucho más que el default.
- En 10 vidas piloto de W4 con registro por paso el daño no se ve (+245 [−3 446, 3 936]): el mecanismo sale de las vidas guardadas.

### 6.36 Una vida de desafíos: olvidar, descansar y recordar antes de aprender

Hasta acá cada juego se midió con una red recién nacida. Acá una sola red pasa de un desafío a otro sin reiniciarse y sin aviso. **El
default olvida: CartPole, dominado, cae de 0.950 a 0.033 de acierto después de aprender Pong. Es el mundo que faltaba para medir
cualquier pieza contra el olvido.** Se construyó una red que aprende según la suficiencia (regla 10 de
[2.5](#25-plan-de-investigación-por-etapas)) y que guarda lo que alcanza en ramas y lo prueba antes de aprender. **La primera versión gana
contra el olvido y pierde al cambiar de desafío: conserva 0.799 de CartPole, y en las visitas cortas acierta 0.15 menos que el default en
los dos Pong.** La segunda, que además reconoce por lo que ve, gana a la primera en las visitas de los tres desafíos y gasta tres veces menos en
aprender, pero medida entera contra el default 0.3.0 daña las visitas a Pong bajo, el Pong alto, el Pong que evoluciona y la quietud en CartPole. En la calle cerrada, donde se ve igual y cambia lo que hay que hacer, las ramas ganan en las tres medidas.
**Ninguna forma entra al default todavía.** Criterios en `experiments/desafios_criterios.json`, preinscritos antes de medir (13a0c15e), con sus
enmiendas; mundo en `bioelastic/mundo/desafios.py`; mecanismos en `suficiencia.py` y `ramas.py`; banco en `experiments/exp_desafios.py`;
diagnóstico en `experiments/diag_ramas.py`; resultados en `results/desafios/`; tests en `tests/test_desafios.py`. El default de esta sección
es el de la versión 0.2, sin sueño. Metadato: 2026-12-27.

**Lo que se leyó antes de diseñar** (regla 7 de [2.5](#25-plan-de-investigación-por-etapas): lo que funcionó y dónde chocaron otros).

- **Aprender solo cuando hace falta.** Una sinapsis que cambia solo si la respuesta es incorrecta converge donde la que cambia siempre oscila
  ([Senn y Fusi 2005](https://physiologie.unibe.ch/PublicationPDF/Senn2005NeuralComput_2.pdf)), en una sola neurona y con maestro. Con el
  hábito, la señal de error del estriado dorsolateral casi desaparece y vuelve si cambia el valor del premio
  ([Smith y Graybiel 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC4808096)). La señal de aprendizaje que mejor reparte el
  esfuerzo entre destrezas es la que se apaga con la competencia; las que se apagan antes dejan destrezas al 80 %
  ([Santucci et al. 2013](https://pmc.ncbi.nlm.nih.gov/articles/PMC3824099)).
- **Notar que algo cambió.** El CUSUM sigue la tasa de un proceso de Poisson con la referencia de la prueba de Wald; si los sucesos no son de
  Poisson, las falsas alarmas se apartan de la cuenta
  ([Bourke 2021](https://cora.ucc.ie/bitstreams/164094e7-6656-48ed-bbce-bc6ba3ca4c68/download)). Con cambios graduales, detectar es frágil: un
  método abrió de 3 a 7 políticas según la semilla ([Hamadanian et al. 2025](https://arxiv.org/pdf/2302.02182v4)).
- **Olvido en refuerzo.** Seguir entrenando sin protección pierde 0.73 de 1 en veinte tareas de un robot; varias protecciones que casi borran el
  olvido frenan lo nuevo, y conviene proteger al actor y no al crítico ([Wołczyk et al. 2021](https://arxiv.org/pdf/2105.10919)).
- **Memorias por situación.** Parte de lo que parece aprender es volver a expresar una memoria que ya estaba, y la consecuencia pesa más que la señal
  visual ([Heald, Lengyel y Wolpert 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8809113)). Con la misma observación en tareas distintas, una
  sola salida falla aun con repaso; una cabeza por tarea y un selector por el error de TD llegan a 0.86 en tres tareas y a 0.6 en cinco, con aviso del
  cambio al aprender ([Kessler et al. 2021](https://arxiv.org/pdf/2106.02940)). Un contexto sacado de lo que se ve no separa dos situaciones
  que se ven igual, y en refuerzo se usó la etiqueta de la tarea ([Iyer et al. 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9100780)).

**El mundo.** Todos los juegos se dibujan en las mismas líneas de entrada y comparten tres actos. La energía sigue de uno a otro. La secuencia es
CartPole (10 episodios seguidos en pie a los 200 pasos), Pong en el nivel 0 (60 golpes seguidos), Pong en el nivel 8 (40 seguidos), y vuelta a
los dos primeros; después, 12 visitas de 3 000 pasos en orden sorteado. Tras cada desafío se examina una copia que no aprende.

- **Pong en el nivel 20 no sirve con 8 sitios:** el control que ve lo mismo que la red acierta 0.27. El nivel 8 y la racha de 40 los fijó un piloto de 10
  vidas; ahí ese control acierta 0.88.
- **Quien domina puede vivir de eso.** Con el control programado pagando 900 spikes por paso, el balance es positivo en todos los desafíos.
- **La red tiene lugar para los tres.** Con los desafíos intercalados en tramos de 2 000 pasos, el default conserva 0.761 de CartPole en 15
  vidas, contra 0 en la secuencia con las mismas semillas. Lo que falta en la secuencia es memoria y no capacidad.

**El default olvida** (30 vidas; IC del 97.5 %, por dos miradas posibles).

| Medida | CartPole | Pong bajo |
|---|---|---|
| Acierto recién dominado | 0.950 | 0.998 |
| Acierto después de los desafíos nuevos | **0.033** | 1.000 |
| Pérdida | **0.917 [0.836, 0.998]** | −0.002 [−0.008, 0.003] |
| Pasos hasta dominarlo, primera vez y vuelta | 8 426 y 11 493 | 26 410 y 6 161 |

- **CartPole se pierde entero y volver a dominarlo cuesta más que la primera vez:** 3 067 pasos más, IC [645, 5 489]. Pong bajo no se pierde: el
  alto es la misma habilidad.
- **Lo que se pisa es la acción.** A la red de después se le devolvió una parte de cuando dominaba CartPole. Con el actor y el crítico viejos recupera
  el 94 % de lo perdido; con la corteza vieja, el 5 %.

**Aprender según la suficiencia** (`CerebroTasas(suficiencia=True)`). La red mira lo que el mundo le da o le quita, sin lo que ella misma gastó.
Un fallo es un golpe de energía, o gastar sin cobrar el doble de lo que está en juego. No mira cuánta energía hay: el hambre sola no abre nada.
Una oportunidad es el tiempo en que vivir cuesta lo mismo que fallar. Con la prueba secuencial de Wald entre 0.05 y 0.005 fallos por
oportunidad y 5 % de error, descansa tras 65 oportunidades sin fallar y vuelve a aprender con dos fallos en menos de 37.

| Fallos por oportunidad | Oportunidades hasta reabrir | Hasta descansar | Tiempo en reposo |
|---|---|---|---|
| 0.002 | 6 890 | 69 | 99 % |
| 0.01 | 438 | 93 | 82 % |
| 0.05 | 44 | 515 | 8 % |
| 0.4 | 5 | no descansa | 0 % |

En reposo no cambian el actor, el crítico ni la corteza. La red sigue percibiendo, anticipando y contando fallos.

**Recordar antes de aprender** (`ramas=8`). Dejar de aprender no protege lo sabido de lo que se aprende después. Cada neurona tiene varias
ramas y una sola abierta. Lo que alcanza se guarda. Cuando deja de alcanzar, la red prueba lo guardado sin cambiarlo, de lo más parecido a lo que ve a lo
menos, y dos fallos descartan una rama. Solo si ninguna alcanza aprende, en una rama nueva. No hay etiqueta de tarea. Son 8 ramas como
máximo, de 4 508 sinapsis, y guardar, abrir y sostener cada una se cobra.

**Quietud: 20 pares por mundo.** Después de dominar un desafío, 200 000 pasos en Pong bajo y 100 000 en CartPole, sin que nada cambie.

| Medida | Pong: con ramas | Default | CartPole: con ramas | Default |
|---|---|---|---|---|
| Acierto | **0.992** | 0.970 | 0.978 | **0.991** |
| Diferencia | +0.022 [0.008, 0.036] | | −0.0135 [−0.018, −0.009] | |
| Fallos por vida | 17.9 | 67.3 | 11.2 | 4.4 |
| Energía de aprender, segunda mitad | 1 % del default | | 6 % del default | |
| Cambio de los pesos que deciden | 68 % | | 27 % | |

- **Descansar ahorra casi toda la energía de aprender.** El cambio de los pesos no baja al 10 % que pedía el criterio: abrir otra rama cuenta como cambio, y la
  medida no lo separa de aprender. La condición preinscrita queda cumplida en parte.
- **En Pong seguir aprendiendo arruina, y en CartPole mejora.** La baja en CartPole aparece en las 20 vidas. No llega al margen del 10 % y no
  veta, pero es real: es el precio de conformarse con lo que alcanza. De ahí sale la forma siguiente, practicar en una copia.

**Recuerda, y le cuesta cambiar: 30 pares.**

| Medida | Con ramas | Default | Diferencia, IC 97.5 % |
|---|---|---|---|
| CartPole recién dominado, 29 de 30 vidas | 0.963 | 0.950 | |
| CartPole después de los desafíos nuevos | **0.799** | 0.033 | |
| Pasos hasta volver a dominarlo | **2 290** | 11 493 | |
| Aciertos en los primeros 20 intentos al volver | **0.82** | 0.11 | |
| Examen final, CartPole | **0.817** | 0.609 | +0.208 [0.036, 0.380] |
| Examen final, Pong alto | 0.718 | **0.824** | −0.106 [−0.168, −0.044] |
| Visitas, Pong bajo | 0.853 | **0.998** | −0.145 [−0.207, −0.083] |
| Visitas, Pong alto | 0.639 | **0.798** | −0.159 [−0.222, −0.096] |
| Visitas, CartPole | 0.623 | 0.718 | −0.095 [−0.228, 0.037] |

- **El costo es encontrar, no guardar.** En 8 vidas repetidas bit a bit, la mejor rama sola acierta 0.99 en CartPole tras el Pong alto, y la red al recordar,
  0.73. En el Pong alto, al final, 0.86 contra 0.65; elegir la mejor de varias infla algo la primera cifra.
- **La causa mayor es no notar el cambio.** De los fallos por visita, 6.7 de 9.7 en CartPole, 4.6 de 5.4 en Pong bajo y 10.6 de 24.5 en el alto ocurren mientras
  la red sigue aprendiendo lo de antes. Al empezar a aprender tarda unos 3 000 pasos en tener con qué comparar lo que ve, y eso dura una visita.
- **Parte del costo es del mundo.** El Pong alto nunca llega al reposo, en ninguna de las 30 vidas, así que cada visita deja a la red aprendiendo.
- **Guarda ramas de más:** 5.2 por vida, de 3 a 8, para tres desafíos, y solo 1.9 completas. Casi todas las demás son copias a medio aprender.

**La calle cerrada: recordar ayuda a aprender el cambio y a recuperar lo anterior.** Pong bajo, después el mismo Pong con subir y bajar cambiados cuando la
pelota está muy arriba de la paleta, y vuelta al de antes. Se ve igual y nadie avisa. 430 pares con semillas nuevas, el tamaño fijado por potencia para la mitad del efecto que
sugirieron los 30 primeros, una sola mirada, IC del 98.3 % por ser tres medidas. **Gana en las tres.** Criterios en `experiments/calle_criterios.json`
(5f9e5fdd); lectura en `experiments/exp_calle.py`; resultados en `results/desafios/informe_calle.txt`, en la rama `agent/desafios`. Metadato: 2026-12-27.

| Medida | Con ramas | Default | Mejora, IC 98.3 % | Mediana | Vidas mejor, peor, igual |
|---|---|---|---|---|---|
| Pasos hasta dominar el cruce | **13 130** | 17 260 | 4 123 [1 693, 6 553] | 1 064 | 225, 141, 64 |
| Acierto en los primeros 40 al volver | **0.963** | 0.859 | +0.104 [0.082, 0.125] | 0.025 | 239, 56, 135 |
| Pasos hasta volver a dominar | **7 896** | 13 700 | 5 805 [4 252, 7 358] | 2 286 | 245, 75, 110 |

La mediana es bastante menor que la media: parte de la ventaja viene de vidas en que el default tarda mucho. En una de cada tres vidas aprender el
cruce lleva más pasos con ramas. El default es el de la versión 0.2, sin sueño.

**Prueba de refutación, primera pasada.** Con las redes del default congeladas y puestas como ramas, encontrar la que se sostiene lleva el 0.9 % de lo que
lleva reaprender. Empezando con la correcta, la red se rinde en 3 de 60 casos, justo el 5 % que se había fijado como límite. No queda refutada, y
la pasada que decide es la de la calle cerrada.

**Reconocer por lo que se ve paga** (enmienda 4; `ramas=dict(reconoce="ahora")`). Cada rama guarda qué es normal ver en su situación; dos fallos seguidos
fuera de eso hacen recordar sin esperar. 60 pares con semillas nuevas: los 30 primeros dejaban duda y la regla manda ampliar una vez. IC del 97.5 %; daña con el corte de la regla 9,
también cerca del techo.

| Medida | Reconoce | Ramas solas | Default | Contra las ramas solas | Contra el default |
|---|---|---|---|---|---|
| Visitas, CartPole | 0.783 | 0.593 | 0.783 | **+0.190 [0.132, 0.248]** | 0.000 [−0.069, 0.068] |
| Visitas, Pong bajo | 0.943 | 0.889 | 0.994 | **+0.055 [0.019, 0.091]** | **−0.051 [−0.068, −0.033], daña** |
| Visitas, Pong alto | 0.760 | 0.687 | 0.810 | **+0.072 [0.025, 0.119]** | −0.051 [−0.083, −0.018], duda |
| Energía de aprender en las visitas | 3.36 | 11.18 | 11.56 | **tres veces menos** | **tres veces menos** |
| Pasos hasta dominar el Pong alto | 37 840 | 28 130 | 23 980 | **−9 706 [−18 200, −1 210], daña** | **−13 860 [−24 200, −3 510], daña** |
| Calle: pasos hasta dominar el cruce | 14 530 | 12 930 | 16 810 | −1 608 [−6 840, 3 620], duda | 2 275 [−3 090, 7 640], duda |
| Calle: primeros 40 al volver | 0.953 | 0.983 | 0.874 | −0.029 [−0.059, 0.001] | **+0.080 [0.030, 0.130]** |
| Quietud: acierto en Pong | 0.990 | | 0.973 | | **+0.017 [0.007, 0.028]** |
| Quietud: acierto en CartPole | 0.963 | | 0.987 | | **−0.024 [−0.034, −0.014], daña** |

- **Gana la medida principal preinscrita, los dos Pong en las visitas, y no alcanza al default en Pong bajo.** Notar pide dos fallos, y una visita trae unos 34
  intentos: aunque después no falle nunca, no pasa de 0.94. El default juega los dos Pong con los mismos pesos y no tiene nada que notar.
- **De dónde salen los fallos que quedan** (30 vidas). Los de no haber notado el cambio bajan de 7.7 a 1.9 por visita en CartPole y de 3.4 a 0.4 en Pong bajo. En el Pong alto,
  que nunca se domina según la red, 8.3 de 19 ocurren probando ramas y 6.4 aprendiendo.
- **Atrasa el Pong alto.** Las causas se buscan más abajo.

**Una rama por desafío solo en la acción no se justifica** (enmienda 6; `ramas=dict(donde="accion")`, 60 pares). Con una corteza para todos y el 13 % de la memoria,
conserva CartPole: 0.676 contra 0.013 del default. Contra las ramas en toda la red no gana en conjunto: sin reconocer, +0.039 [0.003, 0.075] en Pong bajo y
gasta más en aprender. Reconociendo, pierde CartPole después de los desafíos nuevos: 0.679 contra 0.776, −0.097 [−0.193, −0.002]. Por la regla escrita antes de medir, quedan las ramas en toda
la red. La rama de CartPole, sola, baja de 0.960 a 0.878 al cerrar la secuencia, porque la corteza que lee siguió cambiando. Falta la prueba de transferencia, que es donde
compartir la corteza podría servir.

**Dormir no se nota en esta vida.** Con ramas en la acción, dormir contra no dormir: CartPole después de los nuevos +0.013 [−0.086, 0.112]; Pong bajo en las visitas
+0.033 [0.003, 0.063], con más energía de aprender. Con 30 pares el Pong alto se atrasaba 12 900 pasos; con 60 son 7 558 [−16 600, 1 520] y no se
separa de cero. El sondeo previo, que sugería que el sueño arruinaba lo que lee la acción, no se confirmó. Restituir la actividad de la corteza al dormir
(`sueno={"restituye": ...}`) quedó construido y apagado: sin daño que reparar, no hace falta.

**La forma completa no reemplaza al default: gana donde se olvida y daña donde había que seguir mejorando** (`experiments/forma_criterios.json`). Ramas en
toda la red que reconocen por lo que se ve, con mantenimiento: juntan las que deciden lo mismo y borran la que sobra. Contra el default 0.3.0, con semillas nuevas y el tamaño fijado
antes: 200 pares en la secuencia, 800 en la calle, 100 por quietud, 400 en W4 y 200 en la vida de Pong. Una mirada, IC del 97.5 %, regla 9. Lectura en
`experiments/exp_forma.py`; resultados en `results/forma/informe.json`. Metadato: 2026-12-27.

| Medida | Forma | Default 0.3.0 | Mejora, IC 97.5 % | |
|---|---|---|---|---|
| CartPole después de los desafíos nuevos | **0.803** | 0.011 | +0.791 [0.760, 0.823] | gana |
| Examen final, CartPole | **0.861** | 0.795 | +0.066 [0.015, 0.118] | gana |
| Energía de aprender en las visitas | **5.7** | 18.1 | 12.4 [11.8, 13.0] | gana |
| Calle: primeros 40 al volver | **0.947** | 0.865 | +0.082 [0.067, 0.097] | gana |
| Calle: pasos hasta volver a dominar | **9 272** | 13 880 | 4 609 [3 349, 5 870] | gana |
| Calle: pasos hasta dominar el cruce | 16 730 | 18 420 | 1 686 [−171, 3 543] | no daña |
| Quietud en Pong | **0.987** | 0.975 | +0.013 [0.004, 0.021] | gana |
| Visitas, CartPole | 0.761 | 0.791 | −0.031 [−0.068, 0.007] | no daña |
| Visitas, Pong alto | 0.739 | 0.812 | −0.074 [−0.091, −0.056] | duda |
| Examen final, Pong alto | 0.758 | 0.817 | −0.059 [−0.080, −0.038] | no daña |
| W4: vida | 27 890 | 28 550 | −661 [−1 467, 144] | no daña |
| W4: anticipación | 0.943 | 0.949 | −0.006 [−0.010, −0.003] | no daña |
| Visitas, Pong bajo | 0.933 | **0.995** | −0.062 [−0.075, −0.049] | **daña** |
| Examen final, Pong bajo | 0.978 | **0.998** | −0.020 [−0.025, −0.014] | **daña** |
| Pasos hasta dominar el Pong alto | 35 460 | **24 650** | −10 810 [−15 250, −6 373] | **daña** |
| Quietud en CartPole | 0.969 | **0.990** | −0.020 [−0.024, −0.016] | **daña** |
| Pong que evoluciona: nivel | 12.1 | **13.9** | −1.8 [−2.2, −1.3] | **daña** |
| Pong que evoluciona: tasa final | 0.927 | **0.958** | −0.031 [−0.052, −0.010] | **daña** |

Dominar CartPole y el Pong bajo por primera vez queda igual. No se amplía: la única duda no puede dar vuelta seis daños.

- **El mantenimiento cuida a W4 y no arregla las visitas.** Contra las mismas ramas sin él: W4 vive 1 655 pasos más [684, 2 626] y anticipa 0.015 más; las visitas y
  los exámenes no cambian; gasta más en aprender, 5.7 contra 4.4. Sin mantenimiento, W4 queda en duda contra el default.
- **Repasar sin dormir no entra** (regla 11). Sumado a la forma gana una de 20 medidas, volver a dominar la calle, por 937 pasos [42, 1 831], y daña la energía de aprender, 10.3 contra 5.7.
- **Reconocer por lo que se ve tiene un costo que 60 pares no mostraban.** Contra las ramas solas gana las visitas de los tres desafíos, +0.172, +0.074 y +0.098, y daña la calle:
  2 141 pasos más para dominar el cruce [588, 3 693] y 1 181 más para volver [426, 1 936]. También atrasa el Pong alto 5 277 pasos [451, 10 100].
- **Parte del atraso del Pong alto ya estaba en las ramas solas:** 7 419 pasos [3 476, 11 360] de los 12 700 de las ramas que reconocen; con más vidas, menos (más abajo).

**De dónde sale el daño** (diagnóstico, sin criterio preinscrito; `experiments/diag_forma.py`, resultados en `results/forma/diag_causa.json`). La hipótesis era que las ramas pierden el tiempo
en que no aprenden, por descansar y buscar, y lo que tiran al empezar desde una copia vieja. **Se sostiene en parte, y no por igual en las dos formas.**

| En el Pong alto, hasta dominarlo, 200 vidas | Ramas solas | Reconocen al fallar | Con mantenimiento |
|---|---|---|---|
| Atraso contra el default 0.3.0, pasos | 7 419 | 12 700 | 10 810 |
| Pasos sin cambiar pesos: en reposo o probando lo guardado | 1 061 | 5 091 | 3 273 |
| Atraso si se descuentan | 6 358 [2 431, 10 280] | 7 605 [2 975, 12 230] | 7 538 [3 405, 11 670] |
| Búsquedas, y veces que vuelve a empezar a aprender | 1.2 y 1.3 | 6.0 y 3.0 | 5.0 y 3.1 |

- **El tiempo quieto explica 14 % del atraso de las ramas solas y 40 % del de las que reconocen al fallar.** Buscar cinco veces más es lo que las distingue. Las vidas largas tienen más
  ocasiones de buscar, así que la cuenta de búsquedas no mide cuánto atrasan.
- **Desde dónde aprende importa.** Con ramas solas, 142 vidas parten de la copia del Pong bajo completo y dominan en 29 750 pasos; las 22 que parten de la de CartPole tardan unos 42 000. No es un
  experimento: lo que lleva a una u otra puede importar por sí mismo.
- **El Pong que evoluciona lo arruina reconocer al fallar, y no tener ramas ni descansar.** 40 vidas de diseño por pieza, contra el default 0.3.0: reconociendo, −1.40 niveles [−2.33, −0.47]; con ramas
  solas, +0.73 [0.03, 1.42]; solo con la suficiencia, +0.58 [−0.12, 1.27].
- **Que descansar atrase el Pong alto no está demostrado.** En la secuencia el default sigue 10 000 pasos entrenando en el Pong bajo mientras la otra red descansa. 200 vidas de diseño solo con los dos Pong, contra el
  default sin sueño: con esos pasos, la suficiencia tarda 2 269 más [−1 116, 5 654]; sin ellos, 127 menos [−2 943, 2 690]. Con ramas solas, 1 710 [−2 524, 5 944] y 404 [−3 381, 4 188].
- **El atraso de las ramas solas es más chico de lo que dio esta tanda.** En otros 200 pares nuevos de la misma secuencia, de la medición en curso en `agent/ver`, fue de 1 213 pasos [−3 491, 5 918].
  Las dos juntas, 400 pares: 4 316 [1 242, 7 390]. Reconociendo al fallar, 9 700 [6 215, 13 185]. Juntarlas se decidió después de verlas, así que es una lectura exploratoria.

**Notar al ver, sin esperar los fallos: gana la vida de desafíos y pierde W4** (`ramas=dict(reconoce="ver")`; criterios en `experiments/ver_criterios.json`, 61dd054b; lectura en
`experiments/exp_ver.py`; resultados en `results/ver/`). Cada rama sabe qué es normal ver en lo suyo. Si lo que se ve sale de eso y es lo normal de otra, la red prueba esa, y los fallos deciden si queda. Contra
el default 0.3.0, semillas nuevas, IC del 97.5 %, una mirada por mundo. Metadato: 2026-12-27.

| La vida entera de la secuencia, 200 pares | Notar al ver | Default 0.3.0 | Diferencia |
|---|---|---|---|
| Pasos hasta dominar las cinco fases | **72 730** | 87 150 | −14 420 [−20 310, −8 517] |
| Acierto en toda la vida | **0.815** | 0.797 | +0.018 [0.006, 0.030] |
| Lo que sabe al final, media de los tres | 0.881 | 0.892 | −0.011 [−0.029, 0.007] |
| Gasto de aprender | **38** | 83 | −44 [−47, −42] |
| Fallos en las doce visitas | 80 | **68** | +12 [6, 17] |

| Los otros mundos | Notar al ver | Default 0.3.0 | Mejora |
|---|---|---|---|
| Calle, 400 pares: dominar el cruce, y volver | **13 840 y 8 014** | 17 640 y 14 070 | 3 807 [1 331, 6 284] y 6 056 [4 347, 7 764] |
| Quietud en Pong, 100 pares | **0.995** | 0.978 | +0.017 [0.012, 0.022] |
| Quietud en CartPole, 200 pares | 0.982 | **0.989** | −0.007 [−0.010, −0.005] |
| Pong que evoluciona, nivel, 100 pares | 13.8 | 13.7 | +0.06 [−0.49, 0.61] |
| Espejo, volver a dominar, 100 pares | 17 230 | 18 920 | 1 687 [−3 727, 7 100] |
| **W4, vida, 200 pares** | 25 240 | **28 560** | **−3 322 [−4 552, −2 092]** |
| W4, anticipación | 0.921 | **0.949** | −0.028 [−0.033, −0.022] |

- **No entra sola: en W4 vive 12 % menos.** Lo demás del balance está a favor.
- **La regla con que se lee cambió después de ver parte de los datos.** El criterio preinscrito la daba por refutada; la regla 13 de
  [2.5](#25-plan-de-investigación-por-etapas), posterior, manda mirar el balance. La tabla de la vida entera es, entonces, una lectura que no estaba preinscrita.
- **Lo que quedó refutado es la explicación, «dos situaciones que se ven parecidas no la engañan».** En el espejo cambia de rama por lo que ve en el 90 % de las vidas, 15 veces por vida, y vuelve a
  dominar 6 770 pasos después que las ramas solas [2 323, 11 220]. Lo que se ve depende también de cómo juega la red. En la calle cambia en el 13 % de las vidas y en la quietud en el 3 y el 9 %.
- **Reconocer al fallar buscaba de más:** contra esa forma, el Pong alto se domina 9 509 pasos antes [4 368, 14 650] y las tres visitas ganan entre 0.033 y 0.038.

**Cuánto cuesta notar.** De lo que pierde en las visitas a Pong bajo, 2.4 % de las pelotas, un tercio es la primera pelota tras el cambio. No es un costo inevitable. Con un control que ve el
mundo sin red, la primera pelota llega a los 43 pasos y actuar al azar los primeros 15 no la pierde nunca; y comparar lo visto con la media de cada juego acierta de cuál se trata en 5 pasos el 95 % de las veces.
La red tardaba 82 pasos porque espera que su media de 100 pasos salga de lo normal.

**En medición, sobre la 0.4.0** (`experiments/recuerdos_criterios.json`): notar por contraste con las otras guardadas (`contrasta=True`), que en piloto baja la primera pelota perdida del 41 al 5 % de las visitas, y
seguir mejorando lo guardado con lo que practica.

**Reposo atento: lo nuevo despierta a la que ya sabía** (`suficiencia=dict(despierta="sin_pago")`; `experiments/exp_atento.py`, criterios en `experiments/atento_criterios.json`; en medición).
La suficiencia lee los fallos en la energía. Donde no hay energía que contar no hay fallos, y una red en reposo no aprendía nada de lo nuevo. Diagnóstico, 3 vidas: tras saber Pong bajo, 4 000 imágenes de
MNIST dividido no abrieron ningún evento de aprendizaje, y acertaba entre 0.16 y 0.39, con cuatro clases. La 0.4.0 no tiene el problema, porque no descansa. La pieza suma lo que el error de anticipación pasa de lo
habitual en la misma rama, y despierta si la suma llega al doble de lo más que había llegado en lo suyo. Entonces recuerda, y si nada guardado es de esto aprende en una copia.

- **Pendiente: despertar por sorpresa también donde hay energía** (`despierta="siempre"`, construida y sin medir). Con `sin_pago`, en un mundo con energía algo nuevo que todavía no costó nada no la despierta: espera
  a fallar. Esa no es la forma final. Se eligió primero porque donde hay energía la red es bit a bit la misma, y las mediciones hechas siguen valiendo. Falta comparar las dos, y contar cuántas veces la otra
  despierta donde nada cambió.
- **El núcleo en Rust no tiene mundos sin energía.** Con energía da lo mismo que la referencia en Python; el camino sin energía está escrito y ninguna prueba lo recorre. La medición es en Python.

**Limitaciones.** Dos juegos y una variante de uno: nada fuera de los juegos. El injerto y las ramas se midieron en la misma secuencia. Salvo donde se
dice, el default es el que no duerme (la forma completa se midió contra el 0.3.0, que duerme); las enmiendas 4 y 6 usan semillas distintas y sus columnas no se comparan entre sí. Son decenas de medidas: una sola que apenas se separa de cero pesa poco.

**La ganancia viene de recordar la rama correcta** (29 pares, IC 97.5 %). Después de los desafíos nuevos acierta en CartPole 0.799; con ramas elegidas al azar,
0.273, diferencia 0.525 [0.351, 0.700]; y un default con tantas sinapsis como ocho ramas, 0.037, diferencia 0.762 [0.694, 0.830].

### 6.37 Capas que pagan: la vuelta del error que aprende

**Tres capas superan a una ancha con las mismas sinapsis en símbolos, imágenes y voz, en una sola pasada y muestra por muestra; y en W4 la misma
pieza, con las dos ocultas del default, anticipa mejor y vive más.** Agregar capas empeoraba a la red vigente porque el error de la salida pierde la
dirección al bajar por matrices fijas al azar. Se corrige si las conexiones de vuelta aprenden con el mismo producto local que las de ida, y si las ocultas nacen en
columna. La vuelta que aprende está en el default desde la 0.4.0; nacer en columna está apagado, con tests (`CerebroTasas(profundidad={})`, `bioelastic/dendritas/profunda.py`). En los juegos sin exploración gana en CartPole, Pong y Atrapar y daña Acrobot; **con la exploración corregida gana en Acrobot, MountainCar, CartPole y Pong y no daña ninguno**.
Las dos juntas, sin nacer en columna, son el default desde la versión 0.4.0. Criterios en `experiments/capas_criterios.json`, `results/mundo/criterios_necesidad_cap.json`,
`experiments/capas_juegos_criterios.json` y `capas_juegos_sus_criterios.json`; bancos en `experiments/bancos_capas.py`, `pila_capas.py` y `exp_capas.py`, y W4 en `w4_capas.py`; resultados
en `results/capas/`. Medido con el motor en Rust, igual bit a bit a la referencia. Metadato: 2026-12-27.

**Resultado en los bancos** (100 semillas nuevas, 60 000 muestras, una pasada; acierto en línea en el último quinto; mismas sinapsis de ida salvo la
de 4 veces; la tasa de cada condición, elegida en 4 semillas piloto).

| Red | `arbol` | `habla` | `cifras` |
|---|---|---|---|
| Regla vigente, ancha | 0.611 | 0.679 | 0.677 |
| Regla vigente, tres capas | 0.457 | 0.604 | 0.620 |
| Vuelta que aprende, ancha | 0.743 | 0.693 | 0.704 |
| Lo mismo con 4 veces las sinapsis | 0.765 | 0.703 | 0.736 |
| **La forma, tres capas** | **0.958** | **0.792** | **0.735** |
| La forma, cuatro capas | 0.934 | 0.774 | 0.717 |
| Sin nacer en columna, tres capas | 0.883 | 0.751 | 0.723 |
| Con la vuelta fija, tres capas | 0.538 | 0.669 | 0.648 |
| La forma y anticipar la capa de abajo | 0.961 | 0.740 | 0.732 |
| Retropropagación, ancha y tres capas | 0.741 y 0.907 | 0.702 y 0.807 | 0.714 y 0.750 |
| Con velocidad por modo: regla vigente, ancha | 0.690 | 0.692 | 0.735 |
| Con velocidad por modo: vuelta que aprende, ancha | 0.750 | 0.742 | 0.761 |
| **Con velocidad por modo: la forma, tres capas** | **1.000** | **0.820** | **0.813** |
| Con velocidad por modo: sin nacer en columna | 0.991 | 0.803 | 0.799 |

- **La profundidad paga en los tres.** La forma contra la ancha: +0.215 [0.199, 0.231], +0.099 [0.094, 0.105] y +0.030 [0.026, 0.035]. Con la velocidad por
  modo: +0.250 [0.230, 0.270], +0.078 [0.074, 0.083] y +0.052 [0.049, 0.056].
- **La energía.** La ancha con 4 veces las sinapsis gasta más al aprender y pierde en `arbol` y `habla`; en `cifras` no hay diferencia demostrada
  (−0.002 [−0.006, 0.003]). Por inferencia la forma gasta más spikes que la ancha: 764 contra 140, 1 225 contra 675 y 1 073 contra 794. Entre
  un 2 y un 22 % del gasto de la forma con velocidad por modo sobra sin discusión: es el de unidades que disparan más de la mitad del tiempo, que se pueden
  cambiar por su espejo sin cambiar lo que la red calcula (4 semillas piloto). Cuánto del resto hace falta está preinscrito
  (`experiments/capas_energia_criterios.json`).
- **Contra la retropropagación:** +0.051 en `arbol` y −0.015 en los otros dos.
- **Cuatro capas rinden menos que tres** con las mismas sinapsis, en los tres bancos.
- **Es la dirección del error, y también su tamaño** (`arbol`, 4 semillas piloto). Con la dirección de la vuelta que aprende y la norma de la fija, 0.813; al
  revés, 0.479; la forma, 0.976, y la vuelta fija, 0.541.
- **Estabilidad.** La cota de la norma del circuito lateral no actuó en ninguna corrida, y a lo sumo el 1.3 % de las unidades de la forma con velocidad por modo queda constante.

**Resultado en W4** (1 000 vidas nuevas por brazo, pareadas; cada brazo con la tasa que eligió su piloto).

| Brazo | Tasa | Vida media | Llegan al horizonte | Anticipación | Energía de aprender por paso |
|---|---|---|---|---|---|
| Default, 32 y 32 | 0.3 | 28 468 | 86 % | 0.950 | 4.89 × 10⁻⁴ |
| Con la vuelta que aprende | 0.1 | 29 859 | 98 % | 0.968 | 4.34 × 10⁻⁴ |
| **La forma, 32 y 32** | 0.1 | **29 907** | 99 % | **0.972** | 4.21 × 10⁻⁴ |
| Tres ocultas de 24, sin la forma | 0.3 | 22 363 | 47 % | 0.870 | 6.06 × 10⁻⁴ |
| La forma, tres ocultas de 24 | 0.1 | 29 264 | 94 % | 0.957 | 5.28 × 10⁻⁴ |

- **La forma contra el default:** anticipación +0.022 [0.021, 0.023] y vida +1 439 pasos [1 144, 1 735]. Casi todo lo da la vuelta que aprende.
- **Acá la mejora viene de la regla y no de más capas:** son las mismas dos ocultas de 32 del default, que ahora reciben el error con la dirección correcta.
- **Tres ocultas chicas rinden menos que dos.** W4 pide un solo nivel de conjunción: no mide profundidad.

**Resultado en los juegos, sin exploración** (vidas nuevas y pareadas contra el default; las tasas son las de W4, sin calibrar en ningún juego).

| Juego | Medida | Vidas | Default | Vuelta que aprende | La forma, 32 y 32 |
|---|---|---|---|---|---|
| CartPole | retorno al final | 200 | 440 | **475** | **466** |
| Pong que evoluciona | nivel | 100 | 13.6 | **14.9** | **15.0** |
| Pong, dificultad fija | tasa de golpe al final | 100 | 0.947 | **0.985** | 0.968 |
| Atrapar | retorno al final | 100 | 0.952 | **0.980** | 0.972 |
| MountainCar | retorno al final | 100 | −198 | −200 | −200 |
| Acrobot | retorno al final | 60 | **−206** | −466 | −480 |

En negrita, lo que difiere con el IC entero de un lado. MountainCar no juzga: casi nadie llega a la cima sin explorar.

**La forma daña Acrobot, y el camino es el crítico.** La vuelta que aprende pierde 260 de retorno [206, 314]. En piloto, 20 vidas, sin exploración y con la tasa 0.1:

| Red | Vidas que aprenden | Retorno al final |
|---|---|---|
| Vuelta que aprende | 3 de 20 | −439 |
| **Vuelta que aprende, el crítico lee solo la entrada** | **20 de 20** | **−99** |
| Vuelta que aprende, el actor lee solo la entrada | 0 de 20 | −499 |
| Default | 16 de 20 | −180 |
| Default, el crítico lee solo la entrada | 20 de 20 | −95 |

- **Coincide con [6.34](#634-velocidad-por-modo-y-tasa-por-separado-qué-quitó-cada-cambio):** las ocultas en el crítico frenan la exploración. Con la vuelta que aprende las ocultas cambian cerca del doble cada
  1 000 pasos (3 semillas), pero que ese cambio sea la causa no está demostrado: en 6.34, congelar la corteza no alcanzaba.
- **No es la tasa ni la temperatura.** Con la tasa 0.3 el retorno queda en −459 (10 semillas). Las dos redes eligen casi al azar en los primeros 20 000 pasos, y subir la temperatura empeora: aprenden 0 de 20.

**La vuelta y la exploración, dos por dos** (`experiments/capas_juegos_sus_criterios.json`; semillas nuevas y pareadas, 60 vidas en Acrobot, MountainCar y Atrapar y 100 en
CartPole y Pong). Las redes con la vuelta usan la tasa 0.1 en todos los juegos, la que eligió la piloto de W4; las otras, la 0.3 del default. Exploración: la corregida de
[6.35](#635-el-silencio-de-la-vida-explorar-solo-cuando-nada-de-lo-que-pasa-enseña).

| Juego y medida | Default | Vuelta | Exploración | **Las dos** | Las dos contra el default |
|---|---|---|---|---|---|
| Acrobot, retorno al final | −188.5 | −472.8 | −101.1 | **−96.0** | +92.4 [49.3, 135.6] |
| MountainCar, retorno al final | −198.5 | −200.0 | −176.1 | **−166.7** | +31.9 [24.1, 39.7] |
| CartPole, retorno al final | 443.2 | 467.2 | 432.5 | **474.6** | +31.4 [21.1, 41.8] |
| Pong que evoluciona, nivel | 14.03 | 14.86 | 14.05 | **15.12** | +1.09 [0.71, 1.47] |
| Pong, tasa de golpe al final | 0.979 | 0.984 | 0.961 | **0.986** | +0.007 [0.001, 0.014] |
| Atrapar, retorno al final | 0.965 | 0.974 | 0.960 | 0.979 | +0.015 [−0.002, 0.031] |

- **Se necesitan entre sí.** La vuelta sola daña Acrobot. La exploración sola daña la tasa de golpe de Pong (−0.017 [−0.033, −0.001]). Juntas no dañan nada, y su efecto supera la suma en
  Acrobot, MountainCar, CartPole y la tasa de Pong. Las dos contra la exploración sola ganan en los cinco juegos.
- **Dos necesidades distintas.** Para la red, la exploración hace falta en MountainCar: ni la vuelta ni el crítico de la entrada lo destraban. Para la vuelta, hace falta en Acrobot, y ahí también alcanza con que el crítico
  lea solo la entrada (−95.7).
- **El gasto no sube:** por paso, igual o menor que el del default en cuatro juegos (0.0007 contra 0.0009 en CartPole) y 0.0011 contra 0.0010 en MountainCar.
- **Lo que no entra.** Nacer en columna no suma sobre las dos y pierde en CartPole (−9.8 [−19.1, −0.4]). El crítico de la entrada, sumado a las dos, no gana en ninguno y daña MountainCar (−12.2 [−17.5, −6.8]).
- **Una predicción refutada.** Se había escrito que ese crítico perdería en Pong, porque el valor depende de la pelota contra la paleta y una lectura lineal de la entrada no puede formar esa relación. No
  perdió: solo, sube el nivel +0.37 [0.02, 0.72]; con la vuelta, queda igual que las dos.
- **En la vida de desafíos también** (100 vidas nuevas por guion; [6.36](#636-una-vida-de-desafíos-olvidar-descansar-y-recordar-antes-de-aprender)). Con varios juegos en una sola vida, las dos dominan cada fase en 36 % menos pasos que el default (−31 420 [−37 870, −24 980]), y al
  final saben más de lo que ya habían visto (0.861 contra 0.823; en las visitas, 0.898 contra 0.859). En la calle que cambia, 31 % menos (−20 250 [−27 610, −12 890]) y sin diferencia demostrada en lo que saben. Lo da la vuelta: sola rinde igual.
  Sumarles el crítico de la entrada mejora lo que sabe en la calle (+0.024 [0.011, 0.036]) y en las visitas (+0.017 [0.006, 0.027]): queda como candidata para cuando MountainCar no lo pague.

**La versión 0.4.0: la vuelta que aprende y la exploración corregida son el default** (metadato: 2026-12-27). Las dos juntas, sin nacer en columna, contra la 0.3.0 entera,
con semillas nuevas y pareadas y los criterios escritos antes (`experiments/version04_criterios.json`, IC del 97 %; vidas en `results/capas/version04/`).

| Mundo y medida | Pares | 0.3.0 | 0.4.0 | Diferencia | Contra la exploración con la tasa 0.1, sin la vuelta | Contra la mejor versión más vieja |
|---|---|---|---|---|---|---|
| W4, pasos vividos | 1 000 | 28 499 | **29 837** | +1 338 [+1 001, +1 675] | +4 973 [+4 426, +5 520] | +1 104 [+784, +1 424] (`sin_sueno`) |
| W4, anticipación | 1 000 | 0.950 | **0.968** | +0.018 [+0.016, +0.019] | +0.052 [+0.049, +0.055] | +0.017 [+0.016, +0.018] (`sin_sueno`) |
| W4, acierto con reglas nuevas | 1 000 | 0.868 | **0.909** | +0.041 [+0.035, +0.047] | +0.120 [+0.113, +0.127] | +0.034 [+0.028, +0.040] (`sin_sueno`) |
| Pong que evoluciona, nivel | 400 | 13.97 | **14.95** | +0.98 [+0.73, +1.23] | +0.96 [+0.73, +1.20] | +0.55 [+0.27, +0.82] (`h3c_sin_modos`) |
| Pong, tasa de golpe al final | 400 | 0.961 | **0.984** | +0.023 [+0.014, +0.032] | +0.034 [+0.023, +0.045] | +0.028 [+0.018, +0.038] (`sin_sueno`) |
| Pong, golpes por peloteo en la sesión corta | 400 | 1.31 | **1.77** | +0.46 [+0.34, +0.58] | +0.67 [+0.56, +0.78] | +0.43 [+0.31, +0.55] (`sin_sueno`) |
| CartPole, retorno al final | 200 | 435.4 | **475.5** | +40.2 [+31.3, +49.1] | +51.0 [+41.1, +61.0] | +36.2 [+27.2, +45.2] (`sin_sueno`) |
| Atrapar, retorno al final | 200 | 0.949 | **0.962** | +0.013 [−0.007, +0.033] | +0.003 [−0.014, +0.020] | +0.010 [−0.010, +0.030] (`sin_sueno`) |
| Atrapar, retorno medio de la vida | 200 | 0.819 | **0.881** | +0.062 [+0.039, +0.085] | +0.050 [+0.029, +0.070] | +0.050 [+0.026, +0.073] (`sin_sueno`) |
| Acrobot, retorno al final | 100 | −208.2 | **−95.0** | +113.3 [+74.0, +152.6] | +6.6 [+4.1, +9.0] | +6.6 [−3.2, +16.3] (`h3c_sin_modos`) |
| MountainCar, retorno al final | 100 | −198.4 | **−172.6** | +25.8 [+19.4, +32.1] | +5.0 [−1.7, +11.6] | +18.7 [+11.8, +25.7] (`h3c_sin_modos`) |
| MNIST dividido, acierto final, tasa del banco | 20 | 81.5 | **84.7** | +3.2 [+1.6, +4.8] | — | — |
| MNIST dividido, acierto final, tasa del cerebro | 20 | 87.9 | **87.0** | −0.9 [−2.0, +0.3] | — | — |

- **La tasa es una sola: 0.1 en todos los mundos.** La eligió la piloto de W4 y ningún juego la calibra; la 0.3.0 usaba 0.3, también una sola. La mejora no es de la tasa: con la exploración y la
  tasa 0.1 pero sin la vuelta, en W4 vive 4 973 pasos menos que con ella y anticipa peor que la 0.3.0.
- **Contra las versiones más viejas tampoco pierde nada.** En cada juego se eligió la mejor de las tres en estas mismas vidas; en W4 se tomó la que ya figuraba como mejor, `sin_sueno`. Elegirla con los mismos datos es una vara a favor de ellas. En Acrobot y Atrapar no hay diferencia demostrada al final.
- **Lo que cuesta.** Tres pérdidas demostradas, ninguna en lo que la red logra al final:
  - *MountainCar:* gasta 10 % más por paso, y compra llegar a la cima.
  - *Pong:* gasta 1 % más.
  - *MNIST dividido con la tasa única:* el acierto en línea, mientras aprende, baja de 0.911 a 0.887 (−0.024 [−0.026, −0.022]). Con la tasa calibrada sube de 0.576 a 0.707 (+0.131 [0.100, 0.161]).
- **Lo que ahorra por paso:** CartPole 21 %, Acrobot 15 %, Atrapar 12 % y W4 11 %.
- **En los bancos externos no hay acción,** así que solo juega la vuelta. En el MNIST dividido gana con la tasa calibrada en el banco, 0.03 para las dos redes, y
  queda sin diferencia demostrada con la tasa única de cada cerebro. Esa tasa única les sirve más a las dos: 87.9 y 87.0 contra 81.5 y 84.7.
  La calibración se hace sin sueño, y ahí elige una tasa demasiado baja para una red que duerme. Tampoco en este banco hace falta una tasa propia.
- **Decide el balance** (regla 13 de [2.5](#25-plan-de-investigación-por-etapas)): gana en W4, Pong, CartPole, Acrobot, MountainCar y la vida de desafíos; en Atrapar aprende antes y empata al final; en el MNIST dividido gana o empata según la tasa. No pierde rendimiento en ninguno.
- **Videos** en `results/version04/videos/`, con `experiments/videos_v04.py`: la comparación, las cuatro ventanas de la vida y su evolución, en Pong, CartPole, Acrobot y MountainCar.
- **Lo que sigue: más capas en los desafíos.** La vuelta sostiene tres capas en los bancos; falta saber si lo hace en una vida con varios juegos. Está preinscrito, con el control de una red más ancha con las mismas sinapsis y otro con la vuelta fija
  (`experiments/desafios_profundidad_criterios.json`).
- **Falta** medir los dos MNIST permutados y Breakout. Están preinscritos y en curso, y se informan aparte.

**Sin la ráfaga de base** ([6.38](#638-qué-es-necesario-auditoría-del-default)) la forma sirve igual: la ráfaga solo cambia el cálculo cuando recorta, y recorta a lo sumo el 4 % de las señales de una oculta. En 100
vidas piloto de W4, anticipación 0.974 sin ella y 0.973 con ella, y 40 % menos de energía al aprender.

**Qué parte hace falta** (regla 11 de [2.5](#25-plan-de-investigación-por-etapas)). La vuelta que aprende, sí: sin ella la forma pierde 0.420, 0.123 y 0.086. Nacer
en columna gana en los tres bancos y cumple el criterio preinscrito, pero con la velocidad por modo suma poco (+0.017 en `habla`, +0.014 en `cifras`, +0.004 de
anticipación en W4 y nada demostrado en vida), menos que el margen de la regla 9. La decide la prueba con 4 y 6 capas, en curso. Otra prueba, preinscrita, pregunta cuándo conviene agregar una capa: problemas de
2 a 5 niveles contra redes de 1 a 5 ocultas con las mismas sinapsis (`experiments/capas_niveles_criterios.json`). Las vueltas, anticipar la capa de abajo y una cuarta capa con
las mismas sinapsis no suman a la forma y no entran.

Lo que sigue es cómo se llegó: la literatura, el diagnóstico y las piloto.

**Lo que se leyó** (regla 7 de [2.5](#25-plan-de-investigación-por-etapas)). Solo trabajos abiertos y leídos en parte o enteros.

| Trabajo | Capas y datos | Qué dio la profundidad | Pasadas | Local | En línea |
|---|---|---|---|---|---|
| [SoftHebb](https://arxiv.org/abs/2209.11883), hebbiano sin error | 3 convolucionales, CIFAR-10 | 71.1 % con una y 80.3 % con tres. Completas, sin convolución: 43.9 % con una y 32.9 % con dos | 1, más 50 de la lectura | Sí, con pesos compartidos | Las capas sí; la lectura no |
| [CLAPP](https://arxiv.org/abs/2010.08262), cada capa predice | 6, STL-10 | Sube hasta la quinta, 73.6 %; el mismo objetivo con retropropagación, 80.3 % | 300 | Sí | La regla sí; se promedia en lotes de 32 |
| [LPL](https://www.nature.com/articles/s41593-023-01460-y), cada capa predice | VGG-11 | Sube hasta la sexta, 63.2 %. Sin el término hebbiano o sin decorrelar, colapsa | 800 | Sí | No |
| [Errores locales por capa](https://arxiv.org/abs/1711.06756) | 5, CIFAR-10 | 39.3, 71.5, 80.6, 82.3 y 81.9 % por capa; alineación por feedback, 79.1 %; retropropagación, 87.5 % | 100 | Sí, con etiqueta en cada capa | No |
| [Codificación predictiva](https://arxiv.org/abs/2506.23800) | 5 a 18, CIFAR-10 | Empeora: 88.0 % con 5, 76.2 % con 10 y 15.6 % con 18. Corregida, 93.3 % con 10 | No visto | Sí, con muchas iteraciones | No |
| [μPC](https://arxiv.org/abs/2505.13124) | 8 a 128 con atajos, MNIST | Se entrena estable a toda profundidad; no muestra que más capas acierten más | 1 a 15 | Casi: escala global | No visto |
| [Kolen-Pollack](https://arxiv.org/abs/1904.05391), vuelta que aprende | ResNet-18, ImageNet | Error de 29.2 %, contra 30.1 % de retropropagación y 97.4 % de la vuelta fija al azar | Decenas | Sí | No |
| [Propagación dual](https://arxiv.org/abs/2302.01228) con esa vuelta | VGG-16, CIFAR-10 | 91.8 %, contra 92.3 % de retropropagación. En ImageNet 32 x 32 no funcionó | 130 | Sí | No |
| [Ráfagas](https://www.biorxiv.org/content/10.1101/2020.03.30.015511.full.pdf) | Convolucional, CIFAR-10 | 20.1 % de error con la vuelta que aprende; fija, mucho peor | 400 | Sí | No |
| [Aprendizaje profundo en línea](https://arxiv.org/abs/1711.03705), retropropagación | 2 a 20, 5 millones de muestras | Error de 0.294 con 2, 0.268 con 8 y 0.287 con 20: la llana gana al principio y la profunda después | 1 | No | Sí |
| [Recurrencia](https://pmc.ncbi.nlm.nih.gov/articles/PMC7556458), 8 vueltas | 7 etapas, ImageNet | 64.4 %, contra 62.7 % de una más profunda con los mismos parámetros | 90 | No | No |

Tres lecturas. Lo que separa a las reglas locales que escalan de las que no es la vuelta: la fija al azar se cae en redes profundas y
la que aprende casi iguala a la retropropagación. Que cada capa prediga funciona con cientos de pasadas, convolución y vistas del mismo
objeto. Y ninguno muestra una regla local, en línea y de una sola pasada en la que las capas paguen a igual número de sinapsis.

**Qué banco sirve.** Tiene que ganar la retropropagación con tres capas contra una ancha con las mismas sinapsis, en una pasada.

- **CIFAR en grises no sirve a igual capacidad** (piloto, 1 semilla). Una pasada: 0.411 con tres capas y 0.419 con la ancha. Cuatro
  pasadas con vistas nuevas: 0.493 y 0.487. La ventaja de tres capas de [6.1.5](#615-etapa-3-crédito-entre-capas) es contra una capa con cinco veces menos
  sinapsis (50 176 contra 280 576): mezcla profundidad con capacidad. Falta confirmarlo con más semillas.
- **Los dígitos hablados sueltos tampoco:** 0.952 la ancha y 0.925 tres capas.
- **Sí sirve anticipar un símbolo que depende de otros por niveles**, con una tabla propia en cada nodo: es la conjunción del mundo,
  repetida. Tres bancos: `arbol`, con 8 símbolos y 3 niveles; `cifras`, con 4 cifras manuscritas, y `habla`, con 4 palabras habladas, y 2 niveles.

**Diagnóstico en `arbol`** (40 000 muestras, una pasada, 3 semillas piloto, unas 10 500 sinapsis en todos los casos, sin velocidad por modo;
la mejor de dos tasas).

| Regla | 1 capa | 2 capas | 3 capas | 4 capas | Coseno del cambio de cada capa con el exacto, 3 capas | Se lee la raíz en cada capa, 3 capas |
|---|---|---|---|---|---|---|
| Ocultas fijas al azar | 0.411 | 0.363 | 0.332 | 0.307 | — | 0.40 / 0.39 / 0.38 |
| Red vigente | 0.593 | 0.494 | 0.437 | 0.400 | 0.26 / 0.34 / 0.11 | 0.45 / 0.49 / 0.52 |
| **La forma** | 0.735 | **0.884** | **0.859** | 0.826 | 0.88 / 0.86 / 0.79 | 0.62 / 0.77 / 0.91 |
| Retropropagación, sin nacer en columna | 0.730 | 0.839 | 0.764 | 0.661 | 1 | 0.58 / 0.74 / 0.85 |

- **El crédito llega con la dirección equivocada.** Con la vuelta que aprende, el coseno pasa de 0.11–0.34 a 0.79–0.88.
- **La saturación no es el problema:** la forma satura más (0.62 a 0.73 de las respuestas) que la red vigente (0.32 a 0.66), y
  casi ninguna unidad queda constante. Son códigos binarios que informan.
- **La dimensión baja con la capa en las dos,** de 21 a 8 y de 19 a 6. Lo que cambia es qué conserva: en la forma, cada capa lee mejor el nivel que sigue.
- **Más capas no es siempre mejor.** Con 10 500 sinapsis y 40 000 muestras, dos o tres rinden más que cuatro.

**La forma.** Dos piezas, sin etiqueta de tarea ni historia guardada:

1. **La vuelta aprende** ([Kolen y Pollack, en Akrout et al. 2019](https://arxiv.org/abs/1904.05391)). La sinapsis que baja cambia lo mismo que la que sube
   entre las mismas dos neuronas. Con tres capas, sin nada más, iguala a la retropropagación (piloto: 0.968 y 0.951 a las 80 000 muestras).
2. **Las ocultas nacen en columna:** cada unidad recibe una sinapsis fuerte de su par de abajo y le devuelve otra, más un azar chico. Con seis
   capas, el acierto al final pasa de 0.43 a 0.74 (piloto, 2 semillas).

Vale igual despierta, dormida y en el repaso. Con ramas, la vuelta es parte de lo que se guarda (`sinapsis_vivas`). Cada sinapsis de la vuelta
que cambia se cobra. Con la velocidad por modo se suman: 0.905 a las 20 000 muestras, contra 0.575 de la regla del default con tres capas y 0.781 de la ancha con la
vuelta que aprende.

**Los tres puntos que guían la línea** («Lo que sigue», 19), en las piloto, 2 o 3 semillas:

| Punto | Lectura de las piloto |
|---|---|
| Varias capas | Es lo que más aporta. Ni con cuatro veces las sinapsis la ancha la alcanza en `arbol` (0.851 contra 0.928) ni en `habla` (0.629 contra 0.694); en `cifras` empatan (0.687 contra 0.694) |
| Varias vueltas por las mismas capas | Una capa con cuatro vueltas supera por poco a la ancha en `arbol` y empata en los otros; sumadas a tres capas no agregan. La red puede decidir cuántas: si para cuando su salida cambia menos de 0.1, usa 2.5 a 2.7 de 4 y no pierde acierto |
| Cada capa anticipa la actividad de la de abajo | Contradicho en esta forma. Sola no supera a las ocultas al azar. Sumada con peso chico es neutra y gasta más; con peso 1 daña. Tampoco ayuda donde debería: con la consecuencia en 1 de cada 10 muestras baja de 0.405 a 0.360 en `cifras` |

- **Por qué falla anticipar la de abajo.** Lo que aprende es a copiar. En `arbol` las hojas son independientes y no hay nada que anticipar en
  ellas; en `cifras` y `habla` lo que más varía de la entrada no es lo que decide el resultado. Es la misma causa de fondo de
  [6.1.2](#612-fase-4-aprendizaje-predictivo-por-capa-y-campos-receptivos-locales): allá el objetivo propio de cada capa colapsó la tercera en LPL. Lo que evita
  copiar es que el error venga de la consecuencia, y eso pide una vuelta que lo traiga con sentido.
- **Qué queda de esa idea.** La vía descendente que aprende, pero lleva lo que falló y no la actividad; y la segunda forma, que sigue.

**Segunda forma del tercer punto: anticipar lo que viene.** Cada oculta anticipa, con lo que sabe ahora, el estado *siguiente* de la capa de
abajo, y aprende de ese error cuando llega. Está apagada, con tests (`profundidad={"siguiente": w}`), y sin medir; criterios en
`experiments/capas_tiempo_criterios.json`.

- **Cómo evita copiar.** El estado de ahora no es el blanco. Pero el que viene también se puede copiar si el mundo cambia despacio, o si parte de
  lo que se ve es memoria de lo anterior. Por eso la capa de abajo se anticipa primero sola, con sinapsis laterales que nacen en «sigue igual», y a la de arriba le
  llega solo lo que esa no pudo. Lo que una capa anticipa no cambia a la de abajo, así que ninguna gana volviéndose constante.
- **Dónde se mide.** En flujos con tiempo: `relato`, en el que lo que viene y la consecuencia dependen de los mismos nodos; `relato_ajeno`, en el que no
  comparten nada, para ver el daño; y `ventanas`, palabras habladas por partes. La consecuencia llega en 1 de cada 10 pasos.
- **Piloto previa** (`relato`, 2 semillas, 20 000 pasos): 0.388 sin la pieza y 0.406 con ella. Sin descontar lo que la de abajo anticipa sola,
  0.356; con el estado de un momento cualquiera, 0.259. Con peso 1 daña (0.334). Es una diferencia chica y no confirma nada.

**Tamaño.** Con tres niveles, tres capas ya llegan a 0.97 y no queda lugar para más. La prueba que sigue suma un nivel, 300 000 muestras y de 4 a 6 capas de 64 y 128,
contra la ancha y contra tres capas con las mismas sinapsis (`experiments/capas_tamano_criterios.json`). En una piloto con 4 niveles y 1 semilla, cuatro capas de 128 dan
0.603 a las 190 000 muestras, contra 0.519 de la ancha y 0.601 de la retropropagación, y siguen subiendo.

**Costo de cómputo** (Xeon a 2.3 GHz, un hilo, muestra por muestra; el prototipo es la misma regla en Rust con instrucciones nativas).

| Red | Sinapsis de ida | numpy, 5 semillas apiladas | Prototipo en Rust |
|---|---|---|---|
| 192, tres de 64 | 20 736 | 64 µs | 13 µs |
| 192, cuatro de 128 | 74 240 | 193 µs | 42 µs |
| 192, seis de 128 | 107 008 | 277 µs | 63 µs |
| 784, cuatro de 256 | 399 000 | 999 µs | 303 µs |

Con esos números los bancos pasaron al núcleo en Rust, que reproduce la referencia bit a bit.

**Deudas.** Por inferencia, tres capas gastan más spikes que la ancha (699 contra 161 en `arbol`). Con el precio por sinapsis de W4, tres capas de 64 cambiarían unas 17 000 por paso, 0.017 de energía: por estimación, más
de lo que se gana: ahí se mide con las sinapsis del default. W4 pide un solo nivel de conjunción, así que solo dice si la pieza daña.

### 6.38 Qué es necesario: auditoría del default

**Cuatro piezas sobran solas y no se pueden sacar juntas.** Son la segunda propagación, la ráfaga de base, los modos «aprender» y «consolidado» y los sesgos. Sin las cuatro la red gasta 63 a 72 % menos, vive más en W4 y termina igual en
los juegos, pero aprende más tarde: domina CartPole 1 917 pasos después y el Pong alto 10 060 después. Las causas son dos: sin sesgos se atrasa CartPole, y gastar menos atrasa
los desafíos: con la reserva llena, acertar casi no premia. **El default no cambia.** Hacen falta las trazas, el crítico, el premio por progreso, el período crítico, la compuerta, la necesidad de
energía, la norma del paso y las ocultas en el actor. La necesidad de información, la parte prospectiva del hambre, la modulación por emoción y las entradas no sensoriales quedan: no está demostrado que sobren. La regla 11 de [2.5](#25-plan-de-investigación-por-etapas) pide que cada función
del default haga falta, y que se pruebe sacándola. Antes de medir, de 27 funciones y partes, 6 tenían la necesidad demostrada en la red vigente, 6 contra un default que
ya no es, y 15 nunca se habían probado sacándolas. Dos de esas 15 no hacen nada por el aprendizaje, por construcción, y son una parte grande del
gasto. Criterios en `experiments/necesaria_criterios.json`; banco en `experiments/exp_necesaria.py`; cada pieza se saca con
`CerebroTasas(sin=("pieza",))`, con genes o con los argumentos que ya había; tests en `tests/test_necesaria.py`. Con nada sacado, el default es
el mismo bit a bit. Metadato: 2026-12-27.

**Qué se tomó como red vigente.** La 0.3.0, y también la 0.2.0, que es la misma sin sueño: en W4 y en Pong el sueño no cambió la vida, la anticipación ni el
nivel en más del 10 % ([6.26](#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)).

**A. Necesidad demostrada en la red vigente.**

| Función | Para qué está | Qué se pierde al sacarla | Dónde |
|---|---|---|---|
| Ocultas que aprenden, con la vuelta fija al azar | Rasgos para anticipar y actuar | Pong: el criterio llega en 34 725 pasos contra 18 900 (100 pares), y −1.4 niveles de 14 [−2.3, −0.5] (30 pares) | [6.19](#619-pong-banco-de-vida-real) |
| Ocultas en la lectura del actor y del crítico, juntas | Que la acción use lo aprendido | Pong, 10 pares: 11 500 pasos de atraso [6 498, 16 502]. Cada una por separado, nunca | [6.19](#619-pong-banco-de-vida-real) |
| Velocidad por modo, las tres capas juntas | Que los modos fuertes no tapen a los débiles | W4, 40 pares: −14 134 pasos de vida [−17 748, −10 519] y −0.165 de anticipación. Por capa, nunca | [6.34](#634-velocidad-por-modo-y-tasa-por-separado-qué-quitó-cada-cambio) |
| Tasa 0.3 en lugar de 0.1 | Un valor, no una función | W4, 40 pares: −4 832 pasos [−8 166, −1 497] | [6.34](#634-velocidad-por-modo-y-tasa-por-separado-qué-quitó-cada-cambio) |
| Sueño de episodios, entero | No olvidar | Bancos: −41.2, −20.4 y −16.2 puntos. Ninguna parte por separado | [6.26](#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba) |
| Actor que aprende del premio | Actuar | No se sacó: sin él, en los juegos nada elige el acto. El control al azar acierta 0.44 en Pong, contra 0.965 | [6.19](#619-pong-banco-de-vida-real) |

**B. Demostrada solo contra un default viejo.**

| Función | Para qué está | Última vez que se sacó, y contra qué | Qué dio |
|---|---|---|---|
| Salida en log-odds | Desaprender lo saturado | [6.12](#612-error-de-salida-en-el-dominio-log-odds-prueba-formal): W4, 272 pares, tasa 0.1 y sin modos | +7 592 pasos y +0.187. Volver a la de ráfagas no simplifica la red |
| Compuerta g3, entera | Gastar menos | [6.17](#617-la-etapa-4-con-la-salida-en-log-odds-la-compuerta-en-w4): W4, 272 pares, sin modos. El chequeo con el default está preinscrito y sin correr | 30 % menos de energía de aprender y −0.016 de anticipación |
| Necesidad de información en g3 | Aprender donde el error es grande | [6.2.6](#626-necesidad-3-confirmación-del-cerebro-y-compuerta-por-defecto): W2, 33 pares, salida de ráfagas | Sin ella, −0.057 de anticipación contra aprender siempre |
| Parte prospectiva del hambre | Aprender antes de la escasez | 6.2.6, sin compararlas entre sí | Solo el hambre de ahora: −3 966 pasos contra aprender siempre |
| Período crítico | No perder el primer tercio de la vida | [6.2.9](#629-necesidad-6-período-crítico-y-salida-de-la-etapa-4): W2, con otras semillas que la prueba sin él; nunca pareado | La pérdida inicial pasa de −0.066 a 0.000 |
| Prioridad del repaso | Repasar lo más débil | [6.13](#613-sueño-con-repaso-generativo-etapa-5-sexta-prueba): 3 semillas piloto, con otro hipocampo | De 0.758 a 0.848 |

**C. Nunca probadas sacándolas.** El gasto es la parte de los spikes de la red, de vidas ya medidas.

| Función | Para qué está | Qué se sabe hoy | Gasto |
|---|---|---|---|
| Segunda propagación al aprender | Volver a activar la entrada anterior cuando llega el símbolo | Repite cuentas ya hechas: ningún peso cambia entre percibir y aprender. Sin ella, los pesos salen iguales bit a bit (test) | 29 % en W4, 28 % en CartPole, 33 % en Pong y 43 % en MountainCar |
| Ráfaga de base (pb 0.5) en las ocultas | Llevar el signo de la enseñanza | Solo se distingue de la alineación por feedback si recorta, y no recorta: 0 de 1.6 millones de valores en cuatro juegos, con un máximo de 0.38 sobre 0.5, y en ningún evento de W4 con el default de 6.12 ([8.1](#81-trabajo-en-curso)) | 60 % de cada spike que se cobra por las unidades |
| Segunda oculta | Combinar lo combinado | Con la regla vigente, dos ocultas dan 0.494 y una con las mismas sinapsis 0.593, en 3 piloto fuera del cerebro (rama `agent/capas`) | 35 a 53 % de percibir |
| Necesidad de energía en g3 | Aprender con hambre | En Pong es mayor que 0 en el 99.7 % de los pasos ([6.30](#630-modo-de-bajo-consumo-la-deuda-baja-la-actividad-de-las-ocultas)): deja a la compuerta sin función. Contradice la regla 10 | Mantiene abierto el aprendizaje, hasta el 41 % |
| Circuito lateral, por capa | Ver arriba | Nada por capa | 8 a 15 % |
| Modos «aprender» y «consolidado», con histéresis | Abrir del todo cuando hay mucho por aprender | Se superponen con el período crítico: los dos abren al nacer | — |
| Temperatura por emoción | Explorar cuando va mal | En una vida corta de W4 y de CartPole queda entre 0.44 y 0.52, contra 0.5 fija. En redes maduras de Pong, fija en 0.5 da 47 errores contra 51 ([6.24](#624-regulación-compuerta-de-la-acción-y-temperatura-por-la-tendencia)) | 0 |
| Ganancia de la plasticidad por la activación | Aprender más de lo intenso | Multiplica por 1.0 a 1.3; en Breakout, hasta 1.8 | 0 |
| Premio por progreso al aprender | Curiosidad | Existe solo en el agente de W4. En los juegos el progreso no dio señal ([6.29](#629-curiosidad-por-progreso-al-aprender-y-el-valor-de-lo-desconocido)) | 0 |
| Trazas TD(λ) | Crédito demorado | Nada | 0 |
| Crítico | Predecir el valor | Nada entero. Si no lee las ocultas, 4 de 10 vidas llegan a la cima de MountainCar, contra 0 (6.34) | 0 |
| Sesgos | Umbral propio de cada unidad | Nada | Sin cobrar |
| Hambre y constante en la lectura | Actuar distinto con hambre | Nada | 0 |
| Paso dividido por la norma de la percepción | Que el actor y el crítico no diverjan | Se agregó por una divergencia en el aprendiz mínimo | 0 |
| Partes del sueño: contextos, índice con separación y refutación, histéresis y ratos seguros | No mezclar memorias, no repasar lo que cambió, no oscilar, no dormir en riesgo | Entraron juntas. Se habitúa en el 12 % de las vidas de W4 y el control de realidad está apagado | Sondas 7 %, repaso 3 % |

**Fuera de la cuenta.** Tres protecciones que no son funciones: la cota de la norma lateral, que en el default no actúa nunca, el recorte del error de TD y la
resolución de la sinapsis. Y los instintos del agente de W4, que son del mundo digital: ahí el miedo, el asco, lo social y la cultura no se
encienden, así que W4 no puede juzgarlos (regla 6).

**Lo que la red hace y el mundo no cobra.** El giro dentado del hipocampo activa 16 de 512 unidades por evento de aprendizaje. Con el conteo de siempre serían unos
224 spikes por paso en W4, 2.2 × 10⁻⁴ de energía. La capa rala fija, que es la misma pieza en otro lugar, sí se cobró: 3.2 × 10⁻⁴
le costaron 3 624 pasos de vida, y por eso quedó fuera ([6.20](#620-capa-rala-fija-en-el-cerebro-prueba-formal)). La no inferioridad del sueño en W4 se midió sin ese
costo. Tampoco se cobran guardar un episodio ni cambiar los sesgos.

**La prueba.** Cada condición es el default sin una pieza, pareada por semilla con el default corrido de nuevo.

- **Qué se demuestra.** Una pieza *sobra* si en todos sus mundos el IC excluye una pérdida del 10 % en lo que se aprende, en la rapidez y en el gasto.
  *Hace falta* si alguna de esas medidas pierde el 10 % o más con el IC entero del lado malo. Si no, faltan vidas: se amplía una vez, y con duda la pieza queda.
- **Cerca del techo manda el error** (regla 9). En las proporciones la pérdida que importa es el menor de dos cortes: el 10 % del acierto o que la parte que
  falla crezca la mitad. En la anticipación de W4 son 0.024; en la tasa final de Pong, 0.020.
- **Mundos.** W4 y CartPole; Pong, donde el crédito demorado, las ocultas o la deuda pesan; los bancos, solo para el sueño.
- **Tamaño.** 100 pares en W4, 60 en CartPole, 90 en Pong, 20 y 5 en los bancos. Si no se pierde nada, la probabilidad de demostrarlo es de 0.94 a 1 por
  medida, y al ampliar, 0.99 o más. La sesión de Pong y su rapidez no se resuelven con ningún tamaño razonable. La tasa final de Pong, con el corte del error,
  pide unas 310 vidas, porque unas pocas quedan trabadas: se resuelve una sola vez, en la red reducida. En las tres, un daño demostrado cuenta y la duda no traba.
- **Semillas.** Piloto desde la 15000, 10 pares, que solo eligen la tasa de la condición sin trazas y ordenan; medición desde la 16000. Tres miradas como máximo,
  con IC del 97.8 %; la primera, de 20 pares, solo puede decir que la pieza hace falta.
- **De a pares.** Las que hacen lo mismo se sacan primero juntas: si juntas sobran, no hace falta probarlas solas. Son la temperatura con la ganancia, el
  período crítico con los modos de g3, las trazas con el crítico y las dos necesidades de g3.
- **Al final, la red reducida.** Todas las que sobran, sacadas a la vez, contra el default, con semillas nuevas y en seis mundos y dos bancos. Varias pérdidas chicas pueden
  sumar una que importe: se informa la suma, y si llega al margen es daño. En cada mundo se compara además con la mejor versión anterior.
- **Lo que deja aprovechar** (regla 12). Una capa o una parte de la memoria no se da por sobrante hasta medir si ayuda en un problema distinto («Lo que sigue», 23).

**Orden y costo,** en horas de un procesador. El default compartido suma 3.6, y las piloto 3.2.

| Tanda | Qué se saca | Horas | Qué espera |
|---|---|---|---|
| 1 | Segunda propagación, ráfaga de base, emoción, progreso, trazas y crítico | 14 a 24 | Nada |
| 2 | Período crítico, modos, las dos necesidades y la compuerta entera | 7 a 11 | Nada; se repite si entra la suficiencia, que decide lo mismo |
| 3 | Sesgos, entradas no sensoriales y norma del paso | 3 | Nada |
| 4 | Segunda oculta, circuito lateral por capa y salida | 11 | La línea de capas: si la vuelta aprende, dos ocultas pasan de empeorar a mejorar |
| 5 | Ocultas en el actor y en el crítico, por separado | 6 | La versión nueva, que ya incluye el crítico de la entrada |
| 6 | Partes del sueño. Los contextos, también en CartPole, donde hacen crecer la memoria; en Pong no crece | 5 | La línea que estudia si hace falta dormir |
| — | Red reducida, con la mejor versión anterior y 320 vidas de Pong con dificultad fija | 22 | Todas |

**La vara para dar por sobrante** (enmienda 2, escrita después de leer las tandas 1 y 2, y más dura que la preinscrita). *Sobra* pide, además de excluir la pérdida que importa,
no tener ninguna pérdida demostrada en ninguna medida: el margen del 10 % veta una pieza que entra, no da por sobrante una que se nota al sacarla. Con una pérdida demostrada menor, la pieza *queda*. Con unas
13 medidas por pieza, una inocua queda por azar cerca de 1 de cada 10 veces: el error va para el lado de conservar. Con esta vara cambiaron dos veredictos, el de la emoción y el de la energía.

**Resultados, tandas 1 a 3.** Sin la pieza menos el default, IC del 97.8 %. Entera: 100 pares en W4, 60 en CartPole y 90 en Pong. Corta: 20 en cada uno. Ninguna necesitó la ampliación.

| Se saca | Mirada | Lo que decide | Veredicto |
|---|---|---|---|
| Segunda propagación al aprender | entera | Gasto por paso: −29 % en W4, −32 % en CartPole, −35 % en Pong. Vida +2 214 [689, 3 739]; anticipación +0.013 [0.004, 0.021]; Pong −0.08 niveles [−0.57, 0.41] | **sobra**, y sin ella vive más |
| Segunda propagación y ráfaga de base | entera | Gasto: −64 %, −67 % y −67 %. Vida +2 362 [869, 3 854]; anticipación +0.012 [0.004, 0.020]; CartPole −1.5 [−11.9, 8.8]; Pong −0.34 niveles [−0.81, 0.12] | **sobran las dos** |
| Temperatura y ganancia por emoción | entera | Vida +399 [−1 652, 2 451]; CartPole −19.6 [−38.6, −0.5], un 4.7 %, y llega 2 358 pasos antes [1 592, 3 125]; Pong −0.39 niveles [−0.94, 0.17] | pérdida menor; después, **quedan** (abajo) |
| Premio por progreso al aprender | corta | Vida −3 696 [−7 223, −169]; anticipación −0.043 [−0.062, −0.023] | **hace falta** |
| Trazas TD(λ) | corta | CartPole −217.6 de 422.4 [−261.2, −174.1]; sesión de Pong −0.45 [−0.84, −0.06] y 7 750 pasos de atraso [2 986, 12 510]. En W4, nada | **hacen falta** |
| Crítico | corta | CartPole −167.0 de 422.4 [−220.1, −114.0]. En W4 no se demuestra pérdida | **hace falta** |
| Período crítico y modos de g3 | entera | Anticipación del primer tercio −0.041 [−0.062, −0.020] | **hace falta** al menos uno |
| Período crítico | entera | Anticipación del primer tercio −0.033 [−0.052, −0.014]; CartPole −14.9 [−27.7, −2.2]. Gasta 9 % menos en W4 | **hace falta** |
| Modos «aprender» y «consolidado» | entera | Anticipación −0.005 [−0.011, 0.002]; CartPole −0.2 [−3.7, 3.2]; gasto −4 % en W4 y −3 % en CartPole | **sobran** |
| Necesidad de energía en la compuerta | entera | CartPole llega 437 pasos después [24, 849], un 2.4 %; Pong −0.18 niveles [−0.69, 0.33]. Gasto: −19 %, −29 % y −34 % | pérdida menor; después, **hace falta** (abajo) |
| Necesidad de información en la compuerta | entera | Vida +898 [−928, 2 724]; anticipación 0.000 [−0.008, 0.008]; CartPole +2.2 [−1.9, 6.3]. Gasto: −8 % y −17 % | sobraba; después, **queda** (abajo) |
| Las dos necesidades | corta | Vida −18 330 de 28 189 [−22 550, −14 110]; anticipación −0.125 [−0.156, −0.094] | **hace falta** al menos una |
| La compuerta entera: aprender siempre | corta | Gasto: +34 % en W4 [28, 39] y +38 % en CartPole [31, 46]. Anticipación +0.010 [0.001, 0.020] | **hace falta**, por el gasto |
| Sesgos | entera | Anticipación +0.013 [0.005, 0.021]; vida +1 208 [−386, 2 801]; CartPole −5.8 [−23.2, 11.6] | **sobran**, y sin ellos anticipa mejor |
| Hambre y constante en la lectura | entera | Solo CartPole: −15.6 [−32.9, 1.7], margen 41.5 | sobraban en CartPole; después, **quedan** (abajo) |
| Norma del paso | entera | CartPole llega 2 628 pasos después [1 505, 3 751], un 15 %; termina igual | **hace falta**, por la rapidez |

- **El riesgo previsto no se cumplió.** Gastar un tercio de los spikes no hizo jugar peor a la red en ninguna medida que decide.
- **Lo que no se resuelve acá.** La sesión de Pong y su rapidez quedan en duda sin las dos primeras piezas, y sin emoción, la rapidez. La tasa final de Pong queda en duda
  sin la segunda propagación (−0.003 [−0.032, 0.025], margen 0.018) y sin emoción (+0.001 [−0.022, 0.024]); sin las dos primeras no se pierde (+0.014 [−0.004, 0.032]).
- **Las dos necesidades se cubren entre sí en W4.** Sacar una casi no se nota y sacar las dos cuesta el 65 % de la vida.
- **El período crítico es lo que hace falta del par;** los modos con histéresis no agregan nada.

**Medir en el mundo de su función** (enmienda 3, escrita antes de correr estas vidas). Una pieza no sale sin medirse donde su función se usa: aprender con hambre, volver a aprender y explorar cuando va mal se midieron en la vida
de desafíos ([6.36](#636-una-vida-de-desafíos-olvidar-descansar-y-recordar-antes-de-aprender)), con el default que duerme, 100 pares por guion y 200 con duda. Y una pérdida menor que el margen se confirma con pares nuevos en esa sola medida, y decide el
resultado nuevo.

| Se saca | Pares nuevos | Pasos hasta dominar la calle cruzada (default, 18 378) | Otros mundos | Veredicto |
|---|---|---|---|---|
| Necesidad de energía | CartPole, 200: 503 pasos después [197, 808], se confirma | **+5 769 [1 391, 10 150]** | En la secuencia ninguna pérdida, y gasta 47 % menos en aprender | **hace falta** |
| Necesidad de información | — | +788 [−1 881, 3 457], margen 1 838 | Secuencia: ninguna pérdida; Pong alto 3 152 pasos antes [−1 560, 7 865] | **queda**, en duda |
| Parte prospectiva del hambre | CartPole, 200: ninguna pérdida | +233 [−2 167, 2 633] | W4: vida −132 [−2 131, 1 867], y 17 % menos de gasto | **queda**, en duda |
| Temperatura y ganancia por emoción | CartPole, 200: retorno −1.2 [−10.2, 7.7], no se confirma | +3 309 [−1 078, 7 695] | Secuencia: en duda en Pong bajo y alto | **quedan**, en duda |
| Modos «aprender» y «consolidado» | — | −808 [−3 165, 1 550] | Secuencia: Pong alto 8 045 pasos antes [2 317, 13 770] | **sobran** |
| Hambre y constante en la lectura | CartPole, 120 en total: −9.1 [−19.4, 1.2] | sin medir | Pong: sesión +0.80 [0.51, 1.09] sobre 1.24. Acrobot, 100: +17.7 [−23.7, 59.1], margen 17.3. MountainCar: gasta 1.6 % más, y 1.3 % más en los pares nuevos | **quedan** |

- **La necesidad de energía es el caso que justifica la regla.** En W4, CartPole y Pong sacarla ahorra un tercio y casi no se nota. Donde el desafío cambia de sentido, sin ella la red tarda un 31 % más en reaprender.
- **Una tensión abierta con la regla 10** de [2.5](#25-plan-de-investigación-por-etapas), que pide que la energía baja, por sí sola, no abra el aprendizaje. Al cruzarse la calle, la red falla, deja de cobrar y le baja la energía: el hambre avisa del fallo, aunque tarde
  y mezclada con el gasto. La pregunta es si lo que hace falta es la energía o una señal de que está fallando. La prueba que las separa: sacar la energía de la compuerta con la señal de fallo de la suficiencia
  encendida, y medir la misma calle. Si con esa señal la pérdida desaparece, la energía sale.
- **Temperatura y ganancia por separado** no pierden nada en W4, CartPole y Pong, pero no se midieron en la vida de desafíos, donde las dos juntas quedaron en duda. No salen.
- **Las entradas no sensoriales estorban en la sesión de Pong** y no está demostrado que sobren en Acrobot. Idea para después de la 0.4.0: sacar el hambre y la constante solo de la lectura del actor y del crítico,
  y dejar el hambre donde regula cuánto se aprende.
- **Ocultas en el actor** (tanda 5, solo esta). Sin ellas Pong pierde 2.1 niveles de 13.95 [1.2, 3.0], 0.095 de tasa final [0.065, 0.125] y 45 000 pasos [17 145, 72 855], con 20 pares: **hacen falta**. En Acrobot, una piloto de `agent/capas`
  da 0 y 5 vidas de 20 que cumplen sin ellas. El crítico que lee solo la entrada se mide en esa rama y acá no se toca.
- **Lo que queda en duda** pide más de 200 pares en la calle: el desvío pareado de los pasos hasta dominarla es de unos 14 000 a 27 000 pasos.

**La red reducida: daña.** El default 0.3.0 sin las cuatro, sacadas a la vez, contra el default, con semillas nuevas, una mirada e IC del 97.8 %.

| Mundo | n | Medida | Default | Diferencia [IC 97.8 %] | |
|---|---|---|---|---|---|
| CartPole | 40 | Pasos hasta el umbral | 16 381 | **+1 917 [231, 3 602]** | daña |
| | | Retorno final | 405.9 | +2.7 [−12.3, 17.7] | no pierde |
| Vida de desafíos | 60 | Pasos hasta dominar el Pong alto | 27 819 | **+10 060 [2 180, 17 944]** | daña |
| | | CartPole / Pong bajo | 9 167 / 28 002 | −282 [−1 386, 821] / +1 476 [−3 517, 6 470] | no pierde / en duda |
| | | Acierto en las visitas | 0.862 | +0.019 [−0.007, 0.046] | no pierde |
| Calle | 60 | Pasos hasta dominar la calle cruzada | 18 129 | +5 801 [−1 773, 13 375] | en duda |
| W4 | 136 | Vida | 28 587 | **+1 385 [454, 2 315]** | mejora |
| | | Anticipación | 0.949 | **+0.005 [0.001, 0.009]** | mejora |
| Pong que evoluciona | 90 | Nivel final | 13.71 | −0.26 [−0.95, 0.44] | no pierde |
| Pong con dificultad fija | 320 | Tasa final | 0.962 | +0.007 [−0.005, 0.020] | no pierde |
| Acrobot | 30 | Retorno final | −220.8 | **+99.9 [6.0, 193.8]** | mejora |
| MountainCar | 40 | Retorno final | −200.0 | 0.0 [0.0, 0.0] | las dos en el piso |

- **Para esto era la prueba conjunta.** Ninguna de las cuatro perdía nada sola, y la suma de sus pérdidas medias tampoco lo anunciaba: 7.6 de un margen de 41.5 en CartPole.
- **Lo que cambia es la velocidad, no el final.** El gasto por paso baja entre 63 % (MountainCar) y 72 % (Pong con dificultad fija).
- **Contra la mejor versión anterior** de cada mundo: en Pong queda 1.14 niveles por debajo de la de salida de ráfagas sin modos [0.38, 1.91], menos que el margen de 1.46, y el default de hoy ya estaba 0.9 por debajo en esas semillas; en W4 vive 1 327
  pasos más que sin sueño [473, 2 181]. En CartPole y MountainCar no hay diferencia demostrada.
- **Desvíos.** Se leyó sin Breakout, decidido antes de mirar: pide unos 1 400 pares y corre una sola vez, con la versión que quede. Los bancos externos no se corrieron porque ninguna de las cuatro piezas existe en su red.
- **La 0.4.0 se mide aparte,** con y sin las cuatro (`experiments/necesaria_v04_criterios.json`, preinscrita y sin correr): cambia la regla de las ocultas, donde actúan la ráfaga y los sesgos.

**Los dos atrasos tienen causas distintas** (enmiendas 5 y 6, escritas antes de correr). 200 pares nuevos en CartPole y 200 en la vida de desafíos, IC del 97.8 %, contra el default. *Paga igual* es la red reducida con cada spike y cada sinapsis más
caros, 2.5 y 2.7 veces, para que gaste lo mismo que el default: saca las piezas y deja la economía. El multiplicador se fijó en 10 semillas piloto mirando solo el gasto.

| Red | CartPole, pasos hasta el umbral (17 524) | Pong alto, pasos hasta dominar (28 697) | Los tres desafíos (63 552) | Gasto en CartPole |
|---|---|---|---|---|
| Reducida | **+741 [165, 1 318]** | **+9 810 [5 060, 14 560]** | **+13 390 [7 603, 19 170]** | −67 % |
| Reducida, paga igual | **+943 [271, 1 616]** | −1 540 [−5 894, 2 815] | −980 [−6 364, 4 404] | igual |
| Con los sesgos devueltos | −479 [−1 029, 71] | **+8 832 [4 027, 13 640]** | **+13 720 [8 009, 19 430]** | −68 % |
| Con la ráfaga devuelta | **+1 103 [561, 1 646]** | **+6 478 [1 714, 11 240]** | **+6 870 [1 239, 12 500]** | −32 % |
| Con sesgos y ráfaga devueltos | +270 [−248, 788] | +3 893 [−488, 8 275] | +2 317 [−2 831, 7 465] | −34 % |

- **El atraso en los desafíos es la economía.** Pagando lo mismo desaparece: 11 350 pasos menos que la reducida en el Pong alto [6 924, 15 775]. El hambre actúa por dos vías: abre la compuerta de la corteza y hace que
  acertar premie al actor. La medición sobre la 0.4.0, abajo, dice que pesa más la segunda.
- **El atraso en CartPole son los sesgos.** Devolverlos lo borra, 1 220 pasos menos que la reducida [696, 1 745], y pagar igual no (202 pasos más [−384, 788]). Solos no se notaba: +321 [−839, 1 481]. Hacen falta cuando salen las otras tres.
- **La predicción que salía de ahí se cumplió,** con otros 200 pares nuevos por mundo. Sin segunda propagación, ráfaga ni modos, con los sesgos y pagando lo mismo, no queda ningún atraso demostrado: CartPole +287 pasos [−190, 764], Pong alto −2 255
  [−6 704, 2 194] y los tres desafíos −704 [−6 231, 4 823]. CartPole termina 11.5 puntos más arriba [2.6, 20.3]. Hace la misma tarea con un 63 a 64 % menos de spikes y sinapsis. Es un diagnóstico y no una red para adoptar: el precio es del mundo.
- **Lo que se puede sacar hoy, sin tocar nada más:** por la regla fijada, la segunda propagación y los modos. Ahorra 34 % en CartPole y no tiene pérdida demostrada, pero el Pong alto queda en duda y se eligió entre tres redes con estos mismos datos: falta medirla
  entera.

**El balance de la red reducida** (regla 13 de [2.5](#25-plan-de-investigación-por-etapas)), contra la vigente y en orden de prioridad.

| | Red reducida | Vigente | |
|---|---|---|---|
| Cuánto tarda en dominar todo: los tres desafíos, 200 pares | 76 940 pasos | 63 552 | **21 % más lenta** |
| Lo mismo en CartPole / Pong fijo | 18 265 / 18 258 | 17 524 / 18 750 | 4 % más lenta / empate |
| Cuánto acierta: visitas de los desafíos / anticipación en W4 | 0.878 / 0.953 | 0.874 / 0.949 | empate / mejor |
| Cuánto vive en W4 | 29 972 | 28 587 | 5 % más |
| Cuánto conserva: examen final de los desafíos | 0.889 | 0.881 | empate |
| Cuánto gasta | 0.28 a 0.37 | 1 | 63 a 72 % menos |

La red reducida no reemplaza a la vigente: aprende más lento, y eso pesa más que el ahorro. Pero lo que la atrasa en los desafíos no es la falta de una pieza, así que el ahorro podría recuperarse.

**Abrir la compuerta por el fallo no alcanza** (preinscrito en `experiments/fallo_criterios.json`; banco en `experiments/exp_fallo.py`). La pregunta era si el atraso venía de que la compuerta de la corteza mide hambre y no fallo. Se midió sobre la 0.4.0, con 200 vidas por
brazo e IC del 97.5 %. *Reducida* es la 0.4.0 sin segunda propagación, ráfaga ni modos, con los sesgos. *Por fallo* agrega la suficiencia y la compuerta siempre abierta: aprende en cada paso mientras lo que sabe no alcanza, y nada cuando alcanza.

| | 0.3.0 | 0.4.0 | Reducida | Con suficiencia | Por fallo |
|---|---|---|---|---|---|
| Pasos hasta dominar las cinco fases | 83 423 | **59 182** | 78 309 | 75 520 | 73 376 |
| Pasos hasta dominar la calle cruzada | 17 364 | **9 167** | 15 051 | 13 965 | 11 129 |
| CartPole, pasos hasta el umbral | **17 463** | 27 387 | 26 442 | 26 442 | 25 685 |
| CartPole, retorno final | 411.3 | **449.7** | 439.3 | 439.3 | 429.9 |
| Acierto en las visitas | 0.873 | **0.897** | 0.882 | 0.882 | 0.881 |
| Energía de aprender en la secuencia, por paso (10⁻⁴) | 4.90 | 4.38 | 1.56 | **1.49** | 3.14 |

- **La suficiencia sola no lo arregla,** como se predijo: tarda 16 340 pasos más que la 0.4.0 [12 550, 20 120]. Solo cierra la compuerta cuando la red ya sabe; mientras no sabe, la sigue abriendo el hambre.
- **La compuerta por fallo tampoco, y eso refuta la predicción.** Recupera 4 933 pasos en la secuencia [318, 9 547] y 3 922 en la calle [1 533, 6 311], y sigue atrasada: 14 190 [10 040, 18 350] y 1 962 [236, 3 688]. La etapa 2, que dependía de esto, no se corrió.
- **La causa es el premio.** El premio del actor es lo que baja el impulso de energía. Con la reserva llena, acertar no premia ([6.30](#630-modo-de-bajo-consumo-la-deuda-baja-la-actividad-de-las-ocultas)). En 10 vidas piloto de Pong, descriptivo:

| Pong, 50 000 pasos | Premio medio por acierto | Aciertos casi sin premio | Pasos con la reserva llena |
|---|---|---|---|
| 0.4.0 | 6.69 | 2 % | 2 % |
| Reducida | 1.24 | 64 % | 48 % |
| Reducida, paga igual | 6.83 | 3 % | 2 % |
| Reducida, compuerta por fallo | 1.26 | 54 % | 44 % |

- **Qué cambia.** La red aprende a actuar porque pasa hambre: la que gasta menos vive mejor y aprende más despacio. Mientras el premio salga del hambre, ahorrar cuesta aprendizaje. La pieza que falta es la del punto 24 de [Lo que sigue](#lo-que-sigue): que acertar
  o fallar en el propio desafío premie aparte de la energía. La prueba que lo refutaría: que con ese premio la reducida siga atrasada.
- **Contra la 0.3.0** la reducida empata en la secuencia (5 114 pasos menos [−452, 10 680]) y en la calle, termina CartPole 28 puntos más arriba y llega 8 980 pasos después a su umbral, con un tercio de la energía de aprender.
  La vara es la 0.4.0, que ya es la vigente.
- **La 0.4.0 llega más tarde al umbral de CartPole** que la 0.3.0, 9 924 pasos [9 159, 10 690], y termina 38.4 puntos más arriba [31.4, 45.4].

**Cómo se corrió.** Todo con el núcleo en Rust ([4.6](#46-la-vida-entera-en-rust)). Antes se comprobó, contra la referencia en Python y bit a bit, que da la misma vida en las 51 combinaciones de mundo y
condición de las tandas 1 a 3, el default incluido, con tres vidas cada una: 10 000 pasos en CartPole y W4, y 55 000, 15 000 y 15 000 en Pong. Las 420 vidas de la piloto se repitieron enteras y dieron igual. Las piezas de la enmienda 3 se
compararon además en la calle, con topes cortos, y en MountainCar y Acrobot; la red reducida, en seis mundos; y las versiones anteriores, en el mundo donde se usan.

**Riesgo previsto.** Gastar menos no es inocuo: con la energía gratis el default pierde 3.4 niveles en Pong (6.30), porque el premio es salir del hambre. La
primera tanda puede dar la misma regla de aprendizaje y una red que juega peor. Si pasa, lo que hace falta es el hambre y no la cuenta repetida.

**Limitaciones.** Los desvíos con que se calculó el tamaño son de piezas que no dañan; una condición más variable va a pedir la ampliación. La temperatura y la ganancia se leyeron
en una vida corta por mundo. Una pieza puede hacer falta en un mundo que no está en la batería: por eso, con duda, queda.

### 6.39 Usar lo aprendido en otro problema: de dónde sale lo común

Punto 5 del principio rector y punto 23 de «Lo que sigue». **La red actual usa lo que sabe en un problema que se ve distinto, pero solo porque el mundo le da un
rótulo común. Sin ese rótulo no transfiere nada. Una pieza que ordena lo que ve según el efecto de sus propios actos, y que separa su cuerpo de lo que se mueve por su cuenta, sí transfiere sin rótulo, de
Pong a atrapar y de atrapar a Pong, y además acelera a la recién nacida.** Lo que frenaba era otra cosa: un hábito tan seguro que castigarlo no lo cambia. Soltarlo cuando pierde más de lo que
cobra resuelve el caso que se ve igual y pide lo contrario: sobre la 0.4.0, 3 163 pasos contra 35 414. Su costo demostrado es un 1.8 % del nivel final de Pong. Todas las
piezas están apagadas. Metadato: 2026-12-27.

Criterios en `experiments/anticipo_criterios.json`, subidos antes de medir (1dc73269) con una enmienda (ef2ae6f6); banco en `experiments/exp_transferencia2.py`;
diagnósticos en `diag_transferencia.py`, `diag_trabada.py` y `diag_marco.py`; vidas en `results/transferencia/`; tests en `tests/test_transferencia.py`.
Las piezas dan lo mismo en Python y en el núcleo, bit a bit, en cadenas cortas.
En esta sección «default» es el 0.3.0, contra el que se midió; donde la base es la 0.4.0, se dice.

**Primera medición: Pong y después atrapar** (`transferencia_criterios.json`, 20 pares por condición). La red que viene de Pong acierta 0.30 al llegar contra 0.20 de la
recién nacida, y no lo domina antes. Con cada juego en sus propias líneas no hay ventaja, y tarda más: 18 850 pasos contra 8 313. En el espejo de
atrapar, que se ve igual y pide lo contrario, tarda 37 970 contra 13 740. La red con suficiencia y ramas sí nota que no le alcanza: 81 de 81 veces, con una mediana de 19 pasos.

**La causa.** Injertos entre la red que sabe y la recién nacida, con semillas de diseño: 40 con las líneas compartidas y 20 con líneas propias.

- **No es una pérdida general de plasticidad.** Cambiar solo los contadores del período crítico, los modos, el hipocampo, la emoción, el crítico o la
  energía por los de una recién nacida no acorta los pasos de forma demostrada. Cambiar todo, sí: −8 007 ± 3 667 con las líneas compartidas y −13 402 ± 6 588 con las propias
  (IC 95 %). Por separado, el actor y la corteza apuntan al mismo lado; cuánto pone cada uno no quedó resuelto.
- **Lo que ayuda y lo que estorba viajan juntos.** En los primeros 100 intentos la red vieja acierta 0.38 contra 0.22. Esa ventaja cae 0.14 al cambiarle el actor
  y 0.08 al cambiarle las ocultas: está atada a las líneas de la entrada y al código de las ocultas.
- **Lo que frena es no quedarse quieta.** En atrapar hay que ir hacia la pelota y también parar cuando está encima. De las 24 vidas del default que
  tardan más de 12 000 pasos en las llegadas medidas, entre los pasos 6 000 y 12 000 las 24 van casi siempre hacia la pelota, y con la pelota encima se quedan quietas
  entre el 0 y el 6 % de las veces: aciertan de 0.65 a 0.72 en promedio, según de dónde vengan. **Es un defecto del default, que también tienen las recién nacidas** (6 de 60). Pong enseña a no parar, y viniendo de ahí
  son 14 de 60.
- **Por qué no lo desaprende.** El actor cambia en proporción a (acto − probabilidad). Si el acto ya es seguro ese factor es 0 y el castigo no llega.
  Es la misma falla que tenía la salida de la corteza antes del error en log-odds ([6.12](#612-error-de-salida-en-el-dominio-log-odds-prueba-formal)).

**El mundo** (regla 6). Pong y después atrapar mide mal por dos motivos. Lo difícil de atrapar es lo que Pong no enseña. Y el símbolo que enseña a anticipar decía cosas
distintas: el 1 es «abajo, cerca» en Pong y «encima» en atrapar. En la prueba nueva los dos juegos dan el mismo símbolo, el lado y la distancia, y el
segundo mundo se dibuja en líneas que ningún desafío anterior encendió.

**Lo que se leyó** (regla 7). De los marcados con † se leyó solo el resumen o un extracto.

- **Pérdida de plasticidad.** Las redes profundas que aprenden sin parar terminan aprendiendo como una de pocas capas, salvo que se les renueven unidades
  ([Dohare et al. 2024](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11338828/)†); en refuerzo, varios remedios fallan y los que regeneran
  funcionan ([Juliani y Ash 2024](https://arxiv.org/abs/2405.19153)†). Acá no explica el freno.
- **Desaprender una política.** Bajo una exponencial normalizada la subida por gradiente se estanca cerca de los actos seguros
  ([Mei et al. 2020](https://proceedings.neurips.cc/paper/2020/hash/f1cf2a082126bf02de0b307778ce73a7-Abstract.html)†), y hay reglas que la corrigen con un crítico por acto
  ([Laroche y Tachet des Combes 2022](https://arxiv.org/abs/2202.07496)†). Esta red no tiene uno.
- **Qué parte transfiere.** En control continuo, llevar el crítico ayuda más que llevar el actor (0.20 y 0.06), y clonar los dos empeora
  ([Wołczyk et al. 2022](https://ar5iv.labs.arxiv.org/html/2209.13900)). Es con gradiente y memoria de repaso.
- **Esquemas.** Con un esquema previo, a las ratas les alcanza un ensayo para una asociación nueva ([Tse et al. 2007](https://pubmed.ncbi.nlm.nih.gov/17412951/)†). En un modelo, lo que
  más cambia ahí es la conexión de la entrada nueva con representaciones que ya existían
  ([McClelland 2013](https://stanford.edu/%7Ejlmcc/papers/McClellandOF_JEPGRapidNeocorticalLearning.pdf)). En otro, la ventaja
  se pierde si la lectura del acto no cae en el espacio compartido, y llegar al máximo pide cientos de problemas
  ([Goudar et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC11559441)). Los dos usan retropropagación y una respuesta correcta.
- **Marcos comunes.** En la lechuza, la vista corrige punto por punto el mapa del oído ([Hyde y Knudsen 2001](https://pmc.ncbi.nlm.nih.gov/articles/PMC6762791)): hay un
  maestro que ya usa el marco común. Con entradas que no se tocan, una red pone cantidades de contextos distintos en rectas alineadas, si
  los ve por bloques y le dicen cuál es mayor ([Sheahan et al. 2021](https://www.biorxiv.org/content/10.1101/2020.07.22.215541.full.pdf)).
  Sin maestro, la estructura del espacio se puede sacar de cómo cambia lo que se percibe con lo que se hace
  ([Philipona, O'Regan y Nadal 2003](https://doi.org/10.1162/089976603322297278)†).
- **Actuar sobre predicciones.** Un estado hecho de predicciones generaliza mejor en un laberinto ([Rafols et al. 2005](https://ijcai.org/proceedings/2005/227)†). Los rasgos
  sucesores transfieren si cambia el premio y no la dinámica ([Barreto et al. 2017](https://arxiv.org/abs/1606.05312)†).
- **Atención.** Elegir en qué dimensión fijarse acelera aprender ([Niv et al. 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4444538)†). Reparte peso entre entradas conocidas; no dice
  a qué corresponde una nueva.
- **Soltar.** Las ratas pasan a actuar al azar cuando ningún modelo de la situación sirve, y la noradrenalina sobre la corteza cingulada lo provoca. Hacerlo
  cuando sí había una regla que aprender les costó recompensa ([Tervo et al. 2014](https://cenl.ucsd.edu/labspace/JclubLabMeetings/Lindsey-Tervo-%20Behavioral%20Variability-cell-2014.pdf)).

**Las piezas.** Locales, sin aviso de tarea nueva ni etiqueta de desafío.

1. **Leer lo que anticipa** (`lee_anticipo=6`). El actor y el crítico leen además los cuatro valores que anticipa la corteza.
2. **Soltar el hábito** (`soltar=0.01`). Mientras el mundo le quita más de lo que le da y anticipa mejor que al azar, las preferencias por los actos en lo que
   está percibiendo se achican hacia la indiferencia. Si falla y no sabe anticipar, el actor no se toca: ahí lo que falta es de la corteza.
3. **El marco propio** (`marco=6`). Cada línea del ojo tiene una coordenada que nace en 0. La red la ajusta para que lo que percibe se corra −1, 0 o 1 según el acto
   que acaba de hacer. El actor lee de qué lado del centro está. No usa premio ni símbolo.

**Resultado 1: el mérito es del rótulo.** 60 semillas; 120 con el símbolo permutado, por la ampliación preinscrita. Acierto en los primeros 20 intentos de Pong visto con otras líneas, según de
dónde viene la red. «Permutado»: en el segundo mundo cada símbolo quiere decir otra cosa.

| Red | Recién nacida | De CartPole | De atrapar | De Pong | ¿Transfiere? |
|---|---|---|---|---|---|
| Default | 0.48 | 0.52 | 0.75 | 0.62 | sí |
| Lee lo que anticipa | 0.49 | 0.62 | **0.92** | **0.96** | sí |
| Lo mismo, símbolo permutado | 0.48 | 0.57 | 0.52 | 0.49 | **no** |
| Lo mismo, con una salida que no aprende | 0.46 | 0.53 | 0.76 | 0.66 | sí, como el default |
| Lee el símbolo verdadero, sin corteza | 0.54 | 0.75 | **0.99** | **0.99** | sí |
| Default con soltar, sin ningún símbolo | 0.46 | 0.45 | 0.44 | 0.43 | **no** |

- **Con el símbolo permutado la ventaja desaparece y lo sabido estorba:** en los primeros 100 intentos, 0.585 contra 0.743 de la recién nacida viniendo de atrapar (−0.158 [−0.214, −0.102]).
- **Leer el símbolo directo es mejor que leerlo a través de la corteza.** Acierta 0.99 al llegar, antes de aprender nada. La corteza no aporta a esta transferencia: solo tarda en
  volver a dar el rótulo.
- **La ventaja del default es también del rótulo.** Sin símbolo no queda nada.

**Resultado 2: sacar lo común sola.** Los mismos mundos sin ningún símbolo, 120 semillas. La corteza no tiene qué anticipar y no aprende. El control tiene los mismos rasgos con coordenadas
sorteadas al nacer.

| Primeros 20 intentos de Pong con otras líneas | Recién nacida | De CartPole | De atrapar | De Pong |
|---|---|---|---|---|
| Marco propio | 0.466 | 0.458 | **0.745** | **0.733** |
| Marco sorteado | 0.465 | 0.454 | 0.555 | 0.567 |
| Sin marco | 0.459 | 0.454 | 0.443 | 0.433 |

- **Transfiere sin que nadie le dé lo común.** Contra la recién nacida, +0.279 [0.237, 0.321] y +0.267 [0.229, 0.304]. La ventaja sobre CartPole supera a la del marco sorteado en +0.186 [0.130, 0.242] y
  +0.162 [0.107, 0.217], y también en los primeros 100 intentos, +0.090 [0.034, 0.147] y +0.082 [0.033, 0.131].
- **Qué aprende.** En las vidas miradas, los ocho sitios quedan ordenados por su altura en unos miles de pasos, en las líneas viejas y en las nuevas, y el actor aprende sobre el marco los mismos signos.
- **Acelera a la recién nacida en Pong:** 24 459 pasos contra 51 713 sin símbolo ni marco.
- **Dónde falla.** (a) En atrapar no transfiere desde ningún lado, 0.22, y aun a la recién nacida la atrasa, 13 190 pasos contra 10 963. Ahí la posición de la paleta también se ve, y en la vida
  mirada se queda con casi toda la coordenada, porque es lo que el acto mueve sin falta. No separa su cuerpo del blanco. (b) Llega sabiendo y no domina antes: viniendo de atrapar, 31 323
  pasos contra 24 459 de la recién nacida, −6 864 [−12 312, −1 416]. (c) Supone una recta y dos actos opuestos.
- **Lo que no se midió.** Que lo anticipado sea la propia entrada siguiente. Entre dos apariencias que no comparten líneas esa predicción tampoco comparte nada, así que no puede dar por sí sola un código
  común; se descartó por esa cuenta y no por un dato.

**Resultado 3: soltar el hábito.**

| Pasos hasta dominar, 60 semillas | Default | Con soltar | Menos pasos, IC 97.5 % |
|---|---|---|---|
| De atrapar a su espejo | 37 708 | **4 449** | +33 259 [30 823, 35 694] |
| De atrapar a su espejo, con otras líneas | 21 552 | **5 229** | +16 323 [11 443, 21 204] |
| De Pong a atrapar, con otras líneas | 12 421 | **5 226** | +7 195 [3 313, 11 077] |
| Recién nacida en atrapar | 8 342 | **4 598** | +3 744 [603, 6 886] |

- **El espejo le cuesta lo mismo que a una recién nacida:** 4 449 contra 4 339. Al default, 37 708 contra 7 840.
- **No daña ningún mundo medido.** Con semillas nuevas, contra el default: Pong que evoluciona (80 pares), CartPole y atrapar (40), sin daño en ninguna medida; la sesión de Pong mejora 1.49 contra 1.18 y atrapar se
  domina en 4 384 pasos contra 9 373. En W4 (136), MountainCar (40) y Acrobot (30) no cambia ni una vida con este peso, así que esos mundos no dicen nada de su valor.
- **Queda como candidata a la versión conjunta.** Falta Breakout, que corre en Python, y combinarla con las ramas: solo puede soltar una rama nueva, nunca una guardada.
- **Límite.** Necesita saber que anticipa bien. Sin símbolo no se enciende, y el espejo vuelve a los 40 000 pasos.

**Aparte: leer lo que anticipa acelera a la recién nacida, y no entra.** 40 pares por juego, 136 en W4 y 30 en Acrobot, contra el default.

| Mundo | Con la pieza | Default | |
|---|---|---|---|
| Pong, pasos hasta el criterio | **8 875** | 21 125 | gana |
| Pong, golpes por peloteo en la sesión | **9.82** | 1.29 | gana |
| atrapar, pasos | **2 548** | 6 236 | gana |
| MountainCar, vidas que cumplen | **8 de 40** | 1 de 40 | gana en el retorno final |
| Acrobot, pasos | **52 255** | 79 209 | gana |
| W4, vida y anticipación | 28 367 y 0.947 | 28 600 y 0.951 | no daña |
| **CartPole, pasos** | 28 284 | **17 853** | **daña: +58 %** |

- **También es del rótulo.** Leer el símbolo verdadero acelera más todavía a Pong (7 000) y atrapar (1 689), y en CartPole daña más: el retorno final cae de 413 a 321.
- **El daño de CartPole viene de lo que dice el símbolo.** En 5 semillas de diseño crece con el peso de la lectura, y con la salida que no aprende no aparece. En Pong el símbolo casi nombra el acto; en CartPole
  junta en cuatro grupos situaciones que piden actos distintos.

**Segunda medición: separar el cuerpo del mundo.** Criterios en `experiments/cuerpo_criterios.json`, subidos antes de medir (8688d912); banco en `experiments/exp_cuerpo.py`. Sin ningún símbolo, 120 semillas
nuevas y con la paleta a la vista en los dos juegos: a Pong se le agregan cinco sitios con la altura de la paleta, así que acá es más difícil que arriba. Todas las redes llevan soltar sin condición de anticipar
(`soltar_por="siempre"`), que no usa el símbolo.

- **La causa era el cuerpo.** Con semillas de diseño, sin la paleta a la vista el mismo marco transfiere también a atrapar, 0.55 y 0.47 contra 0.30 en los primeros 100 intentos, y acelera a la recién nacida.
- **La pieza** (`marco_por="ajeno"`). Cada línea aprende, por acto, qué línea se va a encender después; compiten entre sí las que nunca se encendieron juntas, que son los lugares de una misma cosa. Lo que ni el acto ni otra línea anuncian es ajeno. De lo
  que se ve a la vez, manda en la coordenada lo más ajeno. No hay umbral.
- **De dónde sale.** En los peces eléctricos, las células granulares llevan copias de la orden motora y una regla que debilita lo que coincide arma la imagen negativa de lo que el propio acto produce, en 5 a 15 minutos
  ([Requarth y Sawtell 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4032477)). En el cerebelo del mono, las neuronas del núcleo fastigio responden cerca de un 70 % menos al movimiento propio que al ajeno; si cambia la relación entre la orden y
  el movimiento vuelven a responder, y se apagan otra vez en unos 50 ensayos ([Brooks, Carriot y Cullen 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC6102711), dos monos). En la corteza premotora hay neuronas que siguen la probabilidad de que lo visto y lo
  sentido tengan una causa común ([Fang et al. 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6778219), dos monos; la probabilidad previa se ajusta a los datos, no se muestra cómo se aprende). Los tres dicen cómo se predice lo propio. Ninguno dice que lo que sobra sirva de
  coordenada: eso es de este proyecto.

| Primeros 100 intentos, sin símbolo | Recién nacida | Viniendo de CartPole | Viniendo de atrapar | Viniendo de Pong |
|---|---|---|---|---|
| Pong con otras líneas | 0.642 | 0.640 | **0.771**, +0.129 [0.104, 0.154] | **0.828**, +0.186 [0.161, 0.211] |
| atrapar con otras líneas | 0.281 | 0.296 | **0.458**, +0.177 [0.148, 0.206] | **0.334**, +0.053 [0.026, 0.080] |

- **Transfiere en los dos sentidos**, contra la recién nacida y contra la que viene de CartPole (la diferencia de la tabla es contra la recién nacida, IC 97.5 %).
- **La cláusula más exigente no se cumple entera.** Pedía que la ventaja sobre CartPole fuera mayor que con coordenadas sorteadas en las dos llegadas. De atrapar a Pong, sí: +0.099 [0.062, 0.136]. De Pong a atrapar, no: +0.032 [−0.002, 0.066]. Contra la
  red sin marco, +0.035 [0.009, 0.061].
- **No atrasa a la recién nacida, la acelera.** atrapar en 3 224 pasos contra 8 990 sin marco; Pong en 18 655 contra 45 390.

**Llegar sabiendo y no dominar antes: es el hábito.** La misma red con y sin soltar, 120 semillas.

| Pasos hasta dominar, con marco | Sin soltar | Con soltar | Menos pasos, IC 97.5 % | Su recién nacida, con soltar |
|---|---|---|---|---|
| De atrapar a atrapar con otras líneas | 9 898 | **3 070** | +6 829 [4 090, 9 567] | 3 224 |
| De atrapar a Pong con otras líneas | 33 452 | **21 012** | +12 441 [8 058, 16 823] | 18 655 |
| De atrapar a su espejo | 8 605 | **2 918** | | |

Soltar quita el freno. Con él, la red que viene de Pong domina Pong antes que la recién nacida (+4 526 [2 697, 6 356]), pero la que viene de atrapar todavía tarda más en Pong (−2 357 [−4 627, −87]): sabe hacia dónde ir desde el primer
intento y le cuesta aprender lo que atrapar no pide. Que soltar dañara de Pong a Pong, como parecía con 60 semillas (−3 204 pasos), no se confirmó con 120 (−24).

**Tercera medición: con ejes, para más actos y más de una dimensión.** Criterios en `experiments/ejes_criterios.json`, subidos antes de medir (99ad7cae); banco en `experiments/exp_ejes.py`. La forma final (`marco_ejes`,
`bioelastic/mundo/marco.py`) recibe del cuerpo solo qué actos se oponen, un par por eje. Lo que se sabe de una cosa pasa de un lugar a otro cuando la cosa se mueve, cada cosa es del eje al que más obedece y en cada eje manda la más ajena.
Dos bases, 120 semillas por condición y sin símbolo; todas llevan soltar.

| Primeros 100 intentos | Recién nacida | Viniendo de atrapar | Viniendo de Pong |
|---|---|---|---|
| Pong con otras líneas, base 0.3.0 | 0.704 | **0.826**, +0.123 [0.101, 0.144] | **0.851**, +0.147 [0.129, 0.165] |
| atrapar con otras líneas, base 0.3.0 | 0.312 | **0.402**, +0.089 [0.061, 0.117] | **0.387**, +0.075 [0.053, 0.096] |
| Pong con otras líneas, base 0.4.0 | 0.702 | **0.830**, +0.128 [0.105, 0.150] | **0.845**, +0.143 [0.122, 0.163] |
| atrapar con otras líneas, base 0.4.0 | 0.296 | **0.341**, +0.045 [0.016, 0.073] | **0.376**, +0.080 [0.057, 0.103] |

- **Transfiere en los dos sentidos en las dos bases**, también contra la que viene de CartPole.
- **La cláusula de las coordenadas sorteadas.** Sobre la 0.3.0 se cumple entera: de atrapar a Pong +0.054 [0.010, 0.099] y de Pong a atrapar +0.082 [0.048, 0.116]. Sobre la 0.4.0, de Pong a atrapar sí, +0.064 [0.031, 0.096], y de
  atrapar a Pong queda en el borde, +0.045 [−0.001, 0.090].
- **De atrapar a Pong ya domina antes.** 9 764 pasos contra 18 717 de la recién nacida sobre la 0.3.0, y 9 396 contra 17 414 sobre la 0.4.0. Era lo que la forma anterior no hacía. Hacia atrapar no hay ventaja en los pasos; viniendo de Pong sobre la 0.3.0
  tarda más, 4 979 contra 4 068 (−911 [−1 470, −352]).
- **No atrasa a la recién nacida.** Contra la misma red sin marco, sobre la 0.4.0: Pong en 17 414 pasos contra 45 252 y atrapar en 4 539 contra 8 551. En CartPole no hay diferencia demostrada, 20 540 contra 19 650 (−890 [−2 320, 541]).
- **Contra la forma anterior.** El criterio escrito no la reemplaza: en atrapar es más lenta, de 750 a 1 550 pasos según de dónde venga. En la suma es mejor: gana unos 11 000 a 13 000 pasos de atrapar a Pong, acierta más de entrada en Pong y sirve con más de un eje. Queda la forma
  con ejes; la anterior sigue en el código, apagada.
- **Dos dimensiones y cinco actos** (`bioelastic/mundo/buscar.py`): en medición.

**Soltar sobre la 0.4.0.** Criterios en `experiments/soltar04_criterios.json`, subidos antes de medir (99ad7cae); banco en `experiments/exp_soltar04.py`. Contra la 0.4.0 sola, con la señal que no usa el símbolo (`soltar_por="siempre"`).

| Pasos hasta dominar, 60 semillas | 0.4.0 | Con soltar | Menos pasos, IC 97.5 % |
|---|---|---|---|
| De atrapar a su espejo | 35 414 | **3 163** | +32 251 [28 957, 35 545] |
| Lo mismo, sin símbolo | 40 000 (el tope) | **11 150** | +28 850 [28 517, 29 183] |
| De Pong a atrapar con otras líneas | 15 020 | **3 293** | +11 727 [6 914, 16 540] |
| Recién nacida en atrapar | 7 608 | **3 526** | +4 082 [984, 7 181] |
| Recién nacida en Pong, sin símbolo | 56 420 | **45 361** | +11 060 [5 667, 16 453] |

| Vida larga | Pares | 0.4.0 | Con soltar | Diferencia, IC 97 % |
|---|---|---|---|---|
| Pong, golpes por peloteo en la sesión | 400 | 1.77 | **2.00** | +0.23 [0.10, 0.36] |
| Pong, nivel final | 400 | 14.95 | 14.69 | **−0.27 [−0.46, −0.07]** |
| atrapar, retorno final | 200 | 0.962 | **0.984** | +0.022 [0.008, 0.036] |
| CartPole, retorno final | 200 | 475.5 | 474.7 | −0.8 [−6.4, 4.8] |
| Acrobot y MountainCar | 100 | | | ninguna vida cambia |
| W4, vida | 1 000 | 29 837 | 29 725 | −113 [−289, 63] |
| W4, anticipación | 1 000 | 0.968 | 0.968 | −0.0004 [−0.0011, 0.0002] |

- **La 0.4.0 sola no resuelve el espejo; con soltar cuesta lo mismo que a una recién nacida.** La señal que no usa el símbolo reemplaza a la primera, que se apagaba sin él.
- **Costo demostrado:** el nivel final de Pong baja 1.8 %.
- **Sin resolver:** CartPole sin símbolo, 19 783 pasos contra 17 644 (−2 139 [−4 969, 690]), y Breakout, sin medir.

**Qué queda.** Un rótulo común puesto por el mundo alcanza para transferir, pero la herramienta la puso el mundo y no la encontró la red. Con el marco propio la red saca lo común sola, en los dos sentidos, con un supuesto sobre su cuerpo:
qué actos se oponen. Sigue juntarlo con los recuerdos y medir la red entera, y que ese supuesto también se aprenda.

**Limitaciones.** Vidas de dos desafíos y dos juegos parecidos. No se midió un problema que combine dos conocidos. Los pasos hasta dominar tienen mucha dispersión y no decidían. El peso de cada pieza se
eligió con 8 semillas de diseño.

### 6.40 El rótulo que da el mundo: qué resultados dependen de él y qué lo reemplazaría

**Análisis y propuesta; no hay ninguna medición nueva.** La corteza aprende a anticipar un símbolo de cuatro valores. En W4 y W2 ese símbolo es un dato que la red percibe y del que vive. En los
seis juegos lo calcula la interfaz, que ya trae resuelto qué importa: el lado y la distancia de la pelota, el signo de la velocidad, la dirección. **Es una enseñanza regalada, y toda la
plasticidad de las ocultas en los juegos sale de ella.** En un mundo sin interfaz a medida nadie la da. Metadato: 2026-12-27.

**Qué dice el símbolo en cada mundo** (leído del código de cada interfaz).

| Mundo | Qué anticipa la corteza | ¿Quién lo pone? | Relación con el acto correcto |
|---|---|---|---|
| W2, W3 y W4 | El próximo símbolo de la fuente atendida | El mundo: es lo que se percibe y lo que se apuesta | Es la tarea misma |
| Pong | El sitio de la pelota, en cuatro grupos: lejos y cerca, abajo y arriba | La interfaz | Casi lo nombra |
| atrapar | Izquierda, encima o derecha | La interfaz | Lo nombra |
| MountainCar | El signo de la velocidad y el lado del valle | La interfaz | El primero es el acto del control programado |
| CartPole | El signo del ángulo y el de su velocidad | La interfaz | Lo orienta; junta situaciones que piden actos distintos |
| Acrobot | El signo del ángulo y el de la velocidad del primer brazo | La interfaz | Lo orienta |
| Breakout | La dirección diagonal de la pelota | La interfaz | Dice adónde va, no qué hacer |
| Bancos externos | La clase del ejemplo | El banco | Es la respuesta: aprendizaje con etiquetas, como el de los métodos con que se compara |

El símbolo de los juegos no agrega información: en todos sale de lo que las líneas del ojo ya muestran, un paso después. Lo que regala es la agrupación, qué diferencias importan y cuáles no.

**Cuánto pesa, donde está medido** ([6.39](#639-usar-lo-aprendido-en-otro-problema-de-dónde-sale-lo-común), red recién nacida, con la pieza de soltar en los dos brazos). Son semillas en parte distintas: 60 con símbolo y 120 sin él.

| Pasos hasta dominar | Con símbolo | Sin símbolo |
|---|---|---|
| Pong | 27 017 | 51 713 |
| atrapar | 4 598 | 10 963 |

Aun sin símbolo la red domina los dos juegos en la mayoría de las vidas: el actor aprende del premio con la entrada y con unas ocultas que quedan al azar.

**Qué resultados dependen de él.**

| Resultado | Dependencia | Qué se sostiene y qué no |
|---|---|---|
| W4: etapa 4, salida en log-odds, velocidad por modo, compuerta g3 ([6.2](#62-mundo-digital-y-etapa-4), [6.12](#612-error-de-salida-en-el-dominio-log-odds-prueba-formal), [6.14](#614-velocidad-propia-por-modo-local-prueba-formal)) | Ninguna del rótulo de los juegos | Se sostiene. La red anticipa lo que percibe |
| Bancos: olvido, sueño, consolidación, proyección ([6.7](#67-consolidación-por-marcado-y-captura-etapa-5-primera-prueba) a [6.26](#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)) | De las etiquetas del banco | Se sostiene como aprendizaje con etiquetas, que es lo que ahí se compara |
| Pong y la batería contra DQN y AC(λ) ([6.19](#619-pong-banco-de-vida-real), [6.21](#621-batería-de-juegos-breakout-mountaincar-y-cartpole)) | **Fuerte** | **La comparación no es pareja: esos métodos reciben la misma entrada y no reciben el símbolo.** Donde la red pierde, la conclusión se sostiene. Donde gana, falta repetirla sin símbolo o dándoselo también a ellos |
| Las ocultas que aprenden hacen falta en Pong ([6.19](#619-pong-banco-de-vida-real)) | **Fuerte** | Vale con el símbolo. Sin él no aprenden: la necesidad demostrada es la de ocultas enseñadas por la interfaz |
| La vuelta que aprende, en los juegos ([6.37](#637-capas-que-pagan-la-vuelta-del-error-que-aprende)) | **Fuerte** | Lo que baja por la vuelta es el error del símbolo. En W4 y en los bancos de capas la ganancia no depende de los juegos |
| Transferencia de la red actual ([6.39](#639-usar-lo-aprendido-en-otro-problema-de-dónde-sale-lo-común)) | **Total, medida** | Sin símbolo no hay |
| Compuerta de información, modos y sorpresa, en los juegos | Media | La señal es el error de anticipar el símbolo. En W4 no cambia nada |
| Sueño de episodios, en los juegos ([6.26](#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)) | Media | El hipocampo ordena sus episodios por símbolo y se sondea con él. Que no dañe Pong está medido con símbolo |
| Vida de desafíos y ramas ([6.36](#636-una-vida-de-desafíos-olvidar-descansar-y-recordar-antes-de-aprender)) | Media, sin medir | Los juegos usan los mismos cuatro números para cosas distintas. Parte de lo que se pisa en la corteza puede venir de ese choque. Lo que se perdía estaba sobre todo en la acción, que no lee el símbolo |
| Exploración, curiosidad y silencio de la vida ([6.28](#628-curiosidad-y-memoria-temporal-la-novedad-como-premio-y-la-predicción-larga) a [6.35](#635-el-silencio-de-la-vida-explorar-solo-cuando-nada-de-lo-que-pasa-enseña)) | Débil | Leen las líneas y la energía. El contraste es entre dos redes que reciben el mismo símbolo; que la diferencia sea igual sin él no está medido |
| Suficiencia y marco propio (6.36 y 6.39) | Ninguna | Leen la energía y los actos. La alerta de la suficiencia, apagada por defecto, sí usa la sorpresa |

**Qué lo reemplazaría.** Que la red forme sus propias clases de lo que viene. Las condiciones: local, sin premio obligatorio, sin una cantidad de clases elegida por juego, y que no se degenere en una sola clase, que
siempre se anticipa bien.

- **Lo que se leyó.** Anticipar la propia representación siguiente se degenera si nada lo impide, y las reglas locales que lo evitan mantienen la variación de cada neurona
  ([Halvagal y Zenke 2023](https://www.nature.com/articles/s41593-023-01460-y.pdf)†) o contrastan con lo que no siguió ([Illing et al. 2021](https://papers.nips.cc/paper_files/paper/2021/file/feade1d2047977cd0cefdafc40175a99-Paper.pdf)†). En este proyecto la
  primera colapsó en la tercera capa. En control, un buen resumen es el que alcanza para anticipar el premio y el resumen siguiente ([Gelada et al. 2019](https://arxiv.org/pdf/1906.02736)†), y si además se pide que los actos muevan
  el resumen siempre igual, el mismo plan sirve en estados que se ven distintos ([van der Pol et al. 2020](https://arxiv.org/pdf/2002.11963)†). De los cuatro se leyó solo el resumen o un extracto; hay que leerlos enteros antes de construir.
- **Propuesta: el símbolo propio.** El marco que separa el cuerpo del mundo ya da las dos cosas que la interfaz regalaba. Dice qué mirar: la cosa que ni el acto ni otra línea anuncian. Y dice cómo agrupar: por su coordenada, de un lado o
  del otro y lejos o cerca. La clase propia es en qué tramo de esa coordenada va a estar la cosa en el paso siguiente. En Pong eso reconstruye, sin que nadie lo diga, los cuatro grupos de la interfaz. La corteza lo anticipa con la misma regla de
  hoy; solo cambia de dónde sale la enseñanza.
- **Para cuando no hay una recta.** En CartPole, MountainCar o Breakout lo que importa no es una cosa que el acto corre de a un lugar. Ahí la forma general es una competencia entre unidades: cada una se queda con situaciones que, con el mismo acto, llevan
  a las mismas clases y al mismo premio, con un uso parejo entre ellas para que no quede una sola. Es más difícil y va después.

**Prueba propuesta, sin preinscribir.** Tres redes en cada juego: con el símbolo de la interfaz, con el propio y sin ninguno; más un control con clases sorteadas al nacer. Se mira cuánto de la distancia entre las dos primeras cierra el propio, y si
transfiere donde el de la interfaz transfería. Antes conviene medir lo barato y pendiente: el default sin símbolo en los seis juegos, y DQN y AC(λ) con el símbolo agregado a su entrada. **Lo que la refutaría:** que con el propio la red no aprenda más rápido que sin ninguno.

**Propuesta para lo que sigue.** Que una pieza que se mida en los juegos informe también qué le pasa sin símbolo.

## 7. Registro de resultados negativos

Cada fila es un resultado negativo o un desvío, con su causa. La fecha es la de la medición; las
filas van de la más reciente a la más antigua y, dentro de una fecha, por componente.

| Fecha | Componente | Qué se probó | Qué pasó | Causa |
|---|---|---|---|---|
| 2026-12-27 | Notar al ver, en W4 | Las ramas que notan el cambio por lo que se ve contra el default 0.3.0, 200 pares (6.36) | Vive 3 322 pasos menos [2 092, 4 552] y anticipa 0.921 contra 0.949. Gana la vida de desafíos y la calle | No está aislada. Con mantenimiento la forma anterior no perdía en W4, y la misma pieza sobre la 0.4.0, notando por contraste, tampoco en piloto |
| 2026-12-27 | Que la vista no se deje engañar | El espejo: dos situaciones que se ven igual, 100 pares (6.36) | Cambia de rama por lo que ve en el 90 % de las vidas | Lo que se ve depende de cómo juega la red, y mientras aprende eso cambia |
| 2026-12-27 | Que los fallos corrijan a la vista | Anotar como iguales las que la vista confundió, 200 pares en la secuencia (6.36) | Contra no hacerlo, visita peor Pong bajo, −0.037 [−0.048, −0.025], y conserva menos CartPole, −0.107 [−0.153, −0.062]; en el espejo cambia igual en el 86 % | También frena los cambios de verdad |
| 2026-12-27 | Ramas que reconocen, con mantenimiento, contra el default 0.3.0 | La forma completa en siete mundos, 100 a 800 pares por mundo (6.36) | Conserva CartPole, 0.80 contra 0.01, y gana la calle; daña las visitas a Pong bajo, −0.062 [−0.075, −0.049], el Pong bajo final, el Pong alto, 10 810 pasos después [6 373, 15 250], el Pong que evoluciona, 12.1 niveles contra 13.9, y la quietud en CartPole, 0.969 contra 0.990 | Reconocer al fallar busca de más: seis búsquedas en el Pong alto contra una, y con ramas solas el Pong que evoluciona no empeora. Notar pide dos fallos en visitas cortas, y descansar deja de pulir CartPole. El atraso de las ramas solas, 4 316 pasos en 400 pares, no tiene causa medida |
| 2026-12-27 | Repasar sin dormir, con ramas en toda la red | El goteo sumado a la forma completa (6.36) | Gana una de 20 medidas, por 937 pasos [42, 1 831], y daña la energía de aprender, 10.3 contra 5.7 | Con ramas en toda la red no hay nada compartido que cuidar: el repaso solo mueve la rama abierta |
| 2026-12-27 | Reconocer por lo que se ve, en la calle cerrada | Contra las ramas solas, 800 pares (6.36) | Domina el cruce 2 141 pasos después [588, 3 693] y vuelve 1 181 después [426, 1 936] | El cruce se ve igual: reconocer no puede ayudar ahí. Por qué además cuesta no está aislado |
| 2026-12-27 | Leer lo que la corteza anticipa | El actor y el crítico leen la anticipación, en dos juegos vistos con otras líneas (60 semillas) y en seis mundos ([6.39](#639-usar-lo-aprendido-en-otro-problema-de-dónde-sale-lo-común)) | Transfiere, y con el símbolo permutado no. Daña CartPole: 28 284 pasos contra 17 853 | Lo común lo pone el símbolo que da el mundo: leerlo directo, sin corteza, es mejor. En CartPole junta situaciones que piden actos distintos |
| 2026-12-27 | Marco propio, forma `ajeno`: la ventaja contra coordenadas sorteadas | Marco que separa el cuerpo, 120 semillas ([6.39](#639-usar-lo-aprendido-en-otro-problema-de-dónde-sale-lo-común)) | De Pong a atrapar no se demuestra, +0.032 [−0.002, 0.066], y de atrapar a Pong tarda más que la recién nacida, 21 012 pasos contra 18 655 | La forma con ejes cumple las dos cosas sobre la 0.3.0; sobre la 0.4.0 la primera, de atrapar a Pong, queda en +0.045 [−0.001, 0.090] |
| 2026-12-27 | Elegir lo que manda por ajeno × obediencia | Semillas de diseño ([6.39](#639-usar-lo-aprendido-en-otro-problema-de-dónde-sale-lo-común)) | En Pong gana el cuerpo y ninguna vida domina | La pelota se mueve más sola que por el acto. Se reemplazó por una competencia por eje |
| 2026-12-27 | Marco propio, en atrapar | Coordenadas aprendidas del efecto de los actos, sin símbolo, 120 semillas ([6.39](#639-usar-lo-aprendido-en-otro-problema-de-dónde-sale-lo-común)) | No transfiere en atrapar, 0.22, y atrasa a la recién nacida, 13 190 pasos contra 10 963. En Pong sí transfiere | En la vida mirada, la posición de la paleta se queda con la coordenada: el acto la mueve sin falta. No separa el cuerpo del blanco |
| 2026-12-27 | Castigo que no se satura | Una segunda elegibilidad, que no mira cuán seguro era el acto, para el error negativo; 8 semillas piloto ([6.39](#639-usar-lo-aprendido-en-otro-problema-de-dónde-sale-lo-común)) | No domina Pong en 80 000 pasos, en ninguna. Retirado del código (queda en 3b1b9afe) | Lectura propuesta: también borra lo que está bien, porque el error negativo es frecuente en cualquier política |
| 2026-12-27 | Actor del default, en atrapar | Mirar qué hacen las vidas que tardan más de 12 000 pasos ([6.39](#639-usar-lo-aprendido-en-otro-problema-de-dónde-sale-lo-común)) | Las 24 van siempre hacia la pelota y casi nunca se quedan quietas cuando está encima | El castigo no cambia un acto que ya es seguro. Soltar el hábito lo corrige |
| 2026-12-27 | Ramas solo en la acción | Una corteza para todos los desafíos y una rama de actor y crítico por desafío, 60 pares (6.36) | Reconociendo, CartPole después de los nuevos 0.679 contra 0.776 con ramas en toda la red, −0.097 [−0.193, −0.002] | La corteza que lee la rama guardada sigue cambiando: la rama de CartPole, sola, baja de 0.960 a 0.878 |
| 2026-12-27 | Reconocer por lo que se ve, contra el default | Las ramas que reconocen contra el default en la vida de desafíos, 60 pares (6.36) | Pong bajo en las visitas −0.051 [−0.068, −0.033]; Pong alto se domina 13 860 pasos después [3 510, 24 200]; CartPole quieto 0.963 contra 0.987 | Notar pide dos fallos en visitas de unos 34 intentos, y descansar deja de pulir. El atraso del Pong alto no tiene causa medida |
| 2026-12-27 | Recordar antes de aprender, primera versión | Ramas que se prueban antes de aprender, en una vida de tres desafíos, 30 pares ([6.36](#636-una-vida-de-desafíos-olvidar-descansar-y-recordar-antes-de-aprender)) | Conserva CartPole, 0.799 contra 0.033, y daña los dos Pong en las visitas: −0.145 [−0.207, −0.083] y −0.159 [−0.222, −0.096] | Lo guardado está intacto. La red que recién aprende tarda unos 3 000 pasos en poder notar que el desafío cambió |
| 2026-12-27 | Descansar al alcanzar para vivir | La suficiencia en una vida quieta, 20 pares por mundo (6.36) | En CartPole acierta 0.978 contra 0.991, peor en las 20 vidas; en Pong, 0.992 contra 0.970 | El default sigue puliendo lo que ya alcanzaba. En CartPole eso mejora y en Pong arruina |
| 2026-12-26 | Velocidad por modo y tasa 0.3 | Los dos cambios de 6.14 por separado, factorial 2 × 2 con 40 semillas en MountainCar y W4 y 47 en Breakout ([6.34](#634-velocidad-por-modo-y-tasa-por-separado-qué-quitó-cada-cambio)) | En MountainCar llegan a la cima 14 de 40 vidas sin ninguno de los dos, y 3, 0 y 2 con uno o con los dos. En W4 el default gana a las tres | Que el crítico lea las ocultas frena la exploración en las dos redes, y el costo de los spikes frena solo al default. Qué separa a una de la otra no quedó aislado |
| 2026-12-26 | Elegir entre la red que aprende y su promedio | Si una señal propia dice a tiempo cuál rinde más: balance, valor, error de TD y ventaja estimada, por turnos al azar en Pong, 10 semillas ([6.32](#632-elegir-entre-la-red-que-aprende-y-su-promedio-diagnóstico-previo-y-cierre-de-la-línea)) | Ninguna alcanza en ninguna condición. Cuando el mundo cambia las dos vías juegan igual por turnos (+0.003 y −0.004) | La información está en los errores, que son raros cuando la red juega bien; un nivel termina mucho antes de juntar los necesarios. El crítico no agrega: aprende de esos mismos errores |
| 2026-12-26 | Actor de dos vías, vínculo sujeto a la necesidad | La vía lenta retiene a la rápida cuando la red se sostiene con lo que gana y la suelta cuando no, sobre una política madura de Pong, 20 semillas ([6.31](#631-actor-de-dos-vías-con-el-vínculo-sujeto-a-la-necesidad-diagnóstico-previo)) | Conserva toda la mejora con dificultad fija (80 a 20 errores) y no evita el atraso: −0.85 niveles (IC [−1.64, −0.06]) y 46 errores más tras un salto de nivel. Empata con soltar el vínculo al azar | La señal mide solvencia. Un mundo más rápido paga más seguido: en el nivel 8 la red se sostiene con una tasa de golpe de 0.56 a 0.60, juega a 0.79 y todavía tenía de dónde mejorar |
| 2026-12-26 | Modo de bajo consumo | La deuda sostenida sube el umbral de las ocultas, en Pong, Breakout y CartPole (20 semillas) y MountainCar (10), contra el default, una red de 25 unidades y un umbral fijo ([6.30](#630-modo-de-bajo-consumo-la-deuda-baja-la-actividad-de-las-ocultas)) | Empata el rendimiento con menos gasto; el nivel en el Pong que evoluciona queda no concluyente (−0.55, IC [−1.35, 0.25]). No se distingue de la red chica. No pasa al default | La deuda no limita el rendimiento: con la energía gratis el default no juega mejor, y en Pong y CartPole juega peor. La pieza ahorra, y achicar la red ahorra lo mismo |
| 2026-12-26 | Silencio de la vida, en W4 | La pieza que explora solo cuando nada de lo que pasa enseña, 136 pares ([6.35](#635-el-silencio-de-la-vida-explorar-solo-cuando-nada-de-lo-que-pasa-enseña)) | Vida −2 922, IC 97.5 % [−4 641, −1 203]; antes del paso 8 000 mueren 17 contra 1. En MountainCar y Acrobot gana | Se enciende con hambre, después del destete, cuando la red ya sabe comer. Lectura propuesta, con el corte elegido después de mirar |
| 2026-12-26 | Explorar en la elección | El valor de lo desconocido enseña a unas preferencias aparte, que solo sesgan el acto; 10 vidas en MountainCar y 150 en Pong ([6.33](#633-explorar-en-la-elección-y-no-en-el-aprendizaje)) | Cumplen 5 y 7 de 10 vidas en MountainCar con w 100 y 300. En Pong, con w 100, −0.036 de tasa final, IC [−0.059, −0.013], 13 vidas trabadas contra 4 y 11 883 pasos de atraso | Actuar con sesgo donde no hace falta cuesta tiempo, apunte a donde apunte. MountainCar pide que dure y Pong que no exista, y la baja de energía no los distingue |
| 2026-12-26 | Curiosidad por progreso al aprender | La mejora de la propia anticipación, por zona de la entrada, leída en vidas del default en MountainCar (10), CartPole (6) y Pong (6) ([6.29](#629-curiosidad-por-progreso-al-aprender-y-el-valor-de-lo-desconocido)) | No hay señal que apunte a lo útil: −0.004, IC [−0.009, 0.002], entre energía alta y baja | La dinámica generaliza y en lo nuevo no queda nada que aprender. Lo que parecía señal es un conteo de visitas o una mezcla de situaciones en una zona: la red congelada la da igual |
| 2026-12-26 | Valor de lo desconocido | Un segundo crítico sin premio, que nace en 1, enseña al actor por necesidad; calibración con compuerta, 10 vidas en MountainCar y 20 en Pong, CartPole y W4 ([6.29](#629-curiosidad-por-progreso-al-aprender-y-el-valor-de-lo-desconocido)) | Cumplen 8 y 10 de 10 vidas en MountainCar con w 10 y 30, contra 0. La tasa final de Pong cae −0.070, IC [−0.143, 0.002], y −0.129, IC [−0.224, −0.035] | El daño apunta al tamaño de la señal y no a su dirección: repartida al azar también daña. Entre los pasos 4 000 y 10 000 es tan grande como el error de TD, cuando se forma la política |
| 2026-12-26 | Velocidad por modo, circuito lateral | Primera versión de la cota: frenar el paso cuando la potencia de la entrada o de las salidas laterales pasa 3 veces la media ([6.27](#627-consolidación-en-la-sinapsis-variables-lentas-en-el-actor-el-crítico-y-toda-la-red)) | Actuaba en el default: cambió 3 de 20 corridas del examen. Se reemplazó por una cota de la norma de cada fila | Al nacer, las filas no son ortogonales y la potencia de las salidas llega a 5.5 veces la media sin divergir. Medir la potencia no distingue ese transitorio de una divergencia; medir la norma sí |
| 2026-12-25 | Curiosidad: la novedad como premio | Lo poco visto premia al actor y al crítico cuando la energía baja, en MountainCar (20 semillas), Breakout (20), Pong (30), CartPole (10) y W4 (136) ([6.28](#628-curiosidad-y-memoria-temporal-la-novedad-como-premio-y-la-predicción-larga)) | Gana MountainCar (+41.9, IC [26.3, 57.5]) y Breakout (+2.46, IC [0.16, 4.75]). Pierde la sesión de Pong (−0.57, IC [−0.86, −0.28]), el final de CartPole (−56, IC [−96, −15]) y W4 (McNemar 21 a 10 en contra) | En Pong, el daño sigue igual si el premio pierde la dirección: apunta a su tamaño, el 60 % del error de TD, y no a lo que premia. En W4, el gasto. La caída de CartPole no quedó aislada: no hay evidencia de que sea que el premio no se apague. La mejora de Breakout no se repite en los pilotos ni en el examen |
| 2026-12-25 | Predicción larga: grupos prospectivos | La salida anticipa además el futuro descontado del símbolo, a 5 y 20 pasos, y su error enseña a las ocultas, en la misma batería y en Pong con 32 + 32 sitios ([6.28](#628-curiosidad-y-memoria-temporal-la-novedad-como-premio-y-la-predicción-larga)) | No gana en ninguna prueba. Con 32 + 32 sitios, el nivel empata (+1.80, IC [−0.10, 3.70]) y tampoco se separa de una red más grande. Gasta entre 11 y 36 % más de spikes | El objetivo depende de la política y no contiene la trayectoria: aun sin error de aprendizaje, da el punto de llegada con R² 0.21 |
| 2026-12-25 | Medición, reproducibilidad | Repetir una vida guardada en otro procesador ([6.28](#628-curiosidad-y-memoria-temporal-la-novedad-como-premio-y-la-predicción-larga)) | La vida se separa: la semilla 4000 de CartPole, en el episodio 55 | El redondeo cambia con y sin instrucciones AVX-512. Las comparaciones pareadas valen como estadística; la igualdad bit a bit, solo en el mismo tipo de procesador |
| 2026-12-25 | Consolidación en la sinapsis, actor y crítico | Cadena de 2 y 4 variables cada vez más lentas en cada peso, 6 semillas piloto, en Pong, Breakout y CartPole ([6.27](#627-consolidación-en-la-sinapsis-variables-lentas-en-el-actor-el-crítico-y-toda-la-red)) | Ninguna configuración supera al default: puntajes de −0.38 a −3.59. No se midió | La inercia que cancela el ruido se opone también a los cambios útiles. Encendida sobre una política madura baja los errores de 82 a 14 con dificultad fija y pierde 1.4 niveles cuando el mundo evoluciona; en una vida que empieza de cero, casi todo lo que se aprende es cambio útil |
| 2026-12-25 | Consolidación en la sinapsis, toda la red | La misma cadena en todos los pesos plásticos, 6 semillas piloto, y dos bancos como lectura descriptiva ([6.27](#627-consolidación-en-la-sinapsis-variables-lentas-en-el-actor-el-crítico-y-toda-la-red)) | Peor que en el actor y el crítico solos: puntajes de −0.87 a −5.01. En `pmnist_agem` baja el olvido de 0.28 a 0.19 y cuesta 10 puntos de acierto en línea | La misma: la red aprende más lento en todas sus capas |
| 2026-12-25 | Etapa 5 | Décima prueba: sueño de episodios, por necesidad y seguro (episodios reales con código ralo; duerme en ratos de 2 pasos, con la energía llena y sin racha en juego), en los bancos, en W4 y en el examen único ([6.26](#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)) | Gana en los tres bancos (+41.2, +20.4 y +16.2 puntos) y cumple la no inferioridad en W4, con 272 semillas. En el examen, con 20 semillas, el nivel final del Pong que evoluciona baja 1.85 (IC [−3.48, −0.22]); Breakout y las otras dos medidas de Pong empatan. No pasa al default. Superado el 2026-12-26: con 90 semillas nuevas no hay daño y es el default desde la 0.3.0 | Sin aislar. En 40 semillas piloto la caída no se reproduce (−0.30, IC [−0.98, 0.38]). Ni el repaso ni el tiempo dormida muestran daño, y el costo de las sondas, la hipótesis, no se confirmó: cobradas tres veces dan +0.75 (IC [−0.28, 1.78]). El veredicto preinscrito se mantiene |
| 2026-12-25 | Velocidad de aprendizaje, repaso despierto | Repasar en orden inverso las últimas 8 transiciones cuando algo sorprende, en Pong (100 semillas), Breakout (20), W4 (136) y los bancos ([6.25](#625-velocidad-de-aprendizaje-repaso-despierto-y-tercer-factor-en-las-ocultas)) | Pierde la tasa final en Pong (−0.041, IC [−0.075, −0.008]) y la vida en W4 (−3 385 pasos). Empata la sesión de Pong y el retorno de Breakout, con 31 % más de spikes. En `pmnist_hlop` gana 0.18 puntos en línea y baja 1.62 el acierto final | El actor cuenta dos veces el mismo acto y la política se decide antes de tiempo; en W4, el repaso cuesta 2.6 × 10⁻⁴ por paso y no se paga. El disparo relativo no se apaga cuando la red ya sabe |
| 2026-12-25 | Velocidad de aprendizaje, tercer factor en las ocultas | El error de TD modula también las ocultas, con elegibilidad y retroalimentación fija al azar, en Pong, Breakout y W4 ([6.25](#625-velocidad-de-aprendizaje-repaso-despierto-y-tercer-factor-en-las-ocultas)) | Sin ganancia: empata Pong y el retorno de Breakout, y gasta 6 % más de spikes en Breakout. En los pilotos de Pong, todas las tasas quedan debajo del default | No es la dirección del crédito, que se alinea (coseno 0.24 a 0.63). El cambio por el error de TD es 3.6 veces el de la anticipación y satura las ocultas |
| 2026-12-25 | Velocidad por modo, circuito lateral | Hallazgo del diagnóstico: los pesos de la regla de Sanger pueden irse a infinito ([6.25](#625-velocidad-de-aprendizaje-repaso-despierto-y-tercer-factor-en-las-ocultas)) | Diverge en 2 de 10 vidas piloto con un tercer factor diez veces mayor que el medido; nunca en el default | El paso se divide por una media lenta de la potencia de la entrada, que no sigue una saturación rápida de las ocultas. Defecto latente. Corregido el 2026-12-26: la norma de cada fila lateral no pasa de 1.5 ([6.27](#627-consolidación-en-la-sinapsis-variables-lentas-en-el-actor-el-crítico-y-toda-la-red)) |
| 2026-12-24 | Regulación, compuerta de la acción | La plasticidad del actor y del crítico sujeta a la sorpresa del error de TD y a la necesidad de energía, en Pong, Breakout, MountainCar, CartPole y W4 ([6.24](#624-regulación-compuerta-de-la-acción-y-temperatura-por-la-tendencia)) | Sin efecto: empata en los cinco mundos | La compuerta casi no cierra, ganancia media 0.99: la deuda la abre el 61 % de los pasos y cada llegada de la pelota cuenta como sorpresa. Con la ganancia fija en 0.1 bajan los errores de las vidas que ya juegan bien y suben los de la que todavía aprende |
| 2026-12-24 | Regulación, temperatura por la tendencia | La exploración sube cuando la utilidad cae y no por el nivel de la deuda, en la misma batería ([6.24](#624-regulación-compuerta-de-la-acción-y-temperatura-por-la-tendencia)) | Inducida: solo mejora la energía en MountainCar; el aprendizaje empata en todos | Con temperaturas de 0.3 a 0.7 los errores no cambian, y la deuda habitual la deja en 0.6 a 0.7. Recién desde 1.0 se duplican |
| 2026-12-22 | Etapa 5, medición | Desvío en la décima prueba ([6.26](#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)) | Las semillas de W4 preinscritas, 3058 a 3329, se superponían con otras pruebas; la medición se cortó a los pocos minutos, las 12 vidas se borraron sin leerlas y la enmienda 1 pasó a 3900 a 4171 antes de ver resultados | Rango elegido sin revisar las preinscripciones de otras pruebas |
| 2026-12-22 | Pong, maestría | Ideal del mundo que evoluciona, nivel 30, en vidas de hasta 2 millones de pasos, 10 semillas con la entrada de DishBrain y 5 con 32 + 32 sitios ([6.19.1](#6191-prueba-de-maestría)) | Ninguna vida llega: niveles 23 a 28 con 8 sitios y 23 a 26 con 32 + 32. La racha ideal del juego fijo la cumplen 8 de 10 con 8 sitios y 1 de 5 con 32 + 32 | Con 8 sitios, el sensor: ningún control con esa información pasa del nivel 11. Con 32 + 32, la red no aprende a interceptar con dos cuadros. En el juego fijo, la deuda de energía sube la temperatura de la política, y el actor-crítico, que aprende en cada paso sin compuerta, perturba una política ya perfecta |
| 2026-12-22 | Batería de juegos, MountainCar | El default con el premio escaso, contra las dos versiones pasadas, DQN, AC(λ) y el azar, 20 semillas, 100 000 pasos ([6.21](#621-batería-de-juegos-breakout-mountaincar-y-cartpole)) | Pierde contra la salida H3c sin modos (−18.0 de retorno, IC [−32.5, −3.5]) y contra log-odds sin modos (−9.8, IC [−18.6, −1.0]), que llegan a la cima alguna vez en 8 y 9 de 20 vidas; el default, en 1. Pierde contra DQN (−57.7). Empata con el AC(λ) y con el azar | No hay exploración dirigida en el cerebro: la compuerta g3 abre o cierra la plasticidad, no mueve la acción. Por qué el default explora menos que sus versiones pasadas no está aislado; lo que los separa es la velocidad por modo y la tasa 0.3 |
| 2026-12-22 | Batería de juegos, Breakout | El default contra las dos versiones pasadas, DQN y AC(λ) con la misma entrada, 30 semillas, 200 000 pasos ([6.21](#621-batería-de-juegos-breakout-mountaincar-y-cartpole)) | No aprende mejor ni más rápido que las versiones pasadas: solo gasta menos (−77 y −70 spikes por paso). Pierde contra DQN en rapidez (−110 294 pasos hasta 3 ladrillos por episodio) y contra AC(λ) en el retorno final (−11.4 ladrillos). 22 de 30 vidas no aprenden a seguir la pelota y quedan entre 1.2 y 3.5 | No aislada. El retorno es bimodal en las tres versiones de la red. La prueba de maestría ([6.22](#622-breakout-prueba-de-maestría)) separa el ruido de la política, la información de entrada y el crédito diferido |
| 2026-12-22 | Batería de juegos, CartPole | El default contra la salida H3c sin modos, 10 semillas, 50 000 pasos | Pierde en rapidez: llega al umbral 2 011 pasos más tarde (IC [−3 350, −672]); el final empata (+29.4, IC [−34.9, 93.7]) | No aislada |
| 2026-12-22 | Batería de juegos, medición | Desvío de la medición preinscrita | La máquina se reinició durante la semilla 23 de Breakout. La cola se retomó desde la caché por semilla, sin cambios de código ni de protocolo | Reinicio de la máquina |
| 2026-12-22 | Etapa 5 | Novena prueba: sueño por necesidad (el olvido de lo ausente, detectado con sondas del hipocampo, dispara el sueño; disparo de Schmitt y control de realidad), con el default vigente, en los bancos y en W4 por la regla 8 ([6.23](#623-sueño-por-necesidad-etapa-5-novena-prueba)) | Gana en los tres bancos. En `smnist_mir`, 20 semillas nuevas: 81.2 % contra 36.7 % del default (+44.4, IC [42.4, 46.5]), el mejor del proyecto en ese banco, con 1.83 repasos por muestra; en los permutados, 80.9 y 86.1 % (+17.8 y +13.8). En W4, 272 semillas nuevas (2786 a 3057): no cumple la no inferioridad; vida sn − 0.9 vm −4 251 (IC [−5 823, −2 679]) y anticipación −0.065 (IC [−0.079, −0.050]). No pasa al default; queda como candidato (regla 6) | Las 122 vidas que no duermen no pierden nada. Las 150 que duermen pierden 14 124 pasos: el control de realidad no se cerró en 87 vidas, porque la brecha de fidelidad de W4 varía entre vidas (percentil 10 0.10, contra el margen de 0.15). Lo que se detecta como olvido son memorias de contextos viejos que el hipocampo no representa bien, y repasarlas daña. Diagnóstico previo: el modelo de factores genera conjunciones de orden 2 falsas; cada sueño de 6.18 bajaba 5.3 puntos el acierto en lo vigente |
| 2026-12-22 | Pong | Sesión comparable con DishBrain (10 000 pasos), el default contra DQN, A2C y PPO con la misma entrada y el mismo presupuesto, 100 semillas ([6.19](#619-pong-banco-de-vida-real)) | Pierde con los tres en el largo medio de los minutos 6 a 20: −5.70 contra DQN (IC [−6.47, −4.93]), −1.44 contra A2C y −1.67 contra PPO. Tarda 18 900 pasos hasta el criterio contra 9 450 del DQN | El RL hace una o más actualizaciones por paso con retropropagación y Adam, y el DQN repite la experiencia; la red aprende con reglas locales y un actor-crítico lineal con tasas chicas. Es la brecha de velocidad inicial |
| 2026-12-22 | Pong | La economía de Pong con la regla de muerte de W2 y W4, leída sobre las mismas vidas (descriptivo) | Todas las vidas de la red habrían muerto antes de aprender, a los 441 pasos de mediana; el azar, a los 1 133 | La red paga unos 840 spikes por paso además del basal, juega al azar al principio y tarda unos 19 000 pasos en aprender. Sin crianza, Pong no deja vivir al aprendiz |
| 2026-12-22 | Pong | Mundo que evoluciona en la misma vida, el default contra la salida H3c sin modos y log-odds sin modos, 30 semillas | No gana en nivel (−0.6, IC [−1.4, 0.2], y +0.9, IC [−0.05, 1.85]) ni en pasos por nivel; gana solo por energía (154 y 171 spikes menos por paso) | El techo del tramo lo pone el código de 8 sitios: los controles que ven lo mismo que la red llegan al nivel 11, y todas las versiones de la red quedan entre 13 y 15 |
| 2026-12-22 | Pong, medición | Desvíos de la medición preinscrita | La máquina se reinició dos veces durante la medición; las corridas se retomaron con la caché por semilla. Durante la medición se agregó al mundo el registro del bloque que dispara cada subida, sin cambiar la dinámica: la semilla 0 del default, corrida de nuevo, da los mismos eventos y niveles. El control del actor directo se agregó después de preinscribir y es descriptivo | Reinicios del entorno; pedido de una revisión externa |
| 2026-12-21 | Cerebro, capa rala fija | Prueba formal de la capa rala fija de la exploración de 8.5 (128 unidades, 8 activas, calibradas en las semillas piloto) dentro del default vigente, en W4, contra el default, 272 semillas nuevas (2514 a 2785), con la energía de la capa contada ([6.20](#620-capa-rala-fija-en-el-cerebro-prueba-formal)) | Anticipa más, +0.014 (IC [0.011, 0.017]), y vive menos, −3 624 pasos (IC [−4 677, −2 570]). La no inferioridad de la vida no se cumple: ra − 0.9 vm −763 (IC [−1 792, 266]), McNemar 16 contra 87 a favor del default. La del balance tampoco, por poco: el límite inferior del IC es −1.37 × 10⁻⁵, con el margen en −10⁻⁵. No pasa al default, ni por los criterios preinscritos ni por la regla 8 de 2.5. En los tres bancos, medidos sin criterio de paso, el acierto final baja 2.5 a 15.1 puntos y el acierto en línea, 21 a 32 | La energía. La capa cuesta 3.2 × 10⁻⁴ por paso, 8 unidades con tasa 1 en cada propagación, y agranda el circuito lateral de la primera oculta. El gasto total sube 4.5 × 10⁻⁴ por paso; el ingreso de anticipar mejor, 4.2 × 10⁻⁴. Después del destete el balance queda 4.7 × 10⁻⁵ peor por paso, y mueren 107 vidas contra 36, todas por energía. La prueba de concepto de 8.5 no contaba la energía. Por la regla 6, no se borra: queda como candidata fuera del default, con tests |
| 2026-12-21 | Etapa 5 | Octava prueba: el sueño con repaso generativo con la salida en log-odds del default, en los bancos (contra el sueño con la salida de H3c) y en W4 (contra el default, 272 semillas, 2242 a 2513), con control de validez previo | En `smnist_mir`, 20 semillas nuevas: 77.1 % contra 74.8 %, +2.3 (IC [−2.9, 7.4]); no cumple. En los permutados gana: +6.7 y +8.4 puntos. W4 no pasa su control de validez: al volver una estación, el default queda en 0.76 contra 0.43 con reglas nuevas. Descriptivo en W4: −1 982 pasos de vida (IC [−3 413, −550]) y −0.039 de anticipación ([6.18](#618-sueño-con-salida-en-log-odds-y-sueño-en-w4-etapa-5-octava-prueba)) | En los bancos, la salida en log-odds aprende la tarea nueva (última tarea 91.2 contra 42.6 %) y olvida más las viejas (0.23 contra 0.10). En W4 no hay olvido que reparar, y el sueño cobra su energía y sus pasos sin percibir; la pérdida de anticipación no está aislada. Por la regla 6, el sueño no se borra |
| 2026-12-21 | Etapa 5 | Séptima prueba: proyección con necesidad y salida en log-odds (`h3c_lo_hlopn`) en los bancos externos, semillas 0 a 9, contra `h3c_hlopn` y `h3c_lo` ([6.16](#616-proyección-con-necesidad-y-salida-en-log-odds-etapa-5-séptima-prueba)) | Supera a las dos piezas en los dos permutados: +3.5 (IC [0.7, 6.3]) y +4.4 (IC [4.0, 4.8]) puntos de A contra `h3c_hlopn`, +29.6 y +16.0 contra `h3c_lo`; 86.0 % en `pmnist_hlop`. Falla el control de daño en `pmnist_agem`: la primera tarea se aprende 6.0 puntos peor en línea que con `h3c_lo` (IC [−6.2, −5.8]). No gana por la regla preinscrita | La calibración eligió η 0.01 en `pmnist_agem`, contra 0.03 de `h3c_lo`, y en la primera tarea la red es `h3c_lo`: la pérdida es de la tasa. Con η ≥ 0.03, el aprendizaje rápido dispara capturas fuera de los cambios de tarea y el acierto final cae a 31.6 a 62.1 % |
| 2026-12-21 | Medición, balance de energía | El balance por paso de W4 informado en 6.10 y 6.12 ([6.15](#615-auditoría-del-balance-de-energía)) | Era positivo para condiciones que mueren en la mayoría de las vidas: +1.1 × 10⁻⁴ en el default de 6.10, que muere en 268 de 272. Con la penalidad de la apuesta errada, −4.0 × 10⁻⁴. En 6.12, la lectura de que lo baja el balance 3.0 × 10⁻⁵ contra pc se invierte: lo sube el balance 2.0 × 10⁻⁴ (IC [1.6, 2.4] × 10⁻⁴). El criterio 2 de la etapa 4, medido en W2, se sostiene. El criterio del balance de 6.14 se aplicó con la fórmula anterior: con la penalidad, vm − lo pasa de −3.8 × 10⁻⁵ a +1.5 × 10⁻⁴ (IC [1.3, 1.7] × 10⁻⁴) | La fórmula, (ingreso − gasto) / vida, se escribió para W2, que no tiene penalidad. W4 agregó un flujo que el mundo descuenta de E sin pasar por el gasto. La fórmula omitía además el daño de las amenazas, 1 × 10⁻⁵ por paso. Corregida con un libro de energía por agente y un test de invariante |
| 2026-12-21 | Cerebro, velocidad por modo local | Prueba formal en W4 contra el default vigente, 272 semillas nuevas (1970 a 2241), tras ganar en los bancos ([6.14](#614-velocidad-propia-por-modo-local-prueba-formal)) | Desvío de medición: el criterio del balance se aplicó primero con la fórmula anterior a la auditoría de 6.15, sin la penalidad de la apuesta errada, y dio −3.8 × 10⁻⁵ por paso, fuera del margen; la decisión había sido no pasar al default | La fórmula omitía la penalidad. Con la métrica corregida, el criterio y el margen sin cambios, da +1.52 × 10⁻⁴ (IC [1.31, 1.73] × 10⁻⁴) y la velocidad por modo pasó al default |
| 2026-12-21 | Cerebro, salida en log-odds | La salida que pasó al default en W4, medida en los tres bancos externos de la comparación 1 contra h3c, semillas 0 a 9 ([6.12](#612-error-de-salida-en-el-dominio-log-odds-prueba-formal)) | El acierto final no sube en ningún banco: +0.1 (IC [−4.3, 4.4]) en `pmnist_agem`, −13.5 (IC [−17.8, −9.2]) en `pmnist_hlop` y −0.2 en `smnist_mir`. El olvido sube 11.3 y 16.0 puntos en los permutados | Aprende más rápido sin protección, y olvida más. La pérdida de `pmnist_hlop` es de la tasa 0.1 que eligió el desempate de una calibración de 3 tareas: con la tasa 0.03 de h3c, el acierto final empata (−0.3, IC [−1.5, 1.0]). No impidió el paso al default (regla 6 de 2.5) |
| 2026-12-21 | Etapa 5 | Quinta prueba: W5, memoria de largo plazo (W4 con 6 estaciones-lugar que vuelven tras unos 5 000 pasos), validado antes de medir la proyección, con un ajuste preinscrito (10 estaciones) | W5 no pasa la validación ni con el ajuste. El default vive 5 274 y 4 957 pasos; solo 17 de 60 vidas, y después ninguna, ven volver una estación. La tabla que recuerda no vive más que la que olvida (−734, IC [−3 413, 1 945]; −2 499, IC [−4 644, −354]). Por el límite preinscrito, no se construye otro mundo; la proyección queda como candidata de bancos | Con muchas estaciones-lugar el agente muere aprendiendo estaciones nuevas y buscando la fuente que paga, antes de que vuelva la primera. Las reglas se reaprenden en cientos de pasos, así que olvidarlas cuesta poco. Los ajustes preinscritos alargaban las ausencias, que no era el problema |
| 2026-12-21 | Etapa 5 | Cuarta prueba: la proyección ortogonal hebbiana con necesidad en W4, un mundo validado en el que la inteligencia paga (dosis y respuesta, y memoria con el control de la tabla), 272 semillas (1154 a 1425) contra el default | No cumple la no inferioridad de la vida: hl − 0.9 pc −1 005 (IC [−1 846, −164]); vive 2 067 pasos menos y anticipa igual (−0.008, IC [−0.021, 0.006]). La etapa 4 se sostiene en W4. No pasa al default. El borrado preinscrito no se aplicó (regla 6 de 2.5): queda como candidata fuera del default | El default ya recuerda las estaciones: cuando una vuelve, cae de 0.71 a 0.66 y se recupera en 315 pasos, contra 1 112 con reglas nuevas. En W4 no hay olvido que proteger, y la proyección agrega 28 % de energía de aprender. El control de validez (una tabla que se reescribe) no representaba el olvido del cerebro |
| 2026-12-20 | Etapa 5 | Desarrollo de la sexta prueba, sueño con repaso generativo (semillas piloto 102 a 107, descriptivo): plasticidad de sueño solo en las salidas ya enseñadas; presión con la sorpresa por encima del piso del error de anticipación | Las dos bajan el acierto final en `smnist_mir`: 0.738 y 0.739 a 0.780, contra 0.816 con la forma elegida. No entran al mecanismo preinscrito ([6.13](#613-sueño-con-repaso-generativo-etapa-5-sexta-prueba)) | Sin el piso, el mismo r da menos repaso por muestra (5.3 contra 8.0), y con r 32 (9.3) queda igual debajo. La causa de la pérdida con la plasticidad solo en las salidas enseñadas no está aislada |
| 2026-12-20 | Etapa 5 | Tercera prueba: proyección ortogonal hebbiana con el circuito lateral sujeto a la necesidad, en los bancos y en un mundo con recurrencia (W3: dos estaciones visibles que vuelven con sus reglas), con validación previa del mundo | Gana en los bancos: +26.2 y +11.3 puntos, 10 de 10. W3 no pasa la validación en ninguno de sus tres candidatos, ni con el control original ni con el control de la velocidad y el costo del cerebro (enmienda 2). El cerebro no se mide en W3. El mecanismo no se borra (regla 6 de 2.5): queda como candidato fuera del default, con tests | Recordar sube la anticipación del aprendiz de control 0.08 a 0.14, pero no se convierte con claridad en energía (balance +2.3 a +3.8 × 10⁻⁵ por paso, sin significancia) y la vida varía más que la diferencia. El aprendiz mínimo, además, gasta poco y reaprende rápido: con el control original vive los 30 000 pasos recuerde o no |
| 2026-12-20 | Etapa 5 | Segunda prueba: proyección ortogonal hebbiana (HLOP sin aviso de tarea; captura por error inesperado y novedad sensorial) en la red del proyecto; τ calibrado con la secuencia completa en las piloto; bancos con 10 semillas y, por haber ganado, mundo con 272 semillas nuevas (882 a 1153) | Gana en los bancos: +27.3 puntos en `pmnist_agem` (74.3 %) y +11.7 en `pmnist_hlop` (81.9 %), 10 de 10 en cada uno. El mundo la rechaza: la vida no es no inferior (hl − 0.9 pc +34, IC [−1 105, 1 173]; 18 contra 44 llegan al horizonte, McNemar a favor del default), aunque anticipa mejor (+0.019, IC [0.002, 0.036]). Se borró del código (queda en 01c6078). Ese borrado se revirtió por la regla 6 de 2.5: W2 no medía la memoria, porque sus reglas viejas no vuelven. El mecanismo volvió al código como candidato, fuera del default y con tests, y se mide en un mundo con recurrencia ([6.9](#69-proyección-con-necesidad-y-mundo-con-recurrencia-etapa-5-tercera-prueba)) | En el mundo casi no hay novedad sensorial (un cambio de reglas no cambia cómo se ven las entradas): 0.33 capturas por vida. El circuito lateral aprende y dispara en cada aprendizaje: +24 % de energía de aprender. Las reglas viejas no vuelven, así que proteger no paga. Paso siguiente: que el circuito lateral aprenda y pague solo en el modo «consolidado», y un mundo donde las reglas vuelvan |
| 2026-12-20 | Etapa 5 | Primera prueba: consolidación local por marcado y captura (la marca es la integral de camino de SI con la regla local; la captura la dispara la sorpresa del detector de g3, sin aviso de cambio de tarea) en la red del proyecto, en los tres bancos de la comparación externa, 10 semillas, c calibrada en las piloto con las 3 tareas de calibración | No cumple el criterio principal. En `pmnist_agem`, +18.5 puntos (IC [14.6, 22.4], 10 de 10): 65.4 contra 46.9 %, con el olvido de 0.37 a 0.22. En `pmnist_hlop` la calibración eligió c 0.0001 y no hay diferencia (70.3 contra 70.3 %). En `smnist_mir`, −4.9. El control de daño se cumple. Borrada del código; queda en bff7a9f | La falla en `pmnist_hlop` tiene dos partes. (1) La calibración con 3 tareas: con 3 tareas el olvido de h3c en ese banco es chico y consolidar frena más de lo que protege, así que eligió c 0.0001, que la deja apagada. (2) El efecto es chico aun con la mejor fuerza: en el diagnóstico con las 10 tareas, en las semillas piloto, c 10 da +2.6 puntos, contra +21.2 de c 1 en `pmnist_agem`. La diferencia entre bancos no está aislada: el lote de 64 promedia el cambio y la marca crece con sus cuadrados; la capa es de 800. En el dividido por clases, como con EWC y SI, regularizar sin repaso no sale del piso. Queda como candidata a retomar, calibrada con la secuencia completa; el código está en bff7a9f. La regla 6 de 2.5 no la alcanza: la falla fue en un banco, una prueba válida, no en el mundo, así que el borrado se mantiene |
| 2026-12-20 | Comparación externa | Ronda 1: la red del cerebro por defecto (H3c, aprendiendo siempre) en tres bancos públicos de aprendizaje continuo de una pasada (MNIST permutado con los protocolos de A-GEM y HLOP, MNIST dividido por clases con el de MIR), 10 semillas, contra fa, DFA, bp, reservorio, SGD, EWC y SI reimplementados y las cifras publicadas | Al nivel de SGD sin protección: 46.9, 70.3 y 19.0 %. Debajo de EWC y SI locales por 20 a 40 puntos, de HLOP por 24.9 y de ER-MIR por 68.6. Acierto en línea 22 a 26 puntos debajo de SGD; en el permutado de HLOP no llega a 0.9 dentro de ninguna tarea | La red no tiene consolidación ni repaso, y su crédito es el de fa: en estos bancos la meseta no recorta y H3c da el mismo cambio que fa. En la misma red, el paso de bp a fa explica 13 a 23 puntos del acierto en línea |
| 2026-12-20 | Mundo | Etapa 4, necesidad 5: compuerta g3 (necesidad de energía alostática o de información con histéresis: nace en «aprender», consolida con el error bajo y estable, reabre ante el error inesperado), θ 0.7 calibrado en 20 semillas piloto, 272 semillas nuevas (338 a 609) contra aprender siempre | Cumplen los criterios 1, 2 y 4. El 3 no: 36 % menos de energía de aprender con vida no inferior, pero anticipa 0.029 menos (IC [−0.045, −0.014]). Por tercio de vida: −0.066, −0.014 y 0.000 | θ 0.7 queda apenas debajo del error inicial (0.75): g3 pasa el 19 % de los pasos en «aprender» y cierra durante la crianza. Con 20 semillas piloto, el error estándar de la anticipación (~0.03) no permitía ver la pérdida. Igual que en necesidad 4, cerrar al principio de la vida cuesta y cerrar después no |
| 2026-12-20 | Mundo | Compuerta g2 como default: entró en necesidad 3 con 33 semillas, por «no peor» contra aprender siempre (anticipación −0.025, IC [−0.070, 0.021]); necesidad 4 la confirmó con 272 semillas nuevas y no inferioridad con margen | Con 272 semillas, la anticipación queda debajo de la de aprender siempre (−0.020, IC [−0.036, −0.005]) y pasa el margen de 0.03. La compuerta sale del default, que vuelve a ser aprender siempre | Es el resultado que el método debe dar. Con 33 semillas, el IC de la anticipación (±0.045) no podía separar una pérdida de 0.02 del empate; con la potencia preinscrita (±0.015), sí. «No peor» era ausencia de evidencia. La confirmación con potencia la convirtió en evidencia de una pérdida chica y real |
| 2026-12-20 | Mundo | Etapa 4, necesidad 4: prueba de salida con los 4 criterios de 2.5 y el cerebro por defecto (g2), 272 semillas nuevas (66 a 337) por potencia, no inferioridad con margen | Cumplen los criterios 1 (g2 − d_g2 +5 444 pasos, IC [4 236, 6 652]), 2 y 4 (270 de 272 vidas estables). El 3 no: g2 gasta 33 % menos en aprender y vive lo mismo que b (+13, IC [−1 292, 1 319]), pero anticipa peor (−0.020, IC [−0.036, −0.005]; margen 0.03). La etapa 4 no queda cumplida | Medido después del veredicto: en el último tercio de la vida anticipan igual (−0.001, IC [−0.025, 0.023]); la compuerta frena el aprendizaje temprano. Con 272 semillas, g2 tampoco cumple la regla de entrada de necesidad 3 (anticipación no peor que aprender siempre) |
| 2026-12-20 | Mundo | Etapa 4, necesidad 3: compuerta del déficit presente (a) contra aprender siempre (b), con el cerebro en tasas y las semillas nuevas 33 a 65 | Vive menos (−3 966 pasos, IC [−7 566, −366]) y anticipa peor (−0.13, IC [−0.17, −0.09]), con 76 % menos energía de aprender. No entra al default | Abre en el 24 % de los pasos. En un mundo que cambia, aprender solo con hambre presente deja la anticipación lejos de la de aprender siempre, y la vida lo paga. Réplica de necesidad 2t, ahora con significancia |
| 2026-12-20 | Mundo | Etapa 4, necesidad 3: compuerta alostática (g1), N = max(hambre(E), hambre(E + τ b̂)), τ 1 000 fijado en las semillas piloto | No vive menos que (b) (−1 429, IC [−4 309, 1 451]) y gasta 49 % menos en aprender, pero anticipa peor (−0.057, IC [−0.099, −0.016]). No entra al default | La necesidad de energía, aunque se adelante, no abre donde el error es grande. La versión con la necesidad de información (g2) sí entra. τ quedó en el extremo superior de la grilla preinscrita |
| 2026-12-20 | Mundo | Cerebro en tasas como cerebro por defecto, con el precio por spike de las fases 1 a 4 (2 × 10⁻⁵); sonda de 4 vidas en el mundo por defecto | Muere entre los pasos 40 y 54; el aprendiz mínimo vive el tramo entero (3 000) | El cerebro emite unos 600 spikes esperados por paso, 100 veces los del aprendiz mínimo. El precio por defecto del mundo pasa a 10⁻⁶, el de la etapa 4; las fases 1 a 4 se reproducen con 2 × 10⁻⁵ y el aprendiz mínimo |
| 2026-12-20 | Mundo | Etapa 4, necesidad 2t: necesidad 2 sin cambios con el cerebro en tasas (H3c), el sustrato que ganó la ronda 3 del banco; 33 semillas | Gana a la red sin plasticidad (+9 456 pasos, IC [6 544, 12 369]). No gana al reservorio por poco (+3 003, IC [−104, 6 111], 23 a 10): el criterio principal no se cumple. El cerebro se borró otra vez y queda en 492430a. El mismo cerebro aprendiendo siempre gana a los dos controles (contra el reservorio +6 212, IC [3 170, 9 254]) y anticipa 0.65 contra 0.52 | La compuerta del déficit presente abre en el 24 % de los pasos. En un mundo que cambia, con la anticipación lejos del techo (0.98), deja poco aprendizaje. La hipótesis de la necesidad se cumple en la forma (76 % menos de energía de aprender sin vida significativamente menor), pero con peor anticipación. Paso siguiente: la compuerta alostática |
| 2026-12-20 | Dendritas | Banco de conjunciones, ronda 3: comparación de sustrato sin tope de costo, con el principio de prioridad | Tasas (H3c) gana en el segundo nivel. Empata en acierto final con las mejores versiones en spikes (0.955 contra 0.92–0.953) y llega a 0.9 en 5 520 presentaciones de media, contra 13 680 de la mejor en spikes (diferencia IC [−15 931, −389]). Gasta 484 spikes esperados por inferencia, contra 1 925–3 172 | En spikes, la precisión que pide la regla sale de presentaciones largas. Igualan el acierto pero aprenden más lento: cada presentación es un promedio ruidoso de lo que la tasa da exacto |
| 2026-12-19 | Mundo | Etapa 4, necesidad 2: el cerebro de necesidad 1 en un mundo de reglas de orden 2 (ciclos de 12 que cambian), validado en pilotos; 33 semillas por potencia | Ningún cerebro con la red aprende: anticipación 0.29 (a), 0.30 (b), 0.25 (c), 0.28 (d), contra 0.98 de la tabla de pares. Todos mueren poco después del destete (vida media 4 780 a 5 112 de 30 000). a − c −31 pasos (IC [−209, 146]); a − d −332 (IC [−648, −16]). El criterio principal no se cumple; el cerebro se borró otra vez (queda en 751393a); el mundo de orden 2 queda | Causa corregida por el banco de conjunciones. No es la memoria: la entrada traía el símbolo anterior junto al actual. Tampoco es formar combinaciones con crédito local: fa en tasas, con el mismo feedback fijo, lo hace en ~200 presentaciones por contexto. Es el transporte del error por la ráfaga: en tasas, la regla no se separa de su reservorio, y en spikes, además, el ruido de conteo baja hasta el reservorio a la mitad. La causa registrada primero (que una proyección fija del error no forma unidades selectivas) era incorrecta: fa usa esa proyección y aprende |
| 2026-12-19 | Mundo | Necesidad 2, validez del mundo: candidato W1 (ciclos de 8, orden 1 ≤ 0.5), semillas piloto 100 a 104 | No cumple: la tabla de un símbolo anticipa 0.26 pero vive 20 830 pasos de media (3 de 5 llegan al horizonte), más de la mitad que el techo | Apuesta mucho (1 415 apuestas, 38 % acertadas) y el pago de un acierto es 100 veces el costo de apostar. Se pasó a W2, como estaba preinscrito |
| 2026-12-19 | Mundo | Etapa 4, necesidad 1: cerebro de dos compartimentos que anticipa el próximo símbolo con la consolidación gobernada por la necesidad (N = hambre), contra la misma red sin plasticidad y el reservorio con la misma compuerta; mundo sin memoria explícita, 10 semillas | Gana a la red sin plasticidad (+8 673 pasos, IC 95 % [2 804, 14 543], 9 de 10) y no al reservorio (+5 499, IC [−2 298, 13 296], 6 de 10): el criterio principal no se cumple. El cerebro (`cerebro.py`), sus agregados al agente y el experimento se borraron; quedan en e0155a0 | Las ocultas plásticas anticipan mejor que las fijas (0.59 contra 0.46), pero el desvío de la vida entre semillas es del orden del efecto; con ese desvío harían falta unas 30 semillas. La tarea (dos fuentes con ciclos cortos) la resuelve en parte una proyección al azar. La hipótesis de la necesidad sí se cumple (70 % menos energía de aprender, sin vida menor) |
| 2026-12-19 | Mundo | Necesidad 1, secundaria: la compuerta importa por el momento, no solo por la cantidad, contra (f), el mismo aprendizaje al azar con la tasa media de (a) | No se muestra: a − f +2 940 pasos, IC [−6 550, 12 431], 6 de 10 | (f) queda entre (a) y (b) en vida y en energía de aprender: con 10 semillas no se separa el efecto del momento del de la cantidad |
| 2026-12-19 | Mundo | Necesidad 1, calibración: la red como cerebro con el precio por spike del mundo (2 × 10⁻⁵), semilla piloto 100, mundo de 7 fuentes sin memoria explícita | Ningún régimen vive: T 10 y rho 0.04 gasta 206 spikes por paso y vive 112 pasos; con crianza de 3 000 pasos todos mueren antes de los 2 200, con 0.00 a 0.33 de acierto en las fuentes reales. Los regímenes escasos (T 5–20, rho 0.01–0.04, rate_in 0.05–1.0, w0 0.25–1.0, ocultas 16–32) no aprenden a anticipar; la red sin plasticidad vive más que la que aprende en todos | El precio se fijó para el aprendiz mínimo, que da a lo sumo un spike por neurona y paso; la red de dos compartimentos necesita cientos por presentación para que el error de la ráfaga sea confiable. La prueba usó 10⁻⁶ (percibir ~15 % del basal), declarado antes de medir |
| 2026-12-19 | Mundo | Necesidad 1, calibración: la red recibe la entrada completa del agente (85 líneas: interocepción, ofertas, alarma y el resto) | Aprender siempre queda entre 0.31 y 0.56 de acierto en las fuentes reales, por tramos de 500 pasos, durante 4 000 pasos | Las líneas que no predicen el símbolo y cambian lento (energía, ofertas, emoción) dominan los conteos de las ocultas. Con la corriente sensorial sola (17 líneas) llega a 0.78 |
| 2026-12-19 | Mundo | Necesidad 1, calibración: 7 fuentes (real, real, falsa, tóxica, aprendible, aprendida, ruido) con el precio 10⁻⁶ | Aprender siempre anticipa 0.33 en las reales y muere en 3 935 pasos; la referencia con tabla también muere (4 575) sin memoria explícita y con crianza que sobrealimenta | 112 conjunciones de fuente, símbolo anterior y actual superan lo que dos capas de 32 aprenden en una vida; la prueba usó 2 fuentes reales y una de ruido |
| 2026-12-19 | Mundo | Necesidad 1, calibración: crianza que sobrealimenta (ración decreciente desde 0.003; la cría llega a E 1.0) | Con la compuerta de necesidad, la cría casi no aprende (444 a 495 eventos), anticipa 0.22–0.35 y muere después del destete en 4 de 4 vidas piloto; aprender siempre sobrevive en 2 de 4 | Sin déficit la compuerta no abre, y cuando el déficit llega ya no alcanza el tiempo. La prueba usó crianza con hambre moderada (E 0.5). Aprender por el déficit presente no prepara para el futuro: falta la anticipación alostática |
| 2026-12-19 | Dendritas | Etapa 3, regla de la búsqueda evolutiva (ráfaga, apical directo, hebbiano negativo con umbral y LTD) traducida tal cual al núcleo de spikes; calibración en las semillas piloto 100 y 101 | Rompe la red en los cuatro puntos de eta × pb: deriva 0.21–0.80, capa 3 de 12.4 a 14.6 contra 30.39 del default, dimensión de la capa 3 1.1–1.9 y salida en el azar | Los términos nuevos tienen media distinta de cero en spikes: el apical, −0.11, porque la SST tónica lo desplaza para fijar la fracción de ráfagas en pb. Además se correlacionan con la subida de las trazas al comienzo de cada presentación. La SST regula sólo B − pb, así que nada los cancela: los pesos bajan a lo largo de la entrada media (capa 1: −0.85 en 4 000 presentaciones) y la homeostasis intrínseca compensa con el sesgo. Son dos reguladores con distinto punto de equilibrio. En el sustituto, sin SST, sin homeostasis intrínseca y sin reinicio por presentación, el hebbiano negativo y el LTD hacen de escalado sináptico, con equilibrio en z 0.24 |
| 2026-12-19 | Dendritas | Etapa 3, la misma regla con la SST de las ocultas regulando la señal de la regla (enmienda preinscrita antes de medir); evo 7 (eta 2.73e-4, pb 0.30), la única estable en la calibración; protocolo de H-a, 5 semillas | Capa 3 15.57 ± 1.32 contra 28.85 del default (−13.28, IC [−15.38, −11.19], 0 de 5); deriva de la capa 1 0.69–0.74; spikes 0.88×; 3 capas − 1 capa −12.39 (0 de 5). La red de 1 capa con la regla queda 2.83 debajo de la de 1 capa del default. Salida en el azar con 3 capas (11.3 %). Borrada del núcleo Rust, de la referencia C, de los envoltorios y de los tests | El sustituto de tasas no predice el comportamiento en spikes. Su prueba de validez solo exigía que mostrara la brecha 3 − 1 capa del default, no que las reglas se trasladaran. Las ablaciones (semillas piloto) ubican la falla en el par hebbiano negativo con umbral y LTD. Ese par anula el crédito (0.00 en las tres capas), colapsa la capa 3 a dimensión 1.1 y baja la tasa a 0.52–0.66. Sin él, ráfaga y apical quedan estables, 0.9 puntos debajo del default. En el sustituto ese par hace el trabajo de la homeostasis que le falta; en spikes compite con la SST y con la homeostasis intrínseca |
| 2026-12-19 | Dendritas | Desvío de lo preinscrito en la verificación en spikes de la regla evolutiva | Después de ver la calibración, y antes de medir en las semillas 0 a 4, se enmendó la traducción (la SST regula la señal de la regla) y se agregó una regla de corte para el caso en que ninguna configuración fuera estable. Las ablaciones descriptivas, previstas para una calibración fallida, se corrieron después de la medición | La traducción tal cual rompía la red por una causa diagnosticada; medirla en las 5 semillas sólo habría repetido la falla. El criterio de éxito no cambió |
| 2026-12-19 | Dendritas | Banco de conjunciones de orden 2, fuera del mundo: los ciclos de W2 como datos fijos, la entrada del cerebro con el símbolo anterior y el actual, ocultas 32 y 32, semillas 0 a 9 | La red en spikes (oráculo de memoria) llega a 0.37 y su reservorio a 0.36 (0 de 10 a 0.9). La regla de ráfagas en tasas llega a 0.72 (1 de 10), sin separarse de su reservorio (0.68; +0.038, IC [−0.021, 0.098]). fa (0.96) y bp (1.00) cumplen en 10 de 10 | El error transportado por la ráfaga alrededor de pb 0.3 no alcanza para formar combinaciones donde fa sí. En spikes se suma el ruido de conteo, que afecta también a la lectura |
| 2026-12-19 | Dendritas | Banco de conjunciones, ronda 2: H3c y pb 0.5 en tasas; en spikes, T 20 a 400, 4 o 16 neuronas por clase y pb 0.5, cada uno contra su reservorio; compuerta preinscrita: 0.9 en 8 de 10, sobre el reservorio con IC 95 % > 0 y a lo sumo 4 veces los spikes por inferencia actuales | En tasas, H3c cumple (0.955, 10 de 10). En spikes, ninguna versión cumple la compuerta. La más cercana dentro del costo, pb 0.5 con T 100, llega a 0.895 (6 de 10) con 3.6 veces los spikes. Con 8 de 10 o más hacen falta T 200 y 16 por clase (7.7 veces) o T 400 (9.7 veces) | El ruido de conteo de las presentaciones cortas: la misma regla aprende cuando cada presentación tiene más spikes. La precisión en spikes cuesta energía. La red en spikes no se sigue ajustando, y la elección entre spikes y tasas pasa a la ronda 3 |
| 2026-12-13 | Dendritas | Oráculo de diagnóstico a escala completa (10 000 × 10 × 2 vistas, semillas piloto 100 y 101) | Brecha 3 − 1 capa sin oráculo −1.62 y 0.00: no cumple la validez (≤ −1 en las dos), la prueba no discrimina. Con oráculo −0.70 y −2.92 | La brecha varía entre semillas tanto como el efecto buscado: con 2 semillas no se separa el papel del ruido de la enseñanza. Según lo preinscrito, se pasa a la búsqueda evolutiva de reglas locales |
| 2026-12-13 | Dendritas | Oráculo de diagnóstico: enseñanza de las capas ocultas con la ráfaga esperada, sin ruido de muestreo (semillas piloto 100 y 101, flujo de 2 000 imágenes) | El crédito sube 20–30 % por capa y la sonda no: brecha 3 capas − 1 capa −0.46 y +0.44 contra −0.10 y +0.72 sin oráculo; la regla de corte pedía +1 | El ruido de muestreo de la enseñanza no explica que la profundidad no pague: con crédito más limpio la capa 3 no gana información. La causa queda en la regla; evidencia piloto, en un flujo que casi no separa profundidades |
| 2026-12-13 | Dendritas | Etapa 3, H-b: inhibición lateral local anti-hebbiana (Földiák) contra el colapso de dimensión, con retroalimentación directa; calibración en semillas piloto 100 y 101 | Falla en calibración (evidencia piloto). Con rho_lat 0.5 la dimensión de la capa 3 sube de ~5.5 a 14–82 y la sonda baja de 30.39 a 28.0–18.4; con rho_lat 1.0 la lateral no se forma. Desvío de lo preinscrito: la medición en 0 a 4 se cortó porque la elegida era casi inerte. Borrada del núcleo, de la referencia C, de `net.py`, de `dual.py` y de los tests | El colapso de dimensión es síntoma, no causa: la información de clase que falta no se recupera decorrelando. Dimensión e información se disocian |
| 2026-12-13 | Dendritas | Verificación dual C contra Rust de la retroalimentación directa (`direct`, c284c6c) | `nucleo/dual.py` tomaba YT y ST con U[l+1] x U[l] en lugar de U[L] x U[l]: con `direct` comparaba parte de esos arrays y leía fuera de ellos; el «IGUALES bit a bit» de c284c6c no los cubría. Con el default en `direct` la verificación falló con un fallo de segmento | Corregido en 665ac98 (tamaño según la capa de origen). Test nuevo, `test_dual_compara_todos_los_arrays`: falla si un array que el núcleo escribe no se compara o se compara con otro tamaño que el de `net.py`, y si un puntero del struct no tiene espejo ni motivo declarado. Las corridas de H-a usaron sólo Rust y no se ven afectadas |
| 2026-12-13 | Dendritas | Estado guardado de H3d (semillas 3 y 4) para el diagnóstico hacia adelante | Las corridas de H-a lo sobrescribieron: el nombre del archivo no distinguía `direct` | El diagnóstico hacia adelante y el alineamiento ya estaban medidos con el estado de H3d; sus números valen. Los nombres llevan ahora `_dir` y `_lat` |
| 2026-12-13 | Dendritas | Etapa 3, entrada a la etapa 4 con retroalimentación directa de la salida al apical (H-a, en el default), CIFAR gris local, 3 capas, 5 semillas | Mejora al relevo (capa 3 +1.36, 5 de 5) y la capa 1 iguala a la red de 1 capa, pero 3 capas quedan 1.94 debajo de 1 capa (IC [−3.40, −0.47], 0 de 5) | En estudio: la pérdida está de la capa 2 a la 3 (31.06 a 28.85), con dimensión 10.2 a 7.0 y crédito de la capa 3 0.178. Hipótesis siguiente: colapso de dimensión (H-b) |
| 2026-12-12 | Dendritas | Calibración de profundidad con bp en Fashion con aumentos (20 000 imágenes, 5 pasadas) | Sonda 84.5 con 1 capa y 84.4 con 3 | La tarea no discrimina profundidad en una red de capas completas; se descarta |
| 2026-12-12 | Dendritas | LPL en tasas, CIFAR-10 en grises, 1 y 3 capas de 256, 50 pasadas sobre 5 000 imágenes | Con 1 capa iguala al azar (31.9 contra 31.2); con 3, la sonda cae por capa (31.9 / 28.7 / 21.8) y queda debajo del reservorio de 3 capas (31.9) y del ancho de 768 (33.4); igual en 4 combinaciones de eta, lam1 y lam2 | Las capas altas amplifican variación propia de la vista: la dimensión sube a 130–158 y la invarianza se pierde (razón 0.93 contra 0.51 del azar). El término predictivo no domina a la decorrelación y al hebbiano en capas completas sobre píxeles; los éxitos publicados usan capas convolucionales y 300–800 épocas |
| 2026-12-12 | Dendritas | LPL con campos receptivos locales y pesos propios (sin compartir), CIFAR-10 en grises, 3 capas, 10 pasadas, 5 semillas | Capa 1 debajo del azar local (32.4 contra 35.1); capa 3 colapsa a una salida constante (20.6, dimensión < 1e-5); debajo del reservorio ancho (37.4). Igual con eta ×0.5 y ×2 y en las 4 ablaciones | El objetivo por capa no construye invarianza útil: la capa 1 sube la dimensión (68 contra 17 del azar) con variación propia de la vista, y la capa 3 satura. bp en la misma arquitectura local sí gana con la profundidad (42.5 a 46.5), así que la falla es de la regla y no de la conectividad local. Los éxitos publicados de LPL usan pesos compartidos: cada filtro recibe 49 veces más actualizaciones por imagen que una neurona local |
| 2026-12-12 | Dendritas | Regla de ráfagas en valor esperado con conectividad local, CIFAR-10 en grises, 1 y 3 capas, 5 semillas | 3 capas debajo de 1 capa (33.6 contra 34.7, 0 de 5); fa en la misma arquitectura sí gana (38.2 contra 35.7) | Crédito mal alineado en las capas bajas: coseno con el gradiente exacto 0.009 y 0.016 en las capas 1 y 2 contra 0.035 y 0.083 de fa |
| 2026-12-12 | Dendritas | Homeostasis intrínseca por neurona como corrección de la saturación en ráfagas locales | 3 capas bajan a 31.2; la saturación de la capa 1 sube de 0.48 a 0.58 | La saturación no era la causa de la falla de profundidad |
| 2026-12-12 | Dendritas | Etapa 2 en XOR: una capa de 4 en spikes con meseta K 3 + gnorm contra el reservorio del mismo tamaño, 10 semillas | Gana en 8 de 10 (88.0 contra 72.6 %, IC 95 % de la diferencia [3.2, 27.7]); el criterio pide 10 de 10 | Con 4 unidades y evaluación de una sola presentación, la varianza entre semillas es alta (desvío 12–15 puntos); en 2 semillas la red queda en un mínimo de 0.58 y 0.94 |
| 2026-12-12 | Dendritas | Plasticidad heterosináptica de suma cero en W (`hetero`) como corrección de la deriva de tasa de la etapa 2 | Piloto en Fashion, semilla 0: la media de W queda en 0.0001, pero la tasa sube igual de 4.3 a 5.0 (razón 1.16, fuera de [0.9, 1.1]); sonda 81.4. Borrada del núcleo y del envoltorio | La componente de modo común de la regla no es la causa de la deriva: sin aprendizaje la homeostasis fija la tasa en ~4.8 en 5 000 ejemplos, y con aprendizaje la sigue persiguiendo durante todo el flujo |
| 2026-12-12 | Dendritas | Escalado multiplicativo dependiente de la actividad (decay 1e-4) como corrección de la deriva de tasa, 10 semillas | Fashion: razón de tasas en [0.9, 1.1] en 2 de 10 (1.06 a 1.19); sonda 80.9 contra 81.7 sin escalado | Achica la norma de W pero la tasa sigue subiendo: la deriva no viene de la norma ni del modo común de la regla, sino de la homeostasis que persigue lo que mueve la plasticidad |
| 2026-12-12 | Dendritas | XOR de la etapa 2 con 20 presentaciones por patrón (evaluación preinscrita) | Regla completa 0.90, reservorio 0.775, sin meseta 0.975; supera al reservorio en 4 de 10 (IC [−0.09, 0.34]) | Con 4 unidades varias semillas quedan en mínimos locales (0.5 y 0.75); la meseta no ayuda en XOR |
| 2026-12-12 | Dendritas | Feedback aprendido Kolen-Pollack (`fb_learn`, `eta_y`) y escalado multiplicativo de W (`decay`) en el núcleo | Nunca demostradas: `fb_learn` no se midió en ninguna prueba con criterio, y `decay` falló como corrección de la estabilidad (Fashion, 2 de 10). Borradas del núcleo Rust, del envoltorio y de la referencia C (resincronizada con `nucleo/sync.py`; verificación dual verde) | Regla de red única: una pieza que no se demostró no queda como opción apagada |
| 2026-12-12 | Dendritas | Cierre de la etapa 2 en XOR con el default (meseta + compensación ×10), 20 presentaciones por patrón, 10 semillas | 0.95 contra 0.75 del reservorio, IC 95 % [0.06, 0.34], pero 6 victorias y 4 empates: no cumple «supera en 10 de 10» | Techo de la tarea: en 4 semillas el reservorio de 4 unidades también resuelve los 4 patrones. Con una presentación por ejemplo supera en 10 de 10 |
| 2026-12-12 | Dendritas | Etapa 3, H3a: la SST de cada capa divide el apical por su RMS para que la probabilidad de ráfaga trabaje en régimen lineal (tasas, CIFAR gris local, 5 semillas) | 3 capas 18.1 ± 3.7 contra 36.6 con 1 capa; fa 38.2 | La normalización sube la ganancia cuando el error es chico: las capas 2 y 3 saturan por completo (fracción 1.00) |
| 2026-12-12 | Dendritas | Etapa 3, H3b: meseta lineal recortada que lleva la proyección fija del error, como fa | 3 capas 33.6 ± 0.5 contra 35.3 con 1 capa; fa 38.2 | Dirección igual a fa (coseno 0.94 por capa), pero la probabilidad acotada a [0, 1] con pb 0.3 recorta y deforma el error: −0.3 a +0.7 |
| 2026-12-12 | Dendritas | Etapa 3, H3d: el default vigente con 3 capas locales en el régimen que discrimina (CIFAR gris, 10 000 × 10 × 2 vistas, 5 semillas) | Cumple los cuatro criterios de la etapa 3 (+5.95 sobre el reservorio de 3 capas, crédito > 0 hasta la capa 1, deriva 0.98–1.015), pero 3 capas quedan 3.30 debajo de 1 capa (IC [−4.12, −2.48], 0 de 5): no cumple la entrada a la etapa 4 | En estudio. Dos tercios de la pérdida están ya en la capa 1, que aprende peor con capas encima (28.70 contra 30.79) y recibe un tercio del crédito (0.076 contra 0.246). Las capas 2 y 3 colapsan a dimensión 5.6 y 5.1 (fa en tasas: 15.7 y 9.1) |
| 2026-12-12 | Dendritas | Ruido de conteo hacia adelante como causa de la pérdida por capa (redes de H3d guardadas, T 100 a 400, ensambles de 4, sin plasticidad) | Con T 400 la pérdida de capa 1 a 3 baja de 1.12 a 1.04 y de 2.80 a 2.52, y la capa 3 sube 1.58 y 1.30 (la regla pedía la mitad y +1.8) | Descartado: la información que se pierde con la profundidad no es ruido de Poisson de la entrada; el ensamble no ayuda porque comparte esa entrada |
| 2026-12-12 | Dendritas | Etapa 3, H3c en spikes: meseta lineal recortada (`plin`), pb 0.5, alpha 0.25 sobre el default; CIFAR gris local, 3 capas, 10 000 × 10 × 1 vista, 5 semillas | Supera al reservorio de 3 capas (+3.29, 5 de 5), crédito > 0 hasta la capa 1 (0.037) y costo 1.33×, pero la capa 3 deriva 1.112 en la semilla 0: no cumple. Queda 6.35 debajo de 1 capa, 2.05 debajo del reservorio ancho y 3.51 debajo del default de 3 capas. `plin` borrado del núcleo Rust, del envoltorio y de la referencia C (verificación dual verde) | Sin aislar. Lo que no se trasladó de tasas a spikes es la equivalencia con fa: el crédito de la capa 1 con 3 capas (0.037) es un tercio del default con pb 0.3 (0.104) y un décimo del de la red de 1 capa (0.357). La deriva es de la capa de arriba, la de mayor crédito (0.116) |
| 2026-12-12 | Línea de base | Regla de comparación de la batería y de la poda: piso por semilla asimétrico | La regla marcaba empeoramiento si una semilla que pasaba su piso en A lo cruzaba en B, aunque otra semilla cruzara en A y no en B. Efectos: `en_curso` se restauró con un cruce contra un cruce (20 semillas), y el default de la meseta en dendritas quedó bloqueado en XOR por dos semillas resueltas sin meseta y no con ella | Causa: regla de piso asimétrica. Se reemplazó por la regla simétrica de [5.2](#52-regla-de-comparación), con cruces pareados y McNemar exacta unilateral. Re-aplicada a toda la poda con los datos guardados (`results/poda/reaplicacion_simetrica.json`): solo cambia `back` en la batería, y se queda por su razón de ser fuera de la batería. `en_curso` se vuelve a borrar; `eco` se confirma con todas las semillas; la meseta pasa a ser el default de dendritas |
| 2026-12-12 | Línea de base | `back` en la poda: la decisión «se queda» venía de P1 en la semilla 0, de 0.641 a 0.162 | Con la regla simétrica, ninguna prueba de la batería empeora sin `back`: P1 es un cruce contra ninguno, con caída media 0.09 y ruido 0.20; `mini_scan` con 20 semillas mejora sin el mecanismo, de 6 a 2 semillas bajo el piso | Causa: regla de piso asimétrica. El mecanismo se queda por la prueba de su razón de ser, que la batería no tiene: la relación inversa no observada se resuelve en 20 de 20 semillas con `back` y en 0 de 20 sin él |
| 2026-12-12 | Línea de base | `mini_scan` con 20 semillas sobre 1f1680d | 6 de 20 semillas quedan bajo el piso de 0.95, con media 0.925; con las 5 de la batería, media 0.989 y ninguna bajo el piso | Las 5 semillas de la batería no muestran la inestabilidad de `mini_scan`; el piso y el desvío máximo de sus criterios se fijaron con ellas |
| 2026-12-11 | Mundo | Extinción solo contextual | En el contexto B la comida real se volvía aversiva y el agente moría | Con refuerzo parcial (firmas reales probadas cerca de la tóxica) la excitación solo crece; ahora una parte desaprende (gen `ext_contexto`) |
| 2026-12-11 | Mundo | Umbral absoluto de relevancia | Todo se consolidaba: cada cobro abría la ventana de PRP | La relevancia es relativa a lo habitual (z contra media y dispersión lentas) |
| 2026-12-11 | Mundo | Aproximación innata a lo que ofrece pago | El agente quedaba mirando la fuente falsa (ofertas intactas, no la sabe predecir) hasta morir | Faltaba el valor marginal (Charnov; Hayden 2011): con déficit, dejar la fuente que rinde menos que el ambiente |
| 2026-12-11 | Mundo | Fase 3: consolidación retroactiva | Fracasa en 4 de 5 semillas: el evento fuerte no retiene más que el control | El choque sí captura (45 de 55 neuronas marcadas reciben PRP), pero el código oculto es denso y el contexto no separa ensambles, la huella temprana sigue moviéndose 40 pasos antes de capturarse y la novedad del evento débil ya dispara PRP en el control |
| 2026-12-11 | Mundo | Fase 3: Garcia-Koelling, grupo dolor | Sin selectividad en 2 de 5 semillas (señal / firma = 1.6 a 3.0 contra un umbral de 2); la conducta no se suprime ante la señal | La ganancia por relevancia del choque (hasta ×5) multiplica también la firma pese a su preparación 0.05. El grupo malestar sí es selectivo en 5 de 5 |
| 2026-12-11 | Mundo | Fase 3: fuente falsa | Fracasa en 2 de 5 semillas (una murió en el desarrollo; otra murió atendiendo la falsa) | Mortalidad: el agente mínimo todavía muere en ~1 de 5 vidas largas |
| 2026-12-11 | Mundo | Fase 3: alostasis | No demostrada aunque la regla no fracasa: las tandas empiezan con E mediana 0.61 a 0.63 frente al equilibrio 0.70 | Lo explica el hambre innata, que crece apenas E baja del equilibrio |
| 2026-12-11 | Mundo | Fase 3: curiosidad por error crudo (diagnóstico) | 0.74 a 0.76 del tiempo en la fuente falsa, que es ruido con formato de señal | Es la trampa del televisor; con progreso de aprendizaje el ruido se lleva 0.01 a 0.05 |
| 2026-12-11 | Mundo | Fase 4: genoma por defecto en evolución | Nadie se reproducía y la población colapsaba | La homeostasis (equilibrio 0.70) frena la acumulación por encima del umbral de reproducción (0.90); los fundadores parten de 0.85 y 0.80, y ambos genes evolucionan |
| 2026-12-11 | Mundo | Fase 4: parásitos sin reposo | Colapso en 1000 pasos | Robaban ~0.01 de energía por paso, el doble del ingreso; ahora digieren 150 pasos tras cada ataque |
| 2026-12-11 | Mundo | Fase 3b: Garcia-Koelling corregido | El grupo dolor pasa a ser selectivo en 5 de 5 (señal 0.55 a 0.75 contra firma 0.07 a 0.09); el malestar sigue selectivo en 5 de 5. La conducta del grupo dolor no se suprime ante la señal (razón 0.87 a 1.5) | Corrección: la relevancia potencia la tasa ya ponderada por la preparación; un choque fuerte ya no vuelve aprendible firma → dolor |
| 2026-12-11 | Mundo | Fase 3b: consolidación retroactiva con capa escasa (k-WTA), contexto que separa ensambles y marca con la huella del momento | Con la regla fijada pasa en 2 de 3 semillas evaluables y no se borra (regla de borrado: 3 o más de 5). La evidencia es débil: en las dos que pasan, la retención es negativa en todas las condiciones (fuerte −0.45 y −0.52 contra control −0.93 y −1.61); el choque reduce la pérdida, no retiene. 2 de 5 semillas murieron en el protocolo | Hipótesis sin verificar: el término de olvido de Oja sobre las sinapsis de la señal deja marcas negativas que la proteína ambiental captura (se consolida el olvido). Ahora el choque sí cae en el mismo ensamble: todas las neuronas activas en la señal y en el choque prefieren el contexto A |
| 2026-12-11 | Mundo | Fase 3b: mortalidad del agente mínimo, reportada aparte de las reglas | Murieron saciedad 2/5 (cerca del final), miedo 1/5 y retroactiva 2/5; fuente falsa 0/5, Garcia-Koelling 0/5, curiosidad 0/5 | Con los agentes vivos, la fuente falsa se devalúa en 2 a 24 encuentros sin devaluar la real (0/5 fracasos) |
| 2026-12-11 | Mundo | Marcado y captura (Redondo y Morris 2011) en el aprendiz | Borrado por la regla fijada antes de medir. Primero, 4 de 8 evaluables (semillas 0 a 10, 3 murieron), con retención negativa en varias: se consolidaba el olvido, porque la normalización de Oja marcaba (marcas hebbianas capturadas de −0.95, −1.59 y −1.01 en las semillas 1, 3 y 10). Corregido, con solo la LTP marcando (semillas 0 a 8): el evento fuerte deja 0.1 o más sobre el control solo en 3 de 8, y la especificidad de contexto falla 8 de 8 | El control retiene de 0.10 a 0.58: con relevancia relativa a lo habitual, la proteína ambiental aparece a tasa fija, y esa tasa por la vida de la marca es mayor que 1, así que casi toda huella débil se captura sin evento fuerte |
| 2026-12-11 | Mundo | Fase 4: detector de explotación del simulador con tolerancia absoluta | Se disparó en la época 35 sin ninguna explotación | El redondeo acumulado del balance (entradas de 2·10³) pasó 1e-9; ahora la tolerancia es relativa (1e-11 por la escala). El primer tramo de la fase 4 reducida se descarta y se relanza con el aprendiz final |
| 2026-12-11 | Mundo | Fase 3d: re-medición con el aprendiz final (sin marcado y captura), semillas 0 a 4 | Sobre los agentes vivos: la fuente falsa persiste en 1 de 5 (cuota 0.29 contra un umbral de 0.25) y aparece miedo generalizado en 1 de 4; saciedad, Garcia-Koelling (dolor: señal 0.52 a 0.75 contra firma 0.06 a 0.09) y curiosidad, 0 fracasos. Murieron: miedo 1 de 5 y curiosidad por error 2 de 5 | Sin el decaimiento del peso temprano, todo lo aprendido queda. No se volvió a ajustar nada |
| 2026-12-11 | Mundo | Fase 4 reducida (f4r, semilla 0): detector de explotación del simulador | Marcado en las tasas 0, 0.3, 3 y 10 y en el control de aptitud, primera detección entre las épocas 92 y 100; sin conductas inválidas | Falso positivo por redondeo del libro de energía (~10⁵ términos por época sobre totales de 10³–10⁴). Con suma compensada en paralelo, residuo de 1e-13 contra 3e-10 en float simple a las 15 épocas. Entrada y disipación pasan a `Libro` (Neumaier); cada fracaso registra primera época, última y conteo |
| 2026-12-11 | Mundo | f4r: plasticidad de 3.57 con la tasa 0 | La métrica de plasticidad relativa sube sin selección | Deriva por el borde en 0 de los genes con valor inicial cerca del piso (paso de mutación ~100 % del valor). Referencia neutra empírica, el control de Baldwin: 3.69; sólo la tasa 0 queda apenas por encima |
| 2026-12-11 | Mundo | f4r: U invertida de la plasticidad (Stephens 1991; Dunlap y Stephens 2009) | Fracasa por la regla preinscrita: máximo en la tasa 0 (3.74; 0.3: 2.50; 1: 2.48; 3: 3.12; 10: 1.44); tasas 30 y 100 colapsan. Con 1 semilla la condición de 2 desvíos no es evaluable | La deriva domina: con ~30 generaciones y mutación aditiva el diseño no tiene poder |
| 2026-12-11 | Mundo | f4r: ¿paga la plasticidad? (tasa 3) | Población media: completo 18.4, Baldwin 21.8, aptitud 24.1; nacimientos por cabeza: 3.47, 1.92, 2.45 | Con recurso limitado la plasticidad sube la renovación sin agrandar la población; resultado ambiguo con 1 semilla |
| 2026-12-11 | Mundo | f4r: tasas de 30 y 100 cambios por vida | Colapso de la población en las épocas 4 y 2 | Con cambios cada ~330 o ~100 pasos los fundadores no aprenden una fuente antes de que cambie |
| 2026-12-11 | Mundo | f4r: estancamiento | Detectado desde la época 86 (tasa 0), 80 (tasa 10), 60 (aptitud) y 55 (Baldwin); con la tasa 1 una estrategia ocupa 0.89 de la población | El descriptor de conducta es grueso (10 números en 3 niveles) |
| 2026-12-11 | Mundo | f4r: lanzador ante una corrida extinguida | La tasa 30 extinguida se relanzaba sin fin | Faltaba marcar como terminada una corrida sin agentes |
| 2026-12-11 | Mundo | f4r: conteo de generaciones | La generación máxima subestimaba la profundidad real de los linajes (20–35 contra 27–47) | Las madres nacidas y muertas dentro de una época no se registraban; el mundo registra ahora la generación al nacer |
| 2026-12-11 | Mundo | f4r: historia de fracasos por época | Las épocas viejas mostraban la última detección | Copia superficial del registro; ahora es profunda |
| 2026-12-11 | Mundo | f4r: semillas 1 y 2 | Se interrumpieron en la época 13 de la tasa 0 de la semilla 1: con el diseño original solo confirmaban la deriva | Ver el análisis de poder |
| 2026-12-11 | Mundo | Análisis de poder de la fase 4 (Wright-Fisher, sin red) | El diseño f4r no tenía poder. El rediseño preinscrito f4b alcanza poder 0.89 con gradiente de selección ≥ 0.15 por unidad log y generación, 0.73 con 0.1; falsos positivos 0.00 | Gradientes empíricos de f4r (Lande y Arnold): −0.24 a 0.34 por unidad log, con errores estándar del mismo tamaño (Baldwin, neutro, da −0.17). Con gradiente ≤ 0.05 harían falta 100–200 generaciones y 8 semillas (> 100 h de CPU) |
| 2026-12-11 | Mundo | Fase 4b, semilla 0: establecimiento de la población fundadora | Las tasas 3 y 10 se extinguieron en la época 2 y Baldwin en la 3; la tasa 0 y el control de aptitud se establecieron | Extinción estocástica: los 16 fundadores nacen con pesos al azar y casi todos mueren de inanición entre los pasos 190 y 270, antes de reproducirse. El criterio preinscrito no preveía este caso. Se agregó una enmienda antes de computar cualquier veredicto (`criterios_fase4b.json`, «enmienda_2026-12-11»): refundación dentro de las primeras 10 épocas, hasta 5 intentos con subsemilla determinista por (semilla, condición, intento); la tasa de fracasos de establecimiento por condición se reporta aparte. Alternativa descartada: fundadores con E0 = E_eq, porque cambia la biología del nacimiento |
| 2026-12-11 | Dendritas | Profundidad de la línea de base | Cada área pierde información: V1 88.1, V2 85.6, V3 77.3 en 5 semillas | Punto de partida del experimento `agent/dendritas` |
| 2026-12-11 | Dendritas | Reproducción de Fashion en spikes con una capa de 300, una pasada, 5 semillas, con el motor Rust y Philox contra el registro del motor C (etapa 0, `experiments/reproducir.py`, tolerancia por el desvío entre semillas) | La sonda se reproduce: 80.0 ± 0.6 contra 79.8 ± 0.5. La precisión de salida no: 76.5 ± 1.5 contra 77.0 ± 0.3, fuera de la tolerancia de 0.41 puntos. La semilla 3 da 74.0 contra 76.9 | Sin aislar. La sonda de la semilla 3 es normal, 79.5, así que la representación oculta es igual de informativa y la diferencia está en la capa de salida aprendida en línea. El desvío entre semillas registrado, 0.3 puntos con el motor C, subestima la variación de esa salida: con Rust es 1.5. Por el corte a Rust los números por semilla no son comparables ([4.3](#43-núcleo-en-spikes-motor-rust-y-corte-de-comparabilidad)). La conclusión preinscrita, que la capa pierde contra el reservorio ancho, no cambia |
| 2026-12-11 | Dendritas | Regla de ráfagas sin compuerta postsináptica | No resuelve la paridad de 4 bits | Las neuronas saturadas siguen aprendiendo; se corrige con una SST local que deriva el apical según la tasa propia |
| 2026-12-11 | Dendritas | Ráfagas en spikes, XOR con 3 capas ocultas (`agent/dendritas`) | 0 de 5 semillas; con 1 capa, 5 de 5 (reservorio 1 de 5). La misma regla en valor esperado (tasas) resuelve 5 de 5 con 3 capas | Ruido de muestreo de las ráfagas: la correlación entre la desviación medida y el crédito ideal cae por capa (Fashion, 3 ocultas, pop 1, T 100: 0.019, 0.036, 0.14; salida 0.59) |
| 2026-12-11 | Dendritas | Ráfagas sin plasticidad de corto plazo (sin STD adelante ni STF atrás) | Ninguna oculta recibe crédito: correlación entre −0.05 y 0.02 con ensambles de 1, 4 y 16 | El error viaja mezclado con la tasa de eventos; el demultiplexado de Payeur 2021 es necesario |
| 2026-12-11 | Dendritas | Ensambles de 16 neuronas por unidad y T 400 ms | La primera de 3 ocultas sigue con 0.064 de correlación (0.31 y 0.70 en las otras dos) | La señal crece como √(m·T), pero la atenuación por capa (×0.2–0.45) sigue. BurstCCN usa 500 neuronas por población y 8 s por ejemplo para su XOR en spikes |
| 2026-12-11 | Dendritas | XOR jerárquico con ruido (árbol de XOR sobre 6 y 8 bits latentes) como prueba de profundidad | bp no lo resuelve con ninguna profundidad (0.50) | No discrimina: se descarta como prueba |
| 2026-12-11 | Dendritas | Paridad de 8 bits con 8 unidades por capa como prueba de profundidad | bp: 1 capa 0.50, 3 capas 0.74. Pero fa con 1 capa resuelve 5 de 5 (0.96) | La tarea no exige profundidad: con 8 unidades una capa alcanza; lo de bp con 1 capa es una meseta de optimización. Ráfagas en spikes: azar con 1 y 3 capas; en tasas: 1 de 5 con 1 capa |
| 2026-12-11 | Dendritas | Meseta graduada (0–16 spikes extra según el apical) y ganancia apical normalizada, contra el ruido de ráfagas | Sube el crédito por capa con pop 1 y T 100: de 0.019 / 0.036 / 0.14 a 0.141 / 0.357 / 0.564, con 9 750 spikes por inferencia contra 2 240. Pero XOR con 3 capas sigue sin resolverse: 1 de 5 (72.8 %); con 1 capa, 4 de 5 | La señal llega más limpia, pero no alcanza para que aprendan 3 capas de 4 unidades. La ganancia normalizada sola no cambia nada (0.016 / 0.056 / 0.163). La meseta de 4 spikes iguala el crédito de ensambles de 16 con 1.7 veces los spikes de la base |
| 2026-12-11 | Dendritas | Umbral de crédito: la regla en tasas con ruido controlado en la señal de cada capa, XOR con 3 capas de 4 | Con correlación ~0.6 por capa resuelve 5 de 5; con ~0.3, 1 de 5; con menos de 0.16, 0 de 5. En spikes, con meseta K 16 + ganancia normalizada: T 100 da 1 de 5 (crédito 0.14 / 0.36 / 0.56) y T 400 da 3 de 5 (0.30 / 0.61 / 0.82), lo que predecía el umbral | La profundidad en spikes queda limitada por cuánto crédito llega a la capa más baja. Llegar al umbral cuesta 4 veces el tiempo y unas 15 veces los spikes de la base (33 900 contra 2 240 por inferencia en Fashion, 3 × 100) |
| 2026-12-11 | Dendritas | Ráfagas en spikes, Fashion con una pasada, 1 / 2 / 3 capas de 300 (5 semillas, regla preinscrita) | Sonda de la capa de arriba: 79.8 / 78.9 / 78.8; precisión 77.0 / 71.7 / 73.6. La tercera capa no suma (0 de 5) y pierde contra el reservorio de una capa de 900 (sonda 81.5, precisión 80.0). Sí le gana al reservorio de 3 capas (74.1) | Crédito por capa con 3 capas: 0.006 / 0.025 / 0.067 (salida 0.36), lejos del ~0.6 que hace falta. Además, la prueba no discrimina: con una pasada, ni bp gana con la profundidad (sonda 86.1 / 86.2 / 86.1). En valor esperado, la regla le gana al reservorio por 1.6 puntos de sonda con 1 capa, pero tampoco suma con 3 (83.3 / 82.8) |
| 2026-12-11 | Dendritas | Barrido de constantes en Fashion (eta ×0.5 y ×2, alpha 0.5 y 2, T 200), 1 contra 3 capas. **Desvío del protocolo preinscrito:** se corrió solo la semilla 0 en lugar de 0 a 2, porque Fashion con una pasada no discrimina profundidad ni con bp | En las 6 configuraciones, 3 capas quedan debajo de 1 capa: sonda de arriba de 3 capas contra 1 capa entre −0.3 (alpha 2: 80.8 contra 81.1) y −3.5 (eta ×2: 74.4 contra 77.9). Ninguna alcanza al reservorio de una capa de 900 (81.5) | La falla no depende del punto elegido. El crédito de la oculta más baja queda debajo de 0.008 en todas |
| 2026-12-11 | Motor Rust | Núcleo de dendritas: bloque Philox compartido por 4 entradas de Poisson (palabra j % 4 del bloque j / 4), con ahorro estimado de ~15 % de instrucciones | El ahorro medido fue −0.3 a −7.5 % en el C y −0.2 a −2.4 % en Rust (cachegrind, 5 configuraciones). Se queda: no cambia la calidad del azar, no cuesta nada y en GPU es neutro | La estimación supuso que se sortean todas las entradas, pero solo se sortean las activas (x > 0, cerca de la mitad en estas imágenes): un bloque con alguna entrada activa ahorra ~53 % de los Philox de entrada, no 75 %. En Rust, además, el Philox de entrada pesaba menos de lo calculado |
| 2026-12-11 | Motor Rust | Núcleo de dendritas: recorrer la columna de plasticidad sin `unsafe` con `step_by` o con índice explícito | Más instrucciones que `chunks_exact_mut` + `zip`: 216k y 175k contra 137k por paso (784-300-10) | El compilador no elimina el control de límites en esos recorridos; la versión con `unsafe` acotado entró por la regla fijada (ganancia 19 % de CPU) |
| 2026-12-11 | Motor Rust | Corte a Rust: `test_plasticity_sign` estadístico, criterio fijado antes de correr | Una aserción clasificada como estructural ('en LTP todo evento es ráfaga') falló en 12 de 40 semillas; los umbrales estadísticos pasaron (media 0.967, percentil 10 0.879) | Los 15 eventos sin ráfaga están todos en t = 0: en el primer paso el apical de salida todavía está en c (la enseñanza se aplica después), así que p = pb. Desde t = 1 los 2105 eventos son ráfaga. Afecta también al signo de esas neuronas (LTD en t = 0 y LTP después). Se corrigieron las dos aserciones (ráfaga desde t ≥ 1; signo en las neuronas sin ese evento) y se registró el desvío en results/corte_rust/criterios.json |
| 2026-12-11 | Sueño | Sueño en bloque de la línea de base | El +0.09 de f5 no se reproduce en main; justo después de dormir, el sistema lento baja | f5 se midió con una versión vieja de la red, y el escenario CD ya está en el techo del entrenamiento conjunto |
| 2026-12-11 | Sueño | Sueño con presupuesto de repaso reducido y eficiencia (CD, `agent/sueno`) | No discriminan. Con menos repaso, A retiene igual o mejor lo viejo: `slow_old` en el ciclo 0.838 (repaso completo), 0.856 (1/2), 0.867 (1/4) y 0.859 (1/8). El conjunto queda por debajo de A: 0.814, 0.800 y 0.782 | Con `ace` la vigilia no deprime lo viejo, así que no hay olvido que consolidar. El lento no está sesgado hacia lo reciente: cada salida dispara entre 0.105 y 0.136 contra 0.125. Los errores son la frontera pulóver/abrigo y remera/camisa. El repaso equilibra esa frontera a favor de lo nuevo |
| 2026-12-11 | Sueño | Desaprendizaje desde ruido (Hopfield 1983) en el almacén (`agent/sueno`) | Se descarta en esta red | La relajación desde ruido cae siempre en un episodio verdadero (coseno ≥ 0.9; 0 espurios de 56): la memoria de prototipos no tiene atractores espurios sobre los que actuar |
| 2026-12-11 | Sueño | Piezas del sueño C, D y E en CD (`agent/sueno`) | `slow_old` en el ciclo: A 0.838, B 0.826, C 0.840, D 0.838, E 0.830; ninguna llega a A + 0.05 ni suma sobre la anterior | CD está en el techo del entrenamiento conjunto: no hay olvido que consolidar |
| 2026-12-11 | Sueño | Sueño en chainF con 1/16 del repaso (`agent/sueno`) | Ninguna pieza cierra el 30 % de la brecha con el conjunto en las 3 semillas (C +0.114 en promedio, −0.027 en una) | Dentro del ruido: el placebo E − D, que solo cambia la secuencia aleatoria, da hasta +0.135 |
| 2026-12-11 | Sueño | Cambio de etiqueta y renombre con sueño (`agent/sueno`) | Ninguna pieza mejora a A | A ya está en el techo: 0.93 a los 200 pasos, sin daño a los vecinos |
| 2026-12-11 | Sueño | Regla oculta tipo Wagner (`agent/sueno`) | 0 de 20 semillas adoptan el atajo, despiertas o dormidas | La clave se aprende de una vez con la regla delta o no se aprende: no hay conocimiento implícito que el sueño pueda cruzar, y ninguna pieza aprende por correlación |
| 2026-12-11 | Sueño | Sueño de `Cortex` | Se borra: ninguna pieza cumplió su criterio en ningún escenario | La red esquiva el olvido con `ace` y el almacén parejo. Las piezas quedan en `bioelastic/sueno.py` para la red nueva, que debe sumar plasticidad sin etiqueta |
| 2026-12-11 | Línea de base | Cierre del anillo con preguntas de aprendizaje (`cogmap`) | La red única da cierre 0.0 con y sin `cogmap` (100 bloques, semilla 0, idénticos bit a bit); la versión anterior de este documento daba 1.00 | El 1.00 se midió con `cogmap` + neuromoduladores (borrados en la orquesta) y la configuración previa a la red única; con la orquesta, la franja de `cogmap` no se abre (en 100 bloques se abren `back` y `prev_io`). Sin bisección todavía |
| 2026-12-11 | Línea de base | Reproducción de la batería rápida registrada en 1f1680d con el código de la referencia 265ff0f (etapa 0, `experiments/reproducir.py`, tolerancia bit a bit) | `thinker_bateria` no se reproduce en las semillas 2 y 4: transitiva_7 da 1.000 contra 0.986 (s2) y 0.967 contra 0.957 (s4), y transitiva_6 en s4 da 0.00 contra 1.00. Las semillas 0, 1 y 3 y la reversión en las 5 son idénticas; la media de transitiva_7 pasa de 0.978 a 0.983 | Bisección sobre los commits entre 1f1680d y 265ff0f con la semilla 4: el cambio entra con 71fa3ec, que borra la regla de crédito `en_curso` del Thinker. La ablación que justificó el borrado se midió solo con las semillas 0 y 1 (`results/estabilidad/1f1680d36a92~en_curso/`), donde da idéntico. La batería registrada en la referencia quedó desactualizada respecto de su propio código |
| 2026-12-11 | Línea de base | Re-veredicto del borrado de `en_curso` con la regla vigente de la poda y todas las semillas, sin el atajo «sin uso» (criterio fijado antes de medir: `results/poda/criterios_en_curso.json`). A: main con la regla restaurada (2c47ac1); B: A con la regla apagada, idéntico bit a bit a main en las semillas 0 a 4 | `thinker_bateria`, 20 semillas: la reversión de la semilla 17 pasa de 4.0 a 8.0 errores, sobre el piso de 6. Por la regla fijada, la prueba empeora y `en_curso` se restaura (revert acotado de 71fa3ec, golden de thinker regenerado, tests verdes). Superado el 2026-12-12: con la regla simétrica de 5.2 se vuelve a borrar. Cambian 7 de 20 semillas; la media de transitiva_7 queda igual, 0.975, y la de la reversión baja sin la regla, de 3.13 a 2.70 errores, con ruido 1.93. Con la regla, la semilla 16 queda sobre el piso, 9.7 errores, y sin ella da 2.3. El resto de las pruebas no se midió completo: la decisión ya estaba (`poda.py`, paso 4); `results/poda/reveredicto_en_curso.json`. Con la regla restaurada, la batería rápida de main (0e7046b, `results/estabilidad_0e7046bbab4b.md`) da idéntico a la registrada en 1f1680d en las 65 condiciones, todas las métricas salvo tiempos; es la batería registrada vigente | Causa del error de procedimiento: el paso 2 de `poda.py` declara «sin uso» una prueba idéntica en las semillas 0 y 1, pero una regla puede no actuar en dos semillas y actuar en otras. `eco` se borró con el mismo atajo y no se volvió a verificar. El piso por semilla es asimétrico: marca la semilla que cruza en B aunque otra cruce en A; con 20 semillas, cada variante tiene una semilla de 20 sobre el piso de la reversión |
| 2026-12-10 | Mundo | Crítico del aprendiz de tres factores | V oscilaba ±70 y la política quedaba fija en una acción | Paso efectivo η·\|φ\|²/(1−γλ) mayor que 1 con trazas largas; se normaliza por 1+\|φ\|² |
| 2026-12-10 | Mundo | Ínsula (valor de la firma del acuse) | 3 de cada 10 agentes morían de hambre frente a una fuente real con pago a la vista | Aprendía "esta firma no paga" de sus propias apuestas erradas y devaluaba la fuente real; ahora solo una transacción correcta (visible en el acto) entra a la predicción rápida |
| 2026-12-10 | Mundo | Progreso de aprendizaje rectificado | Daba progreso a la fuente de ruido puro | El ruido del propio error, rectificado, parece descenso; se descuentan 2 errores estándar |
| 2026-12-10 | Mundo | Pavlov con TD de un paso sobre trazas | Saturaba y extinguía en cada final de estímulo | Sin estado durante la demora la omisión aparece al apagarse el estímulo; se aprende por ventana (Monte Carlo) con H = 3τ |
| 2026-12-10 | Línea de base | Reglas de crédito `eco` y `en_curso` | No aportan nada medible: borradas. `en_curso` se restauró el 2026-12-11 | Resultados idénticos bit a bit sin ellas en las semillas 0 y 1; sin `en_curso`, las semillas 2 y 4 de `thinker_bateria` cambian (fila de la reproducción, 2026-12-11) |
| 2026-12-10 | Línea de base | Compuerta `gate` encendida por defecto | La transitiva_7 cae de 0.978 a 0.436 en las 5 semillas | Cambia cómo entran las elecciones en todo el Thinker; se borra del código |
| 2026-12-10 | Línea de base | Prueba de Harlow (aprender a aprender) | Da 0.0 desde 2580101 | Se midió sin compuerta: los dos objetos llegan juntos al foco y EMITIR solo responde con uno. Queda como regresión conocida y como guarda en la batería |
| 2026-12-08 | Línea de base | Silencio de la causa vieja (F13) | La semilla 11 cae de 0.885 a 0.58 | Ver [estabilización de la línea de base](#6511-estabilización-de-la-línea-de-base) |
| 2026-12-04 | Línea de base | Área visual SoftHebb | Con ruido cae muy por debajo de la base: CIFAR 0.361 contra 0.457 | El diccionario no converge en una pasada: SNR 0.68 contra 1.59 |

## 8. Trabajo en curso y limitaciones

### 8.1 Trabajo en curso

- **Etapa 4, anticipar por necesidad, cumplida** ([6.2](#62-mundo-digital-y-etapa-4)). Recorrido: necesidad 1
  y 2, con el cerebro en spikes, no ganaron al reservorio; el banco de conjunciones ubicó la causa
  en el transporte del error por la ráfaga y en el ruido de conteo, y su ronda 3 eligió el sustrato
  en tasas; necesidad 2t no cumplió por poco contra el reservorio; necesidad 3 confirmó el cerebro
  con semillas nuevas; necesidad 4, la prueba de salida, cumplió 3 de 4 criterios con g2 y el
  default volvió a aprender siempre; necesidad 5, con la compuerta g3, dio el mismo resultado, con
  la pérdida de anticipación en el primer tercio de la vida; necesidad 6, con un período crítico
  igual a la crianza y después g3, cumplió los 4 criterios. Con la salida en log-odds, en W4, el
  criterio 3 se sostiene: 30 % menos de energía de aprender que aprender siempre, con la vida no
  inferior y la anticipación 0.016 más baja, dentro del margen
  ([6.17](#617-la-etapa-4-con-la-salida-en-log-odds-la-compuerta-en-w4)). Los pasos propuestos están
  en [Lo que sigue](#lo-que-sigue).
- **Pendiente: saturación de las ocultas con la plasticidad.** En necesidad 4, la fracción de
  unidades ocultas saturadas o apagadas (media de la ventana de 1 000 pasos > 0.95 o < 0.01) crece
  con la vida. En la última ventana es 0.076 en g2 y 0.077 en aprender siempre, contra 0.007 sin
  plasticidad y 0.006 en el reservorio. El máximo es 0.30 en g2 y 0.36 en aprender siempre. Pasa
  el criterio de estabilidad (≤ 0.25 en el 95 % de las vidas), pero en vidas más largas sería
  pérdida de capacidad ([6.2.7](#627-necesidad-4-prueba-de-salida-de-la-etapa-4)). En necesidad 6 la
  última ventana da 0.081 con el período crítico y 0.088 aprendiendo siempre, con máximos de 0.30 y
  0.28. Con la salida en log-odds, el default desde 6.12, en W4 la última ventana da 0.104 contra
  0.031 con la salida de H3c, y 6 de 272 vidas superan el umbral
  ([6.12](#612-error-de-salida-en-el-dominio-log-odds-prueba-formal)).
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
- **Salida en log-odds, en el default** ([6.12](#612-error-de-salida-en-el-dominio-log-odds-prueba-formal)).
  Cumplió los cuatro criterios preinscritos en W4. Queda abierto su costo: más olvido en los bancos,
  que W4 no mide.
- **Velocidad por modo local, en el default** ([6.14](#614-velocidad-propia-por-modo-local-prueba-formal)).
  Ganó en los bancos y, en W4, en vida, anticipación y reaprendizaje, con el balance corregido por la
  auditoría de 6.15. Quedan abiertos sus costos en los bancos: más olvido en el permutado de HLOP y
  aprendizaje lento dentro de cada tarea en el dividido por clases.
- **Etapa 5, memoria y aprendizaje continuo, en curso.**
  - La primera prueba, marcado y captura ([6.7](#67-consolidación-por-marcado-y-captura-etapa-5-primera-prueba)), ganó en el permutado de A-GEM y no en el de HLOP.
  - La segunda ([6.8](#68-proyección-ortogonal-hebbiana-etapa-5-segunda-prueba)) y la tercera ([6.9](#69-proyección-con-necesidad-y-mundo-con-recurrencia-etapa-5-tercera-prueba)), proyección ortogonal hebbiana, ganan en los dos.
  - W4, validado, es el mundo de evaluación ([6.10](#610-un-mundo-en-el-que-la-inteligencia-paga-w4-etapa-5-cuarta-prueba)). Ahí el default ya recuerda las estaciones
    y la proyección solo agrega costo. W5, con ausencias largas, no se pudo validar ([6.11](#611-memoria-de-largo-plazo-w5-etapa-5-quinta-prueba)): la
    proyección queda como candidata de bancos.
  - La proyección queda como candidata fuera del default (regla 6 de
    [2.5](#25-plan-de-investigación-por-etapas)).
  - La séptima ([6.16](#616-proyección-con-necesidad-y-salida-en-log-odds-etapa-5-séptima-prueba)),
    la proyección con la salida en log-odds, supera a cada pieza sola en los dos permutados y falla
    el control de daño en el de A-GEM: no reemplaza a `h3c_hlopn`.
  - La sexta, sueño con repaso generativo ([6.13](#613-sueño-con-repaso-generativo-etapa-5-sexta-prueba)), gana en los tres bancos. La octava ([6.18](#618-sueño-con-salida-en-log-odds-y-sueño-en-w4-etapa-5-octava-prueba)):
    con la salida en log-odds no mejora con claridad, y en W4, que no pasó su control de validez,
    dormir cuesta vida. El sueño queda como candidato fuera del default.
  - La novena ([6.23](#623-sueño-por-necesidad-etapa-5-novena-prueba)), sueño por necesidad, gana en los bancos y daña W4 con memorias falsas. La décima
    ([6.26](#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)), con episodios reales y ratos seguros,
    gana en los bancos y no daña W4 ni, con 90 vidas nuevas, el Pong que evoluciona. La primera queda como candidata y la segunda es el
    default desde 0.3.0.
- **Balance de energía auditado** ([6.15](#615-auditoría-del-balance-de-energía)). El balance por
  paso incluye desde ahí la penalidad de las apuestas erradas y el daño; las vidas nuevas llevan el
  libro de energía por agente.
- **Comparación externa** ([9.1](#91-comparación-externa)), ronda 1 medida: en MNIST permutado
  y dividido de una pasada, la red queda al nivel de SGD sin protección. Las brechas medidas son,
  en este orden, el olvido, la velocidad en una pasada y, en el dividido por clases, la falta de
  repaso. Con la salida en log-odds, la velocidad en una pasada se acerca a SGD (6.4 puntos en el
  permutado de A-GEM, antes 25.5) y el olvido crece.
- **Batería de juegos** ([6.21](#621-batería-de-juegos-breakout-mountaincar-y-cartpole)): Breakout,
  MountainCar y CartPole medidos. En curso, la prueba de maestría de Breakout
  ([6.22](#622-breakout-prueba-de-maestría)), con vidas de hasta 3 millones de pasos, y el
  diagnóstico con moldeado en MountainCar.
- **En pausa:**
  - Mundo digital, fase 4b (`agent/mundo`): evolución de genomas, en la época 123 de
    `f4b_tasa0_s1`; la semilla 0 está completa. Se retoma con `experiments/lanzar_fase4b.sh`
    (caché reanudable) cuando se cumplan las etapas previas del plan. Diseño preinscrito y enmienda en
    `results/mundo/criterios_fase4b.json`.
  - Las líneas de la línea de base, en [8.4](#84-líneas-de-la-línea-de-base-en-pausa).

### 8.2 Limitaciones

- Ningún proyecto con arquitectura cerebral llegó a razonar como una persona; este camino no tiene
  el éxito garantizado.
- Con 2 CPU se prueba el principio a escala chica. Aun pagando solo por spike, un cerebro humano
  en tiempo real necesita entre 10⁷ y 10⁹ veces más eventos por segundo que esta máquina.
- Las firmas de acceso consciente se pueden medir; la experiencia subjetiva, no.
- El cerebro vigente se midió en W2, W4, tres bancos externos y cuatro juegos (Pong, Breakout de
  MinAtar, MountainCar y CartPole), siempre con ocultas chicas, de 32 a 128 unidades. Su
  comportamiento a escalas mayores no está medido.
- La velocidad por modo ([6.14](#614-velocidad-propia-por-modo-local-prueba-formal)) compara cada modo con la
  potencia media de la entrada de la capa, una estadística de población, y resuelve la inhibición
  lateral ordenada en forma cerrada: es un análogo funcional del circuito, no una regla estrictamente
  por neurona. En los bancos externos el ahorro de spikes de inferencia no descuenta el costo del
  circuito lateral; en W4 sí se cobra.
- El examen único ([5.9](#59-examen-único)) usa pocas semillas por mundo, 5, y 2
  en dos bancos. Con la regla simétrica de 5.2, McNemar exacto no puede marcar con n = 2 (p mínimo
  0.25) y con n = 5 solo marca 5 de 5 (p = 0.031). Es un filtro de regresiones groseras: «sin
  efecto» quiere decir «no detectado», no equivalencia, y «inducida» puede ser falta de potencia en
  los otros mundos. Las decisiones de default salen de pruebas preinscritas con más semillas.
- **Localidad del crédito.** No hay retropropagación global, pero el error de la salida llega a las
  ocultas por matrices de retroalimentación fijas al azar: es transporte de crédito sin gradiente,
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
  fallan, ver la [comparación](#92-línea-de-base-batería-de-comparación). Las causas medidas son
  de diseño:
  - no ajusta ni los comandos que vio;
  - casi nunca decide terminar la respuesta;
  - guarda prototipos de comandos enteros, no significados por palabra;
  - pierde el orden de las palabras.

  La curva es plana entre 1 y 8 % de los datos. El Thinker razona sobre tareas formales chicas;
  no hay evidencia de razonamiento en lenguaje natural ni en dominios abiertos. MLC con
  demostraciones del episodio llegó después a 0.80 ± 0.08, ver [6.5.2](#652-razonamiento-sobre-símbolos).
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
    `cogmap`, `emit_credit` y el árbitro ([6.6](#66-poda-por-ablación));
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
  de 46.9 a 73.1 %, lejos del 89 a 95 % publicado ([6.9](#69-proyección-con-necesidad-y-mundo-con-recurrencia-etapa-5-tercera-prueba), [9.1](#91-comparación-externa));
- (b) la velocidad en una pasada: el acierto en línea queda 22 a 26 puntos debajo de SGD;
- (c) el reaprendizaje lento después de un cambio de reglas: mediana de 2 503 pasos contra 321 de la
  tabla ([6.2.9](#629-necesidad-6-período-crítico-y-salida-de-la-etapa-4));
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
  [3.8](#38-consolidación-contra-la-interferencia)) y la inhibición lateral antihebbiana decorrela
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
  ([6.9](#69-proyección-con-necesidad-y-mundo-con-recurrencia-etapa-5-tercera-prueba)), con una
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
  calculado junto con la tasa de eventos ([4.1](#41-arquitectura-vigente-el-cerebro-en-tasas)). Lo
  que la fase agregaría se reduce a tres operaciones:
  - enrutar multiplicando una vía, lo mismo que las compuertas de contexto de
    [3.8](#38-consolidación-contra-la-interferencia), que necesitan inferir el contexto;
  - unir conceptos sumando fases, medido en el concepto 4 (fase128);
  - que la predicción vieja no bloquee el aprendizaje de la nueva, la función propuesta para las
    fases theta. En tasas, ese bloqueo existe y tiene una causa concreta: la saturación de la salida
    (concepto 5).
- **Veredicto.** No se puede decir en tasas: no hay una prueba de minutos que separe la fase de lo
  que ya miden los conceptos 4 y 5. Se reabre si el sustrato vuelve a spikes
  ([4.3](#43-núcleo-en-spikes-motor-rust-y-corte-de-comparabilidad)), donde la fase es un canal real.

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
- **Prueba.** El banco de conjunciones ([6.2.4](#624-banco-de-conjunciones-la-causa-y-el-sustrato)),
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
  [6.12](#612-error-de-salida-en-el-dominio-log-odds-prueba-formal): cumplió y pasó al default. Predicción a preinscribir: la mediana de pasos para volver al 90 % del
  acierto previo baja de 2 503 a menos de 1 000 en W2
  ([6.2.9](#629-necesidad-6-período-crítico-y-salida-de-la-etapa-4)) y de 1 112 con reglas nuevas en
  W4 ([6.10](#610-un-mundo-en-el-que-la-inteligencia-paga-w4-etapa-5-cuarta-prueba)), sin acortar la
  vida.

**Orden propuesto para las pruebas formales.**

1. Salida en log-odds en el cerebro, en W2 y en W4, el mundo de evaluación: (c); y en los bancos
   externos: (b). **Hecha** ([6.12](#612-error-de-salida-en-el-dominio-log-odds-prueba-formal)):
   cumplió los cuatro criterios en W4 y pasó al default.
2. Velocidad por modo con salida en log-odds en los bancos externos de una pasada: (b). **Hecha**
   en versión local ([6.14](#614-velocidad-propia-por-modo-local-prueba-formal)): ganó en los
   bancos y en W4, y pasó al default con el balance corregido por la auditoría de 6.15.
3. Capa rala fija en el cerebro, con la energía contada: (b) y composición. **Hecha**
   ([6.20](#620-capa-rala-fija-en-el-cerebro-prueba-formal)): en W4 anticipa +0.014 y vive 3 624
   pasos menos, porque la capa cuesta más energía de la que devuelve; no pasa al default y queda como
   candidata.
4. Consolidación suave por modo como proyector de la proyección vigente, con el disparo por
   sorpresa: (a).
5. Historia por retardos, solo en un mundo con dependencias más largas que el par actual y anterior y
   con largo de ciclo variable: (d).

Quedan fuera: las trazas de Laplace tal cual, que no ganaron a los retardos del mismo tamaño en los
horizontes medidos, y la fase en tasas. Ninguna prueba de esta sección atacó (e).

### 8.6 Revisión de lo descartado

Relectura de lo que quedó fuera del default, de 6.7 a 6.34, en el [registro negativo](#7-registro-de-resultados-negativos) y entre
las piezas borradas del código, con la regla 9 de [2.5](#25-plan-de-investigación-por-etapas). Metadato: 2026-12-26. No se corrió nada
nuevo. Una pérdida cuenta como daño si su IC del 95 % queda entero del lado malo y su media llega al 10 % del valor del default. Ganar
en una prueba vieja no garantiza ganar hoy: donde el control era un default anterior, se dice.

**Grupo 1. Quedaron fuera por un corte, por la exigencia de dos mundos o por falta de vidas: vuelven a la cola.** En orden de
ganancia esperada y costo. El costo es de CPU en la máquina actual.

| Pieza | Qué gana [IC 95 %] | Qué pierde o queda en duda [IC 95 %] | Por qué quedó fuera | Qué falta y costo |
|---|---|---|---|---|
| 1. Sueño de episodios ([6.26](#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)) | Acierto final en los tres bancos: +41.2 [38.6, 43.8], +20.4 [18.9, 21.8] y +16.2 [15.1, 17.3] puntos | Pong que evoluciona: −1.85 niveles [−3.48, −0.22] en 20 vidas, un 13 %, que contaría como daño; en 40 piloto, −0.30 [−0.98, 0.38] | Un mundo que empeora en el examen | Nada: con 90 vidas nuevas, −0.12 niveles [−0.61, 0.36]. **En el default desde 0.3.0** |
| 2. Silencio de la vida, explorar solo cuando nada enseña ([6.35](#635-el-silencio-de-la-vida-explorar-solo-cuando-nada-de-lo-que-pasa-enseña)) | MountainCar: +26.1 de retorno [15.5, 36.6]; Acrobot: +123.1 [42.1, 204.1] (IC 97.5 %) | W4: −2 922 pasos [−4 641, −1 203], un 10 %, después del destete | Mínimo de 5 de 10; medida después con la regla 9 | Nada: la forma corregida, que no explora mientras lo que sabe la sustenta, gana en los dos y no daña W4 (+443 [−905, 1 790]) ni otro mundo. **Entra a la versión nueva** |
| 3. El crítico lee solo la entrada ([6.34](#634-velocidad-por-modo-y-tasa-por-separado-qué-quitó-cada-cambio)) | MountainCar, piloto: 4 de 10 llegan, contra 0 | Sin medir en otros mundos | No se rechazó: es nueva | Piloto en cuatro mundos, 1 h; prueba, unas 9 h |
| 4. Modo de bajo consumo ([6.30](#630-modo-de-bajo-consumo-la-deuda-baja-la-actividad-de-las-ocultas)) | 18 a 33 % menos de spikes en los juegos | Pong que evoluciona: −0.55 niveles [−1.35, 0.25]; el extremo es un 9.4 %, dentro del margen. En duda la sesión de Pong y Breakout | Un mundo no concluyente y empate con una red más chica | W4, 136 pares: 1.6 h. No mejora el aprendizaje |
| 5. Retroalimentación que aprende (Kolen-Pollack), hoy fija al azar | Nunca se midió con un criterio | Nunca se midió | Borrada del núcleo en spikes por la regla de red única; la red en tasas la conserva sin usar | Llevarla al cerebro; piloto en W4 y dos bancos: 1 h |
| 6. Tercer factor en las ocultas ([6.25](#625-velocidad-de-aprendizaje-repaso-despierto-y-tercer-factor-en-las-ocultas)) | Breakout: +1.10 ladrillos [−0.50, 2.70], en duda | Nada demostrado: Pong, tasa final +0.001 [−0.025, 0.027] con 100 vidas; W4, vida +14 [−791, 819]. Gasta 6 % más en Breakout | No ganó en ningún mundo con 20 vidas en Breakout | Breakout, 60 pares: 2.5 h |
| 7. Predicción larga ([6.28](#628-curiosidad-y-memoria-temporal-la-novedad-como-premio-y-la-predicción-larga)) | Pong que evoluciona: +0.83 niveles [−0.07, 1.73], en duda | W4: anticipación −0.004 [−0.008, −0.000], menor. Gasta 11 a 36 % más | No ganó en ningún mundo con 30 vidas | Pong, 90 pares: 3 h |
| 8. Valor de lo desconocido, peso 10 ([6.29](#629-curiosidad-por-progreso-al-aprender-y-el-valor-de-lo-desconocido)) | MountainCar, piloto: 8 de 10; CartPole: llega 3 324 pasos antes [1 025, 5 623] | Pong, tasa final −0.070 [−0.143, 0.002], en duda | Una de seis medidas bajo el corte | Reserva de la 2, que hace lo mismo sin escribir en el actor |
| 9. Temperatura por la tendencia ([6.24](#624-regulación-compuerta-de-la-acción-y-temperatura-por-la-tendencia)) | MountainCar: 16.7 spikes menos por paso [7.1, 26.3] | Pong que evoluciona: −1.24 niveles [−2.77, 0.29], en duda | Ganaba en un solo mundo | Pong, 90 pares: 3 h. Ganancia esperada casi nula |

**Compatibles para ir juntas en la versión nueva: 1, 2, 3, 4 y 5.** Actúan en lugares distintos: el sueño, la elección del acto, el
crítico, el umbral de las ocultas y la retroalimentación. Están comprobadas juntas en el código solo la 1 y la 2. La 6 también cabe, pero escribe en las
mismas ocultas que el sueño. La 7 hoy no se combina con el sueño, y la 8 no se combina con la 2.

**Grupo 2. Sirven en ciertas condiciones, o se midieron contra una red que ya no es el default.**

| Pieza | Dónde sirve | Dónde falla | Qué haría falta |
|---|---|---|---|
| Consolidación en la sinapsis ([6.27](#627-consolidación-en-la-sinapsis-variables-lentas-en-el-actor-el-crítico-y-toda-la-red)) | Política madura y mundo quieto: de 82 a 14 errores en 10 vidas de Pong | Mundo que evoluciona: −1.4 niveles [−2.2, −0.6], un 14 %. Desde el nacimiento, peor en 6 piloto, sin IC | Saber cuándo el mundo está quieto. Cuatro señales propias no alcanzaron ([6.32](#632-elegir-entre-la-red-que-aprende-y-su-promedio-diagnóstico-previo-y-cierre-de-la-línea)). Sirve donde se sepa de antemano |
| Dos vías con vínculo sujeto a la necesidad ([6.31](#631-actor-de-dos-vías-con-el-vínculo-sujeto-a-la-necesidad-diagnóstico-previo)) | Mundo quieto: 3.0 errores menos por vida, de 4 [1.3, 4.7] | Tras un salto de 8 niveles, 21 % más de errores. Cuando evoluciona, −0.85 niveles [−1.64, −0.06], un 8 %: menor que el margen | Una vida entera, no desde una copia madura |
| Repaso despierto ([6.25](#625-velocidad-de-aprendizaje-repaso-despierto-y-tercer-factor-en-las-ocultas)) | W4: anticipa +0.006 [0.002, 0.011]. Breakout: +2.43 ladrillos [−0.09, 4.94], en duda | W4: −3 385 pasos [−4 633, −2 136], un 12 %, por energía: sin cobrarlo, +346 en piloto. Pong, tasa final: −4 %, menor | Que cueste menos: repasar menos, o solo donde la energía sobra |
| Curiosidad, la novedad como premio ([6.28](#628-curiosidad-y-memoria-temporal-la-novedad-como-premio-y-la-predicción-larga)) | MountainCar: +41.9 de retorno [26.3, 57.5], 13 de 20 vidas | Sesión de Pong: −0.57 [−0.86, −0.28], un 43 %. CartPole: −56 [−96, −15], un 13 % | No escribir el premio en el actor: es lo que hace el silencio de la vida |
| Explorar en la elección, sin silencio ([6.33](#633-explorar-en-la-elección-y-no-en-el-aprendizaje)) | MountainCar, piloto: 10 de 10 llegan | Sesión de Pong: −0.50 [−0.64, −0.37], con 11 883 pasos de atraso | El silencio de la vida, que en Pong no muestra daño en piloto (6.35) |
| Proyección ortogonal con necesidad ([6.9](#69-proyección-con-necesidad-y-mundo-con-recurrencia-etapa-5-tercera-prueba), [6.16](#616-proyección-con-necesidad-y-salida-en-log-odds-etapa-5-séptima-prueba)) | Los dos permutados: +26.2 y +11.3 puntos; 86.0 % en el de HLOP con la salida en log-odds | W4: −2 067 pasos [−2 963, −1 170], un 19 %, contra el default anterior a 6.12. No sirve en el dividido | Escribirla junto con la velocidad por modo: las dos cambian la misma traza y hoy se excluyen. Los permutados ya los cubre el sueño |
| Marcado y captura ([6.7](#67-consolidación-por-marcado-y-captura-etapa-5-primera-prueba)), borrada, en bff7a9f | Permutado de A-GEM: +18.5 puntos [14.6, 22.4], contra un default viejo | Dividido: −4.9 [−8.3, −1.5], un 26 % | Nada por ahora: la proyección y el sueño ganan más en el mismo banco |
| Sueño por presión ([6.18](#618-sueño-con-salida-en-log-odds-y-sueño-en-w4-etapa-5-octava-prueba)) | Permutado de A-GEM: 87.6 %, 4 puntos más que el de episodios, sin parear y con 20 veces más repasos | W4: −1 982 pasos [−3 413, −550], un 11 %, contra el default anterior a 6.14 | Dar más repasos al sueño de episodios |
| Unión por fases y ramas dendríticas ([8.5](#85-líneas-exploratorias-cambios-de-dominio)) | Banco de conjunciones: +5.0 [2.8, 7.2] y +3.0 [0.9, 5.1] puntos en línea, contra la salida de H3c | Nunca estuvieron en el cerebro ni se contó su energía | Medirlas con el default de hoy y con la energía contada, que fue lo que frenó a la capa rala |
| Consolidación suave por modo (8.5) | Final +3.9 puntos [3.3, 4.6] en un permutado corto, con álgebra exacta | Sin versión local | Un proyector incremental y local |
| Historia por retardos (8.5) | Reglas que vuelven | En W2 a W4 aprende el largo fijo del ciclo | Un mundo con ciclos de largo variable |
| Sin modos y tasa 0.1, el default de 6.12 (6.34) | MountainCar: 14 de 40 llegan, contra 2 | W4: −11 819 pasos [−15 079, −8 560], un 42 % | No volver: recuperar esa exploración con la pieza 3 |

**Grupo 3. Daño demostrado y grande: siguen fuera.**

| Pieza | Cifra |
|---|---|
| Sueño por necesidad con hipocampo de factores ([6.23](#623-sueño-por-necesidad-etapa-5-novena-prueba)) | W4: −7 093 pasos, un 25 %, y −0.065 de anticipación [−0.079, −0.050]. La reemplaza el sueño de episodios |
| Capa rala fija, sumada a las ocultas ([6.20](#620-capa-rala-fija-en-el-cerebro-prueba-formal)) | W4: −3 624 pasos [−4 677, −2 570], un 13 %; permutados: −15.1 y −11.3 puntos. Anticipa +0.014 en W4. En lugar de la primera oculta no se midió |
| Valor de lo desconocido con peso 100 | Pong, tasa final: −0.273 [−0.399, −0.147]; CartPole: −178 pasos [−246, −110] |
| Aprender solo con hambre (necesidad 3, [6.2.6](#626-necesidad-3-confirmación-del-cerebro-y-compuerta-por-defecto)) | −3 966 pasos de vida [−7 566, −366] y −0.13 de anticipación. La reemplaza g3 |
| Regla de la búsqueda evolutiva, en spikes ([6.1.5](#615-etapa-3-crédito-entre-capas)) | −13.3 puntos en la tercera capa [−15.4, −11.2] |
| Inhibición lateral local contra el colapso de dimensión, en spikes | De 30.4 a entre 28.0 y 18.4 puntos, en piloto y sin IC |

**Ni ganan ni dañan.** La compuerta de la acción (6.24) empata en los cinco mundos, porque casi nunca cierra. El progreso al aprender
(6.29) y elegir entre la red y su promedio (6.32) no se construyeron: la señal que necesitan no está. Las piezas borradas del núcleo en spikes
para frenar la deriva, la heterosináptica de suma cero y el escalado de los pesos, no cumplieron esa función. Las de la primera
generación, `Cortex` y el `Thinker`, son de otra red y no se trasladan.

## 9. Comparación con referencias publicadas

### 9.1 Comparación externa

Criterios en `results/externo/criterios_comparacion_1.json`, preinscritos antes de calibrar
(d012577), con una enmienda antes de medir: la regla del borde de la grilla (fa5ee50).
Hiperparámetros fijados en las semillas piloto antes de medir (d7f047b). Banco en
`experiments/exp_externo.py`, tests en `tests/test_externo.py` y resumen en
`results/externo/resumen_1.json`. Es una medición: la red no cambió. Metadato: 2026-12-20.

**Qué se compara.** La red del proyecto en su mejor configuración vigente (`h3c`) es la red del
cerebro por defecto ([4.1](#41-arquitectura-vigente-el-cerebro-en-tasas)): tasas de dos
compartimentos con la regla de ráfagas H3c, enseñanza local en el apical de salida y
retroalimentación fija al azar capa por capa. Un test verifica que con lote 1 es paso a paso la red
de `CerebroTasas`. La plasticidad está siempre encendida, como en el cerebro por defecto, y la
etiqueta es la enseñanza del apical de salida. No tiene cabeza por tarea, ni memoria de ejemplos, ni aviso de cambio de tarea. Se compara:

- contra reimplementaciones locales del mismo tamaño y en las mismas condiciones:
  - en la misma red en tasas: fa, DFA, bp online y el reservorio, la misma red con las ocultas
    fijas;
  - el perceptrón ReLU con softmax de las publicaciones (`van`), y dos consolidaciones sinápticas
    sobre él, EWC e inteligencia sináptica (SI);
- contra las cifras publicadas de cada protocolo.

**Bancos.** Tres protocolos publicados de una sola pasada: cada imagen de entrenamiento se ve una
vez, sin reentrenar, y el olvido se mide en el test de cada tarea. Las tasas de aprendizaje se
eligieron en las semillas piloto 100 y 101 y la medición usa las semillas 0 a 9.

| Banco | Protocolo | Fuente |
|---|---|---|
| `pmnist_agem`: MNIST permutado | 20 permutaciones: 3 para calibrar y 17 medidas; 60 000 imágenes por tarea; lotes de 10; red 784-256-256-10 con cabeza única | [Chaudhry et al. 2019](https://arxiv.org/abs/1812.00420), tabla 4 (5 corridas) |
| `pmnist_hlop`: MNIST permutado | 10 permutaciones; 60 000 imágenes por tarea; lotes de 64; red 784-800-800-10 con cabeza única | [Xiao et al. 2024](https://arxiv.org/abs/2402.11984), tabla 2 (una semilla) |
| `smnist_mir`: MNIST dividido por clases | 5 tareas de 2 dígitos; 1 000 imágenes por tarea; lotes de 10; red 784-400-400-10 con cabeza única de 10 clases | [Aljundi et al. 2019](https://arxiv.org/abs/1908.04742), tabla 1 |

Medidas:

- **A:** acierto medio de test al final, sobre las tareas medidas.
- **Olvido F:** el de A-GEM, la caída media desde el mejor acierto de cada tarea.
- **A justo después de aprender:** el acierto de cada tarea al terminar de aprenderla; mide lo que
  entra en una pasada, sin el olvido.
- **Acierto en línea:** imágenes bien clasificadas antes de aprender de ellas, sobre todo el flujo.
- **Muestras hasta 0.9:** por tarea, imágenes hasta la primera ventana de acierto en línea ≥ 0.9
  (ventanas de 1 000 en los permutados y de 100 en el dividido). Si no llega, cuenta una ventana
  después del final de la tarea.
- **Spikes esperados por inferencia:** el conteo de 4.1, solo en las redes en tasas.
**Validación del banco.** El perceptrón ReLU sin protección reproduce las cifras publicadas del
mismo modelo: 50.7 % contra 47.9 % de VAN en `pmnist_agem` (LCA₁₀ 0.248 contra 0.26) y 15.6 %
contra 19.0 % de fine-tuning en `smnist_mir`. Las dos diferencias quedan dentro de la tolerancia
preinscrita de 5 puntos. En `pmnist_hlop`, las filas publicadas son redes de spikes entrenadas
con DSR, así que no se exige reproducción: van da 84.6 % contra 70.61 % del Baseline.

**MNIST permutado, protocolo de A-GEM** (17 tareas medidas; IC 95 % sobre 10 semillas).

| Aprendiz | A, % (IC 95 %) | Olvido F | A justo después de aprender, % | Acierto en línea, % | Muestras hasta 0.9 | Spikes esperados por inferencia |
|---|---|---|---|---|---|---|
| **h3c, red del proyecto** | **46.9** [43.7, 50.2] | 0.37 | 81.8 | 68.1 | 50 429 | 5 201 |
| h3c con marcado y captura, c 1 (etapa 5, [6.7](#67-consolidación-por-marcado-y-captura-etapa-5-primera-prueba)) | 65.4 [62.4, 68.5] | 0.22 | 86.1 | 76.9 | 56 324 | 5 862 |
| **h3c con proyección ortogonal hebbiana, τ 0.70 (etapa 5, [6.8](#68-proyección-ortogonal-hebbiana-etapa-5-segunda-prueba))** | **74.3** [72.4, 76.2] | 0.17 | 90.0 | 77.9 | 42 059 | 3 954 |
| h3c con proyección y necesidad, τ 0.70 (etapa 5, [6.9](#69-proyección-con-necesidad-y-mundo-con-recurrencia-etapa-5-tercera-prueba); candidata fuera del default) | 73.1 [70.6, 75.7] | 0.18 | 90.0 | 77.5 | 42 959 | 3 939 |
| **h3c con sueño con repaso generativo, Θ 30, r 16 (etapa 5, [6.13](#613-sueño-con-repaso-generativo-etapa-5-sexta-prueba); candidata fuera del default)** | **80.9** [78.9, 82.8] | 0.04 | 81.6 | 70.9 | 50 394 | 5 062 |
| **h3c con salida en log-odds y sueño (etapa 5, [6.18](#618-sueño-con-salida-en-log-odds-y-sueño-en-w4-etapa-5-octava-prueba))** | **87.6** [87.4, 87.8] | 0.05 | 92.5 | 88.4 | 20 547 | 5 061 |
| `h3c_lo_vm`, el default hasta la 0.3.0, sin sueño, semillas 30 a 39 ([6.23](#623-sueño-por-necesidad-etapa-5-novena-prueba)) | 63.1 [62.3, 63.9] | 0.27 | 88.6 | 80.4 | 60 018 | 2 610 |
| **`h3c_lo_vm` con sueño por necesidad, θ_on 0.02, semillas 30 a 39 ([6.23](#623-sueño-por-necesidad-etapa-5-novena-prueba); candidato fuera del default)** | **80.9** [80.7, 81.2] | 0.08 | 88.8 | 81.2 | 59 053 | 3 198 |
| `h3c_lo_vm`, el default hasta la 0.3.0, sin sueño, semillas 40 a 49 ([6.26](#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)) | 63.1 [61.8, 64.4] | 0.27 | 88.5 | 80.3 | 60 465 | 2 585 |
| **`h3c_lo_vm` con sueño de episodios, θ_on 0.02, semillas 40 a 49 ([6.26](#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)); default desde la 0.3.0, `h3c_lo_vm_se`** | **83.5** [83.2, 83.7] | 0.06 | 89.0 | 81.6 | 58 676 | 2 965 |
| h3c, muestra por muestra | 46.6 [43.9, 49.3] | 0.37 | 81.7 | 68.7 | 49 847 | 5 197 |
| fa | 46.8 [43.5, 50.1] | 0.37 | 81.8 | 68.2 | 50 394 | 5 201 |
| DFA | 43.2 [39.8, 46.6] | 0.18 | 59.8 | 50.1 | 53 629 | 4 100 |
| bp en la misma red en tasas | 53.4 [51.7, 55.0] | 0.45 | 95.4 | 91.2 | 10 312 | 1 155 |
| Reservorio | 31.3 [30.2, 32.5] | 0.41 | 70.0 | 50.6 | 61 000 | 2 145 |
| van: ReLU con SGD | 50.7 [49.3, 52.2] | 0.48 | 96.3 | 93.7 | 5 900 | — |
| EWC | 84.5 [82.8, 86.3] | 0.09 | 93.4 | 91.0 | 10 971 | — |
| SI | 87.3 [86.5, 88.1] | 0.06 | 93.2 | 90.6 | 13 388 | — |

Publicado ([Chaudhry et al. 2019](https://arxiv.org/abs/1812.00420), tabla 4; ninguno con reglas
locales):

- sin protección (VAN): 47.9 %, olvido 0.51;
- EWC 68.3 %, MAS 69.6 % y RWALK 85.7 %; PI, la inteligencia sináptica, no entrenó con los
  hiperparámetros de su validación cruzada;
- con memoria de ejemplos: GEM 89.5 % y A-GEM 89.1 %;
- PROG-NN, con una columna nueva por tarea: 93.5 %;
- todas las tareas juntas: 95.3 %.

h3c queda dentro del IC de VAN y debajo de todos los demás. La LCA₁₀ de h3c es 0.114, contra 0.26
de VAN y 0.29 de A-GEM. El EWC local (84.5 %) supera al publicado (68.3 %), con otra tasa de
aprendizaje y la Fisher acumulada en la única pasada.

**MNIST permutado, protocolo de HLOP** (10 tareas).

| Aprendiz | A, % (IC 95 %) | Olvido F | A justo después de aprender, % | Acierto en línea, % | Muestras hasta 0.9 | Spikes esperados por inferencia |
|---|---|---|---|---|---|---|
| **h3c, red del proyecto** | **70.3** [68.6, 71.9] | 0.17 | 86.0 | 70.6 | 60 990 | 13 077 |
| h3c con marcado y captura, c 0.0001 (etapa 5, [6.7](#67-consolidación-por-marcado-y-captura-etapa-5-primera-prueba)) | 70.3 [68.6, 71.9] | 0.17 | 86.0 | 70.6 | 60 990 | 13 077 |
| **h3c con proyección ortogonal hebbiana, τ 0.90 (etapa 5, [6.8](#68-proyección-ortogonal-hebbiana-etapa-5-segunda-prueba))** | **81.9** [81.7, 82.2] | 0.04 | 85.4 | 68.1 | 61 000 | 9 393 |
| h3c con proyección y necesidad, τ 0.90 (etapa 5, [6.9](#69-proyección-con-necesidad-y-mundo-con-recurrencia-etapa-5-tercera-prueba); candidata fuera del default) | 81.6 [81.2, 81.9] | 0.04 | 85.2 | 67.9 | 61 000 | 9 372 |
| h3c con sueño con repaso generativo, Θ 30, r 16 (etapa 5, [6.13](#613-sueño-con-repaso-generativo-etapa-5-sexta-prueba); candidata fuera del default) | 78.5 [76.7, 80.2] | 0.02 | 77.5 | 67.0 | 56 560 | 14 224 |
| **h3c con salida en log-odds y sueño (etapa 5, [6.18](#618-sueño-con-salida-en-log-odds-y-sueño-en-w4-etapa-5-octava-prueba))** | **86.8** [86.5, 87.2] | 0.03 | 89.3 | 84.3 | 50 810 | 14 218 |
| `h3c_lo_vm`, el default hasta la 0.3.0, sin sueño, semillas 30 a 39 ([6.23](#623-sueño-por-necesidad-etapa-5-novena-prueba)) | 72.4 [71.0, 73.8] | 0.20 | 90.8 | 85.1 | 38 770 | 7 208 |
| **`h3c_lo_vm` con sueño por necesidad, θ_on 0.02, semillas 30 a 39 ([6.23](#623-sueño-por-necesidad-etapa-5-novena-prueba); candidato fuera del default)** | **86.1** [86.0, 86.3] | 0.05 | 90.9 | 85.3 | 37 080 | 8 034 |
| `h3c_lo_vm`, el default hasta la 0.3.0, sin sueño, semillas 40 a 49 ([6.26](#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)) | 71.4 [70.3, 72.5] | 0.22 | 90.7 | 85.0 | 37 520 | 7 192 |
| **`h3c_lo_vm` con sueño de episodios, θ_on 0.02, semillas 40 a 49 ([6.26](#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)); default desde la 0.3.0, `h3c_lo_vm_se`** | **87.6** [87.4, 87.7] | 0.04 | 91.0 | 85.9 | 33 780 | 8 021 |
| fa | 70.3 [68.6, 71.9] | 0.17 | 86.0 | 70.6 | 60 990 | 13 077 |
| DFA | 74.1 [72.5, 75.8] | 0.14 | 87.0 | 72.5 | 60 870 | 13 272 |
| bp en la misma red en tasas | 69.4 [67.7, 71.1] | 0.25 | 91.9 | 83.5 | 27 480 | 7 269 |
| Reservorio | 56.3 [54.9, 57.7] | 0.29 | 82.3 | 65.5 | 61 000 | 6 676 |
| van: ReLU con SGD | 84.6 [84.0, 85.3] | 0.13 | 96.0 | 92.9 | 7 240 | — |
| EWC | 90.1 [89.6, 90.7] | 0.06 | 95.1 | 92.3 | 7 620 | — |
| SI | 91.8 [91.2, 92.3] | 0.03 | 94.2 | 91.7 | 8 090 | — |

Publicado ([Xiao et al. 2024](https://arxiv.org/abs/2402.11984), tabla 2; una semilla; redes de
spikes entrenadas con DSR):

- Baseline sin protección: 70.61 %, BWT −28.88;
- EWC 91.45 %, repaso de memoria 92.53 % y GPM 94.80 %;
- HLOP, con proyección por plasticidad hebbiana lateral: 95.15 %, BWT −1.30;
- todas las tareas juntas: 96.15 %.

h3c (BWT −17.5) queda en el nivel del Baseline, 24.9 puntos debajo de HLOP.

**MNIST dividido por clases, protocolo de MIR** (5 tareas; cabeza única de 10 clases).

| Aprendiz | A, % (IC 95 %) | Olvido F | A justo después de aprender, % | Acierto en línea, % | Muestras hasta 0.9 | Spikes esperados por inferencia |
|---|---|---|---|---|---|---|
| **h3c, red del proyecto** | **19.0** [18.1, 19.8] | 0.96 | 95.9 | 81.9 | 474 | 5 253 |
| h3c con marcado y captura, c 10 (etapa 5, [6.7](#67-consolidación-por-marcado-y-captura-etapa-5-primera-prueba)) | 14.1 [10.5, 17.6] | 0.71 | 71.1 | 63.8 | 768 | 5 695 |
| h3c con proyección ortogonal hebbiana, τ 0.70 (etapa 5, [6.8](#68-proyección-ortogonal-hebbiana-etapa-5-segunda-prueba)); sin capturas | 19.0 [18.1, 19.8] | 0.96 | 95.9 | 81.9 | 474 | 5 253 |
| **h3c con sueño con repaso generativo, Θ 30, r 16 (etapa 5, [6.13](#613-sueño-con-repaso-generativo-etapa-5-sexta-prueba); candidata fuera del default)** | **75.0** [71.3, 78.6] | 0.08 | 81.1 | 70.2 | 496 | 7 045 |
| h3c con el mismo sueño y 50 ejemplos crudos por clase (control) | 72.1 [62.9, 81.4] | 0.18 | 86.6 | 71.6 | 550 | 6 900 |
| h3c con sueño y proyección con necesidad | 77.3 [71.9, 82.6] | 0.07 | 82.8 | 70.7 | 516 | 6 781 |
| h3c con salida en log-odds y sueño (diagnóstico posterior, [6.13](#613-sueño-con-repaso-generativo-etapa-5-sexta-prueba)) | 79.0 [73.8, 84.3] | 0.20 | 95.2 | 89.9 | 302 | 7 119 |
| h3c con salida en log-odds y sueño, semillas 10 a 29 ([6.18](#618-sueño-con-salida-en-log-odds-y-sueño-en-w4-etapa-5-octava-prueba)) | 77.1 [73.4, 80.8] | 0.23 | 95.6 | 89.8 | 285 | 7 047 |
| `h3c_lo_vm`, el default hasta la 0.3.0, sin sueño, semillas 30 a 49 ([6.23](#623-sueño-por-necesidad-etapa-5-novena-prueba)) | 36.7 [35.3, 38.2] | 0.57 | 82.6 | 42.6 | 889 | 3 877 |
| **`h3c_lo_vm` con sueño por necesidad, θ_on 0.02, semillas 30 a 49 ([6.23](#623-sueño-por-necesidad-etapa-5-novena-prueba); candidato fuera del default)** | **81.2** [80.1, 82.3] | 0.07 | 86.4 | 52.5 | 884 | 4 131 |
| `h3c_lo_vm`, el default hasta la 0.3.0, sin sueño, semillas 50 a 69 ([6.26](#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)) | 38.6 [37.1, 40.0] | 0.55 | 82.3 | 42.1 | 905 | 3 810 |
| **`h3c_lo_vm` con sueño de episodios, θ_on 0.02, semillas 50 a 69 ([6.26](#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)); default desde la 0.3.0, `h3c_lo_vm_se`** | **79.8** [78.4, 81.2] | 0.11 | 88.1 | 55.7 | 846 | 4 071 |
| **`h3c_lo_vm_se` con la vuelta que aprende, semillas 41000 a 41019 ([6.37](#637-capas-que-pagan-la-vuelta-del-error-que-aprende)); default desde la 0.4.0. Tasa 0.03, la calibrada; en las mismas semillas la 0.3.0 da 81.5. Con la tasa 0.1 del cerebro, 87.0** | **84.7** [83.4, 85.9] | — | — | 70.7 | — | — |
| h3c, muestra por muestra | 18.9 [18.7, 19.0] | 0.98 | 97.0 | 89.3 | 304 | 5 834 |
| fa | 19.1 [18.0, 20.1] | 0.96 | 95.9 | 81.9 | 476 | 5 250 |
| DFA | 18.8 [18.6, 19.1] | 0.98 | 97.1 | 83.2 | 416 | 5 702 |
| bp en la misma red en tasas | 19.1 [18.8, 19.4] | 0.98 | 97.7 | 88.9 | 302 | 3 875 |
| Reservorio | 18.2 [17.7, 18.6] | 0.96 | 94.8 | 78.4 | 606 | 3 325 |
| van: ReLU con SGD | 15.6 [12.5, 18.8] | 0.74 | 74.7 | 25.3 | 1 022 | — |
| EWC | 19.3 [19.1, 19.4] | 0.98 | 97.9 | 89.6 | 294 | — |
| SI | 19.3 [19.1, 19.4] | 0.98 | 97.9 | 89.7 | 294 | — |
| h3c con la corriente barajada | 81.2 [79.4, 83.0] | — | — | — | — | — |
| van con la corriente barajada | 88.4 [87.9, 88.8] | — | — | — | — | — |

Publicado ([Aljundi et al. 2019](https://arxiv.org/abs/1908.04742), tabla 1):

- fine-tuning sin protección: 19.0 %, olvido 97.8 %;
- repaso generativo: GEN 79.3 % y GEN-MIR 82.1 %;
- con 50 ejemplos guardados por clase: ER 82.1 % y ER-MIR 87.6 %; GEM, con memoria de ejemplos:
  86.3 %;
- una pasada barajada: 86.8 %; varias pasadas: 92.3 %.

La tasa elegida para van en los pilotos (0.003) aprende poco en una pasada: 74.7 % justo después
de cada tarea. EWC y SI eligieron penalidades chicas y se comportan como SGD sin protección con
tasa 0.1.

**Lectura** (diferencias pareadas h3c − X en A, en puntos, IC 95 %):

- **Contra las reglas locales.** h3c es fa: la meseta no recorta en ninguno de los tres bancos, y
  en su régimen lineal H3c da el mismo cambio que fa con la derivada sigmoide (+0.1 [−0.3, 0.5]
  en `pmnist_agem`; idénticos en `pmnist_hlop`). Contra DFA gana en `pmnist_agem` (+3.7
  [0.2, 7.3]) y pierde en `pmnist_hlop` (−3.9 [−5.1, −2.6]). Gana al reservorio por 15.6
  [11.9, 19.3] y 14.0 [12.5, 15.5] puntos.
- **Contra el aprendizaje sin protección.** En los permutados queda debajo de SGD: −3.8
  [−7.3, −0.3] contra van en `pmnist_agem` y −14.4 [−15.9, −12.9] en `pmnist_hlop`. Contra bp en
  la misma red, −6.4 [−9.5, −3.3] y +0.9 [−1.2, 3.0]. En el dividido por clases, todos los que no
  guardan ejemplos quedan entre 15.6 y 19.3 %, cerca del acierto de recordar solo la última
  tarea.
- **Contra la consolidación y la memoria.** Pierde por 37.6 [34.3, 40.9] y 19.9 [18.6, 21.1]
  puntos contra EWC local, y por 40.4 [36.7, 44.1] y 21.5 [20.1, 22.9] contra SI local. Contra lo
  publicado, queda 42.2 puntos debajo de A-GEM y 24.9 debajo de HLOP. En el dividido queda 68.6
  debajo de ER-MIR.
- **Velocidad.** Es la brecha que separa a h3c de SGD aun sin olvido:
  - Acierto en línea: 68.1 contra 93.7 % de van en `pmnist_agem` (−25.6 [−27.2, −23.9]) y 70.6
    contra 92.9 % en `pmnist_hlop`.
  - En `pmnist_hlop` no llega a 0.9 de acierto en línea dentro de ninguna tarea de 60 000
    imágenes. Van llega en 7 240 y bp en la misma red en 27 480.
  - Con la corriente barajada del dividido, sin cambio de distribución, aprende 7.1 puntos menos
    que van en la misma pasada (IC [5.1, 9.1]).
  - En la misma red en tasas, el paso de bp a fa explica 23.1 puntos del acierto en línea en
    `pmnist_agem` y 12.9 en `pmnist_hlop`. El paso de ReLU con softmax a la sigmoide con error
    cuadrático explica 2.5 y 9.4.
- **Lote.** Aprender muestra por muestra da lo mismo que el lote de 10 en `pmnist_agem` (+0.3
  [−2.5, 3.1]) y en el dividido. En el dividido, los pilotos eligieron una tasa efectiva por
  muestra 3 veces mayor que la del lote, y aprende más rápido dentro de cada tarea: 304 muestras
  hasta 0.9 contra 474.
- **Energía.** h3c gasta 4.5 veces los spikes esperados de bp en la misma red en `pmnist_agem`
  (5 201 contra 1 155) y 1.8 veces en `pmnist_hlop`: fa deja las ocultas más activas.

**Brecha a atacar primero.** El olvido: es la mayor diferencia de A en los dos permutados, 20 a 40
puntos contra EWC y SI locales. Hipótesis a probar: una consolidación de tipo SI con información
local, en la que la importancia de cada sinapsis acumula sus propios cambios por la señal local que
los produjo. Después viene la velocidad en una pasada, que pierde 22 a 26 puntos de acierto en línea
contra SGD; la mayor parte viene del crédito de tipo fa. En el dividido por clases, ningún método
sin memoria de ejemplos o repaso sale del piso de 19 %: hace falta repaso, el papel del sueño
([3.7](#37-sueño-y-reorganización)).

**Etapa 5, primera prueba: marcado y captura** ([6.7](#67-consolidación-por-marcado-y-captura-etapa-5-primera-prueba)). Es la misma red con consolidación local: la
marca es la integral de camino de SI con la regla local, y la captura la dispara la sorpresa, sin
aviso de cambio de tarea. Las filas están en las tablas de arriba.

- En `pmnist_agem` sube el acierto final 18.5 puntos (IC [14.6, 22.4], 10 de 10), a 65.4 %. Queda
  17.5 sobre VAN, 2.9 debajo del EWC publicado y 23.7 debajo de A-GEM.
- En `pmnist_hlop` la calibración con 3 tareas eligió una fuerza que la deja apagada (c 0.0001).
  Con la corriente completa, en las semillas piloto, la mejor fuerza da +2.6 puntos.
- No cumple el criterio principal, que exigía los dos permutados, y se borró del código.
- Brecha que sigue abierta: 19 a 22 puntos contra EWC y SI locales, con gradiente y fronteras de
  tarea, y 24.9 contra HLOP.

**Etapa 5, segunda prueba: proyección ortogonal hebbiana** ([6.8](#68-proyección-ortogonal-hebbiana-etapa-5-segunda-prueba)). Es la misma red con un circuito
lateral por capa que aprende el subespacio de su entrada y saca la traza de la plasticidad de lo
consolidado; la captura la disparan el error inesperado y la novedad sensorial, sin aviso de cambio
de tarea. Filas en las tablas de arriba.

- Cumple el criterio en los dos permutados: +27.3 puntos en `pmnist_agem` (74.3 %) y +11.7 en
  `pmnist_hlop` (81.9 %), 10 de 10 cada uno.
- Es la primera vez que la red supera cifras publicadas de métodos con consolidación: en
  `pmnist_agem` queda 6.0 puntos sobre EWC y 4.7 sobre MAS, y 14.8 debajo de A-GEM.
- En `pmnist_hlop` queda 13.2 puntos debajo de HLOP (95.15 %), con BWT −3.8 contra −1.30. La
  brecha restante es aprender en una pasada: justo después de cada tarea, 85.4 % contra 96.0 % de
  SGD en la misma red.
- El dividido por clases no cambia: sin capturas y sin repaso, 19.0 %.
- En W2 acortó la vida. Por la regla 6 de 2.5 no se borra: W2 no mide la memoria. Queda como
  candidata fuera del default ([6.9](#69-proyección-con-necesidad-y-mundo-con-recurrencia-etapa-5-tercera-prueba)).

**Salida en log-odds, el default desde 6.12** ([6.12](#612-error-de-salida-en-el-dominio-log-odds-prueba-formal)).
Medición con `h3c_lo`, la misma red con la salida que aprende con d = t − e, semillas 0 a 9, pareada
con `h3c` (metadato: 2026-12-21; criterios en `results/externo/criterios_logodds.json`, resumen en
`results/externo/resumen_logodds.json`).

- Acierto en línea: 87.3 % contra 68.1 % en `pmnist_agem` (+19.2, IC [17.5, 20.8]), 78.0 contra
  70.6 % en `pmnist_hlop` y 88.9 contra 81.9 % en `smnist_mir`. En `pmnist_agem` queda 6.4 puntos
  debajo de SGD, antes 25.5.
- Acierto final: 47.0 % en `pmnist_agem` (+0.1, IC [−4.3, 4.4]), 56.8 % en `pmnist_hlop` (−13.5,
  IC [−17.8, −9.2]) y 18.8 % en `smnist_mir`. No mejora en los permutados: el olvido sube 11.3 y
  16.0 puntos.
- La pérdida de `pmnist_hlop` viene de la tasa elegida (0.1, por el desempate de la calibración).
  En un diagnóstico posterior con la tasa 0.03 de `h3c`, el acierto final queda en 70.0 % (−0.3, IC
  [−1.5, 1.0]) y el acierto en línea en 80.3 %.

**Etapa 5, sexta prueba: sueño con repaso generativo** ([6.13](#613-sueño-con-repaso-generativo-etapa-5-sexta-prueba)). Es la misma red con un hipocampo de
asambleas hebbianas que no guarda ejemplos y reinstala patrones nuevos de cada clase y contexto; la
red duerme cuando la presión de sueño, que crece con el error de lo aprendido, supera un umbral.
Filas en las tablas de arriba.

- En el dividido por clases sale del piso: 75.0 % contra 19.0 %, +56.0 puntos, 10 de 10. Queda 7.1
  debajo de ER y 12.6 debajo de ER-MIR, y 4.3 debajo de GEN. El hipocampo ocupa 815 440 bytes en
  float64, 2.1 veces los 392 000 bytes de ER.
- En los permutados sube 33.9 puntos en el de A-GEM, a 80.9 %, sobre EWC y MAS publicados, y 8.2 en
  el de HLOP, a 78.5 %. El olvido queda casi en cero en los dos.
- Lo que falta es aprender en una pasada: la última tarea del dividido, y lo que se aprende dentro de
  cada tarea en los permutados.

**Etapa 5, octava prueba: el sueño con la salida en log-odds** ([6.18](#618-sueño-con-salida-en-log-odds-y-sueño-en-w4-etapa-5-octava-prueba)). Filas en las tablas de arriba.

- En los permutados, 87.6 % en el de A-GEM, a la par de SI local con gradiente y fronteras de tarea y
  1.5 puntos debajo de A-GEM, y 86.8 % en el de HLOP, 8.3 debajo de HLOP.
- En el dividido, 77.1 % con 20 semillas nuevas: aprende la última tarea (91.2 %) y olvida más las
  viejas. No supera con claridad al sueño con la salida de H3c.

**Etapa 5, novena prueba: el sueño por necesidad** ([6.23](#623-sueño-por-necesidad-etapa-5-novena-prueba)), con el default vigente.

- En el dividido, 81.2 % con 20 semillas nuevas y 1.83 repasos por muestra: +1.9 sobre GEN, 0.9
  debajo de ER y de GEN-MIR, sin guardar ejemplos, con 815 680 bytes de memoria en float64 contra
  392 000 de ER.
- En los permutados, 80.9 % en el de A-GEM (+17.8 sobre el default) y 86.1 % en el de HLOP (+13.8),
  con 0.15 y 0.09 repasos por muestra.
- No pasó al default: en W4 no cumple la no inferioridad.

**Etapa 5, décima prueba: el sueño de episodios, por necesidad y seguro** ([6.26](#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)), con el default vigente.

- En el dividido, 79.8 % con 1.95 repasos por muestra: +0.5 sobre GEN, 2.3 debajo de ER y 7.8 debajo de
  ER-MIR. Guarda 500 ejemplos en uint8, como ER: 473 200 bytes con el índice, contra 392 000.
- En los permutados, 83.5 % en el de A-GEM (+20.4 sobre el default; 5.6 debajo de A-GEM, con 2.4 veces su
  memoria) y 87.6 % en el de HLOP (+16.2; 7.6 debajo de HLOP).
- Es el default desde la versión 0.3.0. Las tablas de esta sección que dicen «default» son del anterior, sin sueño.

**Velocidad por modo local, en el default desde 6.14** ([6.14](#614-velocidad-propia-por-modo-local-prueba-formal)).
`h3c_lo_vm` contra `h3c_lo`, los dos calibrados con la secuencia completa, semillas 0 a 9
(metadato: 2026-12-21; resumen en `results/externo/resumen_modos.json`). Acierto en línea 80.5 % en
`pmnist_agem` (+5.0) y 84.9 % en `pmnist_hlop` (+13.5); acierto final 63.3, 72.1 y 37.5 %, este
último en `smnist_mir`, el doble que el control (18.8 %), con el acierto en línea cayendo a 42.1 %.

**Capa rala fija, medición** ([6.20](#620-capa-rala-fija-en-el-cerebro-prueba-formal)).
`h3c_lo_vm_ra`, el default con la entrada pasada por una capa fija de 1 024 unidades con 64 activas,
contra `h3c_lo_vm`, semillas 0 a 9 (metadato: 2026-12-22; resumen en
`results/externo/resumen_rala.json`). No entra en las tablas de arriba: no pasó al default. Acierto
final 48.2 % en `pmnist_agem` (−15.1 puntos), 60.8 % en `pmnist_hlop` (−11.3) y 35.1 % en
`smnist_mir` (−2.5, IC [−6.9, 2.0]); el acierto en línea cae de 21 a 32 puntos. Olvida menos, porque
cada tarea se aprende menos: en el dividido, el olvido baja de 55.3 a 8.4 %.

**Etapa 5, séptima prueba: proyección con necesidad y salida en log-odds**
([6.16](#616-proyección-con-necesidad-y-salida-en-log-odds-etapa-5-séptima-prueba)). `h3c_lo_hlopn`,
semillas 0 a 9 (resumen en `results/externo/resumen_etapa5_lo_hlopn.json`).

- `pmnist_hlop`: 86.0 %, +4.4 puntos sobre la proyección sola y +16.0 sobre la salida en log-odds
  sola, 10 de 10. Queda 9.2 debajo de HLOP (95.15 %), antes 13.6, y 1.3 sobre SGD sin protección.
  Justo después de cada tarea, 90.1 %.
- `pmnist_agem`: 76.7 %, +3.5 y +29.6. Queda 8.3 sobre el EWC publicado y 12.5 debajo de A-GEM.
- No gana: falla el control de daño en `pmnist_agem`, donde la tasa elegida aprende la primera
  tarea 6.0 puntos más lento que `h3c_lo`.

**Pong: DishBrain y RL profundo** ([6.19](#619-pong-banco-de-vida-real)). El protocolo es el de
[Kagan et al. 2022](https://doi.org/10.1016/j.neuron.2022.09.001) con el presupuesto de
[Khajehnejad et al. 2024](https://arxiv.org/abs/2405.16946): 20 minutos con unos 70 peloteos,
ventanas de 0 a 5 y 6 a 20 minutos, y el azar calibrado al control in silico. Largo medio del
peloteo en los minutos 6 a 20: el default, 1.34 (IC [1.23, 1.45]); las neuronas humanas, 1.14 y las
de ratón, 1.03 (leídos del gráfico publicado); DQN, A2C y PPO publicados, 0.70 a 0.78; DQN, A2C y
PPO implementados acá con la misma entrada, 7.04, 2.78 y 3.01. Escala: en Atari Pong con píxeles,
el banco de 100 000 actos (unas 2 horas de juego) va de −21 del azar a 15 de una persona y 13 a 19
de los mejores modelos del mundo ([Hafner et al. 2023](https://arxiv.org/abs/2301.04104), tabla 9).

**Juegos: MinAtar y Gymnasium** ([6.21](#621-batería-de-juegos-breakout-mountaincar-y-cartpole)).
Breakout de MinAtar, ladrillos por episodio (media móvil de 100 episodios) a los 100 000 y 200 000
pasos. El default saca 3.98 y 4.68 (IC [3.23, 6.12]), a la par de lo publicado con la grilla completa
y una red convolucional ([Young y Tian 2019](https://arxiv.org/abs/1903.03176), figura 3, leída del
gráfico): DQN 4.4 y 6.0, AC(0.8) 3.6 y 5.1. Los publicados llegan a 10.1 y 17.7 a los 5 millones de
pasos, y los métodos en línea sin repetición, a 6 a 13 ([Nilaksh et al. 2026](https://arxiv.org/abs/2602.09396),
tabla 7). Con la entrada vectorial de la red, el DQN chico de este banco da 5.3 y 5.4, y el AC(λ)
chico, 11.4 y 16.1. En MountainCar, con el premio escaso de MountainCar-v0, no hay cifra comparable
con este protocolo. El DQN chico llega a la cima por primera vez en el episodio 94 de media, como en
la literatura, que lo ubica en 100 episodios o más ([Gou y Liu 2019](https://arxiv.org/abs/1903.09295)).
El default llega en 1 de 20 vidas.

**Estado del arte relevado.** Métodos de aprendizaje con reglas locales o bioinspiradas y lo que
publican. Las cifras están verificadas en la fuente original; «una pasada» marca si el trabajo
mide aprendizaje continuo con cada imagen vista una vez.

| Método | ¿Bioplausible? | Cifra publicada (protocolo) | ¿Continuo en una pasada? |
|---|---|---|---|
| Alineamiento de feedback, fa ([Lillicrap et al. 2016](https://doi.org/10.1038/ncomms13276)) | Sí en el transporte del error: feedback fijo al azar; necesita un error con signo en cada capa | MNIST, 784-1000-10 logística: error de test 2.1 % (bp 2.4 %), 20 corridas | No |
| Alineamiento directo, DFA ([Nøkland 2016](https://arxiv.org/abs/1609.01596)) | Ídem; el error llega directo de la salida | MNIST 2×800 tanh: 1.74 % (fa 1.64, bp 1.60); con dropout 1.45 %. CIFAR-10 3×1000 tanh: 47.4 % (bp 45.1) | No |
| Ráfagas, burstprop ([Payeur et al. 2021](https://www.biorxiv.org/content/10.1101/2020.03.30.015511.full.pdf)) | Sí: plasticidad decidida por ráfagas, apical, STP | MNIST 1.1 %; CIFAR-10 20.1 % tras 400 épocas; ImageNet top-5 56.1 % (preimpresión) | No |
| Dendritas que predicen ([Sacramento et al. 2018](https://proceedings.neurips.cc/paper/2018/hash/1dc3a89d0d440ba31729b0ba74b93a33-Abstract.html); [Urbanczik y Senn 2014](https://doi.org/10.1016/j.neuron.2013.11.030)) | Sí: error local en el apical, interneuronas SST, sin fases | MNIST 784-500-500-10: 1.96 % (bp 1.53 %). Urbanczik y Senn no informan bancos de clasificación | No |
| e-prop ([Bellec et al. 2020](https://doi.org/10.1038/s41467-020-17236-y)) | Sí: trazas de elegibilidad y señal de aprendizaje, tres factores | TIMIT: se acerca a BPTT (cifras solo en figura) | No |
| Forward-forward ([Hinton 2022](https://arxiv.org/abs/2212.13345)) | En parte: objetivo local por capa, dos pasadas hacia adelante | MNIST 4×2000: 1.36 % supervisado (60 épocas), 1.37 % no supervisado (100 épocas). CIFAR-10: 41–46 % contra 37–39 % de bp | No |
| Codificación predictiva ([Whittington y Bogacz 2017](https://doi.org/10.1162/NECO_a_00949)) | Sí: plasticidad hebbiana local | MNIST 784-600-600-10: error de validación 1.7–1.8 %, igual que bp | No |
| Reglas de tres factores y BTSP ([Gerstner et al. 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6079224); [Wu y Maass 2025](https://doi.org/10.1038/s41467-024-55563-6)) | Sí | BTSP: memoria direccionable por contenido en un solo ensayo, sin banco de clasificación continua | No |
| Consolidación sináptica: EWC ([Kirkpatrick et al. 2017](https://arxiv.org/abs/1612.00796)) e inteligencia sináptica ([Zenke, Poole y Ganguli 2017](https://arxiv.org/abs/1703.04200)) | Inspiradas en la consolidación de espinas; usan el gradiente global | MNIST permutado, 10 tareas, 20 épocas: cifras solo en figura. Con 100 tareas y 2×2000 ([Masse et al. 2018](https://doi.org/10.1073/pnas.1803839115)): sin protección 19.1 %, EWC 70.8 %, SI 82.3 % | Sí, en A-GEM, HLOP y MIR (abajo) |
| Compuertas de contexto, XdG ([Masse et al. 2018](https://doi.org/10.1073/pnas.1803839115)) | Inspiradas en la compuerta dendrítica; usan la identidad de la tarea | MNIST permutado, 100 tareas, 20 épocas por tarea: XdG + SI 95.4 %, XdG + EWC 95.4 %, XdG sola 61.4 % | No |
| Mosca: código ralo y asociación ([Shen, Dasgupta y Navlakha 2023](https://arxiv.org/abs/2107.07617)) | Sí en el circuito; usa rasgos de una LeNet5 entrenada con bp en KMNIST | MNIST-20 por clases, una pasada, tras las 5 tareas de MNIST: 0.86 (BI-R 0.77, GEM 0.69, EWC 0.58, sin protección 0.19) | Sí, sobre rasgos preentrenados |
| Redes de compuerta dendrítica, DGN ([Sezener et al. 2021](https://www.biorxiv.org/content/10.1101/2021.03.10.434756)) | Sí: regla delta local con compuertas dendríticas | MNIST permutado, 10 tareas, una pasada por tarea: olvida la mitad de rápido que un perceptrón (solo en figura) | Sí, sin cifra en el texto |
| HLOP ([Xiao et al. 2024](https://arxiv.org/abs/2402.11984)) | En parte: proyección por plasticidad hebbiana lateral; el resto se entrena con DSR, del tipo del gradiente | MNIST permutado, 10 tareas, una pasada: 95.15 % | Sí: banco pmnist_hlop |

Ningún trabajo con reglas de aprendizaje locales publica, en el texto, una cifra de aprendizaje
continuo de una pasada sobre píxeles con olvido medido. Por eso fa y DFA se reimplementan en las
mismas condiciones.

**Bancos que quedaron afuera.** Los bancos online de imágenes naturales usan una ResNet18 reducida,
fuera del alcance de 2 CPU sin placa gráfica y de una red densa de 2 capas. Cifras de referencia,
con una pasada, lotes de 10 y memoria de 1 000, 5 000 o 10 000 ejemplos
([Mai et al. 2022](https://arxiv.org/abs/2101.10423), tabla 7):

- **CIFAR-100 dividido** (20 tareas de 5 clases): sin protección 3.7 %, EWC++ 3.7 %, ER
  7.6 / 17.0 / 18.4 %, MIR 7.6 / 18.2 / 19.3 %, GDumb 10.4 / 22.1 / 28.8 %, todo junto 49.7 %.
- **CORe50-NC** (9 tareas, 50 clases): sin protección 7.7 %, ER 23.5 / 27.5 / 28.2 %, MIR
  27.0 / 32.9 / 34.5 %, todo junto 51.7 %.

En MNIST dividido con varias pasadas por tarea (2 000 iteraciones de 128,
[van de Ven, Tuytelaars y Tolias 2022](https://doi.org/10.1038/s42256-022-00568-3), tabla 2), por
clases: sin protección 19.89 %, EWC 20.64 %, SI 21.20 %, ER con 100 ejemplos 88.79 %, BI-R
94.41 %, todo junto 98.17 %.

**Velocidad en Pong contra el RL, con las dos candidatas** ([6.25](#625-velocidad-de-aprendizaje-repaso-despierto-y-tercer-factor-en-las-ocultas)). Golpes por peloteo en los minutos 6 a 20, 100
semillas nuevas: default 1.31 (IC [1.17, 1.45]), repaso despierto 1.42 (IC [1.24, 1.60]) y tercer factor 1.27 (IC
[1.16, 1.38]), contra 7.04 del DQN en las semillas de 6.19. La brecha sigue abierta.

### 9.2 Línea de base: batería de comparación

Esta comparación es de la línea de base, `Cortex` con el `Thinker`
([4.5](#45-línea-de-base-cortex-y-thinker)), con su batería de pruebas; no mide el cerebro vigente.
La batería (`experiments/battery/`, `python3 experiments/exp_battery.py correr`) mide cada
prueba contra una referencia y marca si la comparación es **equivalente**: misma entrada y mismo
protocolo que el estudio. El índice es (red − azar) / (referencia − azar): 1 iguala la referencia
y 0 es azar. Las referencias son cifras publicadas, salvo donde dice «línea base local», que es
otro modelo corrido en este repositorio con los mismos datos. «R3» son las opciones de
razonamiento 3 encendidas: `prev_io`, `back`, `cogmap` y `modulators`; el perfil R3 se borró al
unificar el Thinker, y las cifras con R3 son de antes de la red única.

Solo 3 de 10 dimensiones tienen una comparación equivalente con personas o animales. Por eso
no hay un «porcentaje humano» global: un promedio no sería informativo. El perfil por dimensión,
solo con las equivalentes y las opciones por defecto, da:

- percepción 0.84;
- aprender de pocos ejemplos 0.34 (0.55 con R3);
- metacognición dentro del rango humano.

Los archivos son `results/bateria_dbc5d4bd76bf.*`. Hasta el 27 de noviembre, lo nuevo de cada rama
entraba como opción apagada por defecto, y la percepción daba lo mismo bit a bit que la medida por
la batería (`experiments/battery/identidad.py`). Las cifras de esta sección son de ese `main` y se
vuelven a medir sobre la red única.

**Equivalentes** (3 semillas, salvo aviso):

| Prueba | Red | Referencia | Índice |
|---|---|---|---|
| MNIST, 2 niveles | 98.9 % | personas 99.8 % (Keysers 2007) | 0.99 |
| Fashion-MNIST, 2 niveles | 89.5 % | personas 83.5 % (Zalando) | 1.08 |
| CIFAR-10, 2 niveles; 5 000 imágenes de entrenamiento de 50 000 y las primeras 5 000 del test | 48.1 ± 0.4 % | personas 95.2 % (CIFAR-10H) | 0.45 |
| Omniglot: un solo ejemplo, 20 opciones; imágenes de 28 × 28 en lugar de 105 × 105, lector de la batería sobre V1 | 28.8 ± 0.9 % | personas ≥ 95.5 % (Lake, Salakhutdinov & Tenenbaum 2015) | ≤ 0.26 |
| Harlow con objetos vistos, misma cantidad de problemas que los monos (con la compuerta, antes de 2580101; sin re-medir con la red única) | 0.72 ± 0.04; con R3, 0.94 ± 0.02 (el techo es ~0.94 por colisiones de la percepción) | monos rhesus: 0.52 en los primeros 8 problemas (Harlow 1949) y 0.82 en los problemas 33–132 (Harlow 1950). En esos tramos la red da 0.50 y 0.70 por defecto, y 0.79 y 0.94 con R3 | — |
| Saber cuándo se equivoca: AUROC de tipo 2 en una decisión visual con dificultad igualada | 0.748 ± 0.007 | personas 0.55–0.75 (Fleming et al. 2010) | dentro del rango, en el borde superior |
| Igual/distinto con figuras nuevas; «igual» es una copia idéntica, como con los animales | 0.85 ± 0.03 (azar 0.5); con la copia corrida 2 px, 0.68; con dos dibujos del mismo carácter, 0.62 | con 8 figuras, rhesus, capuchinos y palomas no transfieren (Katz, Sturz & Wright 2010) | — |
| MNIST-addition con N cifras, una pasada (test, 3 semillas) | N = 2: 92.9 %; N = 4: 88.2 / 89.3 / 0.3 %; N = 15: 0 % | A-NeSI (predicción simbólica, 100 épocas): 95.96, 92.56, 75.90; DeepStochLog 96.4 y 92.7 (N = 15: sin dato) | — |
| MNIST-addition: 27 500 pares, una pasada | 97.4 % | DeepProbLog 97.2 ± 0.5; A-NeSI 97.66; DeepStochLog 97.9 (citado en la tabla 1 de A-NeSI); todos con backprop | — |
| Split-MNIST por clases, una pasada | 96.6 %; 97.0 % con `ace` | publicado, con otros presupuestos de memoria y ~21 pasadas por tarea (van de Ven, Tuytelaars & Tolias 2022): entrenamiento conjunto 98.2, BI-R 94.4, iCaRL 92.5, ER 88.8, EWC 20.6. Línea base local con los mismos bytes: ER-ACE 95.0 | — |
| Split-Fashion por clases, una pasada | 80.9 %; 83.3 % con `ace` | sin cifra publicada con un protocolo comparable. Línea base local con los mismos bytes: ER-ACE 84.3, ER 85.2 | — |
| Texto no visto, 600 KB de habla dirigida a niños; 1 corrida, porque la red es determinista dado el corpus | 2.96 bits/byte (2.54 con la temperatura elegida en validación) | línea base local: n-grama Kneser-Ney de orden 8 con los mismos datos, 1.43 | — |
| Curva de escalado del texto: 0.2, 0.6 y 1.8 MB, últimos 60 000 bytes del corpus | 3.97, 3.68 y 3.75 bits/byte | línea base local, Kneser-Ney con los mismos datos: 2.13, 1.97 y 1.88. Brecha pareada 1.84 [1.82; 1.87], 1.70 y 1.86 (IC 95 % por bootstrap de bloques) | — |

En igual/distinto, la red transfiere la identidad de los píxeles, no un concepto robusto. En Harlow,
el salto con R3 lo aporta la entrada explícita del ensayo anterior (`prev_io`), no un aprendizaje
lento como el del mono.

**No equivalentes:** otra entrada u otro procedimiento. No se promedian con las de arriba.

| Prueba | Red | Referencia | Por qué no es equivalente |
|---|---|---|---|
| Harlow con símbolos | 0.0 con la red única (desde 2580101: sin compuerta; antes, con compuerta y `prev_io`, 0.76 ± 0.05, y con R3 1.00) | — | símbolos en lugar de objetos vistos |
| Inferencia transitiva, serie de 5 (par BD) | 0.50 ± 0.50 | palomas 0.875 (von Fersen et al. 1991) | ídem |
| Inferencia transitiva, serie de 6 | 0.25 ± 0.22 | personas 0.743 (Siemann & Delius 1996) | ídem |
| Inferencia transitiva, serie de 7, fase 3 (los 21 pares, con premio) | 0.961 ± 0.011 | sin cifra verificada (Jensen et al. 2017) | ídem |
| Más tasa de aprendizaje cuando el ambiente es volátil | 0.013 ± 0.079: sin efecto | personas: mayor en la fase volátil (Behrens et al. 2007) | ídem |
| Detección de cambio, capacidad K | 5.7 ± 4.3, bimodal; con R3, 8.5 ± 3.2 | personas 2.46; rhesus 0.71 | la memoria es exacta por diseño |
| Reversión serial | 4.0 errores por reversión (azar 70.4), sin mejora entre reversiones | sin cifra verificada | símbolos |
| Igual/distinto con símbolos | 0.50 | — | símbolos |
| MLC: instrucciones con pocos ejemplos | 0.00 | personas 0.807 (Lake & Baroni 2023) | símbolos en lugar de palabras y colores |
| SCAN, experimento 1: 1, 2, 4 y 8 % de los comandos | 0.00 en las cuatro | mejor seq2seq: ~0.05, ~0.54 y ~0.93 con 1, 2 y 4 % (Lake & Baroni 2018) | 1 semilla; se compara con un sistema |
| bAbI 1k, 20 tareas | error medio 52.8 % (pasa 2) | LSTM 51.3 % y MemN2N 13.9 % (Sukhbaatar et al. 2015); MemNN con hechos de apoyo, ~7 % (Weston et al. 2015) | 1 semilla; se compara con sistemas |
| BLiMP con 600 KB | 0.482, por debajo del azar (p = 0.04) y del n-grama de bytes (p = 0.014); la causa principal es la longitud | línea base local con los mismos datos: n-gramas 0.505–0.511. Personas 0.886 (Warstadt et al. 2020) | a esta escala ningún modelo supera al azar |

La fila de MLC es de la batería de dbc5d4bd76bf, antes de las demostraciones del episodio; con
ellas, el episodio de las personas da 0.80 ± 0.08, ver [6.5.2](#652-razonamiento-sobre-símbolos).
Las pruebas de abejas y animales salen de la batería: toda comparación es contra humanos o contra
los mejores sistemas en cada prueba humana.

## 10. Reproducibilidad y uso

### 10.1 Instalación, tests y uso

```bash
pip install -e ".[dev]"
python -m pytest -q                             # tests/ (testpaths de pyproject.toml)
python -m pytest -q nucleo bench/lenguaje       # equivalencia del núcleo Rust y banco de lenguajes
BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 python experiments/exp_desafios.py ...   # la vida en Rust (4.6)
```

**Línea vigente: etapa 4 en el mundo digital y banco de conjunciones.** Un hilo, `nice` y caché
reanudable por semilla; los criterios de cada prueba están en `results/mundo/`.

```bash
NECESIDAD=vm python experiments/exp_necesidad.py vida vm 100  # una vida del cerebro por defecto en W4
python experiments/exp_necesidad.py correr a,b,c,d 33-65    # las vidas que falten (necesidad 3)
python experiments/exp_necesidad.py resumen 33-65           # tabla por condición
python experiments/exp_necesidad.py veredicto               # aplica los criterios preinscritos
NECESIDAD=2t python experiments/exp_necesidad.py veredicto  # necesidad 2t
NECESIDAD=e5f python experiments/exp_necesidad.py auditar_balance  # auditoría del balance (6.15)
python experiments/exp_conjunciones.py veredicto            # banco, ronda 1
python experiments/exp_conjunciones.py ronda2 veredicto     # ronda 2
python experiments/exp_conjunciones.py ronda3 veredicto     # ronda 3: elección del sustrato
python experiments/exp_externo.py calibrar smnist_mir todos   # comparación externa: pilotos 100 y 101
python experiments/exp_externo.py fijar                     # hiperparámetros por la regla preinscrita
python experiments/exp_externo.py medir pmnist_hlop todos   # semillas 0-9 (pmnist_agem, smnist_mir)
python experiments/exp_externo.py resumen                   # tablas y diferencias pareadas (9.1)
python experiments/exp_consolidacion.py elegir              # consolidación en la sinapsis: grilla (6.27)
python experiments/diag_consolidacion.py resumen_causa      # y su causa: filtro contra atraso
python experiments/diag_circuito_lateral.py pareada 3       # la cota lateral no cambia al default
```

```python
from bioelastic.mundo import Agente
agente = Agente(semilla=0)                    # CerebroTasas por defecto (4.1): período crítico, g3, log-odds, modos, sueño de episodios (0.3.0), vuelta que aprende y exploración (0.4.0)
techo = Agente(semilla=0, aprendiz="minimo")  # aprendiz mínimo con la tabla de pares
```

**Línea de base.**

```bash
python experiments/exp_vision.py mnist          # idem: fashion, cifar10
python experiments/exp_fsdd.py                  # voz
python experiments/exp_continual.py             # flujo continuo no estacionario
python experiments/exp_interference.py          # clases parecidas
python experiments/exp_thinking_hard.py         # razonamiento: composición, cadenas
python experiments/exp_thinking_r2.py           # razonamiento: ablaciones y pruebas adversariales
python experiments/exp_integration2.py conjunta # percepción + razonamiento desde cero
python experiments/plot_v03.py                  # figura de la sección 6.5
```

```python
from bioelastic import Cortex, ImageEncoder
from bioelastic.thinker import Thinker

enc = ImageEncoder((28, 28), blur=0.4)
net = Cortex((28, 28, 1), n_outputs=10,                 # = "depth2" de exp_vision.py
             areas=[dict(rf=5, pool=2, max_features=256, theta=0.95, floor=0.3, k=8,
                         local=dict(lr=0.5))],            # error local del área
             heads=[dict(source="input")], projection=dict(source="all", balance=True),
             arbiter=0.01, replay=0.5, joint=False)
pred = net.step(enc(img).reshape(28, 28, 1), label)   # predice y después aprende
th = Thinker(n_symbols=20, memory=True, registers=2)
th.observe((3, 7)); out = th.answer((3,)); th.feedback(target=7)
```

**Tests.** `python -m pytest -q` corre `tests/`: 703 tests verdes en main al 2026-12-26. Incluye
tests de regresión bit a bit con golden en `tests/golden/`. En un procesador con otro redondeo, la comparación estricta
puede fallar sin que el código haya cambiado: con `BIOELASTIC_GOLDEN_RTOL=1e-4` se compara con esa tolerancia. El núcleo Rust y el banco de lenguajes
tienen sus propios tests en `nucleo/` y `bench/lenguaje/`.

**Motor Rust.** `bioelastic/dendritas/net.py` compila `nucleo/` con cargo. La equivalencia con el C
de referencia se verifica con `python nucleo/sync.py`.

**Variables de entorno.** Todo se corre con `OMP_NUM_THREADS=1`; las corridas largas se reanudan
con `--skip-existing`.

### 10.2 Comandos de la línea de base

```bash
# composición (escalón E), en main (opción serial)
python3 -I experiments/exp_composicion.py scan_imitate      # imitación en validación (cambiar gains)
python3 -I experiments/exp_composicion.py mini              # mini-SCAN, 3 semillas
python3 -I experiments/exp_composicion.py scan_exp1         # curva 1-2-4-8 %; toca el test una vez
# anclas (escalón B)
python3 experiments/exp_integration3.py f1a --seed S --variante 10 --val --ep 16000 --skip-existing   # S = 0, 1, 2; después sin --val
# consolidación (escalón D)
cd experiments && for ph in f7b f7x f7s f7k f7c f6cap0; do python3 exp_consolidation.py $ph; done
# jerarquía (escalón C): techo con más semillas y diagnóstico del V2 de CIFAR-10
cd experiments && python3 exp_predictive.py ceiling fashion --seeds 1,2 --val 2000 --tag f7f --views 2
cd experiments && python3 exp_predictive.py run cifar10 --depths 3 --seeds 0 --train 45000 --val 2000 --test 0 --perturb 0 --tag f7g
# batería: lenguaje con el tope triple e informe
python3 experiments/exp_battery.py correr --commit 80a7870 --pruebas blimp__curva_escalado_tope_triple --minutos 100 --skip-existing
python3 experiments/exp_battery.py informe --commit <sha de main>
```

Comandos de la batería de estabilidad, la poda y el mundo:

```bash
python3 -I experiments/exp_estabilidad.py ...              # modos rapido y completo; comparar
python3 -I experiments/poda.py listar
python3 -I experiments/poda.py correr [--ablaciones a,b] [--base 1f1680d] [--minutos 110]
python3 -I experiments/poda.py informe [--base 1f1680d]
experiments/lanzar_fase4.sh 0 1 100 f4r                     # mundo, fase 4 reducida
```

### 10.3 Ramas

| Rama | Contenido | Estado |
|---|---|---|
| `main` (= `master` y `v0.3-dev`, versión 0.4.0) | cerebro en tasas en el mundo digital (etapa 4), banco de conjunciones, núcleo en spikes en Rust, línea de base con su batería, piezas del sueño | integración |
| `agent/capas` | capas con la vuelta del error que aprende | en medición |
| `agent/desafios` | la vida de desafíos y recordar antes de aprender ([6.36](#636-una-vida-de-desafíos-olvidar-descansar-y-recordar-antes-de-aprender)) | fusionada |
| `agent/convivencia` y `agent/restituir` | ramas solo en la acción con el sueño encendido; sueño que restituye la actividad de las ocultas | en medición |
| `agent/necesaria` | qué funciones del default hacen falta (regla 11; [6.38](#638-qué-es-necesario-auditoría-del-default)) | medida: cuatro piezas sobran solas; juntas no, por los sesgos y porque con la reserva llena acertar casi no premia |
| `agent/dendritas` | neurona de dos compartimentos, etapas 1 a 3 y fase 4 (LPL) | fusionada, 417bd6a; etapa 3 cerrada en su forma supervisada |
| `agent/mundo` | mundo digital, fases 1 a 4 | fases 1 a 3d y f4r fusionadas; fase 4b en pausa |
| `agent/necesidad` | etapa 4: necesidad 1, 2, 2t y 3 en el mundo digital; mundo de orden 2; banco de conjunciones | fusionada. El cerebro se borró tres veces por el criterio fijado (queda en e0155a0, 751393a y, en tasas, 492430a); necesidad 3 lo restituyó en tasas y es el cerebro por defecto |
| `agent/externo` | comparación externa ([9.1](#91-comparación-externa)): bancos `pmnist_agem`, `pmnist_hlop` y `smnist_mir` | fusionada; ronda 1 medida |
| `agent/etapa5` | etapa 5, primera prueba: consolidación por marcado y captura ([6.7](#67-consolidación-por-marcado-y-captura-etapa-5-primera-prueba)) | fusionada; no cumplió y el mecanismo se borró (queda en bff7a9f) |
| `agent/etapa5b` | etapa 5, segunda prueba: proyección ortogonal hebbiana ([6.8](#68-proyección-ortogonal-hebbiana-etapa-5-segunda-prueba)) | fusionada; ganó en los bancos y W2 la rechazó; el borrado se revirtió por la regla 6 de 2.5 |
| `agent/modos` | prueba formal de la velocidad por modo local ([6.14](#614-velocidad-propia-por-modo-local-prueba-formal)) | fusionada; ganó en los bancos y en W4; pasó al default con el balance corregido por la auditoría |
| `agent/logodds` | prueba formal de la salida en log-odds ([6.12](#612-error-de-salida-en-el-dominio-log-odds-prueba-formal)) | fusionada; cumplió los cuatro criterios en W4 y pasó al default |
| `agent/dominios` | líneas exploratorias de cambio de dominio ([8.5](#85-líneas-exploratorias-cambios-de-dominio)) | fusionada; nada pasó al default desde la exploración |
| `agent/etapa5e` | etapa 5, quinta prueba: mundo W5 de memoria de largo plazo ([6.11](#611-memoria-de-largo-plazo-w5-etapa-5-quinta-prueba)) | fusionada; W5 no pasó la validación; la proyección queda como candidata de bancos |
| `agent/etapa5d` | etapa 5, cuarta prueba: mundo W4 y proyección en W4 ([6.10](#610-un-mundo-en-el-que-la-inteligencia-paga-w4-etapa-5-cuarta-prueba)) | fusionada; W4 validado y mundo de evaluación; la proyección no cumple en W4 y sigue como candidata |
| `agent/etapa5c` | etapa 5, tercera prueba: proyección con necesidad y mundo W3 ([6.9](#69-proyección-con-necesidad-y-mundo-con-recurrencia-etapa-5-tercera-prueba)) | fusionada; gana en los bancos; W3 no pasó su validación; la proyección queda como candidata fuera del default |
| `agent/sueno5` | etapa 5, sexta prueba: sueño con repaso generativo ([6.13](#613-sueño-con-repaso-generativo-etapa-5-sexta-prueba)) | fusionada; gana en los tres bancos y queda como candidato fuera del default para el mundo W4 |
| `agent/sueno6` | etapa 5, octava prueba: sueño con salida en log-odds y sueño en W4 ([6.18](#618-sueño-con-salida-en-log-odds-y-sueño-en-w4-etapa-5-octava-prueba)) | fusionada; el criterio de los bancos no se cumple y W4 no pasa su control de validez; el sueño sigue como candidato |
| `agent/rala` | prueba formal de la capa rala fija en el cerebro ([6.20](#620-capa-rala-fija-en-el-cerebro-prueba-formal)) | fusionada; en W4 anticipa más y vive menos por la energía de la capa; no pasa al default y queda como candidata |
| `agent/velocidad` | velocidad de aprendizaje ([6.25](#625-velocidad-de-aprendizaje-repaso-despierto-y-tercer-factor-en-las-ocultas)): repaso despierto y tercer factor en las ocultas, con sus diagnósticos | fusionada; las dos piezas quedan como candidatas |
| `agent/progreso` | curiosidad por progreso y valor de lo desconocido ([6.29](#629-curiosidad-por-progreso-al-aprender-y-el-valor-de-lo-desconocido)); explorar en la elección ([6.33](#633-explorar-en-la-elección-y-no-en-el-aprendizaje)); silencio de la vida ([6.35](#635-el-silencio-de-la-vida-explorar-solo-cuando-nada-de-lo-que-pasa-enseña)) | el progreso no da señal; explorar en la elección queda como candidata y el silencio de la vida, con la cuenta de sustento, entra a la versión nueva |
| `agent/regulacion` | regulación ([6.24](#624-regulación-compuerta-de-la-acción-y-temperatura-por-la-tendencia)): compuerta de la acción y temperatura por la tendencia, con sus diagnósticos | fusionada; las dos piezas quedan como candidatas |
| `agent/bateria` | batería de juegos ([6.21](#621-batería-de-juegos-breakout-mountaincar-y-cartpole)): Breakout de MinAtar, MountainCar y CartPole, y la prueba de maestría de Breakout ([6.22](#622-breakout-prueba-de-maestría)) | fusionada; Breakout, MountainCar y CartPole medidos; maestría en curso |
| `agent/readme` | reescritura del README | fusionada |
| `agent/sueno` | sueño sobre CD, chainF, cambio de etiqueta y regla oculta | fusionada; el sueño se borró de `Cortex` |
| `agent/lenguaje` | banco de C, C++ y Rust | fusionada; ganó Rust por el puntaje fijado |
| `agent/rust-nucleo` | puerto a Rust del núcleo de dendritas, Philox, regla del `unsafe` | fusionada en `agent/corte-rust` |
| `agent/corte-rust` | corte a Rust del núcleo de dendritas | fusionada, 77eca36 |
| `agent/estabilidad7` | poda por ablación | fusionada; decisiones pendientes en [6.6](#66-poda-por-ablación) |
| `agent/estabilidad2-suma` | regresión de la suma con 3000 pares; `SymbolReliability` por defecto | fusionada |
| `agent/estabilidad2` | Thinker unificado | fusionada |
| `agent/estabilidad3` | tareas de elección: cinco reglas de crédito | fusionada |
| `agent/estabilidad4` | L3 con 3 anclas: `ChainRule` con compuerta y olvido | fusionada |
| `agent/estabilidad5` | votos pesados por fiabilidad, `Cortex._calibrate` | fusionada |
| `agent/continuo5-veredicto` | silencio de la causa vieja, be2dd05 | no pasa; borrado |
| `agent/jerarquia4` → `agent/estabilidad6` | área SoftHebb bio-elástica | **descartada** |
| `agent/posterior5` | `SymbolReliability`, d847460 | integrada por `agent/estabilidad2-suma` |
| `agent/continuo5` | `Cortex._calibrate` | integrada por `agent/estabilidad5` |
| `agent/composicion5` | composición; `prev_io` con P1 0.515, antes 0.072 | `prev_io` en main; pendiente volver a medir SCAN simple, add jump y length y el conflicto de la L1 entre SCAN y MLC; después, la inestabilidad de P1 entre semillas |
| `agent/orquesta3` | Thinker como orquesta | fusionada; matriz en 1.00 en las semillas 0-5; sigue abierta la tensión entre C5 y las cadenas, en las reglas del actor |
| `agent/composicion2` | b9cac3d: el modo serial de `agent/composicion` (89da0ae) portado a `main` como opción apagada, sin los cambios de F5; mini-SCAN da idéntico semilla por semilla | fusionada. Pendiente entonces: que el control fije lo que halla la búsqueda imitando la trayectoria entera alineada en retrospectiva, hecho con `serial` por defecto; después la curva del experimento 1 de SCAN con 3 semillas, MLC, add-jump y length, bAbI, y las regresiones de F5, `back` primero, en bloques en orden inverso |
| `integracion3` | 246cf9b | fusionada. Pendiente: tercer punto de presupuesto en la curva de anclas, 16 000 episodios; generalización por dígito antes de ligar, g/h ≫ 2, medido con `f0g`; una compuerta que solo deje aprender la regla con percepción confiable |
| `agent/consolidacion` | 276ff1b | fusionada. Pendiente: medir `ace` en el flujo de 200 000 pasos, en clases parecidas, en cadenas y en cambio de etiqueta, fases `f7b`, `f7x`, `f7s`, `f7k`, `f7c`; el punto de capacidad sin tope, `f6cap0` |
| `agent/predictivo` | 0a535bb | fusionada. Pendiente: **área recurrente de atención en lugar de V2 y V3**, aprobada, con criterios sonda ≥ V1 + 1 punto, red ≥ profundidad 2 + 0.5, 3 px en Fashion ≥ 56 % y latencia ≤ 2×; diagnosticar el V2 nulo en CIFAR-10 con 45k, **obsoleto** porque `nonneg` lo resolvió; que la poda libere rasgos viejos poco usados |
| `agent/medicion` | d77a60d | fusionada. Pendiente entonces: serie de lenguaje con el tope de neuronas triplicado, **hecha**, el criterio F no se cumple; pruebas de abejas con cifras verificadas, Howard 2018, Avarguès-Weber 2012 y Giurfa 2001 en el original; repetir la batería si cambia `bioelastic/` |
| `agent/razonamiento3` | 10eed10 | base de `agent/composicion`; se continúa en `agent/composicion` |

Las filas de la línea de base registran lo que quedó pendiente cuando se fusionaron; el estado
actual de esas líneas está en [8.4](#84-líneas-de-la-línea-de-base-en-pausa).

### 10.4 Datos

Todos públicos, descargados de repositorios públicos la primera vez que se usan:
MNIST ([fgnt/mnist](https://github.com/fgnt/mnist)),
Fashion-MNIST ([zalandoresearch/fashion-mnist](https://github.com/zalandoresearch/fashion-mnist)),
CIFAR-10 (copia binaria en [NTU-ALComLab/IWLS2021](https://github.com/NTU-ALComLab/IWLS2021)),
Free Spoken Digit Dataset ([Jakobovski/free-spoken-digit-dataset](https://github.com/Jakobovski/free-spoken-digit-dataset)),
tiny-shakespeare ([karpathy/char-rnn](https://github.com/karpathy/char-rnn)).

Los datos externos de la batería no están versionados; las fuentes están en el docstring de
`experiments/exp_external.py` y en `experiments/battery/catalogo.json`:

- SCAN, MLC y bAbI, en `ext_data/`;
- AO-CHILDES, BLiMP, Omniglot y CIFAR-10H, en los datos de la batería.

### 10.5 Reproducción de la referencia (etapa 0)

La referencia inmutable es el commit 265ff0f, publicado como la rama `referencia-2026-12-11`.
`experiments/reproducir.py` extrae ese commit con `git archive` a
`ext_data/referencia/arbol_265ff0fd3ca7/`, sin `results/` y con `ext_data/cache` vacío: ningún
resultado ni caché guardados se reutilizan. Los valores registrados se leen del mismo commit con
`git show`, de modo que la comparación no depende del árbol de trabajo.

```bash
python3 -I experiments/reproducir.py correr --modo rapido      # menos de 30 min de CPU
python3 -I experiments/reproducir.py correr --modo completo    # unas 4 h de CPU, reanudable
python3 -I experiments/reproducir.py listar --modo completo    # condiciones, costo y estado
python3 -I experiments/reproducir.py informe --modo rapido     # compara lo ya medido
rm -rf results/referencia/crudo ext_data/referencia            # para volver a empezar de cero
```

- **Requisitos.** `data/` y `ext_data/` con los datos de [10.4](#104-datos); cargo, gcc, g++ y
  clang para el núcleo Rust y el banco de lenguajes.
- **Ejecución.** Cada condición (resultado, modelo y semilla) corre en su propio proceso con
  `nice -n 19` y un hilo. Lo terminado queda en `results/referencia/crudo/`, con su tiempo de
  CPU en `crudo/_costo/`, y se salta al volver a correr: tras un reinicio, la misma orden sigue
  donde quedó. `--minutos M` no empieza una condición que no entre en M minutos.
- **Salidas.** `results/referencia/entorno.json`: versiones de Python, numpy, scipy, BLAS, rustc,
  cargo y compiladores; CPU; banderas de compilación; semillas; origen, ruta, preprocesamiento y
  partición de validación de cada dataset, tomados del código, y sha256 de los archivos de datos.
  `results/referencia/resultados.json`: por cada número, el valor registrado, el reproducido, la
  tolerancia y si pasa.

**Tolerancias.**

- **Bit a bit**, con tolerancia 0, cuando el código del camino medido no cambió desde el registro:
  la semilla fija el orden de los datos y el azar, y todo corre con un hilo.
- **Desvío entre semillas** cuando el motor cambió desde el registro: los resultados de dendritas
  en spikes anteriores al corte a Rust ([4.3](#43-núcleo-en-spikes-motor-rust-y-corte-de-comparabilidad)). Se compara
  la media sobre semillas con tolerancia 2 · s · √(1/n_rep + 1/n_reg), donde s es el desvío entre
  semillas registrado; es una cota de alrededor del 95 % para la diferencia de dos medias.

| Resultado | Registro en 265ff0f | Rápido | Completo | Tolerancia |
|---|---|---|---|---|
| Batería de estabilidad, todas las métricas salvo tiempos | `results/estabilidad/1f1680d36a92/rapido/`, la última batería registrada | `thinker_bateria` con 5 semillas; `sin_etiquetas`, `mini_scan`, `suma_mnist_3000` y `thinker_matriz_inverso` con la semilla 0 | las 13 pruebas del modo rápido de la batería, 5 semillas | bit a bit |
| Dendritas, fase 1: sonda por profundidad de la línea de base | `results/dendritas/fase1_s*.json` | semilla 0 | 5 semillas | bit a bit |
| XOR en spikes, regla de base con 1 y 3 capas y reservorio; meseta K 16 con T 100 | `f3par_*` y `hip_xor_grad16_gnorm_*`, motor C | 5 semillas | 5 semillas | desvío |
| XOR con 3 capas, T 400, control del corte a Rust | `results/corte_rust/` | 5 semillas, más el criterio de 2 a 4 resueltas | ídem | bit a bit |
| Fashion en spikes, una capa contra el reservorio ancho de 900 | `f3_spk_d1_*` y `f3_spk_wide_d3_*`, motor C | semilla 0 | 5 semillas | desvío; signo de la diferencia |
| bp en CIFAR-10 en grises con campos receptivos locales, 1 y 3 capas | `f4loc_cifar_gris_bp_*` | semilla 0 | 5 semillas y diferencia media, +3.98 | bit a bit |
| Mundo, fase 3d con el aprendiz final | `results/mundo/f3d_*` | 6 protocolos, 5 semillas, más el resumen de reglas | ídem | bit a bit, JSON completo |
| Banco de lenguajes, test de equivalencia, sin tiempos | 6.6: 271 tests | `bench/lenguaje/test_equivalencia.py` | ídem | igualdad exacta |

**Resultado del modo rápido**, en 2 CPU Xeon a 2.3 GHz, Python 3.13.18, numpy 2.5.3 y rustc 1.97.0:
26.1 min de CPU; 67 de 69 comparaciones pasan.

- **Bit a bit.** Fase 1, V1 / V2 / V3 de la semilla 0: 87.70 / 85.34 / 77.88. XOR con T 400 en
  Rust: las 5 semillas, con curva y crédito por capa; 4 de 5 resueltas. bp local, semilla 0: 42.14
  con 1 capa, 45.86 con 3 capas, +3.72. El mundo: los 30 registros y el resumen de reglas, con la
  fuente falsa que persiste en 1 de 5, el miedo generalizado en 1 de 4 y las muertes. Banco de
  lenguajes: 271 tests pasan y 126 se saltan por diseño. Batería: `sin_etiquetas`, `mini_scan`,
  `suma_mnist_3000`, `thinker_matriz_inverso` y las semillas 0, 1 y 3 de `thinker_bateria`.
- **Dentro del desvío**, con el motor Rust y Philox contra el registro del motor C:
  - XOR de base: 1 capa 5 de 5, igual que antes; 3 capas 0 de 5, media 0.65 contra 0.60; el
    reservorio 1 de 5, 0.70 contra 0.75.
  - Meseta con T 100: 1 capa 3 de 5, contra 4 de 5, media 0.921 contra 0.923; 3 capas 2 de 5,
    contra 1 de 5, media 0.823 contra 0.728. Los conteos cambian y las medias quedan dentro de la
    tolerancia.
  - Fashion, semilla 0: una capa 79.6 contra 79.8 ± 0.5; el reservorio ancho, 81.4 contra
    81.5 ± 0.3. La capa sigue perdiendo contra el reservorio.
- **No pasa.** `thinker_bateria` en las semillas 2 y 4: el borrado de `en_curso` (71fa3ec) cambió
  esas semillas después del registro. Está en el
  [registro de resultados negativos](#7-registro-de-resultados-negativos). `en_curso` se restauró
  con la regla de piso asimétrica y se volvió a borrar con la simétrica
  ([5.2](#52-regla-de-comparación)). El Thinker de main es otra vez el de 265ff0f, y la batería
  registrada vigente es la de 265ff0f, medida por el modo completo
  (`results/estabilidad_265ff0fd3ca7.md`).

**Resultado del modo completo**, en la misma máquina: 181.6 min de CPU; 128 de 131 comparaciones
pasan.

- **Bit a bit.** La batería rápida entera, 13 pruebas por 5 semillas, salvo `thinker_bateria` en
  las semillas 2 y 4: el borrado de `en_curso` no cambió ninguna otra de las 65 condiciones. Fase
  1, 5 semillas: 88.10 / 85.56 / 77.29, como en 6.1.1. bp local, 5 semillas: diferencia media +3.98,
  igual a la registrada.
- **Dentro del desvío.** Fashion en spikes, sonda de la capa de arriba: una capa 80.0 ± 0.6 contra
  79.8 ± 0.5; el reservorio ancho, 81.5 ± 0.2 contra 81.5 ± 0.3. La capa sigue perdiendo contra el
  reservorio. La precisión de salida del reservorio también pasa: 79.6 contra 80.0.
- **No pasa.** La precisión de salida de Fashion en spikes con una capa: 76.5 ± 1.5 contra
  77.0 ± 0.3, diferencia −0.52 con tolerancia 0.41. La caída viene de la semilla 3, 74.0 contra
  76.9 con el motor C, cuya sonda es normal, 79.5. Está en el
  [registro de resultados negativos](#7-registro-de-resultados-negativos).

## 11. Referencias

Las referencias de los fundamentos biológicos están enlazadas en la [sección 3](#3-fundamentos-biológicos).
Referencias de la línea de base y de la escala:

- Neuronas: Azevedo et al. 2009 — https://pubmed.ncbi.nlm.nih.gov/19226510/
- Sinapsis: Pakkenberg et al. 2003 — https://pubmed.ncbi.nlm.nih.gov/12543266/
- Áreas corticales: Glasser et al. 2016 — https://pmc.ncbi.nlm.nih.gov/articles/PMC4990127
- Jerarquía visual: Felleman & Van Essen 1991
- K computer: RIKEN 2013 — https://www.riken.jp/en/pr/press/2013/20130802_1/
- Llama 3.1 405B (config): https://huggingface.co/neuralmagic/Meta-Llama-3.1-405B-Instruct-FP8
- Dopamina y error de predicción: Schultz, Dayan & Montague 1997 — https://pubmed.ncbi.nlm.nih.gov/9054347/
- Codificación predictiva: Rao & Ballard 1999 — https://pubmed.ncbi.nlm.nih.gov/10195184/
- Sistemas complementarios: Kumaran, Hassabis & McClelland 2016 — https://web.stanford.edu/~jlmcc/papers/KumaranHassabisMcClelland16FinalMS.pdf
- Esquemas: Tse et al. 2007 — https://pubmed.ncbi.nlm.nih.gov/17412951/
- Hipercorrección: Butterfield & Metcalfe 2006 — https://link.springer.com/article/10.1007/s11409-006-6894-z
- Detección de errores: Yeung, Botvinick & Cohen 2004 — https://www.ece.uvic.ca/~bctill/papers/learning/Yeung_etal_2004a.pdf
- ACh y NE: Yu & Dayan 2005 — https://princetonuniversity.github.io/NEU-PSY-502/_static/pdf/Class%208/Yu2005.pdf
- Reconsolidación: Sevenster, Beckers & Kindt 2014 — https://pmc.ncbi.nlm.nih.gov/articles/PMC4201815 · replicación fallida 2022 — https://dare.uva.nl/id/13529732-f331-4b02-9d1f-b520022508c3
- Efecto de testeo: Roediger & Karpicke 2006 — https://psychology.ecu.edu/wp-content/pv-uploads/sites/216/2019/03/Roediger-Karpicke-2006.pdf
- Sueño: Klinzing, Niethard & Born 2019 — https://www.nature.com/articles/s41593-019-0467-3
- Aprendizaje trans-situacional: Smith & Yu 2008 — https://pmc.ncbi.nlm.nih.gov/articles/PMC2271000
- Número: Le Corre & Carey; Piantadosi, Tenenbaum & Goodman 2012 — https://web.stanford.edu/%7engoodman/papers/COGNIT2374.pdf
- Empezar simple: Elman 1993 — https://web.cs.swarthmore.edu/~meeden/cogs1/s07/elman_cognition1993.pdf · Rohde & Plaut 1999 — https://www.cnbc.cmu.edu/~plaut/papers/pdf/RohdePlaut99Cog.startingSmall.pdf
- Prefrontal como meta-RL: Wang et al. 2018 — https://www.nature.com/articles/s41593-018-0147-8
- Mapas cognitivos: Behrens et al. 2018 — https://www.pubmed.gov/30359611/
- Suma con imágenes: Manhaeve et al., DeepProbLog — https://arxiv.org/pdf/1907.08194 · Dai et al. 2019, aprendizaje abductivo — https://proceedings.neurips.cc/paper/2019/hash/9c19a2aa1d84e04b0bd4bc888792bd1e-Abstract.html · atajos de razonamiento: Marconato et al. 2023 — https://arxiv.org/pdf/2302.01242
- Causas latentes: Gershman, Monfils, Norman & Niv 2017 — https://elifesciences.org/articles/23763v2
- Conjuntos de tareas: Collins & Frank 2013 — https://pmc.ncbi.nlm.nih.gov/articles/PMC3974273
- Neuromoduladores y meta-aprendizaje: Doya 2002 — https://doi.org/10.1016/S0893-6080(02)00044-8
- Mapa estructural: Whittington et al. 2020 — https://pmc.ncbi.nlm.nih.gov/articles/PMC7707106
- Inhibición lateral anti-Hebbiana: Földiák 1990 — https://link.springer.com/doi/10.1007/BF02331346
- Hebb local multicapa: Journé et al. 2023, SoftHebb — https://arxiv.org/abs/2209.11883v2
- Invariancia con plasticidad predictiva: Halvagal & Zenke 2023 — https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10620089/
- Escalado de algoritmos biológicos: Bartunov et al. 2018 — https://arxiv.org/abs/1807.04587
- Composicionalidad con meta-aprendizaje: Lake & Baroni 2023 — https://pmc.ncbi.nlm.nih.gov/articles/PMC10620072
- Lenguaje con datos de escala infantil: BabyLM — https://arxiv.org/html/2504.08165v1
- Prueba de Turing encarnada: Zador et al. 2023 — https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10033876/
- Confianza en ratas: Kepecs et al. 2008 — https://doi.org/10.1038/nature07200 · conceptos en abejas: Giurfa et al. 2001 — https://www.doi.org/10.1038/35073582

Referencias de la comparación externa ([9.1](#91-comparación-externa)):

- MNIST permutado de una pasada: Chaudhry, Ranzato, Rohrbach y Elhoseiny 2019, A-GEM — https://arxiv.org/abs/1812.00420
- MNIST permutado de una pasada con redes de spikes: Xiao, Meng, Zhang, He y Lin 2024, HLOP — https://arxiv.org/abs/2402.11984
- MNIST dividido de una pasada: Aljundi et al. 2019, MIR — https://arxiv.org/abs/1908.04742
- Memoria episódica: Lopez-Paz y Ranzato 2017, GEM — https://arxiv.org/abs/1706.08840
- Tres escenarios de aprendizaje continuo: van de Ven, Tuytelaars y Tolias 2022 — https://doi.org/10.1038/s42256-022-00568-3
- Aprendizaje continuo online en imágenes naturales: Mai et al. 2022 — https://arxiv.org/abs/2101.10423
- EWC: Kirkpatrick et al. 2017 — https://arxiv.org/abs/1612.00796 · inteligencia sináptica: Zenke, Poole y Ganguli 2017 — https://arxiv.org/abs/1703.04200
- Compuertas de contexto: Masse, Grant y Freedman 2018 — https://doi.org/10.1073/pnas.1803839115
- Alineamiento de feedback: Lillicrap et al. 2016 — https://doi.org/10.1038/ncomms13276 · directo: Nøkland 2016 — https://arxiv.org/abs/1609.01596
- Ráfagas: Payeur et al. 2021 — https://www.biorxiv.org/content/10.1101/2020.03.30.015511.full.pdf
- Microcircuitos dendríticos: Sacramento et al. 2018 — https://proceedings.neurips.cc/paper/2018/hash/1dc3a89d0d440ba31729b0ba74b93a33-Abstract.html · Urbanczik y Senn 2014 — https://doi.org/10.1016/j.neuron.2013.11.030
- e-prop: Bellec et al. 2020 — https://doi.org/10.1038/s41467-020-17236-y
- Forward-forward: Hinton 2022 — https://arxiv.org/abs/2212.13345
- Codificación predictiva con plasticidad hebbiana: Whittington y Bogacz 2017 — https://doi.org/10.1162/NECO_a_00949
- BTSP: Wu y Maass 2025 — https://doi.org/10.1038/s41467-024-55563-6
- Circuito de la mosca: Shen, Dasgupta y Navlakha 2023 — https://arxiv.org/abs/2107.07617
- Redes de compuerta dendrítica: Sezener et al. 2021 — https://www.biorxiv.org/content/10.1101/2021.03.10.434756

Referencias de la batería de juegos ([6.21](#621-batería-de-juegos-breakout-mountaincar-y-cartpole)):

- MinAtar: Young y Tian 2019 — https://arxiv.org/abs/1903.03176 · https://github.com/kenjyoung/MinAtar
- Aprendizaje por refuerzo en línea sin repetición: Elsayed, Vasan y Mahmood 2024 — https://arxiv.org/abs/2410.14606 · Nilaksh et al. 2026 — https://arxiv.org/abs/2602.09396
- MountainCar con DQN: Gou y Liu 2019 — https://arxiv.org/abs/1903.09295 · red de spikes con TD en control clásico: Chevtchenko et al. 2023 — https://arxiv.org/abs/2307.02947
- Inferencia activa en MountainCar: Tschantz, Millidge, Seth y Buckley 2020 — https://arxiv.org/abs/2002.12636 · Daniel Noel et al. 2021 — https://arxiv.org/abs/2106.02390
- Codificación gruesa en control: Sutton 1996 — http://incompleteideas.net/papers/sutton-96.pdf
- Moldeado basado en potencial: Ng, Harada y Russell 1999 — https://mlanthology.org/icml/1999/ng1999icml-policy/
- Células de lugar: O'Keefe y Dostrovsky 1971 — https://doi.org/10.1016/0006-8993(71)90358-1 · códigos de población: Pouget, Dayan y Zemel 2000 — https://doi.org/10.1038/35039062 · campos receptivos gaussianos: Bohte, Kok y La Poutré 2002 — https://doi.org/10.1016/S0925-2312(01)00658-0
- Actor-crítico con células de lugar: Foster, Morris y Dayan 2000 — https://doi.org/10.1002/(SICI)1098-1063(2000)10:1%3C1::AID-HIPO1%3E3.0.CO;2-1 · Frémaux, Sprekeler y Gerstner 2013 — https://doi.org/10.1371/journal.pcbi.1003024
- Control por energía: Åström y Furuta 2000 — https://doi.org/10.1016/S0005-1098(99)00140-5

Referencias de la velocidad de aprendizaje ([6.25](#625-velocidad-de-aprendizaje-repaso-despierto-y-tercer-factor-en-las-ocultas)):

- Repaso en el hipocampo: Foster y Wilson 2006 — https://doi.org/10.1038/nature04587 · Mattar y Daw 2018 — https://doi.org/10.1038/s41593-018-0232-z
- Repetición de experiencia: Lin 1992 — https://doi.org/10.1007/BF00992699 · Schaul et al. 2016 — https://arxiv.org/abs/1511.05952 · Zhang y Sutton 2017 — https://arxiv.org/abs/1712.01275
- Tres factores: Frémaux y Gerstner 2016 — https://doi.org/10.3389/fncir.2015.00085 · Rombouts, Bohte y Roelfsema 2015 — https://doi.org/10.1371/journal.pcbi.1004060 · Pozzi, Bohté y Roelfsema 2018 — https://arxiv.org/abs/1811.01768
- Mínimos cuadrados y gradiente natural: Bradtke y Barto 1996 — https://doi.org/10.1007/BF00114723 · Xu, He y Hu 2002 — https://arxiv.org/abs/1106.0707 · Bhatnagar et al. 2009 — https://doi.org/10.1016/j.automatica.2009.07.008
- Objetivos auxiliares: Jaderberg et al. 2017 — https://arxiv.org/abs/1611.05397

Referencias del sueño de episodios ([6.26](#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)):

- Separación y completado de patrones: Marr 1971 — https://doi.org/10.1098/rstb.1971.0078 · McNaughton y Morris 1987 — https://doi.org/10.1016/0166-2236(87)90092-3 · Rolls 2013 — https://doi.org/10.3389/fnsys.2013.00074 · Yassa y Stark 2011 — https://pmc.ncbi.nlm.nih.gov/articles/PMC3183227
- Actualización de recuerdos: Sevenster, Beckers y Kindt 2013 — https://pubmed.ncbi.nlm.nih.gov/23413355/ · hambre y vigilia: Yamanaka et al. 2003 — https://doi.org/10.1016/S0896-6273(03)00331-3
- Sinapsis de varias escalas: Benna y Fusi 2016 — https://doi.org/10.1038/nn.4401 · Kaplanis, Shanahan y Clopath 2018 — https://arxiv.org/abs/1802.07239 · copia lenta con repaso: Arani, Sarfraz y Zonooz 2022 — https://arxiv.org/abs/2201.12604 · sin repaso: Bhat et al. 2025 — https://arxiv.org/abs/2505.21942

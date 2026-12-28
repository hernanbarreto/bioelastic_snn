[Registro experimental](README.md) · Resumen y estado del plan hasta la 0.5.0

## 1. Resumen

### Objetivo y principio rector

BioElastic es una red neuronal bioinspirada que aprende online, muestra por muestra, con reglas
locales y sin gradientes globales. El objetivo, con plazo en diciembre de 2027, es la mejor red de
aprendizaje online bioinspirada: una mente sin cuerpo que vive en un mundo digital, movida por la
necesidad, que se regula, duerme y aprende sola. El aprendizaje lo gobierna la necesidad: ningún
organismo aprende porque sí, y la etapa en curso se evalúa por la vida en el mundo digital.

**Principio rector: inteligencia persistente y suficiente** (metadato: 2026-12-26; reglas completas en
[2.5](02-principios.md#25-plan-de-investigación-por-etapas), regla 10). Es la referencia para diseñar y juzgar cada pieza.

1. **El riesgo vital es que lo que se sabe deje de alcanzar,** porque aparece un desafío nuevo o porque cambia el
   entorno. Ese riesgo abre el aprendizaje.
2. **Alcanzado el máximo nivel que puede, y sin cambios, no hay riesgo.** La red deja de aprender eso, vive de lo
   que sabe y sigue atenta. Si todavía puede mejorar, sigue mejorando.
3. **Lo aprendido se conserva.** Lo nuevo no pisa lo anterior; si cambia una parte, se reaprende esa parte.
4. **No hay hambre de aprender.** Una necesidad permanente de aprender para vivir es incompatible con existir.
5. **Inteligencia es usar lo que se sabe en lo que nunca se vio** (metadato: 2026-12-27). Ante un problema nuevo, la red entiende qué
   tipo de problema es, ve qué herramientas propias sirven, de uno o de varios dominios, y juzga si alcanzan. Si alcanzan, las usa o
   las combina; si no, aprende solo lo que falta. Prueba y controles en el punto 23 de «Lo que sigue».

Estado (0.5.0): es el objetivo de diseño y se cumple en parte. Lo que ya le alcanza queda guardado y lo nuevo casi no lo pisa; lo aprendido le sirve en un problema parecido que se ve distinto, sin rótulo del mundo
([6.41](06c-resultados-6.36-a-6.43.md#641-la-red-entera-recuerdos-soltar-y-marco-juntos)). Falta que sostenga siempre lo que domina, que siga mejorando cuando todavía puede y que elija qué experiencia sirve.

**Líneas de trabajo** (metadato: 2026-12-28).

| Línea | Qué busca | Qué se sabe hasta ahora | Estado |
|---|---|---|---|
| Recuerdos que conviven | Que lo nuevo no pise lo anterior | Después de otros juegos sabe CartPole, 0.986 contra 0.028 de la 0.4.0 ([6.36](06c-resultados-6.36-a-6.43.md#636-una-vida-de-desafíos-olvidar-descansar-y-recordar-antes-de-aprender), [6.41](06c-resultados-6.36-a-6.43.md#641-la-red-entera-recuerdos-soltar-y-marco-juntos)) | En la red desde la 0.5.0 |
| Usar lo que sabe en lo nuevo | Punto 5 del principio rector | El marco propio transfiere sin rótulo entre atrapar y Pong ([6.39](06c-resultados-6.36-a-6.43.md#639-usar-lo-aprendido-en-otro-problema-de-dónde-sale-lo-común)). Falta elegir qué experiencia sirve | En la red desde la 0.5.0; elegir, escalón 5 |
| Saber si va por buen camino y no fallar lo que ya sabe | Que una vez que aprende lo sostenga | Sobre la 0.4.0, con horizonte aprendido y repaso del camino, 97 de 100 vidas terminan llegando siempre en MountainCar, contra 12 ([6.37](06c-resultados-6.36-a-6.43.md#637-capas-que-pagan-la-vuelta-del-error-que-aprende)) | Escalón 1 de la 0.6.0 |
| Capas | Que agregar capas mejore a la red | La vuelta del error que aprende sostiene tres capas en los bancos ([6.37](06c-resultados-6.36-a-6.43.md#637-capas-que-pagan-la-vuelta-del-error-que-aprende)) | La vuelta, en la red desde la 0.4.0; más capas en los juegos, sin medir |
| Dormir o repasar | Qué hace falta para no olvidar en los bancos | El repaso está demostrado; que haga falta dormir para hacerlo, no | Desde la 0.5.0 repasa despierta |
| Necesidad de cada función | Sacar lo que sobra (regla 11) | Cuatro piezas sobran solas, y sacarlas juntas atrasa el aprendizaje ([6.38](06c-resultados-6.36-a-6.43.md#638-qué-es-necesario-auditoría-del-default)) | Abierta |

El sustrato se elige por evidencia, en este orden: la red que mejor aprende, después la que aprende
más rápido y después la que menos energía consume ([2.5](02-principios.md#25-plan-de-investigación-por-etapas)).
Hoy es una red en tasas de piramidales de dos compartimentos, con plasticidad local por ráfagas en
valor esperado (H3c) en las ocultas, una retroalimentación que aprende (desde la 0.4.0), una salida que aprende con el
error en el dominio log-odds, un circuito lateral por capa que frena la plasticidad de los modos
fuertes de su entrada (velocidad propia por modo), una compuerta de necesidad, un repaso de episodios que
repone lo que detecta que olvidó (dormida desde la 0.3.0, despierta desde la 0.5.0), una exploración que solo actúa cuando nada de lo que pasa enseña (desde la 0.4.0) y,
desde la 0.5.0, ramas que guardan lo que alcanza, un hábito que se suelta cuando pierde y un marco propio que ubica lo que ve por el efecto de sus actos ([6.41](06c-resultados-6.36-a-6.43.md#641-la-red-entera-recuerdos-soltar-y-marco-juntos))
([4.1](04-arquitectura.md#41-arquitectura-vigente-el-cerebro-en-tasas)). En el banco de conjunciones iguala en acierto
a la mejor versión en spikes (0.955 contra 0.953), llega a 0.9 en 5 520 presentaciones de media
contra 13 680 y gasta 484 spikes esperados por inferencia contra 3 172
([6.2.4](06a-resultados-6.1-a-6.18.md#624-banco-de-conjunciones-la-causa-y-el-sustrato)). El nombre del repositorio, *snn*
(*spiking neural network*), es de cuando el sustrato era de spikes; el núcleo en spikes, en Rust,
sigue en `nucleo/` ([4.3](04-arquitectura.md#43-núcleo-en-spikes-motor-rust-y-corte-de-comparabilidad)).

Las etapas 0 a 2 están cumplidas, la 3 quedó cerrada en su forma supervisada y la 4 está cumplida.
Necesidad 3 confirmó el cerebro: aprendiendo siempre vive más que la misma red sin plasticidad
(+12 224 pasos, IC 95 % [9 515, 14 934]) y que el reservorio que también aprende siempre (+6 218,
IC [2 832, 9 605]). En la prueba de salida, con 272 semillas nuevas, la plasticidad queda abierta
del todo durante la crianza, el período crítico, y después la gobierna la necesidad de energía o
de información (g3). Así cumple los 4 criterios: vive y anticipa igual que aprender siempre, con un
23 % menos de energía de aprender ([6.2.9](06a-resultados-6.1-a-6.18.md#629-necesidad-6-período-crítico-y-salida-de-la-etapa-4)).
Las compuertas que cierran desde el nacimiento (g2 y g3) anticipaban peor, y toda la pérdida estaba
en el primer tercio de la vida. La distancia con el techo sigue grande: el cerebro anticipa 0.65 y
vive 17 114 pasos de media, contra 0.98 y 30 000 de una tabla que conoce la estructura del mundo.
Después de un cambio de reglas, la mediana para volver al 90 % del acierto previo era de 2 500 a
2 900 pasos, contra 321 de la tabla. La causa resultó ser la saturación de la salida: la regla de H3c
no desaprende una salida saturada. Con el error de la salida en el dominio log-odds, que pasó al
default con 272 semillas nuevas en W4, el cerebro anticipa 0.827 contra 0.640, vive 18 767 pasos
contra 11 175 y vuelve a anticipar tras reglas nuevas en 609 pasos contra 1 061; en W2, en 881
pasos contra 2 503 ([6.12](06a-resultados-6.1-a-6.18.md#612-error-de-salida-en-el-dominio-log-odds-prueba-formal)). En los
bancos externos aprende más rápido en una pasada, olvida más y el acierto final no cambia. Con la
velocidad propia por modo, también en el default desde 6.14, anticipa 0.952 contra 0.830 y vive
28 794 pasos contra 18 807, con otras 272 semillas nuevas; tras reglas nuevas vuelve a anticipar en
336 pasos ([6.14](06a-resultados-6.1-a-6.18.md#614-velocidad-propia-por-modo-local-prueba-formal)).

Contra el estado del arte externo, en tres bancos públicos de aprendizaje continuo de una pasada
(MNIST permutado con los protocolos de A-GEM y de HLOP, y MNIST dividido por clases con el de
MIR), la red queda al nivel del aprendizaje sin protección y lejos de los métodos con
consolidación o memoria: 70.3 % contra 95.15 % de HLOP en el permutado de 10 tareas
([9.1](09-comparacion-externa.md#91-comparación-externa)). La etapa 5 está en curso. Su primera prueba, consolidación local
por marcado y captura disparada por la sorpresa, subió el permutado de A-GEM de 46.9 a 65.4 % y no
movió el de HLOP. No cumplió su criterio ([6.7](06a-resultados-6.1-a-6.18.md#67-consolidación-por-marcado-y-captura-etapa-5-primera-prueba)). La segunda, proyección ortogonal hebbiana,
ganó en los dos permutados: 74.3 % en el de A-GEM, sobre el EWC publicado, y 81.9 % en el de HLOP.
En el mundo W2 acortó la vida. W2 no mide la memoria, porque sus reglas viejas no vuelven, así que
por la regla 6 de 2.5 la proyección no se borró. La tercera prueba la sujetó a la necesidad: volvió
a ganar en los dos permutados (+26.2 y +11.3 puntos). Para el mundo se diseñó W3, con estaciones que
vuelven, pero no pasó su validación: recordar sube la anticipación y no paga con claridad en vida.
W4 cambia la economía: una apuesta errada cuesta. Pasó la validación: la vida crece con el acierto
y recordar paga. Desde ahí es el mundo de evaluación, y en él la etapa 4 se sostiene. En W4 el
default ya recuerda las estaciones que vuelven, y la proyección solo agrega costo: vive 2 067 pasos
menos. W5, con estaciones que vuelven tras ausencias largas, no se pudo validar. La proyección
queda como candidata de bancos ([6.11](06a-resultados-6.1-a-6.18.md#611-memoria-de-largo-plazo-w5-etapa-5-quinta-prueba)).
La sexta prueba es un sueño con repaso generativo. Un hipocampo de asambleas hebbianas, sin guardar
ejemplos, reinstala patrones nuevos de cada clase y contexto; la red duerme cuando la presión de
sueño, que crece con el error de lo aprendido, supera un umbral. Saca al dividido por clases del
piso: 75.0 % contra 19.0 % (+56.0 puntos, 10 de 10), 7.1 debajo de ER, con el doble de memoria en bytes. En los
permutados sube a 80.9 % (+33.9) en el de A-GEM y a 78.5 % (+8.2) en el de HLOP. Con la salida en
log-odds del default, en la octava prueba, sube a 87.6 % en el permutado de A-GEM, a la par de SI
con gradiente, y a 86.8 % en el de HLOP; en el dividido aprende la tarea nueva y olvida más las
viejas, y el acierto final no sube con claridad (+2.3 puntos, IC [−2.9, 7.4]). En W4 el default no
olvida al volver una estación, así que W4 no mide lo que el sueño aporta, y dormir le cuesta 1 982
pasos de vida. Ese sueño, el generativo, queda como candidato fuera del default ([6.13](06a-resultados-6.1-a-6.18.md#613-sueño-con-repaso-generativo-etapa-5-sexta-prueba), [6.18](06a-resultados-6.1-a-6.18.md#618-sueño-con-salida-en-log-odds-y-sueño-en-w4-etapa-5-octava-prueba)).
La novena prueba es el sueño por necesidad, la primera que se decide con la regla 8 de 2.5. La red
duerme cuando detecta, sondeándose con su hipocampo, que olvidó lo que no está viendo. En el dividido
llega a 81.2 % contra 36.7 % del default, el mejor acierto del proyecto en ese banco, con un tercio
de los repasos, y gana también en los dos permutados (80.9 y 86.1 %). En W4 no cumple la no inferioridad: vive 7 093 pasos menos y anticipa 0.065 menos.
El daño está en las vidas que duermen. El diagnóstico previo aisló la causa: el hipocampo genera
conjunciones de orden 2 falsas, y cada sueño enseña lo que el mundo no produce. Queda como candidato
([6.23](06b-resultados-6.19-a-6.35.md#623-sueño-por-necesidad-etapa-5-novena-prueba)).
La décima prueba corrige esa causa: el hipocampo guarda episodios reales y la red duerme solo en ratos
seguros. Gana en los tres bancos (79.8, 83.5 y 87.6 %; +41.2, +20.4 y +16.2 puntos) y en W4 ya no daña: la
vida y la anticipación cumplen la no inferioridad. En el examen único, con 20 semillas, baja 1.85 niveles
en el Pong que evoluciona (IC [−3.48, −0.22]). En 90 vidas nuevas esa caída no se repite: −0.12 niveles (IC [−0.61, 0.36]).
**Es parte del default desde la versión 0.3.0.** No mejora ningún juego, y en CartPole gasta 20 % más de spikes
([6.26](06b-resultados-6.19-a-6.35.md#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)).
La séptima prueba suma la salida en log-odds a la proyección con necesidad. Supera a cada pieza sola
en los dos permutados: 86.0 % en el de HLOP, el mejor acierto final del proyecto en ese banco, y
76.7 % en el de A-GEM. Pero falla el control de daño en el de A-GEM: la tasa que protege allí aprende
la primera tarea 6.0 puntos más lento que la salida en log-odds sola, y no gana
([6.16](06a-resultados-6.1-a-6.18.md#616-proyección-con-necesidad-y-salida-en-log-odds-etapa-5-séptima-prueba)).
La capa rala fija de la exploración de 8.5, 128 unidades con 8 activas entre la entrada y las
ocultas, anticipa mejor en W4, 0.964 contra 0.950, pero cuesta 3.2 × 10⁻⁴ de energía por paso y
vive 3 624 pasos menos. No pasa al default y queda como candidata
([6.20](06b-resultados-6.19-a-6.35.md#620-capa-rala-fija-en-el-cerebro-prueba-formal)).

El balance de energía de W4 se auditó. El informado excluía la penalidad de las apuestas erradas y
salía positivo en condiciones que mueren en casi todas las vidas. Corregido, ninguna condición gana
energía después del destete; las conclusiones de la etapa 4 no cambian
([6.15](06a-resultados-6.1-a-6.18.md#615-auditoría-del-balance-de-energía)).

Pong es el primer banco de vida real ([6.19](06b-resultados-6.19-a-6.35.md#619-pong-banco-de-vida-real)). Usa el juego, la
codificación y la duración de DishBrain, con el azar calibrado a su control in silico. En los
minutos 6 a 20, el default hace 1.34 golpes por peloteo (IC [1.23, 1.45]), sobre los 1.14 de las
neuronas humanas, con la misma mejora. Un DQN chico con la misma entrada y el mismo presupuesto
hace 7.04: la red pierde la velocidad. A la larga gana la tasa final con dificultad fija, 0.965
contra 0.86 a 0.91 del RL. En un mundo que se vuelve más difícil en la misma vida llega al nivel 14,
contra 3.6 del DQN; el techo de ese tramo lo pone el código de 8 sitios.

La batería de juegos mide cada mejora contra externos y contra las versiones pasadas
([6.21](06b-resultados-6.19-a-6.35.md#621-batería-de-juegos-breakout-mountaincar-y-cartpole)). En Breakout de MinAtar, el default
rompe 4.68 ladrillos por episodio a los 200 000 pasos, a la par de los DQN y AC(0.8) publicados. Con
la misma entrada, un AC(λ) chico llega a 16.1 en todas las vidas, y el default solo aprende a seguir
la pelota en 8 de 30. En MountainCar, con el premio escaso, no explora: llega a la cima en 1 de 20
vidas, contra 8 y 9 de sus versiones pasadas y 20 del DQN. En CartPole gana al DQN y al AC(λ).

Con curiosidad, la novedad como premio cuando la energía baja, 13 de 20 vidas llegan a la cima de MountainCar, contra
ninguna del default con las mismas semillas. No pasa al default, porque empeora Pong, CartPole y W4
([6.28](06b-resultados-6.19-a-6.35.md#628-curiosidad-y-memoria-temporal-la-novedad-como-premio-y-la-predicción-larga)).

El progreso al aprender, como premio, no da señal en estos mundos. Un segundo crítico sin premio, que lleva cuánto queda por
conocer, resuelve MountainCar en 10 de 10 vidas piloto, y tampoco entra: con el mismo peso empeora Pong
([6.29](06b-resultados-6.19-a-6.35.md#629-curiosidad-por-progreso-al-aprender-y-el-valor-de-lo-desconocido)). El daño es lo que la señal escribe en el
actor; llevada solo a la elección del acto, daña menos el final y atrasa el aprendizaje ([6.33](06b-resultados-6.19-a-6.35.md#633-explorar-en-la-elección-y-no-en-el-aprendizaje)).
Expresada solo cuando nada de lo que pasa enseña, las 40 vidas de MountainCar llegan a la cima, contra ninguna del default. Así dañaba W4 después
del destete. Si además se calla mientras lo que la red sabe la sustenta, no daña ningún mundo y conserva la ganancia: en Acrobot, un juego que no se usó
para diseñarla, llega al dominio en 37 726 pasos contra 81 841. Entra a la versión que junta las piezas que ayudan ([6.35](06b-resultados-6.19-a-6.35.md#635-el-silencio-de-la-vida-explorar-solo-cuando-nada-de-lo-que-pasa-enseña)).

La primera generación, `Cortex` con el `Thinker`, queda como vara de comparación
([4.5](04-arquitectura.md#45-línea-de-base-cortex-y-thinker)).

### Videos

Fragmentos cortos en GIF; cada uno enlaza al video completo. Las galerías completas están en
[6.19](06b-resultados-6.19-a-6.35.md#619-pong-banco-de-vida-real), [6.19.1](06b-resultados-6.19-a-6.35.md#6191-prueba-de-maestría) y
[6.21](06b-resultados-6.19-a-6.35.md#621-batería-de-juegos-breakout-mountaincar-y-cartpole).

**Versión 0.4.0** ([6.37](06c-resultados-6.36-a-6.43.md#637-capas-que-pagan-la-vuelta-del-error-que-aprende)), contra la 0.3.0 y el azar en la misma vida. La semilla no se eligió mirando: en cada juego es la vida de la 0.4.0 más cercana a la mediana de la
prueba de versión, y la vida grabada da el mismo número que la medida. En esa vida, la 0.3.0 rinde igual en Pong y en CartPole; en Acrobot y MountainCar no llega a la meta ni una vez en el último quinto de la vida.

| | |
|---|---|
| [![Pong: 0.4.0, 0.3.0 y azar](../../results/galeria/v040_pong_comparacion.gif)](../../results/version04/videos/pong_comparacion_s41002.mp4)<br>Pong: las dos redes terminan en el nivel 15 | [![CartPole: 0.4.0, 0.3.0 y azar](../../results/galeria/v040_carro_comparacion.gif)](../../results/version04/videos/carro_comparacion_s41106.mp4)<br>CartPole: 482 y 483 pasos en pie al final; 22 al azar |
| [![Acrobot: 0.4.0, 0.3.0 y azar](../../results/galeria/v040_acrobot_comparacion.gif)](../../results/version04/videos/acrobot_comparacion_s41046.mp4)<br>Acrobot: llega en 95 pasos; la 0.3.0 no llega | [![MountainCar: 0.4.0, 0.3.0 y azar](../../results/galeria/v040_montana_comparacion.gif)](../../results/version04/videos/montana_comparacion_s41021.mp4)<br>MountainCar: llega en parte de los intentos y **no lo domina**, 187 pasos de media; la 0.3.0 no llega |

**Versiones anteriores**

| | |
|---|---|
| [![Pong: final de la racha de 1 000 golpes seguidos sin errar](../../results/galeria/pong_racha_mil.gif)](../../results/pong/videos/maestria/racha_completa_8_s500.mp4)<br>Pong, maestría: la racha de 1 000 golpes seguidos sin errar (video completo de 80 s) | [![Pong: nivel 25 del mundo que evoluciona](../../results/galeria/pong_nivel25.gif)](../../results/pong/videos/maestria/maestria_8_s500_nivel25_maximo.mp4)<br>Pong, mundo que evoluciona: nivel 25, pelota 4,75 por paso y paleta de 6 |
| [![Pong: red actual, versión anterior y azar](../../results/galeria/pong_comparacion.gif)](../../results/pong/videos/medicion/comparacion_default_h3c_azar_s0.mp4)<br>Pong: red actual, versión anterior y paleta al azar en la misma vida | [![Breakout: red actual, versión anterior y AC(λ)](../../results/galeria/breakout_comparacion.gif)](../../results/juegos/breakout/videos/breakout_comparacion_s0.mp4)<br>Breakout de MinAtar: red actual, versión anterior y AC(λ) |
| [![MountainCar: comparación](../../results/galeria/montana_comparacion.gif)](../../results/juegos/montana/videos/montana_comparacion_s0.mp4)<br>MountainCar con premio escaso: comparación | [![CartPole: comparación](../../results/galeria/carro_comparacion.gif)](../../results/juegos/carro/videos/carro_comparacion_s0.mp4)<br>CartPole: comparación |
| [![MountainCar: primera llegada a la cima con curiosidad](../../results/galeria/curiosidad_montana.gif)](../../results/curiosidad/montana/videos/montana_primera_llegada_curiosidad_s4002.mp4)<br>MountainCar: primera llegada a la cima con curiosidad (candidata), junto a la red actual | [![Breakout: red actual y con curiosidad](../../results/galeria/curiosidad_breakout.gif)](../../results/curiosidad/breakout/videos/breakout_comparacion_curiosidad_s4000.mp4)<br>Breakout: red actual y con curiosidad (candidata), semilla 4000 |
| [![MountainCar: primera llegada a la cima con el valor de lo desconocido](../../results/galeria/desconocido_montana.gif)](../../results/progreso/montana/videos/montana_primera_llegada_desconocido_s210.mp4)<br>MountainCar: primera llegada a la cima con el valor de lo desconocido (candidata, semilla piloto 210), en el episodio 26, junto a la red actual | |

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
| Repaso despierto, primera forma | Prueba formal: no entra | Candidato | 6.25 |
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
| Silencio de la vida: explorar solo cuando nada enseña | Prueba formal en siete mundos. Con la cuenta de sustento gana en MountainCar y Acrobot y no daña ninguno; sin ella daña W4 | Default desde 0.4.0 | 6.35, 6.37 |
| El crítico lee solo la entrada | Diagnóstico en MountainCar, 10 semillas piloto. No está en el cerebro | Candidato, sin medir en otros mundos | 6.34 |
| Suficiencia: dejar de aprender lo que alcanza | Prueba formal, 20 pares: conserva Pong y en CartPole acierta 0.978 contra 0.991 | Default desde 0.5.0, con el descanso solo si hay evidencia | 6.36 |
| Ramas: recordar antes de aprender | Prueba formal, 30 pares: conserva CartPole, 0.80 contra 0.03, y pierde en las visitas de Pong. Calle cerrada, 430 pares: gana en las tres medidas | Candidato, en medición | 6.36 |
| Notar al ver, sin esperar los fallos | Prueba formal, 100 a 400 pares: domina la vida de desafíos 14 420 pasos antes con la mitad del gasto, y en W4 vive 12 % menos | No entra sola; sigue en la forma sobre la 0.4.0 | 6.36 |
| Recuerdos sobre la 0.4.0: ramas que notan por contraste | Prueba formal, once mundos, 100 a 600 pares: domina la vida de desafíos 10 350 pasos antes con la mitad del gasto y conserva CartPole, 0.97 contra 0.02; pierde en Acrobot, −110 contra −96, y poco en W4 | Default desde 0.5.0, con las dos pérdidas corregidas | 6.36, 6.41 |
| Ramas que reconocen por lo que se ve | Prueba formal, 60 pares: gana a las ramas solas en las visitas de los tres desafíos; contra el default daña Pong bajo y atrasa el Pong alto | No reemplaza al default: con mantenimiento, 200 a 800 pares por mundo, daña seis medidas | 6.36 |
| Ramas solo en la acción | Prueba formal, 60 pares: conserva CartPole; con reconocer pierde 0.10 contra las ramas en toda la red | Candidato apagado; falta la transferencia | 6.36 |
| Soltar el hábito cuando pierde más de lo que cobra | Prueba formal sobre la 0.4.0: el espejo en 3 163 pasos contra 35 414; atrapar y la sesión de Pong mejoran, el nivel final de Pong baja 1.8 %, W4 igual en 1 000 vidas | Default desde 0.5.0; falta Breakout | 6.39, 6.41 |
| Marco propio: lo común sale del efecto de los actos | Prueba formal, 120 semillas sin símbolo sobre las dos bases: con ejes transfiere de Pong a atrapar y de atrapar a Pong, y la recién nacida domina antes | Default desde 0.5.0 | 6.39, 6.41 |
| Leer lo que anticipa | Prueba formal: acelera Pong, atrapar, MountainCar y Acrobot, y daña CartPole. La ventaja es del rótulo que da el mundo | No entra | 6.39 |
| Horizonte aprendido y repaso del camino que funcionó | Prueba formal sobre la 0.4.0, nueve mundos; sobre la 0.5.0, W4 con 6 000 pares: no muere más | En medición: escalón 1 de la 0.6.0 | 6.37, 6.43 |
| Azar que baja cuando domina | Prueba formal: sostiene CartPole y MountainCar; con las demás piezas muere más en W4 | No entra en esta forma | 6.43 |
| Premio por mejorar | Prueba formal: acelera; es la pieza que más daña en W4 | No entra en esta forma | 6.42, 6.43 |
| Mapa de lo nuevo, averiguar y turnos | Prueba formal, 200 pares: elige en un juego de tres; acelera las familias y el espejo, y pierde en Acrobot | Candidato apagado | 6.41 |
| Nunca vi nada de esto | Diseño, 40 semillas | Candidato apagado, sin confirmar | 6.41 |
| Capas con la vuelta del error que aprende | Piloto, 3 semillas | Candidato, en medición | Lo que sigue, 19 |
| Herencia entre generaciones | Diseño | Posterior | Lo que sigue |

### Estado del plan

Una etapa empieza solo cuando la anterior cumple su criterio de salida, preinscrito antes de medir
([2.5](02-principios.md#25-plan-de-investigación-por-etapas)). Estado al 2026-12-28:

| Etapa | Estado | Resultado que la cierra o la bloquea |
|---|---|---|
| 0. Referencia reproducible | **Cumplida** | Se reproducen desde cero 128 de 131 comparaciones; las 3 restantes tienen la causa registrada ([10.5](10-reproducibilidad.md#105-reproducción-de-la-referencia-etapa-0)) |
| 1. Neurona | **Cumplida** | Los 33 puntos de la superficie de sensibilidad, de ×0.5 a ×2 por parámetro, cumplen la etapa 2 y la estabilidad ([6.1.4](06a-resultados-6.1-a-6.18.md#614-etapa-1-superficie-de-sensibilidad)) |
| 2. Una capa | **Cumplida** | Una capa en spikes supera al reservorio en 10 de 10 semillas: MNIST +3.86, Fashion +2.32, CIFAR gris local +4.15, paridad de 4 bits +0.20 ([6.1.3](06a-resultados-6.1-a-6.18.md#613-etapa-2-una-capa)) |
| 3. Crédito entre capas | **Cerrada en su forma supervisada** | La retroalimentación directa resolvió el relevo; el colapso de dimensión fue un síntoma; el oráculo y la regla evolutiva no sirvieron. 3 capas quedan 1.94 puntos debajo de 1 capa ([6.1.5](06a-resultados-6.1-a-6.18.md#615-etapa-3-crédito-entre-capas)) |
| 4. Anticipar por necesidad | **Cumplida** | Necesidad 6, prueba de salida con 272 semillas nuevas: el cerebro en tasas con período crítico igual a la crianza y después la compuerta g3 cumple los 4 criterios de 2.5 contra aprender siempre. Vive más que la red sin plasticidad y que el reservorio con la misma compuerta (+5 553 pasos, IC [4 333, 6 774]), con balance no inferior, la misma vida y anticipación (+0.003, IC [−0.009, 0.014]) con 23 % menos de energía de aprender, y actividad estable en 270 de 272 vidas ([6.2.9](06a-resultados-6.1-a-6.18.md#629-necesidad-6-período-crítico-y-salida-de-la-etapa-4)). Antes: necesidad 1 y 2 en spikes, el banco que eligió tasas, 2t y 3 que confirmaron el cerebro, y 4 y 5, que fallaron la anticipación ([6.2](06a-resultados-6.1-a-6.18.md#62-mundo-digital-y-etapa-4)). Con la salida en log-odds, el default desde 6.12, la etapa 4 se sostiene en W4: vive 14 507 pasos más que la red sin plasticidad y 13 595 más que su reservorio ([6.12](06a-resultados-6.1-a-6.18.md#612-error-de-salida-en-el-dominio-log-odds-prueba-formal)), y con ese default la compuerta ahorra un 30 % de energía de aprender contra aprender siempre, con vida no inferior y anticipación −0.016 (IC [−0.026, −0.006]), dentro del margen; el default con la velocidad por modo de 6.14 no tiene ese chequeo ([6.17](06a-resultados-6.1-a-6.18.md#617-la-etapa-4-con-la-salida-en-log-odds-la-compuerta-en-w4)) |
| 5. Memoria y aprendizaje continuo | **En curso** | La proyección ortogonal hebbiana con necesidad gana en los dos MNIST permutados (+26.2 y +11.3 puntos) y queda como candidata de bancos: en W4, el mundo de evaluación, el default ya recuerda las estaciones, y W5, de memoria de largo plazo, no se pudo validar ([6.11](06a-resultados-6.1-a-6.18.md#611-memoria-de-largo-plazo-w5-etapa-5-quinta-prueba), [6.10](06a-resultados-6.1-a-6.18.md#610-un-mundo-en-el-que-la-inteligencia-paga-w4-etapa-5-cuarta-prueba)). El sueño con repaso generativo, sexta prueba, gana en los tres bancos: 75.0 % contra 19.0 % en el dividido por clases, 80.9 % contra 46.9 % en el permutado de A-GEM y 78.5 % contra 70.3 % en el de HLOP; queda como candidato para W4 ([6.13](06a-resultados-6.1-a-6.18.md#613-sueño-con-repaso-generativo-etapa-5-sexta-prueba)). La proyección con la salida en log-odds, séptima prueba, supera a cada pieza sola (86.0 % en el de HLOP, 76.7 % en el de A-GEM) y falla el control de daño en el de A-GEM ([6.16](06a-resultados-6.1-a-6.18.md#616-proyección-con-necesidad-y-salida-en-log-odds-etapa-5-séptima-prueba)). En W4, el mundo de evaluación, el default no olvida al volver una estación: W4 no mide el sueño, y dormir le cuesta vida (−1 982 pasos) y anticipación (−0.039). Sigue como candidato ([6.18](06a-resultados-6.1-a-6.18.md#618-sueño-con-salida-en-log-odds-y-sueño-en-w4-etapa-5-octava-prueba)). Con la regla 8, el sueño por necesidad, novena prueba, gana en los tres bancos (81.2 % contra 36.7 % en el dividido) y no cumple la no inferioridad en W4 (vida −7 093 pasos, anticipación −0.065): sigue como candidato ([6.23](06b-resultados-6.19-a-6.35.md#623-sueño-por-necesidad-etapa-5-novena-prueba)). El sueño de episodios, por necesidad y seguro, décima prueba, gana en los tres bancos (79.8, 83.5 y 87.6 %), cumple la no inferioridad en W4 (vida −454 pasos, IC [−1 124, 215]; anticipación −0.002) y empeora el Pong que evoluciona en el examen (−1.85 niveles, IC [−3.48, −0.22]), pero no en 90 vidas nuevas (−0.12, IC [−0.61, 0.36]): es el default desde 0.3.0 ([6.26](06b-resultados-6.19-a-6.35.md#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)) |
| 6. Regulación y acción | Bloqueada | Espera la etapa 5 |
| 7. Vida autónoma | Bloqueada | Espera la etapa 6. Referencia: el aprendiz mínimo con tabla vive 30 000 de 30 000 pasos |
| 8. Evolución de la arquitectura | Bloqueada | La regla evolutiva de la etapa 3 no se trasladó a spikes ([6.1.5](06a-resultados-6.1-a-6.18.md#615-etapa-3-crédito-entre-capas)) |
| Banco de vida real: Pong | **Medido** | Con el juego, la codificación y la duración de DishBrain, el default hace 1.34 golpes por peloteo en los minutos 6 a 20 (IC [1.23, 1.45]), sobre los 1.14 del cultivo humano, con la misma mejora. Pierde la sesión contra DQN, A2C y PPO con el mismo presupuesto, y les gana la tasa final con dificultad fija (0.965) y el nivel en el mundo que evoluciona (14.0 contra 3.6, 12.5 y 10.5). Contra sus versiones pasadas gana la tasa final y empata el nivel con menos energía ([6.19](06b-resultados-6.19-a-6.35.md#619-pong-banco-de-vida-real)). Maestría: 8 de 10 vidas llegan a 1 000 golpes seguidos sin errar; en el mundo que evoluciona llegan al nivel 23 a 28 de 30 ([6.19.1](06b-resultados-6.19-a-6.35.md#6191-prueba-de-maestría)) |
| Batería de juegos | **Medida** | Breakout de MinAtar, 30 semillas: el default rompe 4.68 ladrillos por episodio a los 200 000 pasos, a la par de DQN y AC(0.8) publicados; con la misma entrada pierde contra DQN en rapidez y contra AC(λ) en el final (16.1), y contra sus versiones pasadas gana solo en energía. MountainCar con premio escaso, 20 semillas: no explora y pierde contra sus versiones pasadas y contra DQN. CartPole, 10 semillas: gana a DQN y AC(λ). La prueba de maestría de Breakout está en curso ([6.21](06b-resultados-6.19-a-6.35.md#621-batería-de-juegos-breakout-mountaincar-y-cartpole), [6.22](06b-resultados-6.19-a-6.35.md#622-breakout-prueba-de-maestría)) |
| Meta transversal: comparación externa | **Ronda 1 medida** | Meta: superar la mejor cifra publicada en bancos públicos de aprendizaje continuo de una pasada. Sin sueño ni la velocidad por modo, la red queda al nivel de SGD sin protección: 46.9 % en MNIST permutado de A-GEM (mejor publicada 93.5 %), 70.3 % en el de HLOP (95.15 %) y 19.0 % en MNIST dividido de MIR (87.6 %). El default de hoy, con el sueño de episodios: 83.5 %, 87.6 % y 79.8 %, por encima de EWC publicado en el primero y debajo de la mejor cifra en los tres ([9.1](09-comparacion-externa.md#91-comparación-externa)) |

### Lo que sigue

Pasos propuestos; cada criterio se preinscribe antes de medir.

1. **Velocidad inicial.** La brecha que dejó Pong
   ([6.19](06b-resultados-6.19-a-6.35.md#619-pong-banco-de-vida-real)): la red aprende mejor que el RL profundo a la larga y se
   readapta mejor en un mundo que cambia, pero en la sesión de 20 minutos pierde con los tres
   (7.04 golpes por peloteo del DQN contra 1.34) y tarda 18 900 pasos hasta el criterio contra
   9 450. Con la regla de muerte de W4, toda vida de la red terminaría a los 441 pasos de mediana,
   antes de aprender. La batería de juegos confirma la brecha
   ([6.21](06b-resultados-6.19-a-6.35.md#621-batería-de-juegos-breakout-mountaincar-y-cartpole)): en Breakout, DQN llega al punto
   de equilibrio de la energía 110 000 pasos antes, y el AC(λ) con la misma entrada aprende en las
   30 vidas, contra 8 del default. Las dos primeras formas de cerrarla, repasar despierto y llevar el
   error de TD a las ocultas, no entraron
   ([6.25](06b-resultados-6.19-a-6.35.md#625-velocidad-de-aprendizaje-repaso-despierto-y-tercer-factor-en-las-ocultas)).
   Formas siguientes, sin medir: la velocidad por modo en el actor y el crítico, para sacar más de cada
   experiencia sin repetirla; y que la red anticipe también su propio cambio de energía, para que las
   ocultas aprendan de las consecuencias.
2. **Exploración dirigida por la necesidad de información.** La primera forma, premiar lo nuevo cuando la energía
   baja, hace que la red explore: en MountainCar con el premio escaso, 13 de 20 vidas llegan a la cima, contra ninguna
   del default. No entró, porque empeora Pong, CartPole y W4 ([6.28](06b-resultados-6.19-a-6.35.md#628-curiosidad-y-memoria-temporal-la-novedad-como-premio-y-la-predicción-larga)).
   Premiar el progreso al aprender no sirve en estos mundos: no hay progreso que medir en lo nuevo. Un segundo crítico sin
   premio, que lleva cuánto queda por conocer, resuelve MountainCar en 10 de 10 vidas piloto y empeora Pong, así que no se
   midió ([6.29](06b-resultados-6.19-a-6.35.md#629-curiosidad-por-progreso-al-aprender-y-el-valor-de-lo-desconocido)). El daño es lo que esas
   señales escriben en el actor. Llevada a unas preferencias aparte, que solo sesgan la elección, la exploración daña menos el
   final de Pong y lo atrasa 11 900 pasos: tampoco pasó la compuerta ([6.33](06b-resultados-6.19-a-6.35.md#633-explorar-en-la-elección-y-no-en-el-aprendizaje)).
   Con una señal que la expresa solo cuando nada de lo que pasa enseña, gana en MountainCar y en Acrobot, que no se usó para diseñarla, y
   daña W4 después del destete: −2 922 pasos, un 10 % ([6.35](06b-resultados-6.19-a-6.35.md#635-el-silencio-de-la-vida-explorar-solo-cuando-nada-de-lo-que-pasa-enseña)).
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
   ([6.18](06a-resultados-6.1-a-6.18.md#618-sueño-con-salida-en-log-odds-y-sueño-en-w4-etapa-5-octava-prueba)) y W5 no se pudo
   validar ([6.11](06a-resultados-6.1-a-6.18.md#611-memoria-de-largo-plazo-w5-etapa-5-quinta-prueba)). **Hecho:** en la vida de desafíos el default pierde CartPole
   entero al aprender Pong ([6.36](06c-resultados-6.36-a-6.43.md#636-una-vida-de-desafíos-olvidar-descansar-y-recordar-antes-de-aprender)).
6. **Lo que dejó la maestría de Pong** ([6.19.1](06b-resultados-6.19-a-6.35.md#6191-prueba-de-maestría)). La primera forma de
   frenar el actor-crítico que ya sabe y de cortar la espiral de deuda no entró
   ([6.24](06b-resultados-6.19-a-6.35.md#624-regulación-compuerta-de-la-acción-y-temperatura-por-la-tendencia)).
   El actor de dos vías, en su forma de variables lentas en cada sinapsis, tampoco pasó
   ([6.27](06b-resultados-6.19-a-6.35.md#627-consolidación-en-la-sinapsis-variables-lentas-en-el-actor-el-crítico-y-toda-la-red)):
   filtra el ruido de una política madura y atrasa a la red cuando el mundo cambia. Sujetar el vínculo entre
   las dos vías a la necesidad tampoco alcanzó ([6.31](06b-resultados-6.19-a-6.35.md#631-actor-de-dos-vías-con-el-vínculo-sujeto-a-la-necesidad-diagnóstico-previo)):
   la red puede sostenerse y no haber terminado de aprender. Elegir
   entre la red y su promedio tampoco se puede a tiempo
   ([6.32](06b-resultados-6.19-a-6.35.md#632-elegir-entre-la-red-que-aprende-y-su-promedio-diagnóstico-previo-y-cierre-de-la-línea)). La línea
   del filtro del actor queda cerrada: con el mundo quieto el promedio juega mejor, y la red no tiene cómo saber que lo está. El modo de bajo
   consumo ([6.30](06b-resultados-6.19-a-6.35.md#630-modo-de-bajo-consumo-la-deuda-baja-la-actividad-de-las-ocultas)) ahorra energía y no
   rinde más: la deuda no es lo que limita a la red. Forma siguiente para el gasto, sin medir: que el hambre no abra la
   plasticidad de la corteza cuando la anticipación ya es buena. Predecir el futuro descontado no alcanzó ([6.28](06b-resultados-6.19-a-6.35.md#628-curiosidad-y-memoria-temporal-la-novedad-como-premio-y-la-predicción-larga));
   la forma siguiente, sin medir, es un modelo directo encadenado, con el acto como entrada. Queda además anticipar con más de un cuadro, la capacidad que falta para pasar del nivel
   26 cuando la información alcanza.
7. **Etapa 5, siguiente pieza.** La proyección ortogonal hebbiana cerró su ciclo de pruebas en el
   mundo y queda como candidata de bancos ([6.11](06a-resultados-6.1-a-6.18.md#611-memoria-de-largo-plazo-w5-etapa-5-quinta-prueba)). W4 sigue como mundo de evaluación
   ([6.10](06a-resultados-6.1-a-6.18.md#610-un-mundo-en-el-que-la-inteligencia-paga-w4-etapa-5-cuarta-prueba)). El sueño con repaso generativo gana en los tres bancos
   ([6.13](06a-resultados-6.1-a-6.18.md#613-sueño-con-repaso-generativo-etapa-5-sexta-prueba)). En W4 el default no olvida y el sueño solo cuesta ([6.18](06a-resultados-6.1-a-6.18.md#618-sueño-con-salida-en-log-odds-y-sueño-en-w4-etapa-5-octava-prueba)): queda como
   candidato hasta un mundo validado donde el default olvide, el requisito que comparten la proyección
   y el sueño. Marcado
   y captura sigue como candidata a retomar, calibrada con la secuencia completa (código en bff7a9f).
   La proyección con la salida en log-odds (séptima prueba) supera a cada pieza sola y falla el
   control de daño en el permutado de A-GEM
   ([6.16](06a-resultados-6.1-a-6.18.md#616-proyección-con-necesidad-y-salida-en-log-odds-etapa-5-séptima-prueba)). Siguiente
   hipótesis para los bancos: el proyector suave de tipo OWM, sin capturas, con la tasa de la salida en
   log-odds.
8. **Contra el olvido, sin repaso.** El hipocampo de episodios resolvió las memorias falsas de
   [6.23](06b-resultados-6.19-a-6.35.md#623-sueño-por-necesidad-etapa-5-novena-prueba) y no daña W4 ni, con 90 vidas nuevas, el Pong que evoluciona: es el default desde 0.3.0
   ([6.26](06b-resultados-6.19-a-6.35.md#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)). Consolidar en cada sinapsis con
   variables lentas no pasó la calibración
   ([6.27](06b-resultados-6.19-a-6.35.md#627-consolidación-en-la-sinapsis-variables-lentas-en-el-actor-el-crítico-y-toda-la-red)): baja el
   olvido en `pmnist_agem` y frena todo lo demás. Las formas siguientes del punto 6 no
   pasaron su diagnóstico, y no hay otra propuesta con variables lentas. Como los tres bancos cuentan como un solo mundo, una pieza que solo repare el olvido necesita
   además el mundo del punto 5.
9. **Profundidad sin etiquetas.** La etapa 3 dejó abierta la pregunta de si la profundidad paga.
   En el mundo: dos capas ocultas contra una con el mismo número de neuronas.
10. **Distancia con el techo.** Con la salida en log-odds
   ([6.12](06a-resultados-6.1-a-6.18.md#612-error-de-salida-en-el-dominio-log-odds-prueba-formal)), el cerebro vuelve al 90 % de
   su acierto previo tras un cambio de reglas de W2 en una mediana de 881 pasos, contra 2 503 antes
   y 321 de la tabla, y anticipa 0.86 contra 0.98 de la tabla. Lo que queda de la distancia: capacidad
   y velocidad. Pasos propuestos en la exploración de
   [8.5](08-trabajo-en-curso.md#85-líneas-exploratorias-cambios-de-dominio): la velocidad por modo, ya en el default
   ([6.14](06a-resultados-6.1-a-6.18.md#614-velocidad-propia-por-modo-local-prueba-formal)), y la capa rala fija, que en W4
   anticipa +0.014 y vive 3 624 pasos menos por su energía
   ([6.20](06b-resultados-6.19-a-6.35.md#620-capa-rala-fija-en-el-cerebro-prueba-formal)). Siguiente hipótesis para la capa: el mismo
   código con el mismo presupuesto de spikes que el default, en lugar de la primera oculta y no
   además de ella.
   El costo de la salida en log-odds, más olvido en los bancos, queda sin medir en el mundo.
11. **Olvido y velocidad, medidos contra el estado del arte.** En la comparación externa
   ([9.1](09-comparacion-externa.md#91-comparación-externa)), la red queda al nivel de SGD sin protección en tres bancos
   públicos de una pasada, 20 a 40 puntos debajo de EWC y SI y 25 debajo de HLOP. La brecha
   mayor es el olvido. La consolidación local de tipo SI ([6.7](06a-resultados-6.1-a-6.18.md#67-consolidación-por-marcado-y-captura-etapa-5-primera-prueba)) cerró 18.5 puntos en el
   permutado de A-GEM y ninguno en el de HLOP. La proyección ortogonal hebbiana ([6.8](06a-resultados-6.1-a-6.18.md#68-proyección-ortogonal-hebbiana-etapa-5-segunda-prueba)) cerró 27.3 y
   11.7: en el de HLOP, lo que queda hasta HLOP (13.2 puntos) es casi todo aprender en una pasada. El sueño con repaso
   generativo ([6.13](06a-resultados-6.1-a-6.18.md#613-sueño-con-repaso-generativo-etapa-5-sexta-prueba)) deja el olvido casi en cero en el permutado de A-GEM (BWT −0.8
   puntos). Lo que queda es la velocidad en una pasada: justo después de cada tarea, 81.6 % contra
   96.3 % de SGD. Al 2026-12-27, con el sueño de episodios en el default, los tres bancos dan 83.5 % en el permutado de A-GEM,
   87.6 % en el de HLOP y 79.8 % en el dividido ([6.26](06b-resultados-6.19-a-6.35.md#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)): 10, 7.5 y 8 puntos debajo de la mejor cifra publicada de cada uno.
12. **Deudas abiertas del default con la velocidad por modo** (revisión externa del 2026-12-22):
   - la caída en MountainCar viene de los dos cambios, cada uno alcanza, y la bimodalidad de Breakout, de ninguno
     ([6.34](06b-resultados-6.19-a-6.35.md#634-velocidad-por-modo-y-tasa-por-separado-qué-quitó-cada-cambio)). Quedan sin medir la lentitud de CartPole y, en los
     otros mundos, el crítico que lee solo la entrada;
   - repetir el criterio 3 de la etapa 4 en W4 con la velocidad por modo;
   - revisar por qué en Breakout el seguidor sin aprendizaje, con 8.34, supera al interceptor, con
     7.13, y verificar que DQN y AC(λ) no colapsen en CartPole, donde quedan debajo del default;
   - en la memoria del sueño, comparar bytes reales con el mismo tipo de dato;
   - si se retoma la capa rala en lugar de la primera oculta: centrada y con conectividad rala real,
     de 4 a 7 entradas por neurona como en Litwin-Kumar y otros 2017;
   - si se implementa el proyector suave tipo OWM: con una actualización incremental local, por
     ejemplo Sherman-Morrison, y no con una inversión exacta, que viola el filtro de
     [2.2](02-principios.md#22-filtro-de-diseño).
13. **Saturación de las ocultas** (revisión externa del 2026-12-22). La segunda oculta tiene la mayor
   fracción de unidades saturadas, casi todas congeladas ([8.1](08-trabajo-en-curso.md#81-trabajo-en-curso)). Con vidas más largas y
   mundos más complejos puede volverse un techo de capacidad. Hay que medirla en las vidas largas de
   la maestría y en el examen, y atacarla si crece.
14. **Control de capacidad.** Toda pieza nueva se compara también contra el default con más unidades,
   con el mismo gasto de energía o de parámetros. Así queda probado que aporta algo que no se obtiene
   solo agrandando la red.
   Medido en 6.30: con 25 unidades por oculta en lugar de 32, Breakout y CartPole empatan con 20 a 24 % menos de spikes,
   y el Pong que evoluciona pierde 0.95 niveles. El default es más grande de lo que piden dos mundos y no de lo que
   pide el tercero.
15. **Cota del circuito lateral: hecha.** La regla de Sanger de la velocidad por modo podía divergir si las ocultas se
   saturaban de golpe ([6.25](06b-resultados-6.19-a-6.35.md#625-velocidad-de-aprendizaje-repaso-despierto-y-tercer-factor-en-las-ocultas)). La norma de cada
   fila lateral está acotada en 1.5, y el default es idéntico bit a bit donde no divergía
   ([6.27](06b-resultados-6.19-a-6.35.md#627-consolidación-en-la-sinapsis-variables-lentas-en-el-actor-el-crítico-y-toda-la-red)).

16. **Versión nueva de la red.** El default más las piezas que ayudan, comparada entera con el default en todos los mundos y bancos,
   con semillas nuevas (regla 9 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas)). El sueño de episodios ya es el default. La versión siguiente le suma el
   silencio de la vida con la cuenta de sustento, ya medido, el crítico que lee solo la entrada y, si su piloto promete, la retroalimentación que aprende, y se compara contra el default
   que duerme. Está armada en la rama `agent/bateria`. La cola completa está en [8.6](08-trabajo-en-curso.md#86-revisión-de-lo-descartado).
   Del sueño queda por resolver un tope para la memoria, que hoy crece con los contextos, y el costo de sondearse donde no hay olvido
   ([6.26](06b-resultados-6.19-a-6.35.md#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)). La pieza está escrita, apagada y con tests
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
   ([6.1.5](06a-resultados-6.1-a-6.18.md#615-etapa-3-crédito-entre-capas)), pero con 5.6 veces más sinapsis: ese dato mezcla profundidad con capacidad. La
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
   - **Medido en [6.39](06c-resultados-6.36-a-6.43.md#639-usar-lo-aprendido-en-otro-problema-de-dónde-sale-lo-común).** Con otra apariencia, la red usa lo que sabe solo si el mundo da el mismo símbolo en los dos problemas.
     El marco propio, cuando separa el cuerpo del mundo, transfiere sin símbolo en los dos sentidos. El problema que se ve igual y pide lo contrario se resuelve soltando el hábito. Falta el que combina dos.
   - **Tensión de diseño.** Las ramas separadas evitan el olvido porque aíslan, y lo aislado no se aprovecha en otro lado. Hipótesis: lo
     común a varios problemas vive en las capas compartidas y lo propio de cada uno en las ramas. Depende de los puntos 19 y 20.
   - **Prueba, por distancia creciente.** El mismo problema con otra apariencia (Pong y después atrapar: ir adonde va a caer la pelota);
     un problema que comparte una parte; uno que combina dos (punto 21); y uno sin relación, donde debe notar que no le alcanza.
     Controles: red recién nacida, y red con la misma experiencia en un desafío sin relación. Medidas: acierto en los
     primeros intentos, pasos hasta dominarlo, si juzgó bien que le alcanzaba, y cuánto cambió para lograrlo.
   - **Riesgo:** usar una herramienta equivocada porque el problema se parece por fuera. Se mide con dos que se ven igual y piden lo contrario.
24. **Qué premia al actor cuando no le falta nada** (metadato: 2026-12-27; revisión externa). Hoy la recompensa es la reducción del impulso de energía: con
   la reserva llena, acertar no premia ([6.30](06b-resultados-6.19-a-6.35.md#630-modo-de-bajo-consumo-la-deuda-baja-la-actividad-de-las-ocultas)). La regla 10 pide las dos cosas, no tener hambre de aprender y
   llegar al máximo, y con ese premio una red satisfecha no tiene con qué mejorar. Hay que medir si alcanza con el resultado del propio
   desafío, acertar o fallar, como premio aparte de la energía.
   Medido en [6.38](06c-resultados-6.36-a-6.43.md#638-qué-es-necesario-auditoría-del-default): una red que gasta 63 % menos tiene la reserva llena la mitad del tiempo, acertar la premia cinco veces menos y tarda 19 130 pasos más
   en dominar la secuencia. Es lo que impide sacar lo que sobra.
   Primera respuesta en [6.42](06c-resultados-6.36-a-6.43.md#642-el-resultado-del-propio-desafío-como-premio): premiar acertar más de lo que venía acertando domina antes. Se decide en la red conjunta.
25. **Sacar lo que sobra** (metadato: 2026-12-27; rama `agent/necesaria`). La regla 11 aplicada al default: 15 de sus 27 funciones y partes nunca se probaron
   sacándolas. Las tandas 1 a 3 están medidas; las cuatro que sobran solas, sacadas juntas, atrasan el aprendizaje ([6.38](06c-resultados-6.36-a-6.43.md#638-qué-es-necesario-auditoría-del-default)).
26. **Guardado y a mano son dos cosas distintas** (metadato: 2026-12-27). Lo que se usa seguido está más presente; lo que se aprendió hace mucho
   queda, menos accesible, y vuelve con poco refuerzo.
   - **Antecedentes.** La teoría del desuso separa cuánto está guardado algo de cuán fácil es encontrarlo
     ([Bjork y Bjork](https://bjorklab.psych.ucla.edu/research/)). La facilidad para recordar sigue a la frecuencia y a lo reciente, igual que la
     probabilidad de volver a necesitar algo en el ambiente ([Anderson y Schooler 1991](https://doi.org/10.1111/j.1467-9280.1991.tb00174.x)).
     En la corteza visual del ratón, las espinas que deja una experiencia persisten, y repetirla cambia las respuestas más rápido sin agregar
     otras ([Hofer et al. 2009](https://pmc.ncbi.nlm.nih.gov/articles/PMC6485433)). Hay engramas silenciosos: la memoria está y las claves naturales no la encuentran
     ([Roy et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5699085/)).
   - **En la red.** La vigente no tiene ese ahorro: volver a dominar CartPole le cuesta 11 493 pasos contra 8 426 la primera vez. Con ramas, 2 290 contra 8 448
     ([6.36](06c-resultados-6.36-a-6.43.md#636-una-vida-de-desafíos-olvidar-descansar-y-recordar-antes-de-aprender)).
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
(regla 10 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas)), junto con la versión que reúne las piezas que ayudan
(regla 9); después el mundo con varias redes (punto 17) y la herencia entre generaciones (punto 3).

Todo lo que figura abajo está medido con los scripts de `experiments/`, y los archivos de cada
corrida están en `results/`. El documento separa lo **medido** de lo que sigue siendo
**hipótesis**, y la sección [Registro de resultados negativos](07-resultados-negativos.md#7-registro-de-resultados-negativos)
tiene el mismo peso que los resultados positivos.

**Contenido**

1. [Resumen](#1-resumen)
2. [Objetivo, hipótesis, principios y plan por etapas](02-principios.md#2-objetivo-hipótesis-y-principios)
3. [Fundamentos biológicos](03-fundamentos-biologicos.md#3-fundamentos-biológicos)
4. [Arquitectura: vigente, objetivo, núcleo en spikes y línea de base](04-arquitectura.md#4-arquitectura)
5. [Métodos](05-metodos.md#5-métodos)
6. [Resultados por componente](06a-resultados-6.1-a-6.18.md#6-resultados-por-componente)
7. [Registro de resultados negativos](07-resultados-negativos.md#7-registro-de-resultados-negativos)
8. [Trabajo en curso y limitaciones](08-trabajo-en-curso.md#8-trabajo-en-curso-y-limitaciones)
9. [Comparación con referencias publicadas](09-comparacion-externa.md#9-comparación-con-referencias-publicadas)
10. [Reproducibilidad y uso](10-reproducibilidad.md#10-reproducibilidad-y-uso)
11. [Referencias](11-referencias.md#11-referencias)

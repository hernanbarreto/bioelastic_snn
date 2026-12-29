# BioElastic: aprendizaje online continuo con reglas locales y plasticidad sujeta a la necesidad

**Versión vigente: 0.6.0** · 2026-12-28 · código en `main`

## Resumen

BioElastic es una red neuronal bioinspirada que aprende mientras actúa, muestra por muestra, durante toda su vida, con reglas de plasticidad locales y sin retropropagación global. No distingue entre entrenamiento y uso. La plasticidad se abre cuando lo que la red sabe no alcanza y se cierra cuando alcanza; lo aprendido queda guardado en ramas que lo nuevo no modifica.

En una vida con cinco desafíos sucesivos, sin aviso de cambio, conserva 0.985 ± 0.007 de acierto en el primer juego después de aprender otros. En tres juegos emparentados que se presentan en entradas distintas, domina los tres en las 100 vidas medidas, también cuando ninguna señal externa los vincula. En los entornos clásicos de control, el 88 % [80, 93] de las vidas termina MountainCar sin ningún fallo y el 95 % [89, 98] Acrobot. En un mundo con reglas que cambian y energía limitada, sobrevive el 97.3 % de 6 000 vidas.

La red es chica, dos capas ocultas de 32 unidades. CartPole se aprende pero no se sostiene sin fallos (9 % [5, 16]). Cuando dos tareas se ven iguales y piden lo contrario, olvida la primera: 0.091 ± 0.035 de acierto final. No se midió con imágenes naturales, voz ni lenguaje.

## 1. Problema

Las redes entrenadas por retropropagación olvidan lo anterior al aprender tareas en secuencia, y aprenden en una fase separada del uso. El objetivo es una red que:

1. aprenda online, de su propia experiencia y con información local a cada sinapsis;
2. conserve lo aprendido sin avisos de cambio de tarea;
3. use lo que sabe en problemas que no vio;
4. aprenda solo cuando lo necesita.

**Hipótesis central.** El riesgo para un agente no es dejar de aprender, sino que lo que sabe deje de alcanzar. La plasticidad debe depender de esa insuficiencia, y no estar siempre activa.

## 2. Modelo

```mermaid
flowchart LR
    M["Mundo digital"] -- "líneas sensoriales" --> H1["Oculta 1<br/>32 unidades"]
    H1 --> H2["Oculta 2<br/>32 unidades"] --> S["Salida<br/>anticipa el próximo símbolo"]
    S -. "error t − e" .-> H2
    H2 -. "retroalimentación que aprende" .-> H1
    H1 --> A["Actor y crítico<br/>TD(λ)"]
    H2 --> A
    F["Marco propio<br/>posición según el efecto de los actos"] --> A
    M --> F
    A -- "acto" --> M
    G["Compuerta de necesidad<br/>energía e información"] -. "habilita la plasticidad" .-> S
    U["Suficiencia<br/>¿alcanza lo que sabe?"] -. "guardar, probar o aprender" .-> R["Ramas<br/>recuerdos guardados"]
    M -- "energía ganada o perdida" --> U
    R -. "rama abierta" .-> A
```

**Neurona.** Piramidal de dos compartimentos en valor esperado [1, 2]. El compartimento basal integra la capa inferior y da la tasa de eventos *e*; el apical recibe la señal de enseñanza.

**Plasticidad.** Para una sinapsis de la unidad *i* de la capa inferior a la *j* de la superior, Δw<sub>ji</sub> = η d<sub>j</sub> x̃<sub>i</sub>, con η = 0.1 en todos los mundos.

- *Salida:* d = t − e, donde *t* es el símbolo que llegó.
- *Ocultas:* d = (p − p<sub>b</sub>) e / a, con ráfaga esperada p = clip(p<sub>b</sub> + a h u, 0, 1), ganancia apical h ∝ 1 − e, y *u* la señal que baja de la capa superior; p<sub>b</sub> = 0.5 y a = 0.125.
- *Retroalimentación:* las matrices de subida y de bajada nacen al azar e independientes. En cada evento la que baja suma el mismo producto que la que sube, η d<sub>j</sub> x̃<sub>i</sub>, con señales presentes en las dos neuronas (regla de Kolen y Pollack [3], sin decaimiento). No se copia ni se lee ningún peso: la diferencia inicial se conserva y pesa menos a medida que aprenden.
- *x̃* es la actividad presináptica con sus modos más fuertes frenados por un circuito lateral que aprende con la regla de Sanger [4].

**Compuerta.** La plasticidad está abierta durante un período crítico de 4 000 pasos [5]. Después ocurre con probabilidad N = max(N<sub>E</sub>, N<sub>I</sub>): el hambre presente o prevista, y el error de anticipación.

**Suficiencia y ramas.** La red cuenta fallos a partir de lo que gana y pierde de energía. Si lo que sabe alcanza, guarda la rama abierta y deja de cambiarla. Si deja de alcanzar, prueba primero las ramas guardadas; si ninguna sirve, aprende en una copia. Mientras practicar mejore su resultado, sigue practicando.

**Soltar.** Un hábito que pierde más de lo que cobra se debilita, lo que permite aprender la conducta contraria.

**Marco propio.** La red ordena las líneas sensoriales según cómo cambian con sus actos, y ubica lo que percibe en esas coordenadas. Lo aprendido vale así en un juego dibujado en otras líneas. Al abrir otra rama, vuelve a separar lo que ese juego muestra. El cuerpo informa qué actos se oponen.

**Horizonte.** El descuento del crítico sale de la experiencia: la red mira tan lejos como lo que suele pasar entre dos consecuencias, un cobro o un golpe fuera de lo común. Nunca menos que 0.97 por paso.

**Repaso inverso.** Al lograr algo que no esperaba, recorre hacia atrás el camino que la llevó ahí, como las células de lugar al llegar a la comida [6]. Lo refuerza más cuanto más raro fue el logro y cuanto más exploraba.

**Repaso.** Guarda episodios reales y los repasa durante la vigilia si detecta que olvidó algo.

**Exploración.** Un crítico aparte, sin premio, estima el valor de lo desconocido. Solo actúa cuando nada de lo que ocurre enseña y lo cobrado no alcanza para vivir.

**Energía.** El mundo cobra cada spike esperado y cada sinapsis modificada. Es un modelo de costo, no consumo eléctrico.

## 3. Métodos

**Mundos.**

| Mundo | Qué mide |
|---|---|
| W4, supervivencia | Anticipar símbolos con reglas que cambian por estaciones. Un error cuesta energía; sin energía, muere. Horizonte: 30 000 pasos |
| Secuencia | CartPole, Pong fácil, Pong difícil, CartPole y Pong fácil, en una sola vida y sin aviso de cambio |
| Familias | Atrapar, CartPole y Pong en líneas sensoriales distintas; con un símbolo común o sin él |
| Espejo | Un juego que se ve igual y pide lo contrario |
| Pong, dificultad creciente | La pelota acelera y la paleta se achica en la misma vida, niveles 0 a 30 |
| Pong con cruce | Con la pelota muy por encima de la paleta, subir y bajar quedan cambiados; el resto del juego sigue igual |
| Entornos de control | CartPole, Acrobot y MountainCar, con la dinámica y el retorno de Gym. MountainCar lento multiplica por cuatro la duración del problema |
| Atrapar | Interceptar un objeto que cae |
| Esquivar | La misma escena; acierta si termina a dos columnas o más de lo que cae |
| Buscar | Llegar a un blanco que se mueve solo en una grilla de 5 × 5, en 9 pasos |
| Breakout | El de MinAtar, sin cambios |

**Diseño.** Los criterios de éxito se escriben y se publican antes de medir. Las semillas de medición son nuevas y no se usan para diseñar. Una vida es una corrida completa con una semilla, sin reiniciar la red ni separar entrenamiento de evaluación: salvo donde se indica, los valores incluyen los fallos de la propia exploración.

**Medidas.**

- *Criterio de dominio:* la primera racha de intentos sin fallos: 10 en CartPole, Acrobot y MountainCar, 40 en Atrapar y Esquivar, y 60 en Pong. En Buscar, 80 aciertos en 100 intentos.
- *Pasos hasta el dominio:* el paso de la vida en que se completa esa racha. Se informa la mediana y los percentiles 10 y 90; a la vida que no llega se le asigna el largo total.
- *Estabilidad:* porcentaje de vidas que alcanzan el dominio y no fallan ningún intento en el último quinto.
- *Retorno:* el del entorno, medio de los últimos 100 intentos.

**Estadística.** Medias con intervalo de confianza del 95 %; proporciones con el intervalo de Wilson del 95 %. *n* es el número de vidas independientes.

## 4. Resultados

Todos los valores son de la versión 0.6.0.

### 4.1 Entornos públicos de control

| Entorno | n | Alcanzan el dominio | Pasos hasta el dominio, mediana [p10, p90] | Retorno final | Estabilidad |
|---|---|---|---|---|---|
| CartPole, máximo 500 | 100 | 82 % [73, 88] | 31 620 [21 290, 50 000] | 460.1 ± 1.9 | 9 % [5, 16] |
| Acrobot | 100 | 100 % [96, 100] | 4 900 [3 290, 7 030] | −106.6 ± 4.4 | 95 % [89, 98] |
| MountainCar | 100 | 99 % [95, 100] | 9 640 [5 840, 23 060] | −134.7 ± 2.4 | 88 % [80, 93] |
| MountainCar lento | 40 | 100 % [91, 100] | 32 780 [19 700, 47 010] | −544 ± 16 | 90 % [77, 96] |

- **Largo de la vida:** 50 000 pasos en CartPole, 200 000 en Acrobot, 100 000 en MountainCar y 400 000 en el lento.
- **CartPole.** Una copia congelada que elige siempre el acto preferido completa los 500 pasos en todos los intentos de las 100 vidas. Los fallos provienen del azar con que la red elige mientras vive.
- **Acrobot.** El retorno mediano es −98.4. En 12 de 100 vidas la solución final tarda más de 130 pasos. De las 5 vidas que no son estables, 4 están entre esas 12.

- **Breakout de MinAtar** (30 vidas de 200 000 pasos). Rompe 8.6 [7.4, 9.9] ladrillos por episodio al final de la vida, de los 30 del muro; con actos al azar, 0.38. Como escala, un programa que recibe la misma información y simula los rebotes rompe 140 [120, 163] por pelota perdida. Las 30 vidas pasan el umbral fijado antes, 3 por episodio, en 71 180 pasos de mediana.

### 4.2 Interceptación y dificultad creciente

| Mundo | n | Medida | Valor |
|---|---|---|---|
| Atrapar | 100 | alcanzan el dominio | 100 % [96, 100] |
| Atrapar | 100 | pasos hasta el dominio, mediana [p10, p90] | 3 010 [2 000, 4 160] |
| Atrapar | 100 | acierto en el último quinto de la vida | 0.982 ± 0.001 |
| Atrapar | 100 | estabilidad | 0 % [0, 4] |
| Esquivar | 100 | alcanzan el dominio | 100 % [96, 100] |
| Esquivar | 100 | pasos hasta el dominio, mediana [p10, p90] | 7 540 [3 220, 16 390] |
| Esquivar | 100 | acierto en el último quinto; al azar, 0.478 | 0.927 ± 0.002 |
| Buscar | 100 | alcanzan el dominio | 100 % [96, 100] |
| Buscar | 100 | pasos hasta el dominio, mediana [p10, p90] | 13 850 [8 490, 20 800] |
| Buscar | 100 | acierto en el último quinto; al azar, 0.040; control programado, 1.000 | 0.778 ± 0.021 |
| Esquivar y Buscar | 100 | estabilidad, en cada uno | 0 % [0, 4] |
| Pong, dificultad fija | 200 | alcanzan el dominio | 100 % [98, 100] |
| Pong, dificultad fija | 200 | pasos hasta el dominio, mediana [p10, p90] | 12 530 [9 440, 16 640] |
| Pong, dificultad fija | 200 | acierto en el último quinto | 0.9985 ± 0.0007 |
| Pong, dificultad fija | 200 | estabilidad | 90 % [84, 93] |
| Pong, primeros 20 minutos de juego | 100 | acierto entre los minutos 5 y 20 | 0.855 [0.840, 0.870] |
| Pong, primeros 20 minutos de juego | 100 | golpes por pelota perdida, media | 9.6 [7.5, 12.2] |
| Pong, primeros 20 minutos de juego | 100 | golpes por pelota perdida, mediana [p10, p90] | 6.2 [3.6, 16.0] |
| Pong, dificultad creciente | 200 | nivel alcanzado, de 30 | 16.1 ± 0.2 |
| Pong ya dominado, 200 000 pasos sin cambios | 40 | acierto | 0.9990 ± 0.0006 |
| CartPole ya dominado, 100 000 pasos sin cambios, 200 pasos por intento | 40 | acierto | 0.993 ± 0.002 |
| CartPole ya dominado, 100 000 pasos sin cambios, 200 pasos por intento | 40 | vidas sin ningún fallo | 23 de 40 |
| Pong con un cruce que cambia la regla | 100 | dominan la regla nueva | 100 % [96, 100] |
| Pong con un cruce que cambia la regla | 100 | pasos en dominarla, mediana [p10, p90] | 5 500 [5 010, 6 490] |
| Pong con un cruce que cambia la regla | 100 | acierto en los primeros 40 intentos con la regla nueva | 0.986 ± 0.007 |
| Pong con un cruce que cambia la regla | 100 | acierto en los primeros 40 intentos al volver a la regla original | 0.999 ± 0.001 |

- **Pong con cruce.** El cambio es local y casi no estorba al llegar (0.986), así que el acierto al volver no prueba por sí solo que la red separe reglas opuestas. Esa prueba es el espejo (4.4).
- **Dominio y estabilidad.** Parte de los fallos posteriores al dominio viene del azar con que la red elige, y parte de lo que no aprendió. Una copia congelada que elige siempre el acto preferido, al final de la vida, no falla ningún intento en 100 de 100 vidas de CartPole, 199 de 200 de Pong, 91 de 100 de Atrapar y 53 de 100 de Buscar. En Buscar esa copia acierta 0.848 [0.794, 0.897].

### 4.3 Retención y aprendizaje de tareas sucesivas

| Mundo | n | Medida | Valor |
|---|---|---|---|
| Secuencia de cinco desafíos | 200 | dominan los cinco | 99.5 % [97, 100] |
| Secuencia | 200 | pasos en dominar los cinco, mediana [p10, p90] | 43 190 [29 130, 67 280] |
| Secuencia | 100 | acierto en CartPole después de aprender los dos Pong, sin volver a practicarlo | 0.985 ± 0.007 |
| Secuencia | 100 | acierto al final de la vida en CartPole, Pong fácil y Pong difícil | 0.975 ± 0.013 · 0.999 ± 0.001 · 0.858 ± 0.012 |

### 4.4 Uso de lo aprendido en problemas nuevos

Tres juegos presentados en líneas sensoriales distintas dentro de la misma vida.

| Mundo | n | Dominan los tres | Pasos en dominarlos | Acierto final |
|---|---|---|---|---|
| Con un símbolo común | 100 | 100 % [96, 100] | 18 920 ± 660 | 0.957 ± 0.010 |
| Sin símbolo común | 100 | 100 % [96, 100] | 28 990 ± 1 540 | 0.858 ± 0.020 |
| Con uno que pide lo contrario (espejo), sin símbolo | 100 | 100 % [96, 100] | 17 690 ± 860 | 0.603 ± 0.021 |

Acierto al final de la vida en cada juego:

| Mundo | Atrapar | Segundo juego | Pong |
|---|---|---|---|
| Con un símbolo común | 0.894 ± 0.029 | CartPole, 0.986 ± 0.008 | 0.992 ± 0.010 |
| Sin símbolo común | 0.837 ± 0.039 | CartPole, 0.743 ± 0.047 | 0.995 ± 0.004 |
| Con el espejo, sin símbolo | **0.091 ± 0.035** | Espejo de Atrapar, 0.736 ± 0.050 | 0.983 ± 0.018 |

Con el espejo, la red olvida Atrapar casi por completo. En otro ensayo (100 vidas: Atrapar, su espejo y Atrapar otra vez), el acierto en los primeros 40 intentos al volver es 0.236 ± 0.024, frente a 0.219 ± 0.015 la primera vez que lo ve: al regreso no se aprecia lo aprendido. Al final de esas vidas acierta 0.879 ± 0.033 en Atrapar y 0.426 ± 0.065 en el espejo.

### 4.5 Supervivencia

Mundo W4, 6 000 vidas de hasta 30 000 pasos.

| Medida | Valor |
|---|---|
| Sobreviven hasta el final | 97.3 % [96.9, 97.7] |
| Pasos vividos | 29 708 ± 54 |
| Acierto al anticipar | 0.962 |
| Acierto al anticipar con reglas nunca vistas | 0.904 |

| [![MountainCar](results/galeria/vigente_mountaincar.gif)](results/version06/videos/mountaincar_v060_s126350.mp4) | [![Pong](results/galeria/vigente_pong.gif)](results/version06/videos/pong_dificultad_v060_s126585.mp4) | [![CartPole](results/galeria/vigente_cartpole.gif)](results/version06/videos/cartpole_v060_s126285.mp4) |
|---|---|---|
| **MountainCar.** Últimos 4 000 pasos: 31 llegadas, 0 fallos. Terminan sin fallos 88 de 100 vidas. Semilla 126350. | **Pong.** Dificultad fija: 14 devoluciones, 0 fallos. Creciente: 34 y 0 en los niveles 4, 8 y 12; 6 y 5 en el 16, el último que alcanza. Terminan sin fallos, con dificultad fija, 179 de 200 vidas. Semilla 126585. | **CartPole.** Últimos 4 000 pasos: 8 episodios completos, 0 fallos. En el último quinto, esta vida completa el 86 % y la media es 82 %; terminan sin fallos 9 de 100 vidas. Semilla 126285. |
| [![Acrobot](results/galeria/vigente_acrobot.gif)](results/version06/videos/acrobot_v060_s126969.mp4) | [![Retención](results/galeria/vigente_retencion.gif)](results/version06/videos/retencion_v060_s128074.mp4) | [![Atrapar](results/galeria/vigente_atrapar.gif)](results/version06/videos/atrapar_v060_s127047.mp4) |
| **Acrobot.** Últimos 2 000 pasos: 21 aciertos, 0 fallos. Terminan sin fallos 95 de 100 vidas. Semilla 126969. | **Retención.** CartPole, dos niveles de Pong y regreso sin aviso a CartPole: 13 aciertos, 2 fallos. En los 10 primeros intentos del regreso, 0.957 de acierto, 100 vidas. Semilla 128074. | **Atrapar.** Últimos 450 pasos: 50 aciertos, 0 fallos. Acierto en el último quinto 0.982; ninguna de las 100 vidas termina sin fallos. Semilla 127047. |
| [![MountainCar lento](results/galeria/vigente_mountaincar_lento.gif)](results/version06/videos/mountaincar_lento_v060_s126605.mp4) | [![Tres juegos en una vida](results/galeria/vigente_familias.gif)](results/version06/videos/familias_v060_s126828.mp4) | [![Atrapar y su contrario](results/galeria/vigente_espejo.gif)](results/version06/videos/espejo_v060_s128499.mp4) |
| **MountainCar lento.** Cada paso dividido en cuatro. Últimos 16 000 pasos: 31 llegadas, 0 fallos. Terminan sin fallos 36 de 40 vidas. Semilla 126605. | **Tres juegos en una vida**, sin símbolo común. Las 200 vidas alcanzan el dominio en los tres. Al cerrar cada tarea: Atrapar, 14 aciertos y 1 fallo; CartPole, 6 y 5; Pong, 13 y 0. Semilla 126828. | **Atrapar, su contrario y regreso.** Al volver no conserva lo aprendido: 1 acierto y 9 fallos; después lo reaprende. En los primeros 40 intentos del regreso, 0.236 de acierto, 100 vidas. Semilla 128499. |
| [![Pong con reglas cambiadas](results/galeria/vigente_reglas.gif)](results/version06/videos/reglas_v060_s127396.mp4) | [![Supervivencia](results/galeria/vigente_w4.gif)](results/version06/videos/w4_v060_s124270.mp4) | [![Buscar un blanco](results/galeria/vigente_buscar.gif)](results/version06/videos/buscar_v060_s140246.mp4) |
| **Pong con reglas cambiadas y regreso.** 32 aciertos, 0 fallos. Al volver, 0.999 de acierto en los primeros 40 intentos, 100 vidas. Semilla 127396. | **Supervivencia (W4).** Una vida completa: energía y acierto al anticipar; el acierto cae con cada regla nueva y se recupera. Sobrevive el 97.3 % de 6 000 vidas. Semilla 124270. | **Buscar un blanco.** Últimos 450 pasos: 46 aciertos, 4 fallos, mejor que lo habitual: en el último quinto, 0.785 en esta vida y 0.778 de media en 100. Semilla 140246. |
| [![Esquivar](results/galeria/vigente_esquivar.gif)](results/version06/videos/esquivar_v060_s140152.mp4) | [![Breakout de MinAtar](results/galeria/vigente_breakout.gif)](results/version06/videos/breakout_v060_s140307.mp4) |  |
| **Esquivar.** Últimos 450 pasos: 45 aciertos, 5 fallos. Acierto en el último quinto, 0.927 de media en 100 vidas; ninguna termina sin fallos. Semilla 140152. | **Breakout de MinAtar.** Últimos 450 pasos: 39 ladrillos, 3 pelotas perdidas. Al final de la vida, 8.6 ladrillos por episodio de media en 30 vidas. Semilla 140307. |  |

**Figura 1.** Cada imagen enlaza al video completo. Se muestra la vida más cercana a la mediana de la medida de cada juego, con la regla de elección escrita antes de mirar.

## 5. Bancos públicos de aprendizaje continuo

Clasificación de imágenes en una sola pasada. En estos bancos no hay actos: de la red queda el aprendizaje, con el repaso repartido en la vigilia. No se mide la red completa. La tasa es la de siempre, sin calibrar para el banco. Elegir la clase al azar da 0.10.

| Banco | n | Medida | Valor |
|---|---|---|---|
| MNIST dividido por clases, 5 tareas de 1 000 imágenes, dos ocultas de 400 | 20 | acierto final medio en las 5 tareas | 0.870 [0.863, 0.875] |
| MNIST dividido por clases | 20 | acierto en línea | 0.876 ± 0.002 |
| MNIST permutado, 10 tareas de 60 000 imágenes, dos ocultas de 800 | 10 | acierto final medio en las 10 tareas | 0.920 [0.919, 0.921] |
| MNIST permutado, 10 tareas | 10 | acierto final en la primera tarea, después de las otras nueve | 0.886 |
| MNIST permutado, 10 tareas | 10 | acierto en línea | 0.915 [0.914, 0.915] |

MNIST permutado con 17 tareas está en medición.

## 6. Limitaciones

- **Escala.** Dos ocultas de 32 unidades y entradas vectoriales, no píxeles. No hay evidencia sobre imágenes naturales, voz ni lenguaje.
- **Estabilidad.** CartPole, Atrapar, Esquivar y Buscar se aprenden y no se sostienen sin fallos; en Buscar el acierto final queda debajo del criterio de dominio. En Acrobot, 12 de 100 vidas quedan en una solución lenta (4.1).
- **Tareas que se ven iguales y piden lo contrario.** No las conserva: después del espejo, el acierto en la tarea original cae a 0.091 (4.4).
- **Selección de la experiencia.** Ante un problema nuevo parte de lo último que aprendió, sin elegir qué experiencia sirve.
- **Conocimiento del cuerpo.** La interfaz informa qué actos se oponen. La red no lo aprende.
- **Localidad.** Es de la regla, no del error: el error de salida llega a las ocultas por una vía propia. No se calcula un gradiente global.
- **Transferencia.** Los juegos de cada familia son parecidos. Entre dominios distintos no está medida.
- **Multiplicidad.** Los intervalos son por medida, sin corrección global.
- **Sin replicación independiente.**

## 7. Trabajo en curso

- Sostener CartPole: reducir el azar al elegir cuando la red ya no falla, salvo que falte energía.
- Elegir qué experiencia sirve ante un problema nuevo.
- Notar que los propios actos cambiaron de efecto, y aprender qué actos se oponen.
- Escala mayor y entradas de imagen.

## 8. Reproducción

```bash
pip install -e ".[dev]"
python -m pytest -q
BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 \
  python experiments/verificar_conjunta.py 1   # repite vidas publicadas de cada mundo y exige las mismas medidas; núcleo en Rust
```

```python
from bioelastic.mundo import Agente
agente = Agente(semilla=0)    # la red de la versión vigente
```

| Resultado | Criterios | Datos |
|---|---|---|
| 4.1, 4.2 y 4.5 | `experiments/conjunta_criterios.json`, escalón 1 | `results/conjunta/escalon1/`, carpetas `hr` |
| 4.3 | los dos anteriores y `experiments/version06_criterios.json` | `results/conjunta/escalon1/secuencia/`, `results/version06/secuencia/` |
| 4.4 | `experiments/version06_criterios.json` | `results/version06/` |

La red se define en `bioelastic/mundo/cerebro.py`; las ramas, en `ramas.py`; el marco propio, en `marco.py`. El núcleo en Rust está en `nucleo/`.

**Documentación.** El [registro experimental](docs/registro/README.md) reúne el desarrollo del proyecto, las comparaciones, los resultados negativos y las referencias completas.

## Referencias

1. Larkum, M. (2013). A cellular mechanism for cortical associations. *Trends in Neurosciences*. [doi:10.1016/j.tins.2012.11.006](https://doi.org/10.1016/j.tins.2012.11.006)
2. Payeur, A. et al. (2021). Burst-dependent synaptic plasticity can coordinate learning in hierarchical circuits. *Nature Neuroscience*. [doi:10.1038/s41593-021-00857-x](https://doi.org/10.1038/s41593-021-00857-x)
3. Akrout, M. et al. (2019). Deep learning without weight transport. [arXiv:1904.05391](https://arxiv.org/abs/1904.05391)
4. Sanger, T. (1989). Optimal unsupervised learning in a single-layer linear feedforward neural network. *Neural Networks*. [doi:10.1016/0893-6080(89)90044-0](https://doi.org/10.1016/0893-6080%2889%2990044-0)
5. Hensch, T. (2005). Critical period plasticity in local cortical circuits. *Nature Reviews Neuroscience*. [doi:10.1038/nrn1787](https://doi.org/10.1038/nrn1787)
6. Foster, D. y Wilson, M. (2006). Reverse replay of behavioural sequences in hippocampal place cells during the awake state. *Nature*. [doi:10.1038/nature04587](https://doi.org/10.1038/nature04587)

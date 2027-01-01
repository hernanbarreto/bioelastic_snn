# BioElastic: aprendizaje online continuo con reglas locales y plasticidad sujeta a la necesidad

**Versión vigente: 0.7.0** · 2026-12-31 · código en `main`

## Resumen

BioElastic es una red neuronal bioinspirada que aprende mientras actúa, muestra por muestra, durante toda su vida, con reglas de plasticidad locales y sin retropropagación global. No distingue entre entrenamiento y uso. La plasticidad se abre cuando lo que la red sabe no alcanza y se cierra cuando alcanza; lo aprendido queda guardado en ramas que lo nuevo no modifica.

En una vida con cinco desafíos sucesivos, sin aviso de cambio, conserva 0.983 ± 0.005 de acierto en el primer juego después de aprender otros. Ante un juego nuevo parte de la experiencia que le sirve, aunque lo último que vivió la perjudique. Si sus actos pasan a tener otro efecto lo nota: acierta 0.971 ± 0.007 en los primeros 40 intentos después de que se inviertan. En los entornos clásicos de control, 84 % [76, 90] de las vidas termina MountainCar sin ningún fallo y 94.3 % [91, 96] Acrobot. En un mundo con reglas que cambian y energía limitada, sobrevive el 97.5 % [96.8, 98.0] de 3 000 vidas.

La red es chica, dos capas ocultas de 32 unidades. CartPole se aprende pero no se sostiene sin fallos (11.5 % [8, 17]). Cuando dos tareas se ven iguales y piden lo contrario, y en el medio aprende otra, muchas veces vuelve a la primera con los actos de la segunda: acierta 0.595 ± 0.043 al regresar. No se midió con imágenes naturales, voz ni lenguaje.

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
- *Retroalimentación:* las matrices de subida y de bajada nacen al azar e independientes. En cada evento la que baja suma el mismo producto que la que sube, η d<sub>j</sub> x̃<sub>i</sub>, con señales presentes en las dos neuronas (regla de Kolen y Pollack [3], sin decaimiento). No se copia ni se lee ningún peso.
- *x̃* es la actividad presináptica con sus modos más fuertes frenados por un circuito lateral que aprende con la regla de Sanger [4].

**Compuerta.** La plasticidad está abierta durante un período crítico de 4 000 pasos [5]. Después ocurre con probabilidad N = max(N<sub>E</sub>, N<sub>I</sub>): el hambre presente o prevista, y el error de anticipación.

**Suficiencia y ramas.** La red cuenta fallos a partir de lo que gana y pierde de energía. Si lo que sabe alcanza, guarda la rama abierta; después solo el repaso ajusta la copia en uso. Si deja de alcanzar, prueba primero las ramas guardadas; si ninguna sirve, aprende en una copia. Mientras practicar mejore su resultado, sigue practicando.

**Soltar.** Un hábito que pierde más de lo que cobra se debilita, lo que permite aprender la conducta contraria.

**Marco propio.** La red ordena las líneas sensoriales según cómo cambian con sus actos, y ubica lo que percibe en esas coordenadas. Lo aprendido vale así en un juego dibujado en otras líneas. Lo que aprende de un paso se extiende a las líneas vecinas, y frente a lo que todavía no sabe a dónde la llevan sus actos, prueba el que menos hizo. Al abrir otra rama, vuelve a separar lo que ese juego muestra. El cuerpo informa qué actos se oponen.

**Elegir qué experiencia sirve.** Si pasa el doble de lo habitual entre dos consecuencias sin ver ninguna línea conocida, es una situación nueva: abre una copia. Mientras aprende ahí, prueba por turnos lo que saben las otras ramas, leído en el marco, y se queda con la que cobra.

**Notar que los actos cambiaron.** En cada paso compara lo que quiso hacer con lo que vio, como la copia eferente [7]. Si otra asignación de actos explica mucho mejor los últimos efectos, la adopta a prueba, y la deshace si no se confirma.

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
| Actos cambiados | Atrapar, Atrapar con los actos invertidos, rotados o permutados, y Atrapar otra vez. Se ve igual; invertidos es el espejo |
| Elegir | Un juego nuevo, en líneas nuevas, después de vivir uno que ayuda, uno que estorba o los dos |
| Pong, dificultad creciente | La pelota acelera y la paleta se achica en la misma vida, niveles 0 a 30 |
| Pong con cruce | Con la pelota muy por encima de la paleta, subir y bajar quedan cambiados; el resto del juego sigue igual |
| Entornos de control | CartPole, Acrobot y MountainCar, con la dinámica y el retorno de Gym. |
| Atrapar | Interceptar un objeto que cae |
| Esquivar | La misma escena; acierta si termina a dos columnas o más de lo que cae |
| Buscar | Llegar a un blanco que se mueve solo en una grilla de 5 × 5, en 9 pasos |
| Breakout | El de MinAtar, sin cambios |

**Diseño.** Los criterios de éxito se escriben y se publican antes de medir. Las semillas de medición son nuevas y no se usan para diseñar. Una vida es una corrida completa con una semilla, sin reiniciar la red ni separar entrenamiento de evaluación: los valores incluyen los fallos de explorar, salvo donde se indica.

**Medidas.**

- *Criterio de dominio:* la primera racha de intentos sin fallos: 10 en CartPole, Acrobot y MountainCar, 40 en Atrapar y Esquivar, y 60 en Pong. En Buscar, 80 aciertos en 100 intentos.
- *Pasos hasta el dominio:* el paso de la vida en que se completa esa racha. Se informa la mediana y los percentiles 10 y 90; a la vida que no llega se le asigna el largo total.
- *Estabilidad:* porcentaje de vidas que alcanzan el dominio y no fallan ningún intento en el último quinto.
- *Retorno:* el del entorno, medio de los últimos 100 intentos.

**Estadística.** Medias con intervalo de confianza del 95 %; proporciones con el intervalo de Wilson del 95 %. *n* es el número de vidas independientes.

## 4. Resultados

Todos los valores son de la versión 0.7.0.

### 4.1 Entornos públicos de control

| Entorno | n | Alcanzan el dominio | Pasos hasta el dominio, mediana [p10, p90] | Retorno final | Estabilidad |
|---|---|---|---|---|---|
| CartPole, máximo 500 | 200 | 89 % [84, 93] | 30 240 [19 450, 50 000] | 461.4 ± 1.4 | 11.5 % [8, 17] |
| Acrobot | 300 | 100 % [99, 100] | 4 630 [3 340, 6 360] | −107.5 ± 2.9 | 94.3 % [91, 96] |
| MountainCar | 100 | 100 % [96, 100] | 10 910 [5 970, 23 480] | −131.1 ± 2.1 | 84 % [76, 90] |

- **Largo de la vida:** 50 000 pasos en CartPole, 200 000 en Acrobot y 100 000 en MountainCar.
- **Acrobot.** El retorno mediano es −98.4. En 38 de 300 vidas la solución final tarda más de 130 pasos. De las 17 vidas que no son estables, 14 están entre esas 38.
- **Breakout de MinAtar** (30 vidas de 200 000 pasos). Rompe 8.3 [7.3, 9.4] ladrillos por episodio al final de la vida, de los 30 del muro. Pasan el umbral fijado antes, 3 por episodio, 29 de 30 vidas, en 84 610 pasos de mediana. Con actos al azar, 0.38. Como escala, un programa que recibe la misma información y simula los rebotes rompe 140 [120, 163] por pelota perdida.

### 4.2 Interceptación y dificultad creciente

| Mundo | n | Medida | Valor |
|---|---|---|---|
| Atrapar | 300 | alcanzan el dominio | 100 % [99, 100] |
| Atrapar | 300 | pasos hasta el dominio, mediana [p10, p90] | 1 960 [1 490, 2 720] |
| Atrapar | 300 | acierto en el último quinto | 0.990 ± 0.001 |
| Atrapar | 300 | estabilidad | 0 % [0, 1] |
| Esquivar | 100 | alcanzan el dominio | 100 % [96, 100] |
| Esquivar | 100 | pasos hasta el dominio, mediana [p10, p90] | 2 190 [1 160, 3 450] |
| Esquivar | 100 | acierto en el último quinto; al azar, 0.478 | 0.983 [0.982, 0.984] |
| Buscar | 100 | alcanzan el dominio | 100 % [96, 100] |
| Buscar | 100 | pasos hasta el dominio, mediana [p10, p90] | 5 330 [4 390, 6 690] |
| Buscar | 100 | acierto en el último quinto; al azar, 0.040; control programado, 1.000 | 0.927 [0.921, 0.932] |
| Esquivar y Buscar | 100 | estabilidad, en cada uno | 0 % [0, 4] |
| Pong, dificultad fija | 200 | alcanzan el dominio | 100 % [98, 100] |
| Pong, dificultad fija | 200 | pasos hasta el dominio, mediana [p10, p90] | 11 700 [8 160, 16 170] |
| Pong, dificultad fija | 200 | acierto en el último quinto | 0.9985 ± 0.0007 |
| Pong, dificultad fija | 200 | estabilidad | 88.5 % [83, 92] |
| Pong, primeros 20 minutos | 100 | acierto entre los minutos 5 y 20 | 0.914 [0.899, 0.928] |
| Pong, primeros 20 minutos | 100 | golpes por pelota perdida, media | 20.2 [16.7, 24.0] |
| Pong, primeros 20 minutos | 100 | golpes por pelota perdida, mediana [p10, p90] | 15.2 [4.5, 43.1] |
| Pong, dificultad creciente | 200 | nivel alcanzado, de 30 | 16.1 ± 0.2 |
| Pong con cruce | 100 | dominan la regla nueva | 100 % [96, 100] |
| Pong con cruce | 100 | pasos en dominarla, mediana [p10, p90] | 5 430 [5 000, 6 980] |
| Pong con cruce | 100 | acierto en los primeros 40 intentos con la regla nueva | 0.987 ± 0.005 |
| Pong con cruce | 100 | acierto en los primeros 40 intentos al volver a la regla original | 0.997 ± 0.002 |

- **Dominio y estabilidad.** Parte de los fallos posteriores al dominio viene del azar con que la red elige, y parte de lo que no aprendió. Una copia congelada que elige siempre el acto preferido, al final de la vida, no falla ningún intento en 200 de 200 vidas de Pong, 200 de 200 de CartPole y 279 de 300 de Atrapar.

### 4.3 Retención y aprendizaje de tareas sucesivas

| Mundo | n | Medida | Valor |
|---|---|---|---|
| Secuencia de cinco desafíos | 300 | dominan los cinco | 99.7 % [98, 100] |
| Secuencia | 300 | pasos en dominar los cinco, mediana [p10, p90] | 40 990 [30 500, 61 170] |
| Secuencia | 300 | acierto en CartPole después de aprender los dos Pong, sin volver a practicarlo | 0.983 ± 0.005 |
| Secuencia | 300 | acierto al final de la vida en CartPole, Pong fácil y Pong difícil | 0.982 ± 0.005 · 0.999 ± 0.001 · 0.857 ± 0.007 |

### 4.4 Uso de lo aprendido en problemas nuevos

| Mundo | n | Dominan los tres | Pasos en dominarlos | Acierto final |
|---|---|---|---|---|
| Con un símbolo común | 200 | 100 % [98, 100] | 17 190 ± 550 | 0.979 ± 0.006 |
| Sin símbolo común | 200 | 99.5 % [97, 100] | 27 790 ± 1 050 | 0.887 ± 0.013 |
| Con uno que pide lo contrario (espejo), sin símbolo | 200 | 100 % [98, 100] | 11 290 ± 680 | 0.890 ± 0.017 |

Acierto al final de la vida en cada juego:

| Mundo | Atrapar | Segundo juego | Pong |
|---|---|---|---|
| Con un símbolo común | 0.975 ± 0.007 | CartPole, 0.978 ± 0.010 | 0.982 ± 0.010 |
| Sin símbolo común | 0.959 ± 0.012 | CartPole, 0.717 ± 0.038 | 0.986 ± 0.008 |
| Con el espejo, sin símbolo | **0.702 ± 0.050** | Espejo de Atrapar, 0.979 ± 0.011 | 0.990 ± 0.005 |

El acierto final sale de una copia congelada que busca entre sus ramas y no aprende. Solo sigue anotando qué líneas del ojo se encienden juntas, que es percibir y no cambia ningún peso. En la familia del espejo, 123 de 200 vidas terminan con 0.8 o más en los dos juegos opuestos.

**Volver a lo que se ve igual y pide lo contrario.** Después de Atrapar, su espejo y Pong, vuelve Atrapar con la red viva. En los primeros 40 intentos acierta 0.595 ± 0.043, frente a 0.242 ± 0.011 la primera vez. Es casi todo o nada: 79 de 200 vidas vuelven con 0.8 o más.

**Elegir qué experiencia sirve.** Acierto en los primeros 100 intentos de un juego nuevo, en líneas nuevas, según lo que vivió antes. 200 vidas.

| Juego nuevo | Nada: recién nacida | Uno que ayuda | El que ayuda y, último, el que estorba | Solo el que estorba |
|---|---|---|---|---|
| Atrapar | 0.414 ± 0.011 | 0.579 ± 0.023 | 0.550 ± 0.023 | 0.419 ± 0.011 |
| Esquivar | 0.777 ± 0.004 | 0.924 ± 0.004 | 0.831 ± 0.017 | 0.606 ± 0.010 |
| Pong | 0.772 ± 0.010 | 0.907 ± 0.012 | 0.867 ± 0.018 | 0.643 ± 0.015 |

Con las dos supera en los tres juegos a la recién nacida. Si solo vivió la que estorba, en Esquivar y en Pong arranca peor.

**Los actos cambian de efecto.** Atrapar, el mismo juego con los actos cambiados, y Atrapar otra vez, sin aviso y sin que nada se vea distinto.

| Cambio | n | Primeros 40, la primera vez | Primeros 40 al cambiar | Primeros 40 al volver | Pasos en dominar el cambiado |
|---|---|---|---|---|---|
| Izquierda y derecha invertidas | 200 | 0.240 ± 0.010 | 0.971 ± 0.007 | 0.984 ± 0.004 | 520 ± 40 |
| Los tres actos rotados | 150 | 0.245 ± 0.012 | 0.959 ± 0.014 | 0.959 ± 0.017 | 510 ± 70 |
| Dos actos permutados | 200 | 0.243 ± 0.011 | 0.957 ± 0.014 | 0.952 ± 0.017 | 570 ± 90 |

### 4.5 Supervivencia

Mundo W4, 3 000 vidas de hasta 30 000 pasos.

| Medida | Valor |
|---|---|
| Sobreviven hasta el final | 97.5 % [96.8, 98.0] |
| Pasos vividos | 29 750 ± 70 |
| Acierto al anticipar | 0.9623 ± 0.0004 |
| Acierto al anticipar con reglas nunca vistas | 0.904 ± 0.002 |

| [![MountainCar](results/galeria/vigente_mountaincar.gif)](results/version07/videos/mountaincar_v070_s142051.mp4) | [![Pong](results/galeria/vigente_pong.gif)](results/version07/videos/pong_v070_s165015.mp4) | [![CartPole](results/galeria/vigente_cartpole.gif)](results/version07/videos/cartpole_v070_s141594.mp4) |
|---|---|---|
| **MountainCar.** Últimos 4 000 pasos: 31 llegadas, 0 fallos. Terminan sin fallos 84 de 100 vidas. Semilla 142051. | **Pong.** Dificultad fija: 17 devoluciones, 0 fallos. Niveles 4, 8 y 12: 28 y 3. Nivel 16, el último: 10 y 4. Semilla 165015. | **CartPole.** Últimos 4 000 pasos: 7 episodios completos, 1 fallo. Media final, 0.848. Semilla 141594. |
| [![Acrobot](results/galeria/vigente_acrobot.gif)](results/version07/videos/acrobot_v070_s141872.mp4) | [![Retención](results/galeria/vigente_retencion.gif)](results/version07/videos/retencion_v070_s140840.mp4) | [![Atrapar](results/galeria/vigente_atrapar.gif)](results/version07/videos/atrapar_v070_s166230.mp4) |
| **Acrobot.** Últimos 2 000 pasos: 20 aciertos, 0 fallos. Semilla 141872. | **Retención.** CartPole, dos niveles de Pong y regreso sin aviso: 14 aciertos, 1 fallo. Los 10 primeros del regreso, en 300 vidas, 0.963. Semilla 140840. | **Atrapar.** Últimos 450 pasos: 49 aciertos, 1 fallo. Media final, 0.990. Semilla 166230. |
| [![Controles que se invierten](results/galeria/vigente_espejo.gif)](results/version07/videos/espejo_v070_s161004.mp4) | [![Elegir qué sirve](results/galeria/vigente_elegir.gif)](results/version07/videos/elegir_v070_s140188.mp4) | [![Volver después de lo contrario](results/galeria/vigente_vuelta.gif)](results/version07/videos/vuelta_v070_s180107.mp4) |
| **Controles que se invierten.** Atrapar, sin aviso. Al invertirse, 24 aciertos y 1 fallo; al volver, 25 y 0. Semilla 161004. | **Elegir qué sirve.** Vivió Atrapar y después Esquivar, que pide lo contrario. Llega a Atrapar en líneas nuevas: 15 aciertos y 15 fallos; vuelve a fallar y lo domina en 222 intentos. Semilla 140188. | **Volver después de lo contrario.** Atrapar, su contrario, Pong y otra vez Atrapar: 28 aciertos, 12 fallos. Media, 0.595. Semilla 180107. |
| [![Tres juegos en una vida](results/galeria/vigente_familias.gif)](results/version07/videos/familias_v070_s164509.mp4) | [![Pong con reglas cambiadas](results/galeria/vigente_reglas.gif)](results/version07/videos/reglas_v070_s141121.mp4) | [![Supervivencia](results/galeria/vigente_w4.gif)](results/version07/videos/w4_v070_s172050.mp4) |
| **Tres juegos en una vida.** Al cerrar cada tarea: Atrapar, 14 aciertos y 1 fallo; CartPole, 7 y 1; Pong, 12 y 0. Semilla 164509. | **Pong con reglas cambiadas.** Ya dominada la regla nueva, 9 devoluciones y 2 fallos, los únicos de 115 intentos; al volver a la original, 13 y 0. Semilla 141121. | **Supervivencia.** 30 000 pasos con reglas que cambian: energía y acierto al anticipar. Llegan al final 97.5 % de 3 000 vidas. Semilla 172050. |
| [![Buscar un blanco](results/galeria/vigente_buscar.gif)](results/version07/videos/buscar_v070_s140233.mp4) | [![Esquivar](results/galeria/vigente_esquivar.gif)](results/version07/videos/esquivar_v070_s140157.mp4) | [![Breakout de MinAtar](results/galeria/vigente_breakout.gif)](results/version07/videos/breakout_v070_s140317.mp4) |
| **Buscar un blanco.** Últimos 450 pasos: 47 aciertos, 3 fallos. Media final, 0.927. Semilla 140233. | **Esquivar.** Últimos 450 pasos: 50 aciertos, 0 fallos. Media final, 0.983. Semilla 140157. | **Breakout de MinAtar.** No lo resuelve. Últimos 450 pasos: 17 ladrillos, 3 pelotas perdidas. Media por episodio, 8.3; el muro tiene 30. Semilla 140317. |

**Figura 1.** Cada imagen enlaza al video. Es la vida más cercana a la mediana de su medida, con la regla escrita antes de mirar.

## 5. Bancos públicos de aprendizaje continuo

Clasificación de imágenes en una sola pasada. En estos bancos no hay actos: de la red queda el aprendizaje, con el repaso repartido en la vigilia. No se mide la red completa ni se calibra la tasa. Elegir la clase al azar da 0.10.

| Banco | n | Medida | Valor |
|---|---|---|---|
| MNIST dividido por clases, 5 tareas de 1 000 imágenes, dos ocultas de 400 | 20 | acierto final medio en las 5 tareas | 0.870 [0.863, 0.875] |
| MNIST dividido por clases | 20 | acierto en línea | 0.876 ± 0.002 |
| MNIST permutado, 10 tareas de 60 000 imágenes, dos ocultas de 800 | 10 | acierto final medio en las 10 tareas | 0.920 [0.919, 0.921] |
| MNIST permutado, 10 tareas | 10 | acierto final en la primera tarea, después de las otras nueve | 0.886 |
| MNIST permutado, 10 tareas | 10 | acierto en línea | 0.915 [0.914, 0.915] |

## 6. Limitaciones

- **Escala.** Dos ocultas de 32 unidades y entradas vectoriales, no píxeles. No hay evidencia sobre imágenes naturales, voz ni lenguaje.
- **Estabilidad.** CartPole se sostiene sin fallos en 11.5 % [8, 17] de las vidas y Atrapar en 0 % [0, 1]; Esquivar y Buscar, en ninguna. En Acrobot, 38 de 300 vidas quedan en una solución lenta (4.1).
- **Volver a una tarea que se ve igual a otra.** Si en el medio aprendió otra cosa, muchas veces abre lo que sabía con los actos de la otra: acierta 0.595 ± 0.043 al volver a Atrapar después de su espejo y de Pong (4.4). Volver también puede costar otro juego: después de esa vuelta, Pong queda en 0.911 ± 0.030 en el examen final, con 22 de 200 vidas por debajo de 0.5.
- **Selección de la experiencia.** Elige cuando tiene de dónde elegir. Si todo lo que vivió la perjudica, no lo descarta: en Esquivar acierta 0.606 ± 0.010 y recién nacida 0.777 ± 0.004.
- **Actos cambiados.** No nota la inversión de los mandos en Pong, donde ve la pelota respecto de la paleta. A veces cree que cambiaron cuando no cambiaron: en 43 de 200 vidas de la familia sin símbolo. Si cada acto mueve el doble, ninguna de 60 vidas lo domina.
- **Eficiencia.** Una solución que llega siempre le alcanza: no busca otra más corta.
- **Conocimiento del cuerpo.** La interfaz informa qué actos se oponen. La red no lo aprende.
- **Localidad.** Es de la regla, no del error: el error de salida llega a las ocultas por una vía propia. No se calcula un gradiente global.
- **Transferencia.** Los juegos de cada familia son parecidos. Entre dominios distintos no está medida.
- **Multiplicidad.** Los intervalos son por medida, sin corrección global.
- **Sin replicación independiente.**

## 7. Trabajo en curso

- Sostener CartPole: reducir el azar al elegir cuando la red ya no falla, salvo que falte energía.
- Volver a una tarea con los actos que le corresponden.
- Descartar la experiencia que no sirve.
- Preferir, entre dos soluciones que resuelven, la que cuesta menos.
- Aprender qué actos se oponen.
- Escala mayor y entradas de imagen.

## 8. Reproducción

```bash
pip install -e ".[dev]"
python -m pytest -q
BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 \
  python experiments/verificar.py 1   # repite vidas publicadas de cada mundo y exige las mismas medidas; núcleo en Rust
```

```python
from bioelastic.mundo import Agente
agente = Agente(semilla=0)    # la red de la versión vigente
```

| Resultado | Criterios | Datos |
|---|---|---|
| 4.1 a 4.5 | `experiments/version07_criterios.json` | `results/version07/`, carpetas `hr_todo` |
| Esquivar, Buscar, Breakout y Pong de 20 minutos | `experiments/bancos07_criterios.json` | `results/version07/bancos/` |
| Acierto al final de la vida, 4.3 y 4.4 | `experiments/examen_percibe_criterios.json` | `results/examen_percibe/` |
| Bancos de imágenes | `experiments/bancos060_criterios.json` | `results/version07/bancos/` |

La red se define en `bioelastic/mundo/cerebro.py`; las ramas, en `ramas.py`; el marco propio, en `marco.py`; los turnos, en `turnos.py`; los actos, en `actos.py`. El núcleo en Rust está en `nucleo/`.

**Documentación.** El [registro experimental](docs/registro/README.md) reúne el desarrollo del proyecto, las comparaciones, los resultados negativos y las referencias completas.

## Referencias

1. Larkum, M. (2013). A cellular mechanism for cortical associations. *Trends in Neurosciences*. [doi:10.1016/j.tins.2012.11.006](https://doi.org/10.1016/j.tins.2012.11.006)
2. Payeur, A. et al. (2021). Burst-dependent synaptic plasticity can coordinate learning in hierarchical circuits. *Nature Neuroscience*. [doi:10.1038/s41593-021-00857-x](https://doi.org/10.1038/s41593-021-00857-x)
3. Akrout, M. et al. (2019). Deep learning without weight transport. [arXiv:1904.05391](https://arxiv.org/abs/1904.05391)
4. Sanger, T. (1989). Optimal unsupervised learning in a single-layer linear feedforward neural network. *Neural Networks*. [doi:10.1016/0893-6080(89)90044-0](https://doi.org/10.1016/0893-6080%2889%2990044-0)
5. Hensch, T. (2005). Critical period plasticity in local cortical circuits. *Nature Reviews Neuroscience*. [doi:10.1038/nrn1787](https://doi.org/10.1038/nrn1787)
6. Foster, D. y Wilson, M. (2006). Reverse replay of behavioural sequences in hippocampal place cells during the awake state. *Nature*. [doi:10.1038/nature04587](https://doi.org/10.1038/nature04587)
7. Crapse, T. y Sommer, M. (2008). Corollary discharge across the animal kingdom. *Nature Reviews Neuroscience*. [doi:10.1038/nrn2457](https://doi.org/10.1038/nrn2457)

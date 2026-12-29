# BioElastic: aprendizaje online continuo con reglas locales y plasticidad sujeta a la necesidad

**Versión vigente: 0.6.0** · 2026-12-28 · código en `main`

## Resumen

BioElastic es una red neuronal bioinspirada que aprende mientras actúa, muestra por muestra, durante toda su vida, con reglas de plasticidad locales y sin retropropagación global. No distingue entre entrenamiento y uso. La plasticidad se abre cuando lo que la red sabe no alcanza y se cierra cuando alcanza; lo aprendido queda guardado en ramas que lo nuevo no modifica.

En una vida con cinco desafíos sucesivos, sin aviso de cambio, la red conserva 0.985 de acierto en el primer juego después de aprender otros, contra 0.012 de la versión 0.4.0, sin ramas, soltar ni marco. En tres juegos emparentados que se ven distintos los domina en 18 919 pasos contra 56 745, y sin ninguna señal externa que los vincule, en 28 993 contra 106 241.

La versión 0.6.0 agrega un horizonte que se ajusta a la experiencia y el repaso inverso del camino que llevó al éxito. Con ellos domina MountainCar, que la 0.5.0 no dominaba: 88 de 100 vidas terminan llegando siempre, contra 8. La mortalidad en supervivencia no aumenta de forma demostrada. El costo es Acrobot, donde 12 de 100 vidas quedan en una solución mediocre, contra 2. La red es chica, dos capas ocultas de 32 unidades, y no se midió con imágenes naturales, voz ni lenguaje.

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
| Pong que evoluciona | La pelota acelera y la paleta se achica en la misma vida, niveles 0 a 30 |
| Juegos sueltos | CartPole, Acrobot, MountainCar, Atrapar y Pong |
| MNIST dividido | Cinco tareas de dos dígitos, una sola pasada [7] |

**Diseño.** Los criterios se escriben y se publican antes de medir. Las semillas de medición son nuevas y no se usan para diseñar. Las comparaciones son pareadas: las dos redes viven la misma vida. Una vida es una corrida completa, sin reiniciar.

**Estadística.** Media e intervalo de confianza del 97.5 % de la diferencia pareada. Una diferencia se llama demostrada si el intervalo no contiene el cero. No hay corrección global por el número de medidas: una diferencia chica aislada puede ser azar.

**Líneas de base.** La versión 0.5.0, que es esta misma red sin horizonte aprendido, sin repaso inverso y con un marco que no se corrige al abrir otra rama. Y la 0.4.0, sin ramas, suficiencia, soltar ni marco, y con el repaso durante el sueño.

## 4. Resultados

En las tablas, la diferencia es la 0.6.0 menos la línea de base; en negrita, el lado que gana de forma demostrada.

### 4.1 Qué cambia respecto de la 0.5.0

| Mundo | Medida | Pares | 0.6.0 | 0.5.0 | Diferencia, IC 97.5 % |
|---|---|---|---|---|---|
| W4, supervivencia | mueren antes de terminar | 6 000 | 2.68 % | 2.53 % | +0.15 puntos [−0.49, 0.79] |
| W4, supervivencia | mueren antes de los 10 000 pasos | 6 000 | 0.45 % | 0.30 % | +0.15 puntos [−0.10, 0.40] |
| W4, supervivencia | gasto de cómputo por paso | 6 000 | 0.000898 | **0.000894** | +0.4 % |
| MountainCar | terminan llegando siempre | 100 | **88 %** | 8 % | +80 puntos [71, 89] |
| MountainCar | pasos en dominarlo, tope 100 000 | 100 | **13 500** | 90 170 | −76 700 [−80 700, −72 600] |
| MountainCar lento | lo dominan | 40 | **40 vidas** | 0 | |
| Secuencia | pasos en dominar los cinco | 200 | **46 150** | 51 010 | −4 870 [−8 470, −1 260] |
| Secuencia | acierto en las visitas | 200 | **0.940** | 0.929 | +0.011 [0.005, 0.017] |
| CartPole | fallos después de dominarlo | 100 | **30 %** | 44 % | −14 puntos [−26, −3] |
| Pong, dificultad fija | pasos en dominarlo | 200 | **12 940** | 14 360 | −1 420 [−2 320, −520] |
| Pong que evoluciona | nivel alcanzado, de 30 | 200 | 16.1 | 15.9 | +0.2 [−0.1, 0.5] |
| Pong ya dominado, sin cambios | terminan sin fallar | 40 | **83 %** | 58 % | +25 puntos [5, 45] |
| Familia, sin símbolo | pasos en dominar los tres | 200 | **28 650** | 32 460 | −3 810 [−5 540, −2 080] |
| Familia, con símbolo | pasos en dominar los tres | 100 | 19 000 | 19 750 | −750 [−1 830, 325] |
| Atrapar | acierto final | 100 | 0.982 | 0.981 | +0.001 [0.000, 0.003] |
| Reglas de Pong que cambian | pasos en volver a dominar | 100 | 5 800 | 6 140 | −340 [−1 260, 580] |
| Acrobot | pasos en dominarlo | 100 | **5 060** | 12 960 | −7 890 [−9 250, −6 540] |
| **Acrobot** | **retorno final** | 100 | −106.6 | **−97.7** | **−8.8 [−14.6, −3.1]** |
| **Acrobot** | **terminan llegando siempre** | 100 | 95 % | **100 %** | **−5 puntos [−9.99, −0.01]** |
| Atrapar, su espejo y Pong, sin símbolo | pasos en el tercero | 100 | 9 770 | 8 580 | +1 190 [−3, 2 380], casi demostrada |
| **Atrapar, su espejo y Pong, sin símbolo** | **energía de aprender** | 100 | 1.27e−5 | **1.11e−5** | **+14 %** |
| **Familia, sin símbolo** | **energía de aprender** | 200 | 1.56e−5 | **1.52e−5** | **+3 %** |
| **CartPole ya dominado, sin cambios** | **cuánto cambia lo que decide** | 40 | 0.047 | **0.016** | **+0.032 [0.001, 0.062]** |

- **Las dos piezas hacen falta.** Sin el repaso inverso, MountainCar tarda 31 400 pasos más [24 300, 38 500]; sin el horizonte, 39 100 más [33 800, 44 400]. El lento lo dominan 40 vidas de 40 con las dos, 5 con el horizonte solo y ninguna con el repaso solo.
- **Lo que pierde en Acrobot son pocas vidas.** La mediana queda en 98 pasos contra 95. Las 100 vidas lo dominan y 95 terminan sin ningún fallo; en 12 el camino final tarda más de 130 pasos, y 4 de las 5 que fallan alguna vez están entre ellas. En vidas de diseño, las que terminan así casi nunca encontraron el corto.

### 4.2 Memoria y uso de lo aprendido, respecto de la 0.4.0

| Mundo | Medida | Pares | 0.6.0 | 0.4.0 | Diferencia, IC 97.5 % |
|---|---|---|---|---|---|
| Secuencia | acierto en CartPole tras aprender otros juegos | 100 | **0.985** | 0.012 | +0.972 [0.960, 0.984] |
| Secuencia | pasos en dominar los cinco | 100 | **45 132** | 60 396 | −15 264 [−20 674, −9 854] |
| Secuencia | acierto final en todos | 100 | **0.944** | 0.898 | +0.046 [0.027, 0.065] |
| Secuencia | energía de aprender | 100 | **48.3** | 65.0 | −16.7 [−19.3, −14.1] |
| Familia, con símbolo común | pasos en dominar los tres | 100 | **18 919** | 56 745 | −37 826 [−44 382, −31 269] |
| Familia, sin símbolo | pasos en dominar los tres | 100 | **28 993** | 106 241 | −77 248 [−83 046, −71 451] |
| Atrapar, su espejo y Pong, sin símbolo | pasos en dominar los tres | 100 | **17 693** | 132 370 | −114 680 [−117 200, −112 160] |
| Espejo | pasos en dominarlo | 100 | **3 159** | 30 176 | −27 017 [−30 345, −23 689] |
| **Espejo** | **acierto en los primeros 40 intentos al volver** | 100 | 0.236 | **0.392** | **−0.155 [−0.211, −0.099]** |

La 0.5.0 perdía además contra la 0.4.0 en tres medidas chicas que la 0.6.0 no tiene medidas contra esa base: anticipación en W4 (−0.006), acierto final en Atrapar (−0.020) y MNIST dividido con tasa única (acierto en línea, −0.009). Contra la 0.5.0, la 0.6.0 no mueve las dos primeras de forma demostrada.

### 4.3 Estabilidad de lo aprendido

Las vidas de la tabla 4.1.

| Juego | Llegan a dominarlo | Terminan sin ningún fallo en el último tramo |
|---|---|---|
| Acrobot | 100 % | 95 % |
| Pong | 100 % | 90 % |
| MountainCar | 99 % | 88 % |
| MountainCar lento | 100 % | 90 % |
| CartPole | 82 % | 9 % |
| Atrapar | 100 % | 0 % (acierto medio 0.982) |

En CartPole una copia congelada, sin azar al elegir, no falla: la red sabe la tarea y cae por su propia exploración.

| [![MountainCar: la 0.6.0 y la 0.5.0 en la misma vida](results/galeria/v060_montana.gif)](results/version06/videos/montana_v060_v050_s126350.mp4) | [![Pong que evoluciona](results/galeria/v060_pong.gif)](results/version06/videos/pong_v060_s126585.mp4) | [![No olvidar: la 0.6.0 y la 0.4.0 al volver a CartPole](results/galeria/v060_no_olvidar.gif)](results/version06/videos/no_olvidar_v060_v040_s128074.mp4) |
|---|---|---|
| **MountainCar,** del paso 20 000 al 22 000 de la misma vida: la 0.6.0, arriba, llega 14 de 14; la 0.5.0, 3 de 10. Semilla 126350, de 100. | **Pong que evoluciona:** el intento con que sube cada nivel; termina en el 16, con 2 014 pelotas devueltas de 2 690. Semilla 126585, de 200. | **No olvidar:** vuelve a CartPole después de dos Pong, sin aviso. En los mismos 2 000 pasos la 0.6.0, arriba, logra 9 de 10; la 0.4.0, 2 de 20. Semilla 128074, de 100. |

**Figura 1.** Cada imagen enlaza al video completo. Se muestra la vida de la 0.6.0 más cercana a la mediana de lo que mide el video, con la regla escrita antes de mirar: en MountainCar, el acierto final; en Pong, el nivel alcanzado; en no olvidar, lo que sabe de CartPole después de los otros juegos. Los empates se resuelven por los pasos hasta dominar. En la vida de MountainCar la 0.5.0 también termina aprendiéndolo, a los 69 962 pasos; la 0.6.0, a los 9 350. Ese tramo se agregó después de ver que al final las dos llegaban siempre. Al volver a CartPole, donde un intento logrado son 200 pasos en pie, los primeros 10 salen todos en 82 de 100 vidas con la 0.6.0 y en ninguna con la 0.4.0.

## 5. Comparación con otros métodos

| Prueba | BioElastic | Otros métodos |
|---|---|---|
| Pong que evoluciona, nivel de 30, misma entrada y mismo presupuesto | **16.1** | A2C 12.5 · PPO 10.5 · DQN 3.6 |
| MNIST dividido, una pasada, acierto final ᵃ | 82.4 % y 86.3 % ᵇ | ER 82.1 % · ER-MIR 87.6 % (publicados [7]) |
| Pong, sesión corta de 20 minutos ᶜ | 1.77 golpes por peloteo | **DQN 7.04** · neuronas humanas en cultivo 1.14 [8] |
| Breakout de MinAtar [9] ᶜ | 4.7 ladrillos | **AC(λ) 16.1** |

ᵃ Medido con la 0.5.0. El banco no tiene actos, así que lo que agrega la 0.6.0 no actúa ahí. ᵇ Con la tasa de aprendizaje calibrada en el banco y con la tasa única de todos los mundos. ᶜ Medido con una versión anterior a la 0.5.0; falta repetirlo.

La red es superior donde el mundo cambia durante la vida, e inferior en velocidad inicial y en Breakout. Los rivales de Pong son redes de una oculta de 64 unidades, entrenadas en las mismas condiciones; no son la mejor configuración publicada de cada método.

## 6. Limitaciones

- **Escala.** Dos ocultas de 32 unidades y entradas vectoriales, no píxeles. No hay evidencia sobre imágenes naturales, voz ni lenguaje.
- **CartPole no se sostiene, y en Acrobot 12 de 100 vidas quedan en una solución mediocre** (4.1 y 4.3).
- **No elige qué experiencia usar.** Parte de la última; si es la inadecuada, rinde menos que una red sin experiencia.
- **En supervivencia no está demostrado que no empeore.** El intervalo admite hasta 0.8 puntos más de muertes (4.1).
- **Conserva mal dos juegos que se ven iguales y piden lo contrario** (4.2).
- **El cuerpo informa qué actos se oponen.** La red no lo aprende.
- **La localidad es de la regla, no del error.** El error de salida llega a las ocultas por una vía propia; no se calcula un gradiente global.
- **Los juegos de cada familia son parecidos.** La transferencia entre dominios distintos no está medida.
- **Sin replicación independiente.**

## 7. Trabajo en curso

Nada de esto forma parte de la red vigente.

- **Sostener CartPole.** Que el azar al elegir baje cuando la red ya no falla lleva de 3 % a 85 % las vidas que terminan sin caerse, en una red que llevaba además otras piezas. En supervivencia esa red moría más. Se vuelve a medir con miles de vidas, sin bajar el azar cuando falta energía.
- **Acrobot.** Practicar con más variación antes de darse por satisfecha baja a la mitad las vidas en una solución mediocre, en diseño y sin confirmar. Cuesta en CartPole y en la secuencia.
- **Elegir qué experiencia sirve, y notar que los propios actos cambiaron de efecto.** Dos piezas en diseño, con pruebas de 20 a 40 vidas a favor. Se confirman juntas.
- **Un premio por mejorar.** Acelera varios juegos y mata más en supervivencia. No entra hasta que se resuelva.

El detalle, con lo que no funcionó, está en el [registro](docs/registro/06c-resultados-6.36-a-6.43.md#643-la-060-horizonte-aprendido-y-repaso-hacia-atrás).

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
| 4.1 y 4.3 | `experiments/conjunta_criterios.json`, escalón 1 | `results/conjunta/escalon1/` |
| 4.2 | `experiments/version06_criterios.json` | `results/version06/` |
| 4.2, 0.5.0 contra 0.4.0 | `experiments/maximo_criterios.json` | `results/maximo/`, `results/version05/` |
| 5 | `experiments/pong_criterios.json`, `results/externo/` | `results/pong/`, `results/externo/` |

La red se define en `bioelastic/mundo/cerebro.py`; las ramas, en `ramas.py`; el marco propio, en `marco.py`. El núcleo en Rust está en `nucleo/`.

**Documentación.** El [registro experimental](docs/registro/README.md) reúne la historia del proyecto: versiones anteriores, todas las pruebas, los resultados negativos, las decisiones y las referencias completas.

## Referencias

1. Larkum, M. (2013). A cellular mechanism for cortical associations. *Trends in Neurosciences*. [doi:10.1016/j.tins.2012.11.006](https://doi.org/10.1016/j.tins.2012.11.006)
2. Payeur, A. et al. (2021). Burst-dependent synaptic plasticity can coordinate learning in hierarchical circuits. *Nature Neuroscience*. [doi:10.1038/s41593-021-00857-x](https://doi.org/10.1038/s41593-021-00857-x)
3. Akrout, M. et al. (2019). Deep learning without weight transport. [arXiv:1904.05391](https://arxiv.org/abs/1904.05391)
4. Sanger, T. (1989). Optimal unsupervised learning in a single-layer linear feedforward neural network. *Neural Networks*. [doi:10.1016/0893-6080(89)90044-0](https://doi.org/10.1016/0893-6080%2889%2990044-0)
5. Hensch, T. (2005). Critical period plasticity in local cortical circuits. *Nature Reviews Neuroscience*. [doi:10.1038/nrn1787](https://doi.org/10.1038/nrn1787)
6. Foster, D. y Wilson, M. (2006). Reverse replay of behavioural sequences in hippocampal place cells during the awake state. *Nature*. [doi:10.1038/nature04587](https://doi.org/10.1038/nature04587)
7. Aljundi, R. et al. (2019). Online continual learning with maximally interfered retrieval. [arXiv:1908.04742](https://arxiv.org/abs/1908.04742)
8. Kagan, B. et al. (2022). In vitro neurons learn and exhibit sentience when embodied in a simulated game-world. *Neuron*. [doi:10.1016/j.neuron.2022.09.001](https://doi.org/10.1016/j.neuron.2022.09.001)
9. Young, K. y Tian, T. (2019). MinAtar: an Atari-inspired testbed for thorough and reproducible reinforcement learning experiments. [arXiv:1903.03176](https://arxiv.org/abs/1903.03176)

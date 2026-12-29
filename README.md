# BioElastic: aprendizaje online continuo con reglas locales y plasticidad sujeta a la necesidad

**Versión vigente: 0.5.0** · 2026-12-28 · código en `main`

## Resumen

BioElastic es una red neuronal bioinspirada que aprende mientras actúa, muestra por muestra, durante toda su vida, con reglas de plasticidad locales y sin retropropagación global. No distingue entre entrenamiento y uso. La plasticidad se abre cuando lo que la red sabe no alcanza y se cierra cuando alcanza; lo aprendido queda guardado en ramas que lo nuevo no modifica.

En una vida con cinco desafíos sucesivos, sin aviso de cambio, la red conserva 0.986 de acierto en el primer juego después de aprender otros, contra 0.028 de la misma red sin ramas, soltar ni marco. En tres juegos emparentados que se ven distintos los domina en 20 007 pasos contra 55 611, y sin ninguna señal externa que los vincule, en 34 659 contra 107 950 (medido sin las dos últimas piezas de la versión; ver 4.2). El costo es una pérdida pequeña y demostrada en algunas tareas aisladas (4.3). La red es chica, dos capas ocultas de 32 unidades, y no se midió con imágenes naturales, voz ni lenguaje.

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
- *Retroalimentación:* nace al azar y cambia lo mismo que la sinapsis ascendente entre las mismas neuronas, sin copiar pesos [3].
- *x̃* es la actividad presináptica con sus modos más fuertes frenados por un circuito lateral que aprende con la regla de Sanger [4].

**Compuerta.** La plasticidad está abierta durante un período crítico de 4 000 pasos [5]. Después ocurre con probabilidad N = max(N<sub>E</sub>, N<sub>I</sub>): el hambre presente o prevista, y el error de anticipación.

**Suficiencia y ramas.** La red cuenta fallos a partir de lo que gana y pierde de energía. Si lo que sabe alcanza, guarda la rama abierta y deja de cambiarla. Si deja de alcanzar, prueba primero las ramas guardadas; si ninguna sirve, aprende en una copia. Mientras practicar mejore su resultado, sigue practicando.

**Soltar.** Un hábito que pierde más de lo que cobra se debilita, lo que permite aprender la conducta contraria.

**Marco propio.** La red ordena las líneas sensoriales según cómo cambian con sus actos, y ubica lo que percibe en esas coordenadas. Lo aprendido vale así en un juego dibujado en otras líneas. El cuerpo informa qué actos se oponen.

**Repaso.** Guarda episodios reales y los repasa durante la vigilia si detecta que olvidó algo [6].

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

**Línea de base.** La versión 0.4.0: la misma red sin ramas, suficiencia, soltar ni marco propio, y con el repaso durante el sueño.

## 4. Resultados

### 4.1 Memoria y aprendizaje de varios desafíos

| Mundo | Medida | Pares | 0.5.0 | Línea de base | Diferencia, IC 97.5 % |
|---|---|---|---|---|---|
| Secuencia | acierto en CartPole tras aprender otros juegos | 300 | **0.986** | 0.028 | +0.958 [0.944, 0.972] |
| Secuencia | pasos en dominar los cinco | 300 | **53 562** | 62 028 | −8 467 [−11 859, −5 074] |
| Secuencia | acierto final en todos | 300 | **0.932** | 0.897 | +0.035 [0.023, 0.048] |
| Secuencia | energía de aprender | 300 | **52.3** | 64.5 | −12.2 [−13.7, −10.7] |

### 4.2 Uso de lo aprendido en problemas nuevos

| Mundo | Medida | Pares | 0.5.0 | Línea de base | Diferencia, IC 97.5 % |
|---|---|---|---|---|---|
| Familia, con símbolo común ᵃ | pasos en dominar los tres | 100 | **20 007** | 55 611 | −35 604 [−40 889, −30 320] |
| Familia, sin símbolo ᵃ | pasos en dominar los tres | 100 | **34 659** | 107 950 | −73 291 [−79 533, −67 050] |
| Atrapar, su espejo y Pong ᵃ | pasos en dominar los tres | 100 | **18 411** | 130 531 | −112 120 [−114 430, −109 810] |
| Espejo | pasos en dominarlo | 100 | **3 300** | 30 682 | −27 382 [−30 493, −24 271] |
| Espejo | acierto en los primeros 40 intentos al volver | 100 | 0.240 | **0.389** | −0.149 [−0.207, −0.090] |

ᵃ Medido con la 0.5.0 sin sus dos últimas piezas: practicar mientras mejora y seguir desde lo último que aprendió. La versión completa, en otras 100 vidas y sin línea de base al lado, da 20 340 pasos con símbolo y 33 220 sin él.

### 4.3 Adaptación, supervivencia y tareas aisladas

| Mundo | Medida | Pares | 0.5.0 | Línea de base | Diferencia, IC 97.5 % |
|---|---|---|---|---|---|
| Pong que evoluciona | nivel alcanzado, de 30 | 100 | **15.85** | 14.94 | +0.91 [0.47, 1.35] |
| CartPole | retorno final, de 500 | 100 | 479 | 473 | +6.0 [−1.7, 13.6] |
| Acrobot | retorno final | 100 | −99.5 | −96.7 | −2.8 [−7.7, 2.0] |
| MountainCar | retorno final | 100 | −175 | −176 | +1.3 [−3.6, 6.1] |
| Atrapar | acierto final | 100 | 0.964 | **0.984** | −0.020 [−0.023, −0.017] |
| W4 | pasos vividos, de 30 000 | 600 | 29 804 | 29 825 | −21 [−233, 191] |
| W4 | anticipación | 600 | 0.962 | **0.968** | −0.006 [−0.007, −0.005] |
| CartPole ya dominado, sin cambios | acierto | 100 | 0.993 | **0.996** | −0.003 [−0.005, −0.001] |
| MNIST dividido ᵃ | acierto en línea, tasa única | 20 | 0.878 | **0.887** | −0.009 [−0.011, −0.008] |
| MNIST dividido, después de Pong | primeras 50 imágenes al volver al banco | 20 | 0.921 | **0.951** | −0.030 [−0.057, −0.003] |

### 4.4 Estabilidad de lo aprendido

De 100 vidas nuevas por juego; en Pong, de dificultad fija, 200.

| Juego | Llegan a dominarlo | Terminan sin ningún fallo en el último tramo |
|---|---|---|
| Acrobot | 100 % | 100 % |
| Pong | 100 % | 89 % |
| Atrapar | 100 % | 0 % (acierto medio 0.982) |
| CartPole | 72 % | 3 % |
| MountainCar | 31 % | 6 % |

En CartPole una copia congelada, sin azar al elegir, no falla: la red sabe la tarea y cae por su propia exploración.

| [![No olvidar: la 0.5.0 y la 0.4.0 al volver a CartPole](results/galeria/v050_no_olvidar.gif)](results/version05/videos/no_olvidar_v050_v040_s61417.mp4) | [![Pong que evoluciona](results/galeria/v050_pong.gif)](results/version05/videos/pong_v050_s61803.mp4) | [![Acrobot](results/galeria/v050_acrobot.gif)](results/version05/videos/acrobot_v050_s63205.mp4) |
|---|---|---|
| **No olvidar.** Vuelve a CartPole después de dos Pong, sin aviso: arriba la 0.5.0, abajo la línea de base (0.4.0), en la misma vida. Semilla 61417, de 300. | **Pong que evoluciona.** Un golpe por nivel, el que lo hace subir; termina en el 16. Semilla 61803, de 100. | **Acrobot.** Intentos seguidos ya aprendidos. Semilla 63205, de 100. |

**Figura 1.** Tres vidas de la 0.5.0; cada imagen enlaza al video completo. En cada una se muestra la vida más cercana a la mediana de lo que mide: lo que sabe de CartPole después de los otros juegos, el nivel final y el retorno final. Los empates se resuelven por los pasos hasta dominar los cinco desafíos, si se midieron, y por la semilla menor. En los primeros 10 intentos al volver a CartPole, de 200 pasos cada uno, no falla ninguno en 235 de 300 vidas con la 0.5.0 y en 2 con la línea de base.

## 5. Comparación con otros métodos

| Prueba | BioElastic | Otros métodos |
|---|---|---|
| Pong que evoluciona, nivel de 30, misma entrada y mismo presupuesto | **15.9** | A2C 12.5 · PPO 10.5 · DQN 3.6 |
| MNIST dividido, una pasada, acierto final ᵃ | 82.4 % y 86.3 % ᵇ | ER 82.1 % · ER-MIR 87.6 % (publicados [7]) |
| Pong, sesión corta de 20 minutos ᶜ | 1.77 golpes por peloteo | **DQN 7.04** · neuronas humanas en cultivo 1.14 [8] |
| Breakout de MinAtar [9] ᶜ | 4.7 ladrillos | **AC(λ) 16.1** |

ᵇ Con la tasa de aprendizaje calibrada en el banco y con la tasa única de todos los mundos. ᶜ Medido con una versión anterior; falta repetirlo con la 0.5.0.

La red es superior donde el mundo cambia durante la vida, e inferior en velocidad inicial y en Breakout. Los rivales de Pong son redes de una oculta de 64 unidades, entrenadas en las mismas condiciones; no son la mejor configuración publicada de cada método.

## 6. Limitaciones

- **Escala.** Dos ocultas de 32 unidades y entradas vectoriales, no píxeles. No hay evidencia sobre imágenes naturales, voz ni lenguaje.
- **MountainCar no está dominado, y CartPole no se sostiene** (4.4).
- **No elige qué experiencia usar.** Parte de la última; si es la inadecuada, rinde menos que una red sin experiencia.
- **Conserva mal dos juegos que se ven iguales y piden lo contrario** (4.2).
- **El cuerpo informa qué actos se oponen.** La red no lo aprende.
- **La localidad es de la regla, no del error.** El error de salida llega a las ocultas por una vía propia; no se calcula un gradiente global.
- **Los juegos de cada familia son parecidos.** La transferencia entre dominios distintos no está medida.
- **Sin replicación independiente.**

## 7. Trabajo en curso

La versión 0.6.0 está en medición y **no forma parte de los resultados anteriores**. Agrega un horizonte temporal que se ajusta a la experiencia, el repaso inverso del camino que llevó al éxito y una corrección del marco propio al abrir otra rama, para resolver MountainCar y sostener lo aprendido. En supervivencia, con 6 000 pares nuevos, no aumenta la mortalidad de forma demostrada: 2.68 % contra 2.53 %, +0.15 puntos [−0.49, 0.79]. En la versión larga de MountainCar la dominan las 40 vidas, contra ninguna. En MountainCar, con 100 pares nuevos, el 88 % de las vidas termina llegando siempre, contra 8 % (+80 puntos [71, 89]), y lo domina en 13 500 pasos contra 90 170. En la secuencia domina los cinco desafíos 4 870 pasos antes [1 260, 8 470], y en CartPole falla menos después de dominarlo, 30 % contra 44 % (−14 puntos [−26, −3]). En Acrobot lo domina 7 890 pasos antes, pero **pierde**: el retorno final baja de −97.7 a −106.6 (−8.8 [−14.6, −3.1]), porque 12 de 100 vidas quedan en un camino mediocre, contra 2. En Pong lo domina 1 420 pasos antes [520, 2 320] y en la familia sin símbolo, los tres juegos 3 810 antes [2 080, 5 540], sin pérdida demostrada salvo un 3 % más de energía en la familia. En la familia con símbolo, la del espejo, Atrapar y el cambio de reglas en Pong no hay diferencia demostrada en rendimiento; la del espejo gasta un 14 % más de energía. Faltan dos mundos, los que miden que no cambie cuando ya domina.

## 8. Reproducción

```bash
pip install -e ".[dev]"
python -m pytest -q
BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 \
  python experiments/exp_desafios.py correr secuencia entera_got_mej_evi 0-3   # tres vidas de la secuencia, núcleo en Rust
```

```python
from bioelastic.mundo import Agente
agente = Agente(semilla=0)    # la red de la versión vigente
```

| Resultado | Criterios | Datos |
|---|---|---|
| 4.1, y 4.2 y 4.3 salvo ᵃ | `experiments/maximo_criterios.json` | `results/maximo/` |
| 4.2 ᵃ | `experiments/entera_criterios.json` | `results/entera/` |
| 4.4 | `experiments/conjunta_criterios.json` (rama `agent/w4-riesgo`) | `results/conjunta/` (misma rama) |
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

# BioElastic: aprendizaje online continuo con reglas locales y plasticidad sujeta a la necesidad

**Versión vigente: 0.8.0** · 2027-01-01 · código en `main`

## Resumen

BioElastic es una red neuronal bioinspirada que aprende mientras actúa, muestra por muestra, durante toda su vida, con reglas de plasticidad locales y sin retropropagación global. No distingue entre entrenamiento y uso. La plasticidad se abre cuando lo que sabe no alcanza y se cierra cuando alcanza. Para saberlo se examina a sí misma, y lo aprendido queda guardado en ramas que lo nuevo no modifica.

Sostiene CartPole una vez aprendido: 89.5 % [84, 93] de las vidas no se cae ni una vez en el último quinto. Conserva lo aprendido sin aviso de cambio: en una vida con cinco desafíos sucesivos acierta **[falta: secuencia]** en el primer juego después de aprender otros. También lo conserva cuando dos juegos se ven iguales y piden lo contrario: 176 de 200 vidas terminan sabiendo los dos. Si sus actos pasan a tener otro efecto lo nota: acierta **[falta: cambio_espejo]** en los primeros 40 intentos después de que se inviertan. En un mundo con reglas que cambian y energía limitada, sobrevive el 97.2 % [96.6, 97.8] de 3 000 vidas.

La red es chica, dos capas ocultas de 32 unidades. No resuelve Breakout: no prevé la consecuencia de sus actos varios pasos adelante. No se midió con imágenes naturales, voz ni lenguaje.

## 1. Problema

Las redes entrenadas por retropropagación olvidan al aprender tareas en secuencia, y aprenden en una fase separada del uso. El objetivo es una red que aprenda online, de su propia experiencia y con información local a cada sinapsis; conserve lo aprendido sin avisos de cambio de tarea; use lo que sabe en problemas que no vio; y aprenda solo cuando lo necesita.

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
    A -- "intención" --> P["Mapa de actos<br/>qué hace hoy cada acto"] -- "acto" --> M
    F -. "efecto esperado y visto" .-> P
    G["Compuerta de necesidad<br/>energía e información"] -. "habilita la plasticidad" .-> S
    M -- "energía ganada o perdida" --> U["Suficiencia<br/>¿alcanza lo que sabe?"]
    U -. "examen: juega sin azar" .-> A
    U -. "guardar, probar o aprender" .-> R["Ramas<br/>lo aprendido y con qué mapas anduvo"]
    R -. "rama abierta" .-> A
```

**Neurona.** Piramidal de dos compartimentos en valor esperado [1, 2]. El basal integra la capa inferior y da la tasa de eventos *e*; el apical recibe la señal de enseñanza.

**Plasticidad.** Para una sinapsis de la unidad *i* de la capa inferior a la *j* de la superior, Δw<sub>ji</sub> = η d<sub>j</sub> x̃<sub>i</sub>, con η = 0.1 en todos los mundos.

- *Salida:* d = t − e, donde *t* es el símbolo que llegó.
- *Ocultas:* d = (p − p<sub>b</sub>) e / a, con ráfaga esperada p = clip(p<sub>b</sub> + a h u, 0, 1), ganancia apical h ∝ 1 − e, y *u* la señal que baja de la capa superior; p<sub>b</sub> = 0.5 y a = 0.125.
- *Retroalimentación:* las matrices de subida y de bajada nacen al azar e independientes. En cada evento la que baja suma el mismo producto que la que sube (regla de Kolen y Pollack [3], sin decaimiento). No se copia ni se lee ningún peso.
- *x̃* es la actividad presináptica con sus modos más fuertes frenados por un circuito lateral que aprende con la regla de Sanger [4].

**Compuerta.** La plasticidad está abierta durante un período crítico de 4 000 pasos [5]. Después ocurre con probabilidad N = max(N<sub>E</sub>, N<sub>I</sub>): el hambre presente o prevista, y el error de anticipación.

**Suficiencia.** La red cuenta fallos a partir de lo que gana y pierde de energía. Una oportunidad es el tiempo en que vivir cuesta lo mismo que un fallo. Lo que sabe alcanza si junta 65 oportunidades sin fallar; deja de alcanzar con dos fallos cercanos.

**Examen.** Parte de los fallos viene del azar con que elige, y no de lo que no sabe. Al juntar diez fallos, o antes si ya falla mucho menos que en los diez anteriores, y solo con la reserva llena, juega sin azar: hace siempre lo que prefiere. Si había dejado de mejorar y así falla mucho menos, con evidencia de 20 a 1, se da por sabida. Si todavía mejoraba, se le piden las 65 oportunidades sin fallar. La que aprueba deja de aprender, sigue eligiendo lo que prefiere y no practica mientras no falle. La que no aprueba sigue aprendiendo, y cada vez espera el doble para volver a examinarse.

**Azar repartido.** Cuando no aprende, el azar que le queda no se sortea en cada paso. Cada acto acumula su probabilidad π<sub>a</sub>, actúa el que más acumuló y se le descuenta 1: cada uno sale en su proporción y sin rachas.

**Ramas.** Si lo que sabe alcanza, guarda la rama abierta y deja de cambiarla. Si deja de alcanzar, prueba antes de aprender. La vista propone: primero las ramas guardadas en que eso era lo normal y, si no hay ninguna, las que alguna vez lo vieron. Los fallos deciden: dos cercanos descartan la que está a prueba. Si ninguna sirve, vuelve a aprender, en una copia.

**Repaso.** Guarda episodios reales y los repasa durante la vigilia si detecta que olvidó algo. El repaso ajusta la copia en uso, nunca la guardada.

**Marco propio.** La red ordena las líneas sensoriales según cómo cambian con sus actos, y ubica lo que percibe en esas coordenadas. Lo aprendido vale así en un juego dibujado en otras líneas. Lo que aprende de un paso se extiende a las líneas vecinas, y frente a lo que todavía no sabe a dónde la llevan sus actos, prueba el que menos hizo. El cuerpo informa qué actos se oponen.

**Elegir qué experiencia sirve.** Si pasa el doble de lo habitual entre dos consecuencias sin ver ninguna línea conocida, es una situación nueva. Mientras aprende ahí, prueba por turnos lo que saben las otras ramas, leído en el marco, y se queda con la que cobra.

**Notar que los actos cambiaron.** En cada paso compara lo que quiso hacer con lo que vio, como la copia eferente [7]. Si otra asignación de actos explica mucho mejor los últimos efectos, hasta veinte, la adopta a prueba, y la deshace si no se confirma. Lo que ningún acto explica no tapa un cambio verdadero, y el final de un intento no cuenta como efecto. En un juego nuevo mide primero cuánto se confunde por azar. Cada rama recuerda con qué mapas de actos anduvo: al abrirla sigue con el actual si es uno de ellos, y si no, con el último suyo.

**Soltar.** Un hábito que pierde más de lo que cobra se debilita, y deja lugar a la conducta contraria.

**Horizonte y repaso inverso.** La red mira tan lejos como lo que suele pasar entre dos consecuencias, con un descuento nunca menor que 0.97 por paso. Al lograr algo que no esperaba, recorre hacia atrás el camino que la llevó ahí, como las células de lugar al llegar a la comida [6].

**Exploración.** Un crítico aparte, sin premio, estima el valor de lo desconocido. Actúa solo cuando nada enseña y lo cobrado no alcanza para vivir.

**Energía.** El mundo cobra cada spike esperado y cada sinapsis modificada. Es un modelo de costo, no consumo eléctrico.

## 3. Métodos

| Mundo | Qué mide |
|---|---|
| W4, supervivencia | Anticipar símbolos con reglas que cambian. Un error cuesta energía; sin energía, muere |
| Secuencia | CartPole, Pong fácil, Pong difícil, CartPole y Pong fácil, en una sola vida y sin aviso de cambio |
| Familias | Atrapar, CartPole y Pong, cada uno en líneas distintas; con un símbolo común o sin él |
| Juegos opuestos | Atrapar, su espejo y Pong, y después vuelven. El espejo se ve igual y tiene los actos invertidos |
| Actos cambiados | Atrapar, Atrapar con los actos cambiados, y Atrapar otra vez |
| Elegir | Un juego en líneas nuevas, después de vivir uno que ayuda, uno que estorba o los dos |
| Pong, dificultad creciente | La pelota acelera y la paleta se achica, niveles 0 a 30 |
| Pong con cruce | Con la pelota muy por encima de la paleta, subir y bajar quedan cambiados |
| CartPole, Acrobot y MountainCar | La dinámica y el retorno de Gym |
| Atrapar, Esquivar | Interceptar un objeto que cae; terminar a dos columnas o más de él |
| Buscar | Alcanzar en 9 pasos un blanco que se mueve, en una grilla de 5 × 5 |
| Breakout | El de MinAtar, sin cambios |

**Diseño.** Los criterios se escriben y se publican antes de medir, con semillas que no se usaron para diseñar. Una vida es una corrida completa con una semilla, sin reiniciar la red ni separar entrenamiento de evaluación: los valores incluyen los fallos de explorar.

**Medidas.**

- *Dominio:* la primera racha de intentos sin fallos: 10 en CartPole, Acrobot y MountainCar, 40 en Atrapar y Esquivar, y 60 en Pong. En Buscar, 80 aciertos en 100 intentos. Se informa la mediana del paso en que se completa y los percentiles 10 y 90; a la vida que no llega se le asigna el largo total.
- *Termina sin fallar:* la vida alcanza el dominio y no falla ningún intento en el último quinto.
- *Examen final:* acierto de una copia congelada al terminar la vida: busca entre sus ramas y no cambia ningún peso. En las vidas de un juego elige siempre lo que prefiere; en las de varios, juega como en la vida.
- *Retorno:* el del entorno, medio de los últimos 100 intentos.

**Estadística.** Medias con intervalo de confianza del 95 %; proporciones con el intervalo de Wilson del 95 %. *n* es el número de vidas independientes.

## 4. Resultados

Todos los valores son de la versión 0.8.0.

### 4.1 Aprender un juego

| Entorno | n | Alcanzan el dominio | Pasos hasta el dominio | Retorno final |
|---|---|---|---|---|
| CartPole, máximo 500 | 200 | 99.5 % [97, 100] | 18 940 [13 210, 27 740] | 468.3 ± 1.2 |
| Acrobot | **[falta: acrobot]** | **[falta: acrobot]** | **[falta: acrobot]** | **[falta: acrobot]** |
| MountainCar | **[falta: montana]** | **[falta: montana]** | **[falta: montana]** | **[falta: montana]** |

| Juego | n | Alcanzan el dominio | Pasos hasta el dominio |
|---|---|---|---|
| Atrapar | **[falta: atrapar]** | **[falta: atrapar]** | **[falta: atrapar]** |
| Esquivar | **[falta: esquivar]** | **[falta: esquivar]** | **[falta: esquivar]** |
| Buscar | **[falta: buscar]** | **[falta: buscar]** | **[falta: buscar]** |
| Pong, dificultad fija | **[falta: pong]** | **[falta: pong]** | **[falta: pong]** |
| Pong con cruce, la regla nueva | **[falta: calle]** | **[falta: calle]** | **[falta: calle]** |

- **Largo de la vida:** 200 000 pasos en Acrobot, 100 000 en MountainCar y 50 000 en los demás. Pong sigue 100 000 pasos más con dificultad creciente, hasta el nivel **[falta: pong]** de 30.
- **Pong, primeros 20 minutos** (**[falta: sesion]** vidas). Acierta **[falta: sesion]** entre los minutos 5 y 20, con **[falta: sesion]** golpes por pelota perdida.
- **Pong con cruce.** En los primeros 40 intentos acierta **[falta: calle]** con la regla nueva y **[falta: calle]** al volver a la original.
- **Breakout de MinAtar** (**[falta: breakout]** vidas de 200 000 pasos). Rompe **[falta: breakout]** ladrillos por episodio al final de la vida, de los 30 del muro. Pasan de 3 por episodio, el umbral fijado antes, **[falta: breakout]** vidas. Con actos al azar, 0.38.

### 4.2 Sostener lo aprendido

| Juego | n | Terminan la vida sin fallar | Acierto en el último quinto | Examen final | Vidas con examen perfecto |
|---|---|---|---|---|---|
| CartPole | 200 | **89.5 % [84, 93]** | 0.9874 ± 0.0063 | 0.9995 ± 0.0010 | 199 de 200 |
| Acrobot | **[falta: acrobot]** | **[falta: acrobot]** | **[falta: acrobot]** | **[falta: acrobot]** | **[falta: acrobot]** |
| MountainCar | **[falta: montana]** | **[falta: montana]** | **[falta: montana]** | **[falta: montana]** | **[falta: montana]** |
| Atrapar | **[falta: atrapar]** | **[falta: atrapar]** | **[falta: atrapar]** | **[falta: atrapar]** | **[falta: atrapar]** |
| Pong, dificultad fija | **[falta: pong]** | **[falta: pong]** | **[falta: pong]** | **[falta: pong]** | **[falta: pong]** |
| Esquivar | **[falta: esquivar]** | **[falta: esquivar]** | **[falta: esquivar]** | — | — |
| Buscar | **[falta: buscar]** | **[falta: buscar]** | **[falta: buscar]** | — | — |

| Ya dominado, sin cambios | n | Acierto | Vidas sin ningún fallo en la segunda mitad |
|---|---|---|---|
| Pong, 200 000 pasos más | **[falta: quietud]** | **[falta: quietud]** | **[falta: quietud]** |
| CartPole, 100 000 pasos más, 200 por intento | **[falta: quietud_carro]** | **[falta: quietud_carro]** | **[falta: quietud_carro]** |

### 4.3 Conservar lo aprendido

**Secuencia de cinco desafíos** (**[falta: secuencia]** vidas). La dominan **[falta: secuencia]**, en **[falta: secuencia]** pasos. Después de aprender los dos Pong, y sin volver a practicarlo, acierta **[falta: secuencia]** en CartPole.

**Juegos opuestos.** Atrapar, su espejo y Pong, y después vuelven con la red viva, en dos órdenes de 200 vidas cada uno. Dominan los tres juegos 200 de 200 y 200 de 200.

| Cómo vuelven | Juego | Primeros 40, la primera vez | Al volver | Examen final |
|---|---|---|---|---|
| Espejo, Atrapar, Pong | Espejo | 0.979 ± 0.011 | 0.969 ± 0.010 | 0.987 ± 0.011 |
|  | Atrapar | 0.240 ± 0.010 | 0.928 ± 0.021 | 0.909 ± 0.033 |
|  | Pong | 0.857 ± 0.011 | 0.965 ± 0.013 | 0.997 ± 0.001 |
| Atrapar, Pong | Espejo | 0.988 ± 0.004 | no vuelve | 0.981 ± 0.012 |
|  | Atrapar | 0.234 ± 0.011 | 0.861 ± 0.030 | 0.940 ± 0.025 |
|  | Pong | 0.857 ± 0.012 | 0.938 ± 0.019 | 0.997 ± 0.002 |

Terminan con 0.8 o más en los dos opuestos 176 de 200 vidas, y 183 de 200 en el segundo orden.

**Examen final de cada juego en las vidas con varios:**

| Mundo | Primer juego | Segundo juego | Tercer juego |
|---|---|---|---|
| Secuencia | CartPole, **[falta: secuencia]** | Pong fácil, **[falta: secuencia]** | Pong difícil, **[falta: secuencia]** |
| Familia con un símbolo común | Atrapar, 0.986 ± 0.005 | CartPole, 0.994 ± 0.010 | Pong, 0.980 ± 0.012 |
| Familia sin símbolo común | Atrapar, 0.982 ± 0.005 | CartPole, 0.936 ± 0.028 | Pong, 0.994 ± 0.003 |

### 4.4 Usar lo aprendido en problemas nuevos

| Familia | n | Dominan los tres | Pasos en dominarlos |
|---|---|---|---|
| Con un símbolo común | 200 | 100 % [98, 100] | 17 800 ± 540 |
| Sin símbolo común | 200 | 100 % [98, 100] | 24 920 ± 1 050 |

**Elegir qué experiencia sirve.** Acierto en los primeros 100 intentos de un juego nuevo, en líneas nuevas, según lo que vivió antes. **[falta: elegir]** vidas.

| Juego nuevo | Nada: recién nacida | Uno que ayuda | El que ayuda y, último, el que estorba | Solo el que estorba |
|---|---|---|---|---|
| Atrapar | **[falta: elegir]** | **[falta: elegir]** | **[falta: elegir]** | **[falta: elegir]** |
| Esquivar | **[falta: elegir]** | **[falta: elegir]** | **[falta: elegir]** | **[falta: elegir]** |
| Pong | **[falta: elegir]** | **[falta: elegir]** | **[falta: elegir]** | **[falta: elegir]** |

**Los actos cambian de efecto**, sin aviso y sin que nada se vea distinto, y después vuelven a ser los de antes.

| Atrapar, con sus actos | n | Primeros 40, la primera vez | Al cambiar | Al volver | Pasos en dominar el cambiado |
|---|---|---|---|---|---|
| Invertidos | **[falta: cambio_espejo]** | **[falta: cambio_espejo]** | **[falta: cambio_espejo]** | **[falta: cambio_espejo]** | **[falta: cambio_espejo]** |
| Rotados, los tres | **[falta: cambio_ciclo]** | **[falta: cambio_ciclo]** | **[falta: cambio_ciclo]** | **[falta: cambio_ciclo]** | **[falta: cambio_ciclo]** |
| Permutados, dos | **[falta: cambio_par]** | **[falta: cambio_par]** | **[falta: cambio_par]** | **[falta: cambio_par]** | **[falta: cambio_par]** |
| Invertidos y derechos, tres veces | **[falta: alterna]** | **[falta: alterna]** | **[falta: alterna]** | **[falta: alterna]** | — |

### 4.5 Supervivencia

Mundo W4, 3 000 vidas de hasta 30 000 pasos.

| Sobreviven hasta el final | Pasos vividos | Acierto al anticipar | Con reglas nunca vistas |
|---|---|---|---|
| 97.2 % [96.6, 97.8] | 29 660 ± 90 | 0.9607 ± 0.0004 | 0.902 ± 0.002 |

| [![CartPole](results/galeria/vigente_cartpole.gif)](results/version08/videos/cartpole_v080_s516000.mp4) | [![Tres juegos en una vida](results/galeria/vigente_familias.gif)](results/version08/videos/familias_v080_s516284.mp4) |  |
|---|---|---|
| **CartPole.** Últimos 4 000 pasos: 8 episodios completos, 0 caídas. Terminan sin caerse 179 de 200 vidas. | **Tres juegos en una vida.** Al cerrar cada tarea: Atrapar, 15 aciertos y 0 fallos; CartPole, 6 y 2; Pong, 12 y 0. |  |

**[falta: videos: mountaincar, pong, acrobot, retencion, atrapar, espejo, elegir, vuelta, reglas, w4, buscar, esquivar, breakout]**

**Figura 1.** Cada imagen enlaza al video. La vida se elige con una regla escrita antes.

## 5. Bancos públicos de aprendizaje continuo

Clasificación de imágenes en una sola pasada. Sin actos ni energía, de la red queda el aprendizaje, con el repaso en la vigilia. No se calibra la tasa. Elegir la clase al azar da 0.10.

| Banco | n | Medida | Valor |
|---|---|---|---|
| MNIST dividido por clases, 5 tareas de 1 000 imágenes, dos ocultas de 400 | 20 | acierto final medio | 0.870 [0.863, 0.875] |
| MNIST dividido por clases | 20 | acierto en línea | 0.876 ± 0.002 |
| MNIST permutado, 10 tareas de 60 000 imágenes, dos ocultas de 800 | 10 | acierto final medio | 0.920 [0.919, 0.921] |
| MNIST permutado | 10 | acierto final en la primera tarea, después de las otras nueve | 0.886 |
| MNIST permutado | 10 | acierto en línea | 0.915 [0.914, 0.915] |

## 6. Limitaciones

- **Escala.** Dos ocultas de 32 unidades y entradas vectoriales, no píxeles. No hay evidencia sobre imágenes naturales, voz ni lenguaje.
- **No prevé la consecuencia de sus actos.** Anticipa el próximo símbolo, no lo que pasará varios pasos después según lo que haga. Breakout no lo resuelve: rompe **[falta: breakout]** de 30 ladrillos.
- **Actos cambiados.** No nota la inversión de los mandos en Pong, donde ve la pelota respecto de la paleta: acierta **[falta: pong_espejo]** en los primeros 40 intentos y tarda **[falta: pong_espejo]** pasos en dominarlo (**[falta: pong_espejo]** vidas). A veces cree que cambiaron cuando no cambiaron: en 40 de 200 vidas de la familia sin símbolo. Si cada acto mueve el doble, en esa etapa acierta **[falta: cambio_doble]**.
- **Juegos que se ven iguales.** Puede saber un juego y jugarlo con los actos del otro: en el examen final de Atrapar, después de su espejo, 21 de 200 vidas quedan por debajo de 0.8. Con los actos correctos, las 200 copias aciertan en promedio 0.990 ± 0.008.
- **Mezcla cosas distintas.** Dos líneas de objetos distintos que nunca coinciden en pantalla pueden quedar ubicadas como lugares de una misma cosa. El mapa se deforma y pierde parte de lo aprendido.
- **Soluciones lentas.** En Acrobot, **[falta: acrobot]** vidas quedan en una solución de más de 130 pasos. Una solución que llega siempre le alcanza: no busca otra más corta.
- **Lo aprendido también puede estorbar.** Si todo lo que vivió la perjudica, no lo descarta: en Esquivar acierta **[falta: elegir]** y recién nacida **[falta: elegir]**.
- **Cuerpo.** La interfaz informa qué actos se oponen. La red no lo aprende.
- **Localidad.** Es de la regla, no del error: el de salida llega a las ocultas por una vía propia, sin gradiente global.
- **Transferencia.** Los juegos de cada familia son parecidos. Entre dominios distintos no está medida.
- **Estadística.** Los intervalos son por medida, sin corrección global. No hay replicación independiente.

## 7. Trabajo en curso

- Mirar adelante: comparar los actos por la consecuencia que la red misma predice.
- No quedar en una solución lenta, y buscar otra mejor cuando ya resuelve.
- Notar el cambio de mandos donde solo ve distancias, y separar mejor los objetos.
- Que lo aprendido en un problema ayude en otro distinto. Aprender qué actos se oponen.
- Escala mayor, entradas de imagen y problemas con datos reales.

## 8. Reproducción

```bash
pip install -e ".[dev]"
python -m pytest -q
BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 \
  python experiments/verificar_version.py results/version08 carro:2   # repite vidas publicadas y las compara enteras
```

```python
from bioelastic.mundo import Agente
agente = Agente(semilla=0)
```

Los resultados 4.1 a 4.5 salen de `results/version08/`, con los criterios de `experiments/candidato_criterios.json`; los bancos de imágenes, de `results/version08/bancos/` y `experiments/bancos060_criterios.json`.

La red está en `bioelastic/mundo/`: `cerebro.py`, `suficiencia.py` (el examen), `ramas.py`, `marco.py`, `turnos.py` y `actos.py`. El núcleo en Rust, en `nucleo/`.

**Documentación.** El [registro experimental](docs/registro/README.md) reúne el desarrollo, las comparaciones y los resultados negativos.

## Referencias

1. Larkum, M. (2013). A cellular mechanism for cortical associations. *Trends in Neurosciences*. [doi:10.1016/j.tins.2012.11.006](https://doi.org/10.1016/j.tins.2012.11.006)
2. Payeur, A. et al. (2021). Burst-dependent synaptic plasticity can coordinate learning in hierarchical circuits. *Nature Neuroscience*. [doi:10.1038/s41593-021-00857-x](https://doi.org/10.1038/s41593-021-00857-x)
3. Akrout, M. et al. (2019). Deep learning without weight transport. [arXiv:1904.05391](https://arxiv.org/abs/1904.05391)
4. Sanger, T. (1989). Optimal unsupervised learning in a single-layer linear feedforward neural network. *Neural Networks*. [doi:10.1016/0893-6080(89)90044-0](https://doi.org/10.1016/0893-6080%2889%2990044-0)
5. Hensch, T. (2005). Critical period plasticity in local cortical circuits. *Nature Reviews Neuroscience*. [doi:10.1038/nrn1787](https://doi.org/10.1038/nrn1787)
6. Foster, D. y Wilson, M. (2006). Reverse replay of behavioural sequences in hippocampal place cells during the awake state. *Nature*. [doi:10.1038/nature04587](https://doi.org/10.1038/nature04587)
7. Crapse, T. y Sommer, M. (2008). Corollary discharge across the animal kingdom. *Nature Reviews Neuroscience*. [doi:10.1038/nrn2457](https://doi.org/10.1038/nrn2457)

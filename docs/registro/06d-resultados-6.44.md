# Resultados 6.44

[Índice del registro](README.md)

### 6.44 Aprender qué actos se oponen

**Pregunta.** El cuerpo le decía a la red qué actos se oponen (`OPUESTOS`). Con eso dado no se puede separar cuánto de lo que transfiere es geometría aprendida y cuánto es ayuda de la interfaz. La pieza `marco_aprende` (`bioelastic/mundo/parejas.py`) saca las parejas de lo que los actos hacen, y un tercer brazo, con las parejas mal dadas, mide cuánto importa que sean las correctas. Un cuarto parte de lo que dice el cuerpo como suposición y lo corrige.

**La regla.** Dos actos se oponen si uno deshace lo que hace el otro: con uno algo pasa de la línea v a la q, y con el otro, de la q a la v.

- **Cuánto se deshacen.** Para cada par de actos suma, sobre todas las líneas, el menor de los dos pasos, y resta lo que cada acto se deshace a sí mismo, que es lo que el mundo se mueve solo.
- **Un solo opuesto.** El par tiene que oponerse más del doble que cualquiera de los dos con cualquier otro acto. En W4 los tres actos son «ir a un lugar»: cada uno deshace a los otros dos, y eso no es un eje.
- **Con evidencia.** Pide 20 pasajes de cada acto, que no quede un acto casi sin probar, y que la pareja siga valiendo con el doble de pasajes.
- **Sin parejas no hay marco.** No aprende, no pesa y no cobra. Al hallar la primera, el marco arranca con los pasajes ya contados.

**Lo que encuentra.** Sobre trazas de vidas ya vividas, la pareja correcta en 28 de 28 vidas (Atrapar, los dos Pong y buscar en dos ejes), con mediana entre 440 y 1 260 pasos según el mundo y un máximo de 1 980. En 28 vidas de W4, ninguna. En CartPole, MountainCar y Acrobot, jugados solos, no hay pasajes entre líneas y no halla pareja.

**Tres brazos, en diseño** (semillas 26000 a 26039, nuevas; intervalos del 97.5 %, pareados). Base: la 0.6.0, y en elegir la 0.6.0 con el mapa de [6.41](06c-resultados-6.36-a-6.43.md#641-la-red-entera-recuerdos-soltar-y-marco-juntos). «Mal dado» es uno de los dos pares equivocados de tres actos, la mitad de las vidas cada uno.

| Medida | Dado | Aprendido | Mal dado | Aprendido − dado | Mal dado − dado |
|---|---|---|---|---|---|
| Familia, pasos de los tres juegos | 19 860 | 18 530 | 27 400 | −1 336 [−3 169, 497] | +7 539 [5 009, 10 070] |
| Familia sin símbolo, pasos | 30 570 | 29 620 | 55 710 | −948 [−3 688, 1 792] | +25 140 [19 590, 30 680] |
| Familia del espejo, pasos | 17 920 | 16 650 | 59 380 | −1 268 [−3 231, 694] | +41 460 [35 940, 46 970] |
| Actos invertidos, pasos hasta dominar | 3 285 | 3 487 | 4 243 | +202 [−375, 780] | +958 [405, 1 511] |
| Elegir, Atrapar, con la experiencia que ayuda | 0.601 | 0.546 | 0.326 | −0.054 [−0.118, 0.010] | −0.275 [−0.346, −0.205] |
| Elegir, esquivar | 0.941 | 0.935 | 0.765 | −0.006 [−0.018, 0.006] | −0.176 [−0.196, −0.156] |
| Elegir, Pong | 0.936 | 0.944 | 0.796 | +0.008 [−0.012, 0.028] | −0.141 [−0.181, −0.100] |
| Elegir, Atrapar, recién nacida | 0.430 | 0.272 | 0.284 | **−0.159 [−0.186, −0.132]** | −0.146 [−0.178, −0.114] |
| Elegir, esquivar, recién nacida | 0.774 | 0.570 | 0.626 | **−0.204 [−0.226, −0.183]** | −0.148 [−0.167, −0.128] |
| Elegir, Pong, recién nacida | 0.781 | 0.713 | 0.726 | **−0.068 [−0.107, −0.029]** | −0.055 [−0.087, −0.023] |
| Atrapar solo, pasos hasta dominar | 3 361 | 3 061 | 4 905 | −301 [−721, 120] | +1 544 [780, 2 308] |
| Pong que evoluciona, nivel | 16.32 | 16.43 | 16.73 | +0.10 [−0.53, 0.73] | +0.40 [−0.38, 1.18] |
| Secuencia, visitas | 0.932 | 0.938 | 0.939 | +0.006 [−0.009, 0.020] | +0.007 [−0.006, 0.020] |

- **La geometría correcta es lo que transfiere, no que la diga el cuerpo.** Con las parejas aprendidas, el acierto al que llega en el juego nuevo no se distingue del que da tenerlas dadas. Con las equivocadas es menor en los tres juegos, y en Atrapar no se demuestra que le gane a la recién nacida (+0.041 [−0.018, 0.100]).
- **Lo que daba la interfaz es el arranque.** La recién nacida que tiene que hallar la pareja acierta menos en sus primeros 100 intentos en los tres juegos de elegir. En pasos hasta dominar, Atrapar, Pong y las familias no muestran un costo.
- **La ventaja sobre la recién nacida engaña.** Es mayor con las parejas aprendidas (Atrapar +0.275 contra +0.170) porque la recién nacida arranca peor, no porque la que sabe llegue mejor.
- **W4:** 40 de 40 vidas idénticas a la base. No halla parejas y no paga nada.

**Si conserva Atrapar en la familia del espejo.** No. Aciertos al final de la vida y primeros 40 al llegar o volver:

| Medida | Dado | Aprendido | Mal dado | Aprendido − dado |
|---|---|---|---|---|
| Sobre la 0.6.0: Atrapar, al final | 0.127 | 0.152 | 0.470 | +0.025 [−0.120, 0.170] |
| Atrapar en espejo, al final | 0.798 | 0.774 | 0.793 | −0.024 [−0.125, 0.076] |
| Pong, al final | 0.985 | 0.997 | 0.978 | +0.012 [−0.022, 0.045] |
| Actos invertidos, primeros 40 al volver | 0.223 | 0.251 | 0.247 | +0.028 [−0.051, 0.107] |
| Con el mapa y los actos: Atrapar, al final | 0.653 | 0.611 | 0.706 | −0.043 [−0.224, 0.139] |
| Atrapar en espejo, al final | 0.954 | 0.941 | 0.932 | −0.013 [−0.085, 0.059] |
| Pong, al final | 0.989 | 0.990 | 0.987 | +0.001 [−0.010, 0.012] |
| Actos invertidos, primeros 40 al volver | 0.976 | 0.948 | 0.943 | −0.028 [−0.078, 0.022] |

- **Lo que conserva Atrapar es el mapa con los actos**, no saber qué actos se oponen.
- **Mal dado olvida menos y aprende mucho peor.** Sobre la 0.6.0 conserva Atrapar en 0.470, pero tarda 3.3 veces más en los tres juegos. No es una mejora: es el control.
- **Una duda.** Con los actos invertidos, lo que sabe del juego invertido al final bajó en las primeras 40 semillas, −0.200 [−0.343, −0.057]. En 60 nuevas (26040 a 26099) da −0.044 [−0.183, 0.095], y con el mapa y los actos, −0.040 [−0.137, 0.057]. No se demuestra ni se descarta; la confirmación tiene que medirlo con más pares.

**Dado pero corregible** (`marco_ejes` y `marco_aprende` juntos). La red usa desde el primer paso las parejas que le dicen y cuenta igual lo que hacen sus actos. Si halla la misma, no cambia nada. Si halla otra, tira los ejes que tenían a alguno de esos dos actos, con lo aprendido en ellos, y pone la que vio.

- **Con las parejas buenas es la misma vida.** 40 de 40 idénticas a la de parejas dadas en cada mundo, sobre la 0.6.0 y sobre el paquete candidato (la 0.6.0 con el mapa y los actos): las tres familias, elegir, Atrapar, Pong, la secuencia, los actos invertidos y dos ejes. Conserva el arranque porque es el mismo.
- **Con las parejas mal dadas recupera casi todo.** Mismas semillas:

| Medida | Dado | Mal dado | Mal dado, corregible | Corregible − mal dado |
|---|---|---|---|---|
| 0.6.0: familia, pasos de los tres | 19 860 | 27 400 | 19 270 | −8 130 [−10 680, −5 580] |
| 0.6.0: familia sin símbolo | 30 570 | 55 710 | 28 860 | −26 850 [−33 080, −20 610] |
| 0.6.0: familia del espejo | 17 920 | 59 380 | 16 480 | −42 900 [−48 260, −37 540] |
| Candidato: familia | 17 560 | 24 460 | 18 190 | −6 270 [−9 424, −3 116] |
| Candidato: familia sin símbolo | 26 120 | 45 240 | 26 920 | −18 320 [−24 620, −12 020] |
| Candidato: elegir, Atrapar con la que ayuda | 0.601 | 0.329 | 0.555 | +0.227 [0.143, 0.311] |
| Candidato: elegir, esquivar | 0.941 | 0.763 | 0.937 | +0.174 [0.151, 0.196] |
| Candidato: elegir, Pong | 0.930 | 0.773 | 0.932 | +0.160 [0.102, 0.217] |

- **Lo que no recupera.** La recién nacida arranca peor que con las parejas buenas (elegir, sobre la 0.6.0 con el mapa: Atrapar −0.057, esquivar −0.075, Pong −0.101; las tres demostradas). Sobre la 0.6.0, Pong solo tarda 2 500 pasos más [1 075, 3 924]; sobre el candidato no se ve (−101 [−1 594, 1 392]). Sobre el candidato, Atrapar al final de la familia del espejo queda en 0.460 contra 0.653, −0.194 [−0.356, −0.031].

**Aprender sin que nadie diga nada cuesta sobre el candidato.** En la familia sin símbolo tarda 6 520 pasos más [1 679, 11 360], repartidos en CartPole y en el Pong en líneas nuevas. En las otras dos familias no se demuestra diferencia. Sobre la 0.6.0 no aparecía. Por eso la forma que sigue es la corregible, y la aprendida queda para medir cuánto hace falta que el cuerpo diga algo.

**Dos ejes** (`bioelastic/mundo/buscar.py`: cinco actos; 30 000 pasos y después 6 000 en otras líneas). Mal dado cruza los ejes. 40 pares, sobre el candidato:

| Acierto | Dado | Aprendido | Mal dado | Mal dado, corregible |
|---|---|---|---|---|
| Primeros 1 000 intentos | 0.523 | 0.426 | 0.073 | 0.451 |
| Al final de los 30 000 pasos | 0.890 | 0.932 | 0.747 | 0.908 |
| Primeros 200 en otras líneas | 0.310 | 0.338 | 0.035 | 0.326 |
| Últimos 200 en otras líneas | 0.685 | 0.711 | 0.065 | 0.784 |
| Recién nacida, primeros 200 | 0.084 | 0.068 | 0.044 | 0.042 |

- **Halla los dos ejes en 40 de 40 vidas**, aprendiendo y corrigiendo.
- **Con las parejas cruzadas no transfiere nada:** en otras líneas acierta como al azar, −0.275 [−0.372, −0.178] contra la dada. Corregible le gana a mal dado en todo menos en la recién nacida.
- Aprendido contra dado: pierde al principio, −0.097 [−0.192, −0.002], y la recién nacida, −0.016 [−0.031, −0.002]. Lo demás no se demuestra.
- Sobre la 0.6.0 pasa lo mismo con números más bajos: al llegar 0.175 dado, 0.153 aprendido, 0.040 mal dado y 0.147 corregible.

**Una corrección en la referencia de Python.** Al comparar Buscar en Python y en Rust, una vida de nueve no coincidía. Las marcas de contraste de cada rama se guardaban por la dirección en memoria de la otra rama; si esa se borraba, una rama nueva podía ocupar la dirección y heredar sus marcas. Ahora la clave es la rama misma, y las vidas coinciden. El núcleo en Rust numera las ramas y no tenía el problema: lo medido con él no cambia. Puede haber alterado vidas largas con borrados corridas en Python.

**Confirmación, preinscrita y sin correr:** `experiments/parejas_criterios.json`. Cinco brazos sobre el candidato, márgenes escritos antes, semillas nuevas, y 3 000 pares de W4.

**Limitaciones.**

- Todo es diseño: no decide nada. Hasta la confirmación, el default sigue recibiendo las parejas del cuerpo, sin corregirlas.
- Una pareja que los actos no desmienten queda. Si el cuerpo dice que hay un eje donde no lo hay, la red no lo saca.
- Una vez hallada la pareja de un acto, no la vuelve a revisar. De los cambios posteriores se ocupa la pieza de los actos.
- Las cuentas de pasajes no se cobran en energía, como tampoco las de `actos`. Es un costo que las comparaciones no incluyen.
- La regla necesita que lo que se mueve pase de una línea a otra. Donde los actos cambian magnitudes y no lugares (CartPole, MountainCar, Acrobot) no halla nada.
- «No se distingue» no es «son iguales»: los intervalos de Atrapar en elegir llegan a −0.118.

Código: `experiments/exp_parejas.py`; datos: `results/parejas/`; pruebas: `tests/test_parejas.py`.

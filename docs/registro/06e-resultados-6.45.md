# Resultados 6.45

[Índice del registro](README.md)

### 6.45 Resolver mejor lo que ya se resuelve: el rival, la propia marca y un segundo intento

**Pregunta.** Con el desafío resuelto, la red descansa. ¿Qué la lleva a buscar una forma más eficiente, y qué cuesta buscarla? Todo es diseño en Acrobot y MountainCar, salvo donde dice que hubo criterio antes de correr. Intervalos del 97.5 %.

**Un rival se lleva el premio si llega antes** (`montana.reparto`, `experiments/exp_rival.py`; la 0.6.0). La primera mitad de la vida es sin rival. A la red no se le dice nada: llega y no cobra.

| Juego, vidas | Rival | Llega | Pasos por llegada | Diferencia en pasos |
|---|---|---|---|---|
| Acrobot, 15 trabadas | nadie | 0.999 | 165 | |
| | un poco más rápido (0.9 de su tiempo) | 1.000 | 92 | −73 [−78, −69] |
| | imposible | 0.36 | 466 | +301 [73, 530] |
| Acrobot, 16 normales | un poco más rápido | 1.000 | 91 (94 sin rival) | −4 [−11, 4] |
| | imposible | 0.37 | 464 | +369 [128, 611] |
| MountainCar, 20 | nadie | 0.99 | 140 | |
| | un poco más rápido | 0.87 | 151 | +11 [−3, 26] |
| | imposible | 0.20 | 197 | +57 [9, 105] |

- «Trabada» es una vida que termina en una solución de más de 130 pasos, 15 de 100. **Con un rival apenas más rápido salen las 15.**
- En MountainCar 16 de 20 encuentran en algún tramo un camino un 10 % más rápido y una sola lo conserva.
- Con un rival imposible deja de resolver. No sabe dejarlo.
- **Qué del rival las destraba.** Quitando una cosa por vez desde que aparece: sin sentir la entrada de hambre salen 14 de 15; sin el premio más grande que se siente con hambre, 8; sin el cambio de temperatura y ganancia, 10; sin las tres, 7.

**Competir contra la propia marca** (candidata, no pasó). La copia que practica usa una reserva imaginada, que baja con lo que gasta y solo se llena si llega gastando menos que su marca, el mejor cuarto de sus últimos 19 costos. En las 15 trabadas elegidas salían 11, y 3 o 4 con la misma búsqueda sin marca. Con criterio previo y vidas sin elegir (`experiments/marca_criterios.json`) no se sostuvo:

| Medida | 0.6.0 | Con marca | Diferencia |
|---|---|---|---|
| Acrobot, 60: pasos por llegada, vida entera | 107.2 | 108.1 | +0.9 [−5.8, 7.6] |
| Energía por llegada | 0.101 | 0.109 | +0.008 [0.002, 0.015] |
| Trabadas al final | 6 | 2 (control, 5) | p 0.22; contra el control, 0.38 |
| Peor tramo de 50 intentos | 0.996 | 0.990 | −0.006 [−0.009, −0.002] |
| Pong, 40: acierto final | 0.9990 | 0.9957 | −0.003 [−0.006, −0.0002] |

- **Por qué baja el peor tramo.** Practicar es actuar con la copia: la copia protege lo guardado y no la conducta. En 16 vidas elegidas por ese tramo no llega 2.0 veces de cada mil mientras actúa la copia, contra 0.15 en la base.
- **Desde adentro una trabada no tiene motivo para buscar.** De las 15, 11 no llegaron nunca en 110 pasos o menos después del paso 30 000, y tienen menos llegadas baratas respecto de lo suyo que las normales. Una pieza que busque solo cuando algo salió mejor no se enciende en ellas. Se vuelve a medir con vidas nuevas (`experiments/dos_redes_criterios.json`).

**La recompensa con la reserva casi llena** (criterio previo, `experiments/diag_reserva_llena.py`; 20 vidas nuevas de Acrobot). La recompensa del paso en que cobra crece con lo que tardó: correlación +0.62 [0.51, 0.74]. Pero el intento entero, descontado desde la salida, prefiere llegar antes en 20 de 20: −0.73 [−0.80, −0.65]. No es un error de signo. Es una preferencia débil: 0.53 [0.07, 0.99] entre el cuarto más rápido y el más lento, contra 1.49 [0.61, 2.36] si el premio se sintiera entero.

**Trabarse es suerte del comienzo.** Las 15 semillas trabadas, rehechas con un cambio chico que actúa solo mientras la red nace con hambre, se traban en 4 de 30 vidas, como cualquiera. En los primeros 20 000 pasos las trabadas tienen 0 llegadas de 110 pasos o menos y las normales 80, en la mediana.

**Un segundo intento desde el nacimiento** (`nucleo/tasas/src/segunda.rs`, apagado, solo en Rust; sobre la 0.7.0). Apenas la primera solución alcanza y la reserva está llena, la red aprende otra desde como nació. Gasta a lo sumo lo que gastó en nacer la primera, y después compara las dos quietas, cada una con su jugada preferida. Gana la segunda solo con evidencia de 20 a 1.

- **Cómo nace importa.** Si la primera vuelve apenas hay hambre plena, la segunda no aprende: rescata 0 de 12 trabadas. Con ánimo propio y una cuenta propia que sigue de rato en rato, 3 de 10. Jugando hasta la reserva más baja que la red ya vivió al nacer, 5 de 10.
- **El balance, en 21 vidas seguidas ya leídas:** trabadas al final, 0 contra 2; pasos por llegada en la vida entera, −3.0 [−14.5, 8.4]; intentos que no llegan, +14 por vida [9, 18]; peor tramo de 50, −0.21 [−0.26, −0.16]. Nacer es fallar, y se paga en la conducta.
- **La trampa está en el actor.** En las mismas 10 trabadas, nacer de nuevo entera y de corrido rescata 6; nacer de nuevo solo el actor, con el resto ya sabido, rescata 9. Lo que queda atrapado es lo que la red prefiere hacer.
- **Cerrado.** Con el resto ya sabido sigue costando: 11 intentos más que no llegan por vida [5, 17] y el peor tramo de 50 baja a 0.85. Resolver va primero, así que la pieza queda apagada. Lo que enseñó lleva al comienzo, que es donde se decide.

**Por qué se traba** (diagnóstico, la 0.7.0, 38 vidas trabadas y 60 normales de Acrobot). La trabada empuja para un solo lado y descansa.

| Parte de los pasos, mediana al final | El lado que usa | Nada | El lado contrario |
|---|---|---|---|
| Trabadas | 0.52 | 0.43 | 0.03 |
| Normales | 0.47 | 0.07 | 0.47 |

Cuánto descansa no las distingue al nacer y sí después: AUC 0.42 en los primeros 1 000 pasos, 0.76 entre el 2 000 y el 4 000, 0.89 entre el 7 000 y el 10 000. Se decide antes de que la red sepa nada.

- **Prohibirle descansar al nacer** saca de la trampa (14 a 2 de 120) y arruina Atrapar, donde quedarse es lo correcto: lo dominan 13 de 30 contra 30. Descartado.
- **La cuna, primera forma.** Hasta la primera vez que lo que sabe alcanza, empuja hacia los actos que menos usó: entre actos opuestos, o entre todos (control). Criterios escritos antes (`experiments/cuna_criterios.json`, rama agent/cuna_sig); la base es la QMSAVC con despierta.

| Confirmación, vidas nuevas | Sin cuna | Con cuna | Diferencia |
|---|---|---|---|
| Acrobot, 300: trabadas | 50 | 5 | salen 49, se traban 4 (p 3.5e-11) |
| Pasos por llegada, vida entera | 117.7 | 106.3 | −11.4 [−15.7, −7.0] |
| Atrapar con viento para un lado, 200: sostienen | 0.830 | 0.665 | −0.165 [−0.254, −0.076] |
| Acierto final | 0.991 | 0.983 | −0.008 [−0.013, −0.002] |
| Atrapar, 200: sostienen | 0.875 | 0.815 | −0.060 [−0.140, 0.019] |

El viento pide ir a la derecha más de cuatro veces por cada una a la izquierda. **Hay daño por el criterio escrito, y esta forma no entra.** En Pong, CartPole, la secuencia (200 cada uno), MountainCar (100) y Buscar (60) no hay diferencia demostrada; en MountainCar sostienen 0.94 a 0.89 (−0.05 [−0.14, 0.04]). El control que empuja todos los actos da lo mismo en Acrobot (50 a 7) y en el viento (0.64): saber cuáles se oponen no es lo que ayuda.

- **De dónde viene el daño.** El actor aprende compensando el empujón. Examinarse sin él mientras dura empeora (sostienen 0.40 de 60 vidas), y dejarlo para siempre no cura (0.68). En Acrobot alcanza con los primeros 3 000 pasos.
- **La cuna, segunda forma** (apagada; Python y Rust iguales). Empuja por cuánto le falta a la red para vivir de lo que hace, y termina para siempre cuando el balance de los últimos tau pasos es una ganancia. No pide saber qué actos se oponen.

| Diseño, vidas ya leídas | Sin cuna | Con la segunda forma |
|---|---|---|
| Acrobot, 43: trabadas | 13 | 1 |
| Atrapar con viento, 200: sostienen | 0.830 | 0.825 |
| Examen final | 0.996 | 0.984 |
| Atrapar, 200: sostienen | 0.875 | 0.880 |
| MountainCar, 33: sostienen | 0.94 | 0.85, −0.09 [−0.28, 0.10] |
| CartPole, 112 | | idénticas: vive de lo que hace desde el primer paso |
| W4, 300: mueren | 6 | 9, +1.0 punto [−1.9, 3.9] |

«Sostienen» bajó con la primera forma en cuatro de seis mundos. Juntos sin el viento no se demuestra: −0.008 [−0.038, 0.022]. La confirmación suma esa lectura conjunta.

**Arreglarlo dentro de la propia exploración no alcanza.** En una vida trabada el vicio nace en las preferencias de explorar, antes de cobrar nunca. Que esas preferencias bajen hacia lo que ya se probó en la misma situación deja trabadas 2 de las 8 de 23 vidas de Acrobot. Con viento, en 179 vidas, sostienen 0.838 a 0.777 y nunca lo dan por sabido 19 a 30. Es peor que la segunda forma en los dos.

Se eligió entre diez formas mirando estas mismas vidas, así que no es evidencia. La confirmación tiene criterios escritos antes (`experiments/cuna2_criterios.json`).

**Una llegada barata puede ser solo una salida con suerte** (`experiments/diag_salida_montana.py`; MountainCar, la 0.6.0, 20 vidas ya leídas). El mínimo posible, por programación dinámica, es de unos 103 pasos saliendo de −0.60 a −0.50, 91 desde −0.45 y 83 desde −0.40.

- En el último cuarto de la vida, las 626 llegadas de 90 pasos o menos con rival y las 760 sin rival salieron todas de más cerca que −0.45. No son un camino mejor que la red no aprovecha.
- La ineficiencia está en otro lado: llega a menos de 20 pasos del mínimo de su propia salida en 0.32 de las veces con rival y 0.39 sin rival.
- Una pieza que compare costos entre intentos tiene que descontar la salida. Si no, premia la suerte.

**Una rama a medias que alcanza y no pasa a sabida** (defecto de la 0.6.0; `ramas.cumple`, apagado). Una rama guardada a medias que después demuestra que alcanza conservaba la marca: no practicaba y era la primera en borrarse. Lo tienen 2 de 100 vidas de Acrobot, 5 de 200 de la familia del espejo y 4 de 200 de la familia sin símbolo con la forma entera. En el candidato que sigue pasa en 58 de 200 vidas de otro guion de la familia del espejo, donde vuelven dos juegos. En esas 58, corregirlo deja 0.74 ramas completas más por vida [0.60, 0.89], y el juego que peor sabe al final cambia +0.046 [−0.043, 0.135]: no demostrado. Tiene criterios para medirse con más vidas (`experiments/cumple_criterios.json`, rama agent/cumple_sig).

**Limitaciones.** Los grupos de trabadas se eligieron por su resultado; por eso cada comparación lleva su control. El rival y el segundo intento no se probaron en W4. La marca y el segundo intento no existen en la referencia de Python.

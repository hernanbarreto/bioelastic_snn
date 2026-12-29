[Registro experimental](README.md) · Comparaciones de la versión 0.6.0

# Comparaciones de la 0.6.0

La 0.6.0 contra la 0.5.0 y la 0.4.0, y las mediciones disponibles contra otros métodos. El README informa solo los valores de la versión vigente. Las redes externas son configuraciones chicas entrenadas en las mismas condiciones o cifras publicadas en la fecha citada: no representan necesariamente la última versión de cada método. Las líneas de base se definen así: la 0.5.0 es la misma red sin horizonte aprendido, sin repaso inverso y con un marco que no se corrige al abrir otra rama; la 0.4.0, sin ramas, suficiencia, soltar ni marco, y con el repaso durante el sueño.

## Resultados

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

| [![MountainCar: la 0.6.0 y la 0.5.0 en la misma vida](../../results/galeria/v060_montana.gif)](../../results/version06/videos/montana_v060_v050_s126350.mp4) | [![Pong que evoluciona](../../results/galeria/v060_pong.gif)](../../results/version06/videos/pong_v060_s126585.mp4) | [![Retención: la 0.6.0 y la 0.4.0 en la misma vida](../../results/galeria/v060_no_olvidar.gif)](../../results/version06/videos/no_olvidar_v060_v040_s128074.mp4) |
|---|---|---|
| **MountainCar,** del paso 20 000 al 22 000 de la misma vida: la 0.6.0, arriba, llega 14 de 14; la 0.5.0, 3 de 10. Semilla 126350, de 100. | **Pong que evoluciona:** el intento con que sube cada nivel; termina en el 16, con 2 014 pelotas devueltas de 2 690. Semilla 126585, de 200. | **Retención:** la misma secuencia de tareas en las dos versiones, y los primeros 2 000 pasos del regreso a CartPole. La 0.6.0 acierta 9 de 10; la 0.4.0, 2 de 20. Semilla 128074, de 100. |

**Figura 1.** Cada imagen enlaza al video completo. Se muestra la vida de la 0.6.0 más cercana a la mediana de lo que mide el video, con la regla escrita antes de mirar: en MountainCar, el acierto final; en Pong, el nivel alcanzado, y en retención, el acierto en CartPole después de los dos Pong. En la vida de MountainCar la 0.5.0 también termina aprendiéndolo, a los 69 962 pasos; la 0.6.0, a los 9 350. Ese tramo se agregó después de ver que al final las dos llegaban siempre.

## Comparación con otros métodos

| Prueba | BioElastic | Otros métodos |
|---|---|---|
| Pong que evoluciona, nivel de 30, misma entrada y mismo presupuesto | **16.1** | A2C 12.5 · PPO 10.5 · DQN 3.6 |
| MNIST dividido, una pasada, acierto final ᵃ | 82.4 % y 86.3 % ᵇ | ER 82.1 % · ER-MIR 87.6 % (publicados [7]) |
| Pong, sesión corta de 20 minutos ᶜ | 1.77 golpes por peloteo | **DQN 7.04** · neuronas humanas en cultivo 1.14 [8] |
| Breakout de MinAtar [9] ᶜ | 4.7 ladrillos | **AC(λ) 16.1** |

ᵃ Medido con la 0.5.0. El banco no tiene actos, así que lo que agrega la 0.6.0 no actúa ahí. ᵇ Con la tasa de aprendizaje calibrada en el banco y con la tasa única de todos los mundos. ᶜ Medido con una versión anterior a la 0.5.0; falta repetirlo.

La red es superior donde el mundo cambia durante la vida, e inferior en velocidad inicial y en Breakout. Los rivales de Pong son redes de una oculta de 64 unidades, entrenadas en las mismas condiciones; no son la mejor configuración publicada de cada método.

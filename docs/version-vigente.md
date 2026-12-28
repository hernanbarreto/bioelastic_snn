# Versión vigente: secciones del README

Copia, sin cambios, de las secciones del [README](../README.md) que describen la versión vigente y la que se está midiendo. Existe porque GitHub corta el README en la portada. Se genera con `experiments/extraer_version.py`; no se edita a mano.

- [6.41 La red entera: recuerdos, soltar y marco juntos](#641-la-red-entera-recuerdos-soltar-y-marco-juntos)
- [6.43 Hacia la 0.6.0: el paquete que ganó casi todo y perdió en supervivencia](#643-hacia-la-060-el-paquete-que-ganó-casi-todo-y-perdió-en-supervivencia)
- [6.42 El resultado del propio desafío como premio](#642-el-resultado-del-propio-desafío-como-premio)
- [6.36 Una vida de desafíos: olvidar, descansar y recordar antes de aprender](#636-una-vida-de-desafíos-olvidar-descansar-y-recordar-antes-de-aprender)
- [6.37 Capas que pagan: la vuelta del error que aprende](#637-capas-que-pagan-la-vuelta-del-error-que-aprende)
- [6.38 Qué es necesario: auditoría del default](#638-qué-es-necesario-auditoría-del-default)
- [6.39 Usar lo aprendido en otro problema: de dónde sale lo común](#639-usar-lo-aprendido-en-otro-problema-de-dónde-sale-lo-común)
- [6.40 El rótulo que da el mundo: qué resultados dependen de él y qué lo reemplazaría](#640-el-rótulo-que-da-el-mundo-qué-resultados-dependen-de-él-y-qué-lo-reemplazaría)
- [8.2 Limitaciones](#82-limitaciones)
- [9.1 Comparación externa](#91-comparación-externa)
- [10.1 Instalación, tests y uso](#101-instalación-tests-y-uso)

### 6.41 La red entera: recuerdos, soltar y marco juntos

**La 0.4.0 con recuerdos, soltar y marco domina antes que cualquiera de las anteriores un desafío nuevo que se parece por dentro a uno viejo y se ve distinto, y también el que se ve igual y pide lo contrario. En la secuencia de siempre empata con
los recuerdos solos.** Pierde un poco en la anticipación de W4, en la quietud de CartPole, en atrapar suelto y en Pong bajo, y conserva peor que los recuerdos solos dos mundos que se ven iguales. **Con el repaso repartido es el default de la 0.5.0.** Metadato: 2026-12-27 y 2026-12-28.

Criterios en `experiments/entera_criterios.json`, subidos antes de medir (ada5c834); banco en `experiments/exp_entera.py`; vidas en `results/entera/`; tests en `tests/test_transferencia.py`. La red da lo mismo en Python y en el núcleo, bit a bit, en vidas
cortas que pasan por guardar, probar y aprender en una copia. Decide la regla 13 de [2.5](../README.md#25-plan-de-investigación-por-etapas): el balance contra la red vigente en la vida entera.

**Un desvío de la preinscripción.** La parte del código que deja quietas las coordenadas de una rama en reposo y a prueba estaba compilada pero no quedó en el commit de los criterios (ada5c834). Se subió con la primera familia empezada (5aa7f598). Compilado desde
cero en una carpeta limpia, ese commit da el mismo binario y repite idénticas 12 vidas ya guardadas.

**La forma** (`entera`). La de los recuerdos por contraste ([6.36](#636-una-vida-de-desafíos-olvidar-descansar-y-recordar-antes-de-aprender)), soltar con la señal que no usa el símbolo, solo en la rama que todavía aprende, y el marco con ejes ([6.39](#639-usar-lo-aprendido-en-otro-problema-de-dónde-sale-lo-común)). Lo que anuncia cada acto es
común a todas las ramas; las coordenadas son de cada una y en reposo no cambian. El cuerpo dice qué actos se oponen: en W4 no hay ninguno y no hay marco. `entera_got` agrega el repaso repartido en la vigilia. Se eligió entre cinco armadas en 24 vidas de diseño.

**Desafíos nuevos: tres familias, 100 semillas nuevas.** Pasos hasta dominar los tres; al que no domina se le cuenta el tope.

| Familia | `entera` | Recuerdos con soltar | Recuerdos | 0.4.0 | 0.3.0 |
|---|---|---|---|---|---|
| Atrapar, CartPole y Pong en otras líneas | **20 100** | 27 970 | 51 110 | 55 610 | 52 700 |
| Lo mismo, sin símbolo | **34 660** | 92 660 | 106 400 | 108 000 | 110 100 |
| Atrapar, su espejo y Pong en otras líneas, sin símbolo | **18 410** | 70 960 | 129 800 | 130 500 | 130 100 |

- **Contra los recuerdos solos:** +31 010 [26 020, 36 000], +71 790 [65 860, 77 710] y +111 400 [109 200, 113 600] pasos menos (IC 97.5 %). Domina los tres en las 100 vidas de la primera y la tercera; en la muda, CartPole en 97. En la del espejo, los recuerdos solos y la 0.4.0 dominan el espejo
  en 0 y 2 vidas.
- **Qué pone cada pieza.** Con símbolo, sobre todo soltar: 23 130 pasos, y el marco 7 880 [5 930, 9 830]. Sin símbolo, sobre todo el marco: +58 000 [52 930, 63 080] y +52 550 [48 820, 56 280].
- **Lo que sabe al final.** 0.958, 0.842 y 0.631, contra 0.846, 0.805 y 0.394 de los recuerdos solos. En la segunda la diferencia no está demostrada.
- **Coordenadas de cada rama o comunes.** En las familias las propias no muestran ventaja, y en la del espejo las comunes arrancan mejor en el tercero, 0.861 contra 0.823. **En el espejo de ida y vuelta deciden las propias:** con las comunes la red se olvida del espejo, 0.162 contra 0.453 al final (−0.291 [−0.372, −0.210], 100 pares). En la secuencia empatan. Esa tanda se cortó ahí, después del espejo, la secuencia y atrapar.

**La secuencia de siempre** (200 semillas, las de `recuerdos_criterios.json`).

| | `entera` | Recuerdos | 0.4.0 | 0.3.0 |
|---|---|---|---|---|
| Pasos en dominar las cinco fases | 53 050 | 49 960 | 60 310 | 81 650 |
| Lo que sabe al final | 0.928 | 0.933 | 0.905 | 0.884 |
| Acierto en las visitas | 0.934 | 0.933 | 0.904 | 0.870 |
| CartPole después de aprender otros | 0.969 | 0.971 | 0.024 | 0.035 |
| Gasto de aprender | 31.2 | 30.1 | 64.3 | 82.3 |

- **Contra la 0.4.0** gana 7 260 pasos [3 880, 10 640], sabe más al final y gasta la mitad. Pierde en Pong bajo: 0.9962 contra 0.9995 en las visitas (−0.0034 [−0.0057, −0.0010]).
- **Contra los recuerdos solos** no gana nada acá: 3 090 pasos más, sin demostrar (−3 090 [−6 370, 190]), casi todos en el Pong alto. **En esta secuencia el marco estaba apagado:** CartPole, el primer desafío, enciende muchas líneas a la vez, y las que se encendieron juntas alguna vez
  dejan de contar como lugares de una misma cosa. Pong usa esas mismas líneas, así que desde ahí el marco no ubica nada. El empate no dice que el marco no sirva en la secuencia, dice que no actuó (más abajo, «El marco se apaga después de CartPole»).
- **El repaso repartido** cuesta 16.6 de gasto y no mejora ninguna medida contra `entera`.

**Ganancias y pérdidas de la forma del default** (`entera_got`, con el repaso repartido) contra la 0.4.0. Semillas nuevas, IC 97.5 %. Una diferencia positiva es a favor de la red entera.

| Mundo | Medida | Pares | Red entera | 0.4.0 | Diferencia |
|---|---|---|---|---|---|
| Familia, con símbolo | pasos en dominar los tres | 100 | **20 010** | 55 610 | +35 600 [30 320, 40 890] |
| Secuencia, con el marco apagado | pasos en dominar las cinco | 200 | **53 950** | 60 310 | +6 370 [2 760, 9 980] |
| Secuencia | gasto de aprender | 200 | **47.8** | 64.3 | +16.5 [14.8, 18.3] |
| Secuencia | CartPole después de aprender otros | 200 | **0.969** | 0.024 | +0.945 [0.929, 0.961] |
| Espejo | pasos en dominarlo | 100 | **3 321** | 28 338 | +25 017 [21 646, 28 389] |
| Espejo | lo que sabe de él al final | 100 | **0.401** | 0.259 | +0.142 [0.059, 0.225] |
| Calle | pasos en dominar el cruce | 200 | **6 052** | 10 050 | +3 998 [2 429, 5 568] |
| Calle | primeros 40 al volver | 200 | **0.999** | 0.943 | +0.055 [0.037, 0.074] |
| Pong que evoluciona | nivel | 200 | **16.20** | 15.06 | +1.15 [0.87, 1.42] |
| Quietud en Pong | acierto | 100 | **0.999** | 0.981 | +0.018 [0.014, 0.021] |
| CartPole, atrapar y MountainCar sueltos | retorno final | 100 | 474, 0.965, −175 | 470, 0.961, −173 | sin diferencia demostrada |
| W4 | vida | 600 | 29 250 | 29 800 | **−550 [−899, −200]** |
| W4 | anticipación | 600 | 0.954 | 0.967 | **−0.013 [−0.015, −0.012]** |
| Acrobot suelto | retorno final | 100 | −110.7 | −96.4 | **−14.3 [−19.9, −8.7]** |
| Quietud en CartPole | acierto | 100 | 0.992 | 0.996 | **−0.0044 [−0.0061, −0.0028]** |
| Secuencia, Pong bajo | acierto en las visitas | 200 | 0.9957 | 0.9995 | **−0.0038 [−0.0053, −0.0023]** |
| Espejo | primeros 40 al volver a atrapar | 100 | 0.254 | 0.365 | **−0.111 [−0.179, −0.043]** |
| MNIST dividido, tasa del banco | acierto final | 20 | 0.824 | 0.847 | −0.022 [−0.045, 0.000] |
| MNIST dividido, tasa única | acierto final | 20 | 0.863 | 0.870 | −0.007 [−0.021, 0.007] |
| MNIST dividido, tasa única | acierto en línea | 20 | 0.878 | 0.887 | **−0.009 [−0.011, −0.008]** |

**Por qué lleva el repaso.** En los mundos con acción no mejora ninguna medida demostrada contra `entera` y gasta más. En los bancos, donde no hay acción ni ramas que protejan, es lo único que evita olvidar: sin él, 0.303 y 0.272 en el MNIST dividido (`version05_criterios.json`). Con ramas en toda la red no se puede dormir, porque el
sueño cambiaría la rama abierta.

**Lo que se le suma en la 0.5.0**, medido aparte: practicar mientras mejore, y seguir en una copia de lo último que aprendió cuando busca y no encuentra (`entera_got_mej`, rama `agent/mellizas`). Semillas nuevas, IC 97.5 %; positivo es a favor.

| Mundo | Medida | Pares | Con las dos | 0.4.0 | Contra la 0.4.0 | Contra la forma de la tabla de arriba |
|---|---|---|---|---|---|---|
| Acrobot suelto | retorno final | 100 | | | −2.8 [−7.7, 2.0] | **+10.9 [6.6, 15.3]** |
| Secuencia | pasos en dominar las cinco | 300 | **53 560** | 62 030 | +8 467 [5 074, 11 860] | −148 [−2 848, 2 552] |
| Secuencia | lo que sabe al final | 300 | **0.932** | 0.897 | +0.035 [0.023, 0.048] | +0.002 [−0.005, 0.009] |
| Secuencia | CartPole después de aprender otros | 300 | **0.986** | 0.028 | | +0.010 [0.004, 0.015] |
| Secuencia | gasto de aprender | 300 | **52.3** | 64.5 | +12.2 [10.7, 13.7] | **−4.8 [−6.1, −3.5]** |
| Secuencia | visitas a CartPole | 300 | | | | **−0.020 [−0.031, −0.010]** |
| W4 | vida | 600 | | | −21 [−233, 191] | |
| W4 | anticipación | 600 | | | −0.0057 | |
| Quietud en CartPole | acierto | 100 | 0.993 | 0.996 | **−0.0031 [−0.0050, −0.0013]** | +0.0003 [−0.0009, 0.0015] |
| Atrapar suelto | acierto final | 100 | 0.964 | 0.985 | **−0.020 [−0.023, −0.017]** | 0, vidas idénticas |
| MNIST dividido después de Pong, sin energía | acierto final | 20 | 0.936 | 0.934 | +0.002 [−0.021, 0.026] | |
| MNIST dividido después de Pong, sin energía | primeras 20 al volver a Pong | 20 | **0.997** | 0.770 | +0.227 [0.064, 0.391] | |
| MNIST dividido después de Pong, sin energía | primeras 50 al volver al banco | 20 | 0.921 | 0.951 | **−0.030 [−0.057, −0.003]** | |

Con ellas ya no se demuestra la pérdida de Acrobot ni la de vida en W4. A cambio gasta más y acierta menos al volver a CartPole.

- **Atrapar suelto pierde, y no viene de estas dos piezas:** la forma de la tabla de arriba da las mismas vidas. En la tanda anterior, con otras semillas, la media no lo mostraba, 0.965 contra 0.961, pero la pérdida ya estaba: la red entera quedaba abajo en 79 de 100 vidas,
  con mediana −0.014. La tapaban 8 vidas en que la 0.4.0 terminó por debajo de 0.9, cuatro de ellas por debajo de 0.6; a la red entera le pasó en una. En la tanda nueva no le pasó a ninguna de las dos y pierde en 94 de 100. Diez vidas de las dos tandas, repetidas con el mismo código, dan idéntico.
  **La vida típica acierta unas dos centésimas menos.** Que la red entera falle menos veces, 1 de 200 contra 8 de 200, se vio al mirar y queda por confirmar.
- **Las tres filas del MNIST dividido son de la pieza del reposo**, que también entra: sin evidencia no se declara conforme ([6.36](#636-una-vida-de-desafíos-olvidar-descansar-y-recordar-antes-de-aprender)). Cuesta al volver al banco: las primeras 50 imágenes. En las primeras 200 ya no se distinguen (+0.001 [−0.011, 0.012]). En los mundos con energía no actúa.

**¿Arranca desde el que más se le parece?** No, y en estas familias no hace falta. Al llegar a Pong en otras líneas, `entera` copia de CartPole, lo que estaba abierto, en 76 de 100 vidas, y de atrapar en 23. Sin símbolo, 70 y 24. Tarda lo mismo venga de donde venga: 8 460 y 8 450 pasos, y
9 150 y 8 980. **Lectura propuesta: lo que transfiere viaja en cómo el actor lee el marco, que pasa de copia en copia.** No está aislado: estos juegos piden lo mismo ante la misma coordenada, ir hacia la cosa, así que no pueden distinguir eso de elegir bien.

**Lo más flojo: conservar dos mundos que se ven iguales.** Diagnóstico con 24 vidas de diseño: atrapar, su espejo y atrapar de nuevo, y al final cada rama examinada sola. Al final sabe atrapar 0.86 y el espejo 0.43; los recuerdos con soltar, 0.97 y 0.58.

| Qué pasa con el espejo, vidas de 24 | `entera` | Recuerdos con soltar |
|---|---|---|
| Acierta | 7 | 13 |
| Una rama lo sabe y la red no la prueba | 10 | 8 |
| Ninguna rama lo sabe ya | 7 | 3 |

- **Elige mal.** Solo prueba las ramas que se guardaron viendo algo como lo de ahora. Lo que se ve depende de cómo se juega: quien falla no ve lo que veía quien jugaba bien.
- **La rama se arruina.** En ninguna de las 24 vidas una rama de atrapar o de su espejo llega a «alcanza». Queda a medias, y a una rama a medias se le sigue aprendiendo encima.
- **Comprobado interviniendo**, con un prototipo solo en Rust (rama `agent/entera-diag`). Probar también las que se ven igual que la que falló, y dejar como estaba la que servía y de golpe pierde, sube el espejo a 0.83 y atrapar a 0.96. Pero atrasa la secuencia unos 16 700 pasos,
  porque en el Pong alto perder es lo normal. Pidiendo una caída mayor la secuencia no se atrasa (+370 ± 7 300 pasos, 24 vidas), atrapar queda en 0.96 y el espejo en 0.64, sin demostrar. Se ajustó en las mismas vidas y lleva un número puesto a mano: no entra sin otra vuelta.

**¿Elige qué experiencia sirve? No: usa la última.** Criterios en `experiments/elegir_criterios.json`, subidos antes de medir (9a2eddf3, rama `agent/elegir`). Dos pasados que piden lo contrario ante la misma coordenada, sin símbolo: atrapar, terminar debajo de lo que cae, y esquivar, terminar a dos columnas o más. Se ven exactamente
igual. Cada uno se aprende en sus propias líneas, y después llega un tercero en líneas nuevas que pide una de las dos cosas. 100 semillas nuevas.

| Acierto en los primeros 100 intentos del tercero | Recién nacida | Solo la que ayuda (techo) | Ayuda y fue la última | Estorba y fue la última | Solo la que estorba (piso) |
|---|---|---|---|---|---|
| Pide atrapar | 0.30 | 0.37 | 0.29 | **0.12** | 0.10 |
| Pide esquivar | 0.69 | 0.84 | 0.82 | **0.51** | 0.36 |

- **El orden decide:** +0.177 [0.139, 0.215] y +0.306 [0.252, 0.360] a favor de que la que ayuda sea la última.
- **Con lo último en contra le va peor que a la que no vivió nada.** Antes de la primera racha buena falla 105 y 57 veces; la recién nacida, 45 y 22.
- **Sin marco, o con coordenadas sorteadas, techo y piso no se separan** en ninguna red menos una, por 0.03: la experiencia no llega al tercero, ni para bien ni para mal. El marco es lo que transfiere, y transfiere también lo que no sirve.
- **Pieza en piloto, fuera de la 0.5.0** (`agent/elige`, solo en Rust, 40 vidas de diseño): mientras pierde, entre un cobro y el siguiente actúa una sola experiencia guardada, leída en el marco; sigue la que cobra, y la que pierde cinco veces seguidas queda afuera. Con lo último en contra pasa de 0.11 a 0.29 en atrapar y de 0.51 a 0.65 en esquivar, y con
  lo último a favor no pierde. **Todavía no elige:** eso sería quedar por encima de la recién nacida gracias a la que ayuda, aunque no sea la última. Con 0.29 contra 0.30 en atrapar y 0.65 contra 0.68 en esquivar, por ahora solo deja de perjudicar. Descartar a cada una según lo que acertaba cuando se guardó anda peor: con otra apariencia, la que sirve también falla al principio, y se la descarta.

**El marco se apaga después de CartPole.** Diagnóstico, 22 vidas de diseño. Dos líneas que alguna vez se encendieron juntas dejan de contar como lugares de una misma cosa. CartPole enciende muchas a la vez, en las mismas líneas que después usa Pong, y desde ahí el marco no ubica nada: por eso la secuencia no mejoraba. Si al abrir otra rama se olvida
qué líneas se encendieron juntas, el acierto en toda la vida sube +0.016 ± 0.011, lo que sabe al final +0.023 ± 0.018 y el gasto baja 4.2 ± 2.3 (IC 95 %). No está en la 0.5.0.

**Confirmado con semillas nuevas** (`separa`; `experiments/turnos_criterios.json`, vidas en `results/turnos`, IC 97.5 %). En la secuencia, 200 pares: 9 069 pasos menos [5 802, 12 340], acierto en la vida +0.018 [0.014, 0.022] y 5.1 menos de gasto [3.6, 6.6]. En las dos familias, los juegos sueltos y las dos quietudes, 100 pares cada uno, no daña ninguna medida
que decide. En la calle y en cuatro de las cinco medidas del espejo no hay diferencia demostrada, y tampoco alcanza para descartar un daño. Al llegar a atrapar en otras líneas habiendo vivido solo atrapar pierde 0.036 [0.012, 0.060].

**Los turnos, confirmados en su primera forma: lo que estorba deja de estorbar, y no elige** (100 pares, sobre la 0.5.0 con `separa`). Con la que estorba última, contra la recién nacida: atrapar +0.002 [−0.032, 0.035] y esquivar −0.010 [−0.037, 0.018]; sin turnos, −0.182 y −0.311. En el espejo sabe más al final, +0.181 [0.093, 0.268]. **Costo:** 3 550
pasos más en la secuencia [189, 6 911]. Por ese costo no entra así.

**Lo que frenaba era ubicarse** (`agent/onda`, condición `v06_mapa`; diseño con ± error estándar, salvo donde dice confirmado). Con el mapa de las líneas nuevas dado, y nada de qué hacer, quien vivió atrapar acierta 0.90 en los primeros 20 intentos y la recién nacida 0.28 (30 vidas, sobre la 0.6.0 en medición). Sin él tarda decenas de intentos en ubicarlas. Cuatro
piezas, apagadas, en los dos motores y con tests en `tests/test_turnos.py`:

- **La onda** (`marco_onda=8`). Emparejar de a dos líneas se difunde despacio. Después de cada paso la actividad sigue sola por las vecinas que ya conoce y acomoda la fila. Solo pasa por donde el acto contrario se vuelve, así el salto con que empieza otro intento no cuenta como vecindad.
- **Averiguar** (`averigua=12`). Una línea sin ubicar valía 0, y 0 también es «la tengo encima»: quien sabe atrapar se quedaba quieto, y quieto no la ubicaba nunca. Ahora el acto del que no se sabe a dónde lleva recibe un empujón que se gasta con los intentos. La que ya sabía atrapar pasa de 0.353 ± 0.018 a 0.507 ± 0.024, y la recién nacida de 0.437 a 0.507.
- **Turnos solo en lo que no reconoce** (`turnos="nuevo"`), y **lo propio que ya cobró cinco veces seguidas no se pone en duda** hasta abrir otra rama. Sin esto último, en el Pong que evoluciona una racha mala por dificultad abría la búsqueda en 27 de 30 vidas y en 25 terminaba borrando lo que leía del marco; bajaba 1.00 ± 0.34 niveles.

**Confirmado: elige en uno de los tres juegos** (`experiments/mapa_criterios.json`, subido antes de medir, 5c130b52; vidas en `results/mapa`; 200 pares, IC 97.5 %, sobre la 0.6.0 en su confirmación). Con las dos experiencias vividas y la que estorba última, primeros 100 intentos:

| Tercer juego, en líneas nuevas | Recién nacida | Solo la que ayuda | Estorba última | Estorba última contra recién nacida | Lo mismo en la 0.6.0, sin las piezas |
|---|---|---|---|---|---|
| Esquivar | 0.840 | 0.961 | **0.886** | **+0.046 [0.034, 0.057]: elige** | −0.217 [−0.236, −0.197] |
| Atrapar | 0.512 | 0.569 | 0.523 | +0.011 [−0.019, 0.040]: no se demuestra | −0.200 [−0.219, −0.182] |
| Pong | 0.832 | 0.927 | 0.816 | −0.015 [−0.039, 0.008]: no elige | −0.269 [−0.290, −0.249] |

- **No se puede decir «elige» a secas.** Por la regla escrita hacía falta que eligiera en los tres, porque en los tres la que ayuda le gana a la recién nacida. En diseño se había dicho que atrapar no lo medía; con 200 pares sí lo mide, con poco margen (+0.056 [0.027, 0.085]).
- **Dónde se pierde en Pong.** Hasta la primera racha de cinco aciertos pasan 18 intentos (mediana) con la que estorba última, 7 con solo la que ayuda y 20 en la recién nacida. En los primeros 100 falla 11 veces más que con solo la que ayuda, casi todas al principio: entre el intento 11 y el 20 acierta 0.57 contra 0.89. En 8 de las 200 vidas nunca abre una copia para aprender, y esas
  aciertan 0.60. Las vidas guardadas no dicen qué experiencia actuaba en cada intento.
- **Lo que estorba deja de estorbar en los tres**, y con las piezas todas aciertan más desde el principio. La recién nacida sube 0.181 en atrapar, 0.128 en esquivar y 0.107 en Pong.

**Elegía bien, pero tarde: no notaba que era otro juego** (diseño, sin confirmar; ± error estándar). Con los turnos anotados intento por intento en Pong, 30 vidas, la red adopta atrapar en 26 y desde ahí acierta casi siempre, pero en el intento 23 (mediana). Antes gasta unos 5 siguiendo con lo último, y un cuarto de los primeros 20 probando guardadas enteras
que nunca vieron esas líneas y a prueba no aprenden. En 8 de las 200 vidas confirmadas no lo nota nunca.

- **La pieza** (`nunca_visto=True`, condición `v06_nunca`, apagada, en los dos motores y con tests). Si pasa el doble de lo que suele pasar entre dos consecuencias sin ver ninguna línea que haya visto en esa rama, es otra situación: abre una copia y no prueba las guardadas que tampoco las vieron. No lleva un número propio: el intervalo es el que ya aprende el horizonte y el doble,
  el de la sequía. En 40 semillas da lo mismo que un umbral fijo de 20 o de 40 pasos.
- **Con ella elige en los tres.** Con la que estorba última, contra la recién nacida, 40 semillas: atrapar +0.099 ± 0.025, esquivar +0.066 ± 0.008 y Pong +0.100 ± 0.023. Con otras 40 y el umbral de 20: +0.113, +0.044 y +0.088; sin la señal, en esas mismas, +0.002, +0.032 y −0.051. Las 8 vidas que no lo notaban pasan de 0.60 a 0.90 con el umbral de 20.
- **Sin falsos avisos en 270 vidas.** En W4 con sus reglas nuevas, el Pong que evoluciona, la secuencia, el espejo, la calle, CartPole y atrapar sueltos, 30 vidas cada uno, la vida es idéntica con y sin la pieza. En las familias avisa 5 veces en 60 vidas, las cinco después del cambio real de líneas; en las otras ya lo había notado de otra forma.
- **Qué hace falta para qué.** Para elegir hacen falta los turnos: con la señal y sin ellos, −0.119, −0.283 y −0.171. Para acelerar alcanzan la onda y averiguar (`v06_ubica`), 30 pares contra la 0.6.0 medida: familia sin símbolo +3 574 ± 1 250 pasos, contra +4 073 ± 1 140 de la forma entera; con símbolo, +1 533 ± 787 y +1 660 ± 772; dominar el espejo, +706 ± 315 y +821 ± 320.
  Al volver a atrapar después del espejo, las dos solas aciertan más que la forma entera: +0.318 ± 0.075 y +0.134 ± 0.060.

**Tres señales de «lo que sé no alcanza acá», cada una en su línea de trabajo.** No están unificadas. Lo que ve cada una y las otras no:

| Señal | Ve | No puede ver |
|---|---|---|
| Nunca vi nada de esto (`nunca_visto`) | un juego dibujado en otras líneas, antes de fallar | lo que se ve igual y cambió: el espejo, las reglas nuevas de W4 |
| Anticipo mucho peor que siempre (en estudio, W4) | reglas nuevas con la misma apariencia | lo que no tiene símbolo que anticipar |
| Mis actos hacen otra cosa (en estudio, `agent/iguales`) | actos cambiados con la misma apariencia, y sin símbolo | un cambio que no toca lo que hacen los actos |

Ninguna de las tres ve un cambio de meta con todo lo demás igual, como atrapar y esquivar en las mismas líneas: ahí solo avisa el resultado. La tabla sale de cómo está hecha cada señal; solo la primera fila está medida acá.

**El costo y lo que acelera, confirmado: doce mundos contra la 0.6.0 tal como fue medida** (IC 97.5 %, positivo es a favor). Esa 0.6.0 no se adopta, porque en W4 vive menos y muere más que la 0.5.0. **Esto no describe a la próxima red:** cuando se sepa la base corregida se decide qué se repite.

| Mundo | Medida | Pares | Con las piezas | 0.6.0 medida | Diferencia |
|---|---|---|---|---|---|
| Familia, con símbolo | pasos en dominar los tres | 100 | **13 840** | 15 310 | +1 476 [560, 2 393] |
| Familia, con símbolo | primeros 100 del tercero | 100 | **0.925** | 0.894 | +0.032 [0.013, 0.051] |
| Familia, sin símbolo | pasos en dominar los tres | 100 | **15 240** | 16 560 | +1 323 [126, 2 521] |
| Familia, sin símbolo | primeros 100 del tercero | 100 | **0.925** | 0.858 | +0.067 [0.045, 0.088] |
| Espejo | pasos en dominarlo | 100 | **1 568** | 2 302 | +734 [528, 940] |
| Espejo | primeros 40 al volver a atrapar | 100 | **0.462** | 0.333 | +0.129 [0.037, 0.220] |
| Espejo | lo que sabe de él al final | 100 | 0.593 | 0.510 | +0.083 [−0.034, 0.201] |
| Secuencia | acierto en toda la vida | 200 | **0.896** | 0.890 | +0.006 [0.001, 0.011] |
| Secuencia | gasto de aprender | 200 | **39.0** | 41.5 | +2.4 [0.9, 3.9] |
| Secuencia | pasos en dominar las cinco | 200 | 33 540 | 35 710 | +2 176 [−476, 4 829] |
| Atrapar suelto | acierto en toda la vida | 100 | **0.979** | 0.947 | +0.032 [0.028, 0.035] |
| Acrobot suelto | retorno de toda la vida | 100 | −125.1 | −117.3 | **−7.8 [−14.6, −1.1]** |
| Acrobot suelto | retorno final | 100 | −109.0 | −102.6 | −6.4 [−13.0, 0.2] |
| CartPole suelto | retorno de toda la vida | 200 | 476.2 | 478.1 | −1.9 [−3.8, 0.0] |
| Pong que evoluciona | nivel | 200 | 17.02 | 17.14 | −0.12 [−0.42, 0.18] |
| MountainCar suelto | retorno final | 100 | −135.1 | −135.2 | +0.1 [−2.7, 3.0] |
| Calle | pasos en dominar el cruce | 100 | 5 552 | 5 414 | −138 [−372, 96] |
| Quietud en Pong y en CartPole | acierto | 40 y 40 | 0.9995 y 0.996 | 0.9999 y 0.995 | sin diferencia demostrada |

- **Una pérdida demostrada: Acrobot. Un control da un indicio, sin cerrar, de que no es de las piezas** (± error estándar; esas 100 y 100 frescas). La vida típica casi no cambia: el retorno final mediano es −98.9 contra −98.1. Lo que pesa son vidas trabadas, que terminan peor que −130: 29 de 200 contra 16. Sin averiguar, las 100 vidas son idénticas a
  la 0.6.0; sin la onda, idénticas a la forma entera: ahí solo actúa averiguar. **Pero un empujón de control de 0.05 en lugar de 12, que solo desvía la vida, pierde lo mismo:** 32 trabadas y −5.6 ± 2.3 en toda la vida, igual que las piezas (−5.6 ± 2.0). En otras 140 semillas la 0.6.0 se traba en 20, el 14 %, como las piezas acá. La 0.5.0, en 2 de 100: trabarse es de la 0.6.0.
  Quedan dos lecturas: que a la 0.6.0 le tocaran semillas buenas, o que en Acrobot cualquier desvío trabe más. Se separan con semillas nuevas sobre la base corregida, y la pérdida queda como se midió. Practicar con más azar y premiar por llegar antes (`varia=3`, `prisa=2`, rama `agent/camino-corto`) las baja con las piezas de 29 a 13 de 200, y sin ellas de 16 a 7. En CartPole la pérdida que se veía en diseño, 5.1 ± 1.7, queda en 1.9, sin demostrar.
- **En W4 las piezas no existen:** el cuerpo no tiene actos opuestos y no hay marco. Diez vidas dan idéntico con y sin ellas sobre la 0.6.0, y cinco sobre la 0.5.0. No arreglan ni agravan lo que pierde ahí la 0.6.0.
- **No sirvió:** subir la tasa del marco, o bajarla según cuántas veces vio la línea; actuar con menos hábito mientras no ubica; callar la línea que no encaja con sus vecinas, que hunde lo que sabe del espejo al final (−0.345 ± 0.068); acomodar la fila entera en cada paso; poner el cero en el medio de la fila, que ayuda igual a la recién nacida; que todas las
  experiencias opinen en cada intento, o que actúe el promedio de todas.
- **Tampoco era** el período crítico ni la pérdida de plasticidad en las ocultas: sin símbolo la corteza no aprende, y reponerlos no cambia nada. Era el actor.
- **De dónde viene la idea.** Antes de abrir los ojos la retina genera ondas propias, y cómo se propagan, más que cuánta actividad hay, importa para refinar los mapas ([Xu et al. 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4697738)). Un modelo de hipocampo y corteza entorrinal arma el mapa métrico propagando distancias locales
  sin moverse, en los repasos ([Evans y Burgess 2019](https://papers.neurips.cc/paper_files/paper/2019/file/aa68c75c4a77c87f97fb686b2f068676-Paper.pdf)). Son analogías: ninguno de los dos pide que el paso se deshaga con el acto contrario.

**Limitaciones.** Los juegos de las familias son parecidos y el cuerpo dice qué actos se oponen. Falta Breakout. Las familias, el espejo, la calle y Pong se midieron con `entera_got`, sin las piezas que se le suman. La red vigente al preinscribir era la 0.3.0; al leer, la 0.4.0: se informan las dos.

### 6.43 Hacia la 0.6.0: el paquete que ganó casi todo y perdió en supervivencia

**Cuatro piezas juntas sobre la 0.5.0 dominan antes y sostienen lo que aprenden en casi todos los mundos, y mueren más en W4. No se adoptaron: la versión vigente es la 0.5.0.** Desde entonces entran por escalones (regla 14 de [2.5](../README.md#25-plan-de-investigación-por-etapas)). El primero, horizonte y repaso, ya pasó W4. Criterios subidos antes de medir en
`experiments/conjunta_criterios.json`, banco en `experiments/exp_conjunta.py` y vidas en `results/conjunta/`, los tres en la rama `agent/w4-riesgo`. Metadato: 2026-12-28.

**El paquete.** Premio por acertar más de lo que venía acertando ([6.42](#642-el-resultado-del-propio-desafío-como-premio)); horizonte que sale de su experiencia y repaso hacia atrás del camino que funcionó ([6.37](#637-capas-que-pagan-la-vuelta-del-error-que-aprende)); azar que baja cuanto menos falla, con la cuenta de cada rama; y un arreglo del marco, `separa`.

**Ganancias y pérdidas contra la 0.5.0.** Semillas nuevas, 77000 a 78699, IC del 97.5 %. La diferencia es el paquete menos la 0.5.0; en negrita, el lado que gana de forma demostrada.

| Mundo | Medida | Pares | Paquete | 0.5.0 | Diferencia |
|---|---|---|---|---|---|
| Secuencia | pasos en dominar las cinco | 200 | **35 430** | 53 720 | −18 300 [−21 600, −15 000] |
| Secuencia | acierto en las visitas | 200 | **0.951** | 0.924 | +0.028 [0.022, 0.034] |
| Secuencia | lo que sabe al final | 200 | **0.955** | 0.935 | +0.020 [0.013, 0.027] |
| Familia, sin símbolo | pasos en dominar los tres | 200 | **17 350** | 31 370 | −14 000 [−15 700, −12 400] |
| Familia, sin símbolo | lo que sabe al final | 200 | **0.934** | 0.841 | +0.093 [0.073, 0.114] |
| Familia, con símbolo | pasos en dominar los tres | 100 | **15 900** | 19 680 | −3 780 [−5 770, −1 780] |
| Familia del espejo, sin símbolo | pasos en dominar los tres | 100 | **15 690** | 17 920 | −2 230 [−4 200, −260] |
| CartPole | pasos en dominar | 100 | **12 300** | 35 870 | −23 600 [−26 300, −20 800] |
| CartPole | terminan sin caerse | 100 | **85 %** | 3 % | +82 puntos [73, 91] |
| MountainCar | pasos en dominar | 100 | **11 700** | 93 310 | −81 600 [−85 000, −78 200] |
| MountainCar | terminan llegando siempre | 100 | **92 %** | 6 % | +86 puntos [77, 95] |
| Montaña lenta | pasos en dominar, tope 400 000 | 40 | **31 800** | 400 000 | −368 000 [−375 000, −362 000] |
| Montaña lenta | la dominan | 40 | **40** | 0 | +100 puntos |
| Pong que evoluciona | nivel | 200 | **17.04** | 16.20 | +0.83 [0.55, 1.11] |
| Pong, dificultad fija | pasos en dominar | 200 | **11 020** | 14 500 | −3 470 [−4 430, −2 520] |
| Atrapar | terminan sin fallar | 100 | **70 %** | 0 % | +70 puntos [60, 80] |
| Acrobot | pasos en dominar | 100 | **4 860** | 12 370 | −7 510 [−8 770, −6 250] |
| Quietud en Pong | gasto de aprender | 40 | **4.9e−7** | 2.3e−5 | −2.3e−5 [−3.7e−5, −8.1e−6] |
| Quietud en CartPole | terminan sin fallar | 40 | **93 %** | 33 % | +60 puntos [42, 78] |
| Calle | pasos en dominar el cruce | 100 | 5 730 | 6 070 | −340 [−1 020, 340] |
| **W4, supervivencia** | **pasos vividos, de 30 000** | 200 | 25 530 | **29 780** | **−4 240 [−5 590, −2 900]** |
| **W4, supervivencia** | **mueren antes de terminar** | 200 | 49 | **6** | **+21.5 puntos** |
| **W4, supervivencia** | **anticipación** | 200 | 0.951 | **0.962** | **−0.011 [−0.015, −0.006]** |
| **Acrobot** | **largo del camino final, en pasos** | 100 | 106.7 | **96.3** | **+10.4 [4.6, 16.2]** |
| **Acrobot** | **terminan llegando siempre** | 100 | 92 % | **100 %** | **−8 puntos [−14, −2]** |
| **Acrobot** | **acierto final** | 100 | 0.9996 | **1.0000** | **−0.0004 [−0.0008, −0.0001]** |
| **Pong que evoluciona** | **energía al final** | 200 | −2.79 | **−1.16** | **−1.63 [−3.18, −0.09]** |

**Qué pone cada pieza:** el paquete contra el paquete menos una, mismas semillas, fuera de W4.

| Pieza | Qué se pierde sin ella | Qué cuesta tenerla |
|---|---|---|
| Premio | secuencia, 2 970 pasos [220, 5 720]; CartPole, 2 870; MountainCar, 3 670; atrapar, 70 % terminan sin fallar contra 41 % | nada demostrado. El nivel de Pong, que también se le pedía, no se demuestra: +0.32 [−0.01, 0.65] |
| Horizonte | MountainCar, 39 200 pasos [34 600, 43 800], y terminan llegando siempre 74 % en lugar de 92 % | CartPole, 2 350 pasos [1 390, 3 310]; en MountainCar el camino final es 10 pasos más largo [6, 15]; en la secuencia, 62 % de visitas sin fallar contra 63 % |
| Repaso | MountainCar, 23 000 pasos [17 400, 28 500]; Acrobot, 26 500 [12 400, 40 700], y 16 de 100 vidas terminan sin llegar | Pong, 750 pasos [180, 1 320]; en MountainCar el camino final es 6 pasos más largo [2, 10] |
| Azar que baja | CartPole, 85 % terminan sin caerse contra 13 %; secuencia, 5 660 pasos [2 730, 8 580]; familia sin símbolo, 6 410 [5 480, 7 350]; Pong, 0.36 niveles [0.04, 0.67] | en la familia con símbolo sabe menos al final, 0.941 contra 0.975 (−0.034 [−0.056, −0.012]) |

**Por qué muere más en W4.** Diagnóstico sobre 100 a 200 semillas ya vistas; ordena causas, no confirma.

- **El premio es lo que más daña.** Sin él mueren 9 de 100 en lugar de 24, y agregado solo a la 0.5.0 mueren 15 contra 3. En W4 lo ganado se cobra de a poco durante muchos pasos: el premio cuenta un acierto en cada uno y la red aprende a repetir la apuesta.
- **El azar que baja, junto con el horizonte largo,** la deja fija en lo que hace. Horizonte y repaso solos, 4 de 200; horizonte y azar, 22 de 200.
- **La mayoría de las muertes empieza con reglas nuevas.** En la segunda candidata, 19 de 21. En los primeros 100 pasos de esa última estación apuesta el 13.5 % de los pasos y erra 0.48 por apuesta; la 0.5.0, ante reglas nuevas, 5.4 % y 0.30. El grupo está elegido por haber muerto: no prueba que apostar de más sea la causa.

**Segunda candidata, sin premio y con el azar que no baja cuando falta energía: no pasó.** 600 pares nuevos en W4: mueren 21 contra 6 (+2.5 puntos [0.6, 4.4]) y vive 240 pasos menos [20, 459]. Había dado 3 de 200 en las semillas con que se la eligió entre unas 20 formas: esa cifra era en parte suerte. La 0.5.0 también tuvo ahí una tanda buena, 1 % contra
2.5 % en 6 000 vidas; por eso esta pieza se vuelve a medir con miles de pares.

**Escalón 1, horizonte y repaso: pasó W4.** Preinscrito, 6 000 pares nuevos, semillas 120000 a 125999, IC del 97.5 %.

| W4 | 0.5.0 | Con horizonte y repaso | Diferencia |
|---|---|---|---|
| Mueren antes de terminar | 152 (2.53 %) | 161 (2.68 %) | +0.15 puntos [−0.49, 0.79] |
| Mueren antes de los 10 000 pasos | 18 | 27 | +0.15 puntos [−0.10, 0.40] |
| Pasos vividos | 29 732 | 29 708 | −24 [−107, 59] |
| Gasto de aprender | 0.000894 | 0.000898 | +0.4 %, demostrado |

- **Cumple las tres condiciones escritas:** no muere más de forma demostrada, el lado malo del intervalo no pasa de 1 punto, y no pierde vida ni muere antes de forma demostrada. Las muertes tempranas apuntan para el lado malo, sin demostrarse.
- **En medición:** los otros trece mundos, con cada pieza sola y las dos juntas. Hasta que cierren no hay veredicto.
- **Costo conocido:** en Acrobot, 12 de 100 vidas de diseño quedan trabadas en un camino mediocre, contra 2 de la 0.5.0. Las trabadas no encuentran nunca el camino corto. Practicar con más variaciones y valorar llegar antes las reduce en diseño; no está confirmado.

**Escalón 2, el azar que baja.** Que vuelva a subir cuando la red anticipa peor que antes no sirvió en ninguna de tres formas: mueren 23, 39 y 56 de 600, contra 14 sin bajarlo.

**Notar que los actos cambiaron de efecto** (rama `agent/actos`; diseño, 20 pares, IC del 97.5 %; sin confirmar). La red aprende qué hace cada acto en cada lugar; si uno empieza a hacer lo que hacía otro, cambia cuál usa. Aciertos en los primeros 40 intentos después del cambio, sobre la 0.5.0: con izquierda y derecha invertidas, 0.17 → 0.94 (±0.04);
con tres actos rotados, 0.06 → 0.85 (±0.11); con dos permutados, 0.15 → 0.85 (±0.15). Con un acto muerto o de doble efecto no cambia nada. En Pong con los mandos invertidos no lo nota en ninguna de 10 vidas.

**Limitaciones.** Falta Breakout. Las medidas son muchas y alguna diferencia chica puede salir por azar. Todo se midió a escala chica, con dos ocultas de 32 unidades.

### 6.42 El resultado del propio desafío como premio

**A la red que ahorra, acertar casi no la premia** ([6.38](#638-qué-es-necesario-auditoría-del-default)): el premio del actor es lo que baja el hambre. Acá se agrega un premio que sale del propio resultado. **Premiar acertar más de lo que venía
acertando gana, y premiar cada cobro aunque no haya hambre daña.** Es una etapa que ordena, con 60 vidas por brazo; no confirma. La pieza está apagada, con tests (`senales.Logro`, `logro=dict(contra=2.0)`), igual en Python y en Rust. Criterios en
`experiments/logro_criterios.json`; banco en `experiments/exp_logro.py`; resultados en `results/logro/`. Metadato: 2026-12-28.

**Qué siente.** Ningún mundo avisa que se acertó. La red lee su energía y su gasto: cobró, recibió un golpe, o gastó sin cobrar el doble de lo que está en juego. El resultado u es lo cobrado o lo perdido sobre lo que está en juego, sin unidades. Con la reserva llena el
mundo recorta el pago: sabe que cobró, porque gastó y la energía no bajó, y no cuánto; lo valúa como lo último que recuerda. No siente que un intento terminó: en MountainCar y Acrobot, quedarse sin tiempo es solo no cobrar.

**Tres formas.** *Piso*: cobrar premia por lo menos a u. *Contra*: suma b (u − m), con m la media de los últimos resultados; se apaga al dominar y vuelve si falla. *Ambas*.

**Lo que se leyó antes** (regla 7 de [2.5](../README.md#25-plan-de-investigación-por-etapas)).

- **A favor.** Al saciarse, la dopamina ante la comida baja en el estriado ventral y el dorsomedial, y no en el dorsolateral, el ventrolateral ni la cola
  ([figura 3, 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9171911/figure/fig03)). En pájaros cantores codifica el error contra una vara interna, sin comida de por medio
  ([Gadagkar et al. 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC5464363)). Entre varias señales propias, sirve más la que está atada a la competencia
  ([Santucci et al. 2013](https://pmc.ncbi.nlm.nih.gov/articles/PMC3824099)).
- **En contra.** La dopamina mesolímbica sí sigue el estado ([Papageorgiou et al. 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC4835543)). Y restar una sola media alcanza para una tarea: con varias hace falta un crítico que prediga lo esperado
  en cada una ([Frémaux et al. 2010](https://pmc.ncbi.nlm.nih.gov/articles/PMC6634722)). Por eso la predicción escrita era que en la secuencia ganaba el piso. **Quedó refutada.**

**Etapa 1,** sobre la 0.4.0, 60 vidas por brazo (20 en las quietudes). El horizonte es el descuento γ. Los pesos salieron de un piloto de 8 vidas.

| | 0.4.0, γ 0.97 | γ 0.99 | γ 0.97 y contra | **γ 0.99 y contra** | γ 0.99 y piso |
|---|---|---|---|---|---|
| Secuencia: pasos hasta dominar las cinco fases | 58 430 | 54 240 | 50 990 | **45 150** | 59 230 |
| Secuencia: acierto en las visitas | 0.900 | **0.925** | 0.878 | 0.891 | 0.869 |
| Calle: pasos hasta volver a dominar | 9 796 | 7 457 | 7 843 | **5 920** | 7 585 |
| CartPole: pasos hasta dominar / falla después | 35 580 / 40 % | 30 860 / 27 % | 30 160 / 33 % | **25 390 / 19 %** | 41 680 / 75 % |
| MountainCar: terminan sin fallar | 5 de 60 | **56 de 60** | 5 de 60 | **56 de 60** | 55 de 60 |
| Pong que evoluciona: nivel | 15.0 | 15.3 | 15.9 | **16.1** | 15.8 |
| Atrapar: acierto final | 0.980 | 0.952 | **0.997** | 0.978 | 0.979 |

- **El horizonte y el premio hacen cosas distintas.** El horizonte arregla MountainCar solo. El premio, sobre la red que ya tiene γ 0.99, suma en la secuencia (−9 090 pasos [−14 500, −3 670]), en CartPole (−5 480 [−9 750, −1 200]) y en Pong
  (+0.82 niveles [0.29, 1.34]).
- **Juntos contra la 0.4.0:** secuencia −13 300 pasos [−19 200, −7 350]; CartPole −10 200 [−14 100, −6 300]; Pong +1.10 niveles [0.53, 1.68]; volver a la calle −3 900 [−6 500, −1 300]. En Acrobot ninguna falla.
- **En contra: retiene menos.** En las visitas acierta 0.035 menos que con el horizonte solo [0.017, 0.052], y empata con la 0.4.0.
- **Aprender no se apaga.** En la quietud de Pong gasta en aprender 42 % más que con el horizonte solo, demostrado, y 18 % más que la 0.4.0, sin demostrar. Ningún brazo baja a casi cero: eso lo hace la suficiencia y no el premio.
- **El piso daña.** Con γ 0.99 dominan CartPole 22 de 60 vidas, contra 52; con peso 6 y γ 0.97 bajan las visitas 0.127 [0.097, 0.157]. Premiar siempre lo mismo no distingue mejorar de repetir.
- **Alcance.** Son ocho brazos y muchas medidas: alguna diferencia sale por azar. La etapa que confirmaba sobre la 0.4.0 se reemplazó por la red conjunta, donde el premio convive con la suficiencia, los recuerdos y el horizonte aprendido.

**Lo que sabe y lo que el azar tapa.** Al terminar la vida, una copia congelada juega en un mundo nuevo, con su azar y eligiendo siempre lo mejor. 60 vidas por brazo (enmiendas 1 y 3 de los criterios). La fracción de aciertos, sin azar / con azar:

| | γ 0.97 | γ 0.99 | γ 0.97 y contra | γ 0.99 y contra | γ 0.99 y piso |
|---|---|---|---|---|---|
| CartPole | 0.998 / 0.754 | 0.999 / 0.835 | 1.000 / 0.835 | 0.995 / **0.869** | 0.928 / 0.530 |
| MountainCar | 0.493 / 0.518 | **1.000 / 1.000** | 0.503 / 0.550 | 0.999 / 0.999 | |
| Pong | 0.995 / 0.994 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | |

- **En CartPole la 0.4.0 ya sabe:** se cae por el azar con que elige. El premio y el horizonte juntos no le enseñan más; separan mejor los actos, y el azar pesa menos (+0.115 [0.023, 0.208] con azar, −0.003 [−0.013, 0.008] sin él). Con azar, 19 de 60 no se caen nunca, contra 7.
- **En MountainCar el horizonte sí enseña:** sin azar, la 0.4.0 llega la mitad de las veces y con γ 0.99, siempre (+0.507 [0.360, 0.654]). El premio no cambia nada ahí.
- **El piso enseña peor:** baja lo que sabe de CartPole 0.071 [0.002, 0.140] contra el mismo horizonte solo, y 0.191 [0.086, 0.296] con γ 0.97.

### 6.36 Una vida de desafíos: olvidar, descansar y recordar antes de aprender

Hasta acá cada juego se midió con una red recién nacida. Acá una sola red pasa de un desafío a otro sin reiniciarse y sin aviso. **El
default olvida: CartPole, dominado, cae de 0.950 a 0.033 de acierto después de aprender Pong. Es el mundo que faltaba para medir
cualquier pieza contra el olvido.** Se construyó una red que aprende según la suficiencia (regla 10 de
[2.5](../README.md#25-plan-de-investigación-por-etapas)) y que guarda lo que alcanza en ramas y lo prueba antes de aprender. **La primera versión gana
contra el olvido y pierde al cambiar de desafío: conserva 0.799 de CartPole, y en las visitas cortas acierta 0.15 menos que el default en
los dos Pong.** La segunda, que además reconoce por lo que ve, gana a la primera en las visitas de los tres desafíos y gasta tres veces menos en
aprender, pero medida entera contra el default 0.3.0 daña las visitas a Pong bajo, el Pong alto, el Pong que evoluciona y la quietud en CartPole. En la calle cerrada, donde se ve igual y cambia lo que hay que hacer, las ramas ganan en las tres medidas.
**Ninguna forma entra al default todavía.** Criterios en `experiments/desafios_criterios.json`, preinscritos antes de medir (13a0c15e), con sus
enmiendas; mundo en `bioelastic/mundo/desafios.py`; mecanismos en `suficiencia.py` y `ramas.py`; banco en `experiments/exp_desafios.py`;
diagnóstico en `experiments/diag_ramas.py`; resultados en `results/desafios/`; tests en `tests/test_desafios.py`. El default de esta sección
es el de la versión 0.2, sin sueño. Metadato: 2026-12-27.

**Lo que se leyó antes de diseñar** (regla 7 de [2.5](../README.md#25-plan-de-investigación-por-etapas): lo que funcionó y dónde chocaron otros).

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
  [2.5](../README.md#25-plan-de-investigación-por-etapas), posterior, manda mirar el balance. La tabla de la vida entera es, entonces, una lectura que no estaba preinscrita.
- **Lo que quedó refutado es la explicación, «dos situaciones que se ven parecidas no la engañan».** En el espejo cambia de rama por lo que ve en el 90 % de las vidas, 15 veces por vida, y vuelve a
  dominar 6 770 pasos después que las ramas solas [2 323, 11 220]. Lo que se ve depende también de cómo juega la red. En la calle cambia en el 13 % de las vidas y en la quietud en el 3 y el 9 %.
- **Reconocer al fallar buscaba de más:** contra esa forma, el Pong alto se domina 9 509 pasos antes [4 368, 14 650] y las tres visitas ganan entre 0.033 y 0.038.

**Cuánto cuesta notar.** De lo que pierde en las visitas a Pong bajo, 2.4 % de las pelotas, un tercio es la primera pelota tras el cambio. No es un costo inevitable. Con un control que ve el
mundo sin red, la primera pelota llega a los 43 pasos y actuar al azar los primeros 15 no la pierde nunca; y comparar lo visto con la media de cada juego acierta de cuál se trata en 5 pasos el 95 % de las veces.
La red tardaba 82 pasos porque espera que su media de 100 pasos salga de lo normal.

**Los recuerdos sobre la 0.4.0 ganan la vida entera y pierden en Acrobot** (criterios en `experiments/recuerdos_criterios.json`, 3c0a240a; lectura en `experiments/exp_recuerdos.py`; resultados en
`results/recuerdos/`). Es la forma `v04_ctr`: ramas en toda la red, que notan el cambio por contraste con las otras guardadas (`contrasta=True`) y siguen mejorando lo guardado con lo que practican. Contra la 0.4.0 sola, once
mundos, semillas nuevas, IC del 97.5 %, una lectura por mundo. Metadato: 2026-12-28.

| La vida entera de la secuencia, 200 pares | Con recuerdos | 0.4.0 | Mejora |
|---|---|---|---|
| Pasos hasta dominar las cinco fases | **49 960** | 60 310 | 10 350 [7 191, 13 510] |
| Acierto en toda la vida | **0.863** | 0.846 | +0.018 [0.013, 0.022] |
| Lo que sabe al final, media de los tres | **0.933** | 0.904 | +0.029 [0.015, 0.042] |
| Gasto de aprender | **30** | 64 | 34 [33, 36] |
| CartPole después de los desafíos nuevos | **0.971** | 0.024 | +0.947 [0.928, 0.966] |
| Visitas, los tres | **0.933** | 0.904 | +0.029 [0.021, 0.038] |
| Visitas, Pong bajo | 0.9971 | **0.9995** | −0.0025 [−0.0038, −0.0011] |

| Los otros mundos | Pares | Con recuerdos | 0.4.0 | Mejora |
|---|---|---|---|---|
| Calle: primeros 40 al volver | 200 | **0.984** | 0.943 | +0.040 [0.020, 0.060] |
| Calle: pasos hasta volver a dominar | 200 | **6 424** | 9 308 | 2 884 [1 650, 4 119] |
| Calle: pasos hasta dominar el cruce | 200 | 9 415 | 10 050 | 635 [−1 335, 2 605] |
| Pong que evoluciona: nivel, y tasa final | 200 | 15.1 y **0.994** | 15.1 y 0.979 | 0 [−0.24, 0.24] y +0.015 [0.006, 0.024] |
| Quietud en Pong | 100 | **0.998** | 0.981 | +0.017 [0.013, 0.020] |
| Espejo: pasos hasta dominarlo | 100 | 28 660 | 28 340 | −319 [−4 958, 4 321] |
| CartPole, atrapar y MountainCar solos, final | 100 | 478, 0.976 y −177 | 470, 0.961 y −173 | ninguna se separa de cero |
| **Acrobot solo, retorno final** | 100 | −110 | **−96** | **−13.7 [−20.1, −7.3]** |
| Quietud en CartPole | 100 | 0.991 | **0.996** | −0.005 [−0.007, −0.003] |
| W4: vida | 600 | 29 390 | **29 800** | −404 [−729, −79] |
| W4: anticipación | 600 | 0.953 | **0.967** | −0.014 [−0.016, −0.013] |

- **Contra la 0.3.0 gana casi todo:** la secuencia, la calle, Pong, los juegos solos (en atrapar la media y no el final) y W4, 1 238 pasos más de vida [685, 1 791]. En el espejo vuelve a dominar 6 030 pasos antes [1 347, 10 710]. La quietud en CartPole y las
  visitas a Pong bajo no se separan de cero.
- **Notar cuesta poco:** en las visitas de CartPole a Pong bajo pierde la primera pelota en el 2.2 % de los casos. Con la media de 100 pasos, en piloto, era en 4 de cada 10.
- **Repasar en la vigilia no suma en estos mundos** (`v04_ctr_got`): 4 237 pasos más hasta dominar las cinco [1 124, 7 350] y 18 más de gasto.

**Por qué pierde: dos causas distintas** (pilotos, sin confirmar).

- **En Acrobot se conforma.** Descansa cuando casi no falla, y llegar cuenta como acierto aunque llegue tarde: en una vida mirada paró a los 19 000 pasos de 200 000. Sin ramas, solo con la suficiencia, ya pierde: −12 ± 7
  en 47 vidas (IC del 95 %). Si practica mientras cada vuelta cobre por paso más que la mejor anterior (`mejora=True`), −2 ± 4.
- **En W4 vuelve a empezar.** Existir cuesta energía y cada paso sin comer cuenta como fallo, la mitad de los pasos. Busca seguido y, al no encontrar, seguía desde una rama vieja. Si sigue en una copia de lo último que
  aprendió (`vuelve=True`), la anticipación queda 0.005 abajo de la 0.4.0 en lugar de 0.014, y la vida no se separa.
- **Lo que no sirvió en W4:** no contar como fallo el precio de existir, 0.943 de anticipación en 26 vidas, y pedir que los fallos sean más que los de siempre, 0.957 en 40, igual que sin eso.

**La red entera con esas dos correcciones gana la vida entera y recupera casi todo lo que se perdía** (`entera_got_mej`: `vuelve` y `mejora` sobre los recuerdos, soltar, el marco y el repaso repartido;
criterios en `experiments/maximo_criterios.json`, subidos antes de medir; `results/maximo/`). Once mundos, semillas nuevas, IC del 97.5 %, una mirada por mundo. Es la red de la 0.5.0 sin `evidencia`, que donde hay energía no cambia nada. Metadato: 2026-12-28.

| La secuencia, 300 pares | Red entera | 0.4.0 | Mejora |
|---|---|---|---|
| Pasos hasta dominar las cinco fases | **53 560** | 62 030 | 8 467 [5 074, 11 860] |
| Acierto en toda la vida | **0.859** | 0.844 | +0.016 [0.009, 0.022] |
| Lo que sabe al final, media de los tres | **0.932** | 0.897 | +0.035 [0.023, 0.048] |
| Gasto de aprender | **52** | 65 | 12 [11, 14] |
| CartPole después de los desafíos nuevos | **0.986** | 0.028 | +0.958 [0.944, 0.972] |
| Visitas, los tres | **0.924** | 0.900 | +0.024 [0.015, 0.033] |

| Los otros mundos | Pares | Red entera | 0.4.0 | Mejora |
|---|---|---|---|---|
| Calle: pasos hasta dominar el cruce | 200 | **6 188** | 9 724 | 3 536 [2 199, 4 873] |
| Calle: pasos hasta volver a dominar | 200 | **5 579** | 9 276 | 3 698 [2 318, 5 078] |
| Pong que evoluciona: nivel | 100 | **15.9** | 14.9 | +0.91 [0.47, 1.35] |
| Espejo: pasos hasta dominarlo | 100 | **3 300** | 30 680 | 27 380 [24 270, 30 490] |
| Espejo: pasos hasta volver a dominar | 100 | **2 337** | 16 970 | 14 640 [11 010, 18 270] |
| **Espejo: primeros 40 al volver** | 100 | 0.240 | **0.389** | **−0.149 [−0.207, −0.090]** |
| Quietud en Pong, acierto | 100 | 0.9980 | 0.9826 | +0.0154 [0.0117, 0.0191] |
| CartPole y MountainCar solos, final | 100 | 479 y −174.6 | 473 y −175.9 | ninguna se separa de cero |
| Acrobot solo, retorno final | 100 | −99.5 | −96.7 | −2.8 [−7.7, 2.0] |
| W4: vida | 600 | 29 800 | 29 830 | −21 [−233, 191] |
| W4: anticipación | 600 | 0.962 | **0.968** | −0.0057 [−0.0067, −0.0047] |
| Quietud en CartPole | 100 | 0.9926 | **0.9957** | −0.0031 [−0.0050, −0.0013] |
| **Atrapar solo, retorno final** | 100 | 0.964 | **0.985** | **−0.020 [−0.023, −0.017]** |

- **Las dos correcciones hacen lo que decían los pilotos.** Contra la misma red sin ellas: Acrobot +10.9 [6.6, 15.3], y en W4 +405 pasos de vida [148, 662] y +0.0069 de anticipación [0.0057, 0.0081].
- **«Mejora» no es gratis en la secuencia:** 4.8 más de gasto [3.5, 6.1] y 0.020 menos en las visitas a CartPole [0.010, 0.031]. Lo demás del balance no se distingue.
- **El repaso repartido cuesta donde las ramas ya protegen.** Durmiendo solo hasta guardar la primera rama (`entera_mej_has`), la secuencia gasta 35 en lugar de 52 y las visitas aciertan 0.010 más [0.004, 0.015]. No
  entra: tras un juego olvida un banco sin acción, 0.50 y 0.57 al final contra 0.95 y 0.96 (2 vidas de diagnóstico, `experiments/diag_banco_tras_juego.py`). Repasar solo donde las ramas no protegen queda pendiente.
- **La pérdida en atrapar la trae el marco, y no los recuerdos** (40 vidas de diseño, IC del 95 %). Agregar el marco a la 0.4.0 con soltar baja el final 0.018 ± 0.004; los recuerdos solos dejan la mediana igual, 0.987. La red lo
  sabe: eligiendo siempre lo mejor acierta 1.000 (20 vidas del piloto de la 0.6.0); falla por el azar con que elige. En ese piloto, con las piezas de la 0.6.0, el retorno es 0.998, y 0.990 sin la que baja ese azar.
  Que descansar lo explicara quedó descartado: en atrapar casi no descansa.
- **Lo que queda por resolver es conservar dos mundos que se ven iguales:** al volver arranca con el recuerdo equivocado ([6.41](#641-la-red-entera-recuerdos-soltar-y-marco-juntos)).

**Sin evidencia no se declara conforme** (`suficiencia=dict(evidencia=True)`; `experiments/exp_atento.py`, criterios en `experiments/atento3_criterios.json`; vidas en `results/atento3`).
La suficiencia dice que lo que sabe alcanza contando cobros y fallos en la energía. Donde no hay energía que contar no puede saberlo, y una red en reposo no aprendía nada de lo nuevo: tras saber Pong bajo, 4 000 imágenes
de MNIST dividido no abrieron ningún evento de aprendizaje, y acertaba 0.26 con cuatro clases (20 vidas que llegaron al banco en reposo). La 0.4.0 no tiene el problema, porque no descansa. Con la pieza, si pasa sin energía el
doble de lo que suele pasar entre dos consecuencias, y al menos los 100 pasos que tarda en saber qué ve, la red deja el reposo o la práctica y aprende en una rama aparte. Al volver la energía repone la que estaba.

**Las 20 vidas aprenden el banco desde antes de la imagen 200, y lo que sabían queda intacto** (20 semillas nuevas, IC 97.5 %). Termina el banco en 0.936, contra 0.934 de la 0.4.0 y 0.569 de la misma red sin la pieza. Las primeras 20 al volver a Pong, 0.997 contra 0.770 de la 0.4.0. **No cumple una parte del criterio
preinscrito:** al volver al banco, las primeras 50 imágenes quedan en 0.921 contra 0.951 (−0.030 [−0.057, −0.003]); en las primeras 200 ya no se distinguen. Entra por el balance, con ese costo a la vista.

- **Despertar por sorpresa no alcanzó, y no entra.** La primera forma despertaba cuando el error de anticipar el símbolo pasaba, sostenido, el doble de lo más que había pasado en lo suyo (224d7c86). Con 10 semillas
  preinscritas despertaron 9: la marca había subido mientras la red practicaba. Corregido eso, con otras 20, una no despertó y tres lo hicieron unas 2 000 imágenes tarde, y perdieron los primeros dígitos
  (`results/atento`, `results/atento2`). El criterio preinscrito contaba si despertaba alguna vez, y por su letra pasaba con 19 de 20. Con dos clases, el error de contestar siempre lo mismo se parece al que ya tenía en Pong.
- **Pendiente: notar lo nuevo donde hay energía.** Esta pieza actúa solo sin energía, y por eso las demás mediciones siguen valiendo. En un mundo con energía, algo nuevo que todavía no costó nada no
  despierta a la red hasta que falla. Falta una señal: la sorpresa por el símbolo y por lo que se ve, juntas, es la candidata.
- **El núcleo en Rust no tiene mundos sin energía**, así que ahí la pieza no actúa. La medición es en Python.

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

- **Coincide con [6.34](../README.md#634-velocidad-por-modo-y-tasa-por-separado-qué-quitó-cada-cambio):** las ocultas en el crítico frenan la exploración. Con la vuelta que aprende las ocultas cambian cerca del doble cada
  1 000 pasos (3 semillas), pero que ese cambio sea la causa no está demostrado: en 6.34, congelar la corteza no alcanzaba.
- **No es la tasa ni la temperatura.** Con la tasa 0.3 el retorno queda en −459 (10 semillas). Las dos redes eligen casi al azar en los primeros 20 000 pasos, y subir la temperatura empeora: aprenden 0 de 20.

**La vuelta y la exploración, dos por dos** (`experiments/capas_juegos_sus_criterios.json`; semillas nuevas y pareadas, 60 vidas en Acrobot, MountainCar y Atrapar y 100 en
CartPole y Pong). Las redes con la vuelta usan la tasa 0.1 en todos los juegos, la que eligió la piloto de W4; las otras, la 0.3 del default. Exploración: la corregida de
[6.35](../README.md#635-el-silencio-de-la-vida-explorar-solo-cuando-nada-de-lo-que-pasa-enseña).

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
- **Decide el balance** (regla 13 de [2.5](../README.md#25-plan-de-investigación-por-etapas)): gana en W4, Pong, CartPole, Acrobot, MountainCar y la vida de desafíos; en Atrapar aprende antes y empata al final; en el MNIST dividido gana o empata según la tasa. No pierde rendimiento en ninguno.
- **Videos** en `results/version04/videos/`, con `experiments/videos_v04.py`: la comparación, las cuatro ventanas de la vida y su evolución, en Pong, CartPole, Acrobot y MountainCar.
- **Lo que sigue: más capas en los desafíos.** La vuelta sostiene tres capas en los bancos; falta saber si lo hace en una vida con varios juegos. Está preinscrito, con el control de una red más ancha con las mismas sinapsis y otro con la vuelta fija
  (`experiments/desafios_profundidad_criterios.json`).
- **MNIST permutado, parcial.** Con la tasa única, el acierto final sube de 0.895 a 0.912 en el protocolo de A-GEM (3 pares, los que pedía el criterio) y de 0.902 a 0.918 en el de HLOP (2 pares de 3); gana
  en los cinco. **Falta** el tercer par de HLOP, los dos con la tasa calibrada y Breakout. Están preinscritos y en pausa.
- **MountainCar no está dominado.** Gana porque la 0.3.0 no llega; en la mayoría de las vidas la 0.4.0 llega algunas veces y no lo sostiene. Es lo que sigue.

**Llegar una vez no es haber aprendido: el éxito sostenido de la 0.4.0** (metadato: 2026-12-28). El retorno medio esconde a la red que llega por suerte. Desde acá, cada juego se informa también así: una vida
*termina logrando siempre* si logra el 95 % o más de los intentos de su último quinto, y *domina* cuando logra 95 % en 20 intentos seguidos (100 en Pong y atrapar). Lograr es llegar en MountainCar y Acrobot, los 500 pasos en CartPole
y devolver o atrapar la pelota en los otros dos.

| Juego | Vidas | Terminan logrando siempre | Dominan alguna vez | Logrado después de dominar | Logrado en el último quinto | Sabe / hace (20 vidas piloto) |
|---|---|---|---|---|---|---|
| MountainCar | 100 | **12 %** | 26 % | 0.952 | 0.376 | 0.39 / 0.43 |
| CartPole | 260 | **16 %** | 45 % | 0.832 | 0.728 | **1.00 / 0.71** |
| Pong, dificultad fija | 1 600 | 90.5 % | 99.3 % | 0.983 | 0.981 | 1.00 / 0.97 |
| Atrapar | 100 | 94 % | 94 % | 0.983 | 0.978 | 1.00 / 0.99 |
| Acrobot | 300 | 100 % | 100 % | 1.000 | 1.000 | 0.95 / 1.00 |

*Sabe* es una copia congelada al final de la vida que elige siempre lo que cree mejor; *hace* es la misma red viviendo. Separa dos fallas que se ven iguales en un video: en MountainCar no sabe, y en CartPole sabe y se cae.

**Por qué en MountainCar llega y no aprende.** Llegar lleva más de 130 pasos, y con el descuento de la red, 0.97, lo que pasa a más de unos 33 pasos casi no cuenta. En una vida que falla se ve entero:

1. El valor sube solo en los últimos 30 pasos. En el resto del camino la red no distingue si se acerca: nada le dice que va bien.
2. Los intentos que llegan los decide el impulso de explorar, no lo aprendido: ese impulso pesa 102 nats por intento en esa vida, contra 6 o 7 en las que dominan.
3. Al llegar, la exploración se calla, porque algo ya enseña. En los dos intentos siguientes no llega nunca. El actor se cierra sobre algo inútil: su entropía baja de 1.06 a 0.04.

El éxito, entonces, tenía cara de suerte porque lo era.

**Cómo puede saber que va por buen camino.** No hace falta decirle qué es estar cerca: el valor aprendido es esa señal, si alcanza a todo el camino. Los antecedentes van en el mismo sentido (leídos en resumen o en parte). La dopamina del
estriado sube en rampa hacia una meta lejana, según la distancia y el tamaño del premio ([Howe et al. 2013](https://www.nature.com/articles/nature12475)), y esa rampa se comporta como un error de predicción, la derivada del valor
([Kim et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7736562)). Si aparece depende también de cada cuánto llega el premio ([Floeder et al. 2024](https://elifesciences.org/articles/98666)). Después de llegar, el hipocampo repasa el
camino al revés ([Foster y Wilson 2006](https://www.nature.com/articles/nature04587)), y solo ese repaso inverso cambia con el premio ([Ambrose et al. 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC6013068)). Y de un premio que llega
muy de vez en cuando se aprende más por vez ([Burke et al. 2026](https://www.nature.com/articles/s41593-026-02206-2)). Son dos piezas, apagadas:

- **Horizonte aprendido** (`horizonte=1.0, consecuencia=True`). El descuento sale de su experiencia: mira tan lejos como tarda en pasarle algo que importe, 1 − 1/H, con H los pasos entre consecuencias. No baja de los 33 pasos actuales ni pasa de 1 000.
- **Repaso del camino** (`rastro=10.0`). Cuando llega algo bueno que no esperaba, recorre hacia atrás el camino desde la última consecuencia y refuerza los actos que la acercaron. Pesa más cuanto más raro es el éxito, y menos en los pasos que decidió
  la exploración. Antecedentes en máquinas: [Lee et al. 2019](https://arxiv.org/abs/1805.12375) y [Oh et al. 2018](https://arxiv.org/abs/1806.05635).

**Confirmado en nueve mundos** (semillas nuevas, pareadas, IC 95 %; `experiments/camino_criterios.json` en `agent/buen-camino`, escrito antes de medir). La montaña lenta es el mismo valle con cuatro veces más pasos hasta la cima.
Los pasos hasta dominar cuentan el largo de la vida si no llega a dominar.

| Mundo y medida | Vidas | 0.4.0 | Descuento 0.99 fijo | Solo horizonte | Solo repaso | Las dos | Las dos contra la 0.4.0 |
|---|---|---|---|---|---|---|---|
| MountainCar, terminan llegando siempre | 100 | 12 % | 98 % | 79 % | 89 % | **97 %** | +85 puntos [78, 92] |
| MountainCar, pasos hasta dominar | 100 | 95 300 | 43 840 | 45 990 | 54 760 | **15 540** | 79 750 menos [76 930, 82 580] |
| MountainCar, retorno al final | 100 | −177.6 | −130.1 | −139.7 | −128.7 | −130.9 | +46.8 [41.5, 52.0] |
| Montaña lenta, terminan llegando siempre | 30 | 0 % | 0 % | 17 % | 0 % | **83 %** | +83 puntos [69, 97] |
| Atrapar, terminan logrando siempre | 100 | 94 % | **73 %** | 94 % | 97 % | 97 % | +3 puntos [−2, 8] |
| Secuencia de juegos, pasos hasta dominar cada uno | 100 | 61 150 | 54 310 | 54 980 | 62 670 | 52 760 | 8 383 menos [4 017, 12 750] |
| Secuencia, acierto en las visitas | 100 | 0.907 | 0.923 | 0.932 | 0.897 | 0.928 | +0.021 [0.011, 0.032] |
| CartPole, terminan en pie siempre | 260 | 16 % | 32 % | 33 % | 16 % | **33 %** | +17 puntos [10, 23] |
| Acrobot, pasos hasta dominar | 300; las partes, 60 | 14 320 | 12 360 | 36 190 | 7 471 | **6 382** | 7 934 menos [7 238, 8 630] |
| Acrobot, terminan llegando siempre | 300; las partes, 60 | 100 % | 100 % | **87 %** | 100 % | 100 % | igual |
| Acrobot, retorno al final | 300; las partes, 60 | −97.2 | −94.2 | −149.0 | −105.8 | −102.1 | **−4.9** [−7.6, −2.2] |
| Pong, terminan logrando siempre | 260 | 92 % | 95 % | 97 % | 90 % | 92 % | +0.4 puntos [−4, 5] |
| Pong, dificultad fija, terminan logrando siempre | 1 600 | 90.5 % | — | — | — | **93.4 %** | +2.9 puntos [1.0, 4.7] |
| Pong, dificultad fija, pasos hasta dominar | 1 600 | 20 380 | — | — | — | 19 860 | 520 menos [88, 953] |
| Pong que evoluciona, nivel | 260 | 14.91 | 15.23 | 15.15 | 14.98 | **15.17** | +0.27 [0.03, 0.50] |
| W4, pasos vividos | 300 | 29 810 | 29 620 | — | — | 29 670 | −140 [−426, 146] |
| La calle, pasos hasta dominar cada tramo | 100 | 42 810 | — | — | — | 38 770 | 4 044 menos [−863, 8 951] |

- **Una vez que aprende, lo sostiene.** En MountainCar, después de dominar logra el 99.1 % de los intentos, contra 95.2 % de la 0.4.0 en las pocas vidas que llegan a dominar. No es 100 %: 3 de 100 vidas terminan debajo del 95 %.
- **Las cuatro predicciones escritas antes se cumplen.** Un número fijo más largo resuelve MountainCar, se rompe cuando el camino se alarga y daña atrapar (−21 puntos [−30, −12]). El aprendido, no.
- **Las dos piezas hacen falta.** Con el horizonte solo, MountainCar tarda el triple; con el repaso solo, la montaña lenta no se domina. En la secuencia la mejora es del horizonte, y el repaso no suma nada demostrado sobre él.
- **Lo que cuesta.** En Acrobot domina en menos de la mitad de los pasos y se queda con un camino 4.9 pasos más largo, un 5 %. Es la única pérdida demostrada contra la 0.4.0 en las medidas preinscritas.
  Fuera de ellas, en Pong hay más vidas que no llegan a dominar en 50 000 pasos: 28 de 1 600 contra 12, +1 punto [0.2, 1.8]. Es chico, y apunta a lo mismo que el atraso del repaso.
- **El repaso protege en Acrobot y atrasa en Pong.** Con el horizonte solo, 8 de 60 vidas de Acrobot dejan de llegar siempre, y con el repaso ninguna. En Pong, agregarle el repaso al horizonte atrasa el dominio 1 883 pasos [1 026, 2 740] y baja 4 puntos
  [0.2, 8] las vidas que terminan logrando siempre.
- **Contar también las consecuencias malas hace falta.** Sin eso (`consecuencia=False`) CartPole termina en pie siempre en 19 % de las vidas y no en 33 %: ahí nada premia, y lo único que pasa es caerse. En MountainCar da lo mismo.
- **El número fijo no es malo en todos lados.** 0.99 iguala o supera a las dos piezas en CartPole, en el camino final de Acrobot y en Pong. Se cae donde el camino es más largo que su horizonte o mucho más corto.
- **CartPole no queda resuelto.** El horizonte duplica las vidas que terminan en pie siempre, y todavía son una de cada tres. Lo que falta ahí es el azar.
- **La W4 se rehízo.** El núcleo en Rust cobraba con decimales los spikes del repaso y la referencia cobra enteros. Las vidas viejas no cuentan; las de la tabla llevan la corrección y dan casi lo mismo (`agent/camino-w4`).

**CartPole: sabe, y se cae por el azar** (piloto). La copia que elige lo mejor sostiene el palo los 500 pasos en todas las vidas; la red viva sigue sorteando sus actos con la misma temperatura que cuando no sabía. La pieza, apagada, baja ese azar según cuánto
le falta para lo mejor que ya logró, y lo devuelve si empieza a fallar (`pulso=0.2, pulso_por="fallo"`). Es la idea de que el cerebro explora cuando la utilidad de lo que hace decae
([Aston-Jones y Cohen 2005](https://collaborate.princeton.edu/en/publications/an-integrative-theory-of-locus-coeruleus-norepinephrine-function-/)). Con las dos piezas de arriba, 60 vidas piloto: terminan en pie siempre 87 % contra 15 %; Pong queda igual, 93 % contra 92 %. En la secuencia de juegos la mejora desaparece,
59 800 pasos contra 59 560. La causa, vista después en la red con ramas: una sola cuenta para toda la vida hace que un juego nuevo arranque casi sin probar. La forma que sigue lleva una cuenta por rama (`pulso_por="rama"`) y se confirma dentro de la red que junta las
piezas (`agent/version06`).

**Qué arregla cada cosa.** El horizonte y el repaso hacen que llegue a saberlo. Bajar el azar evita que falle lo que ya sabe. Ninguna reemplaza a la otra.

**Lo que se probó y se cayó** está en el [registro](../README.md#7-registro-de-resultados-negativos), con fecha 2026-12-28. Las piezas no están en esta rama: siguen en `agent/buen-camino` y `agent/caida`, y el default no cambia hasta juzgar la red entera.

**Sin la ráfaga de base** ([6.38](#638-qué-es-necesario-auditoría-del-default)) la forma sirve igual: la ráfaga solo cambia el cálculo cuando recorta, y recorta a lo sumo el 4 % de las señales de una oculta. En 100
vidas piloto de W4, anticipación 0.974 sin ella y 0.973 con ella, y 40 % menos de energía al aprender.

**Qué parte hace falta** (regla 11 de [2.5](../README.md#25-plan-de-investigación-por-etapas)). La vuelta que aprende, sí: sin ella la forma pierde 0.420, 0.123 y 0.086. Nacer
en columna gana en los tres bancos y cumple el criterio preinscrito, pero con la velocidad por modo suma poco (+0.017 en `habla`, +0.014 en `cifras`, +0.004 de
anticipación en W4 y nada demostrado en vida), menos que el margen de la regla 9. La decide la prueba con 4 y 6 capas, en curso. Otra prueba, preinscrita, pregunta cuándo conviene agregar una capa: problemas de
2 a 5 niveles contra redes de 1 a 5 ocultas con las mismas sinapsis (`experiments/capas_niveles_criterios.json`). Las vueltas, anticipar la capa de abajo y una cuarta capa con
las mismas sinapsis no suman a la forma y no entran.

Lo que sigue es cómo se llegó: la literatura, el diagnóstico y las piloto.

**Lo que se leyó** (regla 7 de [2.5](../README.md#25-plan-de-investigación-por-etapas)). Solo trabajos abiertos y leídos en parte o enteros.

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
  pasadas con vistas nuevas: 0.493 y 0.487. La ventaja de tres capas de [6.1.5](../README.md#615-etapa-3-crédito-entre-capas) es contra una capa con cinco veces menos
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
  [6.1.2](../README.md#612-fase-4-aprendizaje-predictivo-por-capa-y-campos-receptivos-locales): allá el objetivo propio de cada capa colapsó la tercera en LPL. Lo que evita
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
energía, la norma del paso y las ocultas en el actor. La necesidad de información, la parte prospectiva del hambre, la modulación por emoción y las entradas no sensoriales quedan: no está demostrado que sobren. La regla 11 de [2.5](../README.md#25-plan-de-investigación-por-etapas) pide que cada función
del default haga falta, y que se pruebe sacándola. Antes de medir, de 27 funciones y partes, 6 tenían la necesidad demostrada en la red vigente, 6 contra un default que
ya no es, y 15 nunca se habían probado sacándolas. Dos de esas 15 no hacen nada por el aprendizaje, por construcción, y son una parte grande del
gasto. Criterios en `experiments/necesaria_criterios.json`; banco en `experiments/exp_necesaria.py`; cada pieza se saca con
`CerebroTasas(sin=("pieza",))`, con genes o con los argumentos que ya había; tests en `tests/test_necesaria.py`. Con nada sacado, el default es
el mismo bit a bit. Metadato: 2026-12-27.

**Qué se tomó como red vigente.** La 0.3.0, y también la 0.2.0, que es la misma sin sueño: en W4 y en Pong el sueño no cambió la vida, la anticipación ni el
nivel en más del 10 % ([6.26](../README.md#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)).

**A. Necesidad demostrada en la red vigente.**

| Función | Para qué está | Qué se pierde al sacarla | Dónde |
|---|---|---|---|
| Ocultas que aprenden, con la vuelta fija al azar | Rasgos para anticipar y actuar | Pong: el criterio llega en 34 725 pasos contra 18 900 (100 pares), y −1.4 niveles de 14 [−2.3, −0.5] (30 pares) | [6.19](../README.md#619-pong-banco-de-vida-real) |
| Ocultas en la lectura del actor y del crítico, juntas | Que la acción use lo aprendido | Pong, 10 pares: 11 500 pasos de atraso [6 498, 16 502]. Cada una por separado, nunca | [6.19](../README.md#619-pong-banco-de-vida-real) |
| Velocidad por modo, las tres capas juntas | Que los modos fuertes no tapen a los débiles | W4, 40 pares: −14 134 pasos de vida [−17 748, −10 519] y −0.165 de anticipación. Por capa, nunca | [6.34](../README.md#634-velocidad-por-modo-y-tasa-por-separado-qué-quitó-cada-cambio) |
| Tasa 0.3 en lugar de 0.1 | Un valor, no una función | W4, 40 pares: −4 832 pasos [−8 166, −1 497] | [6.34](../README.md#634-velocidad-por-modo-y-tasa-por-separado-qué-quitó-cada-cambio) |
| Sueño de episodios, entero | No olvidar | Bancos: −41.2, −20.4 y −16.2 puntos. Ninguna parte por separado | [6.26](../README.md#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba) |
| Actor que aprende del premio | Actuar | No se sacó: sin él, en los juegos nada elige el acto. El control al azar acierta 0.44 en Pong, contra 0.965 | [6.19](../README.md#619-pong-banco-de-vida-real) |

**B. Demostrada solo contra un default viejo.**

| Función | Para qué está | Última vez que se sacó, y contra qué | Qué dio |
|---|---|---|---|
| Salida en log-odds | Desaprender lo saturado | [6.12](../README.md#612-error-de-salida-en-el-dominio-log-odds-prueba-formal): W4, 272 pares, tasa 0.1 y sin modos | +7 592 pasos y +0.187. Volver a la de ráfagas no simplifica la red |
| Compuerta g3, entera | Gastar menos | [6.17](../README.md#617-la-etapa-4-con-la-salida-en-log-odds-la-compuerta-en-w4): W4, 272 pares, sin modos. El chequeo con el default está preinscrito y sin correr | 30 % menos de energía de aprender y −0.016 de anticipación |
| Necesidad de información en g3 | Aprender donde el error es grande | [6.2.6](../README.md#626-necesidad-3-confirmación-del-cerebro-y-compuerta-por-defecto): W2, 33 pares, salida de ráfagas | Sin ella, −0.057 de anticipación contra aprender siempre |
| Parte prospectiva del hambre | Aprender antes de la escasez | 6.2.6, sin compararlas entre sí | Solo el hambre de ahora: −3 966 pasos contra aprender siempre |
| Período crítico | No perder el primer tercio de la vida | [6.2.9](../README.md#629-necesidad-6-período-crítico-y-salida-de-la-etapa-4): W2, con otras semillas que la prueba sin él; nunca pareado | La pérdida inicial pasa de −0.066 a 0.000 |
| Prioridad del repaso | Repasar lo más débil | [6.13](../README.md#613-sueño-con-repaso-generativo-etapa-5-sexta-prueba): 3 semillas piloto, con otro hipocampo | De 0.758 a 0.848 |

**C. Nunca probadas sacándolas.** El gasto es la parte de los spikes de la red, de vidas ya medidas.

| Función | Para qué está | Qué se sabe hoy | Gasto |
|---|---|---|---|
| Segunda propagación al aprender | Volver a activar la entrada anterior cuando llega el símbolo | Repite cuentas ya hechas: ningún peso cambia entre percibir y aprender. Sin ella, los pesos salen iguales bit a bit (test) | 29 % en W4, 28 % en CartPole, 33 % en Pong y 43 % en MountainCar |
| Ráfaga de base (pb 0.5) en las ocultas | Llevar el signo de la enseñanza | Solo se distingue de la alineación por feedback si recorta, y no recorta: 0 de 1.6 millones de valores en cuatro juegos, con un máximo de 0.38 sobre 0.5, y en ningún evento de W4 con el default de 6.12 ([8.1](../README.md#81-trabajo-en-curso)) | 60 % de cada spike que se cobra por las unidades |
| Segunda oculta | Combinar lo combinado | Con la regla vigente, dos ocultas dan 0.494 y una con las mismas sinapsis 0.593, en 3 piloto fuera del cerebro (rama `agent/capas`) | 35 a 53 % de percibir |
| Necesidad de energía en g3 | Aprender con hambre | En Pong es mayor que 0 en el 99.7 % de los pasos ([6.30](../README.md#630-modo-de-bajo-consumo-la-deuda-baja-la-actividad-de-las-ocultas)): deja a la compuerta sin función. Contradice la regla 10 | Mantiene abierto el aprendizaje, hasta el 41 % |
| Circuito lateral, por capa | Ver arriba | Nada por capa | 8 a 15 % |
| Modos «aprender» y «consolidado», con histéresis | Abrir del todo cuando hay mucho por aprender | Se superponen con el período crítico: los dos abren al nacer | — |
| Temperatura por emoción | Explorar cuando va mal | En una vida corta de W4 y de CartPole queda entre 0.44 y 0.52, contra 0.5 fija. En redes maduras de Pong, fija en 0.5 da 47 errores contra 51 ([6.24](../README.md#624-regulación-compuerta-de-la-acción-y-temperatura-por-la-tendencia)) | 0 |
| Ganancia de la plasticidad por la activación | Aprender más de lo intenso | Multiplica por 1.0 a 1.3; en Breakout, hasta 1.8 | 0 |
| Premio por progreso al aprender | Curiosidad | Existe solo en el agente de W4. En los juegos el progreso no dio señal ([6.29](../README.md#629-curiosidad-por-progreso-al-aprender-y-el-valor-de-lo-desconocido)) | 0 |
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
le costaron 3 624 pasos de vida, y por eso quedó fuera ([6.20](../README.md#620-capa-rala-fija-en-el-cerebro-prueba-formal)). La no inferioridad del sueño en W4 se midió sin ese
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
- **Una tensión abierta con la regla 10** de [2.5](../README.md#25-plan-de-investigación-por-etapas), que pide que la energía baja, por sí sola, no abra el aprendizaje. Al cruzarse la calle, la red falla, deja de cobrar y le baja la energía: el hambre avisa del fallo, aunque tarde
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

**El balance de la red reducida** (regla 13 de [2.5](../README.md#25-plan-de-investigación-por-etapas)), contra la vigente y en orden de prioridad.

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
- **La causa es el premio.** El premio del actor es lo que baja el impulso de energía. Con la reserva llena, acertar no premia ([6.30](../README.md#630-modo-de-bajo-consumo-la-deuda-baja-la-actividad-de-las-ocultas)). En 10 vidas piloto de Pong, descriptivo:

| Pong, 50 000 pasos | Premio medio por acierto | Aciertos casi sin premio | Pasos con la reserva llena |
|---|---|---|---|
| 0.4.0 | 6.69 | 2 % | 2 % |
| Reducida | 1.24 | 64 % | 48 % |
| Reducida, paga igual | 6.83 | 3 % | 2 % |
| Reducida, compuerta por fallo | 1.26 | 54 % | 44 % |

- **Qué cambia.** La red aprende a actuar porque pasa hambre: la que gasta menos vive mejor y aprende más despacio. Mientras el premio salga del hambre, ahorrar cuesta aprendizaje. La pieza que falta es la del punto 24 de [Lo que sigue](../README.md#lo-que-sigue): que acertar
  o fallar en el propio desafío premie aparte de la energía. La prueba que lo refutaría: que con ese premio la reducida siga atrasada.
- **Contra la 0.3.0** la reducida empata en la secuencia (5 114 pasos menos [−452, 10 680]) y en la calle, termina CartPole 28 puntos más arriba y llega 8 980 pasos después a su umbral, con un tercio de la energía de aprender.
  La vara es la 0.4.0, que ya es la vigente.
- **La 0.4.0 llega más tarde al umbral de CartPole** que la 0.3.0, 9 924 pasos [9 159, 10 690], y termina 38.4 puntos más arriba [31.4, 45.4].

**Cómo se corrió.** Todo con el núcleo en Rust ([4.6](../README.md#46-la-vida-entera-en-rust)). Antes se comprobó, contra la referencia en Python y bit a bit, que da la misma vida en las 51 combinaciones de mundo y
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
  Es la misma falla que tenía la salida de la corteza antes del error en log-odds ([6.12](../README.md#612-error-de-salida-en-el-dominio-log-odds-prueba-formal)).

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
- **Dos dimensiones y cinco actos** (`bioelastic/mundo/buscar.py`; buscar un blanco en una grilla de 5 x 5, 60 pares por base, IC 97.5 %). **Transfiere:** en los primeros 200 intentos con otra apariencia, la que ya jugó acierta 0.166 y su recién nacida 0.042, sobre la 0.4.0 (+0.124 [0.093, 0.154]). Con las coordenadas
  sorteadas (−0.001) o sin marco (+0.006) no hay ventaja. En la 0.3.0, 0.183 contra 0.046. **Pero llega menos lejos en lo que ya practicó:** al final de los 30 000 pasos acierta 0.831 contra 0.930 sin marco (−0.099 [−0.128, −0.070]); en la 0.3.0, −0.172. Es una pérdida demostrada, y su causa no se buscó.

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
| W4: etapa 4, salida en log-odds, velocidad por modo, compuerta g3 ([6.2](../README.md#62-mundo-digital-y-etapa-4), [6.12](../README.md#612-error-de-salida-en-el-dominio-log-odds-prueba-formal), [6.14](../README.md#614-velocidad-propia-por-modo-local-prueba-formal)) | Ninguna del rótulo de los juegos | Se sostiene. La red anticipa lo que percibe |
| Bancos: olvido, sueño, consolidación, proyección ([6.7](../README.md#67-consolidación-por-marcado-y-captura-etapa-5-primera-prueba) a [6.26](../README.md#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)) | De las etiquetas del banco | Se sostiene como aprendizaje con etiquetas, que es lo que ahí se compara |
| Pong y la batería contra DQN y AC(λ) ([6.19](../README.md#619-pong-banco-de-vida-real), [6.21](../README.md#621-batería-de-juegos-breakout-mountaincar-y-cartpole)) | **Fuerte** | **La comparación no es pareja: esos métodos reciben la misma entrada y no reciben el símbolo.** Donde la red pierde, la conclusión se sostiene. Donde gana, falta repetirla sin símbolo o dándoselo también a ellos |
| Las ocultas que aprenden hacen falta en Pong ([6.19](../README.md#619-pong-banco-de-vida-real)) | **Fuerte** | Vale con el símbolo. Sin él no aprenden: la necesidad demostrada es la de ocultas enseñadas por la interfaz |
| La vuelta que aprende, en los juegos ([6.37](#637-capas-que-pagan-la-vuelta-del-error-que-aprende)) | **Fuerte** | Lo que baja por la vuelta es el error del símbolo. En W4 y en los bancos de capas la ganancia no depende de los juegos |
| Transferencia de la red actual ([6.39](#639-usar-lo-aprendido-en-otro-problema-de-dónde-sale-lo-común)) | **Total, medida** | Sin símbolo no hay |
| Compuerta de información, modos y sorpresa, en los juegos | Media | La señal es el error de anticipar el símbolo. En W4 no cambia nada |
| Sueño de episodios, en los juegos ([6.26](../README.md#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)) | Media | El hipocampo ordena sus episodios por símbolo y se sondea con él. Que no dañe Pong está medido con símbolo |
| Vida de desafíos y ramas ([6.36](#636-una-vida-de-desafíos-olvidar-descansar-y-recordar-antes-de-aprender)) | Media, sin medir | Los juegos usan los mismos cuatro números para cosas distintas. Parte de lo que se pisa en la corteza puede venir de ese choque. Lo que se perdía estaba sobre todo en la acción, que no lee el símbolo |
| Exploración, curiosidad y silencio de la vida ([6.28](../README.md#628-curiosidad-y-memoria-temporal-la-novedad-como-premio-y-la-predicción-larga) a [6.35](../README.md#635-el-silencio-de-la-vida-explorar-solo-cuando-nada-de-lo-que-pasa-enseña)) | Débil | Leen las líneas y la energía. El contraste es entre dos redes que reciben el mismo símbolo; que la diferencia sea igual sin él no está medido |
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

### 8.2 Limitaciones

- Ningún proyecto con arquitectura cerebral llegó a razonar como una persona; este camino no tiene
  el éxito garantizado.
- Con 2 CPU se prueba el principio a escala chica. Aun pagando solo por spike, un cerebro humano
  en tiempo real necesita entre 10⁷ y 10⁹ veces más eventos por segundo que esta máquina.
- Las firmas de acceso consciente se pueden medir; la experiencia subjetiva, no.
- El cerebro vigente se midió en W2, W4, tres bancos externos y cuatro juegos (Pong, Breakout de
  MinAtar, MountainCar y CartPole), siempre con ocultas chicas, de 32 a 128 unidades. Su
  comportamiento a escalas mayores no está medido.
- La velocidad por modo ([6.14](../README.md#614-velocidad-propia-por-modo-local-prueba-formal)) compara cada modo con la
  potencia media de la entrada de la capa, una estadística de población, y resuelve la inhibición
  lateral ordenada en forma cerrada: es un análogo funcional del circuito, no una regla estrictamente
  por neurona. En los bancos externos el ahorro de spikes de inferencia no descuenta el costo del
  circuito lateral; en W4 sí se cobra.
- El examen único ([5.9](../README.md#59-examen-único)) usa pocas semillas por mundo, 5, y 2
  en dos bancos. Con la regla simétrica de 5.2, McNemar exacto no puede marcar con n = 2 (p mínimo
  0.25) y con n = 5 solo marca 5 de 5 (p = 0.031). Es un filtro de regresiones groseras: «sin
  efecto» quiere decir «no detectado», no equivalencia, y «inducida» puede ser falta de potencia en
  los otros mundos. Las decisiones de default salen de pruebas preinscritas con más semillas.
- **Localidad del crédito.** No hay retropropagación global, pero el error de la salida llega a las
  ocultas por matrices de retroalimentación propias, que nacen al azar y desde la 0.4.0 aprenden: es transporte de crédito sin gradiente,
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

### 9.1 Comparación externa

Criterios en `results/externo/criterios_comparacion_1.json`, preinscritos antes de calibrar
(d012577), con una enmienda antes de medir: la regla del borde de la grilla (fa5ee50).
Hiperparámetros fijados en las semillas piloto antes de medir (d7f047b). Banco en
`experiments/exp_externo.py`, tests en `tests/test_externo.py` y resumen en
`results/externo/resumen_1.json`. Es una medición: la red no cambió. Metadato: 2026-12-20.

**Qué se compara.** La red del proyecto en su mejor configuración vigente (`h3c`) es la red del
cerebro por defecto ([4.1](../README.md#41-arquitectura-vigente-el-cerebro-en-tasas)): tasas de dos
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
| h3c con marcado y captura, c 1 (etapa 5, [6.7](../README.md#67-consolidación-por-marcado-y-captura-etapa-5-primera-prueba)) | 65.4 [62.4, 68.5] | 0.22 | 86.1 | 76.9 | 56 324 | 5 862 |
| **h3c con proyección ortogonal hebbiana, τ 0.70 (etapa 5, [6.8](../README.md#68-proyección-ortogonal-hebbiana-etapa-5-segunda-prueba))** | **74.3** [72.4, 76.2] | 0.17 | 90.0 | 77.9 | 42 059 | 3 954 |
| h3c con proyección y necesidad, τ 0.70 (etapa 5, [6.9](../README.md#69-proyección-con-necesidad-y-mundo-con-recurrencia-etapa-5-tercera-prueba); candidata fuera del default) | 73.1 [70.6, 75.7] | 0.18 | 90.0 | 77.5 | 42 959 | 3 939 |
| **h3c con sueño con repaso generativo, Θ 30, r 16 (etapa 5, [6.13](../README.md#613-sueño-con-repaso-generativo-etapa-5-sexta-prueba); candidata fuera del default)** | **80.9** [78.9, 82.8] | 0.04 | 81.6 | 70.9 | 50 394 | 5 062 |
| **h3c con salida en log-odds y sueño (etapa 5, [6.18](../README.md#618-sueño-con-salida-en-log-odds-y-sueño-en-w4-etapa-5-octava-prueba))** | **87.6** [87.4, 87.8] | 0.05 | 92.5 | 88.4 | 20 547 | 5 061 |
| `h3c_lo_vm`, el default hasta la 0.3.0, sin sueño, semillas 30 a 39 ([6.23](../README.md#623-sueño-por-necesidad-etapa-5-novena-prueba)) | 63.1 [62.3, 63.9] | 0.27 | 88.6 | 80.4 | 60 018 | 2 610 |
| **`h3c_lo_vm` con sueño por necesidad, θ_on 0.02, semillas 30 a 39 ([6.23](../README.md#623-sueño-por-necesidad-etapa-5-novena-prueba); candidato fuera del default)** | **80.9** [80.7, 81.2] | 0.08 | 88.8 | 81.2 | 59 053 | 3 198 |
| `h3c_lo_vm`, el default hasta la 0.3.0, sin sueño, semillas 40 a 49 ([6.26](../README.md#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)) | 63.1 [61.8, 64.4] | 0.27 | 88.5 | 80.3 | 60 465 | 2 585 |
| **`h3c_lo_vm` con sueño de episodios, θ_on 0.02, semillas 40 a 49 ([6.26](../README.md#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)); default desde la 0.3.0, `h3c_lo_vm_se`** | **83.5** [83.2, 83.7] | 0.06 | 89.0 | 81.6 | 58 676 | 2 965 |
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
| h3c con marcado y captura, c 0.0001 (etapa 5, [6.7](../README.md#67-consolidación-por-marcado-y-captura-etapa-5-primera-prueba)) | 70.3 [68.6, 71.9] | 0.17 | 86.0 | 70.6 | 60 990 | 13 077 |
| **h3c con proyección ortogonal hebbiana, τ 0.90 (etapa 5, [6.8](../README.md#68-proyección-ortogonal-hebbiana-etapa-5-segunda-prueba))** | **81.9** [81.7, 82.2] | 0.04 | 85.4 | 68.1 | 61 000 | 9 393 |
| h3c con proyección y necesidad, τ 0.90 (etapa 5, [6.9](../README.md#69-proyección-con-necesidad-y-mundo-con-recurrencia-etapa-5-tercera-prueba); candidata fuera del default) | 81.6 [81.2, 81.9] | 0.04 | 85.2 | 67.9 | 61 000 | 9 372 |
| h3c con sueño con repaso generativo, Θ 30, r 16 (etapa 5, [6.13](../README.md#613-sueño-con-repaso-generativo-etapa-5-sexta-prueba); candidata fuera del default) | 78.5 [76.7, 80.2] | 0.02 | 77.5 | 67.0 | 56 560 | 14 224 |
| **h3c con salida en log-odds y sueño (etapa 5, [6.18](../README.md#618-sueño-con-salida-en-log-odds-y-sueño-en-w4-etapa-5-octava-prueba))** | **86.8** [86.5, 87.2] | 0.03 | 89.3 | 84.3 | 50 810 | 14 218 |
| `h3c_lo_vm`, el default hasta la 0.3.0, sin sueño, semillas 30 a 39 ([6.23](../README.md#623-sueño-por-necesidad-etapa-5-novena-prueba)) | 72.4 [71.0, 73.8] | 0.20 | 90.8 | 85.1 | 38 770 | 7 208 |
| **`h3c_lo_vm` con sueño por necesidad, θ_on 0.02, semillas 30 a 39 ([6.23](../README.md#623-sueño-por-necesidad-etapa-5-novena-prueba); candidato fuera del default)** | **86.1** [86.0, 86.3] | 0.05 | 90.9 | 85.3 | 37 080 | 8 034 |
| `h3c_lo_vm`, el default hasta la 0.3.0, sin sueño, semillas 40 a 49 ([6.26](../README.md#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)) | 71.4 [70.3, 72.5] | 0.22 | 90.7 | 85.0 | 37 520 | 7 192 |
| **`h3c_lo_vm` con sueño de episodios, θ_on 0.02, semillas 40 a 49 ([6.26](../README.md#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)); default desde la 0.3.0, `h3c_lo_vm_se`** | **87.6** [87.4, 87.7] | 0.04 | 91.0 | 85.9 | 33 780 | 8 021 |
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
| h3c con marcado y captura, c 10 (etapa 5, [6.7](../README.md#67-consolidación-por-marcado-y-captura-etapa-5-primera-prueba)) | 14.1 [10.5, 17.6] | 0.71 | 71.1 | 63.8 | 768 | 5 695 |
| h3c con proyección ortogonal hebbiana, τ 0.70 (etapa 5, [6.8](../README.md#68-proyección-ortogonal-hebbiana-etapa-5-segunda-prueba)); sin capturas | 19.0 [18.1, 19.8] | 0.96 | 95.9 | 81.9 | 474 | 5 253 |
| **h3c con sueño con repaso generativo, Θ 30, r 16 (etapa 5, [6.13](../README.md#613-sueño-con-repaso-generativo-etapa-5-sexta-prueba); candidata fuera del default)** | **75.0** [71.3, 78.6] | 0.08 | 81.1 | 70.2 | 496 | 7 045 |
| h3c con el mismo sueño y 50 ejemplos crudos por clase (control) | 72.1 [62.9, 81.4] | 0.18 | 86.6 | 71.6 | 550 | 6 900 |
| h3c con sueño y proyección con necesidad | 77.3 [71.9, 82.6] | 0.07 | 82.8 | 70.7 | 516 | 6 781 |
| h3c con salida en log-odds y sueño (diagnóstico posterior, [6.13](../README.md#613-sueño-con-repaso-generativo-etapa-5-sexta-prueba)) | 79.0 [73.8, 84.3] | 0.20 | 95.2 | 89.9 | 302 | 7 119 |
| h3c con salida en log-odds y sueño, semillas 10 a 29 ([6.18](../README.md#618-sueño-con-salida-en-log-odds-y-sueño-en-w4-etapa-5-octava-prueba)) | 77.1 [73.4, 80.8] | 0.23 | 95.6 | 89.8 | 285 | 7 047 |
| `h3c_lo_vm`, el default hasta la 0.3.0, sin sueño, semillas 30 a 49 ([6.23](../README.md#623-sueño-por-necesidad-etapa-5-novena-prueba)) | 36.7 [35.3, 38.2] | 0.57 | 82.6 | 42.6 | 889 | 3 877 |
| **`h3c_lo_vm` con sueño por necesidad, θ_on 0.02, semillas 30 a 49 ([6.23](../README.md#623-sueño-por-necesidad-etapa-5-novena-prueba); candidato fuera del default)** | **81.2** [80.1, 82.3] | 0.07 | 86.4 | 52.5 | 884 | 4 131 |
| `h3c_lo_vm`, el default hasta la 0.3.0, sin sueño, semillas 50 a 69 ([6.26](../README.md#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)) | 38.6 [37.1, 40.0] | 0.55 | 82.3 | 42.1 | 905 | 3 810 |
| **`h3c_lo_vm` con sueño de episodios, θ_on 0.02, semillas 50 a 69 ([6.26](../README.md#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)); default desde la 0.3.0, `h3c_lo_vm_se`** | **79.8** [78.4, 81.2] | 0.11 | 88.1 | 55.7 | 846 | 4 071 |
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
([3.7](../README.md#37-sueño-y-reorganización)).

**Etapa 5, primera prueba: marcado y captura** ([6.7](../README.md#67-consolidación-por-marcado-y-captura-etapa-5-primera-prueba)). Es la misma red con consolidación local: la
marca es la integral de camino de SI con la regla local, y la captura la dispara la sorpresa, sin
aviso de cambio de tarea. Las filas están en las tablas de arriba.

- En `pmnist_agem` sube el acierto final 18.5 puntos (IC [14.6, 22.4], 10 de 10), a 65.4 %. Queda
  17.5 sobre VAN, 2.9 debajo del EWC publicado y 23.7 debajo de A-GEM.
- En `pmnist_hlop` la calibración con 3 tareas eligió una fuerza que la deja apagada (c 0.0001).
  Con la corriente completa, en las semillas piloto, la mejor fuerza da +2.6 puntos.
- No cumple el criterio principal, que exigía los dos permutados, y se borró del código.
- Brecha que sigue abierta: 19 a 22 puntos contra EWC y SI locales, con gradiente y fronteras de
  tarea, y 24.9 contra HLOP.

**Etapa 5, segunda prueba: proyección ortogonal hebbiana** ([6.8](../README.md#68-proyección-ortogonal-hebbiana-etapa-5-segunda-prueba)). Es la misma red con un circuito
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
  candidata fuera del default ([6.9](../README.md#69-proyección-con-necesidad-y-mundo-con-recurrencia-etapa-5-tercera-prueba)).

**Salida en log-odds, el default desde 6.12** ([6.12](../README.md#612-error-de-salida-en-el-dominio-log-odds-prueba-formal)).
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

**Etapa 5, sexta prueba: sueño con repaso generativo** ([6.13](../README.md#613-sueño-con-repaso-generativo-etapa-5-sexta-prueba)). Es la misma red con un hipocampo de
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

**Etapa 5, octava prueba: el sueño con la salida en log-odds** ([6.18](../README.md#618-sueño-con-salida-en-log-odds-y-sueño-en-w4-etapa-5-octava-prueba)). Filas en las tablas de arriba.

- En los permutados, 87.6 % en el de A-GEM, a la par de SI local con gradiente y fronteras de tarea y
  1.5 puntos debajo de A-GEM, y 86.8 % en el de HLOP, 8.3 debajo de HLOP.
- En el dividido, 77.1 % con 20 semillas nuevas: aprende la última tarea (91.2 %) y olvida más las
  viejas. No supera con claridad al sueño con la salida de H3c.

**Etapa 5, novena prueba: el sueño por necesidad** ([6.23](../README.md#623-sueño-por-necesidad-etapa-5-novena-prueba)), con el default vigente.

- En el dividido, 81.2 % con 20 semillas nuevas y 1.83 repasos por muestra: +1.9 sobre GEN, 0.9
  debajo de ER y de GEN-MIR, sin guardar ejemplos, con 815 680 bytes de memoria en float64 contra
  392 000 de ER.
- En los permutados, 80.9 % en el de A-GEM (+17.8 sobre el default) y 86.1 % en el de HLOP (+13.8),
  con 0.15 y 0.09 repasos por muestra.
- No pasó al default: en W4 no cumple la no inferioridad.

**Etapa 5, décima prueba: el sueño de episodios, por necesidad y seguro** ([6.26](../README.md#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)), con el default vigente.

- En el dividido, 79.8 % con 1.95 repasos por muestra: +0.5 sobre GEN, 2.3 debajo de ER y 7.8 debajo de
  ER-MIR. Guarda 500 ejemplos en uint8, como ER: 473 200 bytes con el índice, contra 392 000.
- En los permutados, 83.5 % en el de A-GEM (+20.4 sobre el default; 5.6 debajo de A-GEM, con 2.4 veces su
  memoria) y 87.6 % en el de HLOP (+16.2; 7.6 debajo de HLOP).
- Es el default desde la versión 0.3.0. Las tablas de esta sección que dicen «default» son del anterior, sin sueño.

**Velocidad por modo local, en el default desde 6.14** ([6.14](../README.md#614-velocidad-propia-por-modo-local-prueba-formal)).
`h3c_lo_vm` contra `h3c_lo`, los dos calibrados con la secuencia completa, semillas 0 a 9
(metadato: 2026-12-21; resumen en `results/externo/resumen_modos.json`). Acierto en línea 80.5 % en
`pmnist_agem` (+5.0) y 84.9 % en `pmnist_hlop` (+13.5); acierto final 63.3, 72.1 y 37.5 %, este
último en `smnist_mir`, el doble que el control (18.8 %), con el acierto en línea cayendo a 42.1 %.

**Capa rala fija, medición** ([6.20](../README.md#620-capa-rala-fija-en-el-cerebro-prueba-formal)).
`h3c_lo_vm_ra`, el default con la entrada pasada por una capa fija de 1 024 unidades con 64 activas,
contra `h3c_lo_vm`, semillas 0 a 9 (metadato: 2026-12-22; resumen en
`results/externo/resumen_rala.json`). No entra en las tablas de arriba: no pasó al default. Acierto
final 48.2 % en `pmnist_agem` (−15.1 puntos), 60.8 % en `pmnist_hlop` (−11.3) y 35.1 % en
`smnist_mir` (−2.5, IC [−6.9, 2.0]); el acierto en línea cae de 21 a 32 puntos. Olvida menos, porque
cada tarea se aprende menos: en el dividido, el olvido baja de 55.3 a 8.4 %.

**Etapa 5, séptima prueba: proyección con necesidad y salida en log-odds**
([6.16](../README.md#616-proyección-con-necesidad-y-salida-en-log-odds-etapa-5-séptima-prueba)). `h3c_lo_hlopn`,
semillas 0 a 9 (resumen en `results/externo/resumen_etapa5_lo_hlopn.json`).

- `pmnist_hlop`: 86.0 %, +4.4 puntos sobre la proyección sola y +16.0 sobre la salida en log-odds
  sola, 10 de 10. Queda 9.2 debajo de HLOP (95.15 %), antes 13.6, y 1.3 sobre SGD sin protección.
  Justo después de cada tarea, 90.1 %.
- `pmnist_agem`: 76.7 %, +3.5 y +29.6. Queda 8.3 sobre el EWC publicado y 12.5 debajo de A-GEM.
- No gana: falla el control de daño en `pmnist_agem`, donde la tasa elegida aprende la primera
  tarea 6.0 puntos más lento que `h3c_lo`.

**Pong: DishBrain y RL profundo** ([6.19](../README.md#619-pong-banco-de-vida-real)). El protocolo es el de
[Kagan et al. 2022](https://doi.org/10.1016/j.neuron.2022.09.001) con el presupuesto de
[Khajehnejad et al. 2024](https://arxiv.org/abs/2405.16946): 20 minutos con unos 70 peloteos,
ventanas de 0 a 5 y 6 a 20 minutos, y el azar calibrado al control in silico. Largo medio del
peloteo en los minutos 6 a 20: el default, 1.34 (IC [1.23, 1.45]); las neuronas humanas, 1.14 y las
de ratón, 1.03 (leídos del gráfico publicado); DQN, A2C y PPO publicados, 0.70 a 0.78; DQN, A2C y
PPO implementados acá con la misma entrada, 7.04, 2.78 y 3.01. Escala: en Atari Pong con píxeles,
el banco de 100 000 actos (unas 2 horas de juego) va de −21 del azar a 15 de una persona y 13 a 19
de los mejores modelos del mundo ([Hafner et al. 2023](https://arxiv.org/abs/2301.04104), tabla 9).

**Juegos: MinAtar y Gymnasium** ([6.21](../README.md#621-batería-de-juegos-breakout-mountaincar-y-cartpole)).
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

**Velocidad en Pong contra el RL, con las dos candidatas** ([6.25](../README.md#625-velocidad-de-aprendizaje-repaso-despierto-y-tercer-factor-en-las-ocultas)). Golpes por peloteo en los minutos 6 a 20, 100
semillas nuevas: default 1.31 (IC [1.17, 1.45]), repaso despierto 1.42 (IC [1.24, 1.60]) y tercer factor 1.27 (IC
[1.16, 1.38]), contra 7.04 del DQN en las semillas de 6.19. La brecha sigue abierta.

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
agente = Agente(semilla=0)                    # CerebroTasas por defecto (4.1): período crítico, g3, log-odds, modos, vuelta que aprende y exploración (0.4.0), recuerdos, soltar, marco y repaso despierto (0.5.0)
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

**Tests.** `python -m pytest -q` corre `tests/`: 1 133 tests verdes y 3 salteados al publicar la 0.5.0 (2026-12-28). Incluye
tests de regresión bit a bit con golden en `tests/golden/`. En un procesador con otro redondeo, la comparación estricta
puede fallar sin que el código haya cambiado: con `BIOELASTIC_GOLDEN_RTOL=1e-4` se compara con esa tolerancia. El núcleo Rust y el banco de lenguajes
tienen sus propios tests en `nucleo/` y `bench/lenguaje/`.

**Motor Rust.** `bioelastic/dendritas/net.py` compila `nucleo/` con cargo. La equivalencia con el C
de referencia se verifica con `python nucleo/sync.py`.

**Variables de entorno.** Todo se corre con `OMP_NUM_THREADS=1`; las corridas largas se reanudan
con `--skip-existing`.

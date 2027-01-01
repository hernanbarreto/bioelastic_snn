[Registro experimental](README.md) · Resultados 6.36 a 6.43: desafíos sucesivos, versiones 0.4.0 y 0.5.0, y la 0.6.0 en medición

### 6.36 Una vida de desafíos: olvidar, descansar y recordar antes de aprender

Hasta acá cada juego se midió con una red recién nacida. Acá una sola red pasa de un desafío a otro sin reiniciarse y sin aviso. **El
default olvida: CartPole, dominado, cae de 0.950 a 0.033 de acierto después de aprender Pong. Es el mundo que faltaba para medir
cualquier pieza contra el olvido.** Se construyó una red que aprende según la suficiencia (regla 10 de
[2.5](02-principios.md#25-plan-de-investigación-por-etapas)) y que guarda lo que alcanza en ramas y lo prueba antes de aprender. **La primera versión gana
contra el olvido y pierde al cambiar de desafío: conserva 0.799 de CartPole, y en las visitas cortas acierta 0.15 menos que el default en
los dos Pong.** La segunda, que además reconoce por lo que ve, gana a la primera en las visitas de los tres desafíos y gasta tres veces menos en
aprender, pero medida entera contra el default 0.3.0 daña las visitas a Pong bajo, el Pong alto, el Pong que evoluciona y la quietud en CartPole. En la calle cerrada, donde se ve igual y cambia lo que hay que hacer, las ramas ganan en las tres medidas.
**Ninguna forma entra al default todavía.** Criterios en `experiments/desafios_criterios.json`, preinscritos antes de medir (13a0c15e), con sus
enmiendas; mundo en `bioelastic/mundo/desafios.py`; mecanismos en `suficiencia.py` y `ramas.py`; banco en `experiments/exp_desafios.py`;
diagnóstico en `experiments/diag_ramas.py`; resultados en `results/desafios/`; tests en `tests/test_desafios.py`. El default de esta sección
es el de la versión 0.2, sin sueño. Metadato: 2026-12-27.

**Lo que se leyó antes de diseñar** (regla 7 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas): lo que funcionó y dónde chocaron otros).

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
  [2.5](02-principios.md#25-plan-de-investigación-por-etapas), posterior, manda mirar el balance. La tabla de la vida entera es, entonces, una lectura que no estaba preinscrita.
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

- **Coincide con [6.34](06b-resultados-6.19-a-6.35.md#634-velocidad-por-modo-y-tasa-por-separado-qué-quitó-cada-cambio):** las ocultas en el crítico frenan la exploración. Con la vuelta que aprende las ocultas cambian cerca del doble cada
  1 000 pasos (3 semillas), pero que ese cambio sea la causa no está demostrado: en 6.34, congelar la corteza no alcanzaba.
- **No es la tasa ni la temperatura.** Con la tasa 0.3 el retorno queda en −459 (10 semillas). Las dos redes eligen casi al azar en los primeros 20 000 pasos, y subir la temperatura empeora: aprenden 0 de 20.

**La vuelta y la exploración, dos por dos** (`experiments/capas_juegos_sus_criterios.json`; semillas nuevas y pareadas, 60 vidas en Acrobot, MountainCar y Atrapar y 100 en
CartPole y Pong). Las redes con la vuelta usan la tasa 0.1 en todos los juegos, la que eligió la piloto de W4; las otras, la 0.3 del default. Exploración: la corregida de
[6.35](06b-resultados-6.19-a-6.35.md#635-el-silencio-de-la-vida-explorar-solo-cuando-nada-de-lo-que-pasa-enseña).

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
- **Decide el balance** (regla 13 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas)): gana en W4, Pong, CartPole, Acrobot, MountainCar y la vida de desafíos; en Atrapar aprende antes y empata al final; en el MNIST dividido gana o empata según la tasa. No pierde rendimiento en ninguno.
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

**Lo que se probó y se cayó** está en el [registro](07-resultados-negativos.md#7-registro-de-resultados-negativos), con fecha 2026-12-28. Las piezas no están en esta rama: siguen en `agent/buen-camino` y `agent/caida`, y el default no cambia hasta juzgar la red entera.

**Sin la ráfaga de base** ([6.38](#638-qué-es-necesario-auditoría-del-default)) la forma sirve igual: la ráfaga solo cambia el cálculo cuando recorta, y recorta a lo sumo el 4 % de las señales de una oculta. En 100
vidas piloto de W4, anticipación 0.974 sin ella y 0.973 con ella, y 40 % menos de energía al aprender.

**Qué parte hace falta** (regla 11 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas)). La vuelta que aprende, sí: sin ella la forma pierde 0.420, 0.123 y 0.086. Nacer
en columna gana en los tres bancos y cumple el criterio preinscrito, pero con la velocidad por modo suma poco (+0.017 en `habla`, +0.014 en `cifras`, +0.004 de
anticipación en W4 y nada demostrado en vida), menos que el margen de la regla 9. La decide la prueba con 4 y 6 capas, en curso. Otra prueba, preinscrita, pregunta cuándo conviene agregar una capa: problemas de
2 a 5 niveles contra redes de 1 a 5 ocultas con las mismas sinapsis (`experiments/capas_niveles_criterios.json`). Las vueltas, anticipar la capa de abajo y una cuarta capa con
las mismas sinapsis no suman a la forma y no entran.

Lo que sigue es cómo se llegó: la literatura, el diagnóstico y las piloto.

**Lo que se leyó** (regla 7 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas)). Solo trabajos abiertos y leídos en parte o enteros.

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
  pasadas con vistas nuevas: 0.493 y 0.487. La ventaja de tres capas de [6.1.5](06a-resultados-6.1-a-6.18.md#615-etapa-3-crédito-entre-capas) es contra una capa con cinco veces menos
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
   **Cómo se mantiene alineada** (`bioelastic/dendritas/profunda.py`). W e Y nacen al azar, por separado. En cada evento ΔW = η d x̃ᵀ e ΔY = ΔWᵀ: el mismo producto, calculado con señales que están en las dos neuronas. Es la regla de Kolen y Pollack con el decaimiento en cero (`olvido` 0), así que Y − Wᵀ no
   cambia nunca: vale lo que valía al nacer. No converge a la simetría exacta; el ángulo se achica porque lo aprendido, que es común, crece. **Dos límites.** Supone que las dos sinapsis hacen el mismo cambio, sin ruido ni error entre ellas, y eso en el tejido no está mostrado. Y no se midió qué pasa si difieren, ni el ángulo entre
   Y y Wᵀ a lo largo de una vida con la versión vigente.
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
  [6.1.2](06a-resultados-6.1-a-6.18.md#612-fase-4-aprendizaje-predictivo-por-capa-y-campos-receptivos-locales): allá el objetivo propio de cada capa colapsó la tercera en LPL. Lo que evita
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
energía, la norma del paso y las ocultas en el actor. La necesidad de información, la parte prospectiva del hambre, la modulación por emoción y las entradas no sensoriales quedan: no está demostrado que sobren. La regla 11 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas) pide que cada función
del default haga falta, y que se pruebe sacándola. Antes de medir, de 27 funciones y partes, 6 tenían la necesidad demostrada en la red vigente, 6 contra un default que
ya no es, y 15 nunca se habían probado sacándolas. Dos de esas 15 no hacen nada por el aprendizaje, por construcción, y son una parte grande del
gasto. Criterios en `experiments/necesaria_criterios.json`; banco en `experiments/exp_necesaria.py`; cada pieza se saca con
`CerebroTasas(sin=("pieza",))`, con genes o con los argumentos que ya había; tests en `tests/test_necesaria.py`. Con nada sacado, el default es
el mismo bit a bit. Metadato: 2026-12-27.

**Qué se tomó como red vigente.** La 0.3.0, y también la 0.2.0, que es la misma sin sueño: en W4 y en Pong el sueño no cambió la vida, la anticipación ni el
nivel en más del 10 % ([6.26](06b-resultados-6.19-a-6.35.md#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)).

**A. Necesidad demostrada en la red vigente.**

| Función | Para qué está | Qué se pierde al sacarla | Dónde |
|---|---|---|---|
| Ocultas que aprenden, con la vuelta fija al azar | Rasgos para anticipar y actuar | Pong: el criterio llega en 34 725 pasos contra 18 900 (100 pares), y −1.4 niveles de 14 [−2.3, −0.5] (30 pares) | [6.19](06b-resultados-6.19-a-6.35.md#619-pong-banco-de-vida-real) |
| Ocultas en la lectura del actor y del crítico, juntas | Que la acción use lo aprendido | Pong, 10 pares: 11 500 pasos de atraso [6 498, 16 502]. Cada una por separado, nunca | [6.19](06b-resultados-6.19-a-6.35.md#619-pong-banco-de-vida-real) |
| Velocidad por modo, las tres capas juntas | Que los modos fuertes no tapen a los débiles | W4, 40 pares: −14 134 pasos de vida [−17 748, −10 519] y −0.165 de anticipación. Por capa, nunca | [6.34](06b-resultados-6.19-a-6.35.md#634-velocidad-por-modo-y-tasa-por-separado-qué-quitó-cada-cambio) |
| Tasa 0.3 en lugar de 0.1 | Un valor, no una función | W4, 40 pares: −4 832 pasos [−8 166, −1 497] | [6.34](06b-resultados-6.19-a-6.35.md#634-velocidad-por-modo-y-tasa-por-separado-qué-quitó-cada-cambio) |
| Sueño de episodios, entero | No olvidar | Bancos: −41.2, −20.4 y −16.2 puntos. Ninguna parte por separado | [6.26](06b-resultados-6.19-a-6.35.md#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba) |
| Actor que aprende del premio | Actuar | No se sacó: sin él, en los juegos nada elige el acto. El control al azar acierta 0.44 en Pong, contra 0.965 | [6.19](06b-resultados-6.19-a-6.35.md#619-pong-banco-de-vida-real) |

**B. Demostrada solo contra un default viejo.**

| Función | Para qué está | Última vez que se sacó, y contra qué | Qué dio |
|---|---|---|---|
| Salida en log-odds | Desaprender lo saturado | [6.12](06a-resultados-6.1-a-6.18.md#612-error-de-salida-en-el-dominio-log-odds-prueba-formal): W4, 272 pares, tasa 0.1 y sin modos | +7 592 pasos y +0.187. Volver a la de ráfagas no simplifica la red |
| Compuerta g3, entera | Gastar menos | [6.17](06a-resultados-6.1-a-6.18.md#617-la-etapa-4-con-la-salida-en-log-odds-la-compuerta-en-w4): W4, 272 pares, sin modos. El chequeo con el default está preinscrito y sin correr | 30 % menos de energía de aprender y −0.016 de anticipación |
| Necesidad de información en g3 | Aprender donde el error es grande | [6.2.6](06a-resultados-6.1-a-6.18.md#626-necesidad-3-confirmación-del-cerebro-y-compuerta-por-defecto): W2, 33 pares, salida de ráfagas | Sin ella, −0.057 de anticipación contra aprender siempre |
| Parte prospectiva del hambre | Aprender antes de la escasez | 6.2.6, sin compararlas entre sí | Solo el hambre de ahora: −3 966 pasos contra aprender siempre |
| Período crítico | No perder el primer tercio de la vida | [6.2.9](06a-resultados-6.1-a-6.18.md#629-necesidad-6-período-crítico-y-salida-de-la-etapa-4): W2, con otras semillas que la prueba sin él; nunca pareado | La pérdida inicial pasa de −0.066 a 0.000 |
| Prioridad del repaso | Repasar lo más débil | [6.13](06a-resultados-6.1-a-6.18.md#613-sueño-con-repaso-generativo-etapa-5-sexta-prueba): 3 semillas piloto, con otro hipocampo | De 0.758 a 0.848 |

**C. Nunca probadas sacándolas.** El gasto es la parte de los spikes de la red, de vidas ya medidas.

| Función | Para qué está | Qué se sabe hoy | Gasto |
|---|---|---|---|
| Segunda propagación al aprender | Volver a activar la entrada anterior cuando llega el símbolo | Repite cuentas ya hechas: ningún peso cambia entre percibir y aprender. Sin ella, los pesos salen iguales bit a bit (test) | 29 % en W4, 28 % en CartPole, 33 % en Pong y 43 % en MountainCar |
| Ráfaga de base (pb 0.5) en las ocultas | Llevar el signo de la enseñanza | Solo se distingue de la alineación por feedback si recorta, y no recorta: 0 de 1.6 millones de valores en cuatro juegos, con un máximo de 0.38 sobre 0.5, y en ningún evento de W4 con el default de 6.12 ([8.1](08-trabajo-en-curso.md#81-trabajo-en-curso)) | 60 % de cada spike que se cobra por las unidades |
| Segunda oculta | Combinar lo combinado | Con la regla vigente, dos ocultas dan 0.494 y una con las mismas sinapsis 0.593, en 3 piloto fuera del cerebro (rama `agent/capas`) | 35 a 53 % de percibir |
| Necesidad de energía en g3 | Aprender con hambre | En Pong es mayor que 0 en el 99.7 % de los pasos ([6.30](06b-resultados-6.19-a-6.35.md#630-modo-de-bajo-consumo-la-deuda-baja-la-actividad-de-las-ocultas)): deja a la compuerta sin función. Contradice la regla 10 | Mantiene abierto el aprendizaje, hasta el 41 % |
| Circuito lateral, por capa | Ver arriba | Nada por capa | 8 a 15 % |
| Modos «aprender» y «consolidado», con histéresis | Abrir del todo cuando hay mucho por aprender | Se superponen con el período crítico: los dos abren al nacer | — |
| Temperatura por emoción | Explorar cuando va mal | En una vida corta de W4 y de CartPole queda entre 0.44 y 0.52, contra 0.5 fija. En redes maduras de Pong, fija en 0.5 da 47 errores contra 51 ([6.24](06b-resultados-6.19-a-6.35.md#624-regulación-compuerta-de-la-acción-y-temperatura-por-la-tendencia)) | 0 |
| Ganancia de la plasticidad por la activación | Aprender más de lo intenso | Multiplica por 1.0 a 1.3; en Breakout, hasta 1.8 | 0 |
| Premio por progreso al aprender | Curiosidad | Existe solo en el agente de W4. En los juegos el progreso no dio señal ([6.29](06b-resultados-6.19-a-6.35.md#629-curiosidad-por-progreso-al-aprender-y-el-valor-de-lo-desconocido)) | 0 |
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
le costaron 3 624 pasos de vida, y por eso quedó fuera ([6.20](06b-resultados-6.19-a-6.35.md#620-capa-rala-fija-en-el-cerebro-prueba-formal)). La no inferioridad del sueño en W4 se midió sin ese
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
- **Una tensión abierta con la regla 10** de [2.5](02-principios.md#25-plan-de-investigación-por-etapas), que pide que la energía baja, por sí sola, no abra el aprendizaje. Al cruzarse la calle, la red falla, deja de cobrar y le baja la energía: el hambre avisa del fallo, aunque tarde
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

**El balance de la red reducida** (regla 13 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas)), contra la vigente y en orden de prioridad.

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
- **La causa es el premio.** El premio del actor es lo que baja el impulso de energía. Con la reserva llena, acertar no premia ([6.30](06b-resultados-6.19-a-6.35.md#630-modo-de-bajo-consumo-la-deuda-baja-la-actividad-de-las-ocultas)). En 10 vidas piloto de Pong, descriptivo:

| Pong, 50 000 pasos | Premio medio por acierto | Aciertos casi sin premio | Pasos con la reserva llena |
|---|---|---|---|
| 0.4.0 | 6.69 | 2 % | 2 % |
| Reducida | 1.24 | 64 % | 48 % |
| Reducida, paga igual | 6.83 | 3 % | 2 % |
| Reducida, compuerta por fallo | 1.26 | 54 % | 44 % |

- **Qué cambia.** La red aprende a actuar porque pasa hambre: la que gasta menos vive mejor y aprende más despacio. Mientras el premio salga del hambre, ahorrar cuesta aprendizaje. La pieza que falta es la del punto 24 de [Lo que sigue](01-resumen-y-plan.md#lo-que-sigue): que acertar
  o fallar en el propio desafío premie aparte de la energía. La prueba que lo refutaría: que con ese premio la reducida siga atrasada.
- **Contra la 0.3.0** la reducida empata en la secuencia (5 114 pasos menos [−452, 10 680]) y en la calle, termina CartPole 28 puntos más arriba y llega 8 980 pasos después a su umbral, con un tercio de la energía de aprender.
  La vara es la 0.4.0, que ya es la vigente.
- **La 0.4.0 llega más tarde al umbral de CartPole** que la 0.3.0, 9 924 pasos [9 159, 10 690], y termina 38.4 puntos más arriba [31.4, 45.4].

**Cómo se corrió.** Todo con el núcleo en Rust ([4.6](04-arquitectura.md#46-la-vida-entera-en-rust)). Antes se comprobó, contra la referencia en Python y bit a bit, que da la misma vida en las 51 combinaciones de mundo y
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
  Es la misma falla que tenía la salida de la corteza antes del error en log-odds ([6.12](06a-resultados-6.1-a-6.18.md#612-error-de-salida-en-el-dominio-log-odds-prueba-formal)).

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
| W4: etapa 4, salida en log-odds, velocidad por modo, compuerta g3 ([6.2](06a-resultados-6.1-a-6.18.md#62-mundo-digital-y-etapa-4), [6.12](06a-resultados-6.1-a-6.18.md#612-error-de-salida-en-el-dominio-log-odds-prueba-formal), [6.14](06a-resultados-6.1-a-6.18.md#614-velocidad-propia-por-modo-local-prueba-formal)) | Ninguna del rótulo de los juegos | Se sostiene. La red anticipa lo que percibe |
| Bancos: olvido, sueño, consolidación, proyección ([6.7](06a-resultados-6.1-a-6.18.md#67-consolidación-por-marcado-y-captura-etapa-5-primera-prueba) a [6.26](06b-resultados-6.19-a-6.35.md#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)) | De las etiquetas del banco | Se sostiene como aprendizaje con etiquetas, que es lo que ahí se compara |
| Pong y la batería contra DQN y AC(λ) ([6.19](06b-resultados-6.19-a-6.35.md#619-pong-banco-de-vida-real), [6.21](06b-resultados-6.19-a-6.35.md#621-batería-de-juegos-breakout-mountaincar-y-cartpole)) | **Fuerte** | **La comparación no es pareja: esos métodos reciben la misma entrada y no reciben el símbolo.** Donde la red pierde, la conclusión se sostiene. Donde gana, falta repetirla sin símbolo o dándoselo también a ellos |
| Las ocultas que aprenden hacen falta en Pong ([6.19](06b-resultados-6.19-a-6.35.md#619-pong-banco-de-vida-real)) | **Fuerte** | Vale con el símbolo. Sin él no aprenden: la necesidad demostrada es la de ocultas enseñadas por la interfaz |
| La vuelta que aprende, en los juegos ([6.37](#637-capas-que-pagan-la-vuelta-del-error-que-aprende)) | **Fuerte** | Lo que baja por la vuelta es el error del símbolo. En W4 y en los bancos de capas la ganancia no depende de los juegos |
| Transferencia de la red actual ([6.39](#639-usar-lo-aprendido-en-otro-problema-de-dónde-sale-lo-común)) | **Total, medida** | Sin símbolo no hay |
| Compuerta de información, modos y sorpresa, en los juegos | Media | La señal es el error de anticipar el símbolo. En W4 no cambia nada |
| Sueño de episodios, en los juegos ([6.26](06b-resultados-6.19-a-6.35.md#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)) | Media | El hipocampo ordena sus episodios por símbolo y se sondea con él. Que no dañe Pong está medido con símbolo |
| Vida de desafíos y ramas ([6.36](#636-una-vida-de-desafíos-olvidar-descansar-y-recordar-antes-de-aprender)) | Media, sin medir | Los juegos usan los mismos cuatro números para cosas distintas. Parte de lo que se pisa en la corteza puede venir de ese choque. Lo que se perdía estaba sobre todo en la acción, que no lee el símbolo |
| Exploración, curiosidad y silencio de la vida ([6.28](06b-resultados-6.19-a-6.35.md#628-curiosidad-y-memoria-temporal-la-novedad-como-premio-y-la-predicción-larga) a [6.35](06b-resultados-6.19-a-6.35.md#635-el-silencio-de-la-vida-explorar-solo-cuando-nada-de-lo-que-pasa-enseña)) | Débil | Leen las líneas y la energía. El contraste es entre dos redes que reciben el mismo símbolo; que la diferencia sea igual sin él no está medido |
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

### 6.41 La red entera: recuerdos, soltar y marco juntos

**La 0.4.0 con recuerdos, soltar y marco domina antes que cualquiera de las anteriores un desafío nuevo que se parece por dentro a uno viejo y se ve distinto, y también el que se ve igual y pide lo contrario. En la secuencia de siempre empata con
los recuerdos solos.** Pierde un poco en la anticipación de W4, en la quietud de CartPole, en atrapar suelto y en Pong bajo, y conserva peor que los recuerdos solos dos mundos que se ven iguales. **Con el repaso repartido es el default de la 0.5.0.** Metadato: 2026-12-27 y 2026-12-28.

Criterios en `experiments/entera_criterios.json`, subidos antes de medir (ada5c834); banco en `experiments/exp_entera.py`; vidas en `results/entera/`; tests en `tests/test_transferencia.py`. La red da lo mismo en Python y en el núcleo, bit a bit, en vidas
cortas que pasan por guardar, probar y aprender en una copia. Decide la regla 13 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas): el balance contra la red vigente en la vida entera.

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

**Sobre la base del escalón 1, la 0.5.0 con `separa`, horizonte y repaso, se sostiene** (diseño, semillas 41530 a 41570, ± error estándar; positivo es a favor). «Ubicarse» es la onda y averiguar; «elegir» le suma los turnos y `nunca_visto`.

| Mundo | Vidas | Ubicarse contra la base | Elegir contra la base |
|---|---|---|---|
| Familia sin símbolo, pasos en dominar los tres | 40 | +3 039 ± 1 650 | +3 693 ± 1 520 |
| Familia con símbolo, pasos en dominar los tres | 40 | +2 667 ± 738 | +2 775 ± 723 |
| Espejo, pasos en dominarlo | 40 | +990 ± 181 | +994 ± 166 |
| Atrapar suelto, acierto en toda la vida | 30 | +0.054 ± 0.003 | igual |
| Secuencia, pasos en dominar las cinco | 30 | +1 405 ± 2 680 | −3 907 ± 3 120 |
| Secuencia, lo que sabe al final | 30 | **−0.013 ± 0.006** | −0.008 ± 0.006 |
| Secuencia, CartPole al final | 30 | **−0.029 ± 0.013** | **−0.026 ± 0.010** |
| Pong que evoluciona, nivel | 30 | −0.20 ± 0.35 | −0.23 ± 0.35 |

- **Elige en los tres, con más margen que sobre la 0.6.0.** Con la que estorba última, contra la recién nacida, 40 vidas: atrapar +0.171 ± 0.028, esquivar +0.090 ± 0.016 y Pong +0.105 ± 0.017. La base sola: −0.181, −0.332 y −0.237. En W4, 20 vidas idénticas.
- **`separa` hace falta para la secuencia y no para lo demás.** Sin él, elegir da +0.148, +0.104 y +0.080, y las familias no cambian; la secuencia pierde 9 265 ± 3 070 pasos.
- **La vuelta del espejo.** Con turnos, los primeros 100 intentos al volver a atrapar dan −0.052 ± 0.029 contra ubicarse solo. No es que dude al volver: en 34 de 40 vidas ya venían distintas de la fase del espejo, y que no busque cuando retoma su propia rama no lo cambia de forma demostrada (+0.023 ± 0.015). Que los turnos no empiecen si alguna guardada vio esas líneas rompe
  elegir: atrapar −0.111 ± 0.025 y esquivar −0.229 ± 0.020, porque la primera copia que se guarda ya las vio. Ninguna de las dos entra.
- **Preinscripto y sin lanzar,** junto con los actos: `experiments/version07_criterios.json` ([6.43](#643-la-060-horizonte-aprendido-y-repaso-hacia-atrás)).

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


**Tres vidas de la 0.5.0,** en video hasta la 0.6.0. En cada una se muestra la vida más cercana a la mediana de lo que mide: lo que sabe de CartPole después de los otros juegos, el nivel final y el retorno final. Los empates se resuelven por los pasos hasta dominar los cinco desafíos, si se midieron, y por la semilla menor. En los primeros 10 intentos al volver a CartPole, de 200 pasos cada uno, no falla ninguno en 235 de 300 vidas con la 0.5.0 y en 2 con la línea de base.

**Videos de la 0.5.0** (`results/version05/videos/`, `experiments/videos_v05.py`). Cada vida grabada repite, con el default del paquete, los números de la vida medida. La regla de elección es la vida más cercana a la mediana de lo que el video muestra. **En «No olvidar» la regla se cambió después de ver un video:** la primera, por
pasos hasta dominar los cinco desafíos, daba la semilla 61236, que al volver a CartPole falla 7 de sus primeros 14 intentos. La publicada, 61417, no falla. Por eso la figura informa la proporción: 235 de 300 vidas no fallan ninguno de los primeros 10.

### 6.42 El resultado del propio desafío como premio

**A la red que ahorra, acertar casi no la premia** ([6.38](#638-qué-es-necesario-auditoría-del-default)): el premio del actor es lo que baja el hambre. Acá se agrega un premio que sale del propio resultado. **Premiar acertar más de lo que venía
acertando gana, y premiar cada cobro aunque no haya hambre daña.** Es una etapa que ordena, con 60 vidas por brazo; no confirma. La pieza está apagada, con tests (`senales.Logro`, `logro=dict(contra=2.0)`), igual en Python y en Rust. Criterios en
`experiments/logro_criterios.json`; banco en `experiments/exp_logro.py`; resultados en `results/logro/`. Metadato: 2026-12-28.

**Qué siente.** Ningún mundo avisa que se acertó. La red lee su energía y su gasto: cobró, recibió un golpe, o gastó sin cobrar el doble de lo que está en juego. El resultado u es lo cobrado o lo perdido sobre lo que está en juego, sin unidades. Con la reserva llena el
mundo recorta el pago: sabe que cobró, porque gastó y la energía no bajó, y no cuánto; lo valúa como lo último que recuerda. No siente que un intento terminó: en MountainCar y Acrobot, quedarse sin tiempo es solo no cobrar.

**Tres formas.** *Piso*: cobrar premia por lo menos a u. *Contra*: suma b (u − m), con m la media de los últimos resultados; se apaga al dominar y vuelve si falla. *Ambas*.

**Lo que se leyó antes** (regla 7 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas)).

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

### 6.43 La 0.6.0: horizonte aprendido y repaso hacia atrás

**La 0.6.0 es la 0.5.0 con un horizonte que sale de su experiencia, el repaso hacia atrás del camino que funcionó y un marco que vuelve a separar las cosas al abrir otra rama (`separa`).** Domina y sostiene MountainCar, que la 0.5.0 no dominaba, sin morir más en W4 de forma demostrada. Pierde en Acrobot. Es lo que quedó de un paquete de cuatro piezas que ganó casi todo y murió más en W4: entra por escalones (regla 14 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas)).

Criterios subidos antes de medir en `experiments/conjunta_criterios.json`, banco en `experiments/exp_conjunta.py`, vidas en `results/conjunta/`. Metadato: 2026-12-28.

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
| Gasto de cómputo por paso, spikes y sinapsis | 0.000894 | 0.000898 | +0.4 %, demostrado |

- **La red medida lleva también `separa`,** la corrección del marco. En W4 no hay marco y no actúa: con y sin ella, 100 vidas idénticas.
- **Cumple las tres condiciones escritas:** no muere más de forma demostrada, el lado malo del intervalo no pasa de 1 punto, y no pierde vida ni muere antes de forma demostrada. Las muertes tempranas apuntan para el lado malo, sin demostrarse.
- **Costo conocido:** en Acrobot, 11 de 100 vidas de diseño quedan trabadas en un camino mediocre, contra 2 de la 0.5.0. Las trabadas no encuentran nunca el camino corto. En otra tanda de 200 vidas de diseño, practicar con el triple de azar las baja de 20 a 10; premiar llegar antes, solo, no cambia nada (20). No está confirmado.

**Escalón 1 en los otros trece mundos: entra.** Semillas nuevas, 126000 a 127479. La tabla principal está en el [README](12-comparaciones-de-la-0.6.0.md#41-qué-cambia-respecto-de-la-050); acá, lo que falta ahí. Diferencia: 0.6.0 menos 0.5.0.

| Mundo | Medida | Pares | 0.6.0 | 0.5.0 | Diferencia |
|---|---|---|---|---|---|
| Secuencia | lo que sabe al final | 200 | 0.946 | 0.940 | sin demostrar |
| Secuencia | décimo peor en dominar las cinco | 200 | 67 276 | 71 854 | |
| Secuencia | no la dominan | 200 | 1 | 0 | sin demostrar |
| CartPole | pasos en dominarlo | 100 | 34 200 | 35 400 | −1 200 [−4 820, 2 410] |
| CartPole | llegan a dominarlo | 100 | 82 % | 70 % | +12 puntos [−1, 25] |
| CartPole | acierto final | 100 | **0.823** | 0.756 | +0.067 [0.015, 0.118] |
| MountainCar | llegan a dominarlo | 100 | **99 %** | 45 % | +54 puntos [43, 65] |
| MountainCar | décimo peor en dominarlo, tope 100 000 | 100 | 23 064 | 100 000 | |
| MountainCar lento | pasos en dominarlo, tope 400 000 | 40 | **33 700** | 400 000 | −366 000 [−371 000, −362 000] |
| Pong, dificultad fija | fallos después de dominarlo, diferencia | 200 | **menos** | | −0.0017 [−0.0034, −0.0001] |
| Familia, sin símbolo | pasos en el tercero | 200 | 8 492 | 8 142 | +350 [−410, 1 110] |
| Atrapar, su espejo y Pong | pasos en dominar los tres | 100 | 18 420 | 17 280 | +1 140 [−260, 2 530] |
| Acrobot | décimo peor en dominarlo | 100 | 7 026 | 19 883 | |
| Acrobot | terminan con un camino de más de 130 pasos | 100 | 12 | 2 | |

- **Regla 11, las dos piezas quedan.** En MountainCar, sin el repaso tarda 31 400 pasos más [24 300, 38 500] y sin el horizonte 39 100 más [33 800, 44 400]. En Acrobot el horizonte solo daña, 7 de 100 vidas no lo dominan, y el repaso lo arregla. En CartPole el repaso no actúa: con él y sin él, 100 vidas idénticas.
- **Lo que cuestan.** En las familias sin símbolo gasta más en aprender, 3 % y 14 %. En CartPole ya dominado y sin cambios, lo que decide se mueve más, 0.047 contra 0.016 [+0.001, +0.062].
- **Lo publicado es lo medido.** `experiments/verificar_conjunta.py 3` repite vidas de los catorce mundos con los argumentos por defecto y con `DEFECTO_050`: 110 iguales, ninguna distinta.

**La 0.6.0 contra la 0.4.0.** Criterios en `experiments/version06_criterios.json`, vidas en `results/version06/`, 100 pares nuevos por mundo, semillas 128000 a 128499. Mantiene lo que la 0.5.0 había ganado en memoria y transferencia, y su pérdida en el espejo: en los primeros 40 intentos al volver acierta 0.236 contra 0.392. La tabla está en el [README](12-comparaciones-de-la-0.6.0.md#42-memoria-y-uso-de-lo-aprendido-respecto-de-la-040).

**Las vidas trabadas de Acrobot.** En 200 vidas de diseño por forma, terminan con un camino de más de 130 pasos:

| Forma | Trabadas de 200 |
|---|---|
| 0.5.0 | 3 |
| 0.6.0 | 20 |
| Triple de azar siempre al practicar | 10 |
| Premiar llegar antes | 20 |
| Las dos | 7 |
| Triple de azar solo cuando una vuelta no mejoró | 20 |

Las trabadas casi no encuentran el camino corto: antes del paso 30 000 llegan en menos de 120 pasos 0.6 veces en promedio, contra 171 las demás. El triple de azar siempre cuesta en CartPole y en la secuencia, así que no entra. Por qué no sirve cuando se suma solo si una vuelta no mejoró, no está aislado.

**Escalón 2, el azar que baja.** Que vuelva a subir cuando la red anticipa peor que antes no sirvió en ninguna de tres formas: mueren 23, 39 y 56 de 600, contra 14 sin bajarlo.

**Escalón 2, segunda medición: tampoco pasa.** El azar que baja en cada rama y no baja con necesidad, sobre la 0.6.0. Preinscrito, 6 000 pares nuevos, semillas 200000 a 205999, IC del 97.5 %. Mueren 234 vidas solo con la pieza, 116 solo sin ella y 8 con las dos.

| W4 | 0.6.0 | Con la pieza | Diferencia |
|---|---|---|---|
| Mueren antes de terminar | **124 (2.07 %)** | 242 (4.03 %) | +1.97 puntos [1.27, 2.66] |
| Mueren antes de los 10 000 pasos | **12** | 27 | +0.25 puntos [0.02, 0.48] |
| Pasos vividos | **29 800** | 29 550 | −253 [−342, −164] |
| Acierto al anticipar | 0.9624 | **0.9647** | +0.0023 [0.0019, 0.0027] |

No entra, y los otros mundos no se corren. Cómo mueren, en 80 de las 234 que mueren solo con la pieza, repetidas paso a paso (`experiments/diag_w4_azar.py`). Es exploratorio, y están elegidas por haber muerto:

- **No es por darse por sabida.** La rama está dada por sabida en 1 a 2 % de los últimos 5 000 pasos, igual que sin la pieza.
- **No es por quedarse en una fuente.** Cambia de fuente menos que la 0.6.0 en la vida normal (43 contra 68 veces cada 1 000 pasos), pero más en los últimos 300 pasos. Los golpes de amenaza no aumentan.
- **Caen después de un cambio de reglas.** Mueren a los 200 pasos del último cambio (mediana); 52 de 80, después de reglas nuevas. En los 50 pasos que siguen a reglas nuevas yerran 2.2 apuestas, contra 1.1 de la 0.6.0 en las mismas vidas. En 60 vidas en que sobreviven las dos la diferencia es chica, 1.2 contra 1.1.
- **El azar vuelve tarde.** En esos 50 pasos tiene el 80 % del azar. Lo recupera entero cuando la energía ya bajó a 0.51 (mediana); de ahí a la muerte pasan 255 pasos.
- **Dos finales.** En 45 vidas, seis o más apuestas erradas en los últimos 300 pasos. En las otras 35, pocas erradas y muchos actos de apostar que no cuentan, 35 contra 10: gasta más de lo que gana.
- **El mundo no castiga de más.** Al morir casi nunca tenía energía ganada sin cobrar: 6 de 80 tenían una apuesta entera o más pendiente. Apostar donde no queda nada cuesta el acto y no da ninguna señal.

**Notar que los actos cambiaron de efecto** (`actos`, rama `agent/actos`; diseño, sin confirmar; preinscripción en `experiments/version07_criterios.json`, sin correr; IC del 97.5 %). En cada paso la red sabe qué quiso hacer y ve qué pasó, y compara las dos cosas, como la copia eferente (Crapse y Sommer 2008, https://doi.org/10.1038/nrn2457).
Aprende qué efecto tiene cada acto en cada lugar. Cada asignación posible de actos a intenciones es una explicación, y la inversión es una más. Si otra explica mucho mejor los veinte últimos efectos, usa para cada cosa el acto que ahora la hace. Es una prueba: si el acto nuevo hace lo de siempre, todo vuelve a como estaba.

Atrapar, atrapar con los actos cambiados y otra vez atrapar. Aciertos en los primeros 40 intentos, sin la pieza → con ella, 20 pares, semillas 19000 a 19019, no usadas para ajustarla (código ed576e55):

| Cambio | Sobre la 0.5.0, al cambiar | Al volver | Sobre el paquete de cuatro piezas, al cambiar | Al volver |
|---|---|---|---|---|
| Izquierda y derecha invertidas | 0.17 → 0.95 (±0.04) | 0.24 → 0.96 (±0.09) | 0.17 → 0.90 (±0.14) | 0.26 → 0.88 (±0.17) |
| Tres actos rotados | 0.03 → 0.95 (±0.03) | 0.41 → 0.95 (±0.17) | 0.05 → 0.92 (±0.12) | 0.49 → 0.93 (±0.19) |
| Dos permutados | 0.18 → 0.95 (±0.07) | 0.53 → 0.95 (±0.12) | 0.24 → 0.91 (±0.12) | 0.52 → 0.88 (±0.14) |

- **Falsas alarmas**, 40 vidas por mundo y base, semillas 19000 a 19039: Pong, 1 y 0; la secuencia, 0 y 1; atrapar, 1 y 8; la familia muda, 8 y 9. Las vidas con alguna no difieren de su par de forma demostrada, pero son pocas: en la familia muda, −788 pasos ± 5 090. W4 y CartPole salen idénticas (20 pares): en W4 no hay actos opuestos y la pieza no existe.
- **Un acto muerto:** acierta igual. Al volver tarda unos 400 pasos más en las dos bases (±816 y ±675, 40 pares): puede haber un costo, y verlo pide unos 450 pares.
- **Efecto doble:** no se ve diferencia.
- **Pong con los mandos invertidos: no lo nota.** La red ve la pelota respecto de la paleta, y la paleta queda contra un extremo: no se mueve nada en el 93 % de los pasos, contra el 65 % antes. En los primeros 200 efectos «invertido» no explica mejor que «igual» lo que ve (mediana −22, 12 vidas). Sosteniendo cada acto diez pasos sí: de +5 a +109 en
  4 vidas, y de −34 a −54 sin invertir. Lo que falta es probar los actos a propósito cuando nada explica lo que se ve (`experiments/diag_actos.py`).
- **Dos ejes, uno solo invertido** (`buscar.py`, 4 vidas, código posterior a la tabla): acierta de 0.98 a 1.00 en los primeros 40 intentos, contra 0.08 a 0.15 sin la pieza, y de 0.83 a 1.00 al volver. Antes lo aprovechaba en 1 de 6: la vara recordaba para siempre un pico de cuando aprendía. Ahora se olvida despacio (5 000 efectos) y pide cinco
  veces lo más alto, en lugar de tres. Con esa vara, sobre la 0.5.0 con separa, horizonte y repaso, la tabla se repite (8 pares por cambio) y la familia muda no muestra pérdida: −443 pasos ± 2 210, 24 pares.
- **De qué números depende.** En registros de 24 vidas por mundo y 6 de dos ejes: olvidar la vara en la mitad o el doble de pasos cambia poco (nota 72 y 70 de 72 cambios, contra 72). El margen sí pesa: con la mitad nota todo y salta de más (en Pong, 11 de 24 vidas contra 0); con el doble pierde 10 de 72, y la mitad de los de dos ejes.
- **Un acto muerto, sobre la 0.5.0 con separa, horizonte y repaso:** al volver tarda 549 pasos más (± 493, 60 pares). Es un costo demostrado en diseño.

**Tantear: probar los actos a propósito** (`tantea`, apagado; diseño, semillas 25000 a 25059, no usadas para ajustarlo; misma base; IC del 97.5 %). En Pong, jugando, no hay cómo saber que los mandos se invirtieron; sosteniendo cada acto veinte pasos sí. La red lo hace si lo que hace dejó de mover algo **y** lo que sabía dejó de alcanzar.
Ninguna de las dos alcanza sola: perder en un juego más difícil es normal, y no moverse puede ser esperar. Primero prueba lo que ya sabe; no tantea en líneas que no conocía, ni donde los efectos no dicen qué acto los hizo, como en CartPole; y mientras tantea sus fallos no juzgan a la rama ni enseñan.

| Mundo | Base | Con `actos` y `tantea` | Diferencia |
|---|---|---|---|
| Pong invertido, primeros 40 intentos | 0.32 | 0.71 | +0.39 ± 0.07 |
| Pong invertido, pasos hasta dominar | 16 412 | 8 950 | −7 462 ± 1 430 |
| Pong al volver, primeros 40 | 0.54 | 0.80 | +0.26 ± 0.08 |
| Secuencia, visitas | 0.942 | 0.919 | **−0.023 ± 0.011** |
| Secuencia, lo que sabe al final | 0.947 | 0.929 | **−0.019 ± 0.016** |
| Pong que evoluciona, nivel | 16.18 | 16.13 | −0.05 ± 0.45 |
| Familia muda, pasos (contra `actos` solo) | 28 118 | 28 225 | +107 ± 183 |

- **Cambia de actos en 59 de 60 vidas** de Pong invertido. Tantea por nada 0.8 veces por vida en Pong que evoluciona, 2.3 en la secuencia y 0.07 en la familia muda. En W4, 40 vidas idénticas: la pieza no existe ahí.
- **Lo que costaba y se corrigió.** La primera forma perdía 0.09 de visitas en la secuencia y 14 560 pasos en la familia muda: los fallos de tantear juzgaban a la rama, y descartaba lo que sabía.

- **Formas que no quedaron.** Que los fallos juzguen si es la misma situación: conservaba mejor el espejo y perdía en la secuencia y en Pong. Dar vuelta las coordenadas y guardar una copia: servía solo para la inversión. Una versión anterior perdía en la familia muda (+1 831 pasos ± 1 690) porque guardaba como sabido un cambio todavía a prueba.

**El mapa y los actos, juntos** (rama `agent/version07`; diseño, sin confirmar). El mapa es lo de [6.41](#641-la-red-entera-recuerdos-soltar-y-marco-juntos): la onda, averiguar, los turnos en lo que no reconoce y notar lo nunca visto. Base: la 0.6.0.
40 pares por mundo, semillas 41600 a 41639, no usadas para ajustar ninguna de las dos; ± error estándar. Cada pieza sola da las mismas vidas que en su rama.

| Medida | Base | Mapa | Actos | Juntas |
|---|---|---|---|---|
| Elegir, atrapar: la que estorba última menos la recién nacida | −0.192 ± 0.016 | +0.200 ± 0.033 | −0.190 ± 0.016 | +0.190 ± 0.035 |
| Elegir, esquivar | −0.313 ± 0.020 | +0.109 ± 0.017 | −0.294 ± 0.021 | +0.109 ± 0.016 |
| Elegir, Pong | −0.220 ± 0.014 | +0.123 ± 0.023 | −0.217 ± 0.014 | +0.108 ± 0.025 |
| Actos invertidos, pasos hasta dominar | 3 010 | 2 126 | 977 | **529** |
| Actos rotados | 5 469 | 4 292 | 843 | **486** |
| Dos actos permutados | 6 184 | 3 465 | 814 | **611** |
| Familia sin símbolo, pasos de los tres juegos | 27 310 | 26 460 | 27 670 | 27 780 |
| Secuencia, visitas | 0.947 | 0.932 | 0.947 | 0.932 |
| Familia del espejo, lo que sabe de Atrapar al final | 0.140 ± 0.038 | 0.268 ± 0.020 | 0.304 ± 0.056 | **0.559 ± 0.058** |
| Familia del espejo, lo que sabe de su espejo | 0.799 ± 0.039 | 0.963 ± 0.019 | 0.889 ± 0.025 | 0.946 ± 0.023 |

- **Juntas dan lo de cada una en lo suyo.** En elegir, la diferencia con el mapa solo no pasa de 0.016 y no se demuestra en ningún juego. Con los actos invertidos o rotados dominan antes que con los actos solos (−448 pasos [−834, −62] y −357 [−630, −84], IC del 97.5 %); con dos permutados no se demuestra (−203 [−606, 200]).
- **El olvido entre dos juegos que se ven iguales baja y no se resuelve.** En la familia del espejo, juntas conservan Atrapar mejor que cualquiera de las dos sola. Es todo o nada: en las 100 vidas ya publicadas de la 0.6.0 (128300 a 128399), repetidas con las dos piezas, 38 terminan acertando 0.8 o más y 57 entre 0.1 y 0.3; con la 0.6.0, 2 llegan a 0.8. De las 15 en que había una rama que sabía Atrapar y no se usaba, resuelven 6, la misma proporción que en las demás: no corrigen esa causa.
- **Al volver a Atrapar con la red viva pasa lo mismo, medido de otra forma.** En esas 100 vidas, con una cuarta fase: en los primeros 40 intentos la 0.6.0 acierta 0.242 ± 0.021, como la primera vez que lo ve (0.221); con las dos piezas, 0.554 ± 0.034 contra 0.241. En los primeros 10, 0.079 y 0.527. Atrapar está guardado en alguna rama en las 100 vidas.
  El examen congelado no predice esa vuelta: la correlación es 0.09, y de las 62 vidas en que da menos de 0.8, 26 vuelven acertando 0.8 o más. La copia puede dar vuelta los actos, pero arranca con los del espejo. Por eso la medida principal del olvido es la red viva, y se informan las dos. No se sabe todavía por qué unas vidas vuelven sabiendo y otras no. El promedio de los tres juegos lo tapaba: 0.645 en la base. Los actos solos tardan más en el tercer juego, 12 010 pasos contra 9 823; juntas, 8 895.
- **W4:** 40 vidas idénticas en los cuatro brazos. Eso no dice que la supervivencia no cambie; se mide con 3 000 pares. **Secuencia:** los actos solos, 40 de 40 idénticas a la base.
- **Dónde se pueden estorbar: la familia sin símbolo.** En 8 de 40 vidas la pieza de actos se activa sin que los actos cambien, casi siempre entre 250 y 900 pasos después de abrir la copia para el Pong en líneas nuevas. Juntas tardan 1 314 ± 1 270 pasos más que el mapa solo, casi todo por una vida, y 420 ± 300 en otras 40 semillas. No está demostrado.
- **La familia sin símbolo gana menos de lo que se había visto.** El mapa solo contra la base: −844 ± 1 560 y −793 ± 1 500 pasos en dos tandas, contra los −3 039 ± 1 650 de antes.
- **La pérdida de CartPole en la secuencia no se repitió.** Lo que sabe al final había bajado 0.029 ± 0.013 en 30 pares y 0.018 ± 0.017 en 40. En 100 nuevos (41700 a 41799) da +0.006 ± 0.010, y en 200 sobre el paquete anterior, +0.002 ± 0.006. En las visitas de CartPole bajó 0.029 [0.006, 0.051] en los 40 y 0.005 ± 0.006 en los 100.
  Ni la onda sola (−0.003 ± 0.005) ni averiguar solo (−0.002 ± 0.006) muestran una causa. Se vuelve a medir con 300 pares.
- **Correcciones probadas que no entran.** Comparar los actos solo en líneas donde alguna vez alcanzó: con los actos invertidos, los primeros 40 aciertos caen de 0.92 a 0.31. Pesar la comparación por lo visto en esa línea: las activaciones sin motivo bajaron de 8 a 3 vidas y, en semillas nuevas, de 8 a 6. Callar averiguar donde ya sabe: ninguna diferencia demostrada.
- **El tanteo y el mapa se estorban en CartPole.** En la secuencia, lo que CartPole sabe al final es 0.988 en la base, 0.966 con tanteo, 0.967 con el mapa y los actos, y 0.886 con todo (−0.08 ± 0.035 contra cada uno). El tanteo cambia de actos en 6 vidas de 40 solo y en 13 con el mapa. En estas semillas ya cuesta solo: visitas −0.033 ± 0.006. Queda apagado.
- **Preinscripción única:** `experiments/version07_criterios.json`, cinco brazos en 22 mundos, y después W4 con 3 000 pares y la vuelta a Atrapar con la red viva; reemplaza a las dos anteriores. Morir más en W4 es lo único que frena solo; las demás pérdidas demostradas se pesan en el balance (reglas 13 y 14).

**Confirmación del mapa y los actos juntos** (vidas en `results/version07/`, en curso; semillas nuevas, IC del 97.5 %).

- **W4: pasa.** 100 vidas idénticas en los cinco brazos, y después 3 000 pares de las piezas juntas contra la 0.6.0 (semillas 170000 a 172999): **3 000 de 3 000 vidas idénticas**. Las piezas cambian menos de 0.12 % de las vidas (IC del 95 %), y la mortalidad no puede cambiar más que eso. En esas vidas sobrevive el 97.5 % [96.8, 98.0] y anticipa 0.962.
- **Elegir: elige en los tres juegos.** 200 pares, semillas 140000 a 140199. Acierto en los primeros 100 intentos de un juego nuevo, en líneas nuevas, cuando lo último que vivió es lo que estorba, y su diferencia con una recién nacida de la misma red:

| Juego | 0.6.0 | Diferencia | Juntas | Diferencia |
|---|---|---|---|---|
| Atrapar | 0.099 | −0.201 [−0.217, −0.185] | 0.550 | **+0.136 [0.106, 0.165]** |
| Esquivar | 0.389 | −0.297 [−0.320, −0.273] | 0.831 | **+0.055 [0.035, 0.074]** |
| Pong | 0.466 | −0.236 [−0.253, −0.219] | 0.867 | **+0.094 [0.072, 0.116]** |

**Qué se cuenta.** Todos los intentos vividos, también los de prueba y los de los turnos, hasta 100. El juego termina apenas lo domina, así que algunas vidas tienen menos de 100. La medida preinscrita, p100, completa los que faltan como aciertos y da un poco más: +0.142, +0.080 y +0.108. En los primeros 40 intentos, que todas las vidas tienen, la diferencia es +0.185, +0.088 y +0.203.

- **De dónde sale.** Los turnos con lo nunca visto son los que eligen; la onda con averiguar, sola, no elige en ninguno, y los actos solos tampoco. Recién nacida, la red con las piezas aprende antes que la 0.6.0: p100 +0.115 [0.100, 0.131] en Atrapar, +0.092 [0.086, 0.097] en Esquivar y +0.071 [0.055, 0.088] en Pong.

| Pérdidas y límites | Atrapar | Esquivar | Pong |
|---|---|---|---|
| Solo vivió la que estorba, contra recién nacida, juntas | +0.004 [−0.012, 0.020] | **−0.171 [−0.182, −0.159]** | **−0.130 [−0.151, −0.109]** |
| Lo mismo, la 0.6.0 | −0.203 [−0.217, −0.189] | −0.333 [−0.346, −0.319] | −0.235 [−0.251, −0.219] |
| Sumar los actos al mapa, estorba última (p100) | −0.005 [−0.017, 0.008] | −0.005 [−0.014, 0.003] | **−0.009 [−0.018, −0.0001]** |
| Sumar los actos al mapa, solo vivió la que ayuda (p100) | −0.003 [−0.010, 0.005] | 0.000 [0.000, 0.001] | **−0.018 [−0.030, −0.006]** |

- **Elige cuando tiene de dónde elegir. Todavía no sabe decir «nada de esto sirve».** Con una sola experiencia, y que estorba, arranca peor que si no hubiera vivido nada; en los primeros 40 intentos también en Atrapar (−0.037 [−0.053, −0.021]). La pérdida es menor que la de la 0.6.0 en los tres juegos.
- **El espejo: Atrapar, Atrapar con los actos invertidos y otra vez Atrapar.** 200 pares, semillas 161000 a 161199. La diferencia es juntas menos la 0.6.0:

| Medida | 0.6.0 | Mapa | Actos | Juntas | Diferencia |
|---|---|---|---|---|---|
| Primeros 40, la primera vez | 0.214 | 0.240 | 0.214 | 0.240 | +0.026 [0.011, 0.041] |
| Primeros 40 al invertirse | 0.175 | 0.182 | 0.911 | **0.971** | +0.796 [0.783, 0.808] |
| Primeros 40 al volver | 0.238 | 0.220 | 0.935 | **0.984** | +0.746 [0.725, 0.768] |
| Pasos hasta dominar el invertido | 3 109 | 2 021 | 1 039 | **523** | −2 585 [−2 768, −2 403] |
| Pasos hasta dominar al volver | 2 286 | 1 898 | 714 | **445** | −1 842 [−1 968, −1 715] |
| Sabe Atrapar al final | 0.873 | 0.940 | 0.959 | **0.989** | +0.116 [0.085, 0.147] |
| Sabe el invertido al final | 0.460 | 0.439 | 0.761 | **0.902** | +0.441 [0.383, 0.499] |

  Juntas ganan a cada una sola en todas las medidas de esta tabla, salvo la primera vez, donde igualan al mapa. Ninguna medida muestra pérdida.

- **La familia del espejo: olvida menos y no está resuelto.** Atrapar, su espejo y Pong en líneas nuevas, sin símbolo; 200 pares, semillas 167000 a 167199. La diferencia es juntas menos la 0.6.0:

| Medida | 0.6.0 | Mapa | Actos | Juntas | Diferencia |
|---|---|---|---|---|---|
| Sabe Atrapar al final | 0.111 | 0.291 | 0.404 | **0.507** | +0.396 [0.331, 0.460] |
| Sabe su espejo al final | 0.795 | 0.957 | 0.879 | **0.976** | +0.182 [0.141, 0.223] |
| Sabe Pong al final | 0.989 | 0.991 | 0.981 | 0.990 | +0.001 [−0.010, 0.013] |
| Vidas que saben los dos opuestos, 0.8 o más | 4 | 7 | 47 | **73** | de 200 |
| Pasos de los tres juegos | 18 210 | 13 250 | 17 520 | **11 290** | −6 920 [−8 292, −5 548] |
| Pasos del tercer juego | 9 440 | 8 766 | 11 390 | 8 522 | −918 [−2 032, 195] |
| Energía de aprender | 0.610 | 0.335 | 0.500 | **0.259** | −0.351 [−0.371, −0.332] |

  **Pérdida demostrada de los actos solos:** en el tercer juego tardan 1 946 pasos más [883, 3 009] y aciertan 0.050 menos [0.030, 0.070] en los primeros 100. Con el mapa no aparece. Lo que sabe es un examen congelado; la vuelta con la red viva va enseguida.
- **Atrapar vuelve, con la red viva: confirmado, y sigue siendo casi todo o nada.** Las mismas tres fases y una cuarta en que vuelve Atrapar; 200 pares, semillas 180000 a 180199, IC del 97.5 %.

| Medida al volver | 0.6.0 | Mapa | Actos | Juntas | Juntas menos la 0.6.0 |
|---|---|---|---|---|---|
| Primeros 40 intentos (principal) | 0.265 | 0.228 | 0.551 | **0.594** | +0.330 [0.273, 0.387] |
| Primeros 10 intentos | 0.092 | 0.158 | 0.410 | **0.561** | +0.469 [0.417, 0.521] |
| Contra su propia primera vez, primeros 40 | +0.050 | −0.014 | +0.336 | **+0.353** | +0.303 [0.246, 0.361] |
| Vidas con 0.8 o más en los primeros 40 | 7 | 1 | 69 | **79** | de 200 |
| Sabe Atrapar al terminar la vida | 0.891 | 0.942 | 0.908 | 0.968 | +0.077 [0.046, 0.107] |
| Sabe su espejo al terminar la vida | 0.612 | 0.730 | 0.615 | 0.778 | +0.166 [0.091, 0.242] |
| **Sabe Pong al terminar la vida** | **0.985** | 0.984 | 0.947 | **0.912** | **−0.073 [−0.108, −0.037]** |

  - **Queda sin resolver:** 121 de 200 vidas no llegan a 0.8 en los primeros 40, y 44 aciertan 2 o menos de los primeros 10 (con la 0.6.0, 179). Una de las 200 no vuelve a dominar Atrapar; con la 0.6.0 lo dominan todas.
  - **Pérdida demostrada de las juntas: Pong después de que vuelve Atrapar.** En el examen del final aciertan menos de 0.5 en 23 de 200 vidas, contra ninguna de la 0.6.0, 4 de ubicarse solo, 1 del mapa y 11 de los actos solos. Los actos solos también pierden (−0.038 [−0.064, −0.011]). En la familia del espejo, que termina en Pong, no aparece. Contado aparte, en 20 de las 23 la rama de Pong se guardó después de notar el cambio de actos, con el mapa equivocado. La primera lectura de este mundo no traía lo que sabe al terminar la vida; se agregó después, sin tocar las vidas.
  - **El mapa sin los actos pierde al volver:** `nunca_visto` baja los primeros 40 de 0.309 a 0.228 (−0.081 [−0.122, −0.040]) contra ubicarse solo, y contra la 0.6.0 mejora menos sobre su primera vez (−0.063 [−0.106, −0.020]). Con los actos no aparece: juntas contra actos solos, +0.043 [−0.022, 0.109].
  - **El examen congelado sigue sin predecir la vuelta de las juntas:** correlación 0.08; de las 128 vidas en que da menos de 0.8, 52 vuelven con 0.8 o más.

- **Otros dos cambios de actos: los nota.** Tres actos rotados, 150 pares, semillas 161400 a 161549; dos permutados, 100 pares, 162000 a 162099. Ningún brazo muestra una pérdida demostrada.

| Cambio y medida | 0.6.0 | Mapa | Actos | Juntas | Diferencia |
|---|---|---|---|---|---|
| Rotados, primeros 40 al cambiar | 0.049 | 0.126 | 0.948 | **0.959** | +0.910 [0.892, 0.928] |
| Rotados, pasos hasta dominar | 5 240 | 4 101 | 925 | **511** | −4 728 [−4 950, −4 507] |
| Rotados, primeros 40 al volver | 0.488 | 0.605 | 0.939 | **0.960** | +0.472 [0.412, 0.531] |
| Permutados, primeros 40 al cambiar | 0.195 | 0.213 | 0.942 | 0.943 | +0.748 [0.716, 0.780] |
| Permutados, pasos hasta dominar | 6 091 | 3 634 | 960 | **676** | −5 415 [−5 790, −5 040] |
| Permutados, primeros 40 al volver | 0.473 | 0.636 | 0.947 | 0.941 | +0.468 [0.415, 0.522] |

  Con dos permutados queda en duda si juntas dan al volver lo mismo que los actos solos: −0.006 [−0.048, 0.036] y 299 pasos antes [−209, 806]. **La ampliación escrita lo resuelve**, 200 pares, semillas 162000 a 162199: al volver aciertan lo mismo (+0.008 [−0.018, 0.034]) y vuelven a dominar 298 pasos antes [22, 573]. Contra la 0.6.0, con los 200: al cambiar 0.194 → 0.957, al volver 0.447 → 0.952, y domina el cambiado en 575 pasos contra 6 096. Sigue sin haber pérdidas demostradas.

- **La familia sin símbolo: empata en el total y pierde en el tercer juego.** Atrapar, CartPole y Pong en líneas nuevas; 200 pares, semillas 164400 a 164599. La diferencia es juntas menos la 0.6.0:

| Medida | 0.6.0 | Mapa | Actos | Juntas | Diferencia |
|---|---|---|---|---|---|
| Pasos de los tres juegos | 27 760 | 27 650 | 28 560 | 27 790 | +26 [−1 518, 1 570] |
| **Pasos del tercero (pérdida)** | 8 234 | 9 183 | 8 930 | 9 375 | **+1 141 [200, 2 081]** |
| Primeros 100 del tercero | 0.875 | 0.923 | 0.864 | **0.921** | +0.046 [0.033, 0.059] |
| Sabe Atrapar al final | 0.863 | 0.960 | 0.857 | **0.952** | +0.089 [0.059, 0.119] |
| Sabe CartPole al final | 0.743 | 0.715 | 0.751 | 0.717 | −0.026 [−0.084, 0.032] |
| Sabe Pong al final | 0.982 | 0.985 | 0.990 | 0.986 | +0.004 [−0.013, 0.020] |
| Energía de aprender | 0.912 | 0.757 | 0.921 | **0.758** | −0.154 [−0.186, −0.121] |

  La pérdida viene del mapa, que solo ya tarda 949 pasos más [26, 1 872]. No es pareja: juntas dominan antes en 105 vidas y después en 95, y la media sube por las lentas; el décimo peor pasa de 11 240 a 14 770 pasos. No se sabe por qué. En el primer juego ganan 2 126 pasos.
  **Los actos solos pierden 800 pasos en los tres juegos [62, 1 539]:** avisan sin motivo en 77 de 200 vidas; con el mapa, en 43.

  **Por qué tarda más en dominarlo** (exploratorio, mirado después de leer). Hasta completar la racha falla menos, 8.5 veces contra 12.7, pero el último fallo cae más tarde, en el intento 47 contra 34 (+12.6 [2.0, 23.3]), y la racha de 60 empieza de nuevo. La diferencia está en las 40 vidas más lentas de cada 200. El mapa sin turnos ya tarda 739 pasos más [−218, 1 695] y sumarle los turnos agrega 210 [−457, 877]: no parece venir de ellos.

- **La familia con símbolo: gana y no pierde contra la 0.6.0.** 200 pares, semillas 140400 a 140599:

| Medida | 0.6.0 | Mapa | Actos | Juntas | Diferencia |
|---|---|---|---|---|---|
| Pasos de los tres juegos | 19 240 | 17 000 | 19 740 | **17 190** | −2 050 [−2 898, −1 203] |
| Pasos del tercero | 8 068 | 7 968 | 8 649 | 8 114 | +46 [−652, 744] |
| Primeros 100 del tercero | 0.885 | 0.934 | 0.868 | **0.927** | +0.042 [0.029, 0.055] |
| Sabe Atrapar al final | 0.900 | 0.975 | 0.893 | **0.975** | +0.076 [0.053, 0.098] |
| Sabe CartPole al final | 0.978 | 0.979 | 0.979 | 0.978 | −0.000 [−0.016, 0.016] |
| Sabe Pong al final | 0.978 | 0.988 | 0.981 | 0.983 | +0.005 [−0.014, 0.023] |
| Energía de aprender | 22.86 | 19.84 | 23.16 | **20.02** | −2.84 [−3.48, −2.20] |

  **Pérdidas demostradas de la pieza de los actos.** Sola, en el tercer juego tarda 581 pasos más [42, 1 120] y acierta 0.016 menos [0.005, 0.028]; sumada al mapa, 0.007 menos [0.001, 0.014]. Actúa sin que los actos cambien en 85 de 200 vidas sola y en 56 con el mapa.

- **La secuencia: empata, y la pérdida en las visitas no aparece.** 300 pares, semillas 140800 a 141099. Los actos solos, 300 de 300 vidas idénticas a la 0.6.0.

| Medida | 0.6.0 | Mapa | Juntas | Diferencia |
|---|---|---|---|---|
| Pasos hasta dominar las cinco | 44 720 | 43 840 | 44 080 | −640 [−3 306, 2 026] |
| Visitas | 0.941 | 0.941 | 0.941 | −0.000 [−0.004, 0.004] |
| Visitas de CartPole | 0.966 | 0.967 | 0.967 | +0.002 [−0.007, 0.011] |
| Sabe CartPole al final | 0.978 | 0.982 | 0.982 | +0.004 [−0.007, 0.015] |
| Sabe el Pong rápido al final | 0.863 | 0.856 | 0.857 | −0.005 [−0.016, 0.006] |
| **Pasos hasta dominar CartPole la primera vez (pérdida)** | 6 072 | 6 400 | 6 400 | **+327 [30, 625]** |

  Dentro del mapa, sumar los turnos y lo nunca visto a la onda baja las visitas 0.003 [0.0003, 0.006].

- **Pong que evoluciona: lo domina antes y no pierde.** 200 pares, semillas 165000 a 165199. Los actos solos dan 198 de 200 vidas idénticas a la 0.6.0.

| Medida | 0.6.0 | Mapa | Juntas | Diferencia |
|---|---|---|---|---|
| Pasos hasta dominarlo | 13 410 | 12 010 | **12 050** | −1 358 [−2 178, −537] |
| Nivel al que llega | 16.11 | 16.09 | 16.05 | −0.06 [−0.35, 0.24] |
| Vidas que terminan sin fallar | 0.885 | 0.890 | 0.885 | 0.000 [−0.070, 0.070] |
| Gasto por paso | 0.000720 | 0.000701 | **0.000701** | −2.5 %, demostrado |

  Dentro del mapa, sumar los turnos y lo nunca visto a la onda baja el nivel 0.12 [0.03, 0.21].

- **Acrobot: sin pérdida demostrada, con un indicio en contra.** 300 pares, semillas 141600 a 141899, IC del 97.5 %. Lo dominan las 300, en 4 800 pasos contra 4 868 (+68 [−181, 316]). El retorno final baja de −103.8 a −107.5 (−3.7 [−7.9, 0.5]) y terminan sin fallos 94.3 % contra 96.3 % (−2.0 puntos [−5.8, 1.8]). **Quedan en una solución lenta, de más de 130 pasos, 38 vidas contra 22:** 33 solo con las juntas y 17 solo con la 0.6.0, prueba exacta p 0.033, que no llega al 97.5 % de confianza. En diseño el mapa ya había perdido retorno acá, así que lo más probable es que haya una pérdida chica. Viene de la onda y de averiguar: los turnos, lo nunca visto y los actos no cambian ninguna vida. **No se repitió con semillas nuevas:** 600 pares, 450000 a 450599 (`experiments/estable07_criterios.json`, rama `agent/estable07`): quedan en la solución lenta 71 contra 67 (+0.7 puntos [−3.1, 4.4]) y terminan sin fallos 579 contra 568. El intervalo deja afuera los 5.3 puntos que se habían visto: en aquellas 300 semillas la 0.6.0 se trabó en el 7 %, y en estas en el 11 %.
- **Atrapar: gana y no pierde nada de forma demostrada.** 300 pares, IC del 97.5 %. Lo domina en 2 044 pasos contra 3 072 (−1 028 [−1 161, −895]), acierta 0.990 contra 0.983 en el último quinto (+0.007 [0.006, 0.008]) y gasta 9 % menos por paso. Ninguna vida termina sin fallos, igual que antes.
- **CartPole: no pierde nada de forma demostrada, y sigue sin sostenerse.** 200 pares. Lo dominan 178 contra 166 (+6 puntos [−2, 14]), en 31 850 pasos contra 33 260 (−1 409 [−3 939, 1 120]); retorno final 461.4 contra 460.1 (+1.3 [−0.9, 3.6]). Terminan sin fallos 11.5 % en las dos.
- **MountainCar: sin diferencias demostradas, con la estabilidad en duda.** 100 pares. Lo dominan las 100, en 13 650 pasos contra 14 230 (−573 [−3 320, 2 174]); retorno final −131.1 contra −133.6 (+2.5 [−1.3, 6.2]). Terminan sin fallos 84 contra 92 de 100 (−8 puntos [−18, 2]). En Acrobot baja igual, 94.3 % contra 96.3 %. Ninguna de las dos se demuestra; van para el mismo lado, y cuesta más verlo con 100 pares. **No se repitió con semillas nuevas:** 300 pares, 451000 a 451299, criterios subidos antes (`experiments/estable07_criterios.json`, rama `agent/estable07`): terminan sin fallos 265 contra 268 (−1.0 punto [−6.8, 4.8]), y un control que desvía la vida sin informar, 271. El intervalo deja afuera los 8 puntos que se habían visto. Los turnos, lo nunca visto y los actos no cambian ninguna vida: si hay pérdida, viene de la onda o de averiguar.
- **Pong con un cruce que cambia la regla: empata.** 100 pares. Domina la regla nueva en 6 089 pasos contra 6 229 (−140 [−845, 565]) y al volver acierta 0.997 contra 0.998. Volver a dominar la primera tarda 376 pasos más [−129, 880], sin demostrarse.
- **Cada acto mueve el doble (Atrapar, 60 pares): no se adapta, y las juntas pierden.** Ninguna vida de ninguna de las dos lo domina en los 20 000 pasos. Al final de esa fase aciertan 0.471 contra 0.513 (−0.042 [−0.073, −0.012]), y en los primeros 40 al volver a los actos de siempre, 0.700 contra 0.774 (−0.075 [−0.141, −0.008]). Las dos son pérdidas demostradas. Cambian de actos en 22 de 60 vidas, y ahí no hay otra asignación que sirva: los actos hacen lo mismo, más fuerte. Todas vuelven a dominar Atrapar.
- **Pong con los mandos invertidos (60 pares): no lo nota, y lo reaprende antes.** Cambia de actos en 5 de 60 vidas. Lo domina en 11 520 pasos contra 16 260 (−4 737 [−6 104, −3 369]) y acierta 0.467 contra 0.317 en los primeros 40. Sin pérdidas demostradas.
- **Pong ya dominado, 200 000 pasos sin cambios (40 pares): sin diferencias demostradas.** Acierta 0.998 contra 0.999. Terminan sin fallar 23 contra 27 de 40 (−10 puntos [−33, 13]); es la tercera medida de estabilidad que apunta para abajo sin demostrarse, con MountainCar y Acrobot.
- **El examen final, corregido.** Al abrir una rama el marco olvida qué líneas se encienden juntas y vuelve a anotarlas; la copia congelada del examen abría ramas y no volvía a anotar. Eso no le pasa a la red viva, y anotar lo que se ve no cambia pesos. Criterios en `experiments/examen_percibe_criterios.json`, subidos antes de correr; las mismas semillas, 2 200 vidas repetidas e idénticas a las guardadas. El README lleva esta medida; acá van las dos:

| Sabe al terminar la vida | 0.6.0, las dos medidas | Juntas, examen de siempre | Juntas, corregido | Juntas menos la 0.6.0, corregido |
|---|---|---|---|---|
| Familia del espejo, Atrapar | 0.111 | 0.507 | **0.702** | +0.591 [0.527, 0.656] |
| Familia del espejo, vidas que saben los dos opuestos | 4 | 73 | **123** | de 200 |
| La vuelta, el espejo | 0.612 | 0.778 | 0.804 | +0.192 [0.117, 0.266] |
| La vuelta, Atrapar | 0.891 | 0.968 | 0.972 | +0.081 [0.052, 0.110] |
| **La vuelta, Pong** | **0.985** | 0.912 | 0.911 | **−0.074 [−0.109, −0.038]** |
| La vuelta, vidas con menos de 0.5 en Pong | 0 | 23 | 22 | de 200 |

  - **La pérdida de Pong en la vuelta no era del examen:** queda igual.
  - En la 0.6.0 el promedio de ningún juego cambia. En las juntas, las familias sin espejo y la secuencia cambian 0.007 o menos, sin demostrarse. Atrapar en la familia del espejo es lo que más se mueve: +0.196 [0.142, 0.249].
  - **La corrección favorece a la 0.7.0,** porque solo a ella le cambia el resultado; por eso se publican las dos. Tampoco corregido predice cómo vuelve la red viva a Atrapar: correlación 0.04.
- **Bancos con la 0.7.0**, contra la 0.6.0 en las mismas semillas, IC del 97.5 % (`experiments/bancos07_criterios.json`, rama `agent/v070`):

| Banco | n | 0.6.0 | 0.7.0 | Diferencia |
|---|---|---|---|---|
| Esquivar, acierto en el último quinto | 100 | 0.927 | **0.983** | +0.057 [0.054, 0.059] |
| Esquivar, pasos hasta el dominio, media | 100 | 8 975 | **2 269** | −6 706 [−8 033, −5 379] |
| Buscar, acierto en el último quinto | 100 | 0.778 | **0.927** | +0.148 [0.123, 0.174] |
| Buscar, pasos hasta el dominio, media | 100 | 14 510 | **5 440** | −9 070 [−10 283, −7 857] |
| Pong, minutos 5 a 20, acierto | 100 | 0.855 | **0.914** | +0.059 [0.033, 0.084] |
| Pong, golpes por pelota perdida, media | 100 | 9.6 | **20.2** | +10.6 [5.2, 16.0] |
| Breakout de MinAtar, ladrillos por episodio al final | 30 | 8.6 | 8.3 | −0.3 [−1.9, 1.3] |
| Breakout, pasos hasta 3 ladrillos por episodio, media | 30 | 78 860 | 89 020 | +10 160 [−6 240, 26 570] |

  En Breakout no cambia nada de forma demostrada: 29 de 30 vidas pasan el umbral de 3 ladrillos, contra 30.
  En Buscar la 0.7.0 lleva además el peso del marco repartido entre los dos ejes; no se separó cuánto pone cada cosa.

**Limitaciones.** Las medidas son muchas y alguna diferencia chica puede salir por azar. Todo se midió a escala chica, con dos ocultas de 32 unidades.

### 6.44 Por qué no guarda lo que sabe

**En la 0.6.0, Atrapar se pierde en la familia del espejo porque casi nunca llega a guardarse: la vara para darse por sabido es casi no fallar.** Diagnóstico sobre las 100 vidas publicadas (semillas 128300 a 128399), repetidas idénticas y con cada rama examinada sola: `experiments/diag_espejo.py`, `results/espejo/`. «Saber» es acertar 0.8 o más. Metadato: 2026-12-28.

| Qué pasó con Atrapar | Vidas de 100 | Acierto final |
|---|---|---|
| Nunca se guardó una rama que lo supiera | 68 | 0.069 |
| La rama existe y no la usa | 15 | 0.130 |
| Se guardó y se siguió aprendiendo encima | 9 | 0.061 |
| Se guardó y se borró | 6 | 0.024 |
| Lo conserva y lo usa | 2 | 0.887 |

- **Lo sabe y no lo da por sabido.** Cuando cambia el juego, los pesos en uso saben Atrapar en 88 vidas; en ninguna hay una rama completa que lo sepa.
- **La vara.** Pide 65 oportunidades sin fallos y 51 más por cada fallo. En Atrapar es fallar menos de 0.15 % de los intentos. Jugando solo Atrapar, 57 de 60 vidas no la alcanzan en 50 000 pasos.
- **Los fallos son sobre todo del azar al elegir** (`experiments/diag_fallos.py`). Después de dominar, una copia que elige siempre lo que prefiere habría logrado el 67 % de los intentos fallados en Atrapar y el 100 % en CartPole. Al final de la vida, 91 de 100 copias no fallan nunca en Atrapar.
- **Con las piezas de la 0.7.0 en medición la causa es otra.** En las mismas 100 vidas siempre queda una rama que sabe Atrapar, y en 62 el examen final da menos de 0.8.

**Formas probadas, en diseño y con semillas ya leídas** (`experiments/diag_memoria.py`, `results/memoria/`, en el commit cd5f5145). No confirman nada. Familia del espejo, 40 vidas; W4, 600.

| | 0.6.0 | Copia del mejor momento | Examinarse | Examinarse con la reserva llena |
|---|---|---|---|---|
| Espejo: dominan los tres juegos | 100 % | 100 % | 100 % | 100 % |
| Espejo: pasos en dominarlos | 17 750 | 25 200, pierde | 17 840 | 17 850 |
| Espejo: acierto final en Atrapar | 0.07 | **0.48** | **0.48** | **0.29** |
| Espejo: acierto final en Pong | 0.98 | 0.94 | 0.98 | 1.00 |
| Espejo: ramas borradas por vida | 1.3 | 6.2 | 1.0 | 1.0 |
| W4: mueren, de 600 | 14 | 22 | 17 | 10 |
| W4: mueren antes de los 10 000 pasos | 0 | 9, demostrado | 1 | 0 |

- **Copia del mejor momento.** Mientras aprende guarda cómo era en su mejor bloque; si pasa a fallar diez veces más, eso queda guardado como completo y sigue en otra rama. Queda atrás: tarda más, llena las ramas y mata temprano en W4.
- **Examinarse.** Cuando deja de mejorar juega sin azar. Si así falla mucho menos que en su último bloque, se da por sabida y en reposo sigue eligiendo lo que prefiere. Si no, sigue aprendiendo y espera el doble para volver a probar.

Examinarse con la reserva llena contra la 0.6.0, en los demás mundos. 40 pares, ± al 97.5 %, semillas ya leídas:

| Mundo | Medida | 0.6.0 | Con examen |
|---|---|---|---|
| Buscar | acierto en el último quinto | 0.768 | **0.896** (+0.128 ± 0.047) |
| Atrapar | terminan sin fallos | 0 % | **25 %** (+25 puntos ± 16) |
| CartPole | pasos en dominarlo | 33 380 | **26 940** (−6 440 ± 5 200) |
| CartPole | terminan sin caerse | 5 % | 17.5 %, sin demostrar |
| Familia con símbolo | acierto final en Atrapar | 0.916 | **0.959** (+0.044 ± 0.037) |
| Familia con símbolo | acierto final en CartPole | 0.980 | 0.928, sin demostrar |
| Familia sin símbolo | pasos en dominar los tres | 29 960 | 31 390, sin demostrar |
| Familia sin símbolo | acierto final en CartPole | 0.708 | 0.667, sin demostrar |
| Familia sin símbolo | acierto final en Pong | **0.998** | 0.993 (−0.004 ± 0.004) |
| Secuencia, Pong, Acrobot, MountainCar, Esquivar | todas | | sin diferencias demostradas |

CartPole baja en las dos familias sin demostrarse: es lo que hay que cuidar en la confirmación.

**Números anulados. No citar.** Las primeras mediciones de estas formas (quedan en el historial de git, rama `agent/memoria`, commits hasta el 2026-12-28) tenían un error: una rama guardada a medias heredaba el nivel flojo de cuando recién aprendía, y al probarla en otro juego pasaba sin saberlo. En el espejo la red se quedaba en reposo toda la fase de Pong acertando 0.43. Quedan sin valor, de esas tandas:

| Forma | Número anulado |
|---|---|
| Copia del mejor momento | Atrapar 0.51, Pong 0.82, 4.4 avisos por vida; W4, 10 muertes de 300 |
| Examinarse | Atrapar 72 % y 30 % sin fallos; CartPole 17.5 %; Esquivar 15 %; Buscar 33 200, 29 300 y 24 700 pasos (además corría con los ejes de un juego de una dimensión); secuencia 0.944; espejo 75 % y 52 %; W4, 28, 29, 34 y 22 muertes de 600 |
| Dejar de aprender al dejar de mejorar | los del espejo y Atrapar; W4, 51 % de 300 muertas. No se repitió: esa forma no sigue |
| Perdonar el fallo con actos al azar | no usa niveles: el error no la toca. En el espejo dominan los tres 40 % |

### 6.45 De qué se cae en CartPole

**No se cae por un acto: se cae por muchos desvíos chicos que se acumulan, y el valor del estado lo avisa.** Diagnóstico sobre la 0.6.0, 26 vidas ya vistas (126200 a 126225), último quinto de cada una. En cada paso, una copia congelada prueba qué pasa si hace siempre lo que prefiere, y qué pasa si antes se desvía una vez. Metadato: 2026-12-28.

- **Un desvío solo casi nunca tira el palo:** 145 de 208 942 pasos en que lo preferido lo salvaba, 0.07 %.
- **La caída se decide antes.** En 71 caídas de 20 vidas, el último momento en que todavía se salvaba fue 63 pasos antes (mediana). En ese paso había hecho lo que prefería en 65 de cada 100.
- **La preferencia no avisa.** La ventaja del acto preferido separa los pasos a 60-120 de una caída como el azar: área bajo la curva de 0.44 a 0.56 según la vida.
- **El valor del estado sí avisa.** En los mismos pasos, de 0.86 a 1.00 en las 19 vidas medibles de la segunda tanda y en 4 de 5 de la primera, 0.56 en la otra.
- **Lo que no tiene** es el valor de cada acto. Pesar el azar por lo que cuesta cada desvío pediría aprenderlo.

**Probar menos en el peligro conocido: no sostiene CartPole.** La pieza (`cuida`, rama `agent/peligro`, apagada) quita azar cuando el estado vale menos de lo habitual y lo que la red anticipa se cumple; si lo que anticipa falla, prueba como siempre. Diseño, semillas ya leídas.

| CartPole, 40 vidas | 0.6.0 | Con la pieza |
|---|---|---|
| Terminan sin caerse | 5 % | 12.5 %, sin demostrar |
| Llegan a dominarlo | 82.5 % | 77.5 %, sin demostrar |
| Retorno | **459.3** | 447.8 (−11.5 ± 7.9) |

- **Por qué no alcanza.** Cerca de caerse, la anticipación también empeora. A 60-120 pasos de una caída el valor está bajo en el 95 % de los pasos, pero lo que anticipa se cumple solo en el 45 %. La segunda condición la apaga cuando más falta. Medido en 20 vidas de la 0.6.0.
- **En W4 las condiciones sí distinguen lo conocido de lo nuevo.** Se cumplen las dos en 8.6 % de los pasos de 30 vidas al azar, y en 0.8 % de los 200 que siguen a reglas nuevas. En 20 542 desvíos con las dos condiciones, hacer lo preferido no cambia la energía a los 300 pasos (−0.001 ± 0.006). El desvío no salvó ninguna vida; en 6 casos la vida se perdió con el desvío y no sin él. W4 no se midió con la pieza puesta.

**El mismo azar, repartido: evita la caída cuando la red no aprende, y arruina lo que aprende si se usa siempre.** Repartir es que cada acto acumule la probabilidad que le tocaba y no usó, y salga el que más debe, como neuronas que integran hasta un umbral y compiten. Cada acto sale tantas veces como con la moneda, sin rachas. Diseño, semillas ya leídas, ± al 97.5 %. Metadato: 2026-12-29.

*Con la red congelada* al final de la vida (`experiments/diag_sorteo.py`, en el commit cd5f5145), CartPole:

| Cómo sortea | Intentos sin caerse, 40 vidas | Vidas sin una caída |
|---|---|---|
| Una moneda en cada paso, como hoy | 0.848 | 0 de 40 |
| La misma moneda 2, 4 y 8 pasos | 0.660, 0.294 y 0.098 | 0 |
| La opuesta cada dos pasos | 0.913 | 3 de 40 |
| Repartido | **0.999** (+0.151 ± 0.048) | **38 de 40** |

En Atrapar y MountainCar (20 vidas) y en Acrobot (15) logra lo mismo que hoy. El retorno baja 2.3 ± 1.7 en Acrobot y 1.5 ± 1.3 en MountainCar.

*Con la red viva, usado siempre: no.*

| 40 vidas; W4, 600 | 0.6.0 | Repartido siempre | Parejo, sin deuda |
|---|---|---|---|
| CartPole, lo dominan | **82.5 %** | 12.5 % | 35 % |
| CartPole, la copia que elige lo mejor | **1.00** | 0.38 | 0.96 |
| Atrapar, la copia que elige lo mejor | **0.978** | 0.894 | |
| W4, acierto al anticipar | **0.963** | 0.956 | |
| W4, mueren | 14 | 22, sin demostrar | |

- **Por qué.** El actor aprende suponiendo que cada acto salió con la probabilidad que le da la política en ese momento. Repartido, el acto depende de lo que se debe de antes, y el premio se le atribuye a lo que no fue. Es la explicación más probable; la prueba a favor es que el daño desaparece si se usa solo cuando no aprende.
- **«Parejo»** avanza el sorteo siempre la misma parte de la vuelta y elige con la política de ahora: no arrastra deuda, y también daña. Mientras aprende hace falta la moneda.

**Repartir solo cuando no aprende, con el examen y con descanso: CartPole se sostiene en 55 % de las vidas de diseño, contra 5 %.** Moneda mientras aprende; repartido en reposo y con una rama a prueba, y la deuda se borra al volver a aprender. Descansar es que la rama que aprobó el examen no practique mientras no falle: practicar es con azar. Sobre la 0.6.0, 40 pares por mundo, W4 con 600, semillas ya leídas, ± al 97.5 %. Se confirma sobre la 0.7.0 en medición (`experiments/examen_sabe_criterios.json`, enmienda 1).

| Mundo | Medida | 0.6.0 | Examen | Examen y repartir | Las tres |
|---|---|---|---|---|---|
| CartPole | terminan sin caerse | 5 % | 17.5 % | 45 % | **55 %** (+50 ± 18) |
| CartPole | acierto en el último quinto | 0.827 | 0.869 | 0.925 | **0.933** (+0.107 ± 0.065) |
| W4 | mueren, de 600 | 14 | 10 | 12 | 12 |
| Atrapar | terminan sin fallos | 0 % | 25 % | 30 % | **32.5 %** (+32.5 ± 17) |
| Buscar | terminan sin fallos | 0 % | 5 % | 7.5 % | **47.5 %** (+47.5 ± 18) |
| Buscar | acierto en el último quinto | 0.768 | 0.896 | 0.921 | **0.922** (+0.154 ± 0.053) |
| Secuencia | acierto en las visitas | 0.935 | 0.935 | 0.950 | **0.950** (+0.015 ± 0.009) |
| Familia sin símbolo | CartPole al final | 0.708 | 0.667 | 0.865 | **0.935** (+0.227 ± 0.12) |
| Familia con símbolo | Atrapar al final | 0.916 | 0.959 | 0.947 | **0.957** (+0.042 ± 0.037) |
| **Acrobot** | **retorno** | **−102.9** | −102.9 | −106.8 | **−106.8 (−3.9 ± 1.4)** |
| Acrobot | trabadas | 3 | 3 | 3 | 3 |

- **La pérdida es de eficiencia:** en Acrobot repartir alarga el camino final 3.9 pasos. En la secuencia, una vida de 40 no domina los cinco, contra ninguna.
- **En qué estaba la red al caerse,** con el examen solo, 30 vidas, 91 caídas del último quinto: 50 aprendiendo, 19 practicando, 19 con una rama a prueba, 3 en reposo con azar y ninguna en reposo sin azar.

### 6.46 El examen, confirmado en parte, y con qué mapa de actos juega cada juego

**La confirmación del examen sobre version07** (`experiments/examen_sabe_criterios.json`, semillas nuevas; cambio contra version07 al 97.5 %). Leídos: W4, CartPole, la vuelta, Acrobot, Buscar y Atrapar. Las tres piezas son el examen, repartir cuando no aprende y descansar.

| Mundo | Medida | version07 | Examen | Las tres | Las tres menos version07 |
|---|---|---|---|---|---|
| W4, 6 000 | mueren | 178 | 137 | 164 | −0.23 puntos [−0.90, 0.43] |
| CartPole, 200 | terminan sin caerse | 10.5 % | 21 % | **50 %** | +39.5 [30.9, 48.1] |
| La vuelta, 200 | Atrapar al volver, primeros 40 | 0.575 | 0.661 | **0.677** | +0.102 [0.035, 0.170] |
| La vuelta, 200 | **examen del espejo** | **0.972** | 0.884 | 0.878 | **−0.094 [−0.139, −0.050], daño** |
| Acrobot, 200 | retorno | **−106.8** | −106.8 | −109.1 | −2.4 [−3.8, −0.9] |
| Acrobot, 200 | trabadas | 25 | 25 | 22 | |
| Buscar, 100 | terminan sin fallos | 0 % | 66 % | **88 %** | +88 [81, 95] |
| Buscar, 100 | acierto en el último quinto | 0.925 | 0.989 | **0.994** | +0.069 [0.058, 0.080] |
| Atrapar, 100 | terminan sin fallos | 0 % | 30 % | **42 %** | +42 [31, 53] |
| Atrapar, 100 | acierto en el último quinto | 0.989 | 0.994 | **0.995** | +0.006 [0.004, 0.008] |

**El espejo no se olvidó: se juega con los actos al revés.** En 40 de esas vidas, con el mapa de actos correcto, la red con las tres piezas saca 0.988 en el espejo y version07 0.985. Por eso el examen no entra sin arreglar el mapa.

**Dos arreglos del mapa.**
- **`mapas`:** cada rama recuerda con qué mapas anduvo. Al abrirla sigue el del cuerpo si es uno de esos; si no, el último suyo, y los demás quedan como sospechas. Al notar un cambio anota también el mapa de antes: sin eso, la rama se guardaba con el equivocado.
- **`termina`:** lo que se ve en el paso en que se cobra o se pierde es la pelota siguiente, y no el efecto del acto.

**Diseño, semillas ya leídas, ± al 97.5 % contra version07.** «Antes» es examinarse aunque todavía mejore y sin esperar los 10 fallos del bloque.

| Vidas | Medida | version07 | Las tres | Con el mapa | Con el mapa, antes |
|---|---|---|---|---|---|
| 40, la vuelta | examen del espejo | 0.985 | 0.847 | 0.968 | |
| 40, la vuelta | examen de Atrapar | 0.493 | 0.621 | **0.945** (+0.452 ± 0.14) | |
| 30, vuelven los tres | espejo vivo, primeros 40 | 0.972 | **0.790** (−0.182 ± 0.14) | 0.935 | 0.973 |
| 30, vuelven los tres | Atrapar vivo, primeros 40 | 0.790 | 0.721 | 0.876 | 0.945 (+0.155 ± 0.11) |
| 30, vuelven los tres | Pong vivo, primeros 40 | 0.933 | 0.943 | 0.899 | 0.866, sin demostrar |
| 30, vuelven los tres | Pong nuevo, primeros 10 | 0.650 | 0.587 | 0.517 (**−0.133 ± 0.11**) | 0.557 |
| 30, CartPole | terminan sin caerse | 13 % | | 63 % | **80 %** (+67 ± 28) |
| 30, CartPole | pasos en dominarlo | 33 330 | | 29 420 | **18 920** (−14 400 ± 5 600) |
| 20, Atrapar | terminan sin fallos | 0 % | | 35 % | 85 % (+85 ± 19) |

- **Las vidas de version07 que perdían Pong** (23 de 200, 180000 a 180199): con las tres piezas y el mapa, ninguna queda por debajo de 0.5; con el mapa solo, 3.
- **Las caídas que quedaban en CartPole** (120 vidas de la confirmación): las 151 del último quinto son por el borde y ninguna por el palo. Ninguna de esas 54 vidas había aprobado el examen antes de los 40 000 pasos y 48 no hicieron ninguno, porque cada bloque mejoraba al anterior.
- **No les faltaba saber.** Congeladas a los 15 000, 20 000, 30 000 y 40 000 pasos y eligiendo lo mejor, 30, 29, 30 y 30 de 30 no se caen ni una vez en 10 000 pasos. Vivas se caían 9.7, 6.7, 4.7 y 2.7 veces.
- **La posición se ve y casi no se usa** (3 vidas sondeadas, indicio): el valor baja del centro al borde, de 0.28 a −0.19 en una, y la preferencia entre izquierda y derecha cambia como mucho 0.27 por la posición, contra 1.7 a 2.1 por el ángulo. Con azar, nada la devuelve al centro.

**Se confirma junto** en `experiments/examen_mapa_criterios.json`, semillas 380000 a 380959 y las del examen que no se habían leído.

- **W4, leído: pasa.** Con el mapa, 600 de 600 vidas idénticas a las del examen. Con el examen anticipado, 3 000 pares: mueren 68 contra 81 (−0.43 puntos [−1.33, 0.47]) y antes de los 10 000 pasos 8 contra 11. **Pérdida demostrada y chica:** anticipa 0.0011 menos [0.0005, 0.0016].

**Lo que sigue, en diseño** (`experiments/diag_cuerpo.py`, `experiments/diag_pronto.py`, en el commit cd5f5145; semillas ya leídas, ± al 97.5 %). No está en la confirmación en marcha.

- **Por qué Pong baja al volver.** La red sí lo tiene guardado, y en 25 de 60 regresos (examen anticipado) no lo prueba: a los 19 pasos nota que no conoce lo que ve, compara con lo que venía viendo, que todavía mezcla el juego anterior, y ninguna guardada llega a su parecido de siempre. Empieza de nuevo un juego que sabía.
- **`vieron`:** si no conoce nada de lo que ve, prueba las guardadas que alguna vez vieron algo de eso, la más parecida primero.

| Pong al volver, primeros 40, 30 vidas | Con el mapa | y `vieron` | Con el mapa, antes | y `vieron` |
|---|---|---|---|---|
| Vuelven los tres | 0.899 | 0.963 (+0.063 ± 0.064) | 0.866 | **0.952** (+0.086 ± 0.068) |
| El orden original | 0.915 | 0.950 (+0.035 ± 0.056) | 0.868 | **0.948** (+0.080 ± 0.078) |

- **Las que todavía se caen en CartPole con el examen anticipado** (60 vidas): 28 caídas en 14 vidas, todas por el borde; 18 practicando, 7 aprendiendo y 3 en reposo sin azar. En 11 vidas el examen no terminó aprobado aunque no fallaba: juntó antes las 65 oportunidades de la vara de siempre, y por ese camino quedaba con azar y practicando.
- **`cierra`:** si junta eso mientras se examina, también aprobó. **Terminan sin caerse 88 %, contra 77 % sin esto y 10 % en version07** (+78 ± 12 contra version07). Quedan 7 vidas.
- **La deriva es del azar.** Intentos que llegan a los 500 pasos, distancia al centro, mediana: 0.43 eligiendo lo que prefiere, 0.82 practicando y 0.92 aprendiendo. Se caen en el 0.5, 16 y 27 % de los intentos.

### 6.47 Del examen al candidato: qué se confirmó, qué dañó y qué lo arregla

**QMSAVC (tres piezas, mapa, examen anticipado, `vieron` y `cierra`) se descartó con semillas nuevas** (`experiments/examen_mapa_criterios.json`; contra la 0.7.0, IC del 97.5 %).

| Mundo, 200 pares | Medida | 0.7.0 | QMSAVC | Diferencia |
|---|---|---|---|---|
| CartPole | terminan sin caerse | 13 % | **90.5 %** | +77.5 puntos [70.8, 84.2] |
| Vuelven los tres | Atrapar, primeros 40 | 0.811 | **0.927** | +0.117 [0.068, 0.165] |
| Orden original | Atrapar después de Pong, primeros 40 | 0.529 | **0.874** | +0.345 [0.282, 0.407] |
| Orden original | **Pong nuevo, primeros 40** | **0.835** | 0.798 | **−0.037 [−0.064, −0.010], daño por lo escrito** |
| Familia sin símbolo | **pasos en dominar los tres** | **27 260** | 33 815 | **+6 555 [3 836, 9 275], daño** |
| Familia con símbolo | **pasos en dominar los tres** | **17 970** | 19 540 | **+1 568 [502, 2 634]** |
| Acrobot | **retorno** | **−106.8** | −109.1 | **−2.3 [−3.8, −0.9]** |

W4, 3 000 pares: mueren 78 contra 97; anticipa 0.0012 menos [0.0006, 0.0017].

**Las causas y sus arreglos.** Diseño en semillas ya leídas, ± al 97.5 % contra la 0.7.0.

- **Entraba a un juego nuevo dándose por sabida.** Hasta fallar dos veces no aprendía ni probaba. `despierta`: si va a aprender algo que no conoce, deja de darse por sabida. Sola no recupera los primeros 40.
- **Creía que sus actos habían cambiado en un juego del que no sabía nada.** Unas 3 veces por vida contra 0.8, y cada vez daba vuelta lo recién aprendido. `mide`: en un juego que notó por lo que ve, mide de nuevo cuánto se confunde por azar. Pong nuevo, 200 vidas, unos 29 intentos: de −0.040 ± 0.028 a +0.025 ± 0.024.
- **Aprobaba el examen antes de saber.** El examen pide fallar mucho menos que en el último bloque, y al empezar ese bloque es muy malo. `vara`: mientras mejora, aprueba solo con 65 oportunidades sin fallar. Familia sin símbolo, 100 vidas: de +2 550 ± 2 500 pasos a −2 600 ± 2 600. Los exámenes que no aprueba cuestan 37 y 33 pasos por juego: no eran la causa.
- **No notaba un cambio verdadero.** Lo que ningún acto explica tapaba la evidencia hasta veinte vistas después. `limpia`: mira el final más largo que el cambio explica bien. Espejo, 120 vidas, primeros 40 al volver: de 0.935, con 7 vidas por debajo de 0.7, a 0.991 con 1; la 0.7.0, 0.988 con 0.

**La raíz de lo último.** Al abrir una rama, `separa` borra qué líneas son de cosas distintas, y hasta volver a verlo toma por movimiento de la paleta el de la pelota, con el signo cambiado.

| | Espejo, al volver | Contra `limpia` |
|---|---|---|
| `limpia` | 0.991 | |
| no borrar | 0.984 | −0.0073 ± 0.0042 |
| no anotar lo que no sabe de qué es | 0.981 | −0.0102 ± 0.0057 |

No borrar queda descartado: en la secuencia, 30 vidas, Pong fácil después de CartPole tarda 4 800 pasos más (± 2 700). Para eso se había puesto `separa`.

**No aportan y no entran:** `calla` (no creer en cambios hasta saber; da lo mismo que `mide`), `repetido` (9 vidas de 120 por debajo de 0.7), `junta` (abrir una rama no borra lo que vio hacer a sus actos; igual con y sin ella).

**El candidato** es `cu_ZL`, y se confirma en `experiments/candidato_criterios.json`. En diseño, filas repetidas con la forma final:

| Mundo | n | Medida | 0.7.0 | Candidato |
|---|---|---|---|---|
| CartPole | 60 | terminan sin caerse | 10 % | **92 %** (+82 ± 11) |
| Familia sin símbolo | 100 | pasos en dominar los tres | 26 730 | **24 180** (−2 550 ± 2 500) |
| Familia sin símbolo | 100 | CartPole al final | 0.709 | **0.941** (+0.233 ± 0.079) |
| Familia con símbolo | 100 | pasos en dominar los tres | 18 270 | 17 630 (−640 ± 1 200) |
| Vuelven los tres | 100 | examen final: Atrapar, espejo, Pong | 0.828, 0.583, 0.988 | **0.934, 0.972**, 0.996 |
| Orden original | 100 | Atrapar después de Pong, primeros 40 | 0.515 | **0.859** (+0.344 ± 0.091) |
| Espejo | 120 | primeros 40 al cambiar | 0.969 | **0.990** (+0.021 ± 0.011) |
| Ciclo | 80 | primeros 40 al cambiar | 0.967 | **0.992** (+0.026 ± 0.016) |
| Dos permutados | 80 | primeros 40 al volver | 0.936 | **0.993** (+0.057 ± 0.045) |
| **Acrobot** | 30 | **retorno** | **−102.9** | −106.5 (**−3.7 ± 1.7**) |

### 6.48 La 0.8.0: saber que sabe

**El candidato de 6.47 se confirma con semillas nuevas** (`experiments/candidato_criterios.json`, escrito antes; IC del 97.5 %, de a pares con la misma semilla contra la 0.7.0). Gana en las tres medidas principales y no daña W4. Cada mundo se lee una vez, con todas sus vidas; acá están los cerrados. Los valores propios de la versión, con su intervalo, están en `results/version08/resumen.json`.

| Mundo | Pares | Medida | 0.7.0 | 0.8.0 | Diferencia |
|---|---|---|---|---|---|
| W4 | 3 000 | mueren | 82 | 83 | +0.03 puntos [−0.92, 0.99] |
| W4 | 3 000 | mueren antes de 10 000 pasos | 8 | 17 | +0.30 puntos [−0.07, 0.67] |
| **W4** | 3 000 | **acierto al anticipar** | **0.9620** | 0.9607 | **−0.0013 [−0.0019, −0.0008]** |
| W4 | 3 000 | acierto con reglas nunca vistas | 0.9044 | 0.9019 | −0.0024 [−0.0049, 0.0002] |
| CartPole | 200 | terminan sin caerse | 10.5 % | **89.5 %** | +79.0 puntos [72.5, 85.5] |
| CartPole | 200 | pasos en dominarlo | 32 984 | **19 946** | −13 040 [−14 950, −11 130] |
| CartPole | 200 | no lo dominan | 26 | **1** | −12.5 puntos [−18.0, −7.0] |
| CartPole | 200 | acierto en el último quinto | 0.833 | **0.987** | +0.155 [0.131, 0.178] |
| CartPole | 200 | retorno | 460.1 | **468.3** | +8.3 [6.8, 9.7] |
| Orden original | 200 | Atrapar después de su espejo y Pong, primeros 40 | 0.612 | **0.861** | +0.250 [0.192, 0.307] |
| Orden original | 200 | Pong nuevo, primeros 40 | 0.838 | 0.857 | +0.020 [−0.004, 0.043] |
| Orden original | 200 | examen final: Atrapar | 0.879 | **0.940** | +0.061 [0.017, 0.105] |
| Orden original | 200 | examen final: espejo | 0.798 | **0.981** | +0.183 [0.134, 0.231] |
| Orden original | 200 | examen final: Pong | 0.993 | **0.997** | +0.003 [0.000, 0.006] |
| Vuelven los tres | 200 | espejo, primeros 40 al volver | 0.945 | **0.969** | +0.024 [0.001, 0.047] |
| Vuelven los tres | 200 | Atrapar, primeros 40 al volver | 0.888 | **0.928** | +0.040 [0.000, 0.079] |
| Vuelven los tres | 200 | Pong, primeros 40 al volver | 0.912 | **0.965** | +0.053 [0.024, 0.081] |
| Vuelven los tres | 200 | examen final: Atrapar | 0.904 | 0.909 | +0.005 [−0.048, 0.058] |
| Vuelven los tres | 200 | examen final: espejo | 0.743 | **0.987** | +0.244 [0.189, 0.299] |
| Familia sin símbolo | 200 | pasos en dominar los tres | 27 507 | **24 921** | −2 586 [−4 333, −838] |
| Familia sin símbolo | 200 | CartPole al final | 0.726 | **0.936** | +0.210 [0.156, 0.264] |
| Familia sin símbolo | 200 | Atrapar y Pong al final | 0.969 y 0.985 | **0.982** y **0.994** | +0.013 [0.000, 0.026] y +0.010 [0.002, 0.017] |
| Familia con símbolo | 200 | pasos en dominar los tres | 17 149 | 17 801 | +652 [−233, 1 538] |
| Familia con símbolo | 200 | acierto al final, los tres juegos | 0.977 | **0.987** | +0.010 [0.001, 0.019] |
| Familia con símbolo | 200 | CartPole al final | 0.975 | **0.994** | +0.019 [0.003, 0.035] |
| Izquierda y derecha invertidas | 200 | primeros 40 al cambiar | 0.971 | **0.991** | +0.019 [0.007, 0.032] |
| Izquierda y derecha invertidas | 200 | primeros 40 al volver | 0.980 | **0.993** | +0.014 [0.001, 0.026] |
| Izquierda y derecha invertidas | 200 | pasos en dominar el cambiado | 520 | **420** | −100 [−160, −41] |
| Los tres actos rotados | 150 | primeros 40 al cambiar | 0.964 | **0.990** | +0.026 [0.010, 0.043] |
| Los tres actos rotados | 150 | primeros 40 al volver | 0.954 | **0.996** | +0.042 [0.016, 0.067] |
| Los tres actos rotados | 150 | pasos en dominar el cambiado | 523 | **445** | −78 [−151, −5] |
| Dos actos permutados | 200 | primeros 40 al cambiar | 0.952 | **0.991** | +0.039 [0.020, 0.058] |
| Dos actos permutados | 200 | primeros 40 al volver | 0.955 | **0.994** | +0.040 [0.021, 0.058] |
| Dos actos permutados | 200 | pasos en dominar el cambiado | 588 | **441** | −147 [−238, −56] |
| Mandos que se dan vuelta cinco veces | 100 | primeros 10 al volver cada uno | 0.957 | **0.984** | +0.028 [0.010, 0.045] |
| Mandos que se dan vuelta cinco veces | 100 | primeros 40 al volver cada uno | 0.974 | 0.986 | +0.013 [−0.003, 0.029] |
| Mandos que se dan vuelta cinco veces | 100 | examen final, mandos derechos | 0.938 | **0.992** | +0.054 [0.012, 0.096] |
| El cuerpo queda invertido | 100 | primeros 40 al invertirse | 0.963 | **0.984** | +0.021 [0.008, 0.035] |
| El cuerpo queda invertido | 100 | Pong nuevo, primeros 40 | 0.845 | 0.866 | +0.021 [−0.011, 0.053] |
| El cuerpo queda invertido | 100 | pasos en dominar Pong | 8 038 | 8 337 | +299 [−954, 1 551] |
| El cuerpo queda invertido | 100 | examen final: Atrapar | 0.763 | **0.926** | +0.163 [0.077, 0.249] |
| El cuerpo queda invertido | 100 | examen final: Atrapar invertido | 0.978 | **0.995** | +0.017 [0.001, 0.033] |
| Secuencia de tres tareas en 17 tramos | 300 | pasos en dominar los cinco primeros tramos | 45 602 | **41 904** | −3 697 [−6 364, −1 031] |
| Secuencia de tres tareas en 17 tramos | 300 | acierto en los 12 tramos de vuelta | 0.940 | **0.951** | +0.011 [0.007, 0.014] |
| Secuencia de tres tareas en 17 tramos | 300 | examen final: CartPole | 0.972 | **0.999** | +0.027 [0.016, 0.037] |
| Secuencia de tres tareas en 17 tramos | 300 | examen final: Pong bajo | 0.999 | **1.000** | +0.001 [0.000, 0.002] |
| Secuencia de tres tareas en 17 tramos | 300 | examen final: Pong alto | 0.852 | 0.861 | +0.009 [−0.002, 0.019] |
| Secuencia de tres tareas en 17 tramos | 300 | gasto de aprender | 47.3 | **42.4** | −4.9 [−6.2, −3.5] |
| Acrobot | 300 | retorno | **−109.0** | −112.1 | −3.1 [−4.1, −2.1] |
| Acrobot | 300 | pasos en dominar | 4 907 | 4 907 | −1 [−32, 31] |
| Acrobot | 300 | terminan sin fallar (último quinto) | 94.0 % | 94.0 % | 0.0 [−3.5, 3.5] puntos |
| Acrobot | 300 | vidas con un camino de más de 130 pasos | 46 | 47 | |
| MountainCar | 300 | retorno | −133.5 | −133.7 | −0.1 [−0.8, 0.6] |
| MountainCar | 300 | pasos en dominar | 13 194 | 13 345 | +150 [−227, 527] |
| MountainCar | 300 | terminan sin fallar (último quinto) | 93.3 % | 91.7 % | −1.7 [−6.0, 2.6] puntos |
| MountainCar lenta | 40 | retorno | −559.2 | −562.2 | −2.9 [−19.0, 13.1] |
| MountainCar lenta | 40 | terminan sin fallar (último quinto) | 65.0 % | 77.5 % | +12.5 puntos [−9.9, 34.9] |
| Atrapar | 300 | terminan sin fallar (último quinto) | 0.3 % | **60.3 %** | +60.0 puntos [53.6, 66.4] |
| Atrapar | 300 | acierto en el último quinto | 0.990 | **0.996** | +0.006 [0.004, 0.007] |
| Atrapar | 300 | la copia congelada sin azar | 0.968 | **0.986** | +0.018 [0.006, 0.030] |
| Atrapar | 300 | pasos en dominar | 2 040 | 2 026 | −15 [−30, 1] |
| Buscar | 100 | terminan sin fallar (último quinto) | 0 % | **80 %** | +80.0 puntos [70.9, 89.2] |
| Buscar | 100 | acierto en el último quinto | 0.927 | **0.986** | +0.059 [0.050, 0.068] |
| Buscar | 100 | pasos en dominar | 5 450 | 5 639 | +189 [−100, 477] |
| Esquivar | 100 | terminan sin fallar (último quinto) | 0 % | **95 %** | +95.0 puntos [90.0, 100.0] |
| Esquivar | 100 | acierto en el último quinto | 0.983 | **0.999** | +0.016 [0.014, 0.017] |
| Esquivar | 100 | pasos en dominar | 2 418 | **1 746** | −672 [−917, −427] |
| Pong | 200 | terminan sin fallar (último quinto, dificultad fija) | 87.0 % | **95.5 %** | +8.5 puntos [2.8, 14.2] |
| Pong | 200 | pasos en dominar | 12 105 | 11 955 | −150 [−546, 246] |
| Pong | 200 | nivel al que llega | 16.1 | 16.1 | 0.0 [−0.3, 0.3] |
| Pong | 200 | energía al final, con dificultad que sube | **−0.3** | −2.8 | −2.4 [−4.4, −0.5] |
| Pong | 200 | aciertos por pelota cuando la dificultad sube | **0.768** | 0.761 | −0.007 [−0.013, −0.001] |
| Pong | 200 | la copia congelada sin azar | 1.000 | 0.999 | −0.001 [−0.003, 0.000] |
| Pong, primeros 20 minutos | 100 | tasa de golpes | 0.921 | 0.921 | 0.000 [−0.001, 0.001] |
| Elegir: Esquivar después de otro Esquivar | 200 | primeros 100 intentos (p100) | **0.940** | 0.901 | −0.038 [−0.044, −0.032] |
| Elegir: Esquivar después de otro Esquivar | 200 | pasos en dominar | **769** | 1 163 | +394 [279, 509] |
| Elegir: Esquivar después de Atrapar y Esquivar | 200 | primeros 100 intentos | **0.932** | 0.918 | −0.014 [−0.024, −0.005] |
| Elegir: Pong después de Esquivar y Atrapar | 200 | primeros 100 intentos | **0.915** | 0.899 | −0.016 [−0.031, −0.000] |
| Elegir: Esquivar recién nacida | 200 | primeros 100 intentos | 0.774 | **0.788** | +0.014 [0.010, 0.018] |
| Elegir: Pong recién nacida | 200 | primeros 100 intentos | 0.773 | **0.782** | +0.009 [0.006, 0.011] |
| Elegir: Esquivar después de Atrapar | 200 | primeros 100 intentos | 0.600 | **0.623** | +0.023 [0.008, 0.038] |
| Elegir: las otras nueve llegadas | 200 | primeros 100 intentos | | | sin diferencias demostradas |
| Cruce con calle cerrada | 100 | pasos en dominar | 5 992 | 5 777 | −214 [−591, 163] |
| Cruce con calle cerrada | 100 | primeros 40 al reabrirse | 0.999 | 1.000 | 0.000 [−0.001, 0.002] |
| Breakout | 30 | ladrillos por episodio | 7.94 | 7.93 | −0.01 [−1.30, 1.28] |
| Quietud | 40 | terminan sin fallar | 67.5 % | **100 %** | +32.5 puntos [15.0, 50.0] |
| Quietud en CartPole | 40 | terminan sin fallar | 55.0 % | **97.5 %** | +42.5 puntos [24.1, 61.0] |
| Pong con los mandos al revés | 60 | primeros 40 al cambiar | 0.482 | 0.491 | +0.009 [−0.061, 0.079] |
| Pong con los mandos al revés | 60 | primeros 40 al volver | 0.643 | 0.654 | +0.011 [−0.074, 0.096] |
| Atrapar con actos que mueven dos columnas | 60 | primeros 40 al cambiar | 0.579 | 0.578 | −0.001 [−0.008, 0.006] |
| Atrapar con actos que mueven dos columnas | 60 | primeros 40 al volver | 0.712 | 0.742 | +0.030 [−0.047, 0.107] |

**Lo que empeora.** Una red que vivió Esquivar llega peor a otro Esquivar, en líneas del ojo que nunca encendió. La medida que vale es p100, la preinscrita desde la 0.7.0: los primeros 100 intentos, y los que faltan hasta 100 porque ya lo dominó cuentan como aciertos. Con ella lo que falla crece un 63 %, y por la regla 9 es daño. Contando solo los intentos que hubo es 0.920 y 0.891, −0.029 [−0.034, −0.023], y crece un 35 %. Lo que no depende de esa cuenta también empeora: pasos en dominar, 769 y 1 163; primeros 10 intentos, 0.668 y 0.609, −0.059 [−0.087, −0.031]; primeros 20, 0.785 y 0.715, −0.070 [−0.088, −0.052]; primeros 50, 0.893 y 0.841, −0.052 [−0.061, −0.043]. Todas lo dominan con las dos versiones. La causa no se midió.

En Pong, cuando la dificultad sube, más vidas terminan en deuda de energía: por debajo de −5, 8 con la 0.7.0 y 23 con la 0.8.0; por debajo de −20, ninguna y 9. La pérdida es demostrada y por la regla 9 es daño; la mediana va de 0.37 a 0.24 y el nivel no cambia. También acierta 0.007 menos por pelota, un 0.9 %, sobre todo en los niveles 15 a 17: 0.687 y 0.671. En Acrobot el camino es 3.1 pasos más largo, un 2.9 %: dentro de la pérdida de 2 a 4 % declarada antes de medir, y demostrada. No cambia cuánto tarda en dominarlo, ni cuántas vidas terminan sin fallar, ni el décimo peor (−163.6 y −163.7). En W4 anticipa 0.0013 menos, y las muertes tempranas pasan de 8 a 17 sin que alcance para demostrarlo: 13 son las mismas que tenía QMSAVC y 4 cambian por `vara`. Al volver los tres, el décimo peor examen final de Atrapar baja de 0.60 a 0.48 aunque la media no cambia.

**Las vidas que no notan el cambio.** Por debajo de 0.7 en los primeros 40, sumando los tres cambios de actos, 550 vidas: al cambiar, 8 con la 0.7.0 y 1 con la 0.8.0; al volver, 11 y 2. Con los mandos que se dan vuelta cinco veces cambia de mapa 10.7 veces por vida, contra 6.5 de la 0.7.0: también cree en cambios que no hubo, y se corrige.

**La secuencia.** Alterna CartPole, Pong bajo y Pong alto. Las 300 vidas dominan los cinco primeros tramos con las dos versiones. Al final, CartPole queda por debajo de 0.8 en 7 vidas con la 0.7.0 y en ninguna con la 0.8.0; Pong alto, en 52 y en 44: sigue siendo la tarea que peor se conserva.

**De dónde sale la deuda en Pong: no se sabe.** Las mismas 200 vidas, mirando qué hace la red cada 1 000 pasos (`experiments/pong_energia_criterios.json`, escrito antes; `experiments/diag_pong_energia.py`).

- **No se duerme.** Hasta caer por debajo de −1 pasa aprendiendo el 97 % de los pasos. Caer es común a las dos versiones, 157 vidas con la 0.7.0 y 175 con la 0.8.0, y casi todas salen: 149 y 163.
- **Ninguna pieza del examen sacada sola lo cura de forma demostrada.** Sin `descansa`, `cierra` o `vara` queda igual: −2.9, −2.7 y −3.0 contra −2.8. Sin `reparte_sabe`, −1.6, +1.2 [−0.9, 3.3]; sin `llena`, −1.6, +1.1 [−1.1, 3.3]: en duda.
- **Que en deuda no pueda examinarse no alcanza para explicarlo.** Si se examina sin mirar la energía lo hacen 151 de las 171 que caen, y no se demuestra que mejore: −1.9, +0.8 [−1.2, 2.9].
- **Una forma sí cumple el criterio en estas vidas: `pobre`**, que se examina también en deuda si en el bloque falló menos que en todos los de antes. Energía −0.4, +2.4 [0.4, 4.3]; aciertos en la rampa +0.009 [0.002, 0.015]; bajo −5, 8 vidas. Pero casi no se examina más en deuda (55 vidas contra 48): mejora por otro lado, que no se aisló.
- **Cuidado al leerlo.** Se miró este mundo porque la 0.8.0 había salido mal en estas 200 vidas, y cualquier cambio que altere el azar de la vida tiende a acercarla a lo común. Las tres formas que lo alteran sin curar quedan entre −1.6 y −1.9, así que el daño verdadero puede ser menor que 2.4; contra la 0.7.0 las tres siguen perdiendo de forma demostrada. `pobre` necesita semillas nuevas con las dos redes antes de entrar.

**Con semillas nuevas el daño de Pong no se demuestra** (2027-01-01, después de publicar; `experiments/pobre_criterios.json`, rama agent/pobre08, escrito antes). 900 vidas por red, semillas 576000 a 576899, sin elegir el mundo por su resultado:

| Medida, 97.5 % | 0.7.0 | 0.8.0 | Diferencia |
|---|---|---|---|
| energía al final, con la dificultad que sube | −1.17 | −1.46 | −0.29 [−1.00, 0.42] |
| aciertos por pelota en la subida | 0.766 | 0.764 | −0.002 [−0.005, 0.001] |
| terminan por debajo de −5 | 54 | 68 | +1.6 puntos [−1.1, 4.2] |
| terminan sin fallar, dificultad fija | 87.6 % | **97.0 %** | +9.4 puntos [6.8, 12.1] |
| pasos en dominar | 12 298 | **12 132** | −166 [−270, −62] |

El −2.4 de la confirmación estaba inflado, y la 0.7.0 había salido mejor de lo que es: con 200 vidas pocas colas deciden la media. Queda en duda, no desmentido: el intervalo deja una pérdida de hasta 1.0. El criterio de esa tanda manda corregir lo publicado con este tamaño.

**`pobre` no pasa su puerta.** Contra la 0.8.0, en las mismas 900: energía +0.11 [−0.68, 0.90] y aciertos en la subida +0.003 [−0.000, 0.006], las dos principales al 98.75 %. No se demuestra ninguna, y por lo escrito no entra. La mejora de +2.4 que había mostrado era azar del mundo elegido. Muestra otra cosa, que no era su pregunta: domina en 10 251 pasos contra 12 132, −1 882 [−2 155, −1 608], y terminan sin fallar 99.2 % contra 97.0 %, +2.2 puntos [0.9, 3.6]. Es una hipótesis nueva, a confirmar con semillas nuevas y en los demás mundos.

**Cierre.** Pasa W4 y gana las tres principales. Hay dos daños por la regla 9, los dos fuera de lo que no se podía perder: la energía en la rampa de Pong y Esquivar después de otro Esquivar. El criterio escrito los manda al balance de la vida entera, y el balance es a favor. Arreglarlos va primero en el escalón siguiente. Las vidas están en `results/version08/`.

**El código.** La red confirmada es el default, y `examen=False` (`DEFECTO_070`) devuelve la 0.7.0. Se sacaron las formas descartadas de 6.44 a 6.47; las vidas no cambian (`experiments/verificar_version.py` las corre de nuevo y las compara enteras con las medidas). Sus guiones están en el commit cd5f5145.

**Un gasto sin uso.** Al terminar su mejor bloque la red paga una copia de la rama que solo usaba una forma descartada. Se midió así y sacarlo cambia la energía, y con ella las vidas: queda para el escalón siguiente.

### 6.49 Qué líneas son de la misma cosa

**La onda pasaba de una cosa a otra y corría el mapa ya aprendido. Decidir por grupo lo evita casi siempre y baja las caídas; en diseño, con semillas ya leídas.** Interruptor `marco_grupo`, apagado: así da vidas idénticas al candidato (14 de 14, en siete mundos). Metadato: 2027-01-01, diseño en la rama `agent/grupo` sobre `824bba88` (`experiments/diag_grupo.py`, crudos en `results/grupo`); sobre la 0.8.0, `agent/grupo08`, donde quedan solo `marco_grupo` y `marco_duda`.

- **La causa.** `juntas` separa dos líneas solo si se las vio encendidas a la vez. En Atrapar hay 20 pares de pelota y paleta que nunca pueden coincidir en la pantalla, y quedan para siempre como posibles lugares de una misma cosa. Cuando el anuncio entre ellas llega a 0.25, la onda pasa y tira de las dos.
- **Comprobado en una vida** (161024, cambiando una sola cosa). Como estaba, 19 de los últimos 31 intentos y 24 de 40 al volver los controles. Sin ese cruce, 31 de 31 y 40 de 40. Esa prueba le dice a la red qué líneas son de cada cosa: sirve para la causa.
- **El cruce viene antes de la caída.** 74 vidas del espejo; fases ya dominadas, sin cruces hasta un bloque de 40 intentos en que arrancan 10 o más. Candidato sin `limpia`, 56 casos: 39.4, 38.6 y, en el del cruce, 35.4 de 40; las que no cruzan, 39.7. También va al revés, pero poco: tras un bloque con 3 fallas o más arrancan a cruzar 7 de 117, y tras uno bueno 49 de 3 743.
- **La regla.** La onda no pasa de una línea a otra si una de las dos ya se vio encendida junto con una tercera que se mueve con la otra, y ese lazo es más fuerte que el de ellas dos. No agrega sinapsis.

Espejo (Atrapar, se invierten los controles y vuelven), 120 vidas. Caídas: bloques de 40 intentos con menos de 34 aciertos, por vida, después de dominar. Entre corchetes, 97.5 %; sin corregir por la cantidad de medidas.

| Medida | Candidato | Con la onda por grupo | Diferencia |
|---|---|---|---|
| Caídas, la primera vez | 0.40 | **0.13** | −0.27 [−0.39, −0.15] |
| Caídas, invertido | 0.25 | 0.10 | −0.15 [−0.30, 0.00] |
| Caídas, al volver | 0.10 | 0.04 | −0.06 [−0.15, 0.04] |
| Acierto ya dominado, la primera vez | 0.984 | **0.988** | +0.004 [0.001, 0.007] |
| Intentos en dominar, la primera vez | 223 | 221 | −2 [−16, 12] |
| Primeros 40 al volver | 0.991 | 0.992 | +0.001 [−0.009, 0.011] |
| Vidas con menos de 0.7 al volver | 1 | 0 | |

**Leer mal lo que hizo un acto.** Al abrir una rama, `separa` borra `juntas`. Hasta que cada par vuelve a coincidir, la red toma por movimiento de la paleta el cambio de una línea de la pelota, y anota el acto al revés. De las siete vidas de 120 en que el candidato sin `limpia` no notaba la vuelta de los controles, seis son por esto; la otra es 161024.

| Qué se probó | Las seis | Lo que cuesta |
|---|---|---|
| `limpia`: lo que ningún acto explica no tapa un cambio | 6 | nada medido; queda en el candidato |
| No borrar `juntas` | 6 | Pong fácil tras CartPole, 4 800 pasos más (medido aparte) |
| Dejarlas en duda para todo (`marco_duda="todo"`) | 6 | Pong fácil tras CartPole, 90 a 125 intentos, 9 vidas |
| En duda solo para leer el acto (`marco_duda="lee"`) | 6 | nada: 10 de 10 vidas con las mismas medidas en la secuencia |
| Leer por quién se mueve con quién (`efecto_grupo`) | 5 | ese lazo también se desgasta cuando se borra `juntas` |

- **La duda no reemplaza a `limpia`.** Sin ella, al invertirse los controles pierde 1.5 puntos en los primeros 40 (59 vidas, demostrado). Con ella, en el espejo la duda casi no cambia nada.
- **Donde la duda paga es cuando vuelven varios juegos.** Atrapar, su espejo, Pong, y vuelven los tres; 100 vidas. El candidato (la 0.8.0) abre de más: aprende otra vez en una rama nueva lo que ya sabía, porque lee mal sus actos recién abierta la rama y da vuelta el mapa varias veces.

| Vuelven los tres, 100 vidas | La 0.8.0 | Con la duda | Con la duda y la onda por grupo |
|---|---|---|---|
| Atrapar derecho al volver, primeros 40 | 0.942 | **0.996** (+0.054 [0.026, 0.082]) | **0.995** (+0.053 [0.024, 0.082]) |
| Vidas con menos de 0.7 en esos 40 | 3 | 0 | 0 |
| Atrapar invertido al volver, primeros 40 | 0.968 | **0.984** (+0.016 [0.004, 0.028]) | **0.987** (+0.020 [0.006, 0.034]) |
| Atrapar en el examen final | 0.934 | **0.991** (+0.057 [0.014, 0.100]) | **0.994** (+0.060 [0.016, 0.104]) |
| Abren y aprenden una rama de más | 7 | 0 | 1 |

- **Conservar la evidencia al abrir una rama no lo arregla** (`ramas.junta`, 60 vidas): 0.920 al volver, 3 vidas bajo 0.7. Conserva también lo mal leído.
- **La onda por grupo sola no alcanza ahí:** 7 vidas bajo 0.7 al volver contra 3, sin demostrar. Va con la duda.
- **En los demás mundos no se vio daño demostrado, también en diseño.** Familia sin símbolo, 100: con la duda, las mismas medidas en las 100; con las dos, caídas en Atrapar 0.78 a 0.46 (demostrado). Secuencia, 30: con la duda, las mismas en 29. Con la onda por grupo sola: MountainCar, 30, todas iguales; Pong, 40, 31 iguales; viento, 40, dominar 749 a 854 intentos (± 170); Breakout, 20, examen eligiendo lo mejor 11.9 a 10.1 (± 2.5).
- **Lo que no dice.** Son semillas de diseño y seis formas probadas, sin corregir por la cantidad de medidas. La confirmación va junto con las demás piezas de la versión que sigue.

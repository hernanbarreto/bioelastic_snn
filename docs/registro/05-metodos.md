[Registro experimental](README.md) · Métodos y registro de decisiones

## 5. Métodos

### 5.1 Batería de estabilidad

`experiments/exp_estabilidad.py` corre la red por defecto en todas las áreas, con 5 semillas y
siempre en validación. Tiene dos modos: `rapido`, de unos 91 minutos, que se corre antes de cada
fusión, y `completo`. Los criterios están en `experiments/estabilidad_criterios.json` y fijan tres
cosas por prueba: un piso que tiene que pasar cada semilla, un desvío máximo entre semillas y un
deterioro máximo. Los pisos miden colapso de semillas, no la distancia con la referencia humana.
El inventario de las 30 pruebas está en `experiments/estabilidad_inventario.json`. Los criterios
se aprobaron el 2026-12-08 sobre la línea de base e4d47b2, en modo rápido y con 5 semillas.

### 5.2 Regla de comparación

`exp_estabilidad.py comparar` compara dos commits prueba por prueba, y `poda.py` usa la misma
regla. Para cada métrica, A es la línea de base y B la variante. La regla es simétrica desde el
2026-12-12 y se fijó en este documento antes de aplicarla. Una prueba empeora si se cumple (a), (b)
o (c):

- **(a) Diferencia de medias.** La caída media pareada por semilla, en el sentido de «peor»,
  supera k veces el desvío entre semillas de A, con un piso numérico para las pruebas
  deterministas, cuyo ruido es 0.
- **(b) Cruces de piso pareados por semilla.** Se cuentan, sobre las semillas medidas en A y en B,
  las que quedan bajo su piso de estabilidad (`experiments/estabilidad_criterios.json`) en cada
  una. Con b las semillas que pasan en A y cruzan en B, y c las que cruzan en A y pasan en B, hay
  empeoramiento solo si b > c y la prueba de McNemar exacta sobre los b + c pares discordantes da
  p < 0.05. La prueba es unilateral, porque la hipótesis tiene dirección: B cruza más que A. Su
  valor es p = P(X ≥ b), con X ~ Binomial(b + c, 1/2).
- **(c) Resuelve o no resuelve.** Lo mismo que (b) para las pruebas con un criterio binario de
  resolución por semilla: «cruza» es «no resuelve».

Consecuencias de la potencia de (b) y (c), calculadas antes de aplicar la regla:

- Con 5 semillas, la regla solo marca 5 cruces contra 0 (p = 0.031); 4 contra 0 da 0.0625.
- Con 20 semillas, marca, por ejemplo, 5 contra 0 (0.031) o 7 contra 1 (0.035), pero no 6 contra 1
  (0.0625).
- Un cruce aislado ya no basta: el colapso de una sola semilla tiene que verse en la media, por
  (a).

El ruido es el desvío de A y no el mayor de los dos desvíos: una semilla que colapsa en B inflaba
su propio ruido y escondía el colapso. Hasta ceb9208 se usaba el mayor de los dos.

**Regla anterior, hasta el 2026-12-11: asimétrica.** Empeoraba si alguna semilla que en A pasaba su
piso no lo pasaba en B, aunque otra semilla cruzara en A y no en B. Se agregó al medir
`juicio_falla`: la reversión de la semilla 0 pasaba de 1.3 a 7.3 errores, sobre el piso de 6. Con
20 semillas en `en_curso`, A y B tienen un cruce cada una, en semillas distintas, y la regla marcaba
empeoramiento. Es un defecto lógico: el resultado depende de qué semilla cruza y no de cuántas.

**Re-aplicación**, con el procedimiento fijado antes de aplicarla:

- Cada decisión de `results/poda/resumen.json` se vuelve a juzgar con la regla simétrica y los datos
  guardados, y también el re-veredicto de `en_curso` y el default de dendritas de la etapa 2.
- Se mantienen el atajo «sin uso» de `poda.py` (idéntico en las semillas 0 y 1) y el paso de 20
  semillas en las pruebas de menos de medio minuto por semilla.
- Dos excepciones: `eco`, que se verifica con todas las semillas, 20 en las pruebas cortas y 5 en
  el resto; y todo mecanismo cuya decisión pase a «se borra», al que, antes de borrarlo, se le miden
  todas las semillas de las pruebas «sin uso» o pendientes.
- Cada cambio se aplica al código, con tests verdes y goldens regenerados, y queda en el registro
  de resultados negativos con la causa «regla de piso asimétrica».
- Agregado el 2026-12-12, antes de medirla: si un mecanismo pasa a «se borra», también entra la
  prueba de su razón de ser cuando la batería no la tiene (paso 1 de `poda.py`). Para `back`, es la
  relación inversa que no se observó (`test_inverse_relation_is_inferred_only_with_the_bidirectional_map`):
  20 semillas, acierto con cadenas de 5 y de 9, con y sin el mecanismo, y la misma regla, con
  «resuelve» si el acierto es de al menos 0.95.
- Agregado el 2026-12-12, antes de medirlo: como main cambió la homeostasis por defecto (eta_ip
  1e-3, eta_pv 0.1) después de la medición de XOR, el default de la meseta se juzga también con
  XOR medido de nuevo con el código vigente: 10 semillas, meseta K 3 + gnorm contra sin meseta,
  la evaluación de 20 presentaciones y la de una, y la misma regla.

### 5.3 Repetición con 20 semillas en pruebas cortas

Antes de borrar un mecanismo por ablación, si la prueba cambia con el parche y cuesta menos de medio
minuto por semilla, la misma regla se repite con 20 semillas, de la 0 a la 19.

### 5.4 Preinscripción de criterios

- Todo criterio de éxito o de fracaso se fija y se commitea antes de medir: el JSON de criterios
  de cada experimento está en `experiments/` o en `results/<experimento>/`.
- Todo desvío del protocolo fijado se registra con su causa, en el JSON de criterios y en el
  registro de resultados negativos.
- No entra ningún mecanismo nuevo sin dos cosas fijadas antes de implementarlo: un criterio de
  abandono y un benchmark externo con cifra publicada o línea base local con los mismos datos.
- **Hardware o arquitectura.** Una capacidad solo se da por «limitada por el hardware» si su
  curva de escalado, exactitud contra neuronas y datos en 3 escalas o más, sigue subiendo. Si se
  aplana, el límite es de diseño y hay que corregirlo.

### 5.5 Semillas piloto, de selección y de medición

- En el mundo digital, los pilotos usan semillas desde la 100. Las fases 1 a 3 midieron con las
  semillas 0 a 4 (`results/mundo/criterios_fase3.json`).
- En la etapa 4, la calibración usa las semillas piloto 100 a 104. Necesidad 1 midió con las
  semillas 0 a 9; desde necesidad 2, la medición usa 33 semillas por potencia: 0 a 32 en
  necesidad 2 y 2t, y 33 a 65, nuevas, en necesidad 3.
- El banco de conjunciones calibra con las semillas 100 y 101 y mide con las semillas 0 a 9.
- En la línea de base, la configuración se elige en validación con unas semillas y se mide una sola
  vez en test con otras: por ejemplo, Split por clases en test con las semillas 3 a 5, la
  validación de votos calibrados con las semillas 10 a 14, y en L3 la elección con s4 y s1 y la
  decisión con s0, s2 y s3.
- Validación separada del test, con 3 semillas como mínimo.

### 5.6 Reglas de trabajo

- La red es una sola y todo va encendido.
- El README es un documento científico corto sobre la versión vigente: modelo, métodos, resultados y límites. Informa solo los valores de esa versión, sin compararla con las anteriores ni con otras redes. La historia, las comparaciones y las pruebas van a este registro. Los dos se actualizan en el mismo cambio que publica una versión o cierra una medición que los afecta.
- Cada bloque termina en un cambio por defecto o en borrar el mecanismo.
- Antes de cada cambio, leer los originales.
- Fijar el criterio antes de medir.
- Un proceso pesado a la vez, porque la máquina tiene 2 CPU. Todo se corre con
  `OMP_NUM_THREADS=1`; las corridas largas se reanudan con `--skip-existing`.
- Compuerta de integración: con todo encendido, la red rinde al menos lo mismo que con cada
  mecanismo solo, y el arbitraje elige solo. Elegir mecanismos a mano según la tarea no vale. El
  mecanismo que no pasa la compuerta se saca.
- Las líneas se prueban por separado antes de integrarlas: núcleo de aprendizaje continuo,
  sistema cognitivo e integración entre percepción y razonamiento.

### 5.7 Criterios de abandono de la línea de base

- C: si con ancho creciente por nivel y aprendizaje de invariancia por continuidad temporal la
  sonda del nivel 2 no supera a la del 1, la pila de áreas hacia adelante es el diseño
  equivocado y se reemplaza.
- F: si a escala reducida no supera a un modelo de n-gramas con los mismos datos, el mecanismo
  de secuencias es el equivocado.
- G: si al pasar la memoria de trabajo a neuronas se pierde el razonamiento ya logrado, el
  Thinker es un programa con control aprendido y no una red.

### 5.8 Registro de decisiones

Cada fila es una decisión de protocolo o de diseño de una prueba: qué se decidió, con qué evidencia y
por qué regla. Las filas van de la más reciente a la más antigua. La fecha es un metadato.

| Fecha | Decisión | Evidencia | Regla |
|---|---|---|---|
| 2026-12-31 | **El mapa y notar que los actos cambiaron pasan al default (versión 0.7.0),** con el peso del marco repartido entre los ejes. `DEFECTO_060` devuelve la 0.6.0. El examen de lo que sabe, repartir el azar y descansar no entran | Gana al cambiar los actos, al elegir la experiencia, al volver y al aprender Atrapar, Esquivar, Buscar, Pong y dos familias; 3 000 vidas de W4 idénticas; pierde Pong después de volver a Atrapar, el tercero de la familia sin símbolo, la primera vez de CartPole en la secuencia y cuando cada acto mueve el doble ([13](13-comparaciones-de-la-0.7.0.md)) | Reglas 13 y 14 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas) |
| 2027-01-01 | **El examen de sí misma y los mapas por rama pasan al default (versión 0.8.0).** `examen=False` devuelve la 0.7.0. Salen del código las versiones anteriores a la 0.7.0 | Confirmada en 27 mundos con vidas nuevas: pasa W4 y gana las tres medidas principales (CartPole sin caerse, Atrapar después de Pong y CartPole al final de la familia sin símbolo). Pierde de forma demostrada en anticipar en W4, en el retorno de Acrobot, en la energía de Pong cuando la dificultad sube y en Esquivar después de otro Esquivar ([14](14-comparaciones-de-la-0.8.0.md)). (Corrección del mismo día: con 900 vidas nuevas la pérdida de energía en Pong no se demuestra, −0.29 [−1.00, +0.42].) Las dos últimas son daño por la regla 9 y no estaban entre lo que no se puede perder: entra por el balance de la vida entera, y corregirlas va primero en la versión siguiente | Reglas 9, 13 y 14 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas) |
| 2026-12-28 | **El horizonte aprendido, el repaso hacia atrás y la corrección del marco pasan al default (versión 0.6.0).** `DEFECTO_050` devuelve la 0.5.0 | Gana en MountainCar, la secuencia, Pong y la familia sin símbolo; en W4, 161 muertes contra 152 en 6 000 pares, sin demostrarse; pierde en Acrobot, 12 vidas trabadas contra 2 ([6.43](06c-resultados-6.36-a-6.43.md#643-la-060-horizonte-aprendido-y-repaso-hacia-atrás)) | Reglas 11, 13 y 14 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas) |
| 2026-12-28 | **El paquete de cuatro piezas no pasa al default y se avanza por escalones.** Primero, horizonte y repaso | Gana en casi todos los mundos y en W4 mueren 49 de 200 contra 6. Horizonte y repaso, 6 000 pares: 161 contra 152 ([6.43](06c-resultados-6.36-a-6.43.md#643-la-060-horizonte-aprendido-y-repaso-hacia-atrás)) | Regla 14 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas) |
| 2026-12-28 | **La red entera pasa al default (versión 0.5.0):** recuerdos por contraste, soltar, marco propio con las coordenadas de cada rama y repaso repartido en la vigilia. La interfaz de cada mundo dice qué actos se oponen, que es saber del propio cuerpo; queda pendiente que la red lo aprenda sola de lo que cada acto anuncia | Contra la 0.4.0 gana en las familias, la secuencia, el espejo, la calle, el nivel de Pong y la quietud de Pong; pierde en la anticipación de W4, la quietud de CartPole, Pong bajo y los primeros intentos al volver del espejo. Acrobot y la vida de W4 perdían con la forma sin «mejora»; con ella no se demuestra ([6.41](06c-resultados-6.36-a-6.43.md#641-la-red-entera-recuerdos-soltar-y-marco-juntos)) | Regla 13 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas): decide el balance |
| 2026-12-28 | Las coordenadas del marco son de cada rama y el repaso se queda, aunque los dos se podrían sacar por simpleza | Con las comunes se olvida del espejo, 0.162 contra 0.453; sin repaso el MNIST dividido cae de 0.824 a 0.303 ([6.41](06c-resultados-6.36-a-6.43.md#641-la-red-entera-recuerdos-soltar-y-marco-juntos)) | Reglas 11 y 13 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas) |
| 2026-12-28 | Los juegos se informan también con el éxito sostenido y con lo que la red sabe aparte de lo que hace. El default no cambia | El retorno medio de MountainCar subía y solo 12 de 100 vidas terminan llegando siempre; CartPole sabe y se cae ([6.37](06c-resultados-6.36-a-6.43.md#637-capas-que-pagan-la-vuelta-del-error-que-aprende)) | Regla 10 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas) |
| 2026-12-27 | Soltar usa la señal que no depende del símbolo, y el marco queda en la forma con ejes. Las dos van a la red entera | Sobre la 0.4.0, soltar resuelve el espejo y su costo es 1.8 % del nivel de Pong. Los ejes ganan a la forma anterior en la suma, aunque son más lentos en atrapar ([6.39](06c-resultados-6.36-a-6.43.md#639-usar-lo-aprendido-en-otro-problema-de-dónde-sale-lo-común)) | Regla 13 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas): decide el balance |
| 2026-12-27 | **La vuelta que aprende y la exploración corregida pasan al default (versión 0.4.0), con la tasa 0.1 para todos los mundos.** Lo que se mida desde ahora se compara con esta | W4 +1 338 [+1 001, +1 675] pasos, 1 000 pares; gana en Pong, CartPole, Acrobot, MountainCar y los desafíos; en Atrapar aprende antes y empata al final; en el MNIST dividido gana con la tasa del banco y empata con la única. Gasta 10 % más en MountainCar. Los permutados y Breakout, en curso ([6.37](06c-resultados-6.36-a-6.43.md#637-capas-que-pagan-la-vuelta-del-error-que-aprende)) | Reglas 9 y 13 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas); criterios preinscritos |
| 2026-12-27 | Soltar el hábito es candidata a la versión que junta las piezas; leer lo que anticipa no entra. El default no cambia | Soltar gana en el espejo y en atrapar y no daña los mundos medidos; leer lo que anticipa daña CartPole ([6.39](06c-resultados-6.36-a-6.43.md#639-usar-lo-aprendido-en-otro-problema-de-dónde-sale-lo-común)) | Regla 9 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas), preinscrita antes de medir |
| 2026-12-27 | Auditoría del default: una pieza sobra solo si se demuestra que sin ella no se pierde el 10 % en lo que aprende, en la rapidez ni en el gasto; con duda, queda. Las que sobren se sacan juntas en una prueba final | 15 de 27 funciones y partes nunca se probaron sacándolas ([6.38](06c-resultados-6.36-a-6.43.md#638-qué-es-necesario-auditoría-del-default)) | Regla 11 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas), preinscrita antes de medir |
| 2026-12-26 | **El sueño de episodios pasa al default (versión 0.3.0).** Lo medido o en curso contra el default anterior no se mezcla con lo que se mida contra este | Gana en los tres bancos, cumple en W4 con 272 semillas y no daña Pong con 90 pares. CartPole, 20 pares, y MountainCar, 10, sin daño demostrado en el retorno ([6.26](06b-resultados-6.19-a-6.35.md#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)) | Regla 9 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas): ganar en un mundo alcanza si no daña los otros |
| 2026-12-26 | El sueño de episodios entra en la versión nueva de la red. El default no cambia hasta comparar la versión entera | En 90 vidas nuevas del Pong que evoluciona, −0.12 niveles, IC [−0.61, 0.36]: queda excluida una pérdida del 10 % ([6.26](06b-resultados-6.19-a-6.35.md#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)) | Regla 9 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas), preinscrita antes de medir |
| 2026-12-26 | Modos y tasa por separado: el default no cambia, y la medición se corta con W4, MountainCar y 47 semillas de Breakout | En W4 el default vive más y anticipa mejor que las otras tres combinaciones; CartPole, Pong y los bancos no podían cambiar la decisión ([6.34](06b-resultados-6.19-a-6.35.md#634-velocidad-por-modo-y-tasa-por-separado-qué-quitó-cada-cambio)) | Regla 8 y regla 9 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas) |
| 2026-12-26 | Las piezas descartadas se releen con la regla 9: nueve vuelven a la cola o siguen en ella, y las que ayuden se prueban juntas en una versión nueva | [8.6](08-trabajo-en-curso.md#86-revisión-de-lo-descartado) | Regla 9 de 2.5 |
| 2026-12-26 | Elegir entre la red que aprende y su promedio: no se construye, y se cierra la línea del filtro del actor, sin otra variante | Por errores harían falta 81 000 y 32 000 pasos, y un nivel dura 3 579; ninguna de cuatro señales propias decide en menos de 300 000 con el signo correcto; sin ganancia a la vista en Breakout ni en CartPole ([6.32](06b-resultados-6.19-a-6.35.md#632-elegir-entre-la-red-que-aprende-y-su-promedio-diagnóstico-previo-y-cierre-de-la-línea)) | Compuerta preinscrita; dos mundos o más (regla 8 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas)) |
| 2026-12-26 | Dos vías con el vínculo sujeto a la necesidad: no se lleva al cerebro ni se mide. La función sigue abierta, con otra forma propuesta | Cumple 1 de 4 condiciones: pierde 0.85 niveles cuando el mundo evoluciona, suma 46 errores tras un salto y empata con el vínculo al azar ([6.31](06b-resultados-6.19-a-6.35.md#631-actor-de-dos-vías-con-el-vínculo-sujeto-a-la-necesidad-diagnóstico-previo)) | Compuerta preinscrita; sin reajustar la señal con las semillas que la juzgaron |
| 2026-12-26 | Modo de bajo consumo: no pasa al default y queda como candidata con tests (`CerebroTasas(bajo_consumo=...)`). Sin confirmación y sin W4. Las 20 semillas no se amplían | Ningún juego empeora y el gasto baja 18 a 33 %; el nivel en Pong puede haber bajado hasta 1.35, más que el margen de 0.995; empata con el default de 25 unidades, que gasta casi lo mismo ([6.30](06b-resultados-6.19-a-6.35.md#630-modo-de-bajo-consumo-la-deuda-baja-la-actividad-de-las-ocultas)) | Decisión preinscrita: ningún mundo no concluyente y ganarle a los dos controles; control de capacidad (Lo que sigue 14) |
| 2026-12-26 | Bajar la deuda deja de ser una vía para que la red rinda más. Una pieza que solo ahorra se juzga por energía, con el rendimiento no inferior | Sin pagar spikes ni sinapsis, el default no juega mejor en ningún mundo y pierde 3.4 niveles en Pong y 16 pasos en CartPole ([6.30](06b-resultados-6.19-a-6.35.md#630-modo-de-bajo-consumo-la-deuda-baja-la-actividad-de-las-ocultas)) | Principio de prioridad ([2.5](02-principios.md#25-plan-de-investigación-por-etapas)) |
| 2026-12-26 | Silencio de la vida: no entra al default en esta forma; queda apagada. La medición se detiene con W4 dañado y sigue la forma corregida | Gana en MountainCar y Acrobot; en W4, −2 922 pasos, IC 97.5 % [−4 641, −1 203] ([6.35](06b-resultados-6.19-a-6.35.md#635-el-silencio-de-la-vida-explorar-solo-cuando-nada-de-lo-que-pasa-enseña)) | Regla 9: daño demostrado del 10 % o más |
| 2026-12-27 | Silencio de la vida con la cuenta de sustento: entra a la versión que junta las piezas que ayudan. El default no cambia hasta medir esa versión entera | Gana en MountainCar y Acrobot; en W4, +443 pasos, IC 97.5 % [−905, 1 790]; ningún daño demostrado en siete mundos. Breakout sigue en duda ([6.35](06b-resultados-6.19-a-6.35.md#635-el-silencio-de-la-vida-explorar-solo-cuando-nada-de-lo-que-pasa-enseña)) | Regla 9: gana donde se puede medir, no daña y cumple la regla 8 |
| 2026-12-26 | W4 juzga el daño de una pieza que explora y no su valor | Los controles programados no ganan nada explorando ([6.35](06b-resultados-6.19-a-6.35.md#635-el-silencio-de-la-vida-explorar-solo-cuando-nada-de-lo-que-pasa-enseña)) | Regla 6: validez del mundo |
| 2026-12-26 | Explorar en la elección: no se mide y queda como candidata con tests (`CerebroTasas(explorar=w)`) | Ningún w pasa la compuerta: con 100, la tasa final de Pong cae −0.036, IC [−0.059, −0.013], y el criterio llega 11 883 pasos después ([6.33](06b-resultados-6.19-a-6.35.md#633-explorar-en-la-elección-y-no-en-el-aprendizaje)) | Compuerta de no daño con 150 vidas y conteo de vidas trabadas, preinscrita |
| 2026-12-26 | Explorar en la elección: la elegibilidad del actor usa la probabilidad con que se eligió el acto, con el sesgo | Con la propia, la exploración se escribe en el actor: 10 de 60 vidas trabadas contra 2 ([6.33](06b-resultados-6.19-a-6.35.md#633-explorar-en-la-elección-y-no-en-el-aprendizaje)) | Argumento y diagnóstico barato, antes de construir |
| 2026-12-26 | Compuertas de no daño en Pong: 150 vidas y las trabadas como medida propia | Las vidas son bimodales y el default traba el 3.6 %: con 20, dos vidas deciden ([6.33](06b-resultados-6.19-a-6.35.md#633-explorar-en-la-elección-y-no-en-el-aprendizaje)) | Potencia de 0.84 para un 12 % |
| 2026-12-26 | Curiosidad por progreso: no se construye. Se pasa al valor de lo desconocido, otro mecanismo | La red congelada, que no aprende, da la misma señal que la viva; y en la entrada completa lo que parecía progreso es un conteo de visitas ([6.29](06b-resultados-6.19-a-6.35.md#629-curiosidad-por-progreso-al-aprender-y-el-valor-de-lo-desconocido)) | Diagnóstico barato antes de construir |
| 2026-12-26 | Valor de lo desconocido: no se mide y queda como candidata con tests (`CerebroTasas(desconocido=w)`) | Ningún w pasa la compuerta. Con 10 falla solo la tasa final de Pong (−0.070, IC [−0.143, 0.002]); con 30 y 100, más medidas ([6.29](06b-resultados-6.19-a-6.35.md#629-curiosidad-por-progreso-al-aprender-y-el-valor-de-lo-desconocido)) | Compuerta de no daño en Pong, CartPole y W4, preinscrita antes de calibrar |
| 2026-12-26 | Circuito lateral de la velocidad por modo: la norma de cada fila se acota en 1.5. Entra al default como arreglo, no como pieza | La regla sin cota diverge ante un salto de potencia. En el default la cota no actúa: 18 vidas enteras idénticas bit a bit con y sin ella ([6.27](06b-resultados-6.19-a-6.35.md#627-consolidación-en-la-sinapsis-variables-lentas-en-el-actor-el-crítico-y-toda-la-red)) | Un arreglo no puede cambiar al default donde el defecto no aparece |
| 2026-12-25 | Curiosidad y predicción larga: no pasan al default y quedan como candidatas con tests (`CerebroTasas(curiosidad=9.0)`, `CerebroTasas(prospectiva=(0.8, 0.95))`). Las dos funciones siguen abiertas, con otra forma propuesta para cada una | La curiosidad corrige la exploración en MountainCar (12 de 20 vidas cumplen el criterio, contra 0) y empeora Pong, CartPole y W4; la predicción larga no gana en ningún mundo y gasta más ([6.28](06b-resultados-6.19-a-6.35.md#628-curiosidad-y-memoria-temporal-la-novedad-como-premio-y-la-predicción-larga)) | Mejorar dos o más mundos, no empeorar ninguno y regla 8 (preinscripción, enmienda 4) |
| 2026-12-25 | Curiosidad: se mide con peso 9, y no con el 27 que ganó la calibración | Con 27, las vidas piloto de W4 duran el 78 % de las del default; con 9, el 91 % ([6.28](06b-resultados-6.19-a-6.35.md#628-curiosidad-y-memoria-temporal-la-novedad-como-premio-y-la-predicción-larga)) | Chequeo de W4 preinscrito: anticipación y al menos el 90 % de la vida |
| 2026-12-25 | Curiosidad y predicción larga: la decisión sale de una batería propia, con la lógica del examen único, y no de sus 5 semillas | 6.24 y 6.25 mostraron que 5 semillas no detectan daños; fijado antes de medir ([6.28](06b-resultados-6.19-a-6.35.md#628-curiosidad-y-memoria-temporal-la-novedad-como-premio-y-la-predicción-larga)) | Preinscripción, enmienda 4 ([5.4](#54-preinscripción-de-criterios)) |
| 2026-12-25 | Consolidación en la sinapsis: no se mide, ni en el actor y el crítico ni en toda la red, y queda como candidata con tests (`CerebroTasas(consolidacion=...)`). La función sigue abierta, con otra forma propuesta | Ninguna de las 8 configuraciones supera al default en las semillas piloto (puntajes de −0.38 a −5.01), y el daño crece con el largo de la cadena ([6.27](06b-resultados-6.19-a-6.35.md#627-consolidación-en-la-sinapsis-variables-lentas-en-el-actor-el-crítico-y-toda-la-red)) | Compuerta preinscrita: sin una configuración que prometa, no se mide; regla 6 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas) |
| 2026-12-25 | Las mediciones que siguen a un cambio de máquina corren el default pareado en la misma máquina, sin usar la caché del examen | Otro procesador redondea distinto: CartPole, semilla 7001, da 383.61 contra 388.84 en la caché | Comparación pareada ([5.2](#52-regla-de-comparación)) |
| 2026-12-25 | Sueño de episodios, por necesidad y seguro: no pasa al default y queda como candidato con tests (`CerebroTasas(sueno={"memoria": "episodica", "seguro": True, ...})`). La función sigue abierta, con otra forma propuesta | Gana en los tres bancos y cumple en W4, pero empeora el Pong que evoluciona: −1.85 niveles, IC [−3.48, −0.22], 20 semillas ([6.26](06b-resultados-6.19-a-6.35.md#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)) | La preinscripción pide un examen sin ningún mundo que empeore; regla 6 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas) |
| 2026-12-25 | Sueño de episodios: Pong y Breakout del examen se amplían de 5 a 20 semillas, con la regla «daña, no daña o no concluyente» y un margen de un desvío del default, fijados antes de correr. No se vuelve a ampliar | Con 5 semillas las cuatro medidas empataban con medias más bajas: empatar con ese intervalo no muestra que la pieza no dañe ([6.26](06b-resultados-6.19-a-6.35.md#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)) | Preinscripción, enmienda 2 ([5.4](#54-preinscripción-de-criterios)) |
| 2026-12-25 | Velocidad de aprendizaje: el repaso despierto y el tercer factor en las ocultas no pasan al default y quedan como candidatas con tests (`CerebroTasas(repaso=...)`, `CerebroTasas(tercer_factor=...)`). La función sigue abierta, con otra forma propuesta para cada una | H1 baja la tasa final en Pong 0.041 (100 semillas) y la vida en W4 3 385 pasos (136 semillas); H2 empata Pong y gasta más en Breakout sin mejorar ([6.25](06b-resultados-6.19-a-6.35.md#625-velocidad-de-aprendizaje-repaso-despierto-y-tercer-factor-en-las-ocultas)) | Criterios preinscritos; regla 8 de 2.5; regla 6 |
| 2026-12-25 | Repaso despierto: no se lee como «deuda de energía» de la regla 8, aunque en W4 anticipe más y muera por energía | El acierto baja en Pong, y la regla exige que no empeore en ningún mundo ([6.25](06b-resultados-6.19-a-6.35.md#625-velocidad-de-aprendizaje-repaso-despierto-y-tercer-factor-en-las-ocultas)) | Regla 8 de 2.5, causa de la pérdida de vida |
| 2026-12-24 | Repaso despierto: se mide κ 2 y largo 8, y no la configuración que ganó la calibración | Al cobrar los spikes laterales, como el sueño, la ganadora (κ 3, largo 8) pasó de 0.825 a 0.746, debajo del default. La regla de reemplazo se fijó antes de ver las siguientes ([6.25](06b-resultados-6.19-a-6.35.md#625-velocidad-de-aprendizaje-repaso-despierto-y-tercer-factor-en-las-ocultas)) | Preinscripción, enmienda 4 ([5.4](#54-preinscripción-de-criterios)) |
| 2026-12-24 | Regulación: la compuerta de la acción y la temperatura por la tendencia no pasan al default y quedan como candidatas con tests (`CerebroTasas(compuerta_accion=...)`, `Emocion(tendencia=...)`). La función sigue abierta, con otra forma propuesta para cada una | En la batería, A empata en los cinco mundos y B mejora solo MountainCar, y solo en energía; las dos cumplen la regla 8 en W4 ([6.24](06b-resultados-6.19-a-6.35.md#624-regulación-compuerta-de-la-acción-y-temperatura-por-la-tendencia)) | Dos mundos o más (5.9 y regla 8 de 2.5); regla 6 |
| 2026-12-22 | Regulación: la decisión aplica la lógica del examen único a una batería propia con más semillas, y el examen de 5 semillas se informa. Los bancos externos no se miden: no tienen actor-crítico ni temperatura | Con 5 semillas, «sin efecto» es «no detectado» ([8.2](08-trabajo-en-curso.md#82-limitaciones)). Las adendas se registraron antes de ver mediciones de las piezas ([6.24](06b-resultados-6.19-a-6.35.md#624-regulación-compuerta-de-la-acción-y-temperatura-por-la-tendencia)) | Preinscripción (5.4) |
| 2026-12-22 | Batería de juegos: diagnósticos de la revisión externa (Breakout, el seguidor contra el interceptor; CartPole, si el RL colapsa), descriptivos y en semillas piloto, sin cambiar la medición | El interceptor no ve los ladrillos y pierde 125 pelotas por cada 10 000 pasos aun sin acciones pegajosas; el seguidor no pierde ninguna sin ellas. En CartPole el AC(λ) sigue subiendo a los 50 000 pasos y el DQN es inestable en 5 de 10 vidas, sin colapso ([6.21](06b-resultados-6.19-a-6.35.md#621-batería-de-juegos-breakout-mountaincar-y-cartpole)) | Separar evidencia de interpretación (regla 3 de 2.5) |
| 2026-12-22 | Examen único (`experiments/examen.py`, [5.9](#59-examen-único)): toda corrección futura se juzga en la batería completa contra el default vigente, con semillas registradas, y la que mejora un solo mundo se considera inducida y no entra | Una corrección que mejora un juego puede estar hecha a medida de ese juego. La batería mostró mundos que tiran en sentidos opuestos: en Breakout el default gana a sus versiones pasadas en energía; en MountainCar pierde contra ellas en aprendizaje ([6.21](06b-resultados-6.19-a-6.35.md#621-batería-de-juegos-breakout-mountaincar-y-cartpole)) | Red única (2.3); regla 8 de 2.5 |
| 2026-12-22 | Pong, prueba de maestría: el ideal es una racha de 1 000 llegadas seguidas sin errar en el juego fijo y el nivel 30 en el mundo que evoluciona, en vidas de hasta 2 millones de pasos, con semillas nuevas: 500 a 509 con la entrada de DishBrain y 510 a 514 con una variante diagnóstica de 32 sitios relativos y la altura de la paleta en 32 sitios | Antes de correr se midió qué alcanza con la información de la red, con controles que ven lo mismo: con 8 sitios, el seguidor codificado no erra en el nivel 0 y los controles codificados no pasan del nivel 11; con 32 + 32 sitios, un interceptor de dos cuadros llega al 27 a 30. La variante va aparte de la comparación con DishBrain, que conserva sus 8 sitios | El ideal tiene que poder alcanzarse con la entrada que recibe la red; preinscripción antes de medir ([6.19.1](06b-resultados-6.19-a-6.35.md#6191-prueba-de-maestría)) |
| 2026-12-22 | Batería de juegos: la prueba de maestría de Breakout usa vidas de hasta 3 millones de pasos en 10 semillas nuevas, de la 30 a la 39. El ideal se juzga contra un control programado que recibe la misma información de un paso que la red | Con acciones pegajosas ningún control llega a cero pérdidas: el que ve el estado exacto pierde 0.9 pelotas por cada 10 000 pasos. Sin memoria, la dirección de la pelota queda ambigua tras algunos rebotes, y el control de un paso pierde 5.0, contra 1.0 del que recuerda el paso anterior (semillas piloto 100 a 109) | El ideal tiene que poder alcanzarse con la entrada que recibe la red ([6.22](06b-resultados-6.19-a-6.35.md#622-breakout-prueba-de-maestría)) |
| 2026-12-22 | Batería de juegos: el moldeado de MountainCar (que acercarse a la meta también pague) queda como diagnóstico en las semillas piloto 100 a 104, sin RL, fuera de la medición. Usa como potencial la energía mecánica | La medición tiene que ser comparable con lo publicado, que usa el premio escaso. El moldeado es una pista externa, como un entrenador. Sirve para separar la exploración del control. Con la energía mecánica como potencial, se paga el balanceo de ida y vuelta y un ciclo no deja ganancia ([Ng, Harada y Russell 1999](https://mlanthology.org/icml/1999/ng1999icml-policy/)) | Preinscripción (5.4); la mejora interna que sigue, la exploración por necesidad de información, se mide con el premio escaso |
| 2026-12-22 | Capa rala fija: no pasa al default y queda como candidata fuera del default, con tests (`CerebroTasas(rala=128, rala_activas=8)`). Diseño: la versión densa de la prueba de concepto de 8.5; k activas calibradas en las semillas piloto con la energía contada; la serie de la estabilidad sin la capa, constante por construcción; en los bancos, N = 1 024 por presupuesto de CPU | En W4, 272 semillas nuevas: anticipa +0.014 (IC [0.011, 0.017]) y vive 3 624 pasos menos (ra − 0.9 vm, IC [−1 792, 266]; McNemar 16 contra 87), por la energía de la capa, 3.2 × 10⁻⁴ por paso. Antes de decidir se verificaron el mundo, el código y la cuenta de energía ([6.20](06b-resultados-6.19-a-6.35.md#620-capa-rala-fija-en-el-cerebro-prueba-formal)) | Criterios preinscritos de necesidad 4; regla 8 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas): gana en una prueba válida pero empeora la vida; regla 6: no se borra |
| 2026-12-22 | Sueño por necesidad: el sueño no pasa al default y queda como candidato | W4 no cumple la no inferioridad en vida ni en anticipación ([6.23](06b-resultados-6.19-a-6.35.md#623-sueño-por-necesidad-etapa-5-novena-prueba)); el dividido gana | Regla 8 y regla 6 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas) |
| 2026-12-21 | Batería de juegos: los juegos son Breakout de MinAtar, MountainCar de Gymnasium y CartPole como chequeo rápido. Seaquest queda fuera | Cada juego pone a prueba algo que Pong no exige: Breakout, el crédito diferido y la estrategia; MountainCar, la exploración con premio escaso; CartPole, el control fino. En Seaquest, el DQN publicado sigue cerca del azar al millón de pasos (figura 3 de [Young y Tian 2019](https://arxiv.org/abs/1903.03176)): a esta escala no discriminaría | Regla 7 de 2.5: lo que funcionó y dónde chocaron otros |
| 2026-12-21 | Batería de juegos: la red recibe vectores con códigos de lugar, no píxeles, y el RL de control recibe el mismo vector | Es la decisión de Pong: la interfaz es delgada y vive en el mundo, sin piezas nuevas en el cerebro. Las cifras publicadas de Breakout usan la grilla completa, con la posición exacta de cada ladrillo, y la diferencia se declara | Red única (2.3) |
| 2026-12-21 | Batería de juegos: el umbral de cada juego es el punto de equilibrio de la energía de la red | Liga el criterio a la necesidad: con ese rendimiento, la vida se sostiene. Breakout: 3 ladrillos por episodio; MountainCar: −160; CartPole: 110 pasos. Los umbrales publicados (−110, 195 y 475) se informan sin veredicto | Principio de necesidad (2.5) |
| 2026-12-21 | Batería de juegos: DQN y AC(λ) chicos en numpy, como los ejemplos de MinAtar, con los hiperparámetros elegidos en las semillas piloto 100 a 102. Si el elegido caía en el borde de la grilla, se agregaba un punto más allá antes de elegir | Mismo presupuesto de pasos y misma entrada que la red. Con el elegido en el borde, no se sabe si el óptimo está afuera. Pasó con DQN y AC(λ) en Breakout y en CartPole | Semillas piloto (5.5) |
| 2026-12-21 | Batería de juegos: 30 semillas de medición en Breakout, 20 en MountainCar y 10 en CartPole; resultados en `results/juegos/` | Por el costo: unos 13 minutos por semilla en Breakout con las 8 condiciones, con la máquina compartida. MinAtar también usa 30 corridas. `results/bateria/` ya guarda la batería de la línea de base | Preinscripción (5.4) |
| 2026-12-21 | Sueño por necesidad: θ_on 0.02, el extremo inferior de la grilla, sin extenderla | Acierto final 0.812, 0.750 y 0.615 en `smnist_mir`, semillas piloto 120 a 129 | Regla del borde preinscrita en `criterios_etapa5_sn.json` |
| 2026-12-21 | Sueño por necesidad: sin calibración propia en W4; usa el θ_on de los bancos | La red es una sola | Red única ([2.3](02-principios.md#23-reglas-de-evidencia)) |
| 2026-12-21 | Sueño por necesidad: control de realidad, con un margen de 0.15 sobre la brecha entre el error en lo generado y el error real | Brecha de desarrollo: 0.05 en el dividido y de 0.26 a 0.30 en W4 (3 semillas). Sin el control, las sondas de W4 disparaban falsas alarmas | Regla 7 (el silenciador de un receptor) |
| 2026-12-21 | Sueño por necesidad: la señal es la detección directa del olvido de lo ausente; la presión por cambio sináptico queda como medida descriptiva | El cambio sináptico relativo por muestra es 23 veces mayor en W4, que no olvida, que en el dividido, que olvida | Principio de necesidad ([2.5](02-principios.md#25-plan-de-investigación-por-etapas)) y relevamiento de [3.7](03-fundamentos-biologicos.md#37-sueño-y-reorganización) |
| 2026-12-21 | Sueño en W4: el hipocampo conjuntivo no entra en la novena prueba | El diagnóstico aisló la causa (conjunciones falsas), pero arreglarla es una pieza nueva | Regla 1 de 2.5: cada mecanismo, con su hipótesis y su prueba |
| 2026-12-21 | Pong: el temblor de la paleta se registra y no se corrige en la medición. Línea futura: un costo energético de moverse como regla del mundo y una inercia motora | Causa: la política del actor es estocástica (softmax con temperatura) y el sensor es un código de lugar de 8 franjas de 5 unidades. Además, el acto es todo o nada con paso fijo. Es un control todo o nada con un sensor cuantizado: dentro de la franja central no hay error que corregir y la paleta oscila. En la semilla 0 del default, los cambios de sentido bajan de 35 cada 100 pasos al inicio a 10 al final, y la fracción de pasos quieta sube de 0.42 a 0.65 | Una sola red: no se agregan piezas para Pong. La medición preinscrita no se toca ([5.4](#54-preinscripción-de-criterios)) |
| 2026-12-21 | Pong: revisión externa del piloto daf10a5, punto por punto | Dos puntos fueron lecturas erradas, verificadas contra los datos. La paleta del nivel 1 mide 14.4 en el registro y en el video. Que la red esté adaptada al nivel 0 recién en el paso 53 447 se debe a que el mundo empieza a evolucionar en el 50 000. Los demás puntos son válidos y quedaron incorporados en [6.19](06b-resultados-6.19-a-6.35.md#619-pong-banco-de-vida-real): la deuda de energía por condición, con el paso en que habría muerto con la regla de W4; el bloque que dispara cada subida, en el registro y en el rótulo de los videos; la probabilidad de subir por suerte; lo explícito sobre la velocidad por modo local, la entrada y el actor-crítico; y el control sin capa oculta en la lectura | Separar evidencia de interpretación; resultados negativos y desvíos registrados ([2.5](02-principios.md#25-plan-de-investigación-por-etapas)) |
| 2026-12-21 | Pong: el mundo evoluciona dentro de la misma vida y sin reiniciar el cerebro. El tramo de dificultad fija (pasos 0 a 50 000) queda intacto para la comparación externa. Desde ahí, la pelota se acelera y la paleta se achica cuando se domina el nivel | Mide la adaptación en línea a un mundo que cambia. Con dificultad fija, los primeros pasos de cada vida son idénticos con y sin evolución (test). En las semillas piloto, el seguidor reactivo llega al nivel 17 a 22 y el interceptor al 30: la escala separa el control reactivo del anticipativo | Necesidad: la vida se evalúa en un mundo; preinscripción antes de medir |
| 2026-12-21 | Pong: regla de subida, un bloque de 40 llegadas con 90 % de golpes, por bloques sin solapamiento | Con ventana deslizante, el seguidor subía por azar hasta el nivel 20 (semillas piloto). Por bloques, la probabilidad de subir con un bloque es 63 % con una tasa real de 0.90, 26 % con 0.85, 7.6 % con 0.80 y 1.6 % con 0.75 (binomial). Una tasa de 0.80 sube en promedio cada 13 bloques: el nivel alcanzado mide la capacidad, con un margen de suerte declarado | Calibración con semillas piloto ([5.5](#55-semillas-piloto-de-selección-y-de-medición)) |
| 2026-12-21 | Pong: sin muerte en la vida medida. La energía puede quedar en deuda, y la deuda pesa en el impulso | La sesión de DishBrain dura 20 minutos fijos y mide el aprendizaje en ese tiempo. Con la regla de muerte de W4, todas las vidas del default habrían muerto en una mediana de 441 pasos, antes de aprender. Perder la pelota cuesta energía, así que la necesidad está. El paso en que cada vida habría muerto se informa por condición | Necesidad ([2.5](02-principios.md#25-plan-de-investigación-por-etapas)): perder cuesta. Honestidad de la comparación: igual duración que DishBrain |
| 2026-12-21 | Pong: qué recibe cada sistema. Todos reciben la codificación de DishBrain (8 sitios de lugar de la altura relativa a la paleta, con la tasa como distancia horizontal), sin imagen, sin punto de llegada y sin velocidad. La red recibe además la energía; el RL, +1 y −1 | La red no recibe más información que el RL ni que DishBrain. Su objetivo de anticipación es su propia entrada siguiente. Por eso no hace falta una variante con información comparable | Honestidad de la comparación; una sola red: la interfaz es delgada y queda en el mundo |
| 2026-12-21 | Pong: el protocolo comparable es el de DishBrain ([Kagan et al. 2022](https://doi.org/10.1016/j.neuron.2022.09.001)) con el presupuesto de [Khajehnejad et al. 2024](https://arxiv.org/abs/2405.16946): mismo juego, 20 minutos con unos 70 peloteos, ventanas de 0 a 5 y 6 a 20 minutos, y largo medio, aces y peloteos largos | Son las únicas mediciones publicadas de aprendizaje de Pong en tiempo real que comparan neuronas biológicas y RL profundo con el mismo presupuesto. El azar se calibró con las semillas piloto contra su control in silico (0.80 contra 0.80 a 0.83 golpes por peloteo), así que las cifras absolutas se comparan sin normalizar | Comparación contra controles competitivos y cifras publicadas; preinscripción |
| 2026-12-21 | Origen de la regla 8 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas), que agrega la línea del sueño | En el sueño, la ganancia estaba en los bancos y el costo en el mundo. Con la regla vieja, una pieza que gana en un banco válido y cuesta en un mundo que no mide lo que aporta no podía entrar nunca al default | Regla 6 de 2.5 y su revisión |

### 5.9 Examen único

Toda corrección futura del cerebro se juzga con un solo comando, que corre la batería completa con un
presupuesto corto y fijo y la compara con el default vigente en las mismas semillas:

```
python experiments/examen.py correr '{"nombre": "mi_pieza", "cerebro": {"modos": 0.0, "eta": 0.1, "sueno": null}}'
python experiments/examen.py informe mi_pieza
```

- **Configuración.** Los argumentos de `CerebroTasas` que cambian respecto del default. El cerebro
  vacío es el default. Los bancos externos derivan su aprendiz de la salida, los modos, la capa rala y el
  sueño, con la tasa del default calibrada para cada banco. El sueño del default solo tiene equivalente ahí con la salida y los
  modos del default: para cambiar esos, se apaga con `"sueno": null`. Si la configuración cambia otra cosa, se pasa el
  aprendiz con la clave `externo`; si no se pasa, el banco queda «no aplica».
- **Mundos.**
  - Pong: la sesión comparable con DishBrain, la vida de 50 000 pasos y el mundo que evoluciona
    ([6.19](06b-resultados-6.19-a-6.35.md#619-pong-banco-de-vida-real)).
  - Breakout, MountainCar con el premio escaso y CartPole
    ([6.21](06b-resultados-6.19-a-6.35.md#621-batería-de-juegos-breakout-mountaincar-y-cartpole)).
  - W4, con la vida, la anticipación y el balance del libro de energía, los criterios de la regla 8.
  - El acierto en línea de los tres bancos externos de una pasada ([9.1](09-comparacion-externa.md#91-comparación-externa)).
- **Semillas y caché.** Semillas registradas, de la 7000 a la 7019, separadas de todas las ya usadas
  (`experiments/examen_criterios.json`). Son 5 por mundo, y 5, 2 y 2 en los bancos externos;
  `--semillas` amplía. Caché por mundo y semilla en `results/examen/<nombre>/`. El default se corre una
  sola vez. Un nombre no admite dos configuraciones distintas. Con la versión 0.3.0, la caché del default anterior pasó a
  `default_sin_sueno`, y las configuraciones examinadas antes se siguen comparando con ella (clave `contra`). La del
  default nuevo la corre el examen cuando la necesita. En los bancos, la 0.4.0 lleva la tasa única de su cerebro, 0.1 (`eta_default`), y la 0.3.0 la calibrada en cada uno (`eta_030`).
- **Regla.** La regla simétrica de [5.2](#52-regla-de-comparación), pareada por semilla: cada medida
  mejora, empata o empeora contra el default. Contra las referencias de RL ya medidas en cada banco,
  se compara sin parear.
- **Juicio.** «Empeora» si empeora algún mundo. «Inducida» si mejora uno solo: no entra. «General» si
  mejora dos o más y no empeora ninguno. «Sin efecto» si todo empata.
- **Salida.** Tablas JSON y markdown en `results/examen/<nombre>/informe.*`.
- **Costo.** Unos 75 minutos de CPU por configuración.

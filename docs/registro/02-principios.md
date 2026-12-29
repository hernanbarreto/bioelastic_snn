[Registro experimental](README.md) · Objetivo, principios y reglas

## 2. Objetivo, hipótesis y principios

### 2.1 Objetivo e hipótesis

**Objetivo** (metadato: plazo diciembre de 2027). La mejor red de aprendizaje online bioinspirada: una
mente sin cuerpo que vive en un mundo digital, movida por la necesidad de seguir existiendo, que se
regula, duerme, aprende sola y se mejora a sí misma. El orden de las capacidades es el del
[plan por etapas](#25-plan-de-investigación-por-etapas).

**Hipótesis.** Un aprendizaje local, online y sin maestro puede repartir el crédito en profundidad y
en el tiempo si se apoya en las piezas que el cerebro conserva entre especies: la piramidal de dos
compartimentos, la plasticidad decidida por ráfagas, los tipos de inhibición, el bucle con el
tálamo, un índice hipocampal y un lazo con el mundo. Ningún proyecto con arquitectura cerebral
logró todavía ese aprendizaje ni un razonamiento comparable al humano; la hipótesis puede fallar.

### 2.2 Filtro de diseño

Todo mecanismo debe cumplir las cinco condiciones a la vez. Si viola una, no entra aunque pase una
prueba.

1. Cada neurona usa solo información local: no hay error global.
2. Pagar por spike, real o esperado: casi siempre en silencio.
3. Sin etiquetas: aprende prediciendo y por las consecuencias de sus actos sobre sus propios recursos.
4. Lo que se diseña son reglas, impulsos y calendario, no la red adulta.
5. Aprende toda la vida sin borrar lo anterior, reorganizando.

### 2.3 Reglas de evidencia

- **Regla de evidencia.** Ningún mecanismo permanece sin evidencia medida; los resultados negativos
  se registran con su causa. Nada permanece en la arquitectura porque se decidió incorporarlo: lo
  que no tiene evidencia se borra. Un resultado negativo tiene el mismo valor informativo que uno
  positivo, y cada uno queda en el [registro](07-resultados-negativos.md#7-registro-de-resultados-negativos).
- **Regla del reservorio.** Todo mecanismo debe ganarle a un reservorio al azar del mismo tamaño.
- **Red única.** La red es una sola. Los mecanismos no se agregan como opciones apagadas: cada
  bloque de trabajo termina con el mecanismo encendido en la red por defecto o borrado, y las
  pruebas miden la red completa. Una pieza nueva reemplaza a una vieja solo cuando le gana en la
  prueba preinscrita de su etapa; en la línea de base, en la batería de estabilidad.
- **Regla de atribución de crédito**, derivada de lo medido en la línea de base. Antes de cambiar un
  peso, inferir qué causó el resultado —qué módulo, qué recuerdo, qué causa latente, error o
  novedad— y aplicar la plasticidad local en proporción a esa responsabilidad. Lo que funcionó la
  cumple: error local por área, crédito conjunto en la suma con imágenes, conjuntos de tareas,
  búsqueda contrafáctica que separa estrategia de conocimiento. Lo que falló la viola: crédito
  casilla por casilla, reconsolidación ante cualquier error, compuertas gobernadas por una
  confianza sin calibrar.

### 2.4 Regla de mente con interfaces digitales

La mente sigue los mismos principios que la de un cerebro, pero sus interfaces son digitales.

- Los sentidos y los órganos son la interfaz de un cerebro con el mundo **físico**:
  - oír y ver para entender el entorno y detectar peligros;
  - el gusto para saber qué se ingiere;
  - los órganos para procesar el alimento y el oxígeno;
  - el tacto para manipular con precisión.
- Esta red vive en un mundo **digital**:
  - **Sentidos:** sus canales de entrada, como imágenes, sonido, texto o números, cada uno con
    su codificador.
  - **«Gusto»:** saber si lo que recibe la nutre, es decir, si una fuente paga o engaña.
  - **«Órganos»:** la gestión de sus propios recursos, que son la energía de cómputo, la memoria y
    la reorganización.
  - **Manos:** sus salidas, es decir, qué responde, a qué atiende y qué pregunta.
- **No se copia el cuerpo humano.** Se conserva su función: variables vitales que la red no puede
  escribir, actos con consecuencias, y la evolución sobre reglas e impulsos.
- **Respaldo:** la misma corteza procesa la entrada que le llegue. En hurones con la vía visual
  desviada a la corteza auditiva, esta aprende a ver ([Sharma, Angelucci y Sur 2000](https://doi.org/10.1038/35009043)). En
  ciegos, la corteza visual procesa lenguaje ([Bedny et al. 2011](https://doi.org/10.1073/pnas.1014818108)).

### 2.5 Plan de investigación por etapas

**Principio rector.** No se implementa una capacidad nueva hasta que la anterior esté demostrada
experimentalmente, tenga una explicación causal y supere controles competitivos. El objetivo
científico no es construir una arquitectura parecida al cerebro, sino demostrar un principio:
que una red puede aprender, organizar conocimiento, transmitir crédito, adaptarse y conservar lo
aprendido mediante mecanismos locales, con estabilidad y un costo computacional medible. La
eficiencia energética, la estabilidad y el aprendizaje permanente son condiciones de aceptación
desde la primera etapa, no métricas finales.

**Principio de prioridad** (metadato: 2026-12-20). La red correcta es la que mejor aprende,
después la que más rápido aprende y después la que menos energía consume. Ningún sustrato se
prefiere por identidad: los spikes valen si ganan con este orden.

- Mejor aprendizaje: acierto final y fracción de semillas que llegan al criterio.
- Aprendizaje más rápido: presentaciones hasta el criterio.
- Menor energía: spikes por inferencia, reales en spikes y esperados en tasas, contados con el
  mismo criterio.

Cada nivel decide solo si el anterior queda empatado dentro del IC 95 %. En el mundo digital, el
precio por spike se fija para que la energía no domine la evaluación del aprendizaje.

**Principio de necesidad** (metadato: 2026-12-19). El aprendizaje está gobernado por la necesidad:
nadie aprende porque sí. La plasticidad se habilita cuando una necesidad interna lo pide, cuesta
energía que el mundo cobra, y las etapas 4 y 7 se evalúan por la vida en el mundo digital
([3.5](03-fundamentos-biologicos.md#35-motivaciones-evolución-y-desafíos)).

**Orden de dependencias.** Una etapa no empieza hasta que se cumple el criterio de salida de la
anterior. El estado de cada etapa está en [Estado del plan](01-resumen-y-plan.md#estado-del-plan).

| Etapa | Objetivo | Criterio de salida |
|---|---|---|
| 0. Referencia reproducible | Congelar el estado y etiquetarlo; separar línea de base, prototipos y arquitectura objetivo; documentar datos, preprocesamiento, semillas, hiperparámetros, hardware, métricas y tiempos | Los resultados principales se reproducen desde cero y se comparan contra una referencia inmutable |
| 1. Neurona | Validar la dinámica basal y apical, spikes y ráfagas, plasticidad basal, modulación SST y PV y señal apical de enseñanza; estabilidad, sensibilidad a hiperparámetros y ablaciones | Aprendizaje estable y reproducible, no solo dinámica plausible |
| 2. Una capa | Representaciones útiles sin supervisión global, contra un reservorio aleatorio y contra Hebb convencional, en XOR, MNIST, Fashion-MNIST y CIFAR-10 en grises | Superar al reservorio del mismo tamaño en todas las semillas, con 10 semillas e intervalos de confianza en los resultados importantes |
| 3. Crédito entre capas (supervisado) | Transmisión del crédito por capa, conservación de información, estabilidad dimensional y escalabilidad, con bp, fa, reservorio y la regla con y sin componente predictivo como controles | Tres capas superan al reservorio de tres capas y la señal de aprendizaje sigue informativa hasta la capa inferior |
| 4. Anticipar por necesidad | Cada capa de piramidales de dos compartimentos aprende sola a anticipar su entrada siguiente, sin etiquetas: el apical recibe la anticipación y la ráfaga marca el error. La consolidación la gobierna un tercer factor que fabrican las señales internas: déficit de las variables vitales, amenaza y sorpresa que afecta la supervivencia. Cada spike y cada cambio sináptico se cobran. Se evalúa solo por la vida en el mundo digital | En el mundo de la prueba, con la regla simétrica y las semillas de medición: (1) vida media mayor que la de la misma red sin plasticidad y que la del reservorio del mismo tamaño con la misma compuerta, que exige que las capas ocultas plásticas paguen; (2) balance de energía por paso no menor que el de esos controles; (3) energía gastada en aprender por paso menor que la del mismo aprendizaje sin compuerta, sin vida menor; (4) actividad estable durante toda la vida |
| 5. Memoria y aprendizaje continuo | Memoria asociativa y episódica, consolidación, recuperación contextual, aprendizaje incremental, protección contra la interferencia, en secuencias de tareas | Aprender tareas nuevas sin destruir de forma significativa las anteriores |
| 6. Regulación y acción | Tálamo, ganglios basales, cerebelo y neuromoduladores, cada uno con una función y una hipótesis propias | Cada componente mejora de forma cuantificable su función y el sistema integrado |
| 7. Vida autónoma | Una mente sin cuerpo que vive en el mundo digital movida por la necesidad de seguir existiendo: se regula, duerme, aprende sola y se mejora a sí misma; percepción, predicción de consecuencias, exploración y acción con el cerebro de la etapa 4, sin tablas ni memorias hechas a mano para la tarea | Con cambio de las reglas del mundo y sin crianza después del destete: (1) vida media no menor que la del aprendiz mínimo con la tabla del modelo del mundo, la referencia vigente; (2) balance de energía ≥ 0 por paso desde el destete; (3) energía de aprender que baja cuando el mundo no cambia y sube cuando cambia |
| 8. Evolución de la arquitectura | Primero parámetros y reglas locales; después conectividad, columnas, recursos, plasticidad, topología y estrategias, con selección multiobjetivo | Arquitecturas que superen sistemáticamente diseños de referencia, no solo en una tarea |

**Excepción a la secuencia.** La evolución de reglas de plasticidad, no de arquitectura, es un
método para resolver la etapa 3: el genoma codifica reglas y no conexiones
([Zador 2019](https://www.nature.com/articles/s41467-019-11786-6)), y la búsqueda evolutiva redescubre reglas biológicas
([Jordan et al. 2021](https://elifesciences.org/articles/66273)). Si las reglas diseñadas a mano no cumplen la etapa 3, se
habilita esa búsqueda dentro de la misma etapa. Se usó en la etapa 3: la regla elegida en un
sustituto de tasas no se trasladó a spikes ([6.1.5](06a-resultados-6.1-a-6.18.md#615-etapa-3-crédito-entre-capas)).

**Reglas científicas para todo el proyecto.**

1. **Hipótesis antes que implementación.** Cada mecanismo responde a una limitación concreta y
   tiene una predicción que puede resultar falsa.
2. **Controles antes que conclusiones.** Siempre contra reservorios, ablaciones y controles de
   capacidad equivalente.
3. **Separar evidencia de interpretación.** Una mejora de precisión no demuestra que el mecanismo
   funcione como su equivalente biológico.
4. **No esconder resultados negativos.** Un mecanismo que falla se documenta, se explica y queda en
   el [registro](07-resultados-negativos.md#7-registro-de-resultados-negativos).
5. **No aumentar complejidad para ocultar una limitación.** Si una capa no aprende, agregar
   hipocampo, neuromoduladores o cerebelo no resuelve el problema.
6. **Validez del mundo antes de borrar** (metadato: 2026-12-20). Antes de borrar una pieza que gana
   en una prueba válida, por ejemplo en los bancos externos, y falla en el mundo, se verifica que el
   mundo mida la capacidad que la pieza aporta, con un control de validez del mundo. Si el mundo no
   la mide, la pieza no se borra: queda en el código como candidata, fuera del default y con tests,
   hasta que exista un mundo que la mida. Es una excepción a la regla de red única
   ([2.3](#23-reglas-de-evidencia)).
7. **Cambiar de enfoque antes que empujar contra la pared** (metadato: 2026-12-21). Cuando un
   problema resiste dentro de su formulación, se busca la representación en la que se vuelve
   simple, como hacen Laplace, Fourier o los números complejos con problemas intratables en su
   dominio original. Las herramientas acumuladas de la matemática, de la electrónica digital y
   analógica, del procesamiento de señales y del control son analogías a explorar antes de diseñar
   desde cero. La literatura se lee en los dos sentidos: lo que funcionó y, con el mismo peso, dónde
   chocaron otros, para no repetir el mismo intento. Los avances medidos que salieron de un cambio
   de dominio, como la salida en log-odds ([6.12](06a-resultados-6.1-a-6.18.md#612-error-de-salida-en-el-dominio-log-odds-prueba-formal))
   y la proyección ortogonal ([6.8](06a-resultados-6.1-a-6.18.md#68-proyección-ortogonal-hebbiana-etapa-5-segunda-prueba)), se
   registran como tales en [8.5](08-trabajo-en-curso.md#85-líneas-exploratorias-cambios-de-dominio).
8. **Una mejora entra si gana donde se puede medir y no daña donde no se puede** (metadato:
   2026-12-22). Una pieza pasa al default si gana en una prueba válida, sean los bancos externos, un
   juego u otro mundo, y no empeora la vida ni la anticipación en el mundo de evaluación W4, por no
   inferioridad con un margen fijado antes de medir. El mundo ya no tiene que demostrar una ganancia
   que no puede medir: solo tiene que demostrar que la pieza no daña. Origen: el sueño con repaso
   ([6.13](06a-resultados-6.1-a-6.18.md#613-sueño-con-repaso-generativo-etapa-5-sexta-prueba), [6.18](06a-resultados-6.1-a-6.18.md#618-sueño-con-salida-en-log-odds-y-sueño-en-w4-etapa-5-octava-prueba))
   ganaba en los bancos y solo costaba en W4, porque en W4 el default no olvida; con la regla
   anterior no podía entrar nunca. Desde el examen único ([5.9](05-metodos.md#59-examen-único)),
   una pieza que mejora un solo mundo se considera inducida y no entra: tiene que mejorar dos o más
   sin empeorar ninguno.

   **Qué cuenta como un mundo** (metadato: 2026-12-25). Los tres bancos externos (`smnist_mir`,
   `pmnist_agem` y `pmnist_hlop`) cuentan juntos como un solo mundo: miden la misma capacidad, el
   olvido, y sobre los mismos dígitos. Una pieza que gana solo en los bancos es inducida. Vale para
   toda prueba, también si su preinscripción contaba los bancos por separado.

   **Causa de la pérdida de vida** (metadato: 2026-12-22). Cuando una pieza acorta la vida en W4, se
   separa la causa con el libro de energía ([6.15](06a-resultados-6.1-a-6.18.md#615-auditoría-del-balance-de-energía)) y con la
   anticipación, en línea con el orden de prioridad: primero aprender mejor, después más rápido y
   después gastar menos energía.
   - **Vive menos porque aprende peor:** baja la anticipación o el acierto en algún mundo. La pieza
     no entra.
   - **Aprende mejor y vive menos solo por el costo de energía:** el libro atribuye las muertes a la
     energía, y la anticipación y el acierto no empeoran en ningún mundo. La pieza no se descarta:
     queda como candidata con deuda de energía, y la tarea siguiente es bajar ese costo.

   Los dos rechazos previos por vida se sostienen con esta lectura. El sueño por necesidad, novena prueba de la etapa 5
   ([6.23](06b-resultados-6.19-a-6.35.md#623-sueño-por-necesidad-etapa-5-novena-prueba)),
   vive menos porque aprende conjunciones falsas: la anticipación baja 0.065. La capa rala
   ([6.20](06b-resultados-6.19-a-6.35.md#620-capa-rala-fija-en-el-cerebro-prueba-formal)) muere por energía en W4, pero aprende
   entre 11 y 15 puntos peor en los bancos.

9. **Los umbrales ordenan el trabajo, no descartan piezas** (metadato: 2026-12-26). Corrige cómo se
   aplicó la regla 8 y reemplaza su exigencia de mejorar dos mundos o más, y la de no empeorar ninguna
   medida.
   - **Por qué.** Varias piezas quedaron fuera por un corte y no por un daño demostrado. Con 10 vidas y un
     mínimo de 5, una pieza que cumple la mitad de las veces se rechaza el 38 % de las veces. Con 20 vidas y el corte de
     medio desvío en seis medidas, una pieza inocua se rechaza cerca del 30 % (cálculo con medidas
     independientes). El caso que lo mostró: el silencio de la vida cumplió 4 de 10 en MountainCar, con un mínimo de
     5, y en 139 vidas piloto pareadas de Pong no muestra daño.
   - **Las piloto eligen el ajuste y nada más.** No rechazan una pieza, salvo por un daño grande y claro.
   - **Tres resultados, no dos.** Entra; daña; o faltan vidas. Con duda se corren más vidas, con el
     máximo y la corrección por mirar varias veces fijados antes. La duda no descarta.
   - **Qué es dañar.** Una pérdida demostrada, con el IC entero del lado malo, y que importa: 10 % o más del
     valor del default, el margen que ya usa W4, el mismo en todos los mundos. Una pérdida menor se informa y no veta.
     El 10 % se lee en la media y el IC solo dice de qué lado está.
   - **Cerca del techo manda el error** (metadato: 2026-12-27; rige para lo que se mida desde ahora). En una proporción, perder 10 % desde 0.96 multiplica
     los errores por 3.4. También es daño que la parte que falla, 1 − acierto, crezca la mitad o más, con el IC entero del lado
     malo. Los dos cortes coinciden en un acierto de 0.83; por encima el del error es el más exigente. El valor es una convención, fijada
     antes de usarla.
   - **Las pérdidas chicas no se acumulan sin que se vea.** Cada versión nueva se compara con la vigente y también, en cada mundo, con
     la mejor versión anterior. Lo que cada una perdió sin llegar a daño se suma en una tabla; si la suma llega al margen, es daño.
   - **Qué es ganar.** Una ganancia demostrada en un mundo alcanza, si no daña los otros. Los bancos
     externos cuentan como un mundo, y ganar ahí vale.
   - **Las piezas que ayudan se prueban juntas.** Se arma una versión con todas ellas y se compara entera con el default
     vigente, con semillas nuevas. Si gana, es el default nuevo.
   - **Lo que no cambia.** El criterio se escribe antes de medir, se mide con semillas nuevas, y los datos que
     sugirieron una pieza no la confirman.

10. **La suficiencia es el estado de reposo** (metadato: 2026-12-26). La red aprende cuando lo que sabe no
    alcanza para el desafío que enfrenta. Cuando alcanza, deja de cambiar lo que ya sabe y lo conserva.
    - **Qué es el riesgo vital.** Que lo que sabe deje de alcanzar para el objetivo, por un desafío nuevo o por un
      cambio del entorno. Ese riesgo abre el aprendizaje; la energía baja, por sí sola, no. Logrado el objetivo, y
      sin cambios, no hay riesgo. Para que valga, el mundo tiene que permitir vivir de un desafío dominado.
    - **Suficiente es el máximo alcanzable, no lo justo para vivir** (metadato: 2026-12-27). Mientras pueda mejorar, la red
      sigue mejorando. Descansa cuando ya no falla, o cuando practicar dejó de mejorarla. Mejora sobre una copia y la adopta
      solo si demuestra ser mejor, para no arruinar lo que ya sabe. Origen: en la prueba de quietud, la forma que descansaba al
      alcanzarle para vivir acertó 0.978 en CartPole contra 0.991 del default, que seguía aprendiendo; en Pong pasó lo contrario,
      0.992 contra 0.970.
    - **Reposo atento.** Con el desafío dominado sigue percibiendo y anticipando. El aprendizaje se reabre si
      cambia el desafío, o si el desafío es el mismo y cambió el entorno.
    - **Convivencia.** Aprender algo nuevo no pisa lo anterior. Si cambia una parte de lo conocido, se
      reaprende esa parte.
    - **Sin hambre de aprender.** Si nada cambia y el objetivo está logrado, lo que sabe es suficiente para
      vivir. La energía se repone actuando con lo que sabe: una red que necesita aprender siempre para
      sobrevivir no es viable.
    - **Explorar premia; no explorar no mata.** Hay dos motivos para explorar. Por necesidad: lo que sabe no alcanza
      y no mejora. Por gusto: con reserva de sobra y sin riesgo, da un premio chico que se agota con lo
      conocido. No hacerlo no cuesta energía ni abre el aprendizaje de lo dominado, y se corta apenas baja la reserva o
      aparece un riesgo. Estado: hipótesis, sin construir; va después de la suficiencia.
    - **El entorno decide cuánto hay que explorar.** Sola y sin amenaza, una red quieta no pierde nada. Con otras que
      compiten por los mismos recursos, la que explora los acapara y la quieta pierde capacidad de vivir: ahí
      explorar es necesidad. No pide una regla aparte: es el mismo riesgo vital, lo que sabe deja de alcanzar porque cambió el
      entorno. Lo que sí pide es notarlo a tiempo, por la caída de lo que obtiene y antes de quedarse sin reserva.
    - **Cómo se mide.** Una vida larga sin cambios después de dominar un desafío: el cambio de los pesos y la
      energía de aprender tienden a cero, y el rendimiento se sostiene. Estado: sin medir; ninguna versión
      actual lo cumple por diseño.

11. **Cada función tiene que ser necesaria** (metadato: 2026-12-27). Una función está en la red solo si al sacarla la red
    empeora o pierde una capacidad.
    - **La prueba es sacarla,** no recordar que ganó al entrar: las piezas que llegaron después pueden haberla vuelto
      innecesaria. Se repite cada vez que cambia el default.
    - **En qué se mira.** En todos los dominios y también en capacidades: no olvidar, reposar, explorar, aprender rápido, gastar
      menos. Alcanza con que haga falta en uno.
    - **Que no se note no es que sobre.** Se saca cuando está demostrado que sin ella no se pierde nada que importe, con el
      margen de la regla 9. Con duda, más vidas.
    - **Piezas que se cubren entre sí.** Si sacar una no cambia nada, se prueba también sacar las dos.
    - **Lo que sobra se borra del default** y queda en el historial con su medición.

12. **Cada pieza se juzga también por lo que deja aprovechar** (metadato: 2026-12-27). Conservar lo aprendido no alcanza si queda aislado. Las piezas
    de memoria y de capas se miden, además, por si lo aprendido ayuda en un problema distinto (punto 5 del principio rector).

13. **Decide el balance contra la red vigente, en la vida entera** (metadato: 2026-12-27). Corrige cómo se usan los cortes que fija el propio proyecto.
    - **La pregunta es una:** con la pieza, ¿la red es mejor que la vigente? Se responde sobre la vida completa: cuánto tarda en dominar todo, cuánto acierta,
      cuánto conserva y cuánto gasta, en ese orden de prioridad.
    - **Un corte escrito de antemano no deja afuera a una pieza.** Sirve para saber cuántas vidas hacen falta y para refutar una explicación. Que una pieza no funcione
      como se predijo cambia lo que se sabe de ella, no lo que aporta.
    - **La comparación es con la vigente.** Ser peor que otra candidata, o fallar donde la vigente también falla, no es un daño.
    - **Una pérdida chica se informa y se pesa.** También la del corte por tasa de error de la regla 9: avisa, no veta. Queda afuera lo que empeora el balance, o lo que
      hace perder una capacidad.
    - **El caso que lo mostró:** notar el cambio al ver se dio por refutado porque en el espejo cambia de rama en más del 20 % de las vidas, un límite elegido a mano. Contra la
      vigente, en el espejo no pierde: vuelve a dominar en 24 631 pasos contra 25 618, IC [−3 165, 5 138].

14. **Se avanza por escalones** (metadato: 2026-12-28). Un paquete de piezas no se acepta ni se rechaza entero.
    - **Si mejora en algo y daña en otra cosa, se separa.** Entra primero la parte que mejora sin daño demostrado, con su propia medición. Lo que daña se corrige aparte y vuelve a
      medirse sobre la red que haya quedado.
    - **Cada escalón deja una red completa y mejor que la anterior**, con sus ganancias y sus pérdidas escritas.
    - **La supervivencia (W4) se mira primero.** Una red que muere más de forma demostrada no pasa a ser la vigente; se busca qué parte lo causa.
    - **El caso que lo mostró:** cuatro piezas juntas ganaban en casi todos los mundos y perdían en W4, 49 muertes de 200 contra 6. Sin una de ellas y con el azar atado a la
      necesidad, 21 de 600 contra 6.

15. **Primero resolver; después, querer la forma más eficiente** (metadato: 2026-12-29). Las dos cosas van en ese orden, y la segunda no reemplaza a la primera.
    - **No resolver no es una opción.** Una red que ahorra y no llega es peor que una que llega gastando de más. La eficiencia se mide solo donde se resuelve.
    - **Entre dos formas que resuelven, es mejor la que usa menos tiempo y menos recursos,** y la red tiene que quererla: no alcanza con quedarse en una porque también llega.
    - **La oportunidad se avisa.** Si aparece una forma mejor, la red recibe una señal como cualquier otra entrada, sin que nada le diga qué significa. No se le pide que vaya a
      revisar por las dudas; se le pide que, al recibirla, elija la mejor.
    - **Recordar y querer se miden por separado.** Volver a un camino corto que ya se usó puede ser memoria. Tomar uno que nunca se usó, cuando el largo ya sirve, es preferencia.
    - **Cómo se mide:** cuánto resuelve, en todas las fases; en qué intento toma la forma corta después de la señal; qué parte de los intentos va por ella; y pasos y energía por
      llegada contra el mínimo posible. El primer mundo hecho para esto es el camino ([8.1](08-trabajo-en-curso.md#81-trabajo-en-curso)).

**Reorientación: necesidad, plasticidad y supervivencia** (metadato: 2026-12-19). La etapa 3
enseñó cada capa con la etiqueta de la respuesta correcta transportada por reglas locales, el
problema clásico del campo. El avance fue chico: la sonda de la capa 3 pasó de 27.49 % (H3d) a
28.85 % (H-a) en CIFAR gris local, tres capas siguen debajo de una, y fallaron cuatro hipótesis
causales: el ruido hacia adelante, la inhibición lateral, el oráculo sin ruido y la regla
evolucionada en el sustituto de tasas. Los datos propios sugieren que el límite está en la fuente
de la enseñanza: con 10 clases como único maestro, las capas colapsan a pocas dimensiones, y una
enseñanza sin ruido de muestreo no mejora nada. Desde entonces el plan se ordena alrededor del lazo
necesidad → plasticidad → supervivencia:

- la etapa 3 queda cerrada en su forma supervisada; su pregunta, si la profundidad paga, pasa a la
  etapa 4 sin etiquetas;
- la etapa 4 es anticipar por necesidad: el objetivo de cada capa es su propia entrada siguiente y
  el tercer factor es la necesidad;
- la etapa 7 es la vida autónoma, y su criterio se fija contra la referencia que ya vive en el
  mundo;
- las etapas 4 y 7 se evalúan con tres medidas en el mundo: vida media, balance de energía por paso
  y energía gastada en aprender por paso.

La etapa 4 se mide en el mundo digital con controles del mismo tamaño y el mismo costo por spike:
la misma red sin plasticidad, el reservorio con la misma compuerta y el mismo aprendizaje sin
compuerta. Las pruebas, de necesidad 1 a necesidad 3, están en [6.2](06a-resultados-6.1-a-6.18.md#62-mundo-digital-y-etapa-4).

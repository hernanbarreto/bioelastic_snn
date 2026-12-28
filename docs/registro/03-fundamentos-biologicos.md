[Registro experimental](README.md) · Fundamentos biológicos

## 3. Fundamentos biológicos

Síntesis de nueve revisiones con fuentes primarias. Las conclusiones de diseño que salen de cada
punto están en la [arquitectura objetivo](04-arquitectura.md#42-arquitectura-objetivo).

### 3.1 Corteza y tálamo

- La pieza central es la piramidal de **dos compartimentos**:
  - la zona basal recibe lo que viene de abajo y la apical recibe contexto y feedback;
  - cuando coinciden, la neurona dispara una **ráfaga** ([Larkum 2013](https://www.projekte.hu-berlin.de/en/larkum/research/larkum_tins_2013)).
- La ráfaga decide la plasticidad: ráfaga con traza presináptica da LTP y spike aislado da LTD
  ([Payeur et al. 2021](https://www.biorxiv.org/content/10.1101/2020.03.30.015511.full.pdf)). La misma neurona lleva la información y la señal de
  enseñanza, sin error global.
- En 2026 se midió que el apical de L5 recibe una señal de error propia de cada neurona
  ([Francioni et al., Nature 2026](https://mcgovern.mit.edu/2026/02/25/neurons-learn)).
- Tres inhibiciones por compartimento:
  - PV estabiliza;
  - SST decide cuándo se puede aprender;
  - VIP desinhibe según la tarea.
- La memoria de corto plazo necesita el bucle con el tálamo ([Guo et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/6431254)).
- La STDP de pares no induce cambios con calcio fisiológico ([Inglebert et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7777146)).
- Las seis láminas literales, las oscilaciones como mecanismo central y la biofísica de canales
  parecen secundarias. El circuito y las reglas se conservan entre especies.

### 3.2 Memoria, razonamiento y aprender a aprender

- El hipocampo guarda un **índice**, no el contenido. Aprende en un ensayo con BTSP
  ([Bittner et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC7289271)) y enseña a la corteza repasando: si se bloquea el repaso, el
  recuerdo se pierde ([Girardeau et al. 2009](https://pubmed.ncbi.nlm.nih.gov/19749750/)).
- El cerebro separa **estructura de contenido** ([Whittington et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7707106)).
- No hay módulo simbólico: una persona con afasia grave sigue razonando
  ([Fedorenko et al. 2024](https://doi.org/10.1038/s41586-024-07522-w)).
- El cerebelo tiene 69 de los 86 mil millones de neuronas y predice lo que viene, también en
  cognición ([Buckner 2013](https://nmr.mgh.harvard.edu/publications/journal_articles/3592)).
- Un niño aprende con unas mil veces menos datos que un modelo de lenguaje
  ([Frank 2023](https://doi.org/10.1016/j.tics.2023.08.007)).

### 3.3 Otros intentos de cerebro artificial

- Copiar la estructura no dio función: Blue Brain, Human Brain Project, la corteza de ratón en
  Fugaku.
- Donde hubo capacidad, vino de diseño a mano por tarea (Spaun), de entrenamiento clásico por
  fuera (V1 del Allen con BPTT) o de un módulo repetido en un dominio chico (Monty).
- Hebb solo tiene techo bajo ([SoftHebb](https://arxiv.org/abs/2209.11883): 27 % en ImageNet). Con una señal local de predicción
  o de error, avanza ([Halvagal y Zenke 2023](https://doi.org/10.1038/s41593-023-01460-y), [e-prop](https://pmc.ncbi.nlm.nih.gov/articles/PMC7367848)).
- **La pared común:** nadie logró un aprendizaje local, online y sin maestro que reparta el crédito
  en profundidad y en el tiempo. Ningún proyecto con arquitectura cerebral llegó a razonar como una
  persona.

### 3.4 Cómo construye la naturaleza

La naturaleza no diseña el circuito adulto; especifica cuatro cosas, y la estructura es su punto
fijo.

- **Un costo.** El presupuesto de energía obliga a la escasez: menos del 1 % de neuronas activas a
  la vez ([Lennie 2003](https://www2.bcs.rochester.edu/sites/plennie/pdfs/Lennie03a.pdf)). Minimizando error más costo por spike emergen el balance
  E/I, la escasez y las unidades de error ([Denève y Machens 2016](https://doi.org/10.1038/nn.4243)).
- **Reglas, no conexiones.** El genoma no alcanza para las sinapsis: codifica reglas de crecimiento
  y de aprendizaje ([Zador 2019](https://www.nature.com/articles/s41467-019-11786-6)).
- **Un calendario.** Actividad espontánea antes de la experiencia, conectar de más, poda con tasa
  decreciente y cierre de períodos críticos por la inhibición ([Petanjek 2011](https://doi.org/10.1073/pnas.1105108108),
  [Hensch 2005](https://doi.org/10.1038/nrn1787)).
- **Un lazo con el mundo.** Aprender prediciendo las consecuencias de las propias acciones, con
  copia eferente ([Held y Hein 1963](https://doi.org/10.1037/h0040546), [Keller 2012](https://doi.org/10.1016/j.neuron.2012.03.040)).

### 3.5 Motivaciones, evolución y desafíos

- El cerebro no recibe la recompensa: **la fabrica** a partir de un cuerpo que no puede escribir.
  - La recompensa es acercarse al equilibrio interno, con techo en lo que falta
    ([Keramati y Gutkin 2014](https://elifesciences.org/articles/04811)). Así la saciedad evita que se engañe a sí mismo.
  - El cuerpo confirma tarde si lo comido sirvió ([Grove et al. 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9365689)).
- **Miedo.** Hay defensa innata ante lo que se acerca ([Yilmaz y Meister 2013](https://pmc.ncbi.nlm.nih.gov/articles/PMC3809337)) y aprendizaje en
  un ensayo. La extinción tapa el recuerdo, no lo borra ([Milad y Quirk 2012](https://pmc.ncbi.nlm.nih.gov/articles/PMC4942586)).
- **Instinto.** El genoma fija qué se puede asociar con qué ([Garcia y Koelling 1966](https://link.springer.com/article/10.3758/BF03342209)).
- **Curiosidad.** Atrae el progreso al aprender, no la sorpresa ([Gottlieb y Oudeyer 2018](https://dx.doi.org/10.1038/s41583-018-0078-0)).
- **Emoción.** Decide qué se consolida ([McGaugh 2004](https://pubmed.ncbi.nlm.nih.gov/15217324/)).
- **Existir y reproducirse.** Es el objetivo único de la evolución, pero el individuo no lo siente:
  ejecuta aproximaciones como hambre, dolor, miedo, apego y curiosidad, que la selección calibró
  ([Singh, Lewis y Barto 2009](https://escholarship.org/content/qt2v29r0b6/qt2v29r0b6.pdf)). De ahí salen **dos lazos anidados**:
  - afuera, la selección hereda reglas e impulsos, nunca conexiones;
  - adentro, cada vida aprende guiada por esos impulsos.
- **Sin desafíos no hay desarrollo.** La capacidad de aprender evoluciona solo con cambio
  intermedio del mundo: con estabilidad gana el instinto, con caos no hay nada que aprender
  ([Dunlap y Stephens 2009, Proc R Soc B](https://doi.org/10.1098/rspb.2009.0602)). Los desafíos tienen que crecer con la población
  ([POET, Wang et al. 2019](https://arxiv.org/abs/1901.01753)).

**La plasticidad gobernada por la necesidad.** Ningún organismo aprende sin motivo: el aprendizaje
se mantuvo en la evolución porque sin él el organismo muere antes o se reproduce menos, y su costo
se paga con la misma energía que lo mantiene vivo. La evidencia sostiene cinco afirmaciones de
diseño.

1. **Tres factores.** La coincidencia de actividad pre y postsináptica deja una marca transitoria en
   la sinapsis, la traza de elegibilidad; el cambio duradero ocurre solo si un tercer factor
   llega mientras la marca existe ([Frémaux y Gerstner 2016](https://doi.org/10.3389/fncir.2015.00085);
   [Gerstner et al. 2018](https://doi.org/10.3389/fncir.2018.00053)). En la corteza, la marca
   de LTP la convierte en cambio la noradrenalina y la de LTD la serotonina, dentro de una ventana de
   segundos ([He et al. 2015](https://doi.org/10.1016/j.neuron.2015.09.037)). En CA1, una meseta
   dendrítica potencia en un solo ensayo entradas que llegaron segundos antes o después
   ([Bittner et al. 2017](https://doi.org/10.1126/science.aan3846)).
2. **El neuromodulador habilita la plasticidad cortical.** Los mismos tonos reorganizan el mapa de la
   corteza auditiva solo si se aparean con la activación del núcleo basal, la fuente de acetilcolina
   ([Kilgard y Merzenich 1998](https://doi.org/10.1126/science.279.5357.1714)). La acetilcolina
   actúa sobre el compartimento que produce las ráfagas: modula la electrogénesis de calcio del
   dendrito apical de L5 ([Williams y Fletcher 2019](https://doi.org/10.1016/j.neuron.2018.11.035)).
   En la propuesta de [Yu y Dayan 2005](https://doi.org/10.1016/j.neuron.2005.04.026), la
   acetilcolina señala la incertidumbre esperada y la noradrenalina la inesperada, que ocurre
   cuando el mundo cambia.
3. **La necesidad decide qué se procesa.** En la corteza insular, las respuestas a una señal que
   predice comida existen con hambre y desaparecen con saciedad; activar las neuronas AgRP del
   hipotálamo las restituye a través del tálamo paraventricular y la amígdala basolateral
   ([Livneh et al. 2017](https://doi.org/10.1038/nature22375)).
4. **Aprender cuesta, y el cerebro lo regula según la energía.** En *Drosophila*, formar memoria de
   largo plazo, que requiere síntesis de proteínas, acorta la supervivencia ante la falta de comida
   y agua: 17 h contra 21 h con la memoria resistente a la anestesia, que no la requiere
   ([Mery y Kawecki 2005](https://doi.org/10.1126/science.1111331)). Con hambre, el cerebro de la
   mosca desactiva la memoria aversiva de largo plazo; forzarla acorta la supervivencia, y el mismo
   estado es el que permite la memoria apetitiva de largo plazo
   ([Plaçais y Preat 2013](https://doi.org/10.1126/science.1226018)). Un ayuno leve facilita la
   memoria de largo plazo después de un solo ensayo, por una vía propia (CRTC)
   ([Hirano et al. 2013](https://doi.org/10.1126/science.1227170)). La necesidad abre la
   plasticidad que sirve para cubrirla y cierra la que no paga en la escasez. La señalización es la
   mayor parte del gasto del cerebro, lo que favorece códigos eficientes
   ([Attwell y Laughlin 2001](https://doi.org/10.1097/00004647-200110000-00001)).
5. **Regular es anticipar.** La alostasis propone que la regulación eficiente anticipa las
   necesidades y se prepara para cubrirlas antes de que aparezcan
   ([Sterling 2012](https://doi.org/10.1016/j.physbeh.2011.06.004)). La corteza visceromotora
   emite predicciones del estado del cuerpo y la ínsula granular devuelve el error
   ([Barrett y Simmons 2015](https://doi.org/10.1038/nrn3950)). En la corteza sensorial, la
   coincidencia del apical, que lleva contexto y predicción, con la entrada basal produce la ráfaga
   ([Larkum 2013](https://doi.org/10.1016/j.tins.2012.11.006)), y la predicción con sus errores
   positivos y negativos aparece como cómputo canónico de la corteza
   ([Keller y Mrsic-Flogel 2018](https://doi.org/10.1016/j.neuron.2018.10.003)).

**Consecuencia de diseño.** La elegibilidad la da el error de predicción local de cada neurona de dos
compartimentos: la ráfaga frente a su probabilidad de referencia. El tercer factor lo fabrican las
señales internas a partir de las variables vitales: el déficit, la amenaza y la sorpresa que
afecta la supervivencia. Cada spike y cada cambio sináptico se cobran. La única evaluación es la
vida en el [mundo digital](06a-resultados-6.1-a-6.18.md#62-mundo-digital-y-etapa-4). Sobre la forma de la compuerta, necesidad
3 midió que ni el déficit presente ni el anticipado bastan: la compuerta que entra suma al déficit
anticipado la necesidad de información, el error de anticipación reciente
([6.2.6](06a-resultados-6.1-a-6.18.md#626-necesidad-3-confirmación-del-cerebro-y-compuerta-por-defecto)). Con 272 semillas,
esa compuerta anticipa peor que aprender siempre, porque frena el aprendizaje temprano
([6.2.7](06a-resultados-6.1-a-6.18.md#627-necesidad-4-prueba-de-salida-de-la-etapa-4)). Con un período crítico igual a la
crianza, en el que la plasticidad queda abierta del todo, la necesidad de energía o de información
gobierna después sin costo de anticipación
([6.2.9](06a-resultados-6.1-a-6.18.md#629-necesidad-6-período-crítico-y-salida-de-la-etapa-4)). Queda abierto si se cierra
cuando el déficit es grave, como en *Drosophila*.

### 3.6 Consciente, preconsciente, subconsciente e inconsciente

Medible es el acceso, no la experiencia subjetiva.

- **Consciente:** la ignición todo o nada que difunde el contenido a toda la corteza
  ([Del Cul et al. 2007](https://doi.org/10.1371/journal.pbio.0050260)).
- **Preconsciente:** contenido local fuerte que espera atención y puede rescatarse hasta unos
  400 ms después ([Sergent et al. 2013](https://doi.org/10.1016/j.cub.2012.12.006)).
- **Subconsciente:** influye sin reporte, como la visión ciega o la memoria procedimental.
- **Inconsciente:** nunca accesible, como el hábito, el aprendizaje estadístico y las reglas mismas.
- **Puente con la neurona de dos compartimentos:** tres anestésicos distintos desacoplan el apical
  del soma en L5 ([Suzuki y Larkum 2020](https://doi.org/10.1016/j.cell.2020.01.024)). La misma pieza sostendría aprendizaje y acceso.
- Sin acceso se ejecuta una operación pero no dos encadenadas ([Sackur y Dehaene 2009](https://doi.org/10.1016/j.cognition.2009.01.010)).
- Cogitate 2025 refutó partes de las dos teorías principales
  ([Nature](https://doi.org/10.1038/s41586-025-08888-1)). El inconsciente freudiano no tiene apoyo.

### 3.7 Sueño y reorganización

- **Es anterior al cerebro.** La medusa Cassiopea, sin sistema nervioso central, duerme con rebote
  tras privación ([Nath 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5653286)). La función ancestral sería pagar el costo de estar activo
  ([Aguillon et al. 2026](https://doi.org/10.1038/s41467-025-67400-5)); la memoria se montó encima.
- **Fase lenta.**
  - Rebaja las sinapsis de forma **selectiva**: ~18 % en proporción a su tamaño, respetando las
    grandes ([de Vivo 2017](https://pubmed.ncbi.nlm.nih.gov/28154076/)). Bajar la tasa de disparo ocurre solo durmiendo
    ([Torrado Pacheco 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC7864886)).
  - El hipocampo repasa en ráfagas acopladas a husos y oscilaciones lentas. Suprimirlo empeora la
    memoria ([Girardeau 2009](https://doi.org/10.1038/nn.2384)); reactivarlo con sonidos la mejora, según el meta-análisis de [Hu 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7144680).
    Beneficia más a lo débil ([Petzka 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC7805594)).
- **Fase REM.**
  - Recombina con la corteza desacoplada. Sin REM, la corteza sobrescribe lo viejo
    ([Singh, Norman y Schapiro 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9636926)).
  - Poda espinas nuevas y fortalece otras ([Li 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5535798)).
  - Olvida activamente ([Izawa 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC7378274)).
  - Desaprende atractores falsos ([Hopfield, Feinstein y Palmer 1983](https://doi.org/10.1038/304158a0)).
  - El 59 % descubre una regla oculta tras dormir, contra el 25 % despierto ([Wagner 2004](https://pubmed.ncbi.nlm.nih.gov/14737168/)).
- **Presión.** Se acumula con el uso y se disipa con el trabajo hecho, no con el tiempo
  ([Borbély 2016](https://pubmed.ncbi.nlm.nih.gov/26762182/)). Sin dormir, lo nuevo se codifica un 19 % peor ([Yoo 2007](https://pubmed.ncbi.nlm.nih.gov/17293859/)).
- **Después hay que fijar.**
  - A una semana, evocar gana a releer: 61 % contra 40 % ([Roediger y Karpicke 2006](https://pubmed.ncbi.nlm.nih.gov/16507066/)).
  - El espaciado óptimo es ~20 % del horizonte de retención ([Cepeda 2008](https://doi.org/10.1111/j.1467-9280.2008.02209.x)).
  - Dormir entre sesiones reduce a la mitad la práctica necesaria ([Mazza 2016](https://www.psychologicalscience.org/journals/psychological-science/0956797616659930/)).
- **Sin apagar la máquina.** Delfines y aves duermen con medio cerebro ([Lyamin 2008](https://doi.org/10.1016/j.neubiorev.2008.05.023)). En
  ratas despiertas privadas de sueño, regiones sueltas se apagan un momento
  ([Vyazovskiy 2011](https://doi.org/10.1038/nature10009)). Hace falta redundancia: dos subpoblaciones que se turnan.
- **Lección común de los modelos de sueño que sí ganaron** ([Tadros 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9755223/), [González 2020](https://elifesciences.org/articles/51005),
  [van de Ven 2020](https://doi.org/10.1038/s41467-020-17866-2)): el período fuera de línea tiene que hacer algo que la vigilia no hace.
  Puede ser repasar sin entrada que compita, aplicar otra regla —escalado selectivo, generación,
  desaprendizaje— o respetar el orden de las fases.
- **El insight necesita conocimiento implícito previo** ([Verleger et al. 2013](https://doi.org/10.2478/v10053-008-0143-8): el sueño profundo actúa sobre quienes ya habían adquirido la regularidad de forma implícita).

**Repaso contra el olvido entre clases** (metadato: 2026-12-20). Relevamiento para la sexta prueba
de la etapa 5 ([6.13](06a-resultados-6.1-a-6.18.md#613-sueño-con-repaso-generativo-etapa-5-sexta-prueba)).

- **Biología del repaso.**
  - En el sueño de ondas lentas, las secuencias de disparo de la vigilia se repiten en la corteza
    visual y en el hipocampo, coordinadas para reflejar la misma experiencia
    ([Ji y Wilson 2007](https://doi.org/10.1038/nn1825)).
  - Reforzar con estimulación la coordinación entre ondas agudas con ripples, ondas delta y husos
    reorganiza la corteza prefrontal y mejora la memoria. Es la primera evidencia causal del diálogo
    entre hipocampo y corteza ([Maingret et al. 2016](https://pubmed.ncbi.nlm.nih.gov/27182818/)).
  - La reactivación repetida en el sueño de ondas lentas transforma e integra de a poco las
    representaciones en la neocorteza, dentro de una rebaja sináptica global
    ([Klinzing, Niethard y Born 2019](https://www.nature.com/articles/s41593-019-0467-3)).
  - Sistemas complementarios: el hipocampo aprende rápido, y su reinstalación intercala lo nuevo con
    lo viejo para integrarlo en la corteza, que aprende despacio
    ([McClelland, McNaughton y O'Reilly 1995](https://pubmed.ncbi.nlm.nih.gov/7624455/)). El hipocampo
    guarda un índice que reinstala el patrón cortical, no el patrón
    ([Teyler y DiScenna 1986](https://neomed.omeka.net/items/show/7313)).
  - El repaso no es una copia. Incluye trayectorias nunca recorridas y repite más las poco vividas
    ([Gupta et al. 2010](https://pmc.ncbi.nlm.nih.gov/articles/PMC4460981)). En humanos, lo peor
    aprendido se repasa más ([Schapiro et al. 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6156217)).
  - Ante un ambiente nuevo, el hipocampo forma un código independiente, el remapeo global
    ([Leutgeb et al. 2005](https://doi.org/10.1126/science.1114037)).
- **Modelos y cifras.** En MNIST dividido por clases, 5 tareas de 2 dígitos y cabeza única:

| Modelo | Qué es biológico | Qué no | Qué guarda | Costo | Cifra |
|---|---|---|---|---|---|
| Seudorrepaso ([Robins 1995](https://typeset.io/pdf/catastrophic-forgetting-rehearsal-and-pseudorehearsal-4e9ku43sdc.pdf)) | Repasar sin el original | Entradas al azar etiquetadas por la propia red | Nada | Un paso por seudoítem | Sin cifra en este banco |
| Repaso generativo profundo, DGR ([Shin et al. 2017](https://arxiv.org/abs/1705.08690)) | El hipocampo como modelo generativo | Generador y resolvedor por retropropagación | El generador | Entrenar un segundo modelo | — |
| FearNet ([Kemker y Kanan 2018](https://arxiv.org/abs/1711.10563)) | Hipocampo, corteza prefrontal y amígdala; fase de sueño | Retropropagación | Media y covarianza por clase en el espacio latente | Muestrea gaussianas y decodifica | Probado en CIFAR-100, CUB-200 y AudioSet |
| Repaso inspirado en el cerebro, BI-R ([van de Ven, Siegelmann y Tolias 2020](https://doi.org/10.1038/s41467-020-17866-2)) | Repaso por la retroalimentación, repaso condicionado, compuerta de contexto, repaso interno | Destilación; VAE por retropropagación | El modelo; ningún dato | 2 000 iteraciones por tarea | 94.41 % con varias pasadas ([van de Ven, Tuytelaars y Tolias 2022](https://doi.org/10.1038/s42256-022-00568-3)) |
| Sueño con repaso no supervisado, SRC ([Tadros et al. 2022](https://doi.org/10.1038/s41467-022-34938-7)) | Plasticidad hebbiana local sobre actividad espontánea, sin entradas de memorias concretas | Umbrales elegidos por un algoritmo genético; red con retropropagación en vigilia | La media de la entrada | 10 épocas por tarea, 2×1200 | 48.47 % solo, contra 19.49 % sin sueño; 86.47 % con 0.75 % de los datos viejos guardados |
| GEN y GEN-MIR ([Aljundi et al. 2019](https://arxiv.org/abs/1908.04742)) | — | VAE por retropropagación | El generador | Una pasada | 79.3 y 82.1 % |
| ER y ER-MIR ([Aljundi et al. 2019](https://arxiv.org/abs/1908.04742)) | — | Ejemplos crudos | 50 imágenes por clase | Una pasada; 10 repasos por lote de 10 | 82.1 y 87.6 % |

- **Lectura.** En una pasada, lo que sale del piso de 19 % guarda ejemplos o entrena un generador
  con retropropagación; ningún generador publicado aprende con reglas locales. Del lado biológico,
  el hipocampo guarda índices y reinstala patrones que no son copias, condicionados por lo que se
  necesita: el contexto y la debilidad del recuerdo.
- **Elección.** Hipocampo generativo con reglas hebbianas. Cada asamblea, por clase enseñada y por
  contexto, aprende la media y las direcciones principales de su entrada, y reinstala en la capa
  sensorial patrones nuevos de la misma distribución. El repaso tiene tres rasgos biológicos: lo
  condiciona la clase, lo prioriza la debilidad y lo gobierna una presión de sueño que crece con
  el error de lo aprendido. Si no fuera competitivo, el control con 50 ejemplos crudos por clase,
  el presupuesto de ER, mide cuánto cuesta no guardar ejemplos.

**Cuándo dormir: el sueño por necesidad** (metadato: 2026-12-21). Relevamiento para la novena
prueba de la etapa 5 ([6.23](06b-resultados-6.19-a-6.35.md#623-sueño-por-necesidad-etapa-5-novena-prueba)). Lo que funcionó y
dónde chocaron otros, por la regla 7 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas).

- **Dos procesos** ([Borbély et al. 2016](https://pubmed.ncbi.nlm.nih.gov/26762182/)). La presión S
  crece en vigilia y baja durmiendo. Se pasa de la vigilia al sueño en un umbral alto y del sueño a
  la vigilia en uno bajo, que modula el reloj circadiano
  ([Skeldon, Dijk y Derks 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4118955)). Es un oscilador
  de relajación con histéresis. La presión mide el uso, no lo que se perdió.
- **Homeostasis sináptica** ([Tononi y Cirelli 2014](https://pubmed.ncbi.nlm.nih.gov/24411729/)). El
  sueño es el precio de la plasticidad: la vigilia potencia sinapsis y el sueño las renormaliza. La
  presión tiene un componente local: aprender una tarea sube la actividad lenta del sueño en las
  áreas que la aprendieron ([Huber et al. 2004](https://doi.org/10.1038/nature02663)). Como
  disparador, la presión por cambio sináptico crece con todo aprendizaje, haya o no olvido.
- **Sueño en redes artificiales.**
  - SRC ([Tadros et al. 2022](https://doi.org/10.1038/s41467-022-34938-7)) duerme después de cada
    tarea: necesita conocer el borde de la tarea.
  - El repaso generativo de [van de Ven, Siegelmann y Tolias 2020](https://doi.org/10.1038/s41467-020-17866-2)
    repasa en cada iteración, con costo fijo, y escalar el generador a entradas complejas es
    difícil.
  - Ninguno de los dos decide cuándo dormir.
- **Sin bordes de tarea** ([Aljundi, Kelchtermans y Tuytelaars 2019](https://arxiv.org/abs/1812.03596)).
  Consolida cuando la pérdida de una ventana de 5 lotes forma una meseta, con media y varianza bajo
  umbral, después de un pico. Dónde chocó:
  - con umbrales bajos no consolida nunca; con altos, consolida de más y aprende peor;
  - necesita un búfer de muestras difíciles reales;
  - la ganancia se achica cuando la corriente se acerca a lo iid.
- **Cuándo repasar importa.** El momento del repaso cambia el acierto final
  ([Klasson et al. 2023](https://arxiv.org/abs/2209.08660)). Hay calendarios por curva de olvido en
  los que el tiempo es el tamaño acumulado de los cambios de parámetros
  ([Feng et al. 2026](https://arxiv.org/abs/2601.03938)): un reloj, no una medida de la necesidad.
- **Detección de deriva** ([Gama et al. 2014](https://doi.org/10.1145/2523813)). CUSUM, Page-Hinkley y
  ADWIN comparan una estadística reciente con una de referencia. Todos cambian detección rápida por
  falsas alarmas, y en ninguno el umbral es independiente del ruido de la señal.
- **Recuerdos que el mundo ya cambió.** Reactivar un recuerdo lo vuelve modificable solo si hay error
  de predicción ([Sevenster, Beckers y Kindt 2013](https://pubmed.ncbi.nlm.nih.gov/23413355/)). Un
  repaso que reinstala lo viejo sin esa comparación supone que lo viejo sigue siendo verdad.
- **Analogías de otros dominios (regla 7).**
  - Control: el disparo de Schmitt, con umbrales alto y bajo, evita el castañeteo; el muestreo
    disparado por eventos mira solo cuando el estado pudo cambiar.
  - Señales: la detección de deriva compara lo rápido con lo lento, como el detector de g3.
  - Comunicaciones: el silenciador (*squelch*) de un receptor corta la salida cuando la calidad de
    la señal baja de un umbral, en lugar de amplificar ruido.
- **Elección.** Tres candidatos de señal de necesidad:
  - presión acumulada, la integral del cambio sináptico;
  - detección directa del olvido: el hipocampo genera muestras de lo que no se está viendo y la
    corteza dice si todavía las reconoce;
  - las dos combinadas.

  La medición de desarrollo de 6.23 descarta la primera como disparador: por muestra, crece mucho
  más en W4, que no olvida, que en el MNIST dividido. Queda la segunda, con el disparo de Schmitt y
  un control de realidad del tipo del silenciador: no se sondea ni se repasa si la corteza no
  reconoce lo que genera el hipocampo de lo que sí está viendo.

### 3.8 Consolidación contra la interferencia

Relevamiento de los mecanismos biológicos que protegen lo aprendido de la interferencia de lo nuevo
usando información local (metadato: 2026-12-20). Para cada candidato: base biológica, qué
información usa cada sinapsis o neurona, si necesita saber cuándo cambia la tarea y qué cifras hay
en los bancos de la comparación externa ([9.1](09-comparacion-externa.md#91-comparación-externa)) o en los más cercanos.

| Mecanismo | Base biológica | Información que usa | ¿Necesita el aviso de cambio de tarea? | Cifras publicadas |
|---|---|---|---|---|
| Marcado y captura sináptico ([Frey y Morris 1997](https://doi.org/10.1038/385533a0); [Redondo y Morris 2011](https://doi.org/10.1038/nrn2963)) | La potenciación temprana dura menos de tres horas; un estímulo débil la vuelve tardía, dependiente de síntesis de proteínas, si otra entrada de las mismas neuronas recibió un estímulo fuerte. La marca es local, no necesita síntesis de proteínas y decae en menos de tres horas. Se reproduce en la rata viva ([Shires et al. 2012](https://doi.org/10.1038/ncomms2250)) y en la conducta: un entrenamiento débil, que solo deja memoria de corto plazo, pasa a largo plazo si cerca en el tiempo el animal explora un ambiente nuevo, no uno conocido ([Moncada y Viola 2007](https://doi.org/10.1523/JNEUROSCI.1083-07.2007); [Wang, Redondo y Morris 2010](https://doi.org/10.1073/pnas.1008638107)). Las neuronas del locus coeruleus responden a la novedad y su activación imita el efecto, que depende de los receptores D1/D5 del hipocampo ([Takeuchi et al. 2016](https://doi.org/10.1038/nature19325)) | La marca: la huella del cambio reciente de cada sinapsis. Los productos de plasticidad: comunes a la neurona, los dispara un evento fuerte o nuevo por neuromodulación | No: lo dispara la novedad | No se encontró ninguna en MNIST permutado ni dividido |
| Metaplasticidad y sinapsis en cascada ([Fusi, Drew y Abbott 2005](https://doi.org/10.1016/j.neuron.2005.02.001); [Benna y Fusi 2016](https://doi.org/10.1038/nn.4401)) | Cada sinapsis tiene estados con distinta plasticidad, procesos bioquímicos de escalas de tiempo distintas. En la cadena de Benna y Fusi, las variables ocultas se equilibran con sus vecinas y la capacidad de memoria crece casi lineal con el número de sinapsis, contra la raíz cuadrada de la cascada | Solo las variables propias de la sinapsis | No | En redes binarias con la variable oculta como estado metaplástico ([Laborieux et al. 2021](https://doi.org/10.1038/s41467-021-22768-y)): MNIST permutado con varias épocas por tarea, cerca de EWC adaptado; cifras en figura. No necesita las fronteras de tarea |
| Importancia sináptica, SI ([Zenke, Poole y Ganguli 2017](https://arxiv.org/abs/1703.04200)) | Abstracción de la complejidad sináptica; los autores no afirman que las sinapsis biológicas se comporten así | La integral de camino del gradiente por el cambio de cada peso, calculable en la sinapsis; el gradiente es global | Sí: la importancia y el ancla se actualizan al terminar cada tarea | En el protocolo de A-GEM no entrenó con los hiperparámetros de su validación ([Chaudhry et al. 2019](https://arxiv.org/abs/1812.00420)). Con 100 tareas y varias épocas, 82.3 % ([Masse et al. 2018](https://doi.org/10.1073/pnas.1803839115)). Reimplementada aquí con gradiente y fronteras: 87.3 % en `pmnist_agem` y 91.8 % en `pmnist_hlop` |
| Proyección ortogonal hebbiana con lateral, HLOP ([Xiao et al. 2024](https://arxiv.org/abs/2402.11984)) | Conexiones laterales con aprendizaje hebbiano y antihebbiano que extraen el subespacio principal de la actividad. Que un circuito lateral proyecte las trazas de plasticidad es una propuesta, sin medición directa | La traza presináptica menos su proyección en el subespacio de las tareas viejas, x − HᵀHx, que calcula el circuito lateral; neuronas de subespacio por capa: 80, 200 y 100 en la primera tarea y 70 más por tarea, 20 menos cada 3 tareas | Sí: el subespacio nuevo se consolida al terminar cada tarea | `pmnist_hlop`: 95.15 %, BWT −1.30 (red de spikes con DSR); 95.25 % en una red sin spikes. GPM 94.80 %, EWC 91.45 %, sin protección 70.61 %, todo junto 96.15 %. Con alineamiento de feedback y de signo, cifras solo en figura |
| Compuertas de contexto dendríticas ([Masse et al. 2018](https://doi.org/10.1073/pnas.1803839115); [Iyer et al. 2022](https://doi.org/10.3389/fnbot.2022.846219)) | Segmentos dendríticos que reconocen un contexto y habilitan a la neurona, con inhibición local que deja pocas activas | Un vector de contexto que llega a las dendritas: la identidad de la tarea (XdG) o un prototipo de la tarea, que puede formarse en línea con una prueba t entre lotes | XdG sí; los prototipos en línea, no | MNIST permutado, 100 tareas: XdG + SI 95.4 %, XdG sola 61.4 %. Dendritas activas, promedio de 8 semillas: 10 tareas 94.6 % con el contexto dado y 94.3 % con prototipos en línea; con SI, 97.2 %; 100 tareas: 81.4, 76.9 y 91.6 % |

Para consolidar sin aviso externo, [Aljundi, Kelchtermans y Tuytelaars 2019](https://arxiv.org/abs/1812.03596)
deciden cuándo actualizar la importancia mirando la pérdida: una meseta indica que lo actual está
aprendido y un pico, que llegó algo distinto.

**Elección para la primera prueba de la etapa 5: marcado y captura con importancia local.** Cada
sinapsis lleva una marca, la huella de sus propios cambios: la integral de camino de SI con el
cambio de la regla local en lugar del gradiente. Una captura convierte la marca en importancia
consolidada y fija el valor consolidado, hacia el que la sinapsis tiende a volver en proporción a
su importancia. La captura la dispara la sorpresa: el mismo detector de error inesperado de la
compuerta g3. Diseño en [6.7](06a-resultados-6.1-a-6.18.md#67-consolidación-por-marcado-y-captura-etapa-5-primera-prueba).

- **Base biológica.** Es el candidato con más evidencia experimental. Marca local, productos
  comunes a la neurona y captura por novedad están medidos en el corte, en la rata viva y en la
  conducta, y su desencadenante, la novedad que activa el locus coeruleus, también. Encaja en el
  esquema de tres factores de [3.5](#35-motivaciones-evolución-y-desafíos): la marca es la
  elegibilidad y la sorpresa es el tercer factor.
- **Compatibilidad con la necesidad.** Consolidar queda gobernado por la sorpresa que ya mide el
  cerebro: el error de anticipación inesperado que en g3 reabre la plasticidad. La sorpresa que
  reabre el aprendizaje consolida lo anterior. No hace falta un aviso de cambio de tarea, que la
  red no recibe. No agrega spikes: consolidar es estado sináptico, y cada sinapsis capturada se
  cobra como un cambio, como la memoria de largo plazo que cuesta vida en *Drosophila*
  ([Mery y Kawecki 2005](https://doi.org/10.1126/science.1111331)).
- **Potencial medido.** La misma forma de cálculo, con el gradiente y las fronteras, sube el acierto
  final de los bancos 36.6 puntos en `pmnist_agem` (SI 87.3 % contra 50.7 % de SGD) y 7.2 en
  `pmnist_hlop` (91.8 contra 84.6 %). HLOP tiene la mejor cifra publicada, 95.15 %, pero necesita
  neuronas laterales que disparan y aprenden en cada paso, las fronteras de tarea y un circuito sin
  medición directa. Queda como candidato siguiente y es combinable. Las compuertas de contexto
  necesitan la identidad de la tarea o una inferencia aparte. La metaplasticidad sola no tiene cifras
  en el texto.
- **Predicción que puede fallar.** Con la regla local en lugar del gradiente, la marca puede no
  señalar las sinapsis de las que depende lo aprendido: en las capas ocultas, el cambio de tipo fa
  se alinea poco con el gradiente.
- **Resultado** ([6.7](06a-resultados-6.1-a-6.18.md#67-consolidación-por-marcado-y-captura-etapa-5-primera-prueba)). Sube 18.5 puntos el permutado de A-GEM y no mueve el de HLOP, donde la
  calibración la dejó apagada. No cumple y se borró. HLOP pasa a ser el candidato siguiente.

**Segunda prueba: proyección ortogonal hebbiana** ([6.8](06a-resultados-6.1-a-6.18.md#68-proyección-ortogonal-hebbiana-etapa-5-segunda-prueba)). Es HLOP sin aviso de cambio de tarea: la
captura del subespacio la dispara la sorpresa. Qué parte del circuito tiene base medida y qué parte
no:

| Pieza del circuito | Estado de la evidencia |
|---|---|
| Plasticidad hebbiana en las sinapsis excitatorias | Medida ([3.1](#31-corteza-y-tálamo), [3.5](#35-motivaciones-evolución-y-desafíos)) |
| Plasticidad en las sinapsis inhibitorias, dependiente de la coincidencia de actividad | Medida: en cortes de corteza auditiva, la sincronía de pre y post modifica las sinapsis inhibitorias sobre neuronas de L5, en interacción con las excitatorias coactivadas ([D'amour y Froemke 2015](https://doi.org/10.1016/j.neuron.2015.03.014)) |
| Un circuito lateral con plasticidad hebbiana y antihebbiana que extrae el subespacio principal de la actividad | Resultado matemático, no medido en el tejido: una neurona con la regla de Oja extrae la componente principal ([Oja 1982](https://doi.org/10.1007/BF00275687)); varias, con la regla generalizada, las componentes en orden ([Sanger 1989](https://doi.org/10.1016/0893-6080(89)90044-0)); las redes con aprendizaje hebbiano hacia adelante y antihebbiano lateral optimizan objetivos de proyección en el subespacio principal ([Pehlevan, Sengupta y Chklovskii 2018](https://arxiv.org/abs/1703.07914)) |
| La inhibición controla la señal de plasticidad de una sinapsis concreta | Medido en parte: las interneuronas SST suprimen el Ca²⁺ de una espina sin afectar a las vecinas, con sinapsis sobre la cabeza de la espina ([Chiu et al. 2013](https://doi.org/10.1126/science.1234274)). Que esa inhibición reste de la traza presináptica su proyección sobre lo ya aprendido, la operación de HLOP, no está medido |
| Representaciones ortogonales que evitan la interferencia | Observado como resultado, no como mecanismo: en la corteza auditiva del ratón, la representación sensorial rota hacia una de memoria ortogonal ([Libby y Buschman 2021](https://doi.org/10.1038/s41593-021-00821-9)) |
| Captura disparada por la novedad | Medida, la misma base que el marcado y captura (tabla de arriba). La novedad «distinta», sin relación con lo vivido, activa el locus coeruleus y dispara una consolidación fuerte; la parecida actúa por el área tegmental ventral ([Duszkiewicz et al. 2019](https://doi.org/10.1016/j.tins.2018.10.002)) |

Resultado ([6.8](06a-resultados-6.1-a-6.18.md#68-proyección-ortogonal-hebbiana-etapa-5-segunda-prueba), [6.9](06a-resultados-6.1-a-6.18.md#69-proyección-con-necesidad-y-mundo-con-recurrencia-etapa-5-tercera-prueba)): gana en los dos permutados (+27.3 y +11.7 puntos; con necesidad, +26.2 y
+11.3). W2 la rechazó por la vida, pero no mide la memoria. W3, con estaciones que vuelven, no pasó su
validación. Queda como candidata fuera del default, por la regla 6 de 2.5. Diferencias con HLOP publicado: la regla lateral es la generalizada de Sanger, que ordena las
componentes, en lugar de la de subespacio. Cuántas neuronas se consolidan lo decide un umbral de
energía, como en GPM, en lugar de un número fijo por tarea. La captura la disparan el error
inesperado y la novedad sensorial, en lugar del fin de cada tarea.

### 3.9 Error de salida en el dominio log-odds

Fundamento de la prueba formal de [6.12](06a-resultados-6.1-a-6.18.md#612-error-de-salida-en-el-dominio-log-odds-prueba-formal)
(metadato: 2026-12-21). El origen es la exploración de
[8.5](08-trabajo-en-curso.md#85-líneas-exploratorias-cambios-de-dominio).

- **Qué cambia.** La unidad de salida es logística: e = σ(gain z − 2), con z = W x + b y gain 4.
  - Con la regla de H3c, d = (p − pb) e / amp. Con pb 0.5, amp 0.125 y gain 4, el recorte de p no
    actúa en la salida, y d = gain e (1 − e) (t − e). Es exactamente menos el gradiente del error
    cuadrático (t − e)² / 2 respecto de z.
  - La alternativa es d = t − e. Es menos el gradiente respecto de z de la entropía cruzada binaria
    de cada unidad logística, −[t ln e + (1 − t) ln(1 − e)], dividido por gain, una constante que
    absorbe la tasa de aprendizaje.
  - Es la entropía cruzada de 4 unidades logísticas independientes, no la de una softmax: las
    salidas no se normalizan entre sí al aprender. La predicción las normaliza después, al apostar.
  - Es el enlace canónico de la variable de Bernoulli: en el dominio log-odds, el error es lineal en
    el potencial. `tests/test_logodds.py` verifica las dos equivalencias con gradientes numéricos.
- **Por qué importa.** El factor e (1 − e) se anula cuando la salida satura. Una salida que dice 1
  cuando la respuesta es otra, o 0 cuando debía responder, casi no cambia. Lo aprendido no se puede
  desaprender, y el reaprendizaje después de un cambio de reglas se vuelve lento.
- **Qué no cambia.** Las ocultas siguen con H3c y retroalimentación fija al azar; en su régimen
  lineal, el cerebro pasa a ser alineamiento de feedback con entropía cruzada en la salida. El
  período crítico, la compuerta g3, el actor y el crítico no cambian.
- **Base biológica, parcial.**
  - Medido: las mesetas dendríticas inducen plasticidad sin spikes somáticos. En la corteza
    somatosensorial del ratón, la estimulación de los bigotes potencia sinapsis de piramidales de
    L2/3 en ausencia de spikes somáticos, mediante mesetas dependientes de NMDA
    ([Gambino et al. 2014](https://doi.org/10.1038/nature13664)). En CA1, una meseta potencia
    entradas que no coincidieron con potenciales de acción ni con despolarización somática
    ([Bittner et al. 2017](https://doi.org/10.1126/science.aan3846)). Esa plasticidad es
    bidireccional ([Milstein et al. 2021](https://elifesciences.org/articles/73046)). La
    plasticidad no necesita la tasa propia como factor, que es lo que el término e (1 − e) exige.
  - No medido: que la enseñanza apical compare el objetivo con la tasa propia en el dominio
    log-odds, es decir, que el cambio sea proporcional a t − e. Tampoco está medido en las piramidales
    de L5 que el modelo representa.

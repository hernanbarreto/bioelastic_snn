[Registro experimental](README.md) · Arquitectura, por componente y versión

## 4. Arquitectura

### 4.1 Arquitectura vigente: el cerebro en tasas

El cerebro por defecto del agente es `CerebroTasas` (`bioelastic/mundo/cerebro.py`, sobre `RateNet`
de `bioelastic/dendritas/rate.py`). Lo eligió la ronda 3 del banco de conjunciones con el principio
de prioridad, y necesidad 3 lo confirmó con semillas nuevas
([6.2](06a-resultados-6.1-a-6.18.md#62-mundo-digital-y-etapa-4)). Su plasticidad la gobierna un período crítico igual a la
crianza y después la compuerta g3, que pasaron la prueba de salida de la etapa 4
([6.2.9](06a-resultados-6.1-a-6.18.md#629-necesidad-6-período-crítico-y-salida-de-la-etapa-4)). Vive en el mundo digital (`bioelastic/mundo/`) dentro de
`Agente`. Con `Agente(aprendiz="minimo")`, el agente usa el aprendiz mínimo con la tabla de pares,
que conoce la estructura del mundo: es el techo descriptivo y reproduce las fases 1 a 4 del mundo.
Desde la versión 0.5.0 el default es la red entera ([6.41](06c-resultados-6.36-a-6.43.md#641-la-red-entera-recuerdos-soltar-y-marco-juntos)): guarda lo que alcanza en ramas, suelta el hábito que pierde, ubica lo que ve por el efecto de sus actos y repasa despierta en lugar de dormir. Las piezas van juntas: si se
pide una sola, o una que no se combina con las ramas, quedan apagadas y la red es la de la 0.4.0 (`cerebro.resolver`). La interfaz de cada mundo dice qué actos se oponen (`OPUESTOS`); un mundo que no lo dice queda sin marco, y no es una pista del desafío: es saber del propio cuerpo.
La 0.4.0 se reproduce bit a bit con `CerebroTasas(**DEFECTO_040)`. El motor por lotes no tiene las ramas, así que rechaza el default por su nombre y pide `DEFECTO_040`.
Desde la versión 0.4.0 la vuelta del error aprende, la red explora cuando nada de lo que pasa enseña y la tasa es 0.1 ([6.37](06c-resultados-6.36-a-6.43.md#637-capas-que-pagan-la-vuelta-del-error-que-aprende)). «Default» en lo medido antes del
2026-12-27 es la 0.3.0 o una anterior; se reproducen bit a bit con `CerebroTasas(**DEFECTO_030)` y, sin sueño, sumando `sueno=None`.
Desde la versión 0.3.0 el default duerme. Toda cifra «del default» medida antes del 2026-12-26 en este documento es de la red sin sueño.

La versión 0.6.0 le suma el horizonte que sale de su experiencia, el repaso hacia atrás del camino que funcionó y un marco que vuelve a separar las cosas al abrir otra rama ([6.43](06c-resultados-6.36-a-6.43.md#643-la-060-horizonte-aprendido-y-repaso-hacia-atrás)).

La versión 0.7.0 le suma el mapa y los actos ([6.43](06c-resultados-6.36-a-6.43.md#643-la-060-horizonte-aprendido-y-repaso-hacia-atrás)). El mapa: una onda extiende lo que aprende de un paso a las líneas vecinas (`marco_onda`), prueba el acto que menos hizo frente a lo que no conoce (`averigua`), y en una situación nunca vista abre una copia y prueba por turnos lo que saben las otras ramas (`turnos`, `nunca_visto`). Los actos: compara lo que quiso hacer con lo que vio y, si otra asignación de actos lo explica mucho mejor, la adopta a prueba (`actos`). Con dos ejes, el peso del marco se reparte entre ellos. `DEFECTO_060` devuelve la anterior.

```mermaid
flowchart LR
    M["Mundo digital: W2, W4 o un juego<br/>cobra cada spike esperado y cada sinapsis cambiada"]
    subgraph C["CerebroTasas: piramidales de dos compartimentos en tasas"]
        H1["Oculta 1 (32)"] --> H2["Oculta 2 (32)"] --> S["Salida (4)<br/>anticipa el próximo símbolo"]
        V["Circuito lateral: velocidad propia por modo<br/>(Sanger local, 0.3)"] -. "frena los modos fuertes" .-> H1
        V -. "ídem" .-> H2
        S -. "error t − e (log-odds), feedback que aprende" .-> H2
        H2 -. "ídem" .-> H1
    end
    M -- "corriente sensorial: 17 líneas" --> H1
    M -- "símbolo que llegó, al apical de la salida" --> S
    S --> AP["Apuesta con la anticipación"]
    H1 --> L["Actor y crítico<br/>lecturas lineales, TD(λ)"]
    H2 --> L
    L --> A["Acto"]
    AP --> M
    A --> M
    G["Compuerta: período crítico (crianza) abierto del todo<br/>después g3: necesidad de energía o de información"]
    M -- "energía y balance" --> G
    S -- "error de anticipación" --> G
    G -. "habilita la plasticidad con probabilidad N" .-> C
    HI["Hipocampo de episodios<br/>hasta 50 entradas reales por símbolo y contexto"]
    C -- "lo que aprende" --> HI
    HI -. "si detecta olvido: repaso repartido en la vigilia" .-> C
    R["Ramas: recuerdos de lo que ya alcanza<br/>notan por contraste que el desafío es otro"]
    C -- "guarda, prueba y copia" --> R
    F["Marco propio<br/>ubica lo que ve por el efecto de sus actos"]
    M -- "qué cambió con cada acto" --> F
    F --> L
```

| Pieza | Implementación | Evidencia |
|---|---|---|
| Neurona | Piramidal de dos compartimentos en valor esperado: el basal integra la capa de abajo y da la tasa de eventos e (sigmoide); el apical recibe la enseñanza en la salida y la retroalimentación en las ocultas | [Larkum 2013](https://doi.org/10.1016/j.tins.2012.11.006), [3.1](03-fundamentos-biologicos.md#31-corteza-y-tálamo) |
| Red | Entrada sensorial de K + 14 líneas, 17 en el mundo W2 con sus 3 fuentes (fuente atendida, símbolo actual y anterior, recuerdo y contexto); ocultas de 32 y 32; salida de 4. La interocepción y el resto de la observación van al actor y al crítico | El mismo tamaño que el cerebro en spikes de necesidad 1 y 2 |
| Objetivo de aprendizaje | Anticipar el próximo símbolo de la fuente atendida. El símbolo que llega es la enseñanza del apical de la salida; no hay etiquetas externas. Solo la salida anticipa: las ocultas aprenden con el error de anticipación que baja por la retroalimentación. Que cada capa anticipe su propia entrada sigue como objetivo de la etapa 4 | [6.2.2](06a-resultados-6.1-a-6.18.md#622-necesidad-1-anticipar-solo-cuando-hace-falta) |
| Plasticidad local por ráfagas (H3c) en las ocultas; salida en log-odds | Ocultas: ráfaga esperada p = clip(pb + amp h u, 0, 1), con pb 0.5, amp 0.125 y ganancia apical h = gain (1 − e), el análogo de la SST local. ΔW = eta (p − pb) e / amp · e_abajo, con eta 0.1 (0.3 entre 6.14 y la 0.4.0). Salida: d = t − e, el error en el dominio log-odds, en lugar de la regla de ráfagas, que en la salida es d = gain e (1 − e) (t − e) y no desaprende lo saturado ([3.9](03-fundamentos-biologicos.md#39-error-de-salida-en-el-dominio-log-odds)) | En tasas, 3 capas dan 38.16 en CIFAR gris local, igual a fa ([6.1.5](06a-resultados-6.1-a-6.18.md#615-etapa-3-crédito-entre-capas)); en el banco, 0.955 ([6.2.4](06a-resultados-6.1-a-6.18.md#624-banco-de-conjunciones-la-causa-y-el-sustrato)). La salida en log-odds, en W4: anticipación +0.187, vida +7 592 pasos y reaprendizaje tras reglas nuevas en 609 pasos contra 1 061, 272 semillas ([6.12](06a-resultados-6.1-a-6.18.md#612-error-de-salida-en-el-dominio-log-odds-prueba-formal)) |
| Velocidad propia por modo | El circuito lateral de cada capa (el de la proyección, sin consolidar) aprende con la regla de Sanger las primeras n/4 componentes de su entrada; la traza de la plasticidad frena cada modo fuerte con la ganancia mín(1, (1 + ε) m / (λᵢ + ε m)), ε 0.3. La norma de cada fila lateral está acotada en 1.5. Los spikes y las sinapsis laterales se cobran | En W4, contra la salida en log-odds sola: anticipación +0.123, vida +9 986 pasos, reaprendizaje tras reglas nuevas en 336 pasos contra 597, 272 semillas ([6.14](06a-resultados-6.1-a-6.18.md#614-velocidad-propia-por-modo-local-prueba-formal)) |
| Retroalimentación que aprende (desde 0.4.0) | De cada capa a la de abajo: la oculta 2 la recibe de la salida y la oculta 1 de la oculta 2. Nace al azar, y cada sinapsis que baja cambia lo mismo que la que sube entre las mismas dos neuronas, así que el error llega con la dirección correcta. No se copia ningún peso. Se cobra cada sinapsis que cambia. `CerebroTasas(retro=None)` la deja fija, como hasta la 0.3.0 | [Akrout et al. 2019](https://arxiv.org/abs/1904.05391); W4: +1 338 [+1 001, +1 675] pasos, 1 000 pares ([6.37](06c-resultados-6.36-a-6.43.md#637-capas-que-pagan-la-vuelta-del-error-que-aprende)) |
| Exploración en silencio (desde 0.4.0) | Un crítico aparte, sin premio, aprende el valor de lo desconocido y sesga la elección; no enseña al actor. Solo se expresa cuando nada de lo que pasa cambia la energía, y se calla mientras lo cobrado alcance para vivir (`explorar=1000, silencio=True, sustento=True`) | MountainCar y Acrobot; sin ella la vuelta daña Acrobot ([6.35](06b-resultados-6.19-a-6.35.md#635-el-silencio-de-la-vida-explorar-solo-cuando-nada-de-lo-que-pasa-enseña), [6.37](06c-resultados-6.36-a-6.43.md#637-capas-que-pagan-la-vuelta-del-error-que-aprende)) |
| Compuerta de necesidad con período crítico | En los primeros 4 000 pasos de la vida, igual a la crianza, el evento que habilita la plasticidad ocurre en cada paso. Después, g3 (`alostatica_informacion`): N = max(N_E, N_inf), con N_E = max(hambre(E), hambre(E + τ b̂)), τ 1 000, donde b̂ es la media móvil del balance de energía por paso; N_inf = 1 en modo «aprender» y κ ε en modo «consolidado» (κ 0.5), con histéresis sobre el error de anticipación (θ 0.7, δ 0.05). Otras compuertas, como condiciones de prueba: `siempre`, `deficit`, `alostatica`, `alostatica_sorpresa` (g2) | Necesidad 6: la misma vida y anticipación que aprender siempre con 23 % menos de energía de aprender, 272 semillas ([6.2.9](06a-resultados-6.1-a-6.18.md#629-necesidad-6-período-crítico-y-salida-de-la-etapa-4)); sin período crítico, g2 y g3 anticipaban peor ([6.2.7](06a-resultados-6.1-a-6.18.md#627-necesidad-4-prueba-de-salida-de-la-etapa-4), [6.2.8](06a-resultados-6.1-a-6.18.md#628-necesidad-5-compuerta-g3-la-necesidad-de-información-manda)) |
| Sueño de episodios, por necesidad y seguro (desde 0.3.0) | El hipocampo guarda hasta 50 entradas reales por símbolo y contexto. Cada 100 eventos de aprendizaje la red se sondea con episodios de lo que no está viendo; si el error subió 0.02 o más, duerme en ratos de 2 pasos, solo con la energía llena y sin racha en juego, y repasa. `CerebroTasas(sueno=None)` es el default anterior, bit a bit | Bancos, acierto final: +41.2, +20.4 y +16.2 puntos. W4: vida −454 pasos [−1 124, 215], 272 semillas. Pong que evoluciona: −0.12 niveles [−0.61, 0.36], 90 semillas ([6.26](06b-resultados-6.19-a-6.35.md#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)) |
| Energía | Spikes esperados: 25 por unidad con tasa 1 (10 eventos y 3 pb de ráfaga), al percibir y al aprender, más cada sinapsis cambiada. Precio por spike: 10⁻⁶ | El mismo conteo que los spikes del núcleo en el banco |
| Actor y crítico | Lecturas lineales sobre la observación y las ocultas, con TD(λ) | Las del aprendiz mínimo del mundo |

**Qué conserva y qué pierde respecto del núcleo en spikes.** Conserva la regla de ráfagas como
valor esperado, el apical, la enseñanza local, la retroalimentación por un camino propio, la ganancia apical
de la SST local, la compuerta de necesidad con período crítico y el costo de aprender. Pierde los eventos discretos y su
ruido de muestreo, la ráfaga como multiplexado de información y enseñanza, el período refractario,
la plasticidad de corto plazo, la PV, la homeostasis intrínseca y la retroalimentación directa.
Plausibilidad: pb 0.5 queda fuera de lo observado in vivo (10–30 %).

### 4.2 Arquitectura objetivo

Diagrama de la red hacia la que se trabaja. Los bloques marcados «objetivo, no implementado» no
tienen código todavía.

```mermaid
flowchart TB
    EV["Evolución: se heredan reglas e impulsos, nunca conexiones"] --> G["Genoma compacto<br/>reglas de plasticidad · impulsos · calendario"]
    G --> V
    subgraph V["Una vida"]
        M["Mundo digital con desafíos que cambian<br/>fuentes de datos y problemas"] <--> C["Interfaces digitales y recursos propios<br/>energía de cómputo · memoria"]
        C --> N["Neuromoduladores: recompensa, sorpresa, incertidumbre"]
        M --> R["Corteza: columna repetida de neuronas de dos compartimentos<br/>ráfaga · inhibición PV/SST/VIP"]
        R <--> T["Tálamo: enruta y sostiene<br/>objetivo, no implementado"]
        R <--> H["Hipocampo: índice rápido en un ensayo<br/>objetivo, no implementado"]
        R <--> B["Ganglios basales: compuerta y hábito<br/>objetivo, no implementado"]
        R <--> CB["Cerebelo: predicción<br/>objetivo, no implementado"]
        N --> R
        R --> A["Acción y copia eferente"] --> M
        H -. "reorganización local por presión" .-> R
    end
    V -->|"sobrevivir y reproducirse"| EV
```

| Bloque | Estado | Dónde |
|---|---|---|
| Evolución de genomas con desafíos que coevolucionan | prototipo; la fase 4b está en pausa hasta la etapa 8 | `bioelastic/mundo/evolucion.py`, [6.2.1](06a-resultados-6.1-a-6.18.md#621-fases-1-a-4-del-mundo) |
| Mundo digital, interfaces y recursos propios | en uso: el mundo W2 es la evaluación de la etapa 4 | `bioelastic/mundo/`, [6.2](06a-resultados-6.1-a-6.18.md#62-mundo-digital-y-etapa-4) |
| Neuromoduladores como señales internas fabricadas por los recursos | en uso como tercer factor: la compuerta de necesidad del cerebro, con período crítico y después necesidad de energía o de información (g3); las demás señales internas son el prototipo de las fases 2 y 3 del mundo | `bioelastic/mundo/cerebro.py`, `bioelastic/mundo/senales.py` |
| Neurona de dos compartimentos y ráfagas | en uso, en tasas: es el cerebro por defecto del agente ([4.1](#41-arquitectura-vigente-el-cerebro-en-tasas)). El núcleo en spikes, con PV y SST, se usó en las etapas 1 a 3 y en el banco de conjunciones | `bioelastic/mundo/cerebro.py`, `bioelastic/dendritas/`, `nucleo/` |
| Columna repetida e inhibición VIP | objetivo, no implementado | — |
| Tálamo, hipocampo como índice, ganglios basales, cerebelo | objetivo, no implementado | — |
| Proyección ortogonal hebbiana con necesidad (consolidación de la etapa 5) | candidata de bancos, fuera del default: gana en los bancos; en W4 el default no olvida y W5 no se pudo validar | `bioelastic/dendritas/proyeccion.py`, `CerebroTasas(proyeccion=tau)`, [6.9](06a-resultados-6.1-a-6.18.md#69-proyección-con-necesidad-y-mundo-con-recurrencia-etapa-5-tercera-prueba) |
| Sueño con presión por región | piezas como funciones independientes, sin red que las use; la etapa 5 está en curso | `bioelastic/sueno.py`, [6.3](06a-resultados-6.1-a-6.18.md#63-sueño) |

### 4.3 Núcleo en spikes: motor Rust y corte de comparabilidad

El núcleo de la red de dos compartimentos en spikes (`nucleo/`, envuelto por
`bioelastic/dendritas/net.py`) sigue en el repositorio. Se usó en las etapas 1 a 3 y en el banco de
conjunciones; la ronda 3 del banco eligió el sustrato en tasas para la etapa 4
([6.2.4](06a-resultados-6.1-a-6.18.md#624-banco-de-conjunciones-la-causa-y-el-sustrato)).

**Desde el corte a Rust del núcleo de dendritas (`agent/corte-rust`), los resultados de dendritas
no son bit a bit comparables con los anteriores.** Cambiaron tres cosas a la vez, en un solo corte:

| | Antes | Desde el corte |
|---|---|---|
| Motor | C | Rust (`nucleo/`), misma API C y mismo struct |
| Punto flotante | `-ffast-math` | IEEE estricto, sin contracción a FMA |
| Azar | xorshift secuencial | Philox4x32-10 por contador |

Motivos:

- **Reproducibilidad.** Con `-ffast-math` gcc reordena las operaciones a su criterio, y ningún
  otro compilador ni otra combinación de banderas da lo mismo. El test lo confirma: el comparador
  encuentra diferencias entre el C fast-math y el C estricto.
- **GPU.** Con el contador, cada número depende solo de la semilla, la presentación, el paso, la
  capa y la neurona, y no del orden de las llamadas. Así una GPU puede dar exactamente lo mismo que
  la CPU. Philox es el generador de cuRAND y de JAX.

Verificación:

- El C quedó congelado como referencia de test en `nucleo/ref/` (main 25e1c64, `_core.c`
  9e5d4bd). Hay dos versiones: la original con xorshift y la derivada con Philox.
- En cada llamada, el Rust y el C dan lo mismo bit a bit, con los dos azares: 86 tests y un
  control negativo en el corte; hoy `nucleo/` reúne 102 tests. Se corre con
  `python nucleo/sync.py`.
- Lo único inseguro del cálculo es la columna de plasticidad: entró porque ganó 19 % de CPU,
  según la regla fijada antes de medir (`results/rust_nucleo/regla_unsafe.json`).
- Control de la tarea con el motor nuevo: XOR con 3 capas, meseta K 16, ganancia normalizada y
  T 400. Antes del corte resolvía 3 de 5 semillas, con media 84.4 %; con Rust y Philox resuelve
  4 de 5, con media 94.9 %, dentro del criterio fijado de 2 a 4
  (`results/corte_rust/xor_t400_resumen.json`).

Costo: con el mismo azar, el Rust y el C están a la par. Philox cuesta más que el xorshift: entre
−1 y +33 % de tiempo contra el C fast-math, y el peor caso es el ruido por neurona.

Compilación: `bioelastic/dendritas/net.py` compila `nucleo/` con cargo. Si no hay cargo ni la
biblioteca, falla con un mensaje claro.

Cambio en los tests: `test_plasticity_sign` pasó a ser estadístico, sobre 40 semillas. Hubo un
desvío del criterio fijado; está en el registro de resultados negativos y en
`results/corte_rust/criterios.json`.

### 4.4 Clasificación de los mecanismos de la red de dos compartimentos en spikes

Clasificación de cada mecanismo encendido por defecto en el núcleo en spikes, `bioelastic/dendritas`
(`Params` de `net.py`), con el mismo criterio que la auditoría de la línea de base. Lo que el
cerebro en tasas conserva de esta tabla está en [4.1](#41-arquitectura-vigente-el-cerebro-en-tasas).

- **B, biológico con evidencia:** existe en el cerebro y opera de forma parecida.
- **A, análogo funcional:** resuelve el mismo problema que el cerebro con otro mecanismo o con una
  simplificación fuerte.
- **I, ingeniería:** no tiene correlato biológico.
- **S, abstracción de la simulación:** necesaria para correr en una computadora; no es una
  afirmación sobre el cerebro.

| Mecanismo | Clase | Evidencia o comentario |
|---|---|---|
| Soma de integración y disparo con fuga (`tau_m`), período refractario | B | Modelo estándar de neurona puntual; simplifica la biofísica de canales |
| Compartimento apical separado del basal (`tau_a`, punto fijo `c`) | B | Piramidal de L5 con dos zonas de integración ([Larkum 2013](https://www.projekte.hu-berlin.de/en/larkum/research/larkum_tins_2013)) |
| Ráfaga por coincidencia de evento somático y apical despolarizado | B | Disparo por acoplamiento BAC ([Larkum 2013](https://www.projekte.hu-berlin.de/en/larkum/research/larkum_tins_2013)) |
| Plasticidad decidida por la ráfaga: ráfaga con traza presináptica da LTP y spike aislado da LTD | B | [Payeur et al. 2021](https://www.biorxiv.org/content/10.1101/2020.03.30.015511.full.pdf); la regla exacta es un modelo |
| Traza de elegibilidad presináptica (`tau_pre`) | B | Reglas de tres factores ([Gerstner et al. 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6079224)) |
| Adaptación del umbral por spike (`thr_inc`, `tau_thr`) | B | Adaptación de frecuencia de disparo ([Benda y Herz 2003](https://doi.org/10.1162/089976603322385063)); además funciona como costo por spike |
| Plasticidad de corto plazo: depresión hacia adelante, facilitación hacia atrás (`stp`) | A | La STP depende del tipo de sinapsis ([Tsodyks y Markram 1997](https://doi.org/10.1073/pnas.94.2.719)); el demultiplexado está implementado en su límite ideal |
| Interneuronas SST que cancelan la parte predecible del feedback | A | Propuesta de [Sacramento et al. 2018](https://proceedings.neurips.cc/paper/2018/hash/1dc3a89d0d440ba31729b0ba74b93a33-Abstract.html); modelo, no hecho establecido |
| SST tónica que lleva la fracción media de ráfagas a `pb` | A | Regulación de la probabilidad de ráfaga ([Payeur et al. 2021](https://www.biorxiv.org/content/10.1101/2020.03.30.015511.full.pdf)) |
| SST local que reduce la ganancia apical según la tasa propia (`e_max`) | A | Cumple el papel de la derivada f' de la regla; es un sustituto local, sin evidencia directa de que la SST lo haga |
| Inhibición PV con plasticidad inhibitoria (`eta_pv`, `rho`) | B | Plasticidad inhibitoria que balancea excitación e inhibición ([Vogels et al. 2011](https://doi.org/10.1126/science.1211095)) |
| Plasticidad intrínseca hacia una tasa objetivo (`eta_ip`) | B | Regulación homeostática de la excitabilidad ([Desai, Rutherford y Turrigiano 1999](https://doi.org/10.1038/9165)) |
| Compensación homeostática 10 veces más rápida que la plasticidad | A, hipótesis | La predicen [Zenke y Gerstner 2017](https://doi.org/10.1098/rstb.2016.0259), pero la homeostasis medida en la corteza actúa en horas o días ([Turrigiano 2008](https://doi.org/10.1016/j.cell.2008.10.008)). Es una hipótesis, no un hecho |
| Meseta graduada de hasta 3 spikes extra (`graded`) | A | Inspirada en las mesetas de calcio graduadas ([Bittner et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC7289271)); en la red son niveles enteros fijos |
| Normalización del apical por su propio desvío (`gnorm`) | A | Parecida a la normalización divisiva ([Carandini y Heeger 2012](https://doi.org/10.1038/nrn3136)), aplicada a una señal de enseñanza |
| Retroalimentación directa: el apical de cada capa oculta recibe las ráfagas de la salida (`direct`) | A | Las áreas altas y el tálamo de orden superior (pulvinar) proyectan a la capa 1 de muchas áreas a la vez (Shipp 2003; Sherman y Guillery 2011); en la red, una proyección fija al azar, como la alineación directa de [Nøkland 2016](https://arxiv.org/abs/1609.01596). Por defecto desde H-a (etapa 3) |
| Pesos de feedback fijos al azar hacia el apical (`Y`, `y0`) | A | Alineamiento por feedback ([Lillicrap et al. 2016](https://doi.org/10.1038/ncomms13276)); no hay simetría de pesos. La existencia de esa vía como tal no está demostrada |
| Enseñanza en el apical de salida con tasas objetivo por clase (`g`, `r_hi`, `r_lo`) y empuje somático (`g_soma`) | I | Etiqueta supervisada en la salida. El empuje somático sigue a [Urbanczik y Senn 2014](https://doi.org/10.1016/j.neuron.2013.11.030), pero la fuente de la etiqueta no tiene correlato. Es la parte más alejada de la biología |
| Conectividad local sin pesos compartidos (`conn`) | B | Campos receptivos locales; la corteza no comparte pesos ([Pogodin et al. 2021](https://arxiv.org/abs/2106.13031v2)) |
| Codificador de Poisson por tasa desde los píxeles (`rate_in`) | A | Código de tasa; la retina usa además latencia y otros códigos ([Gollisch y Meister 2008](https://resolver.caltech.edu/CaltechAUTHORS:20170405-064514516)) |
| Presentación de imágenes estáticas, una por vez, con reinicio de estado | S | El cerebro recibe un flujo continuo y activo |
| Pasos de tiempo discretos de 1 ms, aritmética IEEE, azar Philox | S | Implementación |
| Sonda ridge para evaluar las capas | S | Instrumento de medición, no forma parte de la red |

**Recuento:** de los 23 mecanismos, 9 son B, 10 son A (uno de ellos marcado como hipótesis), 1
es I y 3 son S. En la línea de base, 4 de 37 eran biológicos. El único mecanismo de clase I, la
enseñanza por etiquetas en la salida, no está en el cerebro en tasas: su enseñanza es el próximo
símbolo, y su tercer factor es la compuerta de necesidad. Las ausencias respecto de la
[arquitectura objetivo](#42-arquitectura-objetivo) son el tálamo, el hipocampo, los ganglios
basales y el cerebelo; según el [plan por etapas](02-principios.md#25-plan-de-investigación-por-etapas), el
hipocampo corresponde a la etapa 5 y el resto a la 6.

### 4.5 Línea de base: Cortex y Thinker

La línea de base es la primera generación del repositorio. Queda como vara de comparación: no se
desarrolla más, sus resultados están en [6.5](06a-resultados-6.1-a-6.18.md#65-línea-de-base-percepción-y-razonamiento) y
[6.6](06a-resultados-6.1-a-6.18.md#66-poda-por-ablación) y su comparación con referencias publicadas en
[9.2](09-comparacion-externa.md#92-línea-de-base-batería-de-comparación). Dentro de la línea de base, una pieza nueva
reemplazaba a una vieja solo cuando le ganaba en la batería de estabilidad.

```mermaid
flowchart LR
    X["Dato crudo<br/>imagen · audio · texto · sensores"] --> E["Encoder<br/>un spike por aferente<br/>(más fuerte = más temprano)"]
    E --> A1["Área sensorial 1<br/>L4: diccionario elástico<br/>L2/3: k-WTA + pooling<br/>readout local de error"]
    A1 --> A2["Área sensorial 2 … n"]
    E --> M["Memoria asociativa<br/>neuronas TTFS de fan-in acotado<br/>neurogénesis · poda · consolidación<br/>huella episódica"]
    A1 --> P["Proyección directa (L5)<br/>regla de 3 factores"]
    A2 --> P
    M --> AR(("Árbitro"))
    P --> AR
    A1 --> AR
    AR --> T["Thinker<br/>espacio de trabajo · memoria rápida<br/>registros · actor-crítico TD(λ)"]
    T --> O(("Respuesta"))
    M -. "repaso dirigido<br/>a la confusión" .-> P
    O -. "error o recompensa" .-> T
    T -. "crédito simbólico<br/>(qué símbolo explicaría el error)" .-> AR
```

Red de spikes **bio-elástica**: crea y elimina neuronas según lo que recibe, nunca deja de aprender
y el mismo núcleo procesa imagen, voz, texto o sensores; solo cambia el encoder. Sobre la
percepción corre el **Thinker**, un lazo de razonamiento sobre símbolos con memoria rápida,
registros y aprendizaje por refuerzo. Implementación en NumPy, con SciPy para el encoder de imagen.

**Correspondencia entre cerebro y código.** La columna «Estado» está corregida con respecto a la
versión anterior de esta tabla, que daba como opciones apagadas mecanismos que hoy están
encendidos o borrados.

| Cerebro | En el código | Estado |
|---|---|---|
| Retina, cóclea, tálamo | `encoders.py`: código de latencia | hecho |
| Corteza sensorial, lámina 4 | `FeatureArea`: diccionario elástico de rasgos locales | hecho |
| Láminas 2/3: inhibición lateral, salida al área siguiente | k-WTA + pooling en `FeatureArea` | hecho |
| Error local por área | readout de 3 factores por área, estilo Nøkland | hecho |
| Lámina 5: salida hacia la decisión | `Cortex.proj` | hecho |
| Hipocampo: memoria rápida, y repaso | `BioElasticNet` + huella episódica + repaso dirigido | hecho |
| Dopamina: error de predicción de recompensa | TD(λ) con trazas en el Thinker; tercer factor en la percepción | hecho |
| Corteza prefrontal: memoria de trabajo | registros del Thinker, aprendidos en retrospectiva | hecho |
| Ligadura rápida tipo cabeza de inducción | `FastMemory`, por eventos y conjuntiva | hecho |
| Láminas 6 y 1: predicción descendente | `predictive` de `FeatureArea`, `feedback` de `Cortex` | opción apagada; no hace que la profundidad sume |
| Cingulado anterior: detección del propio error; ACh/NE | `Cortex.signals()`, `metacog` en `metacog.py`, fiabilidad por símbolo `SymbolReliability` en `posterior.py` | `metacog`: opción medida; `SymbolReliability`: por defecto en la suma con imágenes |
| Reconsolidación, esquemas, causas latentes | almacén con cuota pareja por clase y `reassign` en `BioElasticNet`; el resto, opciones de `Cortex`, `BioElasticNet` y `Readout` | almacén y `reassign` por defecto; el resto, opción medida |
| Consolidación en sueño | `bioelastic/sueno.py`: funciones; ya no están en `Cortex` | borrado de la red el 2026-12-11, ver [6.3](06a-resultados-6.1-a-6.18.md#63-sueño) |
| Aprender a aprender: prefrontal como meta-RL | `prev_io` del Thinker, `MetaThinker` | `prev_io` por defecto con franja por consigna; Harlow con símbolos da 0.0 en la red única, ver [6.5.4](06a-resultados-6.1-a-6.18.md#654-aprender-a-aprender) |
| Mapa cognitivo recorrible en ambos sentidos | `back` del Thinker | por defecto con franja por consigna; ya no daña la transitiva |
| Prefrontal: conjuntos de tareas y causa latente de cada regla | `task_sets` del Thinker, `tasksets.py` | **borrado** por la regla de red única: con todo encendido fallaba |
| Estructura del mapa separada de lo sensorial: entorrinal | `cogmap` del Thinker, `cogmap.py` | por defecto con franja por consigna; ninguna prueba rápida lo usa |
| Dopamina, serotonina, acetilcolina y noradrenalina como meta-parámetros | `modulators` del Thinker, `modulators.py` | **borrado** por la regla de red única |
| Cerebelo: 69 de los 86 mil millones de neuronas | — | no modelado |

**Mecanismos encendidos en la red por defecto** desde a182324, con su efecto medido:

- **`center=0.001`:** lecturas centradas, con la media estimada en línea. Corrige la fuga entre
  dígitos de la lectura lineal sobre un código de V1 todo positivo.
- **`ace`:** competencia entre las clases presentes, con ventana 200. Baja el olvido en Split-MNIST,
  Split-Fashion, CD y chainF.
- **`serial` con imitación de la trayectoria entera:** se activa por episodio, sobre oraciones
  leídas. En mini-SCAN, no vistos 0.998 ± 0.002 contra 0.848 paso a paso.
- **Juicio y COPIAR:** crédito del juicio por contenido, y el actor por TD fuera de lo serial.
- **`nonneg` en V2:** proyecta el diccionario a pesos ≥ 0. Saca a V2 de cero en CIFAR-10, con sonda
  0.5735 contra 0.0005 y V1 en 0.6205.
- **Thinker:** `max_steps=10` y `budget=128`. La batería del Thinker da idéntico semilla por semilla.
- **Crédito del conocimiento:** EMITIR justo después de HABLAR se acredita como DECIR. En la semilla
  3, en orden inverso, C0 pasa de 0.61 a 1.00 y C4 de 0.06 a 1.00.
- **Demostraciones del episodio:** `recordar@r` toma de la memoria episódica el significado de una
  palabra nueva, y pesos rápidos del control imitan las demostraciones y se borran al cerrar el
  episodio. Resultados en [6.5.2](06a-resultados-6.1-a-6.18.md#652-razonamiento-sobre-símbolos).
- **Repaso también al observar** (`Cortex.observe`): lo nombrado se recodifica con el V1 actual.
- **El almacén no escribe pseudoetiquetas duras** (`store_inferred=False`).
- **Thinker como orquesta:** `prev_io`, `back`, `cogmap` y el juicio quedan encendidos, cada uno con
  una compuerta por consigna que nace cerrada. Se basa en Miller y Cohen 2001, PBWM de O'Reilly y
  Frank 2006 y CompoNet de 2024. Cada compuerta se abre solo cuando el mecanismo explica errores
  que la consigna no explica sin él; con todas cerradas, la red es idéntica a la red sin
  mecanismos. Incluye el mantenimiento por dependencias, como en Doyle 1979: cada afirmación guarda
  las consultas que la sostienen y se retira si alguna cambia.
- **Almacén con cuota pareja por clase y reconsolidación por causa común:** `encoding="balanced"`
  más `reassign`, según CBRS de Chrysakis y Moens 2020 y Gershman et al. 2017.
- **Una sola configuración del Thinker**, la de `Thinker()`, con memoria, habla interna y juicio
  por defecto; ver [6.5.11](06a-resultados-6.1-a-6.18.md#6511-estabilización-de-la-línea-de-base).
- **`SymbolReliability`**, fiabilidad por símbolo en la suma con imágenes, y **`Cortex._calibrate`**,
  votos pesados por fiabilidad.

**Auditoría de la línea de base (main 58ddf63).** La pregunta fue si el diagrama en bloques de la
red corresponde, en esencia, al cerebro humano. No corresponde.

- **Origen de los mecanismos.** De los 37 mecanismos encendidos por defecto:
  - 4 son biológicos con respaldo, y ninguno sin reservas;
  - 10 son análogos funcionales: resuelven el problema del cerebro con otro método;
  - 16 son algoritmos de ingeniería sin correlato: mantenimiento de dependencias (Doyle 1979),
    Dawid-Skene, árbitro, búsqueda en heap, reglas de crédito simbólicas;
  - 7 se agregaron para pasar una prueba concreta.
- **Razonamiento.** Todo el que funciona sale de esos 23 mecanismos de ingeniería o de prueba.
- **Código.** El 74 % del núcleo es maquinaria especializada y el 26 % es sustrato genérico.
  Solo `thinker.py` supera a todo el sustrato junto. En el cerebro la proporción es la inversa.
- **«Red única».** No es un solo objeto: cada experimento une las piezas por su cuenta.
- **Falta lo esencial:** microcircuito repetido con recurrencia, tálamo, ganglios basales como
  compuerta, cerebelo, dendritas activas, tipos de inhibición y tiempo interno.
- **Inversión.** La red aprende creando neuronas, cuando la corteza adulta no crea neuronas: cambia
  sinapsis.

Conclusión: la línea de base es un programa con partes que aprenden, no un cerebro. Agregar una
caja por cada falla lleva a una colección de soluciones, no a un principio.

### 4.6 La vida entera en Rust

La vida de la red en tasas (cerebro, señales internas, sueño y mundos) corre también en Rust, en `nucleo/tasas/`. La referencia sigue siendo
Python: el núcleo da **los mismos números bit a bit**, y lo que no tiene da un error y no un número distinto. Metadato: 2026-12-27.

**Dónde se va el tiempo.** En Python, una vida cuesta de 0.5 a 1 ms de CPU por paso (perfil de 6 000 pasos en Pong, CartPole y W4). La red es chica
(2 624 sinapsis en CartPole) y casi todo ese tiempo es el costo fijo de unas 230 llamadas cortas a NumPy por paso, no la aritmética. En los bancos
externos (784 entradas, lotes de 10 a 64) es al revés: domina la aritmética de matrices.

**Diseño.**

- **Una vida es una estructura cerrada.** No comparte nada con otra, así que muchas corren a la vez, una por hilo.
- **Sin reservas de memoria en el cálculo.** Solo reserva lo que se guarda: episodios del juego y recuerdos del hipocampo. En MountainCar, menos de una reserva
  cada 20 pasos (test).
- **Pesos contiguos.** Los de todas las capas van en un arreglo por clase, y una tabla de desplazamientos (`Forma`) dice dónde empieza cada
  capa, para cualquier cantidad y tamaño de capas. Un lote de vidas en la placa es una dimensión más de esos arreglos.
- **Precisión.** Hoy cada cuenta usa la de la referencia: pesos en 32 bits; actor, crítico, trazas y modos en 64. Elegirla queda para la placa.

**Cómo se logra la igualdad.** El azar de NumPy está reescrito número por número. Los productos siguen el orden de sumas de los núcleos Haswell de OpenBLAS. exp,
tanh y arcotangente son los lazos del propio NumPy, llamados por puntero. El empate en el borde de las k mayores del giro dentado, que ocurre una vez cada
muchos miles de eventos, se le pregunta a NumPy.

**Fidelidad, por mundo.** «Guardadas» son vidas que ya había medido Python, rehechas enteras.

| Mundo o banco | Guardadas, iguales | Comparado paso a paso, con todos los pesos |
|---|---|---|
| Pong, también el que evoluciona (150 000 pasos) | 180 de 180; 90 con sueño | vidas cortas |
| CartPole (50 000) | 40 de 40 | 60 000 pasos |
| MountainCar (100 000) | 20 de 20 | vidas cortas |
| Acrobot (200 000) | 30 de 30 | 9 000 pasos |
| atrapar | sin comparar | 3 000 pasos |
| Vida de desafíos, con suficiencia y ramas | 294 de 294 | seis condiciones en guiones cortos |
| W4 | ver abajo | 16 vidas, 7 de 30 000 pasos |
| Transferencia entre juegos | — | 9 pruebas acortadas |
| Corteza profunda dentro del cerebro | — | 8 vidas, una de 30 000 pasos |
| Bancos de capas: árbol, habla y cifras | 147 de 147 | 19 condiciones por banco |
| Bancos con tiempo: relato y ventanas | — | 2 corridas enteras y 8 cortas |
| Capas de campo local y lotes | — | 2 corridas enteras de CIFAR y una acortada; 56 combinaciones cortas de red, regla y lote |
| Bancos externos | — | smnist_mir entero con sueño; los otros dos, acortados |

**Condiciones de uso.** La igualdad vale con `OPENBLAS_CORETYPE=Haswell` y `OPENBLAS_NUM_THREADS=1`, puestos antes de arrancar Python. Otro orden de sumas cambia los
últimos bits, y con ellos la vida. El núcleo compara sus productos con los de NumPy y SciPy la primera vez, en menos de un segundo, y si difieren da
`OrdenDistinto`. En los bancos externos no hace falta: ahí los productos los hace el OpenBLAS de ese mismo proceso.

**Vidas guardadas que Haswell no reproduce.** Ni la referencia en Python ni el núcleo repiten las de W4 de `results/` que se probaron (0 de 544 de la décima prueba) ni las 20 del default de
Breakout en `results/curiosidad`. Con `OPENBLAS_CORETYPE=SkylakeX`, Python sí repitió las que se probaron: una de W4 entera y 12 000 pasos de una de Breakout. Se midieron con otro orden de sumas. Las
conclusiones no cambian, porque cada comparación se hizo dentro de un mismo entorno; lo que no se puede es mezclar esas vidas, semilla por semilla, con vidas nuevas.

**Velocidad.** CPU por paso, una semilla, con la máquina ocupada por otras mediciones. Python, 6 000 pasos; Rust, la vida entera.

| Mundo | Python, µs | Rust, µs | Veces |
|---|---|---|---|
| Pong | 570 | 9.7 | 59 |
| CartPole | 718 | 6.5 | 110 |
| MountainCar | 748 | 13.3 | 56 |
| Acrobot | 822 | 12.3 | 67 |
| atrapar | 591 | 3.3 | 178 |

- **W4 y desafíos.** Una vida de W4 de 30 000 pasos, 0.30 s contra 29; una vida de desafíos (secuencia), 1.2 s contra 79.
- **Bancos de capas.** De 7 a 45 veces en tramos cortos, según la condición; 28 y 15 en las dos corridas enteras con tiempo.
- **Capas de campo local, por lotes de 10 imágenes.** De 1.7 a 2.8 veces, porque manda OpenBLAS; de a una muestra, de 3 a 11. Aprender las 45 000 imágenes de CIFAR
  pasa de 9.0 a 3.9 s con tres capas y de 5.2 a 2.6 s con una ancha.
- **Bancos externos.** Solo de 1.1 a 1.5 veces. OpenBLAS ya corre ahí cerca del máximo del procesador, y con sus núcleos de 512 bits cada producto gana a lo sumo 1.4 veces.
- **Dos vidas a la vez.** El CPU por vida no sube (diferencia máxima, 3 %). La ganancia en tiempo de reloj no se pudo medir: con los 2 procesadores ocupados por
  otros procesos, dos hilos y uno tardan lo mismo.

**Uso.** `BIOELASTIC_NUCLEO=1` activa el núcleo en `exp_desafios.py`, `exp_necesidad.py`, `exp_transferencia.py` y `exp_externo.py`; con una pieza que el núcleo no
tiene, los tres primeros avisan y siguen en Python. La primera vez compila con cargo.

```python
from bioelastic.mundo import nucleo
r = nucleo.vida("pong", semilla=7000, pasos=50_000)                       # lo que devuelve pong.jugar, más la cuenta del cerebro
R = nucleo.vidas([nucleo.pedido("carro", s, 50_000) for s in range(20)], hilos=2)
```

`exacto=False` usa las funciones propias del núcleo y no llama a NumPy. Es otra vida, equivalente en distribución (abajo, «Muchas vidas juntas»).

**Lo que no tiene.** En el cerebro: consolidación en la sinapsis, sueño acotado o con restitución, capa rala, proyección, grupos prospectivos, curiosidad, repaso
despierto, tercer factor, compuerta de la acción y modo de bajo consumo. En W4: memoria de largo plazo, parásitos, reproducción y lugares. En los bancos de capas, con campo local o por
lotes: velocidad por modo, capa de abajo, vueltas, control y estado que viene. No calcula el cambio sináptico por muestra del sueño, que es descriptivo.

**Muchas vidas juntas (el lote).** En `nucleo/lote/`, un motor en C++ hace avanzar a la vez muchas vidas que solo difieren en la semilla. La misma fuente compila para
CPU, donde 16 vidas van en los registros, y para una placa de NVIDIA, donde cada hilo es una vida y los datos de 64 van entretejidos. Las vidas nacen y se resumen en
Rust, con el código de siempre. Cubre los cinco juegos con el default 0.3.0 y con la candidata 0.4.0 (vuelta que aprende, exploración corregida y tasa 0.1), el sueño, los modos y
la corteza profunda.

*Fidelidad.* La placa se valida en eslabones:

| Eslabón | Comparación | Resultado |
|---|---|---|
| Python y núcleo exacto | bit a bit | igual (tabla de arriba) |
| Núcleo exacto y funciones propias (`exacto=False`) | en distribución | equivalente en 38 de 38 medidas |
| Funciones propias y lote | bit a bit | igual en todas las vidas probadas; las más largas, de 60 000 pasos y con 58 680 repasos |
| Lote y camino de la placa, un hilo por vida, corrido en CPU | bit a bit | igual en los mismos casos, más cortos |
| Lote en CPU y placa real | bit a bit | **sin medir**: falta la placa |

El código intermedio para la placa ya sale con clang: no llama a ninguna biblioteca, todas sus operaciones redondean según IEEE y cada multiplicación con suma fusionada
está escrita. Falta compilarlo con `nvcc`.

La 0.4.0 da lo mismo, bit a bit, en los cinco juegos: 16 vidas por juego de 15 000 a 50 000 pasos, con 52 120 repasos en CartPole, y vidas más cortas por el camino de la placa.

*Equivalencia en distribución.* Medida solo con el default 0.3.0; con la 0.4.0 falta. 192 vidas por brazo y por juego, con las mismas semillas; 50 000 pasos en Pong y CartPole y 30 000 en los demás; default. Nueve medidas: rendimiento
final, episodios, spikes, sinapsis, repasos, eventos, recuerdos, alarmas y energía. Criterio fijado antes: el IC 95 % de la diferencia media tiene que caber en ±0.25 desvíos entre
semillas.

| Brazo | Dentro del margen | La que más se aleja |
|---|---|---|
| Funciones propias, contra el exacto | 38 de 38 | 0.09 desvíos |
| Todo en 32 bits, contra el exacto | 38 de 38 | 0.17 (alarmas de CartPole, 12.9 contra 13.6; su IC no incluye el cero) |
| Giro dentado común a cada 16 vidas, contra el propio | 32 de 38 | 0.33 (aciertos de Pong, 0.965 contra 0.959) |

Siete de las 45 no varían entre semillas y no se cuentan. En MountainCar ninguna vida llega a la cima, así que ahí la prueba no dice nada del aprendizaje. El giro común no
mostró un daño claro, pero tampoco quedó demostrado que sea equivalente: es una opción apagada (`semilla_giro` en el sueño). Su intervalo sale de 12 giros distintos.

*Velocidad en CPU.* Un hilo, µs de CPU por paso, mínimo de 5 rondas turnadas con la máquina ocupada. Entre paréntesis, la mediana del cociente contra la vida suelta.

| Mundo | Suelta | Lote | Lote, giro común | Lote de 32 bits, giro común |
|---|---|---|---|---|
| Pong | 4.3 | 4.9 (0.88) | 4.6 (0.95) | 3.9 (1.05) |
| CartPole | 7.4 | 10.8 (0.67) | 7.1 (1.02) | 7.1 (1.02) |
| MountainCar | 10.5 | 18.0 (0.59) | 10.6 (1.00) | 9.1 (1.15) |
| Acrobot | 8.4 | 10.3 (0.82) | 6.9 (1.21) | 6.7 (1.29) |
| atrapar | 4.9 | 5.4 (0.91) | 4.8 (1.06) | 4.1 (1.21) |

**En este procesador el lote no conviene**: con el giro propio rinde menos que las vidas sueltas. El giro ocupa de 94 a 172 KB por vida, y 16 juntos, de 1.5 a 2.8 MB, contra 2 MB de caché. El lote es
para la placa. Aparte, el giro de las vidas sueltas pasó a registros de 512 bits: las vidas son las mismas y, contra la versión anterior turnándose, cuestan de 1.2 a 1.3 veces menos, salvo
en MountainCar, donde da igual. La tabla de velocidad contra Python es de antes de ese cambio.

*Hasta dónde llega, y por qué no sigue.* **El lote queda en la 0.4.0.** Lo que vino después (suficiencia, ramas, `soltar`, marco, horizonte, rastro y repaso despierto) lo rechaza con un error,
y no se va a portar. Metadato: 2026-12-31. Hay dos preguntas distintas, y el lote no es el mejor camino para ninguna:

- **Muchas vidas de redes chicas.** En CPU no gana (tabla de arriba). En una placa, la cota de más abajo equivale a entre 50 y 120 hilos de CPU, y lo real será menos: las piezas nuevas son
  decisiones y listas distintas en cada vida, que es lo que peor lleva una placa. Una máquina con muchos núcleos corre la red vigente con el código que ya existe.
- **Una red grande.** Cada hilo de la placa lleva una vida entera, así que una red de miles de unidades correría en un solo hilo. Hace falta repartir una red entre los hilos: es otro motor, el de más abajo.

*Cuánto cuesta crecer, en CPU.* µs de CPU por paso de CartPole, un hilo, dos ocultas iguales, `exacto=False`, una corrida por tamaño con la máquina ocupada. «Sola»: sin modos, sueño, ramas ni suficiencia.

| Unidades por capa | 32 | 64 | 128 | 256 | 512 | 960 |
|---|---|---|---|---|---|---|
| 0.7.0 entera | 15 | 24 | 68 | 270 | 1 235 | sin medir |
| Sola | 2 | 6 | 46 | 206 | 953 | 2 211 |

El núcleo admite capas de cualquier tamaño. Hasta 319 entradas en el producto de matrices, 2 047 en 64 bits y 4 095 en 32, da lo mismo que NumPy bit a bit; más allá, OpenBLAS parte la cuenta en bloques y la diferencia es
de redondeo (test con dos ocultas de 600). Los modos son un cuarto de la entrada de cada capa, y su cuenta crece con el cubo del tamaño; `modos_tope` les pone un máximo, apagado en la red vigente.

**Una red grande (`nucleo/grande/`).** Lo que crece con el cuadrado de las unidades queda detrás de cuatro operaciones: propagar, aprender de un símbolo, copiar la red a un lugar y traer los pesos. Lo demás (actor,
crítico, marco, suficiencia, ramas, hipocampo, mundo) sigue en Rust y en la CPU, con el código de siempre: son pocas cuentas y muchas decisiones. El algoritmo está escrito una sola vez en C++ (`grande.h`) sobre unas pocas
cuentas de matrices, que pone `cpu.cpp` con lazos y `placa.cu` con cuBLAS y núcleos propios. Todo va en 32 bits. Metadato: 2026-12-31. Se pide con `nucleo.con_motor(pedido)`. Lleva la red vigente; lo que no lleva
(anticipar lo que viene, el olvido de los pesos, sacarle piezas a la corteza) da un error.

*Fidelidad.* No es bit a bit: coincide salvo el redondeo. En CartPole, 1 500 pasos con los mismos actos y, en 9 de 12 vidas, pesos que difieren en unas 2 millonésimas; 20 000 pasos con 460 repasos y los mismos actos. Con otro procesador o compilador puede cambiar un acto, y desde ahí la vida: los tests comparan solo el comienzo. En 3 de 12 vidas, todas
con tres ocultas, la diferencia llegó a entre 5 y 60 cienmilésimas: el mismo motor compilado en 64 bits (`-DGR_64`) se separa otro tanto en la que se probó, así que es la vida la que agranda el redondeo. Falta la equivalencia en distribución, con muchas vidas enteras.

*Velocidad.* µs de CPU por paso de CartPole, red entera, un hilo, una corrida por tamaño con la máquina ocupada:

| Unidades por capa | 32 | 128 | 256 | 512 | 1 024 | 2 048 |
|---|---|---|---|---|---|---|
| Núcleo | 19 | 65 | 258 | 1 235 | 8 049 | sin medir |
| Motor grande en CPU | 16 | 33 | 74 | 308 | 1 360 | 9 989 |
| Motor grande en CPU, 9 modos por capa | 15 | 29 | 55 | 180 | 654 | 2 339 |

*Desde dónde conviene una placa: una cuenta, no una medición.* Un paso que aprende, con dos ocultas, son unos 50 lanzamientos y 4 viajes de datos. Cada lanzamiento cuesta de [cerca de
3 µs](https://forums.developer.nvidia.com/t/too-much-time-for-kernel-launch-latency/233645/3) a [unos 5](https://forums.developer.nvidia.com/t/cuda-graphs-impact/189554): el piso es de 200 a 300 µs con cualquier tamaño. Contra un hilo
de CPU, con 9 modos, da empate entre 512 y 700 unidades por capa, de 2 a 3 veces en 1 024 y de 7 a 10 en 2 048. Hasta unas 1 000 unidades alcanza la CPU.

La versión de la placa compila con clang, las dos mitades (`comprobar_placa.sh`); no corrió en ninguna placa. Falta también que varias semillas compartan cada lanzamiento.

*Lo que no corre por lotes.* El lote lo rechaza con un error. El tamaño es una estimación, a partir de lo que ocupa cada pieza en Rust.

| Pieza | Qué falta | Tamaño estimado | Costo por vida en la placa |
|---|---|---|---|
| `soltar` | dos medias de lo ganado y lo perdido y un término en el actor | 30 líneas | casi nulo |
| Marco propio (`marco`) | la coordenada de cada línea y tres rasgos más en la lectura | 80 líneas | de 2 a 4 KB; la lectura crece en tres columnas |
| Retomar una vida empezada | meter en el lote un hipocampo con recuerdos; hoy solo entran recién nacidas | 120 líneas en Rust, nada en el motor | ninguno |
| Suficiencia y ramas | la prueba de los fallos, guardar y abrir ramas, los casos y la práctica | 800 líneas, casi todas de vida en vida | con 8 ramas de la acción, de 21 a 38 KB; en toda la red, de 112 a 198 |
| Vida de desafíos | el guion, el ojo común y que cada vida esté en un juego distinto, porque pasan de fase a destiempo. Los exámenes pueden seguir en Rust si una vida se puede sacar a mitad de camino | 400 líneas, y lo de retomar; con ramas, también lo suyo | los hilos de un grupo se separan mientras juegan juegos distintos |
| W4 | el mundo y el agente enteros: ínsula, Pavlov, reflejos, apuesta y crianza | 900 líneas | las vidas terminan en momentos distintos: hay que reponer las que mueren o desperdiciar su lugar |

Los bancos de capas y los externos no son vidas: necesitan su propio motor.

**La placa, cuando esté.** `python experiments/medir_lote.py --motor placa` compila con `nvcc`, comprueba en cada juego que las vidas sean iguales a las de CPU, se detiene si no lo son y mide
pasos por segundo según la cantidad de vidas, en 64 y en 32 bits, con giro propio y común. `--cerebro` cambia la configuración. Con `--motor cpu` corre el mismo recorrido como ensayo.

- **Memoria.** De 0.8 a 1.9 MB por vida de 50 000 pasos, según el juego: en 32 GB entran más de 16 000 vidas.
- **Placa.** Una de NVIDIA con mucha memoria y ancho de banda. De referencia, la [RTX 5090](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5090.html): 32 GB y
  [1 792 GB/s](https://www.tomshardware.com/uk/tag/rtx-5090). Las placas de consumo son lentas en 64 bits; por eso importa que los 32 bits sean equivalentes.
- **Ganancia esperada: una cota, no una medición.** Un paso con aprendizaje mueve del orden de 150 KB, y dos tercios son el giro dentado. A 1 792 GB/s son unos 12 millones de pasos por
  segundo entre todas las vidas, contra 100 000 a 230 000 de un hilo de CPU: de 50 a 120 veces un hilo. Lo real será menor. Compartir el giro bajaría el tráfico a un tercio; antes hay que
  medirlo con más giros.

Tests en `tests/test_nucleo_tasas.py`, `tests/test_nucleo_lote.py`, `tests/test_nucleo_grande.py`, `tests/test_nucleo_locales.py`, `tests/test_nucleo_capas.py` y `tests/test_nucleo_externo.py`. Licencias de lo que se reescribió, en `nucleo/tasas/LICENCIAS.md`. Breakout
se deja en Python: usa el paquete MinAtar, con licencia GPL, y reescribir sus reglas acá podía arrastrar esa licencia al núcleo.

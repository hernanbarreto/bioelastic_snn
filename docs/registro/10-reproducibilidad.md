[Registro experimental](README.md) · Reproducibilidad, comandos y ramas

## 10. Reproducibilidad y uso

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

### 10.2 Comandos de la línea de base

```bash
# composición (escalón E), en main (opción serial)
python3 -I experiments/exp_composicion.py scan_imitate      # imitación en validación (cambiar gains)
python3 -I experiments/exp_composicion.py mini              # mini-SCAN, 3 semillas
python3 -I experiments/exp_composicion.py scan_exp1         # curva 1-2-4-8 %; toca el test una vez
# anclas (escalón B)
python3 experiments/exp_integration3.py f1a --seed S --variante 10 --val --ep 16000 --skip-existing   # S = 0, 1, 2; después sin --val
# consolidación (escalón D)
cd experiments && for ph in f7b f7x f7s f7k f7c f6cap0; do python3 exp_consolidation.py $ph; done
# jerarquía (escalón C): techo con más semillas y diagnóstico del V2 de CIFAR-10
cd experiments && python3 exp_predictive.py ceiling fashion --seeds 1,2 --val 2000 --tag f7f --views 2
cd experiments && python3 exp_predictive.py run cifar10 --depths 3 --seeds 0 --train 45000 --val 2000 --test 0 --perturb 0 --tag f7g
# batería: lenguaje con el tope triple e informe
python3 experiments/exp_battery.py correr --commit 80a7870 --pruebas blimp__curva_escalado_tope_triple --minutos 100 --skip-existing
python3 experiments/exp_battery.py informe --commit <sha de main>
```

Comandos de la batería de estabilidad, la poda y el mundo:

```bash
python3 -I experiments/exp_estabilidad.py ...              # modos rapido y completo; comparar
python3 -I experiments/poda.py listar
python3 -I experiments/poda.py correr [--ablaciones a,b] [--base 1f1680d] [--minutos 110]
python3 -I experiments/poda.py informe [--base 1f1680d]
experiments/lanzar_fase4.sh 0 1 100 f4r                     # mundo, fase 4 reducida
```

### 10.3 Ramas

| Rama | Contenido | Estado |
|---|---|---|
| `main` (= `master` y `v0.3-dev`, versión 0.5.0) | cerebro en tasas en el mundo digital (etapa 4), banco de conjunciones, núcleo en spikes en Rust, línea de base con su batería, piezas del sueño | integración |
| `agent/capas` | capas con la vuelta del error que aprende | en medición |
| `agent/buen-camino` y `agent/caida` | saber si va por buen camino: horizonte aprendido y repaso del camino; el azar que baja y el examen final ([6.37](06c-resultados-6.36-a-6.43.md#637-capas-que-pagan-la-vuelta-del-error-que-aprende)) | en medición |
| `agent/desafios` | la vida de desafíos y recordar antes de aprender ([6.36](06c-resultados-6.36-a-6.43.md#636-una-vida-de-desafíos-olvidar-descansar-y-recordar-antes-de-aprender)) | fusionada |
| `agent/convivencia` y `agent/restituir` | ramas solo en la acción con el sueño encendido; sueño que restituye la actividad de las ocultas | en medición |
| `agent/necesaria` | qué funciones del default hacen falta (regla 11; [6.38](06c-resultados-6.36-a-6.43.md#638-qué-es-necesario-auditoría-del-default)) | medida: cuatro piezas sobran solas; juntas no, por los sesgos y porque con la reserva llena acertar casi no premia |
| `agent/dendritas` | neurona de dos compartimentos, etapas 1 a 3 y fase 4 (LPL) | fusionada, 417bd6a; etapa 3 cerrada en su forma supervisada |
| `agent/mundo` | mundo digital, fases 1 a 4 | fases 1 a 3d y f4r fusionadas; fase 4b en pausa |
| `agent/necesidad` | etapa 4: necesidad 1, 2, 2t y 3 en el mundo digital; mundo de orden 2; banco de conjunciones | fusionada. El cerebro se borró tres veces por el criterio fijado (queda en e0155a0, 751393a y, en tasas, 492430a); necesidad 3 lo restituyó en tasas y es el cerebro por defecto |
| `agent/externo` | comparación externa ([9.1](09-comparacion-externa.md#91-comparación-externa)): bancos `pmnist_agem`, `pmnist_hlop` y `smnist_mir` | fusionada; ronda 1 medida |
| `agent/etapa5` | etapa 5, primera prueba: consolidación por marcado y captura ([6.7](06a-resultados-6.1-a-6.18.md#67-consolidación-por-marcado-y-captura-etapa-5-primera-prueba)) | fusionada; no cumplió y el mecanismo se borró (queda en bff7a9f) |
| `agent/etapa5b` | etapa 5, segunda prueba: proyección ortogonal hebbiana ([6.8](06a-resultados-6.1-a-6.18.md#68-proyección-ortogonal-hebbiana-etapa-5-segunda-prueba)) | fusionada; ganó en los bancos y W2 la rechazó; el borrado se revirtió por la regla 6 de 2.5 |
| `agent/modos` | prueba formal de la velocidad por modo local ([6.14](06a-resultados-6.1-a-6.18.md#614-velocidad-propia-por-modo-local-prueba-formal)) | fusionada; ganó en los bancos y en W4; pasó al default con el balance corregido por la auditoría |
| `agent/logodds` | prueba formal de la salida en log-odds ([6.12](06a-resultados-6.1-a-6.18.md#612-error-de-salida-en-el-dominio-log-odds-prueba-formal)) | fusionada; cumplió los cuatro criterios en W4 y pasó al default |
| `agent/dominios` | líneas exploratorias de cambio de dominio ([8.5](08-trabajo-en-curso.md#85-líneas-exploratorias-cambios-de-dominio)) | fusionada; nada pasó al default desde la exploración |
| `agent/etapa5e` | etapa 5, quinta prueba: mundo W5 de memoria de largo plazo ([6.11](06a-resultados-6.1-a-6.18.md#611-memoria-de-largo-plazo-w5-etapa-5-quinta-prueba)) | fusionada; W5 no pasó la validación; la proyección queda como candidata de bancos |
| `agent/etapa5d` | etapa 5, cuarta prueba: mundo W4 y proyección en W4 ([6.10](06a-resultados-6.1-a-6.18.md#610-un-mundo-en-el-que-la-inteligencia-paga-w4-etapa-5-cuarta-prueba)) | fusionada; W4 validado y mundo de evaluación; la proyección no cumple en W4 y sigue como candidata |
| `agent/etapa5c` | etapa 5, tercera prueba: proyección con necesidad y mundo W3 ([6.9](06a-resultados-6.1-a-6.18.md#69-proyección-con-necesidad-y-mundo-con-recurrencia-etapa-5-tercera-prueba)) | fusionada; gana en los bancos; W3 no pasó su validación; la proyección queda como candidata fuera del default |
| `agent/sueno5` | etapa 5, sexta prueba: sueño con repaso generativo ([6.13](06a-resultados-6.1-a-6.18.md#613-sueño-con-repaso-generativo-etapa-5-sexta-prueba)) | fusionada; gana en los tres bancos y queda como candidato fuera del default para el mundo W4 |
| `agent/sueno6` | etapa 5, octava prueba: sueño con salida en log-odds y sueño en W4 ([6.18](06a-resultados-6.1-a-6.18.md#618-sueño-con-salida-en-log-odds-y-sueño-en-w4-etapa-5-octava-prueba)) | fusionada; el criterio de los bancos no se cumple y W4 no pasa su control de validez; el sueño sigue como candidato |
| `agent/rala` | prueba formal de la capa rala fija en el cerebro ([6.20](06b-resultados-6.19-a-6.35.md#620-capa-rala-fija-en-el-cerebro-prueba-formal)) | fusionada; en W4 anticipa más y vive menos por la energía de la capa; no pasa al default y queda como candidata |
| `agent/velocidad` | velocidad de aprendizaje ([6.25](06b-resultados-6.19-a-6.35.md#625-velocidad-de-aprendizaje-repaso-despierto-y-tercer-factor-en-las-ocultas)): repaso despierto y tercer factor en las ocultas, con sus diagnósticos | fusionada; las dos piezas quedan como candidatas |
| `agent/progreso` | curiosidad por progreso y valor de lo desconocido ([6.29](06b-resultados-6.19-a-6.35.md#629-curiosidad-por-progreso-al-aprender-y-el-valor-de-lo-desconocido)); explorar en la elección ([6.33](06b-resultados-6.19-a-6.35.md#633-explorar-en-la-elección-y-no-en-el-aprendizaje)); silencio de la vida ([6.35](06b-resultados-6.19-a-6.35.md#635-el-silencio-de-la-vida-explorar-solo-cuando-nada-de-lo-que-pasa-enseña)) | el progreso no da señal; explorar en la elección queda como candidata y el silencio de la vida, con la cuenta de sustento, entra a la versión nueva |
| `agent/regulacion` | regulación ([6.24](06b-resultados-6.19-a-6.35.md#624-regulación-compuerta-de-la-acción-y-temperatura-por-la-tendencia)): compuerta de la acción y temperatura por la tendencia, con sus diagnósticos | fusionada; las dos piezas quedan como candidatas |
| `agent/bateria` | batería de juegos ([6.21](06b-resultados-6.19-a-6.35.md#621-batería-de-juegos-breakout-mountaincar-y-cartpole)): Breakout de MinAtar, MountainCar y CartPole, y la prueba de maestría de Breakout ([6.22](06b-resultados-6.19-a-6.35.md#622-breakout-prueba-de-maestría)) | fusionada; Breakout, MountainCar y CartPole medidos; maestría en curso |
| `agent/readme` | reescritura del README | fusionada |
| `agent/sueno` | sueño sobre CD, chainF, cambio de etiqueta y regla oculta | fusionada; el sueño se borró de `Cortex` |
| `agent/lenguaje` | banco de C, C++ y Rust | fusionada; ganó Rust por el puntaje fijado |
| `agent/rust-nucleo` | puerto a Rust del núcleo de dendritas, Philox, regla del `unsafe` | fusionada en `agent/corte-rust` |
| `agent/corte-rust` | corte a Rust del núcleo de dendritas | fusionada, 77eca36 |
| `agent/estabilidad7` | poda por ablación | fusionada; decisiones pendientes en [6.6](06a-resultados-6.1-a-6.18.md#66-poda-por-ablación) |
| `agent/estabilidad2-suma` | regresión de la suma con 3000 pares; `SymbolReliability` por defecto | fusionada |
| `agent/estabilidad2` | Thinker unificado | fusionada |
| `agent/estabilidad3` | tareas de elección: cinco reglas de crédito | fusionada |
| `agent/estabilidad4` | L3 con 3 anclas: `ChainRule` con compuerta y olvido | fusionada |
| `agent/estabilidad5` | votos pesados por fiabilidad, `Cortex._calibrate` | fusionada |
| `agent/continuo5-veredicto` | silencio de la causa vieja, be2dd05 | no pasa; borrado |
| `agent/jerarquia4` → `agent/estabilidad6` | área SoftHebb bio-elástica | **descartada** |
| `agent/posterior5` | `SymbolReliability`, d847460 | integrada por `agent/estabilidad2-suma` |
| `agent/continuo5` | `Cortex._calibrate` | integrada por `agent/estabilidad5` |
| `agent/composicion5` | composición; `prev_io` con P1 0.515, antes 0.072 | `prev_io` en main; pendiente volver a medir SCAN simple, add jump y length y el conflicto de la L1 entre SCAN y MLC; después, la inestabilidad de P1 entre semillas |
| `agent/orquesta3` | Thinker como orquesta | fusionada; matriz en 1.00 en las semillas 0-5; sigue abierta la tensión entre C5 y las cadenas, en las reglas del actor |
| `agent/composicion2` | b9cac3d: el modo serial de `agent/composicion` (89da0ae) portado a `main` como opción apagada, sin los cambios de F5; mini-SCAN da idéntico semilla por semilla | fusionada. Pendiente entonces: que el control fije lo que halla la búsqueda imitando la trayectoria entera alineada en retrospectiva, hecho con `serial` por defecto; después la curva del experimento 1 de SCAN con 3 semillas, MLC, add-jump y length, bAbI, y las regresiones de F5, `back` primero, en bloques en orden inverso |
| `integracion3` | 246cf9b | fusionada. Pendiente: tercer punto de presupuesto en la curva de anclas, 16 000 episodios; generalización por dígito antes de ligar, g/h ≫ 2, medido con `f0g`; una compuerta que solo deje aprender la regla con percepción confiable |
| `agent/consolidacion` | 276ff1b | fusionada. Pendiente: medir `ace` en el flujo de 200 000 pasos, en clases parecidas, en cadenas y en cambio de etiqueta, fases `f7b`, `f7x`, `f7s`, `f7k`, `f7c`; el punto de capacidad sin tope, `f6cap0` |
| `agent/predictivo` | 0a535bb | fusionada. Pendiente: **área recurrente de atención en lugar de V2 y V3**, aprobada, con criterios sonda ≥ V1 + 1 punto, red ≥ profundidad 2 + 0.5, 3 px en Fashion ≥ 56 % y latencia ≤ 2×; diagnosticar el V2 nulo en CIFAR-10 con 45k, **obsoleto** porque `nonneg` lo resolvió; que la poda libere rasgos viejos poco usados |
| `agent/medicion` | d77a60d | fusionada. Pendiente entonces: serie de lenguaje con el tope de neuronas triplicado, **hecha**, el criterio F no se cumple; pruebas de abejas con cifras verificadas, Howard 2018, Avarguès-Weber 2012 y Giurfa 2001 en el original; repetir la batería si cambia `bioelastic/` |
| `agent/razonamiento3` | 10eed10 | base de `agent/composicion`; se continúa en `agent/composicion` |

Las filas de la línea de base registran lo que quedó pendiente cuando se fusionaron; el estado
actual de esas líneas está en [8.4](08-trabajo-en-curso.md#84-líneas-de-la-línea-de-base-en-pausa).

### 10.4 Datos

Todos públicos, descargados de repositorios públicos la primera vez que se usan:
MNIST ([fgnt/mnist](https://github.com/fgnt/mnist)),
Fashion-MNIST ([zalandoresearch/fashion-mnist](https://github.com/zalandoresearch/fashion-mnist)),
CIFAR-10 (copia binaria en [NTU-ALComLab/IWLS2021](https://github.com/NTU-ALComLab/IWLS2021)),
Free Spoken Digit Dataset ([Jakobovski/free-spoken-digit-dataset](https://github.com/Jakobovski/free-spoken-digit-dataset)),
tiny-shakespeare ([karpathy/char-rnn](https://github.com/karpathy/char-rnn)).

Los datos externos de la batería no están versionados; las fuentes están en el docstring de
`experiments/exp_external.py` y en `experiments/battery/catalogo.json`:

- SCAN, MLC y bAbI, en `ext_data/`;
- AO-CHILDES, BLiMP, Omniglot y CIFAR-10H, en los datos de la batería.

### 10.5 Reproducción de la referencia (etapa 0)

La referencia inmutable es el commit 265ff0f, publicado como la rama `referencia-2026-12-11`.
`experiments/reproducir.py` extrae ese commit con `git archive` a
`ext_data/referencia/arbol_265ff0fd3ca7/`, sin `results/` y con `ext_data/cache` vacío: ningún
resultado ni caché guardados se reutilizan. Los valores registrados se leen del mismo commit con
`git show`, de modo que la comparación no depende del árbol de trabajo.

```bash
python3 -I experiments/reproducir.py correr --modo rapido      # menos de 30 min de CPU
python3 -I experiments/reproducir.py correr --modo completo    # unas 4 h de CPU, reanudable
python3 -I experiments/reproducir.py listar --modo completo    # condiciones, costo y estado
python3 -I experiments/reproducir.py informe --modo rapido     # compara lo ya medido
rm -rf results/referencia/crudo ext_data/referencia            # para volver a empezar de cero
```

- **Requisitos.** `data/` y `ext_data/` con los datos de [10.4](#104-datos); cargo, gcc, g++ y
  clang para el núcleo Rust y el banco de lenguajes.
- **Ejecución.** Cada condición (resultado, modelo y semilla) corre en su propio proceso con
  `nice -n 19` y un hilo. Lo terminado queda en `results/referencia/crudo/`, con su tiempo de
  CPU en `crudo/_costo/`, y se salta al volver a correr: tras un reinicio, la misma orden sigue
  donde quedó. `--minutos M` no empieza una condición que no entre en M minutos.
- **Salidas.** `results/referencia/entorno.json`: versiones de Python, numpy, scipy, BLAS, rustc,
  cargo y compiladores; CPU; banderas de compilación; semillas; origen, ruta, preprocesamiento y
  partición de validación de cada dataset, tomados del código, y sha256 de los archivos de datos.
  `results/referencia/resultados.json`: por cada número, el valor registrado, el reproducido, la
  tolerancia y si pasa.

**Tolerancias.**

- **Bit a bit**, con tolerancia 0, cuando el código del camino medido no cambió desde el registro:
  la semilla fija el orden de los datos y el azar, y todo corre con un hilo.
- **Desvío entre semillas** cuando el motor cambió desde el registro: los resultados de dendritas
  en spikes anteriores al corte a Rust ([4.3](04-arquitectura.md#43-núcleo-en-spikes-motor-rust-y-corte-de-comparabilidad)). Se compara
  la media sobre semillas con tolerancia 2 · s · √(1/n_rep + 1/n_reg), donde s es el desvío entre
  semillas registrado; es una cota de alrededor del 95 % para la diferencia de dos medias.

| Resultado | Registro en 265ff0f | Rápido | Completo | Tolerancia |
|---|---|---|---|---|
| Batería de estabilidad, todas las métricas salvo tiempos | `results/estabilidad/1f1680d36a92/rapido/`, la última batería registrada | `thinker_bateria` con 5 semillas; `sin_etiquetas`, `mini_scan`, `suma_mnist_3000` y `thinker_matriz_inverso` con la semilla 0 | las 13 pruebas del modo rápido de la batería, 5 semillas | bit a bit |
| Dendritas, fase 1: sonda por profundidad de la línea de base | `results/dendritas/fase1_s*.json` | semilla 0 | 5 semillas | bit a bit |
| XOR en spikes, regla de base con 1 y 3 capas y reservorio; meseta K 16 con T 100 | `f3par_*` y `hip_xor_grad16_gnorm_*`, motor C | 5 semillas | 5 semillas | desvío |
| XOR con 3 capas, T 400, control del corte a Rust | `results/corte_rust/` | 5 semillas, más el criterio de 2 a 4 resueltas | ídem | bit a bit |
| Fashion en spikes, una capa contra el reservorio ancho de 900 | `f3_spk_d1_*` y `f3_spk_wide_d3_*`, motor C | semilla 0 | 5 semillas | desvío; signo de la diferencia |
| bp en CIFAR-10 en grises con campos receptivos locales, 1 y 3 capas | `f4loc_cifar_gris_bp_*` | semilla 0 | 5 semillas y diferencia media, +3.98 | bit a bit |
| Mundo, fase 3d con el aprendiz final | `results/mundo/f3d_*` | 6 protocolos, 5 semillas, más el resumen de reglas | ídem | bit a bit, JSON completo |
| Banco de lenguajes, test de equivalencia, sin tiempos | 6.6: 271 tests | `bench/lenguaje/test_equivalencia.py` | ídem | igualdad exacta |

**Resultado del modo rápido**, en 2 CPU Xeon a 2.3 GHz, Python 3.13.18, numpy 2.5.3 y rustc 1.97.0:
26.1 min de CPU; 67 de 69 comparaciones pasan.

- **Bit a bit.** Fase 1, V1 / V2 / V3 de la semilla 0: 87.70 / 85.34 / 77.88. XOR con T 400 en
  Rust: las 5 semillas, con curva y crédito por capa; 4 de 5 resueltas. bp local, semilla 0: 42.14
  con 1 capa, 45.86 con 3 capas, +3.72. El mundo: los 30 registros y el resumen de reglas, con la
  fuente falsa que persiste en 1 de 5, el miedo generalizado en 1 de 4 y las muertes. Banco de
  lenguajes: 271 tests pasan y 126 se saltan por diseño. Batería: `sin_etiquetas`, `mini_scan`,
  `suma_mnist_3000`, `thinker_matriz_inverso` y las semillas 0, 1 y 3 de `thinker_bateria`.
- **Dentro del desvío**, con el motor Rust y Philox contra el registro del motor C:
  - XOR de base: 1 capa 5 de 5, igual que antes; 3 capas 0 de 5, media 0.65 contra 0.60; el
    reservorio 1 de 5, 0.70 contra 0.75.
  - Meseta con T 100: 1 capa 3 de 5, contra 4 de 5, media 0.921 contra 0.923; 3 capas 2 de 5,
    contra 1 de 5, media 0.823 contra 0.728. Los conteos cambian y las medias quedan dentro de la
    tolerancia.
  - Fashion, semilla 0: una capa 79.6 contra 79.8 ± 0.5; el reservorio ancho, 81.4 contra
    81.5 ± 0.3. La capa sigue perdiendo contra el reservorio.
- **No pasa.** `thinker_bateria` en las semillas 2 y 4: el borrado de `en_curso` (71fa3ec) cambió
  esas semillas después del registro. Está en el
  [registro de resultados negativos](07-resultados-negativos.md#7-registro-de-resultados-negativos). `en_curso` se restauró
  con la regla de piso asimétrica y se volvió a borrar con la simétrica
  ([5.2](05-metodos.md#52-regla-de-comparación)). El Thinker de main es otra vez el de 265ff0f, y la batería
  registrada vigente es la de 265ff0f, medida por el modo completo
  (`results/estabilidad_265ff0fd3ca7.md`).

**Resultado del modo completo**, en la misma máquina: 181.6 min de CPU; 128 de 131 comparaciones
pasan.

- **Bit a bit.** La batería rápida entera, 13 pruebas por 5 semillas, salvo `thinker_bateria` en
  las semillas 2 y 4: el borrado de `en_curso` no cambió ninguna otra de las 65 condiciones. Fase
  1, 5 semillas: 88.10 / 85.56 / 77.29, como en 6.1.1. bp local, 5 semillas: diferencia media +3.98,
  igual a la registrada.
- **Dentro del desvío.** Fashion en spikes, sonda de la capa de arriba: una capa 80.0 ± 0.6 contra
  79.8 ± 0.5; el reservorio ancho, 81.5 ± 0.2 contra 81.5 ± 0.3. La capa sigue perdiendo contra el
  reservorio. La precisión de salida del reservorio también pasa: 79.6 contra 80.0.
- **No pasa.** La precisión de salida de Fashion en spikes con una capa: 76.5 ± 1.5 contra
  77.0 ± 0.3, diferencia −0.52 con tolerancia 0.41. La caída viene de la semilla 3, 74.0 contra
  76.9 con el motor C, cuya sonda es normal, 79.5. Está en el
  [registro de resultados negativos](07-resultados-negativos.md#7-registro-de-resultados-negativos).

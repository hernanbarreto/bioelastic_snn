[Registro experimental](README.md) · Comparación con referencias publicadas

## 9. Comparación con referencias publicadas

### 9.1 Comparación externa

Criterios en `results/externo/criterios_comparacion_1.json`, preinscritos antes de calibrar
(d012577), con una enmienda antes de medir: la regla del borde de la grilla (fa5ee50).
Hiperparámetros fijados en las semillas piloto antes de medir (d7f047b). Banco en
`experiments/exp_externo.py`, tests en `tests/test_externo.py` y resumen en
`results/externo/resumen_1.json`. Es una medición: la red no cambió. Metadato: 2026-12-20.

**Qué se compara.** La red del proyecto en su mejor configuración vigente (`h3c`) es la red del
cerebro por defecto ([4.1](04-arquitectura.md#41-arquitectura-vigente-el-cerebro-en-tasas)): tasas de dos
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
| h3c con marcado y captura, c 1 (etapa 5, [6.7](06a-resultados-6.1-a-6.18.md#67-consolidación-por-marcado-y-captura-etapa-5-primera-prueba)) | 65.4 [62.4, 68.5] | 0.22 | 86.1 | 76.9 | 56 324 | 5 862 |
| **h3c con proyección ortogonal hebbiana, τ 0.70 (etapa 5, [6.8](06a-resultados-6.1-a-6.18.md#68-proyección-ortogonal-hebbiana-etapa-5-segunda-prueba))** | **74.3** [72.4, 76.2] | 0.17 | 90.0 | 77.9 | 42 059 | 3 954 |
| h3c con proyección y necesidad, τ 0.70 (etapa 5, [6.9](06a-resultados-6.1-a-6.18.md#69-proyección-con-necesidad-y-mundo-con-recurrencia-etapa-5-tercera-prueba); candidata fuera del default) | 73.1 [70.6, 75.7] | 0.18 | 90.0 | 77.5 | 42 959 | 3 939 |
| **h3c con sueño con repaso generativo, Θ 30, r 16 (etapa 5, [6.13](06a-resultados-6.1-a-6.18.md#613-sueño-con-repaso-generativo-etapa-5-sexta-prueba); candidata fuera del default)** | **80.9** [78.9, 82.8] | 0.04 | 81.6 | 70.9 | 50 394 | 5 062 |
| **h3c con salida en log-odds y sueño (etapa 5, [6.18](06a-resultados-6.1-a-6.18.md#618-sueño-con-salida-en-log-odds-y-sueño-en-w4-etapa-5-octava-prueba))** | **87.6** [87.4, 87.8] | 0.05 | 92.5 | 88.4 | 20 547 | 5 061 |
| `h3c_lo_vm`, el default hasta la 0.3.0, sin sueño, semillas 30 a 39 ([6.23](06b-resultados-6.19-a-6.35.md#623-sueño-por-necesidad-etapa-5-novena-prueba)) | 63.1 [62.3, 63.9] | 0.27 | 88.6 | 80.4 | 60 018 | 2 610 |
| **`h3c_lo_vm` con sueño por necesidad, θ_on 0.02, semillas 30 a 39 ([6.23](06b-resultados-6.19-a-6.35.md#623-sueño-por-necesidad-etapa-5-novena-prueba); candidato fuera del default)** | **80.9** [80.7, 81.2] | 0.08 | 88.8 | 81.2 | 59 053 | 3 198 |
| `h3c_lo_vm`, el default hasta la 0.3.0, sin sueño, semillas 40 a 49 ([6.26](06b-resultados-6.19-a-6.35.md#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)) | 63.1 [61.8, 64.4] | 0.27 | 88.5 | 80.3 | 60 465 | 2 585 |
| **`h3c_lo_vm` con sueño de episodios, θ_on 0.02, semillas 40 a 49 ([6.26](06b-resultados-6.19-a-6.35.md#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)); default desde la 0.3.0, `h3c_lo_vm_se`** | **83.5** [83.2, 83.7] | 0.06 | 89.0 | 81.6 | 58 676 | 2 965 |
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
| h3c con marcado y captura, c 0.0001 (etapa 5, [6.7](06a-resultados-6.1-a-6.18.md#67-consolidación-por-marcado-y-captura-etapa-5-primera-prueba)) | 70.3 [68.6, 71.9] | 0.17 | 86.0 | 70.6 | 60 990 | 13 077 |
| **h3c con proyección ortogonal hebbiana, τ 0.90 (etapa 5, [6.8](06a-resultados-6.1-a-6.18.md#68-proyección-ortogonal-hebbiana-etapa-5-segunda-prueba))** | **81.9** [81.7, 82.2] | 0.04 | 85.4 | 68.1 | 61 000 | 9 393 |
| h3c con proyección y necesidad, τ 0.90 (etapa 5, [6.9](06a-resultados-6.1-a-6.18.md#69-proyección-con-necesidad-y-mundo-con-recurrencia-etapa-5-tercera-prueba); candidata fuera del default) | 81.6 [81.2, 81.9] | 0.04 | 85.2 | 67.9 | 61 000 | 9 372 |
| h3c con sueño con repaso generativo, Θ 30, r 16 (etapa 5, [6.13](06a-resultados-6.1-a-6.18.md#613-sueño-con-repaso-generativo-etapa-5-sexta-prueba); candidata fuera del default) | 78.5 [76.7, 80.2] | 0.02 | 77.5 | 67.0 | 56 560 | 14 224 |
| **h3c con salida en log-odds y sueño (etapa 5, [6.18](06a-resultados-6.1-a-6.18.md#618-sueño-con-salida-en-log-odds-y-sueño-en-w4-etapa-5-octava-prueba))** | **86.8** [86.5, 87.2] | 0.03 | 89.3 | 84.3 | 50 810 | 14 218 |
| `h3c_lo_vm`, el default hasta la 0.3.0, sin sueño, semillas 30 a 39 ([6.23](06b-resultados-6.19-a-6.35.md#623-sueño-por-necesidad-etapa-5-novena-prueba)) | 72.4 [71.0, 73.8] | 0.20 | 90.8 | 85.1 | 38 770 | 7 208 |
| **`h3c_lo_vm` con sueño por necesidad, θ_on 0.02, semillas 30 a 39 ([6.23](06b-resultados-6.19-a-6.35.md#623-sueño-por-necesidad-etapa-5-novena-prueba); candidato fuera del default)** | **86.1** [86.0, 86.3] | 0.05 | 90.9 | 85.3 | 37 080 | 8 034 |
| `h3c_lo_vm`, el default hasta la 0.3.0, sin sueño, semillas 40 a 49 ([6.26](06b-resultados-6.19-a-6.35.md#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)) | 71.4 [70.3, 72.5] | 0.22 | 90.7 | 85.0 | 37 520 | 7 192 |
| **`h3c_lo_vm` con sueño de episodios, θ_on 0.02, semillas 40 a 49 ([6.26](06b-resultados-6.19-a-6.35.md#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)); default desde la 0.3.0, `h3c_lo_vm_se`** | **87.6** [87.4, 87.7] | 0.04 | 91.0 | 85.9 | 33 780 | 8 021 |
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
| h3c con marcado y captura, c 10 (etapa 5, [6.7](06a-resultados-6.1-a-6.18.md#67-consolidación-por-marcado-y-captura-etapa-5-primera-prueba)) | 14.1 [10.5, 17.6] | 0.71 | 71.1 | 63.8 | 768 | 5 695 |
| h3c con proyección ortogonal hebbiana, τ 0.70 (etapa 5, [6.8](06a-resultados-6.1-a-6.18.md#68-proyección-ortogonal-hebbiana-etapa-5-segunda-prueba)); sin capturas | 19.0 [18.1, 19.8] | 0.96 | 95.9 | 81.9 | 474 | 5 253 |
| **h3c con sueño con repaso generativo, Θ 30, r 16 (etapa 5, [6.13](06a-resultados-6.1-a-6.18.md#613-sueño-con-repaso-generativo-etapa-5-sexta-prueba); candidata fuera del default)** | **75.0** [71.3, 78.6] | 0.08 | 81.1 | 70.2 | 496 | 7 045 |
| h3c con el mismo sueño y 50 ejemplos crudos por clase (control) | 72.1 [62.9, 81.4] | 0.18 | 86.6 | 71.6 | 550 | 6 900 |
| h3c con sueño y proyección con necesidad | 77.3 [71.9, 82.6] | 0.07 | 82.8 | 70.7 | 516 | 6 781 |
| h3c con salida en log-odds y sueño (diagnóstico posterior, [6.13](06a-resultados-6.1-a-6.18.md#613-sueño-con-repaso-generativo-etapa-5-sexta-prueba)) | 79.0 [73.8, 84.3] | 0.20 | 95.2 | 89.9 | 302 | 7 119 |
| h3c con salida en log-odds y sueño, semillas 10 a 29 ([6.18](06a-resultados-6.1-a-6.18.md#618-sueño-con-salida-en-log-odds-y-sueño-en-w4-etapa-5-octava-prueba)) | 77.1 [73.4, 80.8] | 0.23 | 95.6 | 89.8 | 285 | 7 047 |
| `h3c_lo_vm`, el default hasta la 0.3.0, sin sueño, semillas 30 a 49 ([6.23](06b-resultados-6.19-a-6.35.md#623-sueño-por-necesidad-etapa-5-novena-prueba)) | 36.7 [35.3, 38.2] | 0.57 | 82.6 | 42.6 | 889 | 3 877 |
| **`h3c_lo_vm` con sueño por necesidad, θ_on 0.02, semillas 30 a 49 ([6.23](06b-resultados-6.19-a-6.35.md#623-sueño-por-necesidad-etapa-5-novena-prueba); candidato fuera del default)** | **81.2** [80.1, 82.3] | 0.07 | 86.4 | 52.5 | 884 | 4 131 |
| `h3c_lo_vm`, el default hasta la 0.3.0, sin sueño, semillas 50 a 69 ([6.26](06b-resultados-6.19-a-6.35.md#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)) | 38.6 [37.1, 40.0] | 0.55 | 82.3 | 42.1 | 905 | 3 810 |
| **`h3c_lo_vm` con sueño de episodios, θ_on 0.02, semillas 50 a 69 ([6.26](06b-resultados-6.19-a-6.35.md#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)); default desde la 0.3.0, `h3c_lo_vm_se`** | **79.8** [78.4, 81.2] | 0.11 | 88.1 | 55.7 | 846 | 4 071 |
| **`h3c_lo_vm_se` con la vuelta que aprende, semillas 41000 a 41019 ([6.37](06c-resultados-6.36-a-6.43.md#637-capas-que-pagan-la-vuelta-del-error-que-aprende)); default desde la 0.4.0. Tasa 0.03, la calibrada; en las mismas semillas la 0.3.0 da 81.5. Con la tasa 0.1 del cerebro, 87.0** | **84.7** [83.4, 85.9] | — | — | 70.7 | — | — |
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
([3.7](03-fundamentos-biologicos.md#37-sueño-y-reorganización)).

**Etapa 5, primera prueba: marcado y captura** ([6.7](06a-resultados-6.1-a-6.18.md#67-consolidación-por-marcado-y-captura-etapa-5-primera-prueba)). Es la misma red con consolidación local: la
marca es la integral de camino de SI con la regla local, y la captura la dispara la sorpresa, sin
aviso de cambio de tarea. Las filas están en las tablas de arriba.

- En `pmnist_agem` sube el acierto final 18.5 puntos (IC [14.6, 22.4], 10 de 10), a 65.4 %. Queda
  17.5 sobre VAN, 2.9 debajo del EWC publicado y 23.7 debajo de A-GEM.
- En `pmnist_hlop` la calibración con 3 tareas eligió una fuerza que la deja apagada (c 0.0001).
  Con la corriente completa, en las semillas piloto, la mejor fuerza da +2.6 puntos.
- No cumple el criterio principal, que exigía los dos permutados, y se borró del código.
- Brecha que sigue abierta: 19 a 22 puntos contra EWC y SI locales, con gradiente y fronteras de
  tarea, y 24.9 contra HLOP.

**Etapa 5, segunda prueba: proyección ortogonal hebbiana** ([6.8](06a-resultados-6.1-a-6.18.md#68-proyección-ortogonal-hebbiana-etapa-5-segunda-prueba)). Es la misma red con un circuito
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
  candidata fuera del default ([6.9](06a-resultados-6.1-a-6.18.md#69-proyección-con-necesidad-y-mundo-con-recurrencia-etapa-5-tercera-prueba)).

**Salida en log-odds, el default desde 6.12** ([6.12](06a-resultados-6.1-a-6.18.md#612-error-de-salida-en-el-dominio-log-odds-prueba-formal)).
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

**Etapa 5, sexta prueba: sueño con repaso generativo** ([6.13](06a-resultados-6.1-a-6.18.md#613-sueño-con-repaso-generativo-etapa-5-sexta-prueba)). Es la misma red con un hipocampo de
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

**Etapa 5, octava prueba: el sueño con la salida en log-odds** ([6.18](06a-resultados-6.1-a-6.18.md#618-sueño-con-salida-en-log-odds-y-sueño-en-w4-etapa-5-octava-prueba)). Filas en las tablas de arriba.

- En los permutados, 87.6 % en el de A-GEM, a la par de SI local con gradiente y fronteras de tarea y
  1.5 puntos debajo de A-GEM, y 86.8 % en el de HLOP, 8.3 debajo de HLOP.
- En el dividido, 77.1 % con 20 semillas nuevas: aprende la última tarea (91.2 %) y olvida más las
  viejas. No supera con claridad al sueño con la salida de H3c.

**Etapa 5, novena prueba: el sueño por necesidad** ([6.23](06b-resultados-6.19-a-6.35.md#623-sueño-por-necesidad-etapa-5-novena-prueba)), con el default vigente.

- En el dividido, 81.2 % con 20 semillas nuevas y 1.83 repasos por muestra: +1.9 sobre GEN, 0.9
  debajo de ER y de GEN-MIR, sin guardar ejemplos, con 815 680 bytes de memoria en float64 contra
  392 000 de ER.
- En los permutados, 80.9 % en el de A-GEM (+17.8 sobre el default) y 86.1 % en el de HLOP (+13.8),
  con 0.15 y 0.09 repasos por muestra.
- No pasó al default: en W4 no cumple la no inferioridad.

**Etapa 5, décima prueba: el sueño de episodios, por necesidad y seguro** ([6.26](06b-resultados-6.19-a-6.35.md#626-sueño-de-episodios-por-necesidad-y-seguro-etapa-5-décima-prueba)), con el default vigente.

- En el dividido, 79.8 % con 1.95 repasos por muestra: +0.5 sobre GEN, 2.3 debajo de ER y 7.8 debajo de
  ER-MIR. Guarda 500 ejemplos en uint8, como ER: 473 200 bytes con el índice, contra 392 000.
- En los permutados, 83.5 % en el de A-GEM (+20.4 sobre el default; 5.6 debajo de A-GEM, con 2.4 veces su
  memoria) y 87.6 % en el de HLOP (+16.2; 7.6 debajo de HLOP).
- Es el default desde la versión 0.3.0. Las tablas de esta sección que dicen «default» son del anterior, sin sueño.

**Velocidad por modo local, en el default desde 6.14** ([6.14](06a-resultados-6.1-a-6.18.md#614-velocidad-propia-por-modo-local-prueba-formal)).
`h3c_lo_vm` contra `h3c_lo`, los dos calibrados con la secuencia completa, semillas 0 a 9
(metadato: 2026-12-21; resumen en `results/externo/resumen_modos.json`). Acierto en línea 80.5 % en
`pmnist_agem` (+5.0) y 84.9 % en `pmnist_hlop` (+13.5); acierto final 63.3, 72.1 y 37.5 %, este
último en `smnist_mir`, el doble que el control (18.8 %), con el acierto en línea cayendo a 42.1 %.

**Capa rala fija, medición** ([6.20](06b-resultados-6.19-a-6.35.md#620-capa-rala-fija-en-el-cerebro-prueba-formal)).
`h3c_lo_vm_ra`, el default con la entrada pasada por una capa fija de 1 024 unidades con 64 activas,
contra `h3c_lo_vm`, semillas 0 a 9 (metadato: 2026-12-22; resumen en
`results/externo/resumen_rala.json`). No entra en las tablas de arriba: no pasó al default. Acierto
final 48.2 % en `pmnist_agem` (−15.1 puntos), 60.8 % en `pmnist_hlop` (−11.3) y 35.1 % en
`smnist_mir` (−2.5, IC [−6.9, 2.0]); el acierto en línea cae de 21 a 32 puntos. Olvida menos, porque
cada tarea se aprende menos: en el dividido, el olvido baja de 55.3 a 8.4 %.

**Etapa 5, séptima prueba: proyección con necesidad y salida en log-odds**
([6.16](06a-resultados-6.1-a-6.18.md#616-proyección-con-necesidad-y-salida-en-log-odds-etapa-5-séptima-prueba)). `h3c_lo_hlopn`,
semillas 0 a 9 (resumen en `results/externo/resumen_etapa5_lo_hlopn.json`).

- `pmnist_hlop`: 86.0 %, +4.4 puntos sobre la proyección sola y +16.0 sobre la salida en log-odds
  sola, 10 de 10. Queda 9.2 debajo de HLOP (95.15 %), antes 13.6, y 1.3 sobre SGD sin protección.
  Justo después de cada tarea, 90.1 %.
- `pmnist_agem`: 76.7 %, +3.5 y +29.6. Queda 8.3 sobre el EWC publicado y 12.5 debajo de A-GEM.
- No gana: falla el control de daño en `pmnist_agem`, donde la tasa elegida aprende la primera
  tarea 6.0 puntos más lento que `h3c_lo`.

**Pong: DishBrain y RL profundo** ([6.19](06b-resultados-6.19-a-6.35.md#619-pong-banco-de-vida-real)). El protocolo es el de
[Kagan et al. 2022](https://doi.org/10.1016/j.neuron.2022.09.001) con el presupuesto de
[Khajehnejad et al. 2024](https://arxiv.org/abs/2405.16946): 20 minutos con unos 70 peloteos,
ventanas de 0 a 5 y 6 a 20 minutos, y el azar calibrado al control in silico. Largo medio del
peloteo en los minutos 6 a 20: el default, 1.34 (IC [1.23, 1.45]); las neuronas humanas, 1.14 y las
de ratón, 1.03 (leídos del gráfico publicado); DQN, A2C y PPO publicados, 0.70 a 0.78; DQN, A2C y
PPO implementados acá con la misma entrada, 7.04, 2.78 y 3.01. Escala: en Atari Pong con píxeles,
el banco de 100 000 actos (unas 2 horas de juego) va de −21 del azar a 15 de una persona y 13 a 19
de los mejores modelos del mundo ([Hafner et al. 2023](https://arxiv.org/abs/2301.04104), tabla 9).

**Juegos: MinAtar y Gymnasium** ([6.21](06b-resultados-6.19-a-6.35.md#621-batería-de-juegos-breakout-mountaincar-y-cartpole)).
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

**Velocidad en Pong contra el RL, con las dos candidatas** ([6.25](06b-resultados-6.19-a-6.35.md#625-velocidad-de-aprendizaje-repaso-despierto-y-tercer-factor-en-las-ocultas)). Golpes por peloteo en los minutos 6 a 20, 100
semillas nuevas: default 1.31 (IC [1.17, 1.45]), repaso despierto 1.42 (IC [1.24, 1.60]) y tercer factor 1.27 (IC
[1.16, 1.38]), contra 7.04 del DQN en las semillas de 6.19. La brecha sigue abierta.

### 9.2 Línea de base: batería de comparación

Esta comparación es de la línea de base, `Cortex` con el `Thinker`
([4.5](04-arquitectura.md#45-línea-de-base-cortex-y-thinker)), con su batería de pruebas; no mide el cerebro vigente.
La batería (`experiments/battery/`, `python3 experiments/exp_battery.py correr`) mide cada
prueba contra una referencia y marca si la comparación es **equivalente**: misma entrada y mismo
protocolo que el estudio. El índice es (red − azar) / (referencia − azar): 1 iguala la referencia
y 0 es azar. Las referencias son cifras publicadas, salvo donde dice «línea base local», que es
otro modelo corrido en este repositorio con los mismos datos. «R3» son las opciones de
razonamiento 3 encendidas: `prev_io`, `back`, `cogmap` y `modulators`; el perfil R3 se borró al
unificar el Thinker, y las cifras con R3 son de antes de la red única.

Solo 3 de 10 dimensiones tienen una comparación equivalente con personas o animales. Por eso
no hay un «porcentaje humano» global: un promedio no sería informativo. El perfil por dimensión,
solo con las equivalentes y las opciones por defecto, da:

- percepción 0.84;
- aprender de pocos ejemplos 0.34 (0.55 con R3);
- metacognición dentro del rango humano.

Los archivos son `results/bateria_dbc5d4bd76bf.*`. Hasta el 27 de noviembre, lo nuevo de cada rama
entraba como opción apagada por defecto, y la percepción daba lo mismo bit a bit que la medida por
la batería (`experiments/battery/identidad.py`). Las cifras de esta sección son de ese `main` y se
vuelven a medir sobre la red única.

**Equivalentes** (3 semillas, salvo aviso):

| Prueba | Red | Referencia | Índice |
|---|---|---|---|
| MNIST, 2 niveles | 98.9 % | personas 99.8 % (Keysers 2007) | 0.99 |
| Fashion-MNIST, 2 niveles | 89.5 % | personas 83.5 % (Zalando) | 1.08 |
| CIFAR-10, 2 niveles; 5 000 imágenes de entrenamiento de 50 000 y las primeras 5 000 del test | 48.1 ± 0.4 % | personas 95.2 % (CIFAR-10H) | 0.45 |
| Omniglot: un solo ejemplo, 20 opciones; imágenes de 28 × 28 en lugar de 105 × 105, lector de la batería sobre V1 | 28.8 ± 0.9 % | personas ≥ 95.5 % (Lake, Salakhutdinov & Tenenbaum 2015) | ≤ 0.26 |
| Harlow con objetos vistos, misma cantidad de problemas que los monos (con la compuerta, antes de 2580101; sin re-medir con la red única) | 0.72 ± 0.04; con R3, 0.94 ± 0.02 (el techo es ~0.94 por colisiones de la percepción) | monos rhesus: 0.52 en los primeros 8 problemas (Harlow 1949) y 0.82 en los problemas 33–132 (Harlow 1950). En esos tramos la red da 0.50 y 0.70 por defecto, y 0.79 y 0.94 con R3 | — |
| Saber cuándo se equivoca: AUROC de tipo 2 en una decisión visual con dificultad igualada | 0.748 ± 0.007 | personas 0.55–0.75 (Fleming et al. 2010) | dentro del rango, en el borde superior |
| Igual/distinto con figuras nuevas; «igual» es una copia idéntica, como con los animales | 0.85 ± 0.03 (azar 0.5); con la copia corrida 2 px, 0.68; con dos dibujos del mismo carácter, 0.62 | con 8 figuras, rhesus, capuchinos y palomas no transfieren (Katz, Sturz & Wright 2010) | — |
| MNIST-addition con N cifras, una pasada (test, 3 semillas) | N = 2: 92.9 %; N = 4: 88.2 / 89.3 / 0.3 %; N = 15: 0 % | A-NeSI (predicción simbólica, 100 épocas): 95.96, 92.56, 75.90; DeepStochLog 96.4 y 92.7 (N = 15: sin dato) | — |
| MNIST-addition: 27 500 pares, una pasada | 97.4 % | DeepProbLog 97.2 ± 0.5; A-NeSI 97.66; DeepStochLog 97.9 (citado en la tabla 1 de A-NeSI); todos con backprop | — |
| Split-MNIST por clases, una pasada | 96.6 %; 97.0 % con `ace` | publicado, con otros presupuestos de memoria y ~21 pasadas por tarea (van de Ven, Tuytelaars & Tolias 2022): entrenamiento conjunto 98.2, BI-R 94.4, iCaRL 92.5, ER 88.8, EWC 20.6. Línea base local con los mismos bytes: ER-ACE 95.0 | — |
| Split-Fashion por clases, una pasada | 80.9 %; 83.3 % con `ace` | sin cifra publicada con un protocolo comparable. Línea base local con los mismos bytes: ER-ACE 84.3, ER 85.2 | — |
| Texto no visto, 600 KB de habla dirigida a niños; 1 corrida, porque la red es determinista dado el corpus | 2.96 bits/byte (2.54 con la temperatura elegida en validación) | línea base local: n-grama Kneser-Ney de orden 8 con los mismos datos, 1.43 | — |
| Curva de escalado del texto: 0.2, 0.6 y 1.8 MB, últimos 60 000 bytes del corpus | 3.97, 3.68 y 3.75 bits/byte | línea base local, Kneser-Ney con los mismos datos: 2.13, 1.97 y 1.88. Brecha pareada 1.84 [1.82; 1.87], 1.70 y 1.86 (IC 95 % por bootstrap de bloques) | — |

En igual/distinto, la red transfiere la identidad de los píxeles, no un concepto robusto. En Harlow,
el salto con R3 lo aporta la entrada explícita del ensayo anterior (`prev_io`), no un aprendizaje
lento como el del mono.

**No equivalentes:** otra entrada u otro procedimiento. No se promedian con las de arriba.

| Prueba | Red | Referencia | Por qué no es equivalente |
|---|---|---|---|
| Harlow con símbolos | 0.0 con la red única (desde 2580101: sin compuerta; antes, con compuerta y `prev_io`, 0.76 ± 0.05, y con R3 1.00) | — | símbolos en lugar de objetos vistos |
| Inferencia transitiva, serie de 5 (par BD) | 0.50 ± 0.50 | palomas 0.875 (von Fersen et al. 1991) | ídem |
| Inferencia transitiva, serie de 6 | 0.25 ± 0.22 | personas 0.743 (Siemann & Delius 1996) | ídem |
| Inferencia transitiva, serie de 7, fase 3 (los 21 pares, con premio) | 0.961 ± 0.011 | sin cifra verificada (Jensen et al. 2017) | ídem |
| Más tasa de aprendizaje cuando el ambiente es volátil | 0.013 ± 0.079: sin efecto | personas: mayor en la fase volátil (Behrens et al. 2007) | ídem |
| Detección de cambio, capacidad K | 5.7 ± 4.3, bimodal; con R3, 8.5 ± 3.2 | personas 2.46; rhesus 0.71 | la memoria es exacta por diseño |
| Reversión serial | 4.0 errores por reversión (azar 70.4), sin mejora entre reversiones | sin cifra verificada | símbolos |
| Igual/distinto con símbolos | 0.50 | — | símbolos |
| MLC: instrucciones con pocos ejemplos | 0.00 | personas 0.807 (Lake & Baroni 2023) | símbolos en lugar de palabras y colores |
| SCAN, experimento 1: 1, 2, 4 y 8 % de los comandos | 0.00 en las cuatro | mejor seq2seq: ~0.05, ~0.54 y ~0.93 con 1, 2 y 4 % (Lake & Baroni 2018) | 1 semilla; se compara con un sistema |
| bAbI 1k, 20 tareas | error medio 52.8 % (pasa 2) | LSTM 51.3 % y MemN2N 13.9 % (Sukhbaatar et al. 2015); MemNN con hechos de apoyo, ~7 % (Weston et al. 2015) | 1 semilla; se compara con sistemas |
| BLiMP con 600 KB | 0.482, por debajo del azar (p = 0.04) y del n-grama de bytes (p = 0.014); la causa principal es la longitud | línea base local con los mismos datos: n-gramas 0.505–0.511. Personas 0.886 (Warstadt et al. 2020) | a esta escala ningún modelo supera al azar |

La fila de MLC es de la batería de dbc5d4bd76bf, antes de las demostraciones del episodio; con
ellas, el episodio de las personas da 0.80 ± 0.08, ver [6.5.2](06a-resultados-6.1-a-6.18.md#652-razonamiento-sobre-símbolos).
Las pruebas de abejas y animales salen de la batería: toda comparación es contra humanos o contra
los mejores sistemas en cada prueba humana.

# Batería de estabilidad — 167e57418d01

Generado por `experiments/exp_estabilidad.py`; partición de validación, nunca test.

### Modo rapido — 167e57418d01 (2026-12-08 04:14:15, validación, semillas 0,1,2,3,4)

| Área | Prueba | Métrica | Media ± desvío | Peor semilla | Ventana final | Deterioro máx. | Min/semilla | Estable |
|---|---|---|---|---|---|---|---|---|
| anclas y símbolos | anclas_L3_k3 (n=5) | exacta_n3 | 0.671 ± 0.177 | 0.400 | 0.930 | 0.000 | 2.7 | **NO** |
| razonamiento (Thinker) | thinker_matriz_inverso (n=5) | peor | 0.000 ± 0.000 | 0.000 | — | — | 0.7 | **NO** |
| razonamiento (Thinker) | thinker_matriz_mezclada (n=5) | peor | 0.006 ± 0.013 | 0.000 | — | — | 0.7 | **NO** |
| razonamiento (Thinker) | thinker_bateria (n=5) | transitiva_7 | 0.555 ± 0.125 | 0.433 | — | — | 0.0 | **NO** |
| composición | mini_scan (n=1) | val | 1.000 ± 0.000 | 1.000 | — | — | 0.4 | sí |

Costo total medido: 21 min (un proceso, 2 CPU). Criterios: estabilidad_criterios.json (aprobado el 2026-12-08 por el coordinador, con la autorización de Hernán, sobre la línea de base e4d47b2 (rápido, 5 semillas)).
Sin correr: vision_fashion, olvido_CD, olvido_chainF, suma_mnist_3000, scan_p1, mlc, texto. Incompletas: mini_scan.

No estable:
- anclas_L3_k3: exacta_n3 s1 = 0.58 < 0.7
- anclas_L3_k3: exacta_n3 s4 = 0.4 < 0.7
- anclas_L3_k3: pureza s4 = 0.865 < 0.9
- anclas_L3_k3: desvío de exacta_n3 = 0.1773 > 0.05
- thinker_matriz_inverso: peor s0 = 0.0 < 0.95
- thinker_matriz_inverso: peor s1 = 0.0 < 0.95
- thinker_matriz_inverso: peor s2 = 0.0 < 0.95
- thinker_matriz_inverso: peor s3 = 0.0 < 0.95
- thinker_matriz_inverso: peor s4 = 0.0 < 0.95
- thinker_matriz_mezclada: peor s0 = 0.03 < 0.95
- thinker_matriz_mezclada: peor s1 = 0.0 < 0.95
- thinker_matriz_mezclada: peor s2 = 0.0 < 0.95
- thinker_matriz_mezclada: peor s3 = 0.0 < 0.95
- thinker_matriz_mezclada: peor s4 = 0.0 < 0.95
- thinker_bateria: transitiva_7 s0 = 0.6952 < 0.9
- thinker_bateria: transitiva_7 s1 = 0.5143 < 0.9
- thinker_bateria: transitiva_7 s2 = 0.681 < 0.9
- thinker_bateria: transitiva_7 s3 = 0.4524 < 0.9
- thinker_bateria: transitiva_7 s4 = 0.4333 < 0.9
- thinker_bateria: reversion_errores s0 = 37.3333 > 6.0
- thinker_bateria: reversion_errores s1 = 22.0 > 6.0
- thinker_bateria: reversion_errores s2 = 16.0 > 6.0
- thinker_bateria: reversion_errores s3 = 48.3333 > 6.0
- thinker_bateria: reversion_errores s4 = 55.3333 > 6.0
- thinker_bateria: desvío de transitiva_7 = 0.1250 > 0.02
- thinker_bateria: desvío de transitiva_6 = 0.2357 > 0.15

Otras métricas (media ± desvío; mín.–máx.):
- anclas_L3_k3: columna_n3 0.846 ± 0.093 (0.697–0.910); exacta_n1 0.878 ± 0.074 (0.766–0.938); pureza 0.934 ± 0.041 (0.865–0.970); regla_con_oraculo 0.938 ± 0.081 (0.834–1.000)
- thinker_matriz_inverso: media 0.818 ± 0.005 (0.810–0.823); casos_bajo_0.95 3.000 ± 0.000 (3.000–3.000); ms_por_episodio 3.233 ± 0.072 (3.141–3.313); caso C0 f(x), todos los x 0.803 ± 0.058 (0.725–0.875); caso C1 v nunca compuesto, 1-2 saltos 1.000 ± 0.000 (1.000–1.000); caso C1 v nunca compuesto, 3-4 saltos 1.000 ± 0.000 (1.000–1.000); caso C2 x nunca compuesto 0.009 ± 0.020 (0.000–0.045); caso C3 5-8 saltos 1.000 ± 0.000 (1.000–1.000); caso C3 5-8 saltos, 16 distractores + 8 ruidos 1.000 ± 0.000 (1.000–1.000); caso C3 3 saltos, orden reverso 1.000 ± 0.000 (1.000–1.000); caso C3 3 saltos, hecho corregido 1.000 ± 0.000 (1.000–1.000); caso C3 3 saltos, distractores que apuntan a la cadena 1.000 ± 0.000 (1.000–1.000); caso C4 x nunca compuesto 0.000 ± 0.000 (0.000–0.000); caso C5 orden de 8, distancia >= 4 1.000 ± 0.000 (1.000–1.000); caso C6 5 eventos 1.000 ± 0.000 (1.000–1.000)
- thinker_matriz_mezclada: media 0.829 ± 0.020 (0.795–0.845); casos_bajo_0.95 2.200 ± 0.447 (2.000–3.000); ms_por_episodio 3.106 ± 0.096 (3.014–3.254); caso C0 f(x), todos los x 1.000 ± 0.000 (1.000–1.000); caso C1 v nunca compuesto, 1-2 saltos 1.000 ± 0.000 (1.000–1.000); caso C1 v nunca compuesto, 3-4 saltos 1.000 ± 0.000 (1.000–1.000); caso C2 x nunca compuesto 0.019 ± 0.029 (0.000–0.065); caso C3 5-8 saltos 1.000 ± 0.000 (1.000–1.000); caso C3 5-8 saltos, 16 distractores + 8 ruidos 1.000 ± 0.000 (1.000–1.000); caso C3 3 saltos, orden reverso 1.000 ± 0.000 (1.000–1.000); caso C3 3 saltos, hecho corregido 1.000 ± 0.000 (1.000–1.000); caso C3 3 saltos, distractores que apuntan a la cadena 1.000 ± 0.000 (1.000–1.000); caso C4 x nunca compuesto 0.036 ± 0.051 (0.000–0.110); caso C5 orden de 8, distancia >= 4 0.894 ± 0.237 (0.470–1.000); caso C6 5 eventos 1.000 ± 0.000 (1.000–1.000)
- thinker_bateria: transitiva_6 0.333 ± 0.236 (0.000–0.667); reversion_errores 35.800 ± 16.759 (16.000–55.333)
- mini_scan: train 1.000 ± 0.000 (1.000–1.000); ms_simbolo 4.069 ± 0.000 (4.069–4.069)

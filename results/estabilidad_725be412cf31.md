# Batería de estabilidad — 725be412cf31

Generado por `experiments/exp_estabilidad.py`; partición de validación, nunca test.

### Modo rapido — 725be412cf31 (2026-12-08 04:19:42, validación, semillas 0,1,2,3,4)

| Área | Prueba | Métrica | Media ± desvío | Peor semilla | Ventana final | Deterioro máx. | Min/semilla | Estable |
|---|---|---|---|---|---|---|---|---|
| anclas y símbolos | anclas_L3_k3 (n=5) | exacta_n3 | 0.671 ± 0.177 | 0.400 | 0.930 | 0.000 | 2.7 | **NO** |
| razonamiento (Thinker) | thinker_matriz_inverso (n=1) | peor | 1.000 ± 0.000 | 1.000 | — | — | 0.9 | sí |
| razonamiento (Thinker) | thinker_bateria (n=5) | transitiva_7 | 0.520 ± 0.209 | 0.224 | — | — | 0.0 | **NO** |

Costo total medido: 15 min (un proceso, 2 CPU). Criterios: estabilidad_criterios.json (aprobado el 2026-12-08 por el coordinador, con la autorización de Hernán, sobre la línea de base e4d47b2 (rápido, 5 semillas)).
Sin correr: vision_fashion, olvido_CD, olvido_chainF, suma_mnist_3000, thinker_matriz_mezclada, mini_scan, scan_p1, mlc, texto. Incompletas: thinker_matriz_inverso.

No estable:
- anclas_L3_k3: exacta_n3 s1 = 0.58 < 0.7
- anclas_L3_k3: exacta_n3 s4 = 0.4 < 0.7
- anclas_L3_k3: pureza s4 = 0.865 < 0.9
- anclas_L3_k3: desvío de exacta_n3 = 0.1773 > 0.05
- thinker_bateria: transitiva_7 s0 = 0.5095 < 0.9
- thinker_bateria: transitiva_7 s1 = 0.5095 < 0.9
- thinker_bateria: transitiva_7 s2 = 0.8143 < 0.9
- thinker_bateria: transitiva_7 s3 = 0.5429 < 0.9
- thinker_bateria: transitiva_7 s4 = 0.2238 < 0.9
- thinker_bateria: reversion_errores s0 = 38.6667 > 6.0
- thinker_bateria: reversion_errores s1 = 9.0 > 6.0
- thinker_bateria: reversion_errores s2 = 44.3333 > 6.0
- thinker_bateria: reversion_errores s3 = 38.3333 > 6.0
- thinker_bateria: desvío de transitiva_7 = 0.2092 > 0.02
- thinker_bateria: desvío de transitiva_6 = 0.4336 > 0.15

Otras métricas (media ± desvío; mín.–máx.):
- anclas_L3_k3: columna_n3 0.846 ± 0.093 (0.697–0.910); exacta_n1 0.878 ± 0.074 (0.766–0.938); pureza 0.934 ± 0.041 (0.865–0.970); regla_con_oraculo 0.938 ± 0.081 (0.834–1.000)
- thinker_matriz_inverso: media 1.000 ± 0.000 (1.000–1.000); casos_bajo_0.95 0.000 ± 0.000 (0.000–0.000); ms_por_episodio 4.517 ± 0.000 (4.517–4.517); caso C0 f(x), todos los x 1.000 ± 0.000 (1.000–1.000); caso C1 v nunca compuesto, 1-2 saltos 1.000 ± 0.000 (1.000–1.000); caso C1 v nunca compuesto, 3-4 saltos 1.000 ± 0.000 (1.000–1.000); caso C2 x nunca compuesto 1.000 ± 0.000 (1.000–1.000); caso C3 5-8 saltos 1.000 ± 0.000 (1.000–1.000); caso C3 5-8 saltos, 16 distractores + 8 ruidos 1.000 ± 0.000 (1.000–1.000); caso C3 3 saltos, orden reverso 1.000 ± 0.000 (1.000–1.000); caso C3 3 saltos, hecho corregido 1.000 ± 0.000 (1.000–1.000); caso C3 3 saltos, distractores que apuntan a la cadena 1.000 ± 0.000 (1.000–1.000); caso C4 x nunca compuesto 1.000 ± 0.000 (1.000–1.000); caso C5 orden de 8, distancia >= 4 1.000 ± 0.000 (1.000–1.000); caso C6 5 eventos 1.000 ± 0.000 (1.000–1.000)
- thinker_bateria: transitiva_6 0.427 ± 0.434 (0.000–1.000); reversion_errores 26.867 ± 18.828 (4.000–44.333)

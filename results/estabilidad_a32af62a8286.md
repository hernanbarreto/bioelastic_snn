# Batería de estabilidad — a32af62a8286

Generado por `experiments/exp_estabilidad.py`; partición de validación, nunca test.

### Modo rapido — a32af62a8286 (2026-12-08 17:38:21, validación, semillas 0,1,2,3,4)

| Área | Prueba | Métrica | Media ± desvío | Peor semilla | Ventana final | Deterioro máx. | Min/semilla | Estable |
|---|---|---|---|---|---|---|---|---|
| anclas y símbolos | anclas_L3_k3 (n=5) | exacta_n3 | 0.777 ± 0.025 | 0.756 | 0.960 | 0.000 | 2.9 | sí |
| sumas con imágenes | suma_mnist_3000 (n=5) | suma | 0.954 ± 0.005 | 0.947 | 0.930 | 0.018 | 1.2 | sí |
| razonamiento (Thinker) | thinker_matriz_inverso (n=5) | peor | 1.000 ± 0.000 | 1.000 | — | — | 0.9 | sí |
| razonamiento (Thinker) | thinker_matriz_mezclada (n=5) | peor | 1.000 ± 0.000 | 1.000 | — | — | 0.9 | sí |
| razonamiento (Thinker) | thinker_bateria (n=5) | transitiva_7 | 0.978 ± 0.012 | 0.957 | — | — | 0.0 | **NO** |
| composición | mini_scan (n=5) | val | 0.989 ± 0.016 | 0.971 | — | — | 0.4 | sí |
| composición | scan_p1 (n=5) | val | 0.327 ± 0.198 | 0.156 | 0.327 | 0.000 | 3.5 | **NO** |
| composición | mlc (n=5) | val | 0.553 ± 0.056 | 0.463 | 0.240 | 0.060 | 1.6 | **NO** |

Costo total medido: 57 min (un proceso, 2 CPU). Criterios: estabilidad_criterios.json (aprobado el 2026-12-08 por el coordinador, con la autorización de Hernán, sobre la línea de base e4d47b2 (rápido, 5 semillas)).
Sin correr: vision_fashion, olvido_CD, olvido_chainF, texto. Incompletas: —.

No estable:
- thinker_bateria: desvío de transitiva_6 = 0.3651 > 0.15
- scan_p1: val s1 = 0.3593 < 0.4
- scan_p1: val s2 = 0.3174 < 0.4
- scan_p1: val s3 = 0.1617 < 0.4
- scan_p1: val s4 = 0.1557 < 0.4
- scan_p1: desvío de val = 0.1976 > 0.07
- mlc: val s0 = 0.4633 < 0.5

Otras métricas (media ± desvío; mín.–máx.):
- anclas_L3_k3: columna_n3 0.901 ± 0.015 (0.889–0.923); exacta_n1 0.920 ± 0.012 (0.902–0.932); pureza 0.957 ± 0.006 (0.949–0.966); regla_con_oraculo 0.998 ± 0.005 (0.988–1.000)
- suma_mnist_3000: digito 0.976 ± 0.003 (0.973–0.980); auroc_digito 0.968 ± 0.003 (0.965–0.972); ece_digito 0.008 ± 0.004 (0.004–0.013)
- thinker_matriz_inverso: media 1.000 ± 0.000 (1.000–1.000); casos_bajo_0.95 0.000 ± 0.000 (0.000–0.000); ms_por_episodio 4.475 ± 0.268 (4.173–4.881); caso C0 f(x), todos los x 1.000 ± 0.000 (1.000–1.000); caso C1 v nunca compuesto, 1-2 saltos 1.000 ± 0.000 (1.000–1.000); caso C1 v nunca compuesto, 3-4 saltos 1.000 ± 0.000 (1.000–1.000); caso C2 x nunca compuesto 1.000 ± 0.000 (1.000–1.000); caso C3 5-8 saltos 1.000 ± 0.000 (1.000–1.000); caso C3 5-8 saltos, 16 distractores + 8 ruidos 1.000 ± 0.000 (1.000–1.000); caso C3 3 saltos, orden reverso 1.000 ± 0.000 (1.000–1.000); caso C3 3 saltos, hecho corregido 1.000 ± 0.000 (1.000–1.000); caso C3 3 saltos, distractores que apuntan a la cadena 1.000 ± 0.000 (1.000–1.000); caso C4 x nunca compuesto 1.000 ± 0.000 (1.000–1.000); caso C5 orden de 8, distancia >= 4 1.000 ± 0.000 (1.000–1.000); caso C6 5 eventos 1.000 ± 0.000 (1.000–1.000)
- thinker_matriz_mezclada: media 1.000 ± 0.000 (1.000–1.000); casos_bajo_0.95 0.000 ± 0.000 (0.000–0.000); ms_por_episodio 4.264 ± 0.434 (3.677–4.833); caso C0 f(x), todos los x 1.000 ± 0.000 (1.000–1.000); caso C1 v nunca compuesto, 1-2 saltos 1.000 ± 0.000 (1.000–1.000); caso C1 v nunca compuesto, 3-4 saltos 1.000 ± 0.000 (1.000–1.000); caso C2 x nunca compuesto 1.000 ± 0.000 (1.000–1.000); caso C3 5-8 saltos 1.000 ± 0.000 (1.000–1.000); caso C3 5-8 saltos, 16 distractores + 8 ruidos 1.000 ± 0.000 (1.000–1.000); caso C3 3 saltos, orden reverso 1.000 ± 0.000 (1.000–1.000); caso C3 3 saltos, hecho corregido 1.000 ± 0.000 (1.000–1.000); caso C3 3 saltos, distractores que apuntan a la cadena 1.000 ± 0.000 (1.000–1.000); caso C4 x nunca compuesto 1.000 ± 0.000 (1.000–1.000); caso C5 orden de 8, distancia >= 4 1.000 ± 0.000 (1.000–1.000); caso C6 5 eventos 1.000 ± 0.000 (1.000–1.000)
- thinker_bateria: transitiva_6 0.733 ± 0.365 (0.333–1.000); reversion_errores 2.133 ± 0.837 (1.333–3.333)
- mini_scan: train 0.993 ± 0.015 (0.967–1.000); ms_simbolo 4.219 ± 0.405 (3.800–4.884)
- scan_p1: vistos 0.338 ± 0.173 (0.150–0.580); token 0.684 ± 0.119 (0.563–0.844); sin_fin 0.090 ± 0.065 (0.000–0.162); lexico_ok 6.000 ± 0.000 (6.000–6.000); val largo 9-16 0.380 ± 0.218 (0.129–0.657); val largo 3-4 0.499 ± 0.295 (0.067–0.875); val largo 5-8 0.507 ± 0.246 (0.238–0.872); val largo 17+ 0.110 ± 0.194 (0.000–0.457); val largo 1-2 1.000 ± 0.000 (1.000–1.000)
- mlc: en_linea_final 0.240 ± 0.036 (0.195–0.295)

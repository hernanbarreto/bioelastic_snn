# Batería de estabilidad — 423850887ed2

Generado por `experiments/exp_estabilidad.py`; partición de validación, nunca test.

### Modo rapido — 423850887ed2 (2026-12-08 07:11:10, validación, semillas 0,1,2,3,4)

| Área | Prueba | Métrica | Media ± desvío | Peor semilla | Ventana final | Deterioro máx. | Min/semilla | Estable |
|---|---|---|---|---|---|---|---|---|
| percepción | vision_fashion (n=5) | val | 0.885 ± 0.003 | 0.882 | 0.883 | 0.024 | 1.3 | sí |
| memoria y olvido | olvido_CD (n=5) | all | 0.836 ± 0.006 | 0.830 | 0.819 | 0.000 | 1.1 | sí |
| memoria y olvido | olvido_chainF (n=5) | all | 0.772 ± 0.021 | 0.738 | 0.899 | 0.095 | 1.2 | sí |
| anclas y símbolos | anclas_L3_k3 (n=5) | exacta_n3 | 0.671 ± 0.177 | 0.400 | 0.930 | 0.000 | 2.7 | **NO** |
| sumas con imágenes | suma_mnist_3000 (n=5) | suma | 0.630 ± 0.285 | 0.351 | 0.582 | 0.000 | 1.0 | **NO** |
| razonamiento (Thinker) | thinker_matriz_inverso (n=5) | peor | 1.000 ± 0.000 | 1.000 | — | — | 0.9 | sí |
| razonamiento (Thinker) | thinker_matriz_mezclada (n=5) | peor | 1.000 ± 0.000 | 1.000 | — | — | 0.8 | sí |
| razonamiento (Thinker) | thinker_bateria (n=5) | transitiva_7 | 0.919 ± 0.046 | 0.857 | — | — | 0.0 | **NO** |
| composición | mini_scan (n=5) | val | 0.989 ± 0.016 | 0.971 | — | — | 0.5 | sí |
| composición | scan_p1 (n=5) | val | 0.327 ± 0.198 | 0.156 | 0.327 | 0.000 | 4.4 | **NO** |
| composición | mlc (n=5) | val | 0.553 ± 0.056 | 0.463 | 0.240 | 0.060 | 2.1 | **NO** |
| lenguaje | texto (n=5) | bits (menos es mejor) | 3.775 ± 0.016 | 3.793 | 0.594 | 0.018 | 2.3 | sí |

Costo total medido: 91 min (un proceso, 2 CPU). Criterios: estabilidad_criterios.json (aprobado el 2026-12-08 por el coordinador, con la autorización de Hernán, sobre la línea de base e4d47b2 (rápido, 5 semillas)).

No estable:
- anclas_L3_k3: exacta_n3 s1 = 0.58 < 0.7
- anclas_L3_k3: exacta_n3 s4 = 0.4 < 0.7
- anclas_L3_k3: pureza s4 = 0.865 < 0.9
- anclas_L3_k3: desvío de exacta_n3 = 0.1773 > 0.05
- suma_mnist_3000: suma s2 = 0.4492 < 0.9
- suma_mnist_3000: suma s3 = 0.3512 < 0.9
- suma_mnist_3000: suma s4 = 0.4744 < 0.9
- suma_mnist_3000: digito s2 = 0.6524 < 0.95
- suma_mnist_3000: digito s3 = 0.5608 < 0.95
- suma_mnist_3000: digito s4 = 0.6642 < 0.95
- suma_mnist_3000: desvío de suma = 0.2847 > 0.02
- thinker_bateria: transitiva_7 s0 = 0.8571 < 0.9
- thinker_bateria: transitiva_7 s1 = 0.8952 < 0.9
- thinker_bateria: reversion_errores s0 = 6.6667 > 6.0
- thinker_bateria: desvío de transitiva_7 = 0.0464 > 0.02
- thinker_bateria: desvío de transitiva_6 = 0.4346 > 0.15
- scan_p1: val s1 = 0.3593 < 0.4
- scan_p1: val s2 = 0.3174 < 0.4
- scan_p1: val s3 = 0.1617 < 0.4
- scan_p1: val s4 = 0.1557 < 0.4
- scan_p1: desvío de val = 0.1976 > 0.07
- mlc: val s0 = 0.4633 < 0.5

Otras métricas (media ± desvío; mín.–máx.):
- vision_fashion: prequential 0.861 ± 0.003 (0.857–0.865); rasgos 256.000 ± 0.000 (256.000–256.000); neuronas 2570.200 ± 27.262 (2541.000–2601.000); val_memory 0.797 ± 0.005 (0.791–0.801); val_proj 0.881 ± 0.003 (0.877–0.885); val_local1 0.881 ± 0.003 (0.878–0.885)
- olvido_CD: old 0.849 ± 0.020 (0.820–0.872); new 0.823 ± 0.022 (0.802–0.850); min 0.584 ± 0.085 (0.480–0.670); drop 0.086 ± 0.018 (0.067–0.112); slow_all 0.845 ± 0.009 (0.831–0.853); fast_all 0.733 ± 0.009 (0.719–0.739); neuronas 2000.000 ± 0.000 (2000.000–2000.000)
- olvido_chainF: old 0.790 ± 0.046 (0.740–0.830); new 0.876 ± 0.035 (0.840–0.930); min 0.480 ± 0.083 (0.360–0.550); drop 0.101 ± 0.026 (0.065–0.128); slow_all 0.782 ± 0.020 (0.754–0.804); fast_all 0.662 ± 0.024 (0.642–0.704); neuronas 2000.000 ± 0.000 (2000.000–2000.000)
- anclas_L3_k3: columna_n3 0.846 ± 0.093 (0.697–0.910); exacta_n1 0.878 ± 0.074 (0.766–0.938); pureza 0.934 ± 0.041 (0.865–0.970); regla_con_oraculo 0.938 ± 0.081 (0.834–1.000)
- suma_mnist_3000: digito 0.763 ± 0.192 (0.561–0.972); auroc_digito 0.823 ± 0.128 (0.706–0.969); ece_digito 0.066 ± 0.053 (0.005–0.113)
- thinker_matriz_inverso: media 1.000 ± 0.000 (1.000–1.000); casos_bajo_0.95 0.000 ± 0.000 (0.000–0.000); ms_por_episodio 4.212 ± 0.408 (3.654–4.616); caso C0 f(x), todos los x 1.000 ± 0.000 (1.000–1.000); caso C1 v nunca compuesto, 1-2 saltos 1.000 ± 0.000 (1.000–1.000); caso C1 v nunca compuesto, 3-4 saltos 1.000 ± 0.000 (1.000–1.000); caso C2 x nunca compuesto 1.000 ± 0.000 (1.000–1.000); caso C3 5-8 saltos 1.000 ± 0.000 (1.000–1.000); caso C3 5-8 saltos, 16 distractores + 8 ruidos 1.000 ± 0.000 (1.000–1.000); caso C3 3 saltos, orden reverso 1.000 ± 0.000 (1.000–1.000); caso C3 3 saltos, hecho corregido 1.000 ± 0.000 (1.000–1.000); caso C3 3 saltos, distractores que apuntan a la cadena 1.000 ± 0.000 (1.000–1.000); caso C4 x nunca compuesto 1.000 ± 0.000 (1.000–1.000); caso C5 orden de 8, distancia >= 4 1.000 ± 0.000 (1.000–1.000); caso C6 5 eventos 1.000 ± 0.000 (1.000–1.000)
- thinker_matriz_mezclada: media 1.000 ± 0.000 (1.000–1.000); casos_bajo_0.95 0.000 ± 0.000 (0.000–0.000); ms_por_episodio 3.500 ± 0.143 (3.397–3.725); caso C0 f(x), todos los x 1.000 ± 0.000 (1.000–1.000); caso C1 v nunca compuesto, 1-2 saltos 1.000 ± 0.000 (1.000–1.000); caso C1 v nunca compuesto, 3-4 saltos 1.000 ± 0.000 (1.000–1.000); caso C2 x nunca compuesto 1.000 ± 0.000 (1.000–1.000); caso C3 5-8 saltos 1.000 ± 0.000 (1.000–1.000); caso C3 5-8 saltos, 16 distractores + 8 ruidos 1.000 ± 0.000 (1.000–1.000); caso C3 3 saltos, orden reverso 1.000 ± 0.000 (1.000–1.000); caso C3 3 saltos, hecho corregido 1.000 ± 0.000 (1.000–1.000); caso C3 3 saltos, distractores que apuntan a la cadena 1.000 ± 0.000 (1.000–1.000); caso C4 x nunca compuesto 1.000 ± 0.000 (1.000–1.000); caso C5 orden de 8, distancia >= 4 1.000 ± 0.000 (1.000–1.000); caso C6 5 eventos 1.000 ± 0.000 (1.000–1.000)
- thinker_bateria: transitiva_6 0.267 ± 0.435 (0.000–1.000); reversion_errores 4.333 ± 1.764 (2.000–6.667)
- mini_scan: train 0.993 ± 0.015 (0.967–1.000); ms_simbolo 4.540 ± 0.304 (4.207–4.947)
- scan_p1: vistos 0.338 ± 0.173 (0.150–0.580); token 0.684 ± 0.119 (0.563–0.844); sin_fin 0.090 ± 0.065 (0.000–0.162); lexico_ok 6.000 ± 0.000 (6.000–6.000); val largo 9-16 0.380 ± 0.218 (0.129–0.657); val largo 3-4 0.499 ± 0.295 (0.067–0.875); val largo 5-8 0.507 ± 0.246 (0.238–0.872); val largo 17+ 0.110 ± 0.194 (0.000–0.457); val largo 1-2 1.000 ± 0.000 (1.000–1.000)
- mlc: en_linea_final 0.240 ± 0.036 (0.195–0.295)
- texto: acierto_byte 0.582 ± 0.003 (0.578–0.586); bits_kn 1.891 ± 0.010 (1.883–1.907); brecha_kn 1.884 ± 0.012 (1.867–1.900); orden_kn 6.800 ± 0.447 (6.000–7.000); neuronas 17859.200 ± 197.006 (17718.000–18207.000)

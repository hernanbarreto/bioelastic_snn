# Batería de estabilidad — 1f1680d36a92

Generado por `experiments/exp_estabilidad.py`; partición de validación, nunca test.

### Modo rapido — 1f1680d36a92 (2026-12-10 23:22:14, validación, semillas 0,1,2,3,4)

| Área | Prueba | Métrica | Media ± desvío | Peor semilla | Ventana final | Deterioro máx. | Min/semilla | Estable |
|---|---|---|---|---|---|---|---|---|
| percepción | vision_fashion (n=5) | val | 0.885 ± 0.003 | 0.882 | 0.883 | 0.024 | 1.3 | sí |
| percepción | sin_etiquetas (n=5) | val | 0.719 ± 0.045 | 0.645 | — | — | 0.3 | — |
| memoria y olvido | olvido_CD (n=5) | all | 0.834 ± 0.007 | 0.826 | 0.817 | 0.002 | 1.3 | sí |
| memoria y olvido | olvido_chainF (n=5) | all | 0.774 ± 0.017 | 0.746 | 0.896 | 0.100 | 1.4 | sí |
| anclas y símbolos | anclas_L3_k3 (n=5) | exacta_n3 | 0.777 ± 0.025 | 0.756 | 0.960 | 0.000 | 2.9 | sí |
| sumas con imágenes | suma_mnist_3000 (n=5) | suma | 0.954 ± 0.005 | 0.947 | 0.930 | 0.018 | 1.1 | sí |
| razonamiento (Thinker) | thinker_matriz_inverso (n=5) | peor | 1.000 ± 0.000 | 1.000 | — | — | 0.9 | sí |
| razonamiento (Thinker) | thinker_matriz_mezclada (n=5) | peor | 1.000 ± 0.000 | 1.000 | — | — | 0.9 | sí |
| razonamiento (Thinker) | thinker_bateria (n=5) | transitiva_7 | 0.978 ± 0.012 | 0.957 | — | — | 0.0 | **NO** |
| composición | mini_scan (n=5) | val | 0.989 ± 0.016 | 0.971 | — | — | 0.5 | sí |
| composición | scan_p1 (n=5) | val | 0.327 ± 0.198 | 0.156 | 0.327 | 0.000 | 4.3 | **NO** |
| composición | mlc (n=5) | val | 0.553 ± 0.056 | 0.463 | 0.240 | 0.060 | 2.2 | **NO** |
| lenguaje | texto (n=5) | bits (menos es mejor) | 3.775 ± 0.016 | 3.793 | 0.594 | 0.018 | 2.3 | sí |

Costo total medido: 97 min (un proceso, 2 CPU). Criterios: estabilidad_criterios.json (aprobado el 2026-12-08 por el coordinador, con la autorización de Hernán, sobre la línea de base e4d47b2 (rápido, 5 semillas)).

No estable:
- thinker_bateria: desvío de transitiva_6 = 0.3651 > 0.15
- scan_p1: val s1 = 0.3593 < 0.4
- scan_p1: val s2 = 0.3174 < 0.4
- scan_p1: val s3 = 0.1617 < 0.4
- scan_p1: val s4 = 0.1557 < 0.4
- scan_p1: desvío de val = 0.1976 > 0.07
- mlc: val s0 = 0.4633 < 0.5

Otras métricas (media ± desvío; mín.–máx.):
- vision_fashion: prequential 0.861 ± 0.003 (0.857–0.865); rasgos 256.000 ± 0.000 (256.000–256.000); neuronas 2570.200 ± 27.262 (2541.000–2601.000); val_memory 0.797 ± 0.005 (0.791–0.801); val_proj 0.881 ± 0.003 (0.877–0.885); val_local1 0.881 ± 0.003 (0.878–0.885)
- sin_etiquetas: val_anclas 0.610 ± 0.028 (0.579–0.640); ganancia 0.109 ± 0.039 (0.066–0.151); val_antes 0.710 ± 0.016 (0.688–0.730); neuronas 268.800 ± 8.701 (254.000–276.000)
- olvido_CD: old 0.853 ± 0.017 (0.828–0.872); new 0.815 ± 0.020 (0.783–0.833); min 0.558 ± 0.088 (0.440–0.670); drop 0.083 ± 0.016 (0.057–0.102); slow_all 0.839 ± 0.010 (0.826–0.847); fast_all 0.733 ± 0.009 (0.719–0.739); neuronas 2000.000 ± 0.000 (2000.000–2000.000)
- olvido_chainF: old 0.778 ± 0.037 (0.730–0.820); new 0.874 ± 0.038 (0.840–0.930); min 0.518 ± 0.063 (0.440–0.570); drop 0.098 ± 0.022 (0.082–0.133); slow_all 0.778 ± 0.017 (0.750–0.794); fast_all 0.662 ± 0.024 (0.642–0.704); neuronas 2000.000 ± 0.000 (2000.000–2000.000)
- anclas_L3_k3: columna_n3 0.901 ± 0.015 (0.889–0.923); exacta_n1 0.920 ± 0.012 (0.902–0.932); pureza 0.957 ± 0.006 (0.949–0.966); regla_con_oraculo 0.998 ± 0.005 (0.988–1.000)
- suma_mnist_3000: digito 0.976 ± 0.003 (0.973–0.980); auroc_digito 0.968 ± 0.003 (0.965–0.972); ece_digito 0.008 ± 0.004 (0.004–0.013)
- thinker_matriz_inverso: media 1.000 ± 0.000 (1.000–1.000); casos_bajo_0.95 0.000 ± 0.000 (0.000–0.000); ms_por_episodio 4.504 ± 0.257 (4.269–4.919); caso C0 f(x), todos los x 1.000 ± 0.000 (1.000–1.000); caso C1 v nunca compuesto, 1-2 saltos 1.000 ± 0.000 (1.000–1.000); caso C1 v nunca compuesto, 3-4 saltos 1.000 ± 0.000 (1.000–1.000); caso C2 x nunca compuesto 1.000 ± 0.000 (1.000–1.000); caso C3 5-8 saltos 1.000 ± 0.000 (1.000–1.000); caso C3 5-8 saltos, 16 distractores + 8 ruidos 1.000 ± 0.000 (1.000–1.000); caso C3 3 saltos, orden reverso 1.000 ± 0.000 (1.000–1.000); caso C3 3 saltos, hecho corregido 1.000 ± 0.000 (1.000–1.000); caso C3 3 saltos, distractores que apuntan a la cadena 1.000 ± 0.000 (1.000–1.000); caso C4 x nunca compuesto 1.000 ± 0.000 (1.000–1.000); caso C5 orden de 8, distancia >= 4 1.000 ± 0.000 (1.000–1.000); caso C6 5 eventos 1.000 ± 0.000 (1.000–1.000)
- thinker_matriz_mezclada: media 1.000 ± 0.000 (1.000–1.000); casos_bajo_0.95 0.000 ± 0.000 (0.000–0.000); ms_por_episodio 4.165 ± 0.311 (3.790–4.624); caso C0 f(x), todos los x 1.000 ± 0.000 (1.000–1.000); caso C1 v nunca compuesto, 1-2 saltos 1.000 ± 0.000 (1.000–1.000); caso C1 v nunca compuesto, 3-4 saltos 1.000 ± 0.000 (1.000–1.000); caso C2 x nunca compuesto 1.000 ± 0.000 (1.000–1.000); caso C3 5-8 saltos 1.000 ± 0.000 (1.000–1.000); caso C3 5-8 saltos, 16 distractores + 8 ruidos 1.000 ± 0.000 (1.000–1.000); caso C3 3 saltos, orden reverso 1.000 ± 0.000 (1.000–1.000); caso C3 3 saltos, hecho corregido 1.000 ± 0.000 (1.000–1.000); caso C3 3 saltos, distractores que apuntan a la cadena 1.000 ± 0.000 (1.000–1.000); caso C4 x nunca compuesto 1.000 ± 0.000 (1.000–1.000); caso C5 orden de 8, distancia >= 4 1.000 ± 0.000 (1.000–1.000); caso C6 5 eventos 1.000 ± 0.000 (1.000–1.000)
- thinker_bateria: transitiva_6 0.733 ± 0.365 (0.333–1.000); reversion_errores 2.133 ± 0.837 (1.333–3.333)
- mini_scan: train 0.993 ± 0.015 (0.967–1.000); ms_simbolo 4.767 ± 0.430 (4.383–5.499)
- scan_p1: vistos 0.338 ± 0.173 (0.150–0.580); token 0.684 ± 0.119 (0.563–0.844); sin_fin 0.090 ± 0.065 (0.000–0.162); lexico_ok 6.000 ± 0.000 (6.000–6.000); val largo 9-16 0.380 ± 0.218 (0.129–0.657); val largo 3-4 0.499 ± 0.295 (0.067–0.875); val largo 5-8 0.507 ± 0.246 (0.238–0.872); val largo 17+ 0.110 ± 0.194 (0.000–0.457); val largo 1-2 1.000 ± 0.000 (1.000–1.000)
- mlc: en_linea_final 0.240 ± 0.036 (0.195–0.295)
- texto: acierto_byte 0.582 ± 0.003 (0.578–0.586); bits_kn 1.891 ± 0.010 (1.883–1.907); brecha_kn 1.884 ± 0.012 (1.867–1.900); orden_kn 6.800 ± 0.447 (6.000–7.000); neuronas 17859.200 ± 197.006 (17718.000–18207.000)

### Modo completo — 1f1680d36a92 (2026-12-10 23:31:20, validación, semillas 0,1,2,3,4)

| Área | Prueba | Métrica | Media ± desvío | Peor semilla | Ventana final | Deterioro máx. | Min/semilla | Estable |
|---|---|---|---|---|---|---|---|---|
| memoria y olvido | olvido_cambio_etiqueta (n=5) | full_swapped_end | 0.833 ± 0.116 | 0.635 | 0.898 | 0.012 | 0.8 | — |
| memoria y olvido | split_cifar10_M200 (n=5) | acc | 0.372 ± 0.007 | 0.363 | — | — | 7.2 | — |
| razonamiento (Thinker) | thinker_matriz_bloques (n=3) | peor | 1.000 ± 0.000 | 1.000 | — | — | 1.6 | — |

Costo total medido: 44 min (un proceso, 2 CPU). Criterios: sin fijar (sólo se mide).
Sin correr: vision_fashion, vision_mnist, vision_cifar10_d3, sin_etiquetas, olvido_CD, olvido_chainF, olvido_renombre, split_fashion, flujo_continuo, anclas_L3_k3, suma_mnist_27500, suma_mnist_N2, thinker_matriz_inverso, thinker_matriz_mezclada, thinker_bateria, harlow, mini_scan, scan_p1, mlc, texto. Incompletas: thinker_matriz_bloques.

Otras métricas (media ± desvío; mín.–máx.):
- olvido_cambio_etiqueta: full_swapped_mid 0.048 ± 0.014 (0.025–0.065); full_kept_end 0.952 ± 0.014 (0.935–0.970); full_kept_drop -0.005 ± 0.005 (-0.010–0.000); neuronas 2000.000 ± 0.000 (2000.000–2000.000)
- split_cifar10_M200: forgetting 0.398 ± 0.017 (0.381–0.426); learn_acc 0.689 ± 0.017 (0.667–0.715); slow_acc 0.371 ± 0.011 (0.364–0.390); fast_acc 0.193 ± 0.016 (0.176–0.210)
- thinker_matriz_bloques: media 1.000 ± 0.000 (1.000–1.000); casos_bajo_0.95 0.000 ± 0.000 (0.000–0.000); ms_por_episodio 4.204 ± 0.154 (4.034–4.335); caso C0 f(x), todos los x 1.000 ± 0.000 (1.000–1.000); caso C1 v nunca compuesto, 1-2 saltos 1.000 ± 0.000 (1.000–1.000); caso C1 v nunca compuesto, 3-4 saltos 1.000 ± 0.000 (1.000–1.000); caso C2 x nunca compuesto 1.000 ± 0.000 (1.000–1.000); caso C3 5-8 saltos 1.000 ± 0.000 (1.000–1.000); caso C3 5-8 saltos, 16 distractores + 8 ruidos 1.000 ± 0.000 (1.000–1.000); caso C3 3 saltos, orden reverso 1.000 ± 0.000 (1.000–1.000); caso C3 3 saltos, hecho corregido 1.000 ± 0.000 (1.000–1.000); caso C3 3 saltos, distractores que apuntan a la cadena 1.000 ± 0.000 (1.000–1.000); caso C4 x nunca compuesto 1.000 ± 0.000 (1.000–1.000); caso C5 orden de 8, distancia >= 4 1.000 ± 0.000 (1.000–1.000); caso C6 5 eventos 1.000 ± 0.000 (1.000–1.000)

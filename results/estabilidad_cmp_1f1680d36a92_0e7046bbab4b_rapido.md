# Estabilidad: 1f1680d36a92 → 0e7046bbab4b (modo rapido)

Empeoró = la caída media pareada por semilla pasa 1 × el desvío entre semillas de A, o una semilla que en A pasa su piso de estabilidad en B no lo pasa.

| Prueba | Métrica | A | B | Caída | Ruido | Marca |
|---|---|---|---|---|---|---|
| vision_fashion | val | 0.885 | 0.885 | 0.000 | 0.003 |  |
| sin_etiquetas | val | 0.719 | 0.719 | 0.000 | 0.045 |  |
| olvido_CD | all | 0.834 | 0.834 | 0.000 | 0.007 |  |
| olvido_chainF | all | 0.774 | 0.774 | 0.000 | 0.017 |  |
| anclas_L3_k3 | exacta_n3 | 0.777 | 0.777 | 0.000 | 0.025 |  |
| suma_mnist_3000 | suma | 0.954 | 0.954 | 0.000 | 0.005 |  |
| thinker_matriz_inverso | peor | 1.000 | 1.000 | 0.000 | 0.000 |  |
| thinker_matriz_inverso | ms_por_episodio | 4.504 | 3.968 | -0.536 | 0.257 | mejoró |
| thinker_matriz_mezclada | peor | 1.000 | 1.000 | 0.000 | 0.000 |  |
| thinker_matriz_mezclada | ms_por_episodio | 4.165 | 3.421 | -0.743 | 0.311 | mejoró |
| thinker_bateria | transitiva_7 | 0.978 | 0.978 | 0.000 | 0.012 |  |
| mini_scan | val | 0.989 | 0.989 | 0.000 | 0.016 |  |
| mini_scan | ms_simbolo | 4.767 | 3.658 | 1.109 | 0.430 | **EMPEORÓ** |
| scan_p1 | val | 0.327 | 0.327 | 0.000 | 0.198 |  |
| mlc | val | 0.553 | 0.553 | 0.000 | 0.056 |  |
| texto | bits | 3.775 | 3.775 | 0.000 | 0.016 |  |

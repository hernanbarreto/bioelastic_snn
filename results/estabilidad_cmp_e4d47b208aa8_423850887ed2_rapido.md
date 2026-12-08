# Estabilidad: e4d47b208aa8 → 423850887ed2 (modo rapido)

Empeoró = la caída media pareada por semilla pasa 1 × el desvío entre semillas (el mayor de los dos).

| Prueba | Métrica | A | B | Caída | Ruido | Marca |
|---|---|---|---|---|---|---|
| vision_fashion | val | 0.885 | 0.885 | 0.000 | 0.003 |  |
| olvido_CD | all | 0.836 | 0.836 | 0.000 | 0.006 |  |
| olvido_chainF | all | 0.772 | 0.772 | 0.000 | 0.021 |  |
| anclas_L3_k3 | exacta_n3 | 0.671 | 0.671 | 0.000 | 0.177 |  |
| suma_mnist_3000 | suma | 0.630 | 0.630 | 0.000 | 0.285 |  |
| thinker_matriz_inverso | peor | 1.000 | 1.000 | 0.000 | 0.000 |  |
| thinker_matriz_mezclada | peor | 1.000 | 1.000 | 0.000 | 0.000 |  |
| thinker_bateria | transitiva_7 | 0.960 | 0.919 | 0.041 | 0.046 |  |
| thinker_bateria | costo (min por semilla) | 0.008 | 0.018 | 0.010 | 0.008 | **EMPEORÓ** |
| mini_scan | val | 0.989 | 0.989 | 0.000 | 0.016 |  |
| mini_scan | ms_simbolo | 4.150 | 4.540 | -0.389 | 0.304 | mejoró |
| scan_p1 | val | 0.327 | 0.327 | 0.000 | 0.198 |  |
| mlc | val | 0.553 | 0.553 | 0.000 | 0.056 |  |
| texto | bits | 3.775 | 3.775 | 0.000 | 0.016 |  |

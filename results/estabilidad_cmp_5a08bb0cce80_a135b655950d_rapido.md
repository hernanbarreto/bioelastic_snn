# Estabilidad: 5a08bb0cce80 → a135b655950d (modo rapido)

Empeoró = la caída media pareada por semilla pasa 1 × el desvío entre semillas (el mayor de los dos).

| Prueba | Métrica | A | B | Caída | Ruido | Marca |
|---|---|---|---|---|---|---|
| vision_fashion | val | 0.885 | 0.885 | 0.000 | 0.003 |  |
| olvido_CD | all | 0.836 | 0.836 | 0.000 | 0.006 |  |
| olvido_chainF | all | 0.772 | 0.772 | 0.000 | 0.021 |  |
| anclas_L3_k3 | exacta_n3 | 0.671 | 0.671 | 0.000 | 0.177 |  |
| suma_mnist_3000 | suma | 0.954 | 0.954 | 0.000 | 0.005 |  |
| thinker_matriz_inverso | peor | 1.000 | 1.000 | 0.000 | 0.000 |  |
| thinker_matriz_mezclada | peor | 1.000 | 1.000 | 0.000 | 0.000 |  |
| thinker_matriz_mezclada | ms_por_episodio | 3.569 | 4.087 | 0.518 | 0.138 | **EMPEORÓ** |
| thinker_bateria | transitiva_7 | 0.919 | 0.983 | -0.064 | 0.046 | mejoró |
| thinker_bateria | reversion_errores | 4.333 | 2.133 | -2.200 | 1.764 | mejoró |
| mini_scan | val | 0.989 | 0.989 | 0.000 | 0.016 |  |
| mini_scan | ms_simbolo | 4.214 | 4.956 | -0.742 | 0.575 | mejoró |
| scan_p1 | val | 0.327 | 0.327 | 0.000 | 0.198 |  |
| mlc | val | 0.553 | 0.553 | 0.000 | 0.056 |  |
| texto | bits | 3.775 | 3.775 | 0.000 | 0.016 |  |

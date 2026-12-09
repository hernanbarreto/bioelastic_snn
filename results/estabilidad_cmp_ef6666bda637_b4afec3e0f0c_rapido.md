# Estabilidad: ef6666bda637 → b4afec3e0f0c (modo rapido)

Empeoró = la caída media pareada por semilla pasa 1 × el desvío entre semillas (el mayor de los dos).

| Prueba | Métrica | A | B | Caída | Ruido | Marca |
|---|---|---|---|---|---|---|
| vision_fashion | val | 0.885 | 0.885 | 0.000 | 0.003 |  |
| olvido_CD | all | 0.836 | 0.834 | 0.002 | 0.007 |  |
| olvido_CD | deterioro_max (ventanas) | 0.000 | 0.002 | 0.002 | 0.000 | **EMPEORÓ** |
| olvido_chainF | all | 0.772 | 0.774 | -0.002 | 0.021 |  |
| anclas_L3_k3 | exacta_n3 | 0.777 | 0.777 | 0.000 | 0.025 |  |
| suma_mnist_3000 | suma | 0.954 | 0.954 | 0.000 | 0.005 |  |
| thinker_matriz_inverso | peor | 1.000 | 1.000 | 0.000 | 0.000 |  |
| thinker_matriz_mezclada | peor | 1.000 | 1.000 | 0.000 | 0.000 |  |
| thinker_bateria | transitiva_7 | 0.978 | 0.978 | 0.000 | 0.012 |  |
| mini_scan | val | 0.989 | 0.989 | 0.000 | 0.016 |  |
| scan_p1 | val | 0.327 | 0.327 | 0.000 | 0.198 |  |
| mlc | val | 0.553 | 0.553 | 0.000 | 0.056 |  |
| texto | bits | 3.775 | 3.775 | 0.000 | 0.016 |  |

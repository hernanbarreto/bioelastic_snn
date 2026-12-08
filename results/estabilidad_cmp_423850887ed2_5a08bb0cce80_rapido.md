# Estabilidad: 423850887ed2 → 5a08bb0cce80 (modo rapido)

Empeoró = la caída media pareada por semilla pasa 1 × el desvío entre semillas (el mayor de los dos).

| Prueba | Métrica | A | B | Caída | Ruido | Marca |
|---|---|---|---|---|---|---|
| vision_fashion | val | 0.885 | 0.885 | 0.000 | 0.003 |  |
| olvido_CD | all | 0.836 | 0.836 | 0.000 | 0.006 |  |
| olvido_chainF | all | 0.772 | 0.772 | 0.000 | 0.021 |  |
| anclas_L3_k3 | exacta_n3 | 0.671 | 0.671 | 0.000 | 0.177 |  |
| suma_mnist_3000 | suma | 0.630 | 0.954 | -0.324 | 0.285 | mejoró |
| suma_mnist_3000 | digito | 0.763 | 0.976 | -0.214 | 0.192 | mejoró |
| suma_mnist_3000 | auroc_digito | 0.823 | 0.968 | -0.145 | 0.128 | mejoró |
| suma_mnist_3000 | ece_digito | 0.066 | 0.008 | -0.058 | 0.053 | mejoró |
| suma_mnist_3000 | deterioro_max (ventanas) | 0.000 | 0.018 | 0.018 | 0.000 | **EMPEORÓ** |
| thinker_matriz_inverso | peor | 1.000 | 1.000 | 0.000 | 0.000 |  |
| thinker_matriz_mezclada | peor | 1.000 | 1.000 | 0.000 | 0.000 |  |
| thinker_bateria | transitiva_7 | 0.919 | 0.919 | 0.000 | 0.046 |  |
| mini_scan | val | 0.989 | 0.989 | 0.000 | 0.016 |  |
| scan_p1 | val | 0.327 | 0.327 | 0.000 | 0.198 |  |
| mlc | val | 0.553 | 0.553 | 0.000 | 0.056 |  |
| texto | bits | 3.775 | 3.775 | 0.000 | 0.016 |  |

# Estabilidad: cbb9db032f87 → a32af62a8286 (modo rapido)

Empeoró = la caída media pareada por semilla pasa 1 × el desvío entre semillas (el mayor de los dos).

| Prueba | Métrica | A | B | Caída | Ruido | Marca |
|---|---|---|---|---|---|---|
| anclas_L3_k3 | exacta_n3 | 0.671 | 0.777 | -0.106 | 0.177 |  |
| suma_mnist_3000 | suma | 0.954 | 0.954 | 0.000 | 0.005 |  |
| thinker_matriz_inverso | peor | 1.000 | 1.000 | 0.000 | 0.000 |  |
| thinker_matriz_mezclada | peor | 1.000 | 1.000 | 0.000 | 0.000 |  |
| thinker_bateria | transitiva_7 | 0.978 | 0.978 | 0.000 | 0.012 |  |
| mini_scan | val | 0.989 | 0.989 | 0.000 | 0.016 |  |
| mini_scan | ms_simbolo | 4.778 | 4.219 | 0.559 | 0.405 | **EMPEORÓ** |
| scan_p1 | val | 0.327 | 0.327 | 0.000 | 0.198 |  |
| mlc | val | 0.553 | 0.553 | 0.000 | 0.056 |  |

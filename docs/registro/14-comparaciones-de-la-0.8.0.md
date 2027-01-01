[Registro experimental](README.md) · Comparaciones de la versión 0.8.0

# Comparaciones de la 0.8.0

La 0.8.0 contra la 0.7.0, de a pares con la misma semilla y con semillas nuevas. Los criterios se escribieron antes (`experiments/candidato_criterios.json`). El README informa solo los valores de la versión vigente. Lo que pone cada pieza está en [6.47](06c-resultados-6.36-a-6.43.md#647-del-examen-al-candidato-qué-se-confirmó-qué-dañó-y-qué-lo-arregla) y [6.48](06c-resultados-6.36-a-6.43.md#648-la-080-saber-que-sabe). La comparación con otros métodos es la de la [0.6.0](12-comparaciones-de-la-0.6.0.md) y no se repitió.

La diferencia es la 0.8.0 menos la 0.7.0, con IC del 97.5 %. En negrita, el valor que gana de forma demostrada; la fila entera, donde la 0.8.0 pierde.

**[falta: acrobot, montana, montana_lenta, atrapar, pong, esquivar, buscar, sesion, breakout, quietud, quietud_carro, cambio_espejo, cambio_ciclo, cambio_par, cambio_doble, pong_espejo, alterna, queda, secuencia, elegir, calle]** Esos mundos no cerraron. Cada uno se agrega con todas sus vidas.

| Mundo | Medida | Pares | 0.8.0 | 0.7.0 | Diferencia |
|---|---|---|---|---|---|
| W4, supervivencia | mueren | 3000 | 0.028 | 0.027 | +0.000 [−0.009, 0.010] |
| W4, supervivencia | mueren antes de 10 000 pasos | 3000 | 0.006 | 0.003 | +0.003 [−0.001, 0.007] |
| **W4, supervivencia** | **acierto al anticipar** | 3000 | 0.9607 | **0.9620** | **−0.0013 [−0.0019, −0.0008]** |
| W4, supervivencia | acierto con reglas nunca vistas | 2994 | 0.9019 | 0.9043 | −0.0024 [−0.0049, 0.0002] |
| CartPole | pasos en dominarlo | 200 | **19 946** | 32 984 | −13 038 [−14 949, −11 126] |
| CartPole | terminan sin fallar | 200 | **0.895** | 0.105 | +0.790 [0.725, 0.855] |
| CartPole | acierto en el último quinto | 200 | **0.9874** | 0.8328 | +0.1546 [0.1309, 0.1782] |
| CartPole | examen final | 200 | 0.9995 | 0.9995 | +0.0000 [−0.0014, 0.0014] |
| CartPole | retorno final | 200 | **468.3** | 460.1 | +8.3 [6.8, 9.7] |
| Juegos opuestos, vuelven los tres | Pong la primera vez, primeros 40 | 200 | 0.857 | 0.836 | +0.021 [−0.002, 0.043] |
| Juegos opuestos, vuelven los tres | el espejo al volver, primeros 40 | 200 | **0.969** | 0.945 | +0.024 [0.001, 0.047] |
| Juegos opuestos, vuelven los tres | Atrapar al volver, primeros 40 | 200 | **0.928** | 0.888 | +0.040 [0.000, 0.079] |
| Juegos opuestos, vuelven los tres | Pong al volver, primeros 40 | 200 | **0.965** | 0.912 | +0.053 [0.024, 0.081] |
| Juegos opuestos, vuelven los tres | examen final de Atrapar | 200 | 0.909 | 0.904 | +0.005 [−0.048, 0.058] |
| Juegos opuestos, vuelven los tres | examen final del espejo | 200 | **0.987** | 0.743 | +0.244 [0.189, 0.299] |
| Juegos opuestos, vuelven los tres | examen final de Pong | 200 | **0.997** | 0.994 | +0.003 [0.000, 0.005] |
| Juegos opuestos, vuelven dos | Pong la primera vez, primeros 40 | 200 | 0.857 | 0.838 | +0.020 [−0.004, 0.043] |
| Juegos opuestos, vuelven dos | Atrapar al volver, primeros 40 | 200 | **0.861** | 0.611 | +0.250 [0.192, 0.307] |
| Juegos opuestos, vuelven dos | Pong al volver, primeros 40 | 200 | 0.938 | 0.925 | +0.013 [−0.020, 0.046] |
| Juegos opuestos, vuelven dos | examen final de Atrapar | 200 | **0.940** | 0.879 | +0.061 [0.017, 0.105] |
| Juegos opuestos, vuelven dos | examen final del espejo | 200 | **0.981** | 0.798 | +0.183 [0.134, 0.231] |
| Juegos opuestos, vuelven dos | examen final de Pong | 200 | **0.997** | 0.993 | +0.003 [0.000, 0.006] |
| Familia, con símbolo | pasos en dominar los tres | 200 | 17 801 | 17 149 | +652 [−233, 1 538] |
| Familia, con símbolo | pasos del tercer juego | 200 | 8 406 | 8 176 | +229 [−594, 1 052] |
| Familia, con símbolo | examen final de Atrapar | 200 | 0.986 | 0.979 | +0.007 [−0.003, 0.017] |
| Familia, con símbolo | examen final de CartPole | 200 | **0.994** | 0.975 | +0.019 [0.003, 0.035] |
| Familia, con símbolo | examen final de Pong | 200 | 0.980 | 0.977 | +0.003 [−0.016, 0.021] |
| Familia, sin símbolo | pasos en dominar los tres | 200 | **24 921** | 27 507 | −2 586 [−4 333, −838] |
| Familia, sin símbolo | pasos del tercer juego | 200 | 9 347 | 9 535 | −188 [−1 352, 977] |
| Familia, sin símbolo | examen final de Atrapar | 200 | **0.982** | 0.969 | +0.013 [0.000, 0.026] |
| Familia, sin símbolo | examen final de CartPole | 200 | **0.936** | 0.726 | +0.210 [0.156, 0.264] |
| Familia, sin símbolo | examen final de Pong | 200 | **0.994** | 0.985 | +0.010 [0.002, 0.017] |

## Lo que pierde

- **W4, supervivencia, acierto al anticipar:** 0.9620 a 0.9607, −0.0013 [−0.0019, −0.0008].

Son muchas medidas y cada intervalo es propio: con esta cantidad, alguna diferencia demostrada puede ser del azar. Deciden las tres principales escritas antes: CartPole sin caídas, Atrapar al volver después de Pong y CartPole al final en la familia sin símbolo.

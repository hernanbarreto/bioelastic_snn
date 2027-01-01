[Registro experimental](README.md) · Comparaciones de la versión 0.7.0

# Comparaciones de la 0.7.0

La 0.7.0 contra la 0.6.0, de a pares con la misma semilla. El README informa solo los valores de la versión vigente. El detalle de cada mundo, con lo que pone cada pieza, está en [6.43](06c-resultados-6.36-a-6.43.md#643-la-060-horizonte-aprendido-y-repaso-hacia-atrás). La comparación con otros métodos es la de la [0.6.0](12-comparaciones-de-la-0.6.0.md) y no se repitió.

La diferencia es la 0.7.0 menos la 0.6.0, con IC del 97.5 %. En negrita, el valor que gana de forma demostrada; la fila entera, donde la 0.7.0 pierde.

| Mundo | Medida | Pares | 0.7.0 | 0.6.0 | Diferencia |
|---|---|---|---|---|---|
| W4, supervivencia | vidas idénticas | 3 000 | 3 000 | | cambian menos de 0.12 % |
| Actos invertidos | primeros 40 al cambiar | 200 | **0.971** | 0.175 | +0.796 [0.783, 0.808] |
| Actos invertidos | primeros 40 al volver | 200 | **0.984** | 0.238 | +0.746 [0.725, 0.768] |
| Actos invertidos | pasos en dominar el cambiado | 200 | **523** | 3 109 | −2 585 [−2 768, −2 403] |
| Actos rotados | primeros 40 al cambiar | 150 | **0.959** | 0.049 | +0.910 [0.892, 0.927] |
| Actos rotados | primeros 40 al volver | 150 | **0.959** | 0.488 | +0.471 [0.412, 0.531] |
| Actos rotados | pasos en dominar el cambiado | 150 | **511** | 5 240 | −4 728 [−4 950, −4 507] |
| Actos permutados | primeros 40 al cambiar | 200 | **0.957** | 0.194 | +0.764 [0.742, 0.785] |
| Actos permutados | primeros 40 al volver | 200 | **0.952** | 0.447 | +0.505 [0.469, 0.541] |
| Actos permutados | pasos en dominar el cambiado | 200 | **575** | 6 096 | −5 522 [−5 775, −5 268] |
| **Cada acto mueve el doble** | **acierto al final de esa fase** | 60 | 0.471 | **0.513** | **−0.042 [−0.073, −0.012]** |
| **Cada acto mueve el doble** | **primeros 40 al volver** | 60 | 0.700 | **0.774** | **−0.075 [−0.141, −0.008]** |
| Pong con los mandos invertidos | pasos en dominarlo | 60 | **11 519** | 16 256 | −4 737 [−6 104, −3 369] |
| Atrapar, su espejo, Pong y Atrapar | primeros 40 al volver | 200 | **0.595** | 0.265 | +0.330 [0.273, 0.387] |
| **Atrapar, su espejo, Pong y Atrapar** | **sabe Pong al terminar la vida, examen de siempre** | 200 | 0.912 | **0.985** | **−0.073 [−0.108, −0.037]** |
| Familia, con símbolo | pasos en dominar los tres | 200 | **17 189** | 19 240 | −2 050 [−2 898, −1 203] |
| Familia, con símbolo | pasos del tercer juego | 200 | 8 114 | 8 068 | +46 [−651, 744] |
| Familia, sin símbolo | pasos en dominar los tres | 200 | 27 789 | 27 763 | +26 [−1 518, 1 570] |
| **Familia, sin símbolo** | **pasos del tercer juego** | 200 | 9 375 | **8 234** | **+1 141 [200, 2 081]** |
| Familia del espejo | pasos en dominar los tres | 200 | **11 293** | 18 213 | −6 920 [−8 292, −5 548] |
| Familia del espejo | pasos del tercer juego | 200 | 8 522 | 9 440 | −918 [−2 032, 195] |
| Secuencia | pasos en dominar los cinco | 300 | 44 084 | 44 724 | −640 [−3 306, 2 026] |
| **Secuencia** | **pasos en dominar CartPole la primera vez** | 300 | 6 400 | **6 072** | **+327 [30, 625]** |
| Secuencia | acierto en las visitas | 300 | 0.941 | 0.941 | −0.000 [−0.004, 0.004] |
| Pong | pasos en dominarlo | 200 | **12 055** | 13 413 | −1 358 [−2 178, −537] |
| Pong | nivel alcanzado, de 30 | 200 | 16.1 | 16.1 | −0.1 [−0.3, 0.2] |
| Pong | terminan sin fallos | 200 | 0.885 | 0.885 | 0.000 [−0.070, 0.070] |
| Atrapar | pasos en dominarlo | 300 | **2 044** | 3 072 | −1 028 [−1 161, −895] |
| Atrapar | acierto final | 300 | **0.990** | 0.983 | +0.007 [0.006, 0.008] |
| CartPole | pasos en dominarlo | 200 | 31 848 | 33 257 | −1 409 [−3 939, 1 120] |
| CartPole | retorno final | 200 | 461.4 | 460.1 | +1.3 [−0.9, 3.6] |
| CartPole | terminan sin fallos | 200 | 0.115 | 0.115 | 0.000 [−0.073, 0.073] |
| MountainCar | pasos en dominarlo | 100 | 13 654 | 14 227 | −573 [−3 320, 2 174] |
| MountainCar | retorno final | 100 | −131.1 | −133.6 | +2.5 [−1.3, 6.2] |
| MountainCar | terminan sin fallos | 100 | 0.840 | 0.920 | −0.080 [−0.181, 0.021] |
| Acrobot | pasos en dominarlo | 300 | 4 800 | 4 868 | −68 [−316, 181] |
| Acrobot | retorno final | 300 | −107.5 | −103.8 | −3.7 [−7.9, 0.5] |
| Acrobot | terminan sin fallos | 300 | 0.943 | 0.963 | −0.020 [−0.058, 0.018] |
| Pong con cruce | pasos en dominar la regla nueva | 100 | 6 089 | 6 229 | −140 [−845, 565] |
| Pong con cruce | pasos en volver a dominar la primera | 100 | 5 990 | 5 615 | +376 [−129, 880] |
| Esquivar | acierto final | 100 | **0.983** | 0.927 | +0.057 [0.054, 0.059] |
| Esquivar | pasos en dominarlo | 100 | **2 269** | 8 975 | −6 706 [−8 033, −5 379] |
| Buscar | acierto final | 100 | **0.927** | 0.778 | +0.148 [0.123, 0.174] |
| Buscar | pasos en dominarlo | 100 | **5 440** | 14 510 | −9 070 [−10 283, −7 857] |
| Pong, minutos 5 a 20 | acierto | 100 | **0.914** | 0.855 | +0.059 [0.033, 0.084] |
| Breakout | ladrillos por episodio al final | 30 | 8.3 | 8.6 | −0.3 [−1.9, 1.3] |

**Lo que saben al terminar la vida**, con el examen corregido (`experiments/examen_percibe_criterios.json`), en la familia del espejo: Atrapar 0.111 → 0.702; vidas que saben los dos juegos opuestos, 4 → 123 de 200. Con el examen de siempre, 0.507 y 73.

## Lo que pierde

- **Pong después de volver a Atrapar.** Con el examen corregido, 0.985 → 0.911 (−0.074 [−0.109, −0.038]); 22 de 200 vidas quedan por debajo de 0.5, contra ninguna.
- **El tercer juego de la familia sin símbolo** tarda más. El total de los tres empata.
- **La primera vez que domina CartPole en la secuencia** tarda más. El total de los cinco empata.
- **Cuando cada acto mueve el doble** acierta menos, durante y al volver. Ninguna de las dos versiones domina ese cambio.
- **Sin demostrar, y para el mismo lado:** terminan sin fallos 84 contra 92 de 100 vidas en MountainCar y 94.3 % contra 96.3 % en Acrobot, donde quedan en una solución lenta 38 contra 22 de 300 (p 0.033). En Pong ya dominado y sin cambios, 23 contra 27 de 40. **Con semillas nuevas no se repitió en ninguno de los dos que se volvieron a medir:** en MountainCar, 300 pares, terminan sin fallos 265 contra 268 (−1.0 punto [−6.8, 4.8]); en Acrobot, 600 pares, quedan en la solución lenta 71 contra 67 (+0.7 puntos [−3.1, 4.4]).

## Por qué entra

Gana de forma demostrada en notar que los actos cambiaron, en elegir qué experiencia sirve, en volver a lo que se ve igual y pide lo contrario, y en aprender antes Atrapar, Esquivar, Buscar, Pong y dos de las tres familias. No cambia la supervivencia. Las pérdidas demostradas se publican arriba. Regla 13 de [2.5](02-principios.md#25-plan-de-investigación-por-etapas): decide el balance.

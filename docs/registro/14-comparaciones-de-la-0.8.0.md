[Registro experimental](README.md) · Comparaciones de la versión 0.8.0

# Comparaciones de la 0.8.0

La 0.8.0 contra la 0.7.0, de a pares con la misma semilla y con semillas nuevas. Los criterios se escribieron antes (`experiments/candidato_criterios.json`). El README informa solo los valores de la versión vigente. Lo que pone cada pieza está en [6.47](06c-resultados-6.36-a-6.43.md#647-del-examen-al-candidato-qué-se-confirmó-qué-dañó-y-qué-lo-arregla) y [6.48](06c-resultados-6.36-a-6.43.md#648-la-080-saber-que-sabe). La comparación con otros métodos es la de la [0.6.0](12-comparaciones-de-la-0.6.0.md) y no se repitió.

La diferencia es la 0.8.0 menos la 0.7.0, con IC del 97.5 %. En negrita, el valor que gana de forma demostrada; la fila entera, donde la 0.8.0 pierde.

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
| Acrobot | pasos en dominarlo | 300 | 4 906 | 4 907 | −1 [−32, 31] |
| Acrobot | terminan sin fallar | 300 | 0.940 | 0.940 | +0.000 [−0.035, 0.035] |
| Acrobot | acierto en el último quinto | 300 | 0.9997 | 0.9998 | −0.0001 [−0.0002, 0.0001] |
| Acrobot | examen final | 300 | 0.9749 | 0.9757 | −0.0008 [−0.0109, 0.0094] |
| **Acrobot** | **retorno final** | 300 | −112.1 | **−109.0** | **−3.1 [−4.1, −2.1]** |
| MountainCar | pasos en dominarlo | 300 | 13 345 | 13 194 | +150 [−227, 527] |
| MountainCar | terminan sin fallar | 300 | 0.917 | 0.933 | −0.017 [−0.060, 0.026] |
| MountainCar | acierto en el último quinto | 300 | 0.9970 | 0.9959 | +0.0010 [−0.0023, 0.0043] |
| MountainCar | examen final | 300 | 0.9773 | 0.9789 | −0.0016 [−0.0076, 0.0043] |
| MountainCar | retorno final | 300 | −133.6 | −133.5 | −0.1 [−0.8, 0.6] |
| MountainCar lento | pasos en dominarlo | 40 | 31 002 | 31 235 | −233 [−778, 311] |
| MountainCar lento | terminan sin fallar | 40 | 0.775 | 0.650 | +0.125 [−0.099, 0.349] |
| MountainCar lento | acierto en el último quinto | 40 | 0.9898 | 0.9895 | +0.0003 [−0.0115, 0.0122] |
| MountainCar lento | examen final | 40 | 0.8510 | 0.8230 | +0.0280 [−0.0388, 0.0947] |
| MountainCar lento | retorno final | 40 | −562.2 | −559.2 | −2.9 [−19.0, 13.1] |
| Atrapar | pasos en dominarlo | 300 | 2 026 | 2 040 | −15 [−30, 1] |
| Atrapar | terminan sin fallar | 300 | **0.603** | 0.003 | +0.600 [0.536, 0.664] |
| Atrapar | acierto en el último quinto | 300 | **0.9959** | 0.9903 | +0.0056 [0.0044, 0.0068] |
| Atrapar | examen final | 300 | **0.9857** | 0.9677 | +0.0180 [0.0055, 0.0304] |
| Pong | pasos en dominarlo | 200 | 11 955 | 12 105 | −150 [−545, 246] |
| Pong | terminan sin fallar | 200 | **0.955** | 0.870 | +0.085 [0.028, 0.142] |
| Pong | acierto en el último quinto | 200 | 0.9992 | 0.9983 | +0.0008 [−0.0001, 0.0018] |
| Pong | examen final | 200 | 0.9986 | 1.0000 | −0.0014 [−0.0028, 0.0001] |
| Pong | nivel alcanzado, de 30 | 200 | 16.1 | 16.1 | −0.0 [−0.3, 0.3] |
| **Pong** | **energía al final, con la dificultad que sube** | 200 | −2.75 | **−0.33** | **−2.42 [−4.35, −0.49]** |
| Esquivar | pasos en dominarlo | 100 | **1 746** | 2 418 | −672 [−917, −427] |
| Esquivar | acierto en el último quinto | 100 | **0.9993** | 0.9834 | +0.0159 [0.0144, 0.0173] |
| Esquivar | terminan sin fallar | 100 | **0.950** | 0.000 | +0.950 [0.900, 1.000] |
| Buscar | pasos en dominarlo | 100 | 5 639 | 5 450 | +189 [−100, 477] |
| Buscar | acierto en el último quinto | 100 | **0.9862** | 0.9270 | +0.0593 [0.0501, 0.0684] |
| Buscar | terminan sin fallar | 100 | **0.800** | 0.000 | +0.800 [0.709, 0.891] |
| Pong, minutos 5 a 20 | acierto | 100 | 0.921 | 0.921 | +0.000 [−0.001, 0.001] |
| Breakout | ladrillos por episodio al final | 30 | 7.9 | 7.9 | −0.0 [−1.3, 1.3] |
| Pong ya dominado | acierto | 40 | **0.9994** | 0.9981 | +0.0013 [0.0003, 0.0024] |
| Pong ya dominado | sin fallos en la segunda mitad | 40 | **1.000** | 0.675 | +0.325 [0.150, 0.500] |
| CartPole ya dominado | acierto | 40 | **0.9972** | 0.9908 | +0.0064 [0.0038, 0.0089] |
| CartPole ya dominado | sin fallos en la segunda mitad | 40 | **0.975** | 0.550 | +0.425 [0.240, 0.610] |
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
| Actos invertidos | primeros 40 al cambiar | 200 | **0.991** | 0.971 | +0.019 [0.007, 0.032] |
| Actos invertidos | primeros 40 al volver | 200 | **0.993** | 0.980 | +0.014 [0.001, 0.026] |
| Actos invertidos | pasos en dominar el cambiado | 200 | **420** | 520 | −100 [−160, −41] |
| Actos rotados | primeros 40 al cambiar | 150 | **0.990** | 0.964 | +0.026 [0.010, 0.043] |
| Actos rotados | primeros 40 al volver | 150 | **0.996** | 0.954 | +0.042 [0.016, 0.067] |
| Actos rotados | pasos en dominar el cambiado | 150 | **445** | 523 | −78 [−151, −5] |
| Actos permutados | primeros 40 al cambiar | 200 | **0.991** | 0.952 | +0.039 [0.020, 0.058] |
| Actos permutados | primeros 40 al volver | 200 | **0.994** | 0.954 | +0.040 [0.021, 0.058] |
| Actos permutados | pasos en dominar el cambiado | 200 | **441** | 588 | −147 [−238, −56] |
| Cada acto mueve el doble | primeros 40 al cambiar | 60 | 0.578 | 0.579 | −0.001 [−0.008, 0.006] |
| Cada acto mueve el doble | primeros 40 al volver | 60 | 0.742 | 0.712 | +0.030 [−0.047, 0.107] |
| Cada acto mueve el doble | pasos en dominar el cambiado | 60 | 20 000 | 20 000 | +0 [0, 0] |
| Pong con los mandos invertidos | primeros 40 al cambiar | 60 | 0.491 | 0.482 | +0.009 [−0.061, 0.079] |
| Pong con los mandos invertidos | primeros 40 al volver | 60 | 0.654 | 0.643 | +0.011 [−0.074, 0.096] |
| Pong con los mandos invertidos | pasos en dominar el cambiado | 60 | 11 771 | 11 853 | −82 [−1 821, 1 657] |
| Dos cuerpos que se turnan | primeros 40 al cambiar | 100 | **0.987** | 0.966 | +0.020 [0.011, 0.030] |
| Dos cuerpos que se turnan | primeros 40 de cada regreso | 100 | 0.986 | 0.973 | +0.013 [−0.003, 0.029] |
| El cuerpo queda invertido | examen final de Atrapar | 100 | **0.926** | 0.763 | +0.163 [0.077, 0.249] |
| El cuerpo queda invertido | examen final del espejo | 100 | **0.995** | 0.978 | +0.017 [0.001, 0.033] |
| El cuerpo queda invertido | examen final de Pong invertido | 100 | 0.997 | 0.996 | +0.001 [−0.003, 0.004] |
| Secuencia | pasos en dominar los cinco | 300 | **41 904** | 45 602 | −3 697 [−6 364, −1 031] |
| Secuencia | CartPole después de los dos Pong | 300 | **1.000** | 0.983 | +0.017 [0.011, 0.023] |
| Secuencia | acierto en las visitas | 300 | **0.951** | 0.940 | +0.011 [0.007, 0.014] |
| Secuencia | examen final de CartPole | 300 | **0.999** | 0.972 | +0.027 [0.016, 0.037] |
| Secuencia | examen final de Pong fácil | 300 | **1.000** | 0.999 | +0.001 [0.000, 0.002] |
| Secuencia | examen final de Pong difícil | 300 | 0.861 | 0.852 | +0.009 [−0.002, 0.019] |
| Elegir, Atrapar | primeros 100, recién nacida | 200 | 0.424 | 0.425 | −0.000 [−0.001, 0.001] |
| Elegir, Atrapar | primeros 100, después de uno igual con otras líneas | 200 | 0.586 | 0.597 | −0.011 [−0.040, 0.019] |
| Elegir, Atrapar | primeros 100, con la que ayuda y la que estorba | 200 | 0.582 | 0.578 | +0.004 [−0.034, 0.043] |
| Elegir, Atrapar | primeros 100, solo con la que estorba | 200 | 0.411 | 0.410 | +0.001 [−0.016, 0.017] |
| Elegir, Esquivar | primeros 100, recién nacida | 200 | **0.788** | 0.774 | +0.014 [0.010, 0.018] |
| **Elegir, Esquivar** | **primeros 100, después de uno igual con otras líneas** | 200 | 0.901 | **0.940** | **−0.038 [−0.044, −0.032]** |
| Elegir, Esquivar | primeros 100, con la que ayuda y la que estorba | 200 | 0.845 | 0.862 | −0.017 [−0.039, 0.004] |
| Elegir, Esquivar | primeros 100, solo con la que estorba | 200 | **0.623** | 0.600 | +0.023 [0.008, 0.038] |
| Elegir, Pong | primeros 100, recién nacida | 200 | **0.782** | 0.773 | +0.009 [0.006, 0.011] |
| Elegir, Pong | primeros 100, después de uno igual con otras líneas | 200 | 0.932 | 0.920 | +0.012 [−0.002, 0.026] |
| Elegir, Pong | primeros 100, con la que ayuda y la que estorba | 200 | 0.851 | 0.865 | −0.013 [−0.046, 0.019] |
| Elegir, Pong | primeros 100, solo con la que estorba | 200 | 0.645 | 0.646 | −0.001 [−0.025, 0.023] |
| Pong con cruce | pasos en dominar la regla nueva | 100 | 5 777 | 5 992 | −214 [−591, 163] |
| Pong con cruce | primeros 40 al volver a la original | 100 | 1.000 | 0.999 | +0.000 [−0.001, 0.002] |

En Acrobot tardan más de 130 pasos al final 46 vidas con la 0.7.0 y 47 con la 0.8.0: entran 3 y salen 2, p 1.

## Los dos daños

Por la regla 9 son daños: la pérdida está demostrada y llega al 10 % del valor, o hace crecer la mitad lo que falla. No tocan las medidas que se habían protegido antes de medir.

- **Pong, cuando la dificultad sube.** La energía al final baja de −0.33 a −2.75. Por debajo de −5 terminan 8 vidas con la 0.7.0 y 23 con la 0.8.0; por debajo de −20, 0 y 9. El nivel al que llega no cambia, y con dificultad fija gana. Por dentro, en esas mismas vidas, acierta 0.768 por pelota en la subida con la 0.7.0 y 0.761 con la 0.8.0 (−0.007 [−0.013, −0.001]). Bajan de −1 de energía 157 y 175 vidas, y de esas no vuelven a 0 8 y 12.
  **Corrección, 2027-01-01.** Con 900 vidas nuevas por red, sin elegir el mundo por su resultado, este daño no se demuestra: energía −1.17 con la 0.7.0 y −1.46 con la 0.8.0, −0.29 [−1.00, 0.42]; aciertos por pelota 0.766 y 0.764, −0.002 [−0.005, 0.001]; por debajo de −5, 54 y 68 de 900. Estos son los tamaños que valen ([6.48](06c-resultados-6.36-a-6.43.md#648-la-080-saber-que-sabe)).
- **Lo aprendido ayuda menos en un juego igual con otras líneas.** Esquivar, después de haber vivido Esquivar en otras líneas: en los primeros 100 intentos acierta 0.940 con la 0.7.0 y 0.901 con la 0.8.0. Lo que falla crece 63 %.

## Todo lo que pierde de forma demostrada

- **W4, supervivencia, acierto al anticipar:** 0.9620 a 0.9607, −0.0013 [−0.0019, −0.0008].
- **Acrobot, retorno final:** −109.0 a −112.1, −3.1 [−4.1, −2.1].
- **Pong, energía al final, con la dificultad que sube:** −0.33 a −2.75, −2.42 [−4.35, −0.49].
- **Elegir, Esquivar, primeros 100, después de uno igual con otras líneas:** 0.940 a 0.901, −0.038 [−0.044, −0.032].

Son muchas medidas y cada intervalo es propio: con esta cantidad, alguna diferencia demostrada puede ser del azar. Deciden las tres principales escritas antes: CartPole sin caídas, Atrapar al volver después de Pong y CartPole al final en la familia sin símbolo.

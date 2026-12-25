# Examen: regulacion_b

Configuración: `{"tendencia": 10000.0}`

Juicio: **sin efecto**. Mejora en: ninguno. Empeora en: ninguno.

| Medida | n | Candidato [IC 95 %] | Default | Diferencia [IC 95 %] | McNemar | Veredicto | Contra RL |
|---|---|---|---|---|---|---|---|
| breakout | 5 | 2.28 [1.23, 3.32] | 5.62 | -3.34 [-8.32, 1.64] | 0 contra 1 | empata | dqn 5.41 (peor); acl 16.1 (peor) |
| carro | 5 | 425 [394, 456] | 424 | 0.596 [-48.4, 49.6] | 0 contra 0 | empata | dqn 158 (mejor); acl 273 (mejor) |
| montana | 5 | -200 [-200, -200] | -200 | 0 [0, 0] | 0 contra 0 | empata | dqn -142 (peor); acl -200 (empata) |
| pong_mundo | 5 | 15.2 [13.8, 16.6] | 13.8 | 1.4 [-2.49, 5.29] | 0 contra 0 | empata | dqn 3.63 (mejor); a2c 12.5 (mejor); ppo 10.5 (mejor) |
| pong_sesion | 5 | 1.33 [0.601, 2.05] | 1.07 | 0.256 [-0.242, 0.754] | 1 contra 1 | empata | dqn 7.04 (peor); a2c 2.78 (peor); ppo 3.01 (peor) |
| pong_vida | 5 | 0.972 [0.94, 1] | 0.95 | 0.0214 [-0.0523, 0.0951] | 0 contra 0 | empata | dqn 0.863 (mejor); a2c 0.91 (mejor); ppo 0.879 (mejor) |
| w4_anticipacion | 5 | 0.954 [0.942, 0.966] | 0.956 | -0.0015 [-0.0206, 0.0176] | 0 contra 0 | empata | — |
| w4_balance | 5 | -2.94e-05 [-5.79e-05, -9.42e-07] | -2.17e-05 | -7.73e-06 [-3.45e-05, 1.9e-05] | 0 contra 0 | empata | — |
| w4_vida | 5 | 3e+04 [3e+04, 3e+04] | 3e+04 | 0 [0, 0] | 0 contra 0 | empata | — |

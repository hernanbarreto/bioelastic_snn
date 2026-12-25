# Examen: regulacion_a

Configuración: `{"compuerta_accion": {"n0": 1000, "umbral": 9}}`

Juicio: **sin efecto**. Mejora en: ninguno. Empeora en: ninguno.

| Medida | n | Candidato [IC 95 %] | Default | Diferencia [IC 95 %] | McNemar | Veredicto | Contra RL |
|---|---|---|---|---|---|---|---|
| breakout | 5 | 6.29 [-0.565, 13.1] | 5.62 | 0.672 [-0.841, 2.19] | 0 contra 0 | empata | dqn 5.41 (empata); acl 16.1 (peor) |
| carro | 5 | 426 [395, 457] | 424 | 2.2 [-10.8, 15.2] | 0 contra 0 | empata | dqn 158 (mejor); acl 273 (mejor) |
| montana | 5 | -200 [-200, -200] | -200 | 0 [0, 0] | 0 contra 0 | empata | dqn -142 (peor); acl -200 (empata) |
| pong_mundo | 5 | 13.2 [10.2, 16.2] | 13.8 | -0.6 [-2.02, 0.816] | 0 contra 1 | empata | dqn 3.63 (mejor); a2c 12.5 (empata); ppo 10.5 (mejor) |
| pong_sesion | 5 | 1.07 [0.744, 1.4] | 1.07 | 0 [0, 0] | 0 contra 0 | empata | dqn 7.04 (peor); a2c 2.78 (peor); ppo 3.01 (peor) |
| pong_vida | 5 | 0.963 [0.902, 1.02] | 0.95 | 0.0128 [-0.0227, 0.0482] | 0 contra 0 | empata | dqn 0.863 (mejor); a2c 0.91 (mejor); ppo 0.879 (mejor) |
| w4_anticipacion | 5 | 0.951 [0.937, 0.965] | 0.956 | -0.00469 [-0.0156, 0.00622] | 0 contra 0 | empata | — |
| w4_balance | 5 | -2.21e-05 [-4.39e-05, -2.27e-07] | -2.17e-05 | -3.91e-07 [-7.73e-06, 6.95e-06] | 0 contra 0 | empata | — |
| w4_vida | 5 | 3e+04 [3e+04, 3e+04] | 3e+04 | 0 [0, 0] | 0 contra 0 | empata | — |

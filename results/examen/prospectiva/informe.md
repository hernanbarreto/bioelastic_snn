# Examen: prospectiva

Configuración: `{"prospectiva": [0.8, 0.95]}`

Juicio: **sin efecto**. Mejora en: ninguno. Empeora en: ninguno.

| Medida | n | Candidato [IC 95 %] | Default | Diferencia [IC 95 %] | McNemar | Veredicto | Contra RL |
|---|---|---|---|---|---|---|---|
| breakout | 5 | 4.84 [-0.674, 10.3] | 5.62 | -0.784 [-10.1, 8.5] | 1 contra 2 | empata | dqn 5.41 (empata); acl 16.1 (peor) |
| carro | 5 | 374 [319, 428] | 424 | -50.6 [-116, 14.6] | 0 contra 0 | empata | dqn 158 (mejor); acl 273 (mejor) |
| montana | 5 | -200 [-200, -200] | -200 | 0 [0, 0] | 0 contra 0 | empata | dqn -142 (peor); acl -200 (empata) |
| pong_mundo | 5 | 13.4 [11.5, 15.3] | 13.8 | -0.4 [-2.97, 2.17] | 0 contra 0 | empata | dqn 3.63 (mejor); a2c 12.5 (empata); ppo 10.5 (mejor) |
| pong_sesion | 5 | 1.1 [0.746, 1.46] | 1.07 | 0.0355 [-0.323, 0.394] | 0 contra 1 | empata | dqn 7.04 (peor); a2c 2.78 (peor); ppo 3.01 (peor) |
| pong_vida | 5 | 0.982 [0.964, 1] | 0.95 | 0.0318 [-0.0395, 0.103] | 0 contra 0 | empata | dqn 0.863 (mejor); a2c 0.91 (mejor); ppo 0.879 (mejor) |
| w4_anticipacion | 5 | 0.959 [0.944, 0.974] | 0.956 | 0.00303 [-0.00627, 0.0123] | 0 contra 1 | empata | — |
| w4_balance | 5 | -2.95e-05 [-6.11e-05, 2.02e-06] | -2.17e-05 | -7.86e-06 [-4.07e-05, 2.49e-05] | 0 contra 1 | empata | — |
| w4_vida | 5 | 2.99e+04 [2.95e+04, 3.02e+04] | 3e+04 | -128 [-484, 228] | 0 contra 1 | empata | — |

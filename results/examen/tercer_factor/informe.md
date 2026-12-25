# Examen: tercer_factor

Configuración: `{"tercer_factor": 0.001}`

Juicio: **sin efecto**. Mejora en: ninguno. Empeora en: ninguno.

| Medida | n | Candidato [IC 95 %] | Default | Diferencia [IC 95 %] | McNemar | Veredicto | Contra RL |
|---|---|---|---|---|---|---|---|
| breakout | 5 | 6.4 [0.909, 11.9] | 5.62 | 0.782 [-6.39, 7.96] | 2 contra 0 | empata | dqn 5.41 (empata); acl 16.1 (peor) |
| carro | 5 | 430 [402, 458] | 424 | 6.03 [-25.9, 37.9] | 0 contra 0 | empata | dqn 158 (mejor); acl 273 (mejor) |
| montana | 5 | -200 [-200, -200] | -200 | 0 [0, 0] | 0 contra 0 | empata | dqn -142 (peor); acl -200 (empata) |
| pong_mundo | 5 | 14.4 [12, 16.8] | 13.8 | 0.6 [-3.19, 4.39] | 0 contra 0 | empata | dqn 3.63 (mejor); a2c 12.5 (mejor); ppo 10.5 (mejor) |
| pong_sesion | 5 | 1.14 [0.811, 1.46] | 1.07 | 0.0677 [-0.153, 0.288] | 1 contra 1 | empata | dqn 7.04 (peor); a2c 2.78 (peor); ppo 3.01 (peor) |
| pong_vida | 5 | 0.977 [0.97, 0.984] | 0.95 | 0.0272 [-0.0317, 0.0861] | 0 contra 0 | empata | dqn 0.863 (mejor); a2c 0.91 (mejor); ppo 0.879 (mejor) |
| w4_anticipacion | 5 | 0.957 [0.937, 0.976] | 0.956 | 0.00107 [-0.0152, 0.0174] | 0 contra 0 | empata | — |
| w4_balance | 5 | -2.76e-05 [-5.07e-05, -4.59e-06] | -2.17e-05 | -5.95e-06 [-3.95e-05, 2.76e-05] | 0 contra 0 | empata | — |
| w4_vida | 5 | 3e+04 [3e+04, 3e+04] | 3e+04 | 0 [0, 0] | 0 contra 0 | empata | — |

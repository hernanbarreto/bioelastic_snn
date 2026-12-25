# Examen: repaso_despierto

Configuración: `{"repaso": {"kappa": 2.0, "largo": 8}}`

Juicio: **sin efecto**. Mejora en: ninguno. Empeora en: ninguno.

| Medida | n | Candidato [IC 95 %] | Default | Diferencia [IC 95 %] | McNemar | Veredicto | Contra RL |
|---|---|---|---|---|---|---|---|
| breakout | 5 | 7.3 [-0.997, 15.6] | 5.62 | 1.68 [-6.97, 10.3] | 1 contra 2 | empata | dqn 5.41 (empata); acl 16.1 (peor) |
| carro | 5 | 376 [335, 418] | 424 | -47.9 [-115, 19.4] | 0 contra 0 | empata | dqn 158 (mejor); acl 273 (mejor) |
| externo_pmnist_agem | 2 | 0.802 [0.773, 0.831] | 0.802 | 0.000214 [-0.00101, 0.00144] | 0 contra 0 | empata | — |
| externo_pmnist_hlop | 2 | 0.852 [0.839, 0.865] | 0.851 | 0.000913 [-0.000463, 0.00229] | 0 contra 0 | empata | — |
| externo_smnist_mir | 5 | 0.438 [0.418, 0.458] | 0.438 | 0 [0, 0] | 0 contra 0 | empata | — |
| montana | 5 | -200 [-200, -200] | -200 | 0 [0, 0] | 0 contra 0 | empata | dqn -142 (peor); acl -200 (empata) |
| pong_mundo | 5 | 11.4 [2.86, 19.9] | 13.8 | -2.4 [-11.4, 6.58] | 0 contra 1 | empata | dqn 3.63 (mejor); a2c 12.5 (empata); ppo 10.5 (empata) |
| pong_sesion | 5 | 1.37 [0.677, 2.06] | 1.07 | 0.298 [-0.201, 0.797] | 2 contra 1 | empata | dqn 7.04 (peor); a2c 2.78 (peor); ppo 3.01 (peor) |
| pong_vida | 5 | 0.858 [0.537, 1.18] | 0.95 | -0.092 [-0.363, 0.179] | 0 contra 1 | empata | dqn 0.863 (empata); a2c 0.91 (empata); ppo 0.879 (empata) |
| w4_anticipacion | 5 | 0.949 [0.888, 1.01] | 0.956 | -0.00704 [-0.0528, 0.0387] | 0 contra 2 | empata | — |
| w4_balance | 5 | -5.45e-05 [-0.000136, 2.65e-05] | -2.17e-05 | -3.29e-05 [-0.000115, 4.88e-05] | 0 contra 2 | empata | — |
| w4_vida | 5 | 2.57e+04 [1.41e+04, 3.74e+04] | 3e+04 | -4.27e+03 [-1.59e+04, 7.37e+03] | 0 contra 2 | empata | — |

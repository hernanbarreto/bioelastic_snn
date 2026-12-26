# Examen: curiosidad

Configuración: `{"curiosidad": 9.0}`

Juicio: **empeora**. Mejora en: montana. Empeora en: carro, w4.

| Medida | n | Candidato [IC 95 %] | Default | Diferencia [IC 95 %] | McNemar | Veredicto | Contra RL |
|---|---|---|---|---|---|---|---|
| breakout | 5 | 3.96 [-0.247, 8.17] | 5.62 | -1.66 [-9.72, 6.4] | 1 contra 3 | empata | dqn 5.41 (empata); acl 16.1 (peor) |
| carro | 5 | 322 [237, 407] | 424 | -102 [-197, -6.32] | 0 contra 0 | empeora | dqn 158 (mejor); acl 273 (empata) |
| montana | 5 | -140 [-182, -98.4] | -200 | 59.8 [17.9, 102] | 4 contra 0 | mejora | dqn -142 (empata); acl -200 (mejor) |
| pong_mundo | 5 | 13.4 [11.5, 15.3] | 13.8 | -0.4 [-1.82, 1.02] | 0 contra 0 | empata | dqn 3.63 (mejor); a2c 12.5 (empata); ppo 10.5 (mejor) |
| pong_sesion | 5 | 0.962 [0.753, 1.17] | 1.07 | -0.108 [-0.543, 0.328] | 1 contra 2 | empata | dqn 7.04 (peor); a2c 2.78 (peor); ppo 3.01 (peor) |
| pong_vida | 5 | 0.969 [0.924, 1.01] | 0.95 | 0.0191 [-0.0719, 0.11] | 0 contra 0 | empata | dqn 0.863 (mejor); a2c 0.91 (mejor); ppo 0.879 (mejor) |
| w4_anticipacion | 5 | 0.953 [0.923, 0.984] | 0.956 | -0.0023 [-0.0201, 0.0155] | 0 contra 2 | empata | — |
| w4_balance | 5 | -6.24e-05 [-9.81e-05, -2.67e-05] | -2.17e-05 | -4.07e-05 [-7.08e-05, -1.07e-05] | 0 contra 2 | empeora | — |
| w4_vida | 5 | 2.83e+04 [2.47e+04, 3.19e+04] | 3e+04 | -1.69e+03 [-5.3e+03, 1.92e+03] | 0 contra 2 | empata | — |

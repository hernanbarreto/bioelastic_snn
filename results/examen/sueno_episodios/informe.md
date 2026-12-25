# Examen: sueno_episodios

Configuración: `{"sueno": {"bloque": 20, "chequeo": 50, "k": 12, "k_dg": 16, "margen_fiel": 1000000000.0, "max_ausentes": 8, "max_repasos": 2000, "memoria": "episodica", "muestras": 4, "n_ausente": 100, "n_dg": 512, "n_sonda": 100, "por_asamblea": 50, "repasos_por_paso": 10, "seguro": true, "theta_on": 0.02}}`

Juicio: **inducida**. Mejora en: externo. Empeora en: ninguno.

| Medida | n | Candidato [IC 95 %] | Default | Diferencia [IC 95 %] | McNemar | Veredicto | Contra RL |
|---|---|---|---|---|---|---|---|
| breakout | 5 | 2.55 [1.7, 3.4] | 5.62 | -3.07 [-8.75, 2.61] | 1 contra 1 | empata | dqn 5.41 (peor); acl 16.1 (peor) |
| carro | 5 | 415 [380, 449] | 424 | -9.61 [-31.5, 12.3] | 0 contra 0 | empata | dqn 158 (mejor); acl 273 (mejor) |
| externo_pmnist_agem | 2 | 0.816 [0.793, 0.839] | 0.802 | 0.014 [0.00922, 0.0187] | 0 contra 0 | mejora | — |
| externo_pmnist_hlop | 2 | 0.859 [0.85, 0.868] | 0.851 | 0.00788 [-0.0154, 0.0312] | 0 contra 0 | empata | — |
| externo_smnist_mir | 5 | 0.546 [0.453, 0.639] | 0.438 | 0.107 [0.0299, 0.185] | 0 contra 0 | mejora | — |
| montana | 5 | -200 [-200, -200] | -200 | 0 [0, 0] | 0 contra 0 | empata | dqn -142 (peor); acl -200 (empata) |
| pong_mundo | 5 | 9.2 [2.55, 15.9] | 13.8 | -4.6 [-11.9, 2.67] | 0 contra 2 | empata | dqn 3.63 (mejor); a2c 12.5 (empata); ppo 10.5 (empata) |
| pong_sesion | 5 | 0.926 [0.722, 1.13] | 1.07 | -0.144 [-0.54, 0.253] | 0 contra 2 | empata | dqn 7.04 (peor); a2c 2.78 (peor); ppo 3.01 (peor) |
| pong_vida | 5 | 0.849 [0.564, 1.13] | 0.95 | -0.101 [-0.371, 0.169] | 0 contra 1 | empata | dqn 0.863 (empata); a2c 0.91 (empata); ppo 0.879 (empata) |
| w4_anticipacion | 5 | 0.948 [0.915, 0.981] | 0.956 | -0.00757 [-0.0271, 0.012] | 0 contra 2 | empata | — |
| w4_balance | 5 | -3.47e-05 [-7.49e-05, 5.57e-06] | -2.17e-05 | -1.3e-05 [-5.06e-05, 2.47e-05] | 0 contra 2 | empata | — |
| w4_vida | 5 | 2.92e+04 [2.71e+04, 3.12e+04] | 3e+04 | -839 [-2.89e+03, 1.21e+03] | 0 contra 2 | empata | — |

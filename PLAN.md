# Plan con dos núcleos (desde 2026-12-31 23:10 UTC)

Regla: DOS mediciones largas a la vez, no más. Pensar, leer y escribir no ocupa máquina; medir sí.

**Carril A (un núcleo entero): la versión que sigue.** Desde 2027-01-01 17:30 UTC, la confirmación de duda y grupo sobre la 0.8.0: `cola_cosas.sh` en wt/dudagrupo (a2c68), con `cosas_criterios.json`, semillas 560000 a 566799, e insiste en los dos brazos. Nadie más usa esas semillas ni lee resultados hasta que termine. La conjunta de siete no pasó W4 (17:22 UTC) y quedó rechazada: no se relanza. Después siguen las otras cinco piezas, por diseño de combinaciones en W4 (bitácora, 17:23 UTC).

**Carril B (un núcleo): una por vez, con control/turno.sh ORDEN NOMBRE comando.**
| Orden | Medición | Quién | Para qué |
|---|---|---|---|
| 10 | mueve: confirmación, cuando la base esté verificada (mueve_si_igual.sh) | a5b7 | que lo aprendido no estorbe |
| 11 | invierte: batería, Elec2, MountainCar y W4 | a5f6 | distinguir gastar de perder |
| 12 | reexamen de lo publicado con insiste | a2c68 | corregir README y registro |
| 37 | ¿crece? unidades por capa y cantidad de capas; cede ante las demás | a7bef | lo que hay que saber antes de la GPU |
| 40 | el premio hasta las ocultas en Breakout: en pausa | a7bef | |
| 70 | redes externas en varios juegos | | la vara contra otras |
| 80 | MNIST permutado de 17 tareas | a7bef | |

En pausa hasta la versión que sigue: la idea central, dos redes, la vuelta y el precio de la energía.

**Carril C, pilotos (desde 2027-01-01 08:35 UTC):** UNO POR VEZ EN TODA LA MÁQUINA, con `/home/claude/control/piloto.sh NOMBRE comando` (espera su turno, corre rápido, corta a los 20 minutos; dividir en tandas de 10 a 15). Nada de pilotos por fuera. Si falta tu turno en turnos_c, está en turnos_c/.espera (adelantar_c.sh deja pasar a otro y devuelve todos): no relances. Videos y páginas: nice 15, fuera del carril. El tamaño (carril B) cede.
**Pruebas (pytest):** acá solo el archivo que se toca; la batería completa, en GitHub.
**Páginas del tomógrafo:** nice 15.

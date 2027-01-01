# Plan con dos núcleos (desde 2026-12-31 23:10 UTC)

Regla: DOS mediciones largas a la vez, no más. Pensar, leer y escribir no ocupa máquina; medir sí.

**Carril A (un núcleo entero): la versión que sigue.** Solo cola_examen_mapa.sh. Primero base y QMSAVC en todos los mundos; QMSA y QMS únicamente donde QMSAVC falle o quede en duda.

**Carril B (un núcleo): una por vez, con control/turno.sh ORDEN NOMBRE comando.**
| Orden | Medición | Quién | Para qué |
|---|---|---|---|
| 10 | por qué la 0.7.0 perdió estabilidad (Acrobot, MountainCar) | a5b7 | arreglarlo en la versión que sigue |
| 15 | el empujón al acto opuesto menos usado mientras nace (Acrobot), sobre el candidato | a0bd | que no se trabe desde el comienzo |
| 20 | la idea central: siempre abierta contra la vigente | aa3dc | la hipótesis del proyecto |
| 37 (era 25) | ¿crece? unidades por capa 16 a 128, una y dos capas | a7bef | lo que hay que saber antes de la GPU |
| 30 | dos redes en el mismo mundo, y el segundo intento temprano | a0bd | eficiencia y competencia |
| 40 | el premio hasta las ocultas en Breakout, sobre la 0.7.0 | a7bef | el juego que no resuelve |
| 50 | la vuelta (ángulo) y el precio de la energía | aa3dc | |
| 35 | examinarse también en deuda («pobre»), W4 de diseño | a2c68 | que no suelte el camino corto |
| 55 | opuestos dados pero corregibles, sobre el candidato | a0bd | que el cuerpo no venga dado |
| 60 | mundos que faltan en el README (MountainCar lento, un eje) | a5b7 | |
| 70 | redes externas en varios juegos | aa3dc | |
| 80 | MNIST permutado de 17 tareas | a7bef | |

**Carril C, pilotos (desde 2027-01-01 08:35 UTC):** UNO POR VEZ EN TODA LA MÁQUINA, con `/home/claude/control/piloto.sh NOMBRE comando` (espera su turno, corre rápido, corta a los 20 minutos; dividir en tandas de 10 a 15). Nada de pilotos por fuera. Si falta tu turno en turnos_c, está en turnos_c/.espera (adelantar_c.sh deja pasar a otro y devuelve todos): no relances. Videos y páginas: nice 15, fuera del carril. El tamaño (carril B) cede.
**Pruebas (pytest):** acá solo el archivo que se toca; la batería completa, en GitHub.
**Páginas del tomógrafo:** nice 15.

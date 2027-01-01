# Registro experimental

Historia completa del proyecto: cada prueba con su criterio, su resultado y sus fallas, en el orden en que se hizo. La versión vigente y sus resultados están en el [README](../../README.md).

**Cómo leerlo.** Cada sección conserva los números de la versión con que se midió: «default» es el de esa fecha. La numeración es la que citan los comentarios del código como «README 6.x».

**Archivos.** El repositorio guarda solo los datos y los videos de la versión vigente. Los datos crudos y los videos de las anteriores, que estas páginas nombran, están en el historial de git. Hasta la 0.5.0: `git checkout ad4c9eae -- results`. La 0.6.0: `git checkout 7b73ebfc -- results`. Los demás brazos con que se comparó la 0.7.0: `git checkout 6759c6e6 -- results/version07`, y los de su examen corregido, `git checkout 9fdb18c8 -- results/examen_percibe`. La 0.7.0 con sus videos: `git checkout cd5f5145 -- results`. Los guiones, los criterios y las pruebas de las versiones anteriores, que estas páginas nombran, también: `git show cd5f5145:experiments/<archivo>`.

| Parte | Contenido |
|---|---|
| [01-resumen-y-plan](01-resumen-y-plan.md) | Resumen y estado del plan hasta la 0.5.0 |
| [02-principios](02-principios.md) | Objetivo, principios y reglas |
| [03-fundamentos-biologicos](03-fundamentos-biologicos.md) | Fundamentos biológicos |
| [04-arquitectura](04-arquitectura.md) | Arquitectura, por componente y versión |
| [05-metodos](05-metodos.md) | Métodos y registro de decisiones |
| [06a-resultados-6.1-a-6.18](06a-resultados-6.1-a-6.18.md) | Resultados 6.1 a 6.18: neurona, capas, mundo digital, memoria |
| [06b-resultados-6.19-a-6.35](06b-resultados-6.19-a-6.35.md) | Resultados 6.19 a 6.35: Pong, juegos, sueño, curiosidad, exploración |
| [06c-resultados-6.36-a-6.43](06c-resultados-6.36-a-6.43.md) | Resultados 6.36 a 6.48: desafíos sucesivos, versiones 0.4.0 a 0.8.0 |
| [07-resultados-negativos](07-resultados-negativos.md) | Resultados negativos |
| [08-trabajo-en-curso](08-trabajo-en-curso.md) | Trabajo en curso y limitaciones |
| [09-comparacion-externa](09-comparacion-externa.md) | Comparación con referencias publicadas |
| [10-reproducibilidad](10-reproducibilidad.md) | Reproducibilidad, comandos y ramas |
| [11-referencias](11-referencias.md) | Referencias completas |
| [12-comparaciones-de-la-0.6.0](12-comparaciones-de-la-0.6.0.md) | La 0.6.0 contra las anteriores y contra otros métodos |
| [13-comparaciones-de-la-0.7.0](13-comparaciones-de-la-0.7.0.md) | La 0.7.0 contra la 0.6.0 |
| [14-comparaciones-de-la-0.8.0](14-comparaciones-de-la-0.8.0.md) | La versión vigente contra la 0.7.0 |

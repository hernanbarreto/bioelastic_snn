# Lo que sigue a la próxima versión (pedido de Hernán, 2027-01-01)

**Meta:** la mejor red de aprendizaje online, demostrada. Cada versión se mide en juegos y en problemas de verdad, y contra redes de aprendizaje en flujo publicadas.
**Regla:** el diseño y los mundos se preparan ya; nada de esto frena la confirmación ni la publicación de la versión en curso (carril A).

## Escalones de la red
| Escalón | Qué le agrega | De dónde sale | Se da por logrado cuando |
|---|---|---|---|
| E1, en curso | sabe cuándo sabe; no se cae por el borde; nota el cambio de sus actos | candidato con «limpia» | confirmado con vidas nuevas y publicado |
| E2, robusta con menos piezas | explora parejo (cuna 2), busca si hay una manera mejor (busca, ahorra), nota el control invertido en Pong (mueve), no borra lo que es del cuerpo (raíz) | a0bd, a5b7, a2c68, a61ef | Acrobot sin trabadas y sin daño con viento; menos piezas que E1 |
| E3, se da cuenta si va bien | compara sus actos con lo que ella misma predice; señal en cada paso sin maestro | a7bef | Breakout: limpia el muro; Pac-Man chico: gana más que huir o comer solo |
| E4, muchas cosas a la vez | atención entre varios objetos que se mueven, metas que cambian; más neuronas donde haga falta | tamaño, motor grande | Ms. Pac-Man de Atari por encima de las redes en flujo con los mismos pasos |
| E5, oficio | lo aprendido en un problema ayuda en otro; aprende sola qué practicar | sumario | un problema nuevo de la misma clase se domina en menos pasos que desde cero |

## Mundos nuevos
### Juegos, en escalera
J1. Pac-Man chico propio (un fantasma, pocas bolitas) → J2. cuatro fantasmas y pastilla que invierte quién persigue a quién (la regla cambia en medio del juego) → J3. Ms. Pac-Man de Atari (ale-py), primero con las posiciones y después con la imagen.
### Problemas de verdad
R1. Compresor de un tren del metro de Oporto (MetroPT-3, UCI 791, datos reales, 1.5 M filas, 15 sensores, fallas anotadas por el taller): avisar antes de la falla sin cansar con avisos falsos. Son pocas fallas: no alcanza para afirmar mucho solo con esto; sumar MetroPT-2 y NAB.
R2. Batería con precios y demanda reales de electricidad (Elec2, Nueva Gales del Sur): cargar, descargar o esperar; el precio cambia de comportamiento con el tiempo. Se mide en dinero contra reglas simples y contra el óptimo con el futuro conocido.
R3. Conducir un tren simulado: parar en el punto justo, a horario y con poca energía; lluvia que cambia la adherencia, carga que cambia la masa, pendientes. Simulación con física pública: no es para usar en un tren.
### Qué se le complica a todos
Sensores que fallan o llegan tarde, ruido, reglas que cambian sin aviso, premios raros, varios problemas en una sola vida.

## Vara para decir «la mejor»
Mismos mundos, mismos pasos, misma información, sin ajustar por mundo: BioElastic, AC(λ) y Q(λ) en flujo publicados, una red recurrente o lineal en flujo donde corresponda, y reglas simples. Se informa también dónde pierde.

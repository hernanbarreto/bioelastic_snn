# Bitácora de control

Se guarda en la rama `control` del repo, porque la máquina de trabajo puede reemplazarse. Si falta /home/claude/control:
`git clone -b control --single-branch <repo> /home/claude/control`.

## Estado
- ACTIVOS (máximo 2, Opus 5.6):
  - explorar cuando la vida no enseña: agente a28447cc337b4d18f, worktree wt/progreso, rama agent/progreso.
  - batería, modos contra tasa: worktree wt/bateria, rama agent/bateria, agente a216db5834ddc45fd.
- EN ESPERA:
  0. RECUPERAR LO DESCARTADO: batería arma la lista completa (6.7 a 6.33, §7 y lo borrado en git), en tres grupos; el grupo 1 vuelve a medirse con la regla 9 y entra en la versión nueva.
  1. mundo validado donde el default olvide (requisito de todo lo que combate el olvido).
  2. velocidad por modo en actor y crítico (velocidad inicial, punto 1 de «Lo que sigue»).
  3. predicción larga con modelo directo encadenado y el acto como entrada (próxima forma de D en 6.28).
  4. que el hambre no abra la plasticidad de la corteza cuando ya anticipa bien (ahorro, para W4).
- DESPUÉS: saturación de las ocultas; costo de moverse en Pong; proyector suave tipo OWM; juego propio con memoria y planificación; combinar las piezas ganadoras y repetir examen y maestría; herencia entre generaciones.

## Reglas de trabajo
- Criterios preinscritos y pusheados antes de medir. Semillas piloto desde 100. W4: 3600-3899 curiosidad, 3900-4171 sueño, 4400-4671 batería, desde 4672 energía.
- Regla 9 de README 2.5: entra si gana en un mundo y no hay daño demostrado del 10 % o más en otro; con duda, más vidas; las piezas que ayudan se prueban juntas.
- Todo rechazo cierra con la causa y con la próxima forma, con otro mecanismo.
- Una sola red; push a main, master y v0.3-dev solo con piezas cerradas; README impersonal y científico.
- Cada rama commitea y pushea su caché cada 5 minutos: la máquina puede desaparecer.
- Pytest en esta máquina: BIOELASTIC_GOLDEN_RTOL=1e-4 (otro procesador, otro redondeo). No regenerar las referencias.

## Registro
- 2026-12-25 15:15 UTC: los tres bancos externos cuentan como un solo mundo (decisión del autor).
- 2026-12-25 18:16 UTC: sueño de episodios cerrado, no entra (59996e41 en main). La caída de Pong no se reproduce en 40 semillas piloto. Próxima forma: consolidación en la sinapsis.
- 2026-12-25 21:19 UTC: curiosidad medida (edc15571 en agent/curiosidad). Mejora MountainCar (12 de 20 contra 0) y Breakout (6.65 contra 4.19); empeora CartPole, Pong y W4 (110 contra 121 de 136 al horizonte). Memoria temporal: no mejora nada. Ninguna entra. Diagnóstico de la causa en curso.
- 2026-12-25 22:20 UTC: reinicio. Consolidación A1 (solo actor y crítico) no pasó la compuerta de calibración; sigue toda la red (A2).
- 2026-12-26 00:22 UTC: la máquina fue reemplazada por una nueva alrededor de las 00:05. Los dos agentes rehicieron su entorno solos. Se perdieron la bitácora anterior y lo no subido de batería. Procesador distinto: default casi igual, no bit a bit (CartPole 7001: 383.61 contra 388.84).
- 2026-12-26 01:23 UTC: control, sin cortes. Curiosidad: en CartPole, 20 semillas piloto, la caída no se reproduce con claridad (-19 ± 41) y apagarla no la corrige (-24 ± 45): la hipótesis de que daña por no apagarse queda sin apoyo. Falta el informe. Energía: pasó al diagnóstico previo del modo de bajo consumo.
- 2026-12-26 02:25 UTC: CONSOLIDACIÓN EN LA SINAPSIS CERRADA (94764cef en agent/energia, 6.27), NO ENTRA: desde el nacimiento frena el aprendizaje en los cuatro mundos piloto. Causa aislada: sobre una política madura con dificultad fija baja los errores de 82 a 14, pero atrasa a la red cuando el mundo cambia (-1.4 niveles). Próxima forma: dos vías con el vínculo sujeto a la necesidad; la hace el mismo agente después del bajo consumo. Cota lateral corregida, default idéntico. Curiosidad toma 6.28.
- 2026-12-26 02:45 UTC: CURIOSIDAD Y MEMORIA TEMPORAL CERRADAS (58b303dc en main, 6.28), NINGUNA ENTRA. C corrige la exploración en MountainCar, empeora Pong, CartPole y W4; la mejora de Breakout es frágil, no se repite en piloto ni en examen. En piloto, sin el premio de los primeros 4 000 pasos, 10 de 10 cumplen en MountainCar contra 3 con C. Que no se apague no es la causa. Próxima forma, lanzada: progreso al aprender con crítico propio.
- 2026-12-26 03:25 UTC: REINICIO de la máquina, archivos intactos. Energía y progreso reanudados con SendMessage.
- 2026-12-26 04:26 UTC: control, sin cortes. Bajo consumo en MEDICIÓN (juegos). Progreso: el diagnóstico previo no halló señal de progreso, no se mide; forma nueva preinscrita (7439f281): valor de lo desconocido, en calibración.
- 2026-12-26 05:28 UTC: BAJO CONSUMO medido en juegos (f9ad9acd, 20 semillas): rendimiento empatado en los cuatro, spikes -33 % Pong, -21 % Breakout, -18 % CartPole, -28 % MountainCar. No entra: Pong que evoluciona -0.55 [-1.35, 0.25] no pasa la no inferioridad (margen 0.995), no concluyente. Orden dada: controles; si se distingue de red chica y umbral fijo, UNA confirmación nueva preinscrita. Valor de lo desconocido, piloto: MountainCar 10 de 10 con w 30 y 100, 8 de 10 con w 10, default 0; en compuerta de no daño.
- 2026-12-26 06:28 UTC: control. Corte de servidor sin reinicio, agentes reanudados solos, colas vivas. Valor de lo desconocido: no pasó la compuerta (daña Pong); diagnóstico de la causa en curso. Bajo consumo: controles en curso; confirmación preinscrita en 100 semillas nuevas de Pong (cf67d98c), condicionada a los controles.
- 2026-12-26 07:30 UTC: BAJO CONSUMO CERRADO (5f17298e): no se distingue de una red chica con el mismo gasto, no se confirma. En curso: diagnóstico del default sin pagar energía (la hipótesis de la energía como hilo común) y dos vías con vínculo sujeto a la necesidad (preinscrito e68e5712, semillas 170-189). PROGRESO Y VALOR DE LO DESCONOCIDO CERRADOS en rama (6d94a08b, 6.29): el progreso no da señal; lo desconocido resuelve MountainCar 10 de 10 en piloto (-128.4, igual al control por energía -129.0) y no pasa la compuerta por Pong (-0.129). Causa: el tamaño de cualquier señal ajena al actor, aun sin dirección. Próxima forma: explorar en la elección del acto, sin enseñarle al actor. Al llegar el informe: verificar main y encargarla al mismo agente.
- 2026-12-26 07:45 UTC: 6d94a08b verificado en las tres ramas. Mismo agente (a28447cc337b4d18f, Opus 5.6 confirmado) sigue con 'explorar en la elección' en agent/progreso: piloto desde 230, medición 4200-4229, W4 5000-5135.
- 2026-12-26 08:30 UTC: control, sin cortes. BAJO CONSUMO en main como 6.30 (7374b647). HIPÓTESIS DE LA ENERGÍA REFUTADA EN JUEGOS: con energía gratis el default no juega mejor; deja de ser el frente principal. En curso: dos vías con vínculo sujeto a la necesidad; factorial en yugo en Pong y calibración de explorar en la elección (compuerta de 150 vidas, 1cb9e1cb).
- 2026-12-26 08:45 UTC: DOS VÍAS CON VÍNCULO SUJETO A LA NECESIDAD CERRADA (25734abe, 6.31), no pasa la compuerta: con dificultad fija la mejora se repite en semillas nuevas (80 a 23 errores), pero pierde 0.85 niveles al evolucionar. Causa: la señal mide si se sostiene, no si le falta aprender. Main verificado. Sigue el mismo agente (a0d1b8f08ceb61a32, Opus 5.6 confirmado) con 'elegir en lugar de atraer', solo diagnóstico con compuerta; si no pasa, cierra la línea y entra batería (modos contra tasa primero).
- 2026-12-26 09:10 UTC: ELEGIR EN LUGAR DE ATRAER CERRADA (6948dc03, 6.32), no se construyó: para notar cuál vía juega mejor hacen falta 32 000 a 81 000 pasos y un nivel dura 3 579. Línea del filtro del actor cerrada. Main verificado. LANZADA batería nueva: factorial modos por tasa.
- 2026-12-26 10:32 UTC: control, sin cortes. Batería midiendo MountainCar (40 semillas, 6000-6039). Explorar en la elección en compuerta de Pong (exp_100).
- 2026-12-26 11:33 UTC: control, sin cortes. MountainCar del factorial COMPLETO (40 semillas): llegan a la cima 14 con modos 0 y tasa 0.1 (versión anterior), 3 con modos 0 y tasa 0.3, 0 con modos 0.3 y tasa 0.1, 2 con el default. Siguen diagnóstico, W4 y los otros juegos. Explorar en la elección: 121 de 150 vidas de Pong, final -0.042 ± 0.028, trabadas 13 contra 3, 12 000 pasos más lenta: camino a no pasar.
- 2026-12-26 13:35 UTC: REINICIO de la máquina (agentes cortados desde las 13:04), archivos intactos. Batería y progreso reanudados.
- 2026-12-26 14:36 UTC: control, sin cortes. W4 del factorial (41 semillas): vida 27 900 default, 22 750 modos con tasa 0.1, 15 910 versión anterior, 13 480 sin modos con tasa 0.3; anticipación 0.945, 0.903, 0.808, 0.773. La versión anterior NO puede volver a ser el default. Breakout en curso. Batería pilotea la próxima forma: el crítico lee solo la entrada (adenda 4). Progreso: controles finales.
- 2026-12-26 15:00 UTC: EXPLORAR EN LA ELECCIÓN CERRADA (6855e2f5, 6.33), no pasa la compuerta. El yugo de 60 vidas aisló la causa del daño en Pong: es lo que se escribe en el actor (25 trabadas contra 0), no la conducta distinta (2). Sin escribirlo queda el costo de actuar con sesgo donde no hace falta. Main verificado. Sigue el mismo agente: explorar solo cuando la vida no enseña nada, leído en el error de TD.
- 2026-12-26 16:38 UTC: control, sin cortes. Silencio de la vida (e49ba32d): ningún w cumple el mínimo de MountainCar (4 de 10 con w 1000, pedía 5); las 10 vidas llegan a la cima muchas veces. Lectura descriptiva de Pong, Acrobot y atrapar en curso. Batería en Breakout.
- 2026-12-26 17:45 UTC: CAMBIO DE REGLA pedido por el autor: no descartar por umbrales inventados. Regla 9 en README 2.5. El silencio de la vida se reabre (Pong, 139 vidas pareadas: sin daño) y va a medición completa (progreso). Batería corta el factorial y pasa a armar la VERSIÓN NUEVA: sueño de episodios + silencio, comparada entera con el default; antes, tabla de candidatas rechazadas por corte. Reinicio de máquina a las 17:35, agentes reanudados.
- 2026-12-26 17:41 UTC: el autor pide recuperar todo lo descartado que podría servir. Revisión ampliada a toda la historia, encargada a batería.

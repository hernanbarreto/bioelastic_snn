# En pausa desde 2027-01-01 18:07 UTC, por pedido de Hernán (crédito semanal)

Todo está parado: mediciones, agentes y los dos controles programados (desactivados, no borrados). No se relanza nada hasta que Hernán lo pida.

## Para retomar
1. Si la máquina es otra: clonar el repo, rearmar los árboles con `git worktree add` y traer la rama `respaldo`: `arboles.tar.xz` se abre en `/home/claude/wt` (resultados sueltos de cada árbol) y `guiones.tar.xz` en `/` (guiones y datos de diseño). `sueltos.txt` es la lista.
2. Sacar el archivo `PAUSA` de esta carpeta y correr `relanzar.sh` (o solo lo que entre en el crédito). Cada cola saltea las vidas ya guardadas: una vida cortada se repite entera.
3. Los pilotos del carril C no están en relanzar.sh: su orden, carpeta y comando están en `pausa/fila.txt`.
4. Volver a activar «Control autónomo BioElastic» y «Respaldo control BioElastic», o crearlos de nuevo.

## Orden sugerido, gastando poco
1. **Duda y grupo** (carril A, wt/dudagrupo, agent/duda-grupo). Las mediciones gastan poco crédito; lo caro son los agentes. Con UN agente y sin vigilante alcanza.
   - LEÍDO, entero y una sola vez: los tres que vuelven, 300 pares. Primera principal demostrada: primeros 40 al volver a Atrapar derecho 0.9345 a 0.9943, +0.060 [0.039, 0.081]; vidas con menos del 70 %, 18 a 1. Pong al final 0.9979 a 0.9965, sin demostrar pero de tamaño de daño: por la regla «duda» hay que correr la ampliación de ese mundo (560300 a 560600) y decide el conjunto.
   - Espejo (segunda principal): cortado a 93 de 300 pares, SIN LEER. No leerlo hasta que esté entero.
2. **Invierte** (carril B, orden 11, wt/invierte08): cortado en la batería, sin leer.
3. **Mueve** (orden 10, wt/muevefija, no empezó) y **reexamen** de lo publicado con insiste (orden 12, no empezó): de este depende corregir el README.
4. **Las cinco piezas en W4** (agent/e2-conjunta 53d133bb: criterios y pruebas escritos, sin lanzar). Antes, entender pobre y cuna: w4_muertes1 y 2, w4_porque, e2_igual4 (no corrieron).
5. Diseño: mirar adelante (agent/mira 355f2750 y agent/mira-real; faltan mira-w4, mira-luz, adelante-iguales, adelante-brk); lo que una rama nunca vio (wt/nopisa, cambio sin subir de ramas.rs guardado en el respaldo, falta np8_dice; nopisa_cuna_a terminó y nadie la leyó, nopisa_cuna_b cortada); lo aprendido estorba (a5b7_lo_suyo y a5b7_igual08 terminaron y nadie los informó; faltan tandas 17, 18 y 19); tren (agent/reales 216511c5; faltan tren_diag2 y tren_sacude, criterios en dos partes sin escribir).
6. Tamaño (37), redes externas (70), MNIST 17 (80): cuando sobre.

## Agentes (Opus 5.6), se retoman con SendMessage si la sesión es la misma
a2c68dc2284be1a35 mediciones · a5b7c14af42fb2e8b estorba y mueve · a0bd02a3d2541cafc ramas · a61efb4401b5e03e5 vigilante y tomógrafo · a0e1ee8afdf724c09 mirar adelante · a5f614747542ca0d0 tren y batería · a7befa32545eda3aa tamaño y videos

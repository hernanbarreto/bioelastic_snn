#!/bin/bash
# La vuelta y el precio de la energía (vuelta y precio_energia _criterios.json), por turnos. Retoma desde lo que ya está.
cd "$(dirname "$0")/.." || exit 1
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
T=/home/claude/control/turno.sh
leer() { nice -n 12 python experiments/exp_central.py leer $1 $2 > results/$3/lectura_$2.txt; }
subir() {   # los datos crudos, al terminar cada tanda
  exec 8>/tmp/externas_git; flock 8
  git add results/idea_central results/precio_energia results/vuelta results/rivales 2>/dev/null
  git commit -qm "Datos: $1" && for i in 1 2 3; do git push -q origin HEAD:agent/externas && break; sleep 20; done
  flock -u 8; }
bash $T 50 vuelta-secuencia python experiments/exp_central.py correr vuelta secuencia && leer vuelta secuencia vuelta && subir "vuelta, secuencia"
bash $T 50 vuelta-w4 python experiments/exp_central.py correr vuelta w4 && leer vuelta w4 vuelta && subir "vuelta, w4"
for a in $(seq 2000000 250 2002750); do bash $T 50 precio-w4-$a python experiments/exp_central.py correr precio w4 $a $((a + 250)); done
leer precio w4 precio_energia; subir "precio, w4"
echo "$(date -u) completa"

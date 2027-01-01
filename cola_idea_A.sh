#!/bin/bash
# La idea central (idea_central_criterios.json), un turno por mundo y W4 de a 250 semillas. Retoma desde lo que ya está.
cd /home/claude/wt/externas || exit 1
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
T=/home/claude/control/prestado.sh
leer() { nice -n 12 python experiments/exp_central.py leer $1 $2 > results/$3/lectura_$2.txt; }
subir() {   # los datos crudos, al terminar cada tanda
  exec 8>/tmp/externas_git; flock 8
  git add results/idea_central results/precio_energia results/vuelta results/rivales 2>/dev/null
  git commit -qm "Datos: $1" && for i in 1 2 3; do git push -q origin HEAD:agent/externas && break; sleep 20; done
  flock -u 8; }
for m in secuencia familia_espejo_vuelve carro atrapar montana acrobot; do
  bash $T 20 idea-$m python experiments/exp_central.py correr idea $m && leer idea $m idea_central && subir "idea central, $m"
done
for a in $(seq 2000000 250 2002750); do bash $T 20 idea-w4-$a python experiments/exp_central.py correr idea w4 $a $((a + 250)); done
leer idea w4 idea_central; python experiments/exp_central.py veredicto > results/idea_central/veredicto.txt; subir "idea central, w4 y veredicto"
echo "$(date -u) completa"

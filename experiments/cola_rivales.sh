#!/bin/bash
# Las redes externas (rivales_criterios.json): ajuste por rondas, elección y medición, por turnos. Retoma desde lo que ya está.
cd "$(dirname "$0")/.." || exit 1
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
T=/home/claude/control/turno.sh
subir() {   # los datos crudos, al terminar cada tanda
  exec 8>/tmp/externas_git; flock 8
  git add results/idea_central results/precio_energia results/vuelta results/rivales 2>/dev/null
  git commit -qm "Datos: $1" && for i in 1 2 3; do git push -q origin HEAD:agent/externas && break; sleep 20; done
  flock -u 8; }
for r in 0 1 2; do for m in carro familia_espejo_vuelve montana acrobot secuencia; do for c in ac dqn_sin ewc dqn; do
  bash $T 70 ajuste-$r-$m-$c python experiments/exp_rivales.py ajustar $c $m $r || exit 1
done; done; done
[ -f results/rivales/eleccion.json ] || python experiments/exp_rivales.py elegir || exit 1
subir "redes externas, ajuste y elección"
for m in carro familia_espejo_vuelve montana acrobot secuencia; do bash $T 70 rivales-$m python experiments/exp_rivales.py correr $m && python experiments/exp_rivales.py leer $m > results/rivales/lectura_$m.txt; subir "redes externas, $m"; done
echo "$(date -u) completa"

#!/bin/bash
# Las redes externas (rivales_criterios.json): ajuste, elección y medición. Retoma desde lo que ya está.
cd "$(dirname "$0")/.." || exit 1
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
renice -n 8 -p $$ > /dev/null
subir() {
  git add results/rivales 2>/dev/null
  git commit -qm "Datos: redes externas, $1" && for i in 1 2 3; do git pull -q --rebase --autostash origin agent/externas && git push -q origin HEAD:agent/externas && break; sleep 20; done; }
python experiments/exp_rivales.py ajustar || exit 1
[ -f results/rivales/eleccion.json ] || python experiments/exp_rivales.py elegir || exit 1
subir "ajuste y elección"
python experiments/exp_rivales.py correr && subir "medición"
echo "$(date -u) completa"

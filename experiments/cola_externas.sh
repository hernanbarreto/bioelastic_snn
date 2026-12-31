#!/bin/bash
# La idea central, la vuelta y el precio de la energía sobre la 0.7.0 (idea_central, vuelta y precio_energia _criterios.json). Retoma desde lo que ya está.
cd "$(dirname "$0")/.." || exit 1
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
renice -n 8 -p $$ > /dev/null
subir() {   # los datos crudos, al terminar cada tanda
  git add results/idea_central results/precio_energia results/vuelta 2>/dev/null
  git commit -qm "Datos: $1" && for i in 1 2 3; do git pull -q --rebase --autostash origin agent/externas && git push -q origin HEAD:agent/externas && break; sleep 20; done; }
una() { python experiments/exp_central.py correr "$1" "$2" && subir "$1, $2"; }
una idea secuencia
una idea familia_espejo_vuelve
una idea carro
una idea atrapar
una idea acrobot
una idea montana
una vuelta secuencia
una idea w4
una precio w4
una vuelta w4
echo "$(date -u) completa"

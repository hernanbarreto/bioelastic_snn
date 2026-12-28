#!/bin/bash
# La red entera, enmienda 1: coordenadas comunes en los mundos compartidos. En Rust, un proceso; retoma. Espera a cola_entera.sh por el candado.
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1
cd "$(dirname "$0")/.." || exit 1
exec 7> /tmp/cola_transferencia.lock; flock 7
sube() { git add results/entera && git commit -qm "$1" && git push -q origin agent/entera; }
for m in espejo secuencia atrapar pong carro montana acrobot calle quietud quietud_carro; do
  nice python3 experiments/exp_entera.py correr $m primera entera_comun 7>&- || { echo "se detiene en $m"; exit 1; }
  sube "Red entera, coordenadas comunes: $m"
done
nice python3 experiments/exp_entera.py traer /home/claude/wt/contraste/results/recuerdos 7>&- && sube "Red entera: vidas compartidas"
echo LISTO comun

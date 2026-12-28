#!/bin/bash
# La red entera (entera_criterios.json), en Rust, un proceso; retoma de la caché. Comparte el turno con cola_ejes.sh del árbol transferencia.
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1
cd "$(dirname "$0")/.." || exit 1
exec 7> /tmp/cola_transferencia.lock; flock 7
sube() { git add results/entera && git commit -qm "$1" && git push -q origin agent/entera; }
for m in familia familia_muda familia_espejo secuencia w4 espejo pong calle carro atrapar acrobot montana quietud quietud_carro; do
  nice python3 experiments/exp_entera.py correr $m 7>&- || { echo "se detiene en $m"; exit 1; }
  sube "Red entera: $m"
done
nice python3 experiments/exp_entera.py traer /home/claude/wt/contraste/results/recuerdos 7>&- && sube "Red entera: vidas compartidas con la confirmación de los recuerdos"
echo LISTO entera

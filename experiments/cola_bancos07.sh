#!/bin/bash
# Pong de 20 minutos, Esquivar, Buscar y Breakout con la 0.7.0 (bancos07_criterios.json). Un proceso; retoma. Espera a que cola_w4largo.sh deje su lugar
cd "$(dirname "$0")/.." || exit 1
export BANCOS=07; mkdir -p results/version07/bancos
exec 7> /tmp/cola_w4largo.lock; flock 7
for m in esquivar buscar sesion breakout; do
  python3 experiments/bancos060.py correr $m 7>&- && python3 experiments/bancos060.py leer $m 7>&- > results/version07/bancos/lectura_$m.txt || { echo "se detiene en $m"; exit 1; }
  git add results/version07/bancos && git commit -qm "0.7.0: $m" && git push -q origin HEAD
done
echo LISTO bancos07

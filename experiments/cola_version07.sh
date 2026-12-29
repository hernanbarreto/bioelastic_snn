#!/bin/bash
# Ubicarse, elegir y los actos, solos y juntos (version07_criterios.json, orden_nuevo), en Rust, un proceso; retoma y saltea lo ya leído. W4 largo va aparte: cola_w4largo.sh
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1
cd "$(dirname "$0")/.." || exit 1
R=results/version07; mkdir -p $R
exec 7> /tmp/cola_transferencia.lock; flock 7
una() { # mundo, tanda
  [ -s "$R/informe_$1_$2.json" ] && return
  local l="$R/lectura_$1.txt"; [ "$2" = ampliacion ] && l="$R/lectura_$1_ampliacion.txt"
  python3 experiments/exp_version07.py correr "$1" "$2" 7>&- || { echo "se detiene en $1"; exit 1; }
  python3 experiments/exp_version07.py leer "$1" "$2" 7>&- > "$l" || { echo "no se pudo leer $1"; exit 1; }
  git add $R/$1* $R/*_$1* && git commit -qm "version07: $1, $2" && git push -q origin HEAD; }
una acrobot primera
una familia_espejo_vuelve primera
una cambio_par ampliacion
for m in atrapar carro calle montana cambio_doble pong_espejo quietud quietud_carro cambio_muerto montana_lenta un_eje; do una $m primera; done
echo LISTO version07

#!/bin/bash
# El lugar que deja W4 largo: la vuelta a Atrapar y la ampliación de cambio_par, mientras cola_version07.sh termina acrobot. Lo que ya está leído se saltea
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1
cd "$(dirname "$0")/.." || exit 1
R=results/version07; exec 7> /tmp/cola_w4largo.lock; flock 7
una() {
  [ -s "$R/informe_$1_$2.json" ] && return
  local l="$R/lectura_$1.txt"; [ "$2" = ampliacion ] && l="$R/lectura_$1_ampliacion.txt"
  python3 experiments/exp_version07.py correr "$1" "$2" 7>&- || { echo "se detiene en $1"; exit 1; }
  python3 experiments/exp_version07.py leer "$1" "$2" 7>&- > "$l" || { echo "no se pudo leer $1"; exit 1; }
  git add $R/$1* $R/*_$1* && git commit -qm "version07: $1, $2" && git push -q origin HEAD; }
una familia_espejo_vuelve primera
una cambio_par ampliacion
echo LISTO version07b

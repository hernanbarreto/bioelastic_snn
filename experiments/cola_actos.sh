#!/bin/bash
# Notar que los actos cambiaron de efecto (actos_criterios.json). Un proceso; retoma. NO se lanza hasta que se confirme la base.
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$(dirname "$0")/.." || exit 1
mkdir -p results/actos
exec 7> /tmp/cola_transferencia.lock; flock 7
for m in $(python3 -c "import json; print(*json.load(open('experiments/actos_criterios.json'))['semillas'])"); do
  nice python3 experiments/exp_actos.py correr primera "$m" 7>&- || { echo "se detiene en $m"; exit 1; }
  if [ "$m" = w4 ] && ! diff -rq results/actos/w4/hr results/actos/w4/hr_actos; then echo "W4 difiere: se detiene"; exit 1; fi
  git add results/actos && git commit -qm "Actos: $m" && git push -q
done
nice python3 experiments/exp_actos.py leer primera && echo LISTO actos

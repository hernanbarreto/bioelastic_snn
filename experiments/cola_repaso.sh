#!/bin/bash
# Cola de ¿hace falta dormir? (repaso_criterios.json): bancos, vida de desafíos, W4 y mantenimiento. Espera a cola_convivencia.sh, y toma de
# su rama las vidas que comparte y las elecciones. De a un proceso.
# Uso: setsid nohup bash experiments/cola_repaso.sh >> results/repaso/cola.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec 5> /tmp/cola_repaso.lock
flock -n 5 || { echo "ya hay una cola"; exit 1; }
# convivencia termina cuando su informe está en su rama: así no importa en qué orden se relancen las colas
until git cat-file -e agent/convivencia:results/desafios/informe_convivencia.txt 2> /dev/null; do sleep 120; done
guardar() { [ "$(git branch --show-current)" = agent/restituir ] || return 0
  git add results/desafios results/repaso; git commit -qm "${1:-Repaso y mantenimiento: caché de las mediciones}" -- results/desafios results/repaso $2 > /dev/null; git push -q origin agent/restituir; }
lugar() { while [ "$(pgrep -fc '^[^ ]*python3 experiments/(medir_|exp_|diag_)')" -ge 2 ]; do sleep 60; done; }
( while sleep 300; do guardar; done ) 5>&- & G=$!
trap 'kill $G; guardar' EXIT
# las vidas de la enmienda 6, tal cual, sin pisar nada
git archive agent/convivencia results/desafios | tar x --skip-old-files
S=experiments/exp_desafios.py R=experiments/exp_repaso.py
for t in "$S fijar heredar" \
  "$R banco smnist_mir ninguno,bloque,acoplado,goteo,ram_tod,ram_sal,ram_sal_aco 19000-19020" \
  "$R banco pmnist_hlop ninguno,bloque,acoplado,goteo,ram_tod,ram_sal,ram_sal_aco 19000-19005" \
  "$R banco pmnist_agem ninguno,bloque,acoplado,goteo,ram_tod,ram_sal,ram_sal_aco 19000-19005" \
  "$S correr secuencia duerme,default,gotea,duerme_c,gotea_c,ACC,suf_acc_got,ACC_SIN 14000-14030" \
  "$S correr quietud duerme,default,gotea,ACC,suf_acc_got 14200-14220" \
  "$S correr quietud_carro duerme,default,gotea,ACC,suf_acc_got 14300-14320" \
  "$R w4 default,duerme,gotea,duerme_c,gotea_c 19100-19200" \
  "$R leer" \
  "$S fijar forma" \
  "$S correr secuencia FORMA,FORMA_MAN,FORMA_MAN_TOPE 14400-14430" \
  "$S correr quietud FORMA,FORMA_MAN,FORMA_MAN_TOPE 14500-14520" \
  "$S correr quietud_carro FORMA,FORMA_MAN,FORMA_MAN_TOPE 14600-14620" \
  "$S mantenimiento"; do
  lugar
  echo "== $(date -u +%FT%TZ) $t"
  nice python3 $t || { echo "== se detiene en: $t"; exit 1; }
  case "$t" in *fijar*) guardar "Repaso y mantenimiento: ${t##* }, elegido con la regla preinscripta" experiments/desafios_criterios.json;; esac
done
echo "== fin"

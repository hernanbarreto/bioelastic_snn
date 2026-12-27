#!/bin/bash
# Cola de ¿hace falta dormir? (repaso_criterios.json). Dos partes, cada una de a un proceso:
#   cola_repaso.sh bancos    los tres bancos y W4, en Python
#   cola_repaso.sh vida      la vida de desafíos y el mantenimiento, en Rust. Antes comprueba que cada condición nueva dé lo mismo que Python
# Las dos esperan el informe de convivencia, que decide la forma de las ramas. Retoman desde la caché.
# Uso: setsid nohup bash experiments/cola_repaso.sh bancos >> results/repaso/cola_bancos.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OPENBLAS_CORETYPE=Haswell BIOELASTIC_NUCLEO=1
P=${1:?bancos o vida}
exec 5> /tmp/cola_repaso_$P.lock
flock -n 5 || { echo "ya hay una cola"; exit 1; }
until git cat-file -e agent/convivencia:results/desafios/informe_convivencia.txt 2> /dev/null; do sleep 60; done
guardar() { [ "$(git branch --show-current)" = agent/restituir ] || return 0
  ( flock 4; git add results/desafios results/repaso; git commit -qm "${1:-Repaso y mantenimiento: caché de las mediciones}" -- results/desafios results/repaso $2 > /dev/null
    git push -q origin agent/restituir ) 4> /tmp/cola_repaso_git.lock; }
lugar() { while [ "$(pgrep -fc '^[^ ]*python3 experiments/(medir_|exp_|diag_)')" -ge 2 ]; do sleep 30; done; }
( while sleep 300; do guardar; done ) 5>&- & G=$!
trap 'kill $G; guardar' EXIT
S=experiments/exp_desafios.py R=experiments/exp_repaso.py
F=ninguno,bloque,acoplado,goteo,ram_tod,ram_sal,ram_sal_aco
if [ "$P" = bancos ]; then set -- \
  "$R banco smnist_mir $F 19000-19020" "$R banco pmnist_hlop $F 19000-19005" "$R banco pmnist_agem $F 19000-19005" \
  "$R w4 default,duerme,gotea,duerme_c,gotea_c 19100-19200" "$R leer"
else
  # las vidas de la enmienda 6, tal cual, sin pisar nada: con ellas se elige la forma
  git archive agent/convivencia results/desafios | tar x --skip-old-files
  set -- "$S fijar heredar" "$R igualdad gotea,gotea_c,duerme_c,suf_acc_got" \
  "$S correr secuencia default,duerme,gotea,duerme_c,gotea_c,ACC,ACC_SIN,suf_acc_got 20000-20100" \
  "$S correr quietud default,duerme,gotea,ACC,suf_acc_got 20400-20500" \
  "$S correr quietud_carro default,duerme,gotea,ACC,suf_acc_got 20600-20700" "$R leer" \
  "$S fijar forma" "$R igualdad FORMA_MAN,FORMA_MAN_TOPE" \
  "$S correr secuencia FORMA,FORMA_MAN,FORMA_MAN_TOPE 21000-21100" "$S correr calle FORMA,FORMA_MAN 21800-21900" \
  "$S correr quietud FORMA,FORMA_MAN,FORMA_MAN_TOPE 21400-21500" "$S correr quietud_carro FORMA,FORMA_MAN,FORMA_MAN_TOPE 21600-21700" \
  "$S mantenimiento"
fi
for t in "$@"; do
  lugar
  echo "== $(date -u +%FT%TZ) $t"
  nice python3 $t || { echo "== se detiene en: $t"; exit 1; }
  case "$t" in *fijar*) guardar "Repaso y mantenimiento: ${t##* }, elegido con la regla preinscripta" experiments/desafios_criterios.json;; esac
done
echo "== fin"

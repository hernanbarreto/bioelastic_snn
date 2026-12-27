#!/bin/bash
# Cola de ¿hace falta dormir? (repaso_criterios.json). De a un proceso, de lo rápido a lo lento: smnist, la vida de desafíos, W4, el
# mantenimiento, y al final los dos bancos permutados, con las tres formas que deciden adelante. El orden no cambia ningún criterio: los tres
# bancos cuentan como un mundo y el veredicto espera a los tres.
# Espera el informe de convivencia, que decide la forma de las ramas. Retoma desde la caché.
# Uso: setsid nohup bash experiments/cola_repaso.sh >> results/repaso/cola.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OPENBLAS_CORETYPE=Haswell BIOELASTIC_NUCLEO=1
exec 5> /tmp/cola_repaso.lock
flock -n 5 || { echo "ya hay una cola"; exit 1; }
guardar() { [ "$(git branch --show-current)" = agent/restituir ] || return 0
  git add results/desafios results/repaso; git commit -qm "${1:-Repaso y mantenimiento: caché de las mediciones}" -- results/desafios results/repaso $2 > /dev/null
  git push -q origin agent/restituir; }
lugar() { while [ "$(pgrep -fc '^[^ ]*python3 experiments/(medir_|exp_|diag_)')" -ge 2 ]; do sleep 30; done; }
( while sleep 300; do guardar; done ) 5>&- & G=$!
trap 'kill $G; guardar' EXIT
S=experiments/exp_desafios.py R=experiments/exp_repaso.py
D=ninguno,bloque,acoplado F=$D,goteo,ram_tod,ram_sal,ram_sal_aco
corre() { lugar; echo "== $(date -u +%FT%TZ) $1"; nice python3 $1 || { echo "== se detiene en: $1"; exit 1; }
  case "$1" in *fijar*) guardar "Repaso y mantenimiento: ${1##* }, elegido con la regla preinscripta" experiments/desafios_criterios.json;; esac; }
espera() { until git cat-file -e agent/convivencia:results/desafios/informe_convivencia.txt 2> /dev/null; do sleep 60; done; }
espera
corre "$R igualdad_bancos $F"
corre "$R banco smnist_mir $F 19000-19020"
corre "$R igualdad gotea,gotea_c,duerme_c,suf_acc_got 10000"
corre "$S correr secuencia default,duerme,gotea,duerme_c,gotea_c,suf_acc,suf_acc_sin,suf_acc_got 20000-20100"
corre "$S correr quietud default,duerme,gotea,suf_acc,suf_acc_got 20400-20500"
corre "$S correr quietud_carro default,duerme,gotea,suf_acc,suf_acc_got 20600-20700"
corre "$R w4 default,duerme,gotea,duerme_c,gotea_c 19100-19500"
corre "$R leer"
git archive agent/convivencia results/desafios | tar x --skip-old-files      # las vidas de la enmienda 6, sin pisar nada: con ellas se elige la forma
corre "$S fijar heredar"
corre "$S fijar forma"
corre "$R igualdad FORMA_MAN 10000"
corre "$S correr secuencia FORMA,FORMA_MAN 21000-21100"
corre "$S correr calle FORMA,FORMA_MAN 21800-21900"
corre "$S correr quietud FORMA,FORMA_MAN 21400-21500"
corre "$S correr quietud_carro FORMA,FORMA_MAN 21600-21700"
corre "$S mantenimiento"
for f in $D goteo,ram_tod,ram_sal,ram_sal_aco; do
  corre "$R banco pmnist_hlop $f 19000-19005"
  corre "$R banco pmnist_agem $f 19000-19005"
done
corre "$R leer"
corre "$S correr secuencia FORMA_MAN_TOPE 21000-21100"      # el tope del hipocampo no está en Rust; no corre si la forma no tiene hipocampo
corre "$S mantenimiento"
echo "== fin"

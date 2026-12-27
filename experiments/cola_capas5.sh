#!/bin/bash
# La medición formal de los bancos en el motor en Rust. Retoma de la caché; se niega si las tasas no están fijadas.
cd "$(dirname "$0")/.." || exit 1
export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec 9> /tmp/cola_capas.lock
flock -n 9 || exit 0
( while sleep 300; do git add results/capas results/mundo && git commit -qm "Capas: caché de las mediciones"; git push -q origin agent/capas; done ) 9>&- & G=$!
trap 'kill $G; git add results/capas results/mundo && git commit -qm "Capas: caché de las mediciones"; git push -q origin agent/capas' EXIT
[ -f results/mundo/necesidad_cap/tasas.json ] && [ ! -f results/mundo/necesidad_cap/veredicto.json ] && ! pgrep -f w4_capas.py > /dev/null && {
  nice python3 experiments/w4_capas.py medir; nice python3 experiments/w4_capas.py veredicto > results/capas/w4_veredicto.txt; }
for b in arbol habla cifras; do nice python3 experiments/exp_capas.py medir $b 13000-13099; done
nice python3 experiments/exp_capas.py veredicto > results/capas/veredicto.txt
nice python3 experiments/juegos_capas.py medir
nice python3 experiments/juegos_capas.py veredicto > results/capas/juegos_veredicto.txt
# segunda tanda: tiempo y tamaño, y CIFAR a igual capacidad, en Python, al final
nice python3 experiments/exp_energia_capas.py piloto > results/capas/energia_piloto.txt && nice python3 experiments/exp_energia_capas.py medir &&
  nice python3 experiments/exp_energia_capas.py veredicto > results/capas/energia.txt
for q in tiempo tamano niveles cifar; do
  nice python3 experiments/exp_capas2.py piloto $q && bash experiments/fijar_capas2.sh $q && nice python3 experiments/exp_capas2.py medir $q
  nice python3 experiments/exp_capas2.py veredicto $q > results/capas/$q.txt
done

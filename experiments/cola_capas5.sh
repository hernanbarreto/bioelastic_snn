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
export PRUEBA=sus
nice python3 experiments/juegos_capas.py medir
nice python3 experiments/juegos_capas.py medir      # completa los brazos agregados mientras corría
nice python3 experiments/juegos_capas.py veredicto > results/capas/juegos_sus_veredicto.txt
nice python3 experiments/desafios_capas.py medir
nice python3 experiments/desafios_capas.py veredicto > results/capas/desafios_sus_veredicto.txt
# la versión 0.4.0 entera (version04_criterios.json); el W4 con el crítico de la entrada salió: esa pieza no entra
nice python3 experiments/version04.py medir w4 pong carro atrapar acrobot montana
nice python3 experiments/version04.py veredicto > results/capas/version04.txt
nice python3 experiments/version04.py calibrar smnist_mir && nice python3 experiments/version04.py medir smnist_mir smnist_mir_comun
nice python3 experiments/version04.py veredicto > results/capas/version04.txt
# otra vez: la primera pasada usó el camino en Rust, que no aprendía la vuelta (nucleo_externo.py)
nice python3 experiments/version04.py calibrar smnist_mir && nice python3 experiments/version04.py medir smnist_mir smnist_mir_comun
nice python3 experiments/version04.py veredicto > results/capas/version04.txt
nice python3 experiments/version04.py calibrar pmnist_agem pmnist_hlop && nice python3 experiments/version04.py medir
nice python3 experiments/version04.py veredicto > results/capas/version04.txt
# primero la tasa única, la que usa el default 0.4.0; después Breakout, y al final los permutados con su tasa calibrada
nice python3 experiments/version04.py medir pmnist_agem_comun pmnist_hlop_comun
nice python3 experiments/version04.py veredicto > results/capas/version04.txt
nice python3 experiments/version04.py medir breakout
nice python3 experiments/version04.py veredicto > results/capas/version04.txt
nice python3 experiments/version04.py calibrar pmnist_agem pmnist_hlop && nice python3 experiments/version04.py medir
nice python3 experiments/version04.py veredicto > results/capas/version04.txt
unset PRUEBA
# más capas en los desafíos, sobre el default 0.4.0: vive en otra carpeta (rama agent/profundidad) porque acá el default es el 0.3.0
bash /home/claude/wt/capas-v04/experiments/cola_profundidad.sh
# segunda tanda: tamaño (decide si nacer en columna queda), niveles, energía, tiempo, y CIFAR a igual capacidad al final
tanda() { nice python3 experiments/exp_capas2.py piloto $1 && bash experiments/fijar_capas2.sh $1 && nice python3 experiments/exp_capas2.py medir $1
  nice python3 experiments/exp_capas2.py veredicto $1 > results/capas/$1.txt; }
tanda tamano
tanda niveles
nice python3 experiments/exp_energia_capas.py piloto > results/capas/energia_piloto.txt && nice python3 experiments/exp_energia_capas.py medir &&
  nice python3 experiments/exp_energia_capas.py veredicto > results/capas/energia.txt
tanda tiempo
tanda cifar

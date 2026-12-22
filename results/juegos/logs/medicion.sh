#!/bin/bash
# Cola de la medición preinscrita (1f03cec) y de la maestría; un proceso, nice 19. Caché por semilla.
cd /home/claude/wt/bateria
export OMP_NUM_THREADS=1
P="nice -n 19 python3 experiments/exp_bateria.py"
for s in $(seq 0 29); do
  $P correr breakout default h3c_sin_modos logodds_sin_modos dqn acl azar seguidor interceptor --semillas $s --grabar 0
done
for s in $(seq 0 19); do
  $P correr montana default h3c_sin_modos logodds_sin_modos dqn acl azar bombeo --semillas $s --grabar 0
done
for s in $(seq 0 9); do
  $P correr carro default h3c_sin_modos logodds_sin_modos dqn acl azar pd --semillas $s --grabar 0
done
M="nice -n 19 python3 experiments/exp_maestria.py"
$M correr planificador_vector --semillas 30-39
for s in $(seq 30 39); do
  $M correr default --semillas $s
  if [ $s -le 34 ]; then $M correr acl --semillas $s; fi
done
for v in default h3c_sin_modos logodds_sin_modos; do
  $P correr montana_moldeada $v --semillas 100-104 --dir results/juegos/montana_moldeada/diagnostico --pasos 100000 --grabar 100 --largo_video 600
done
echo FIN

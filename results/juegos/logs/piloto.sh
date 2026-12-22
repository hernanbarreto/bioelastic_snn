#!/bin/bash
cd /home/claude/wt/bateria
export OMP_NUM_THREADS=1
P="nice -n 19 python3 experiments/exp_bateria.py"
$P correr breakout default --semillas 100 --dir results/bateria/breakout/piloto --grabar 100
$P correr montana default --semillas 100 --dir results/bateria/montana/piloto --grabar 100
$P piloto_rl breakout --solo dqn
$P piloto_rl montana --solo dqn
$P piloto_rl breakout --solo acl
$P piloto_rl montana --solo acl
$P correr breakout default h3c_sin_modos logodds_sin_modos --semillas 101-102 --dir results/bateria/breakout/piloto
$P correr montana default h3c_sin_modos logodds_sin_modos --semillas 101-102 --dir results/bateria/montana/piloto
echo FIN

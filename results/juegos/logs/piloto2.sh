#!/bin/bash
cd /home/claude/wt/bateria
export OMP_NUM_THREADS=1
while ! grep -q FIN results/bateria/logs/piloto.log; do sleep 20; done
P="nice -n 19 python3 experiments/exp_bateria.py"
$P piloto_rl breakout --solo acl
$P piloto_rl breakout --solo dqn
$P correr carro default --semillas 100 --dir results/bateria/carro/piloto --grabar 100 --pasos 50000 --largo_video 600
$P piloto_rl carro --pasos 50000
echo FIN2

#!/bin/bash
# a7bef: piloto de MNIST permutado con 32, 128 y 512 unidades; mientras corre, la tanda de Breakout queda en pausa
B=$(pgrep -f "bash /home/claude/control/breakout07_diag.sh"); P=$(pgrep -P $B)
kill -STOP $P
BIOELASTIC_NUCLEO=1 nice -n 12 python3 /tmp/camino/v/mnist_tam.py
kill -CONT $P

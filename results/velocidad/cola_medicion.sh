#!/bin/bash
# cola de la medición preinscrita (README 6.24), un proceso, con caché por semilla: se relanza sin repetir
cd /home/claude/wt/velocidad
export OMP_NUM_THREADS=1
N="nice -n 10 python3"
$N experiments/exp_velocidad.py correr pong default,rd,tf,grande --grabar 1000
NECESIDAD=vel $N experiments/exp_necesidad.py correr vm,rd,tf 3058-3193
$N experiments/exp_velocidad.py correr breakout default,rd,tf --grabar 1000
$N experiments/exp_velocidad.py bancos
$N experiments/examen.py correr '{"nombre": "repaso_despierto", "cerebro": {"repaso": {"kappa": 2.0, "largo": 8}}, "externo": {"aprendiz": "h3c_lo_vm_rd", "hp": {"eps": 0.3, "kappa": 2.0, "largo": 8}}}'
$N experiments/examen.py correr '{"nombre": "tercer_factor", "cerebro": {"tercer_factor": 0.001}}'
echo FIN

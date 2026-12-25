#!/bin/bash
# resto de la cola: espera a Breakout (PID $1), diagnóstico, bancos y examen
cd /home/claude/wt/velocidad
export OMP_NUM_THREADS=1
N="nice -n 10 python3"
while [ -n "$1" ] && kill -0 $1 2>/dev/null; do sleep 5; done
$N experiments/exp_velocidad.py correr breakout default,rd,tf --grabar 1000
results/velocidad/cola_diagnostico.sh
$N experiments/exp_velocidad.py bancos
$N experiments/examen.py correr '{"nombre": "repaso_despierto", "cerebro": {"repaso": {"kappa": 2.0, "largo": 8}}, "externo": {"aprendiz": "h3c_lo_vm_rd", "hp": {"eps": 0.3, "kappa": 2.0, "largo": 8}}}'
$N experiments/examen.py correr '{"nombre": "tercer_factor", "cerebro": {"tercer_factor": 0.001}}'
echo FIN

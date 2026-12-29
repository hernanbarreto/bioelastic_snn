export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1; cd /home/claude/wt/compite
for m in carro pong acrobot montana; do nice -n 15 python3 experiments/exp_marca.py correr $m; echo "== $m"; done
echo LISTO

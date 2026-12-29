export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1; cd /home/claude/wt/compite
until grep -q TODO /tmp/rec/riv2.log; do sleep 5; done
P="nice -n 15 python3 experiments/exp_rival.py parejas"
$P acrobot 14000 14020 hr /tmp/rec/riv
echo PA
$P montana 14000 14012 hr /tmp/rec/riv
echo PM

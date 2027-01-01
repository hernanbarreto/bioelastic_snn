cd /home/claude/wt/porta; export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1
for p in mueve busca; do timeout 500 python experiments/exp_piezas.py probar $p > /home/claude/revisa/probar_$p.log 2>&1; done

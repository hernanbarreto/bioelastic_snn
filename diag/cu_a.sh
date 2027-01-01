cd /tmp/cunaN; export PYTHONPATH=/tmp/cunaN:/tmp/cunaN/experiments OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1; exec nice -n 15 python3 /tmp/cu_a.py "$@"

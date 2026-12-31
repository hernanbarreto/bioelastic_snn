cd /tmp/rivN; export PYTHONPATH=/tmp/rivN:/tmp/rivN/experiments OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1; exec nice -n 8 python3 /tmp/rv.py "$@"

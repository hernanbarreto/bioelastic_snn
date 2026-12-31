cd /tmp/compN; export PYTHONPATH=/tmp/compN:/tmp/compN/experiments OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1; exec nice -n 12 python3 "$@"

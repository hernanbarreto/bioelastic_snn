cd ${RA:-/tmp/candN}; export TOMOGRAFO_RAIZ=$PWD PYTHONPATH=$PWD:$PWD/experiments OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1; exec nice -n 10 python3 /tmp/ev.py "$@"

cd /tmp/ondaN; export TOMOGRAFO_RAIZ=$PWD PYTHONPATH=$PWD:$PWD/experiments OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 BIOELASTIC_CON_MAPA=1; exec nice -n 12 python3 /tmp/onda.py "$@"

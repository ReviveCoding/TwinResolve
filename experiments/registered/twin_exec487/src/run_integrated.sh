set -e
while [ ! -s twin_exec487/data/lookup_labels_1_1.npy ] || [ ! -s twin_exec487/data/gnn_1.npy ]; do sleep 10; done
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 WORKERS=3 python twin_exec487/src/integrated.py

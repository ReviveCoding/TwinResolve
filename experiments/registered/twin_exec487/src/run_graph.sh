set -e
while [ ! -s twin_exec487/data/gnn_1.npy ]; do sleep 10; done
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 WORKERS=3 python twin_exec487/src/graph_policy.py
OPENBLAS_NUM_THREADS=1 /tmp/twin-exec487/torchenv/bin/python twin_exec487/src/validate_graph.py

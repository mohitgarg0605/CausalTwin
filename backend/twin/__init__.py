import os

# The twin makes thousands of tiny tree-model predictions; on many-core machines
# OpenMP thread start-up dwarfs the work (measured: 179 s -> 10 s single-threaded).
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import os

# Keep the laptop safe: never touch the GPU, one OpenMP thread per rank.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")

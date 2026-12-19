"""x86 关系级 Host 编排原型。

导入子模块之前先把 BLAS 线程数锁成 1：进程池用 fork 创建，父进程里多出来的线程会被带进子进程。
"""
import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

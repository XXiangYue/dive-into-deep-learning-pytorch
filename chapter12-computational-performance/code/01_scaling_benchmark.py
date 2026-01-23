r"""第 12 章 计算性能：先量一下向量化到底比 for 循环快多少。

同一件事（两个向量逐元素相加）写两遍：Python 循环、numpy 向量化。
规模从 10^4 到 10^6，每档重复几次取平均。
"""

import time

import numpy as np

SIZES = (10 ** 4, 10 ** 5, 10 ** 6)


def timeit(fn, repeat=5):
    """跑 repeat 次，返回平均耗时（秒）。"""
    t0 = time.time()
    for _ in range(repeat):
        fn()
    return (time.time() - t0) / repeat


def py_loop_add(a, b, out):
    """Python 逐元素循环相加。"""
    for i in range(a.shape[0]):
        out[i] = a[i] + b[i]
    return out

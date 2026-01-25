r"""第 12 章 计算性能：异步计算与前端开销。

本机没有 GPU，所以「异步」只能从 CPU 上间接观察，但结论是同一套：

1. 小算子的**每次调用开销**远大于浮点计算本身。
   1000 次 $8\times8$ 矩阵乘和 1 次 $80\times80$ 矩阵乘的 FLOPs 完全相同
   （$2\cdot80^3 = 1000\cdot2\cdot8^3$），耗时却差几十倍 ——
   这就是 GPU 上「Python 前端喂不饱后端」的同款现象，只是 CPU 上量级小。
2. 生产者/消费者队列：主线程「提交」完所有任务就返回，
   真正执行在 worker 线程里。这就是「异步 = 提交立刻返回，同步点推后」。
   队列有界时主线程会被阻塞 —— 背压（back-pressure）决定异步程度。
3. GIL：Python 级循环多线程加速比 ≈ 1；numpy 释放 GIL，能到 1.3 倍左右。
   所以**异步不等于并行**，别把两者混着说。
"""

import queue
import threading
import time

import numpy as np

SMALL = 8     # 小矩阵边长
BIG = 80      # 与 1000 个 8x8 矩阵乘等 FLOPs：2*80**3 == 1000*2*8**3
REPEAT = 1000


def timeit_median(fn, repeat=7, warmup=1):
    """中位耗时（秒），先预热一次。与 01 号文件里的实现一致，故意重复。"""
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    return float(np.median(samples))


def bench_frontend_overhead(rng=None):
    r"""同一份 FLOPs，拆成 1000 次小算子 vs 一次大算子。

    返回 (小算子总耗时, 大算子耗时, 单次小算子耗时微秒)。
    """
    rng = rng or np.random.default_rng(0)
    small_a = rng.random((SMALL, SMALL))
    small_b = rng.random((SMALL, SMALL))
    big_a = rng.random((BIG, BIG))
    big_b = rng.random((BIG, BIG))

    def many_small():
        for _ in range(REPEAT):
            small_a @ small_b

    t_small = timeit_median(many_small, repeat=5)
    t_big = timeit_median(lambda: big_a @ big_b, repeat=5)
    return t_small, t_big, t_small / REPEAT * 1e6

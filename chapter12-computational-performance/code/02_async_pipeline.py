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


class Pipeline:
    """一个生产者/消费者流水线：submit 把任务入队，worker 线程取出来算。

    ``maxsize=0`` 表示队列无界（提交永不阻塞）；
    给一个小 ``maxsize`` 就会看到主线程被 worker 拖住 —— 这就是背压。
    """

    def __init__(self, maxsize=0):
        self.q = queue.Queue(maxsize=maxsize)
        self.results = []
        self.worker = threading.Thread(target=self._loop, daemon=True)
        self.worker.start()

    def _loop(self):
        while True:
            item = self.q.get()
            try:
                if item is None:
                    return
                a, b = item
                self.results.append(a @ b)
            finally:
                self.q.task_done()

    def submit(self, a, b):
        self.q.put((a, b))

    def close(self):
        self.q.put(None)
        self.worker.join()


def run_pipeline(n_tasks=200, maxsize=0, rng=None):
    """返回 (提交完成耗时, 全部完成耗时, 完成的任务数)。"""
    rng = rng or np.random.default_rng(1)
    a = rng.random((32, 32))
    b = rng.random((32, 32))

    pipe = Pipeline(maxsize=maxsize)
    t0 = time.perf_counter()
    for _ in range(n_tasks):
        pipe.submit(a, b)
    t_submit = time.perf_counter() - t0
    pipe.close()
    t_total = time.perf_counter() - t0
    return t_submit, t_total, len(pipe.results)

def _py_loop_chunk(n, rng):
    """纯 Python 循环：全程持有 GIL，多线程不可能加速。"""
    a = rng.random(n)
    b = rng.random(n)
    out = np.empty(n)
    for i in range(n):
        out[i] = a[i] + b[i]
    return out


def _vec_chunk(n, rng):
    """numpy 向量化：大段计算会释放 GIL，所以多线程能挤出一点加速。"""
    return rng.random(n) + rng.random(n)


def bench_threads(n=200000, workers=4, rng=None):
    r"""串行跑 workers 次 vs 开 workers 个线程，看加速比。

    返回值列表：[(名字, 串行秒, 并行秒, 加速比), ...]
    """
    from concurrent.futures import ThreadPoolExecutor

    rng = rng or np.random.default_rng(2)
    rows = []
    for name, fn, size in (("py_loop", _py_loop_chunk, n), ("numpy", _vec_chunk, n * 10)):
        t_serial = timeit_median(lambda: [fn(size, rng) for _ in range(workers)], repeat=3)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            def run_parallel():
                return list(ex.map(lambda _: fn(size, rng), range(workers)))

            t_par = timeit_median(run_parallel, repeat=3)
        rows.append((name, t_serial, t_par, t_serial / t_par))
    return rows


if __name__ == "__main__":
    print("== 前端开销：1000 次 8x8 vs 1 次 80x80（FLOPs 相同）==")
    t_small, t_big, us_per_op = bench_frontend_overhead()
    print(f"1000 次 8x8 = {t_small * 1e3:.3f} ms，单次 {us_per_op:.2f} us")
    print(f"1 次  80x80 = {t_big * 1e3:.3f} ms")
    print(f"比值 = {t_small / t_big:.1f}x；这部分差距全是调用/调度开销，不是算力")

    print("\n== 流水线：提交 vs 执行 ==")
    for maxsize in (0, 4):
        t_submit, t_total, done = run_pipeline(maxsize=maxsize)
        print(
            f"maxsize={maxsize:<2} 完成 {done} 个任务：提交 {t_submit * 1e3:7.3f} ms，"
            f"全部完成 {t_total * 1e3:7.2f} ms，提交只占 {t_submit / t_total * 100:5.1f}%"
        )

    print("\n== GIL：4 线程能不能加速 ==")
    for name, t_serial, t_par, speedup in bench_threads():
        print(
            f"{name:8s} 串行 {t_serial * 1e3:7.1f} ms  4 线程 {t_par * 1e3:7.1f} ms  "
            f"加速比 {speedup:4.2f}x"
        )
    print("\nGIL 锁死 Python 级循环；numpy 释放 GIL，但内存带宽是新的瓶颈。")

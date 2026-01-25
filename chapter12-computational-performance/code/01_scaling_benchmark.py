r"""第 12 章 计算性能：规模-耗时曲线。

三个实验共用同一套计时工具：
1. 逐元素相加：Python 循环 vs numpy 向量化，看常数因子的差距；
2. 矩阵乘：看「规模变大之后，每秒浮点运算数才爬上来」；
3. 用 log-log 最小二乘拟合 T = a * n^p，把幂指数 p 读出来。

计时纪律（这一章踩的第一个坑就在这里）：
- 用 ``time.perf_counter()``，不用 ``time.time()``（后者在 Windows 上的精度可能只有 15 ms）；
- 每次测量前先预热一次，把缓存、内存分配之类的首次开销摊掉；
- 重复多次取中位数，而不是均值（偶发的调度抖动会污染均值）。
"""

import math
import time

import numpy as np

SIZES = (10 ** 4, 10 ** 5, 10 ** 6, 10 ** 7)
DIMS = (64, 128, 256, 512, 1024)


def timeit_median(fn, repeat=7, warmup=1):
    """返回重复 repeat 次的中位耗时（秒），先 warmup 次预热。"""
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    return float(np.median(samples))


def py_loop_add(a, b, out):
    """用 Python 逐元素循环相加：每次迭代都有解释器和标量装箱开销。"""
    for i in range(a.shape[0]):
        out[i] = a[i] + b[i]
    return out

def bench_elementwise(sizes=SIZES, rng=None):
    """逐元素相加的规模-耗时表。

    n >= 10**7 时不再跑 Python 循环（单次要 1.5 秒，重复 3 次就是 5 秒），
    表里留 None，算加速比时跳过。
    """
    rng = rng or np.random.default_rng(0)
    rows = []
    for n in sizes:
        a = rng.random(n)
        b = rng.random(n)
        out = np.empty(n)

        t_vec = timeit_median(lambda: a + b)
        if n <= 10 ** 6:
            t_loop = timeit_median(lambda: py_loop_add(a, b, out), repeat=3)
        else:
            t_loop = None
        rows.append((n, t_loop, t_vec))
        loop_str = "-" if t_loop is None else f"{t_loop * 1e3:8.2f} ms"
        nsl_str = "-" if t_loop is None else f"{t_loop / n * 1e9:6.1f}"
        print(
            f"n={n:>9}  loop={loop_str}"
            f"  vec={t_vec * 1e3:8.3f} ms"
            f"  ns/elem(loop)={nsl_str}"
            f"  ns/elem(vec)={t_vec / n * 1e9:5.2f}"
        )
    return rows

def bench_matmul(dims=DIMS, rng=None):
    r"""矩阵乘的规模-耗时表，同时把 GFLOP/s 算出来。

    $2n^3$ 是 $n\times n$ 矩阵乘的浮点运算数（一次乘加算 2 次）。
    """
    rng = rng or np.random.default_rng(1)
    rows = []
    for d in dims:
        A = rng.random((d, d))
        B = rng.random((d, d))
        t = timeit_median(lambda: A @ B, repeat=5)
        gflops = 2 * d ** 3 / t / 1e9
        rows.append((d, t, gflops))
        print(f"d={d:>5}  t={t * 1e3:8.3f} ms  {gflops:8.1f} GFLOP/s")
    return rows


def fit_power_law(ns, ts):
    r"""拟合 $T = a\,n^{p}$：两边取对数变成直线，最小二乘求斜率。

    返回 (p, a)。$p\approx1$ 说明是线性（带宽受限），
    $p\approx3$ 说明是计算受限的矩阵乘；$p<3$ 通常是固定开销还没被摊薄。
    """
    x = np.log(np.asarray(ns, dtype=float))
    y = np.log(np.asarray(ts, dtype=float))
    p, log_a = np.polyfit(x, y, 1)
    return float(p), float(math.exp(log_a))

if __name__ == "__main__":
    print("== 逐元素相加 ==")
    ew = bench_elementwise()
    p_vec, _ = fit_power_law([r[0] for r in ew], [r[2] for r in ew])
    print(f"向量化版本的幂指数 p = {p_vec:.2f}（接近 1 表示线性，即带宽受限）")

    loop_rows = [r for r in ew if r[1] is not None]
    p_loop, _ = fit_power_law([r[0] for r in loop_rows], [r[1] for r in loop_rows])
    print(f"Python 循环的幂指数 p = {p_loop:.2f}（也是线性，但系数大两个数量级）")
    print(f"n=10**6 时 循环/向量化 = {loop_rows[-1][1] / loop_rows[-1][2]:.0f}x")

    print("\n== 矩阵乘 ==")
    mm = bench_matmul()
    p_mm, _ = fit_power_law([r[0] for r in mm], [r[1] for r in mm])
    p_big, _ = fit_power_law([r[0] for r in mm[2:]], [r[1] for r in mm[2:]])
    print(f"全部尺寸拟合 p = {p_mm:.2f}；只用 d>=256 拟合 p = {p_big:.2f}（理论上界 3）")
    print(
        f"算力从 {mm[0][2]:.1f} 爬到 {mm[-1][2]:.1f} GFLOP/s，"
        f"说明小规模时 BLAS 根本没被喂饱"
    )

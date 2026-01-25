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


def bench_elementwise(sizes=SIZES, rng=None):
    """返回 [(n, 循环耗时, 向量化耗时), ...]。"""
    rng = rng or np.random.default_rng(0)
    rows = []
    for n in sizes:
        a = rng.random(n)
        b = rng.random(n)
        out = np.empty(n)
        t_loop = timeit(lambda: py_loop_add(a, b, out))
        t_vec = timeit(lambda: a + b)
        rows.append((n, t_loop, t_vec))
    return rows


if __name__ == "__main__":
    print("== 向量化 vs Python 循环 ==")
    for n, t_loop, t_vec in bench_elementwise():
        # 向量化那列经常量到 0.000 ms（计时器分辨率不够），
        # 先用 1e-9 挡住除零，但这个比值明显不可信。
        ratio = t_loop / max(t_vec, 1e-9)
        print(
            f"n={n:>8}  loop={t_loop * 1e3:7.2f} ms  "
            f"vec={t_vec * 1e3:7.4f} ms  加速比={ratio:8.1f}x"
        )

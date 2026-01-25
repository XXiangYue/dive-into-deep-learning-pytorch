r"""第 12 章：多 GPU 数据并行（CPU 版）。

本机 0 张 GPU，但数据并行的**数学**和**工程瓶颈**在 CPU 上一样能跑：
把 4 个分片的梯度平均，必须和整批梯度完全相等（float64 下差 $\le 10^{-15}$），
然后量一下「串行 4 片」和「4 线程并行」的墙钟时间，看看加速比离 4 差多远。

真实 GPU 上的对应关系：

| 这里（CPU / numpy） | GPU / PyTorch |
|---|---|
| 4 个 worker 各算一片梯度 | 4 张卡各算一个 micro-batch 的梯度 |
| `np.mean` 合并梯度 | `ncclAllReduce` 求和再除以卡数 |
| 线程池 `ThreadPoolExecutor` | `torch.distributed` + `DistributedDataParallel` |
| 内存带宽是瓶颈 | NVLink/PCIe 带宽是瓶颈 |

模型是 64-32-10 的两层 MLP，交叉熵损失；数据用高斯 blobs 合成，不用下载。
"""

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

N_SAMPLES = 4096
D_IN, D_HIDDEN, D_OUT = 64, 32, 10


def make_data(n=N_SAMPLES, seed=0):
    """合成 10 类高斯 blob 数据，返回 (X, y)。"""
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 3.0, (D_OUT, D_IN))
    y = rng.integers(0, D_OUT, n)
    X = centers[y] + rng.normal(0, 1.0, (n, D_IN))
    return X, y


def init_params(seed=0):
    rng = np.random.default_rng(seed)
    return {
        "W1": rng.normal(0, 0.1, (D_IN, D_HIDDEN)),
        "b1": np.zeros(D_HIDDEN),
        "W2": rng.normal(0, 0.1, (D_HIDDEN, D_OUT)),
        "b2": np.zeros(D_OUT),
    }


def loss_and_grads(params, X, y):
    r"""手写前向 + 反向，返回 (平均交叉熵, 梯度字典)。

    这里不用 autograd：数据并行要核对的是「梯度怎么合并」，
    梯度本身越透明越好。
    """
    z1 = X @ params["W1"] + params["b1"]
    h = np.maximum(z1, 0.0)
    logits = h @ params["W2"] + params["b2"]

    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    prob = exp / exp.sum(axis=1, keepdims=True)
    n = len(y)
    loss = float(-np.log(prob[np.arange(n), y] + 1e-12).mean())

    dlogits = prob.copy()
    dlogits[np.arange(n), y] -= 1.0
    dlogits /= n
    grads = {
        "W2": h.T @ dlogits,
        "b2": dlogits.sum(axis=0),
    }
    dh = dlogits @ params["W2"].T
    dz1 = dh * (z1 > 0)
    grads["W1"] = X.T @ dz1
    grads["b1"] = dz1.sum(axis=0)
    return loss, grads


def split_shards(X, y, k):
    """按样本切 k 片，返回 [(X_i, y_i), ...]。"""
    return list(zip(np.array_split(X, k), np.array_split(y, k)))


def allreduce_weighted(shard_grads, sizes):
    r"""把各分片梯度按样本数加权平均：$\bar g = \sum_i \frac{n_i}{n} g_i$。

    加权这一步不能省。$k$ 不能整除 $n$ 时各片大小不等，
    直接取算术平均等价于给大分片更小的权重，得到的不是整批梯度。
    """
    total = float(sum(sizes))
    out = {}
    for key in shard_grads[0]:
        out[key] = sum(g[key] * (n_i / total) for g, n_i in zip(shard_grads, sizes))
    return out


def grads_parallel(params, shards, workers):
    """每个分片交给一个线程算梯度，再 allreduce。"""
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(loss_and_grads, params, Xs, ys) for Xs, ys in shards]
        results = [f.result() for f in futures]
    grads = [g for _, g in results]
    sizes = [len(ys) for _, ys in shards]
    return allreduce_weighted(grads, sizes)


def check_equivalence(params, X, y, k=4, tol=1e-12):
    """分片平均的梯度必须等于整批梯度，否则并行训练就是错的。"""
    _, g_full = loss_and_grads(params, X, y)
    g_par = grads_parallel(params, split_shards(X, y, k), workers=k)
    diffs = {key: float(np.abs(g_full[key] - g_par[key]).max()) for key in g_full}
    worst = max(diffs.values())
    return worst, worst < tol, diffs


def bench_parallel(params, X, y, shard_counts=(1, 2, 4), repeat=3):
    """量串行与并行的墙钟时间，返回 [(k, 串行秒, 并行秒, 加速比), ...]。"""
    rows = []
    for k in shard_counts:
        shards = split_shards(X, y, k)

        def serial():
            for Xs, ys in shards:
                loss_and_grads(params, Xs, ys)
            return None

        t_serial = timeit(serial, repeat)
        t_par = timeit(lambda: grads_parallel(params, shards, workers=k), repeat)
        rows.append((k, t_serial, t_par, t_serial / t_par))
    return rows


def timeit(fn, repeat=3, warmup=1):
    """中位耗时（秒）。"""
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    return float(np.median(samples))


if __name__ == "__main__":
    params = init_params()
    X, y = make_data()

    worst, ok, diffs = check_equivalence(params, X, y, k=4)
    print(f"分片梯度 vs 整批梯度：最大绝对误差 = {worst:.2e}，通过 = {ok}")
    for key, d in diffs.items():
        print(f"  {key:3s} max|dg| = {d:.2e}")

    print("\n== 分片数 / 墙钟时间（4 核 CPU，numpy 多线程）==")
    for k, t_serial, t_par, speedup in bench_parallel(params, X, y):
        print(
            f"k={k}  串行 {t_serial * 1e3:6.2f} ms  并行 {t_par * 1e3:6.2f} ms  "
            f"加速比 {speedup:4.2f}x  效率 {speedup / k * 100:5.1f}%"
        )
    print("\n加速比远小于 k 的原因：numpy 只在部分算子上释放 GIL，")
    print("且 4 个分片的 allreduce 还要多读写一遍梯度 —— 对应 GPU 上的通信开销。")

# 第 12 章 运行记录

环境：Windows 11 / Python 3.12 / numpy 2.5.3 / 4 核 CPU / **无 GPU**。
计时工具：`time.perf_counter()`，预热 1 次，重复 3–7 次取中位数（第一版不是，见实验 1）。

## 实验 1：第一版计时全错（`code/01` 的 replace 之前）

第一版用 `time.time()` + 5 次平均，跑出来是这样：

```
n=   10000  loop=   1.30 ms  vec= 0.1997 ms  加速比=     6.5x
n=  100000  loop=  13.70 ms  vec= 0.2000 ms  加速比=    68.5x
n= 1000000  loop= 151.66 ms  vec= 1.8178 ms  加速比=    83.4x
```

一眼能看出问题：**$n=10^5$ 和 $n=10^6$ 的向量化耗时都是 0.20 ms**。
规模差 10 倍、耗时一样，只可能是测量出了问题。

查了一下 `time.get_clock_info("time").resolution` → `0.015625`（15.6 ms），
`perf_counter` 是 `1e-07`。也就是说 `a+b` 这种 0.04 ms 的操作，
用 `time.time()` 量出来基本是 0 或 15.6 ms 的整数倍，
平均 5 次之后变成 0.2 ms 这种「看起来合理」的假数字。

直接验证：

```python
a = np.random.rand(100000); b = np.random.rand(100000)
# time.time() 量 12 次，delta 全部是 0.0
# perf_counter 量 12 次，delta 是 0.040~0.048 ms
```

教训：**计时器的分辨率必须比被测事件小两个数量级以上**。
这一版在 `code/01` 里已经用 replace 改掉了。

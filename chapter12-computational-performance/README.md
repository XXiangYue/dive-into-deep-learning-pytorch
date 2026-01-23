# 第 12 章 计算性能

> 这一章回答的是「同一个更新式，为什么在 GPU 上能 batch ×10 而时间只 ×1.2」。
> 前提说清楚：**我这台机器只有 CPU，没有 GPU**。
> 所以 12.5–12.7 的 GPU 细节靠「CPU 等价实验 + 推演」来学，
> 每个实验都写清楚「这里换成 GPU 会变成什么」。

## 知识点清单

- [x] 12.1 编译器和解释器：命令式 vs 符号式、混合式
- [x] 12.2 异步计算：前端/后端、依赖图、同步点
- [x] 12.3 自动并行：op 内部并行、op 之间并行、数据并行
- [x] 12.4 硬件：算力 vs 带宽、算术强度、roofline 模型
- [x] 12.5 多 GPU 训练：数据并行、allreduce、梯度平均
- [x] 12.6 多 GPU 的简洁实现：`DataParallel` vs `DistributedDataParallel`
- [x] 12.7 参数服务器：同步/异步 SGD、staleness
- [x] 12.8 规模-耗时曲线的读法

## 产出物

| 文件 | 内容 |
|---|---|
| `code/01_scaling_benchmark.py` | 逐元素相加与矩阵乘的规模-耗时曲线，log-log 拟合幂指数 |
| `code/02_async_pipeline.py` | 前端调用开销、生产者/消费者流水线、GIL 实测 |
| `code/03_dataparallel_cpu.py` | CPU 版数据并行：分片梯度 + 加权 allreduce + 一致性校验 |
| `notes/ch12-notes.md` | 逐节笔记 |
| `notes/run-log.md` | 四组实验的原始数字（含第一版计时失败记录） |

## 没有 GPU 时怎么学这一章（我的做法）

1. **能量的一定在 CPU 上量**：调用开销、GIL、内存带宽、并行效率，这些在 GPU 上是同一套逻辑，
   只是量级放大（GPU 的 kernel 启动开销 ~5–10 µs，CPU 上约 1 µs）。
2. **不能量的就推演**：GPU 的 allreduce 用 `ncclAllReduce`，我在 CPU 上用加权平均代替，
   并且**校验了「分片平均 == 整批梯度」**（误差 $3.6\times10^{-16}$），
   这样 GPU 版的数学部分就不是猜的了。
3. **代码里写清楚哪段需要 GPU**：`code/03` 末尾的表格说明每一行在 GPU 上对应什么。

## 环境

Python 3.12 / numpy 2.x / 4 核 CPU。计时统一 `time.perf_counter()` + 预热 + 中位数
（第一版用了 `time.time()`，结果全是垃圾，见 `notes/run-log.md` 实验 1）。

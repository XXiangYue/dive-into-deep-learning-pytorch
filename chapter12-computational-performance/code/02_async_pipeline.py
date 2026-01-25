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

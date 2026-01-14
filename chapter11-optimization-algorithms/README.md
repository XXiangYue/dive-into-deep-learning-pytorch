# 第 11 章 优化算法

> 这一章的目标很具体：**不许再把 `optimizer.step()` 当黑盒**。
> 学完要能白板写出 SGD / Momentum / AdaGrad / RMSProp / Adam 五个更新式，
> 并且说清楚每个状态变量（$v$、$s$、$m$）到底在治什么病。

## 知识点清单（对应原书 11.1–11.11）

- [x] 11.1 优化与深度学习：优化目标与泛化目标的差别、局部极小、鞍点、病态曲率
- [x] 11.2 凸性：凸集、凸函数、Jensen 不等式、一阶/二阶判定、强凸
- [x] 11.3 梯度下降：一维与多维、学习率上界、牛顿法对比
- [x] 11.4 随机梯度下降：无偏性、方差、噪声的隐式正则
- [x] 11.5 小批量 SGD：批大小在换什么、线性缩放规则
- [x] 11.6 动量法：指数加权移动平均、泄漏平均、抵消 zigzag
- [x] 11.7 AdaGrad：按坐标累积平方梯度，学习率单调衰减的代价
- [x] 11.8 RMSProp：把累积换成指数加权，救回后期学习率
- [x] 11.9 Adadelta：连学习率都不用手设
- [x] 11.10 Adam：一阶矩 + 二阶矩 + 偏差修正
- [x] 11.11 小结：什么任务选什么优化器

## 产出物

| 文件 | 内容 |
|---|---|
| `code/01_optimizers_from_scratch.py` | 五个优化器的 PyTorch 从零实现，只依赖 `.grad`，并与 `torch.optim` 对齐校验 |
| `code/02_trajectory_contours.py` | numpy 重写五个更新式，在倾斜椭圆等高线上画轨迹对比图 |
| `code/03_compare_optimizers.py` | moons 数据上 `torch.optim` 的学习率扫描，看自适应方法的真实差距 |
| `notes/ch11-notes.md` | 逐节笔记（含推导、我的理解、踩过的坑） |
| `notes/run-log.md` | 三次实验的实测记录 |

## 实验设计上的取舍

1. **不用真实数据集**。这一章要观察的是「更新式在参数空间里怎么走」，
   一个二维二次函数比 Fashion-MNIST 清楚一百倍，而且 CPU 上 0.1 秒跑完。
2. **二次型要旋转**。$Q = R\,\mathrm{diag}(1, 12)\,R^\top$。
   如果 $Q$ 是对角阵，等高线是正椭圆，动量法「抵消 zigzag」的效果根本看不出来，
   这是我看第一版图时最直接的教训。
3. **每个优化器用自己的学习率**。自适应方法和 SGD 的 $\eta$ 量纲完全不同，
   强行共用同一个 $\eta$ 得到的对比毫无意义（详见 `notes/run-log.md` 里的返工记录）。

## 环境

- Python 3.12，PyTorch CPU 版，numpy / matplotlib / scikit-learn
- 全部固定种子：`torch.manual_seed(0)`、`make_moons(random_state=0)`
- 出图统一走 `matplotlib.use("Agg")`，结果存到 `code/out/` 下

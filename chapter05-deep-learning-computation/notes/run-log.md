# 第 5 章 运行记录

环境同前：Windows 11 / Python 3.12.10 / torch 2.4.1+cpu / 无 GPU。

## 2025-12-04 20:10 自定义层

```bash
python code/01_custom_layers.py
```

```text
CenteredLayer: [-1.5, -0.5, 0.5, 1.5]
无参层的 parameters(): 0
全局均值: 2.5 按样本均值: 2.5

MyLinear 参数: [('weight', (5, 3)), ('bias', (3,))]
输出形状: (2, 3)

MySequential(
  (0): Linear(in_features=4, out_features=8, bias=True)
  (1): ReLU()
  (2): Linear(in_features=8, out_features=2, bias=True)
)
输出形状: (3, 2)
参数量: 58

MLPBlock()
子模块个数: 0 参数量: 58
输出形状: (3, 2)
```

两个值得记的点：

1. **`CenteredLayer` 的 `parameters()` 是 0 个**，但 `print` 里、`Sequential` 里都正常。
   无参层完全合法，不用因为「它没有参数」就把它写成函数。
2. **`MLPBlock` 的参数量 58 和 `MySequential` 那个 58 一样**（都是 4→8→2），
   但 `子模块个数: 0`。参数量一样，结构信息全丢了。
   `print(block)` 只输出 `MLPBlock()` 一行，我连它有几层都看不出来。
   这就是下面要返工的原因。

另外一个自己给自己挖的坑：主程序最后那行 `print("全局均值:", ..., "按样本均值:", ...)`
两个位置填的都是 `x.mean()`，等于把同一个数打了两个标签，数字看上去还很「对」
（都是 2.5），光看输出发现不了。修订版里补了批量数据的两行对照
（全局中心化 vs 按样本中心化），差别才显出来。

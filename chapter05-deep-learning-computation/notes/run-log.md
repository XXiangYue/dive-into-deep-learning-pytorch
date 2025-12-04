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

## 2025-12-04 09:30 参数管理：少了 4 个参数

```bash
python code/02_param_management.py
```

```text
=== NestMLP 的参数 ===
  0.weight         (8, 4)       requires_grad=True numel=32
  0.bias           (8,)         requires_grad=True numel=8
  2.weight         (2, 8)       requires_grad=True numel=16
  2.bias           (2,)         requires_grad=True numel=2
  参数张量个数: 4, 元素总数: 58
  手算应有 62，实际 58，差 4

初始 std: 0.2887
init_normal 之后 std: 0.0099 （期望 0.01）

shared 有没有变化: False （变化量 0.0）
```

差的那 4 个就是 `self.shared = [nn.Parameter(...)]` 里那个 2×2 矩阵。
`named_parameters()` 里彻底没有它。**注意它没报错**：
`shared` 参与前向计算，梯度也算得出来，但 `optim.SGD(net.parameters())` 里没有它，
所以一步更新之后数值一点没变（变化量 0.0）。

如果我只看 loss 曲线，会以为是学习率的问题——loss 确实在降，只是降得比预期慢。
这种「静默失效」比抛异常危险得多。

参数个数的核对表：

| 来源 | 期望 | 实际 |
|---|---|---|
| `net.net`（两层 Linear） | 40 + 18 = 58 | 58 |
| `shared`（2×2） | 4 | 0 |
| 合计 | 62 | 58 |

初始 std 0.2887 = $0.5/\sqrt{3}$，正是 `nn.Linear(4, 8)` 默认 $U(-0.5, 0.5)$ 的标准差，
和笔记里算的一致。`init_normal` 之后 0.0099，符合 std=0.01。

## 2025-12-04 10:05 参数共享

```text
共享网络的参数量: 130 （期望 40 + 72 + 18 = 130）
第 2 层和第 4 层是同一个对象: True
```

`parameters()` 默认去重，所以 8→8 那层只贡献 72 个参数一次。
如果不去重（`remove_duplicate=False`）会数到 202，这是检查共享是否生效的一个小技巧。

## 2025-12-04 11:20 state_dict 往返

```bash
python code/03_state_dict_io.py
```

```text
两个不同初始化的网络输出是否相同: False
A 的第一个输出: [0.0859, -0.303]

state_dict 的键: ['0.weight', '0.bias', '2.weight', '2.bias']
存档大小: 1760 字节
载入前 C 和 A 的输出是否相同: False
载入后 C 和 A 的输出是否相同: True
最大逐元素误差: 0.0

结构不匹配时报错: Error(s) in loading state_dict for Sequential:
```

1760 字节 = 58 个 float32（232 字节）+ 4 个键名 + pickle 头 + 一些对齐开销。
这么小的模型存档开销反而占大头，真实模型（几十 MB）就无所谓了。

`最大逐元素误差 0.0` 说明是原样拷贝，没有经过任何计算。
结构不匹配时报的是 `Error(s) in loading state_dict for Sequential:` 开头的一段，
下面才是具体的 missing/unexpected keys 列表。**这个报错信息的第一行没营养，
要看第二行之后**，这是我踩过一次才知道的。

## 2025-12-04 14:00 设备

```bash
python code/04_device.py
```

```text
            device: cpu
    cuda_available: False
每步损失: [0.7412, 0.7301, 0.7193, 0.7087, 0.6983]
参数所在设备: {'cpu'}
输入的设备: cpu 模型和数据同设备: True
dtype 不匹配: mat1 and mat2 must have the same dtype, but got Half and Float
state_dict 已全部转回 cpu: {'cpu'}
```

损失每步降 0.010 左右，5 步从 0.7412 到 0.6983，是正常的小步下降（lr=0.1、64 个样本）。
`dtype 不匹配` 那行是故意触发的：把输入转成 float16 而权重还是 float32。
在有 GPU 的机器上这行会换成 `Expected all tensors to be on the same device`，
两种情况都属于「张量属性没对齐」，排查思路一样：先打印 shape / dtype / device 三件套。

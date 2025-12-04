# 第 5 章 习题与解答

## 习题 5.1 为什么 `self.w = [nn.Parameter(...)]` 不会被注册

`nn.Module` 重写了 `__setattr__`，赋值时会检查值的类型：

```python
# 简化后的逻辑（torch/nn/modules/module.py）
def __setattr__(self, name, value):
    if isinstance(value, Parameter):
        self.register_parameter(name, value)          # 进 _parameters
    elif isinstance(value, Module):
        self.register_module(name, value)             # 进 _modules
    elif isinstance(value, (ParameterList, ModuleList, ModuleDict, ParameterDict)):
        ...                                            # 逐个注册
    else:
        object.__setattr__(self, name, value)          # 普通属性，不注册
```

`list` 走的是最后一个分支，所以 `self.w` 只是一个普通 Python 属性，
`_parameters` 里没有它。要让列表里的参数被注册，用 `nn.ParameterList`；
它内部对每个元素调了 `register_parameter`。

**验证方法：**

```python
class T(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = [nn.Parameter(torch.randn(2))]
        self.b = nn.ParameterList([nn.Parameter(torch.randn(2))])
t = T()
print(len(list(t.parameters())))          # 1，只有 b
print(list(t.named_parameters()))         # [('b.0', ...)]
```

## 习题 5.2 自定义 `MySequential`，并说明 `add_module` 与 list 的区别

见 `code/01_custom_layers.py`。核心是两行：

```python
self.add_module(str(idx), module)      # 写入 _modules，参数可被递归找到
for module in self._modules.values():  # 按注册顺序前向
    X = module(X)
```

区别：

| 写法 | `parameters()` | `print(net)` | 报错时机 |
|---|---|---|---|
| `self.layers = list(args)` | 空 | 看不到子层 | 建优化器时 `empty parameter list` |
| `self.add_module(...)` | 完整 | 完整树 | 无 |

**我为什么觉得这个对比重要：** 前者报错在建优化器那一刻，
如果代码里用 `optim.SGD(net.parameters(), ...)`，会立刻抛
`ValueError: optimizer got an empty parameter list`，属于「早失败」，
比 5.2 节那个静默不更新好排查得多。所以我现在更怕的是「参数少了一个但优化器非空」。

## 习题 5.3 延后初始化是怎么做到的

`nn.LazyLinear` 把权重建成 `UninitializedParameter`（`shape` 是 `None`），
并在模块上挂一个 `_initialize_parameters` 钩子（`_load_hook`）。
第一次 `forward` 时，`Module.__call__` 触发 `_call_impl` 里的钩子，
用输入的 `in_features` 推断形状，调用 `materialize()` 把
`UninitializedParameter` 变成真正的 `Parameter`，再执行 `reset_parameters()`。

```python
net = nn.Sequential(nn.LazyLinear(8), nn.ReLU(), nn.Linear(8, 2))
print(net[0].weight)          # <UninitializedParameter>
net(torch.rand(4, 4))
print(net[0].weight.shape)    # torch.Size([8, 4])
```

**坑：** 在第一次前向之前访问 `net[0].weight.data` 会报
`Uninitialized parameter is not allowed`；`state_dict()` 里也会带一个
`_load_hook` 相关的东西，跨版本加载有时会不兼容。所以我基本不用。

## 习题 5.4 存 `state_dict` 和存整个模型的区别

| | `torch.save(net)` | `torch.save(net.state_dict())` |
|---|---|---|
| 存了什么 | 结构 + 数值 + 类引用 | 只有数值（键是参数名） |
| 换代码结构 | 加载失败 | 只要键对得上就能加载 |
| 安全 | pickle 可执行任意代码 | 配 `weights_only=True` 基本安全 |
| 体积 | 略大 | 略小 |
| 跨语言/跨版本 | 差 | 好 |

结论：**存档一律存 `state_dict`**，结构由代码定义。我的 checkpoint 里还会额外存
`epoch` 和 `optimizer.state_dict()`，用于断点续训。

## 习题 5.5 参数共享的两种写法

**写法一：同一个模块用两次**（见 `code/02`）

```python
shared = nn.Linear(8, 8)
net = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), shared, nn.ReLU(), shared, nn.Linear(8, 2))
print(net[2] is net[4])          # True
```

**写法二：手动赋值同一个 Parameter**

```python
a, b = nn.Linear(4, 8), nn.Linear(4, 8)
b.weight = a.weight              # 现在 b.weight 和 a.weight 是同一个对象
print(b.weight is a.weight)      # True
```

写法二要注意形状必须一致，否则前向才报错。
参数量检查：`sum(p.numel() for p in net.parameters())` 会去重，
`remove_duplicate=False` 则不去重，两者相减就是共享省下的参数量。

## 习题 5.6（半途）设备无关代码还有哪些坑

已经踩到的：模型和数据不同设备、`torch.load` 的 `map_location`、
建优化器和搬模型的顺序。

还没做完的：`DataLoader` 的 `pin_memory` 和多进程 worker 在 GPU 场景下的行为。
我没有 GPU，只能读文档，说不清 `num_workers > 0` 时数据在哪个进程被搬到显存，
以及 `pin_memory=True` 到底省了哪一步的拷贝。这条等我租一次卡再补，
或者读完第 12 章「计算性能」再回来。

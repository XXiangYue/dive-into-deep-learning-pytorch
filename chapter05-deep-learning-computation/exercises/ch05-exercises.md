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

# 第 9 章 习题

## 练习 9.1.1

**问**：GRU 的重置门如果恒为 1，会退化成什么？

**答**：$\mathbf{R}_t=1$ 时，候选状态变成
$\tilde{\mathbf{H}}_t=\tanh(\mathbf{X}_t\mathbf{W}_{xn}+\mathbf{H}_{t-1}\mathbf{W}_{hn}+\mathbf{b}_n)$，
也就是普通 RNN 的隐状态更新（只是多了一组独立的权重）。

再看更新门那一行，$\mathbf{H}_t=\mathbf{Z}\odot\mathbf{H}_{t-1}+(1-\mathbf{Z})\odot\tilde{\mathbf{H}}_t$
是 $\mathbf{H}_{t-1}$ 和 $\tilde{\mathbf{H}}_t$ 的凸组合 —— 所以「重置门恒 1」的 GRU
= 「带一个凸组合旁路的 RNN」，这已经比原版 RNN 强不少了。

## 练习 9.1.2

**问**：GRU 和 LSTM 的参数量差多少？

**答**：GRU 三组、LSTM 四组，所以差 $h(i+h)+h$：

| $i=h$ | RNN | GRU | LSTM | GRU/LSTM |
|---|---|---|---|---|
| 32 | 2080 | 6240 | 8320 | 0.75 |
| 64 | 8256 | 24768 | 33024 | 0.75 |
| 256 | 131328 | 393984 | 525312 | 0.75 |

正好 75% —— 因为三个单元的结构都是 $n\cdot[h(i+h)+h]$，比值只由组数决定。
**我原来以为「GRU 参数少 25%」是个约数，其实是精确的。**

## 练习 9.2.1

**问**：LSTM 的 cell state 为什么不会被梯度消失影响？

**答**：因为 $\mathbf{C}_t=\mathbf{F}_t\odot\mathbf{C}_{t-1}+\mathbf{I}_t\odot\tilde{\mathbf{C}}_t$
是**加法**，且 $\mathbf{C}$ 不经过 $\tanh$（只有输出 $\mathbf{H}$ 才过 $\tanh$）。于是

$$\frac{\partial \mathbf{C}_t}{\partial \mathbf{C}_{t-1}}=\operatorname{diag}(\mathbf{F}_t)$$

跨 $k$ 步就是 $\prod_{i}\operatorname{diag}(\mathbf{F}_{t-i})$，只乘对角矩阵，不乘 $\mathbf{W}_{hh}$。
只要 $\mathbf{F}\approx1$，梯度就基本无损。

**对比 ResNet**：$y=x+F(x)$ 的雅可比是 $\mathbf{I}+\partial F$，
LSTM 的是 $\operatorname{diag}(\mathbf{F})$ —— 两者都是「加一个接近单位矩阵的项」，
只不过 ResNet 是显式的 $\mathbf{I}$，LSTM 是学出来的 $\mathbf{F}$。

## 练习 9.2.2

**问**：去掉输出门会怎样？

**答**：$\mathbf{H}_t=\tanh(\mathbf{C}_t)$，即内部状态全部暴露。
问题有两个：

1. 解码器和后续层会看到未经筛选的记忆，$\mathbf{C}_t$ 里可能存着「暂时用不上但以后要用」的信息，
   全部暴露会干扰当前输出；
2. $\mathbf{C}_t$ 的取值范围不受控（可以累积得很大），$\tanh$ 会饱和，
   梯度又被压扁了。

所以输出门实际上是在「记忆」和「输出」之间做解耦。

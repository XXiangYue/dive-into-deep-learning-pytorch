# 第 10 章 注意力机制

## 这一章要解决什么

第 9 章末尾已经暴露出两个问题：

1. **定长 context 的瓶颈**：seq2seq 把整条输入压成一个向量，输入一长就装不下；
2. **context 里没有位置信息**：定长状态记不住「谁先谁后」。

注意力用一句话解决第一个问题：**不要压，让解码器每一步自己去编码器的输出里挑**。
位置编码解决第二个问题。两者合起来就是 Transformer。

## 知识点清单

- 10.1 注意力提示：query / key / value，Nadaraya-Watson 核回归
- 10.2 注意力分数：加性打分、缩放点积打分、屏蔽 softmax
- 10.3 Bahdanau 注意力：把注意力塞进 seq2seq
- 10.4 多头注意力：在多个子空间里并行做加权平均
- 10.5 自注意力与位置编码
- 10.6 Transformer 块：多头 + FFN + 残差 + LayerNorm

## 产出物

| 文件 | 内容 |
|---|---|
| `code/01_attention_scratch.py` | 核回归、加性注意力、缩放点积注意力、mask |
| `code/02_multihead.py` | 手写多头注意力，与 `nn.MultiheadAttention` 对数，扫 head 数 |
| `code/03_transformer.py` | 位置编码 + Transformer 块 + 位置敏感任务上的对照 |
| `notes/ch10-notes.md` | 逐节笔记与公式 |
| `notes/run-log.md` | 运行记录（含两次返工） |
| `exercises/ch10-exercises.md` | 习题与解答 |

## 我的一句话理解

**注意力 = 软寻址**：query 是「我要找什么」，key 是「我这儿有什么」，value 是「找到了给你什么」。
softmax 让它连续可导，所以能端到端训练。这个类比贯穿整章，写笔记时会反复回来验证。

"""第 9 章 9.5/9.6：编码器-解码器做序列反转（seq2seq 的最小可跑版）。

任务：输入 5 个符号，输出它的倒序。这个任务是 seq2seq 的经典试金石 ——
输出和输入长度相同、但顺序相反，模型必须真的「记住整条输入」而不是逐位抄。
语料自己造，不需要下载平行语料。
"""

import torch
from torch import nn

PAD, BOS = 0, 1          # 0 号是 padding，1 号是句子开头
NUM_SYMBOLS = 4
VOCAB_SIZE = 2 + NUM_SYMBOLS


class Encoder(nn.Module):
    """把输入序列压成一个隐状态（seq2seq 的定长 context）。"""

    def __init__(self, vocab_size, embed_size, num_hiddens):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_size)
        self.rnn = nn.GRU(embed_size, num_hiddens)

    def forward(self, X):
        """X:(N,T) 下标；返回最后一步的隐状态 (1,N,H)。"""
        X = self.embed(X)                       # (N,T,E)
        # nn.GRU 默认吃 (T,N,E)，这里必须转置，不然会静默地按错误维度跑
        _, state = self.rnn(X.permute(1, 0, 2))
        return state

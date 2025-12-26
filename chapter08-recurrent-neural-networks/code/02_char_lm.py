"""第 8 章 8.2/8.3/8.5：字符级语言模型，语料自己造，不依赖任何下载。

语料是 5 句自己写的英文，重复 20 遍（约 4800 字符），
字符级词表 29 个符号（<unk> + 26 个字母 + 空格 + 句点）——
数据量小到一眼能看完，但足够看清训练是否在发生。
"""

import torch
from torch import nn

CORPUS = (
    "the quick brown fox jumps over the lazy dog. "
    "a quick brown dog jumps over the lazy fox. "
    "the lazy dog sleeps while the quick fox runs. "
    "the fox and the dog are both quick and both lazy. "
    "time flies like an arrow but fruit flies like a banana. "
) * 20


class Vocab:
    """字符级词表：字符 <-> 下标，未登录字符落到 <unk>（下标 0）。"""

    def __init__(self, tokens, unk="<unk>"):
        self.itos = [unk] + sorted(set(tokens))
        self.stoi = {ch: i for i, ch in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def encode(self, text):
        return [self.stoi.get(ch, 0) for ch in text]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids)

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


def seq_data_iter_random(corpus, batch_size, num_steps):
    """随机采样：batch 内连续，batch 之间在时间上无关，隐状态要重置。

    corpus 是编码后的整数列表；从中随机起点切出 num_steps 长的子序列。
    """
    corpus = corpus[torch.randint(0, num_steps, (1,)).item():]
    num_subseqs = (len(corpus) - 1) // num_steps
    starts = (torch.randperm(num_subseqs) * num_steps).tolist()
    for i in range(0, num_subseqs - batch_size + 1, batch_size):
        idx = starts[i:i + batch_size]
        X = torch.tensor([corpus[j:j + num_steps] for j in idx])
        Y = torch.tensor([corpus[j + 1:j + num_steps + 1] for j in idx])
        yield X, Y


def seq_data_iter_sequential(corpus, batch_size, num_steps):
    """顺序分区：batch 之间在时间上连续，隐状态可以接着用。

    先把语料平分成 batch_size 段，每段内再按 num_steps 切。
    """
    num_tokens = ((len(corpus) - 1) // batch_size) * batch_size
    Xs = torch.tensor(corpus[0:num_tokens]).reshape(batch_size, -1)
    Ys = torch.tensor(corpus[1:num_tokens + 1]).reshape(batch_size, -1)
    num_batches = Xs.shape[1] // num_steps
    for i in range(0, num_batches * num_steps, num_steps):
        yield Xs[:, i:i + num_steps], Ys[:, i:i + num_steps]


class RNNModelScratch(nn.Module):
    """字符级语言模型：one-hot -> RNN -> 全连接输出 V 维 logits。

    step() 处理单个时间步（推理用），forward() 把整个序列展开（训练用）。
    """

    def __init__(self, vocab_size, num_hiddens, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.W_hx = nn.Parameter(torch.randn((vocab_size, num_hiddens), generator=g) * 0.01)
        self.W_hh = nn.Parameter(torch.randn((num_hiddens, num_hiddens), generator=g) * 0.01)
        self.b_h = nn.Parameter(torch.zeros(num_hiddens))
        self.W_qh = nn.Parameter(torch.randn((num_hiddens, vocab_size), generator=g) * 0.01)
        self.b_q = nn.Parameter(torch.zeros(vocab_size))

    def step(self, inputs, state=None):
        """inputs: (N,) 的下标；返回 (N, V) logits 与新的隐状态。"""
        X = torch.nn.functional.one_hot(inputs, self.W_hx.shape[0]).float()
        if state is None:
            state = torch.zeros((inputs.shape[0], self.W_hh.shape[0]))
        h = torch.tanh(X @ self.W_hx + state @ self.W_hh + self.b_h)
        return h @ self.W_qh + self.b_q, h

    def forward_with_state(self, inputs, state=None):
        """inputs: (T, N) 下标；返回 (T*N, V) 的 logits 和最后一步隐状态。

        state 传进来就续传（顺序分区跨 batch 时用），传 None 就从零开始。
        """
        T, N = inputs.shape
        outputs = []
        for t in range(T):
            y, state = self.step(inputs[t], state)
            outputs.append(y)
        return torch.stack(outputs).reshape(T * N, -1), state

    def forward(self, inputs):
        """只要 logits 的简便入口。"""
        return self.forward_with_state(inputs)[0]


def predict(prefix, num_preds, net, vocab):
    """喂入前缀拿到隐状态，然后逐字符贪心生成。"""
    state, y = None, None
    for ch in prefix:
        y, state = net.step(torch.tensor([vocab.stoi.get(ch, 0)]), state)
    out = prefix
    for _ in range(num_preds):
        idx = int(y.argmax(dim=1))
        out += vocab.itos[idx]
        y, state = net.step(torch.tensor([idx]), state)
    return out


def train_epoch(net, loader, loss_fn, trainer, vocab, clip=5.0, carry_state=False):
    """跑一个 epoch，返回按 token 平均的困惑度。

    carry_state=True 时把上一个 batch 的隐状态传给下一个（顺序分区专用），
    注意这里必须 detach，否则计算图会跨 batch 累积。
    """
    state, total_loss, total_tokens = None, 0.0, 0
    for X, Y in loader:
        trainer.zero_grad()
        if carry_state and state is not None:
            state = state.detach()
        # 模型 forward 内部自己管状态，这里只演示"跨 batch 续传"的写法
        out, state = net.forward_with_state(X.T, state if carry_state else None)
        loss = loss_fn(out, Y.T.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), clip)
        trainer.step()
        total_loss += loss.item() * Y.numel()
        total_tokens += Y.numel()
    return torch.exp(torch.tensor(total_loss / total_tokens)).item()


if __name__ == "__main__":
    torch.manual_seed(0)
    vocab = Vocab(CORPUS)
    data = vocab.encode(CORPUS)
    print(f"语料 {len(CORPUS)} 字符，词表 {len(vocab)}，token 序列 {len(data)}")

    net = RNNModelScratch(len(vocab), num_hiddens=64)
    print("参数量:", sum(p.numel() for p in net.parameters()))
    print("前缀采样（训练前，应该是乱码）:", predict("the quick", 40, net, vocab))

    loss_fn = nn.CrossEntropyLoss()
    trainer = torch.optim.SGD(net.parameters(), lr=0.6)
    for epoch in range(1, 21):
        # 生成器用完就没，每个 epoch 必须重建，否则第二个 epoch 一个 batch 都没有
        loader = seq_data_iter_sequential(data, batch_size=8, num_steps=32)
        ppl = train_epoch(net, loader, loss_fn, trainer, vocab, carry_state=True)
        if epoch in (1, 2, 4, 8, 12, 16, 20):
            print(f"epoch {epoch:2d}: PPL {ppl:.2f}")
            print("  生成:", predict("the quick", 40, net, vocab))

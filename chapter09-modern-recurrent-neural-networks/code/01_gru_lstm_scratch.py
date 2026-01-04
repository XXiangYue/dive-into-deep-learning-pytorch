"""第 9 章 9.1/9.2：手写 GRU 与 LSTM 的门控，再把权重搬进 nn.GRU / nn.LSTM 对数值。

为什么要对数：门控公式里只要有一个系数乘反，形状检查完全发现不了，
但输出会立刻差 0.1 量级。这是检验「我理解的公式 == PyTorch 的实现」的唯一硬标准。

返工记录：第一版把更新门写成 H = Z*N + (1-Z)*H_prev，和 nn.GRU 差 1.7e-01。
正确的是 H = Z*H_prev + (1-Z)*N，即「更新门乘在旧状态上」。
"""

import torch
from torch import nn


def gru_cell(X, H, W_xz, W_hz, b_z, W_xr, W_hr, b_r, W_xn, W_hn, b_n):
    """GRU 单步。X:(N,I)，H:(N,H)。

    更新门 Z 决定保留多少旧状态，重置门 R 决定候选状态能看到多少旧状态。
    """
    Z = torch.sigmoid(X @ W_xz + H @ W_hz + b_z)
    R = torch.sigmoid(X @ W_xr + H @ W_hr + b_r)
    N = torch.tanh(X @ W_xn + (R * H) @ W_hn + b_n)
    # 更新门乘在旧状态上：Z 越大越"保留"，等于一步恒等映射
    H_new = Z * H + (1 - Z) * N
    return H_new


def gru_forward(X_seq, H0, params):
    """沿时间展开，X_seq:(T,N,I)，返回 (T,N,H)。"""
    H, outs = H0, []
    for t in range(X_seq.shape[0]):
        H = gru_cell(X_seq[t], H, *params)
        outs.append(H)
    return torch.stack(outs)


def lstm_cell(X, state, params):
    """LSTM 单步。state=(H,C)，门顺序用 PyTorch 的 i, f, g, o。"""
    H, C = state
    (W_xi, W_hi, b_i, W_xf, W_hf, b_f,
     W_xg, W_hg, b_g, W_xo, W_ho, b_o) = params
    I = torch.sigmoid(X @ W_xi + H @ W_hi + b_i)      # 输入门：写多少
    F = torch.sigmoid(X @ W_xf + H @ W_hf + b_f)      # 遗忘门：留多少
    G = torch.tanh(X @ W_xg + H @ W_hg + b_g)         # 候选记忆
    O = torch.sigmoid(X @ W_xo + H @ W_ho + b_o)      # 输出门：暴露多少
    C_new = F * C + I * G        # 加法通路，C 不被 tanh 压扁
    H_new = O * torch.tanh(C_new)
    return H_new, C_new


def lstm_forward(X_seq, state0, params):
    """沿时间展开 LSTM，返回 (T,N,H) 与最后一步的 (H,C)。"""
    state, outs = state0, []
    for t in range(X_seq.shape[0]):
        state = lstm_cell(X_seq[t], state, params)
        outs.append(state[0])
    return torch.stack(outs), state


def _rand(shape, g, scale=0.3):
    return torch.randn(shape, generator=g) * scale


def init_gru(vocab_size, num_hiddens, seed=0):
    """三组门参数，顺序 (z, r, n)，每组 (W_x, W_h, b)。"""
    g = torch.Generator().manual_seed(seed)
    v, h, out = vocab_size, num_hiddens, []
    for _ in range(3):
        out += [_rand((v, h), g), _rand((h, h), g), torch.zeros(h)]
    return tuple(out)


def init_lstm(vocab_size, num_hiddens, seed=0):
    """四组门参数，顺序 (i, f, g, o)。"""
    g = torch.Generator().manual_seed(seed)
    v, h, out = vocab_size, num_hiddens, []
    for _ in range(4):
        out += [_rand((v, h), g), _rand((h, h), g), torch.zeros(h)]
    return tuple(out)


def load_into_nn_gru(gru, params):
    """按 nn.GRU 的门顺序 (r, z, n) 搬权重。

    nn.GRU 有 bias_ih 和 bias_hh 两个偏置，我只用一个，另一个必须置零。
    """
    W_xz, W_hz, b_z, W_xr, W_hr, b_r, W_xn, W_hn, b_n = params
    with torch.no_grad():
        gru.weight_ih_l0.copy_(torch.cat([W_xr.T, W_xz.T, W_xn.T], dim=0))
        gru.weight_hh_l0.copy_(torch.cat([W_hr.T, W_hz.T, W_hn.T], dim=0))
        gru.bias_ih_l0.copy_(torch.cat([b_r, b_z, b_n]))
        gru.bias_hh_l0.zero_()
    return gru


def load_into_nn_lstm(lstm, params):
    """按 nn.LSTM 的门顺序 (i, f, g, o) 搬权重。"""
    (W_xi, W_hi, b_i, W_xf, W_hf, b_f,
     W_xg, W_hg, b_g, W_xo, W_ho, b_o) = params
    with torch.no_grad():
        lstm.weight_ih_l0.copy_(torch.cat([W_xi.T, W_xf.T, W_xg.T, W_xo.T], dim=0))
        lstm.weight_hh_l0.copy_(torch.cat([W_hi.T, W_hf.T, W_hg.T, W_ho.T], dim=0))
        lstm.bias_ih_l0.copy_(torch.cat([b_i, b_f, b_g, b_o]))
        lstm.bias_hh_l0.zero_()
    return lstm


def long_range_grad_norm(kind, T=60, H=16, V=8, N=8, seed=0):
    """长序列上只看最后一个时间步的损失，测输入层权重的梯度范数。

    这里直接用 nn.RNN / nn.LSTM 做对照 —— 我要看的是「门控」这件事本身的差别，
    不是再手写一遍反向。
    """
    torch.manual_seed(seed)
    net = nn.RNN(V, H) if kind == "rnn" else nn.LSTM(V, H)
    X = torch.eye(V)[torch.randint(0, V, (T, N))]
    out, _ = net(X)
    out[-1].sum().backward()
    return net.weight_ih_l0.grad.norm().item()


if __name__ == "__main__":
    torch.manual_seed(0)
    V, H, N, T = 8, 6, 3, 7
    X = torch.eye(V)[torch.randint(0, V, (T, N))]
    H0 = torch.zeros((N, H))

    gru_params = init_gru(V, H)
    out_mine = gru_forward(X, H0, gru_params)
    out_nn, _ = load_into_nn_gru(nn.GRU(V, H), gru_params)(X)
    print("GRU 输出形状:", tuple(out_mine.shape), "与 nn.GRU 最大误差:",
          f"{(out_mine - out_nn).abs().max().item():.2e}")

    lstm_params = init_lstm(V, H)
    out_l, _ = lstm_forward(X, (H0, torch.zeros((N, H))), lstm_params)
    out_l_nn, _ = load_into_nn_lstm(nn.LSTM(V, H), lstm_params)(X)
    print("LSTM 输出形状:", tuple(out_l.shape), "与 nn.LSTM 最大误差:",
          f"{(out_l - out_l_nn).abs().max().item():.2e}")

    print("\n长序列 T=60 的第一层梯度范数:")
    for kind in ("rnn", "lstm"):
        print(f"  {kind:>4}: {long_range_grad_norm(kind):.3e}")

"""
面试八股 · 多头自注意力（Multi-Head Self-Attention）

公式: Attention(Q,K,V) = softmax(Q@K^T / sqrt(d_k)) @ V

面试追问:
  Q: 为什么要除以 sqrt(d_k)？
     => 防止 d_k 大时 softmax 进入极端区域导致梯度消失
  Q: 参数量？
     => 4 个 Linear，每个 H*H (bias=False)，共 4*H^2
  Q: split heads 后 shape 变化？
     => (B,S,H) -> (B,nh,S,hd)

易错点:
  1. transpose(1,2) 不是 transpose(-1,-2) — 别搞混维度
  2. view 前要 contiguous() — transpose 后内存不连续
  3. 缩放因子是 sqrt(head_dim) 不是 sqrt(hidden_size)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def scaled_dot_product_attention(Q, K, V, mask=None):
    """白板手撕用 — 纯函数 5 行"""
    scores = torch.matmul(Q, K.transpose(-2, -1)) / (Q.shape[-1] ** 0.5)
    if mask is not None:
        scores = scores.masked_fill(mask, float('-inf'))
    return torch.matmul(F.softmax(scores, dim=-1), V)


class MultiHeadAttention(nn.Module):
    """面试标准版 MHA ~20 行"""
    def __init__(self, H, nh):
        super().__init__()
        assert H % nh == 0
        self.nh = nh
        self.hd = H // nh
        self.Wq = nn.Linear(H, H, bias=False)
        self.Wk = nn.Linear(H, H, bias=False)
        self.Wv = nn.Linear(H, H, bias=False)
        self.Wo = nn.Linear(H, H, bias=False)

    def forward(self, x, mask=None):
        B, S, H = x.shape
        # split heads: (B,S,H) -> (B,nh,S,hd)
        Q = self.Wq(x).view(B, S, self.nh, self.hd).transpose(1, 2)
        K = self.Wk(x).view(B, S, self.nh, self.hd).transpose(1, 2)
        V = self.Wv(x).view(B, S, self.nh, self.hd).transpose(1, 2)

        out = scaled_dot_product_attention(Q, K, V, mask)

        out = out.transpose(1, 2).contiguous().view(B, S, H)
        return self.Wo(out)

    def cross_attention(self, x_q, x_kv):
        """Cross-Attention: Q 来自 x_q, K/V 来自 x_kv

        用于 Decoder Block 中: x_q=decoder_hidden, x_kv=encoder_output
        """
        B_q, S_q, H = x_q.shape
        B_kv, S_kv, _ = x_kv.shape

        Q = self.Wq(x_q).view(B_q, S_q, self.nh, self.hd).transpose(1, 2)
        K = self.Wk(x_kv).view(B_kv, S_kv, self.nh, self.hd).transpose(1, 2)
        V = self.Wv(x_kv).view(B_kv, S_kv, self.nh, self.hd).transpose(1, 2)

        out = scaled_dot_product_attention(Q, K, V, mask=None)  # Cross-Attn: no mask
        out = out.transpose(1, 2).contiguous().view(B_q, S_q, H)
        return self.Wo(out)


class GroupedQueryAttention(nn.Module):
    """GQA — LLaMA 2/3 使用 (nh_q 个 Q head 共享 nh_kv 个 K/V head)"""
    def __init__(self, H, nh_q, nh_kv):
        super().__init__()
        assert nh_q % nh_kv == 0
        self.nh_q, self.nh_kv = nh_q, nh_kv
        self.hd = H // nh_q
        self.Wq = nn.Linear(H, H, bias=False)
        self.Wk = nn.Linear(H, nh_kv * self.hd, bias=False)
        self.Wv = nn.Linear(H, nh_kv * self.hd, bias=False)
        self.Wo = nn.Linear(H, H, bias=False)

    def forward(self, x, mask=None):
        B, S, H = x.shape
        Q = self.Wq(x).view(B, S, self.nh_q, self.hd).transpose(1, 2)
        K = self.Wk(x).view(B, S, self.nh_kv, self.hd).transpose(1, 2)
        V = self.Wv(x).view(B, S, self.nh_kv, self.hd).transpose(1, 2)
        # K/V 扩展到和 Q 一样的 head 数
        r = self.nh_q // self.nh_kv
        K = K.repeat_interleave(r, dim=1)
        V = V.repeat_interleave(r, dim=1)

        out = scaled_dot_product_attention(Q, K, V, mask)
        out = out.transpose(1, 2).contiguous().view(B, S, H)
        return self.Wo(out)


class MultiQueryAttention(nn.Module):
    """MQA — LLaMA 1 / PaLM 使用

    所有 Q head 共享一组 K/V（即 nh_kv = 1）
    相比 MHA，K/V 参数量从 d² 降到 d²/nh，KV Cache 减少到 1/nh
    """
    def __init__(self, H, nh):
        super().__init__()
        assert H % nh == 0
        self.nh = nh
        self.hd = H // nh
        self.Wq = nn.Linear(H, H, bias=False)
        self.Wk = nn.Linear(H, self.hd, bias=False)  # 只有 1 个 head 的 K
        self.Wv = nn.Linear(H, self.hd, bias=False)  # 只有 1 个 head 的 V
        self.Wo = nn.Linear(H, H, bias=False)

    def forward(self, x, mask=None):
        B, S, H = x.shape
        Q = self.Wq(x).view(B, S, self.nh, self.hd).transpose(1, 2)  # (B,nh,S,hd)
        K = self.Wk(x).unsqueeze(1)                                    # (B,1,S,hd)
        V = self.Wv(x).unsqueeze(1)                                    # (B,1,S,hd)

        # K/V 广播到 Q 的 head 数
        K = K.expand(B, self.nh, S, self.hd)
        V = V.expand(B, self.nh, S, self.hd)

        out = scaled_dot_product_attention(Q, K, V, mask)
        out = out.transpose(1, 2).contiguous().view(B, S, H)
        return self.Wo(out)


if __name__ == "__main__":
    B, S, H, nh = 2, 4, 64, 8
    x = torch.randn(B, S, H)
    out = MultiHeadAttention(H, nh)(x)
    print(f"MHA out: {list(out.shape)}")
    out = GroupedQueryAttention(H, nh, nh // 4)(x)
    print(f"GQA out: {list(out.shape)}")
    out = MultiQueryAttention(H, nh)(x)
    print(f"MQA out: {list(out.shape)}")

    # 参数量对比
    mha_params = sum(p.numel() for p in MultiHeadAttention(H, nh).parameters())
    mqa_params = sum(p.numel() for p in MultiQueryAttention(H, nh).parameters())
    print(f"\nMHA params: {mha_params}")
    print(f"MQA params: {mqa_params}  (K/V 节省 {(1 - mqa_params/mha_params)*100:.0f}%)")

"""
面试八股 · Transformer Encoder / Decoder Block

Encoder: Self-Attn -> Add&Norm -> FFN -> Add&Norm
Decoder: Self-Attn -> Add&Norm -> Cross-Attn -> Add&Norm -> FFN -> Add&Norm

LayerNorm 的位置:
  Post-LN（原版）: Norm 在残差之后 -> 训练不稳定，需要 warmup
  Pre-LN（现在主流）: Norm 在子层之前 -> 训练稳定，GPT/LLaMA 都用

FFN 变体:
  ReLU FFN:  Linear -> ReLU -> Linear           -- BERT/GPT-2
  SwiGLU:    Linear -> SiLU x Linear -> Linear  -- LLaMA/PaLM（多一个 gate）
"""

# 支持直接运行 python transformer_block.py
import os, sys
if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import torch
import torch.nn as nn


class FFN(nn.Module):
    """两层 FFN -- 白板写这个就够了"""
    def __init__(self, H, H_ff=None):
        super().__init__()
        H_ff = H_ff or H * 4
        self.w1 = nn.Linear(H, H_ff)
        self.w2 = nn.Linear(H_ff, H)
        self.act = nn.GELU(approximate='tanh')

    def forward(self, x):
        return self.w2(self.act(self.w1(x)))


class SwiGLUFFN(nn.Module):
    """SwiGLU: SiLU(Wg @ x) * (Wu @ x) @ Wd -- LLaMA"""
    def __init__(self, H, H_ff=None):
        super().__init__()
        H_ff = H_ff or int(H * 8 / 3)
        self.gate = nn.Linear(H, H_ff, bias=False)
        self.up = nn.Linear(H, H_ff, bias=False)
        self.down = nn.Linear(H_ff, H, bias=False)

    def forward(self, x):
        return self.down(torch.silu(self.gate(x)) * self.up(x))


class EncoderBlock(nn.Module):
    """Pre-LN Encoder Block"""
    def __init__(self, H, nh, H_ff=None):
        super().__init__()
        from hands_on.core.attention import MultiHeadAttention
        self.attn = MultiHeadAttention(H, nh)
        self.ffn = FFN(H, H_ff)
        self.ln1 = nn.LayerNorm(H)
        self.ln2 = nn.LayerNorm(H)

    def forward(self, x, mask=None):
        x = x + self.attn(self.ln1(x), mask)
        x = x + self.ffn(self.ln2(x))
        return x


class DecoderBlock(nn.Module):
    """Pre-LN Decoder Block (含 Cross-Attention)

    Cross-Attention: Q 来自当前层, K/V 来自 Encoder 输出
    """
    def __init__(self, H, nh, H_ff=None):
        super().__init__()
        from hands_on.core.attention import MultiHeadAttention
        self.self_attn = MultiHeadAttention(H, nh)
        self.cross_attn = MultiHeadAttention(H, nh)
        self.ffn = FFN(H, H_ff)
        self.ln1 = nn.LayerNorm(H)
        self.ln2 = nn.LayerNorm(H)
        self.ln3 = nn.LayerNorm(H)

    def forward(self, x, enc_out=None, mask=None):
        x = x + self.self_attn(self.ln1(x), mask)
        if enc_out is not None:
            # Cross-Attn: Q=x, K/V=enc_out, no causal mask
            x = x + self.cross_attn.cross_attention(self.ln2(x), enc_out)
        x = x + self.ffn(self.ln3(x))
        return x


if __name__ == "__main__":
    B, S, H, nh = 2, 4, 64, 4
    x = torch.randn(B, S, H)
    out = EncoderBlock(H, nh)(x)
    print(f"Encoder out: {list(out.shape)}")
    out = DecoderBlock(H, nh)(x, x)
    print(f"Decoder out: {list(out.shape)}")

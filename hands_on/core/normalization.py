"""
面试八股 · 归一化

LayerNorm: y = gamma * (x - mu) / sqrt(var + eps) + beta     — BERT/GPT-2
RMSNorm:   y = weight * x / sqrt(mean(x^2) + eps)            — LLaMA

面试追问:
  Q: RMSNorm 为什么可以去掉均值？
     => 实验发现性能几乎无损，少一次 mean reduction 更快
  Q: 为什么 NLP 不用 BN？
     => 序列长度不固定，BN 跨样本归一化不合理
  Q: LayerNorm 中 unbiased=False 是什么意思？
     => 用 N 而不是 N-1 作为分母（符合 z-score 直觉）
"""

import torch
import torch.nn as nn


class LayerNorm(nn.Module):
    """LayerNorm ~8 行"""
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))
        self.beta = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        return self.gamma * (x - mean) / torch.sqrt(var + self.eps) + self.beta


class RMSNorm(nn.Module):
    """RMSNorm ~6 行 — LLaMA 系列"""
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return self.weight * x / rms


if __name__ == "__main__":
    x = torch.randn(2, 4, 32)
    out = LayerNorm(32)(x)
    print(f"LayerNorm: mean={out.mean().item():.4f}, var={out.var().item():.4f}")
    out = RMSNorm(32)(x)
    print(f"RMSNorm:   RMS={out.pow(2).mean().sqrt().item():.4f}")

"""
面试八股 · 位置编码

经典方法:
  Sinusoidal:  固定正余弦，每位置唯一编码            — Transformer 原版
  Learned:     可学习位置 Embedding                  — GPT-2/BERT
  RoPE:        旋转矩阵使 Q@K 编码相对位置           — LLaMA/Qwen/DeepSeek
  ALiBi:       线性偏置，零参数                      — Bloom/MPT
  YaRN:        RoPE 外推增强，NTK-aware 升级版       — LLaMA 长上下文
  NTK-Aware:   频率缩放实现外推                       — Code LLaMA

面试追问:
  Q: RoPE vs ALiBi 各自的优缺点？
     => RoPE: 强相对位置编码，但外推不如 ALiBi
     => ALiBi: 零参数，天然外推，但绝对位置感弱
  Q: RoPE 能外推到训练长度之外吗？
     => 可以（通过 YaRN/NTK-Aware scaling），但对数级衰减
  Q: YaRN 和 NTK-Aware 的区别？
     => NTK-Aware: 等比例缩放所有频率
     => YaRN: 高频低频分开处理（高频少变，低频多压），效果更好

易错点:
  - torch.view_as_complex 要求内存连续
  - ALiBi 偏置 slope 的计算与 num_heads 相关
  - RoPE 只应用于 Q/K，不应用于 V
"""

import math
import torch
import torch.nn as nn


# ============ Sinusoidal Position Encoding ============

def sinusoidal_pe(max_len, d_model):
    """Sinusoidal PE — 6 行手撕"""
    pe = torch.zeros(max_len, d_model)
    pos = torch.arange(max_len).float().unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe.unsqueeze(0)


# ============ RoPE ============

def precompute_freqs_cis(d, S, theta=10000.0):
    """RoPE 预计算 cos/sin 复数表"""
    freqs = 1.0 / (theta ** (torch.arange(0, d, 2).float() / d))
    angles = torch.outer(torch.arange(S).float(), freqs)
    return torch.polar(torch.ones_like(angles), angles)


def apply_rope(x, freqs_cis):
    """施加 RoPE: x(B,nh,S,d) -> 旋转后的 x"""
    xc = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    xr = torch.view_as_real(xc * freqs_cis[:x.size(2)]).flatten(3)
    return xr.type_as(x)


# ============ ALiBi (Attention with Linear Biases) ============

def get_alibi_slopes(num_heads: int):
    """ALiBi 的 head 级别偏置 slope — 几何级数

    论文: num_heads=8 时 slopes = 2^(-8/n)  for n=1..8
          即 [0.5, 0.25, 0.125, ...]
    """
    return torch.tensor([2 ** (-(i + 1) * 8 / num_heads) for i in range(num_heads)])


def apply_alibi(attention_scores: torch.Tensor, seq_len: int) -> torch.Tensor:
    """施加 ALiBi 线性偏置

    attention_scores: (B, nh, S, S)
    偏置矩阵: bias[j,k] = -slope * |j-k|  (惩罚远距离 token)

    特点: 不学参数，训练时短序列可泛化到推理时长序列
    """
    nh = attention_scores.shape[1]
    slopes = get_alibi_slopes(nh).to(attention_scores.device)

    # 构造距离矩阵
    positions = torch.arange(seq_len, device=attention_scores.device)
    distance = (positions.unsqueeze(1) - positions.unsqueeze(0)).abs()  # (S, S)

    # 每个 head 不同 slope: (nh, 1, 1) * (1, S, S)
    bias = -slopes.view(nh, 1, 1) * distance.unsqueeze(0)

    return attention_scores + bias


# ============ NTK-Aware Scaling (RoPE 外推) ============

def ntk_aware_freqs_cis(d, S, theta=10000.0, scale_factor=1.0):
    """NTK-Aware RoPE: 缩放 theta 来支持更长序列

    核心: theta' = theta * scale_factor^(d/(d-2))
          高频（短波长）基本不变，低频（长波长）显著压低
    """
    if scale_factor != 1.0:
        theta = theta * (scale_factor ** (d / (d - 2)))
    return precompute_freqs_cis(d, S, theta)


# ============ YaRN (Yet another RoPE extensioN) ============

def yarn_freqs_cis(d, S, theta=10000.0, scale_factor=1.0, beta_fast=32, beta_slow=1):
    """YaRN: NTK-aware 升级版，高频低频分开处理

    核心:
      - 高频 (波长短于 beta_fast): 完全不缩放
      - 低频 (波长长于 beta_slow * original_max_len): NTK 缩放
      - 中间区域: 线性插值

    Args:
        beta_fast: 高频保护阈值（波长小于此值的频率不变）
        beta_slow: 低频压制阈值乘数
    """
    if scale_factor == 1.0:
        return precompute_freqs_cis(d, S, theta)

    freqs = 1.0 / (theta ** (torch.arange(0, d, 2).float() / d))
    wavelengths = 2 * math.pi / freqs

    # 分段处理
    low_mask = wavelengths > beta_slow * S / scale_factor
    high_mask = wavelengths < beta_fast

    # 高频: 不变; 低频: NTK 缩放; 中间: 线性插值
    ntk_freqs = freqs / scale_factor
    ramp = (wavelengths - beta_fast) / (beta_slow * S / scale_factor - beta_fast)
    ramp = ramp.clamp(0, 1)
    adjusted_freqs = (1 - ramp) * freqs + ramp * ntk_freqs
    # 高频不调
    adjusted_freqs[high_mask] = freqs[high_mask]

    angles = torch.outer(torch.arange(S).float(), adjusted_freqs)
    return torch.polar(torch.ones_like(angles), angles)


if __name__ == "__main__":
    # 1. Sinusoidal PE
    pe = sinusoidal_pe(10, 64)
    print(f"Sinusoidal PE: {list(pe.shape)}")

    # 2. RoPE
    freqs = precompute_freqs_cis(32, 20)
    q = torch.randn(2, 4, 10, 32)
    q_rot = apply_rope(q, freqs)
    print(f"RoPE Q: {list(q_rot.shape)}")

    # 3. ALiBi — 对比 distance 矩阵
    scores = torch.zeros(1, 8, 10, 10)  # 8 heads, seq=10
    biased = apply_alibi(scores, 10)
    slopes = get_alibi_slopes(8)
    print(f"\nALiBi slopes (8 heads): {slopes.tolist()}")
    print(f"ALiBi bias[head=0, token=0]: {biased[0,0,0,:3].tolist()}  (距离越远 bias 越小)")

    # 4. NTK-Aware scaling 对比
    freqs_base = precompute_freqs_cis(32, 20)
    freqs_ntk = ntk_aware_freqs_cis(32, 20, scale_factor=2.0)
    print(f"\nNTK-Aware (scale=2.0): theta 变换 -> freqs[:,:3]={freqs_ntk[:3, :3].real.flatten().tolist()}")

    # 5. YaRN
    freqs_yarn = yarn_freqs_cis(32, 20, scale_factor=2.0)
    print(f"YaRN (scale=2.0): adjusted freqs ready, shape={freqs_yarn.shape}")

    # 6. 面试速查: PE 对比
    print("""
=== 位置编码对比 ===

方法           参数     外推能力     速度      使用者
Sinusoidal      0        差          快        Transformer原版
Learned        S*d      无          快        GPT-2/BERT
RoPE            0        中(YaRN)    中        LLaMA/Qwen/DeepSeek
ALiBi           0        强          快        Bloom/MPT
YaRN            0        强          中        LLaMA-长上下文
""")

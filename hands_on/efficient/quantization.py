"""
面试八股 · 模型量化 (Quantization)

核心: 将 FP16 权重压缩为 INT8/INT4，显存减半但精度几乎不降

方法对比:
  GPTQ:      逐列量化 + Hessian 补偿，需校准数据
  AWQ:       发现 1% salient weights 决定性能，用 per-channel scaling 保护
  SmoothQuant: 把激活 outlier 平滑到权重，W8A8 达到 FP16 精度
  GGUF:      llama.cpp 用，CPU 推理专用

量化公式 (对称):
  scale = max(|W|) / (2^(b-1)-1)
  W_q = round(W / scale),  W' = W_q * scale

面试追问:
  Q: 为什么量化不会显著损失精度？
     => 大模型权重"过参数化"，低秩+量化协同，4bit 仍可恢复关键模式
  Q: Per-channel vs Per-tensor 量化？
     => per-channel: 每行独立 scale，精度好；per-tensor: 整矩阵一个 scale，更快
  Q: AWQ 和 GPTQ 的区别？
     => GPTQ 逐列补偿误差；AWQ 通过观察 activation 发现"重要通道"并放大
  Q: SmoothQuant 有什么不同？
     => 针对激活值的 outlier 问题，把量化难度从激活迁移到权重

参考:
  - GPTQ (Frantar et al., 2023): https://arxiv.org/abs/2210.17323
  - AWQ (Lin et al., 2024): https://arxiv.org/abs/2306.00978
  - SmoothQuant (Xiao et al., 2023): https://arxiv.org/abs/2211.10438
  - Awesome-LLM-Interview notes/03_推理与优化/10_量化.md
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Tuple


# ============ 对称量化基础 ============

def symmetric_quantize(x: torch.Tensor, bits: int = 8) -> Tuple[torch.Tensor, torch.Tensor]:
    """对称量化: float → int  — 面试手撕版"""
    qmax = 2 ** (bits - 1) - 1  # 127 for int8
    scale = x.abs().max() / qmax
    x_q = torch.round(x / scale).clamp(-qmax, qmax).to(torch.int8)
    return x_q, scale


def symmetric_dequantize(x_q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """对称反量化: int → float"""
    return x_q.float() * scale


# ============ Per-channel 量化 ============

def per_channel_quantize(w: torch.Tensor, bits: int = 8) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-channel 量化: 每行/每列独立的 scale

    w: (out_features, in_features)，沿 in_features 维度量化每行
    """
    qmax = 2 ** (bits - 1) - 1
    scale = w.abs().max(dim=1, keepdim=True).values / qmax  # (out, 1)
    w_q = torch.round(w / scale).clamp(-qmax, qmax).to(torch.int8)
    return w_q, scale


def per_channel_dequantize(w_q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return w_q.float() * scale


# ============ AWQ 核心: salient channel 检测 ============

def awq_find_salient_channels(w: torch.Tensor, x: torch.Tensor, top_k: float = 0.01):
    """AWQ 关键观察: ~1% 的通道承载大部分激活值

    Args:
        w: (out_dim, in_dim) 权重
        x: (B, S, in_dim) 激活值（校准数据）
        top_k: 保留比例

    Returns: salient_mask (in_dim,) bool
    """
    # 计算每个输入通道对激活的"重要性"
    activation_norm = x.abs().mean(dim=(0,1))  # (in_dim,)
    n_salient = max(1, int(len(activation_norm) * top_k))
    threshold = activation_norm.topk(n_salient).values[-1]
    return activation_norm >= threshold


def awq_scale_weights(w: torch.Tensor, salient: torch.Tensor, alpha: float = 0.5):
    """AWQ scaling: 放大 salient channel 的权重，缩小对应的激活

    W[:, c] *= s_c,  X[:, c] /= s_c   (s_c 在推理前可吸收)
    这样量化时 salient channel 的权重相对误差更小
    """
    s = torch.ones(w.shape[1], device=w.device)
    # salient channel 放大
    s[salient] = s[salient] * (s[salient].float().mean() + alpha * s[salient].float().std() + 1.0)
    return s


# ============ 量化模拟器（前向时就模拟 int8 精度）============

class QuantizedLinear(nn.Module):
    """模拟量化 Linear — 前向时 quantize + dequantize，loss 可见精度损失"""

    def __init__(self, in_features: int, out_features: int, bits: int = 8, bias: bool = True):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.bits = bits
        self.scale = None

    def forward(self, x):
        if self.bits == 32:
            return self.linear(x)
        # 模拟: weight 量化/反量化
        w_q, scale = per_channel_quantize(self.linear.weight, self.bits)
        w_fake = per_channel_dequantize(w_q, scale)
        self.scale = scale  # 保存以备后查
        return F.linear(x, w_fake, self.linear.bias)


# ============ 量化显存节省估算 ============

def quantization_memory_savings(param_count: int, original_bits: int = 16):
    """参数量与显存节省估算"""
    fp16_bytes = param_count * 2
    print(f"=== 量化显存估算 (参数量: {param_count:,}) ===")
    print(f"{'精度':>6} {'显存(MB)':>10} {'节省':>10} {'质量':>8}")
    print("-" * 38)
    for bits, desc in [(16, "FP16"), (8, "INT8"), (4, "INT4"), (3, "INT3"), (2, "INT2")]:
        mem = param_count * bits / 8 / 1e6
        saving = (1 - bits / original_bits) * 100
        quality = {16: "无损", 8: "极小", 4: "小幅", 3: "中等", 2: "较大"}[bits]
        print(f"{desc:>6} {mem:>10.1f} {saving:>9.0f}% {quality:>8}")


# ============ 量化误差分析 ============

def quantization_error(w_original: torch.Tensor, bits: int = 8):
    """量化重建误差: MSE + PSNR"""
    w_q, scale = per_channel_quantize(w_original, bits)
    w_recon = per_channel_dequantize(w_q, scale)
    mse = F.mse_loss(w_recon, w_original).item()
    # PSNR: 峰值信噪比，越高越好
    max_val = w_original.abs().max().item()
    psnr = 20 * math.log10(max_val / math.sqrt(mse)) if mse > 0 else float('inf')
    return {"mse": mse, "psnr": psnr, "max_abs_err": (w_recon - w_original).abs().max().item()}


# ============ 精度对比测试 ============

def compare_quantization_precision():
    """对比不同 bit 下的精度损失"""
    print("=== 量化精度对比 ===")
    w = torch.randn(512, 1024) * 0.1

    for bits in [8, 6, 4, 2]:
        err = quantization_error(w, bits)
        print(f"INT{bits}: MSE={err['mse']:.2e}, PSNR={err['psnr']:.1f}dB, max_err={err['max_abs_err']:.4f}")

    # 模拟: 量化对输出 logits 的影响
    print("\n--- 量化对模型输出的影响 ---")
    x = torch.randn(2, 16, 512)
    w_orig = torch.randn(512, 256)
    out_fp16 = x @ w_orig

    for bits in [8, 4]:
        w_q, scale = symmetric_quantize(w_orig, bits)
        w_deq = symmetric_dequantize(w_q, scale)
        out_q = x @ w_deq
        cos_sim = F.cosine_similarity(out_fp16.flatten(), out_q.flatten(), dim=0).item()
        print(f"INT{bits}: cosine_sim={cos_sim:.6f}  (1.0 = 完全一致)")


if __name__ == "__main__":
    # 1. 量化/反量化验证
    x = torch.randn(100, 100) * 2
    x_q, scale = symmetric_quantize(x, bits=8)
    x_recon = symmetric_dequantize(x_q, scale)
    print(f"INT8 重建误差: {F.mse_loss(x_recon, x).item():.6f}")
    print(f"max abs error: {(x_recon - x).abs().max().item():.6f}")

    # 2. AWQ salient channel 检测
    w = torch.randn(128, 256)
    act = torch.randn(4, 8, 256)
    salient = awq_find_salient_channels(w, act, top_k=0.05)
    print(f"\nSalient channels: {salient.sum().item()}/{256} ({salient.float().mean().item():.1%})")

    # 3. 量化精度对比
    compare_quantization_precision()

    # 4. 显存节省估算
    quantization_memory_savings(param_count=7_000_000_000)  # 7B model

    # 5. 模拟量化 Linear
    print(f"\n--- 量化Linear 验证 ---")
    lin_q = QuantizedLinear(64, 128, bits=8)
    out = lin_q(torch.randn(2, 64))
    print(f"QuantizedLinear out: {out.shape}, scale range: [{lin_q.scale.min().item():.4f}, {lin_q.scale.max().item():.4f}]")

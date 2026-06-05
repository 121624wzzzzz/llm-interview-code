"""
面试八股 · 激活函数

Softmax:    exp(x_i) / sum(exp(x_j))                           — Attention 核心，最高频
GELU:       0.5x(1 + tanh(sqrt(2/pi)(x + 0.044715x^3)))       — GPT-2/BERT
SiLU:       x * sigmoid(x)   (也叫 Swish)                      — LLaMA gate
SwiGLU:     SiLU(xWg) * (xWu) @ Wd                            — LLaMA/Palm FFN
Log-Softmax: x_i - log(sum(exp(x_j)))                          — 数值稳定版，配合 NLL Loss
ReLU:       max(0, x)                                          — 基线，Transformer 原版（现在少用）
Leaky ReLU: max(0, x) + 0.01 * min(0, x)                       — 解决神经元死亡
Tanh:       (e^x - e^-x) / (e^x + e^-x)                        — RNN 时代主流（LLM 极少用）
ELU:        x if x > 0 else alpha * (exp(x)-1)                  — 负区间饱和，抗噪声（很少用）

面试追问:
  Q: GELU 和 ReLU 比好在哪里？
     => 在 0 附近可微（不是硬截断），负区间保留少量梯度（缓解神经元死亡）
  Q: GELU 精确公式和 tanh 近似差多少？
     => max error < 1e-4，tanh 版本更快
  Q: SiLU 和 GELU 形状上有什么区别？
     => SiLU 在负区间有下界（接近 -0.28 * |x|），GELU 负区间趋于 0
  Q: SwiGLU 和标准 FFN 参数量对比？
     => SwiGLU 三个 Linear vs 标准两个，同等参数量时 hidden 要缩到 ~8/3
  Q: Softmax 为什么减 max？
     => 防 exp 上溢出 (e^1000 → inf)，不影响结果（减常数等价于分子分母同除）

易错点:
  - GELU tanh 近似的系数 0.044715 别记错
  - SwiGLU 不是激活函数本身，是 FFN 结构（gate * up）
  - Softmax 的 dim 参数：分类一般用 dim=-1，别对 batch 维做 softmax
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============ 核心激活函数（热门 → 冷门） ============

def softmax(x, dim=-1):
    """Softmax — 数值稳定版（Attention 核心，面试必考）"""
    x_max = x.max(dim=dim, keepdim=True).values
    exp_x = torch.exp(x - x_max)
    return exp_x / exp_x.sum(dim=dim, keepdim=True)

def log_softmax(x, dim=-1):
    """Log-Softmax — 数值稳定版"""
    x_max = x.max(dim=dim, keepdim=True).values
    return x - x_max - torch.log(torch.exp(x - x_max).sum(dim=dim, keepdim=True))

def gelu_exact(x):
    """GELU 精确版: x * Phi(x)  Phi 是标准正态 CDF"""
    return 0.5 * x * (1 + torch.erf(x / math.sqrt(2)))

def gelu(x):
    """GELU tanh 近似 — 面试手撕标准版"""
    return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))

def silu(x):
    """SiLU = Swish = x * sigmoid(x)"""
    return x * torch.sigmoid(x)

def swiglu(gate, up):
    """SwiGLU: SiLU(gate) * up   (gate/up 已经过 Linear 投影)"""
    return silu(gate) * up


# ============ 次常用激活函数 ============

def relu(x):
    """ReLU — 最基础"""
    return torch.maximum(x, torch.zeros_like(x))

def leaky_relu(x, negative_slope=0.01):
    """Leaky ReLU: max(0, x) + negative_slope * min(0, x)"""
    return torch.where(x > 0, x, negative_slope * x)

def tanh(x):
    """Tanh — 用 sigmoid 表示: tanh(x) = 2 * sigmoid(2x) - 1"""
    return 2 * torch.sigmoid(2 * x) - 1

def elu(x, alpha=1.0):
    """ELU: x if x > 0 else alpha * (exp(x) - 1)"""
    return torch.where(x > 0, x, alpha * (torch.exp(x) - 1))

def quick_gelu(x):
    """Quick GELU: x * sigmoid(1.702 * x) — 比 tanh 近似更快"""
    return x * torch.sigmoid(1.702 * x)


# ============ SwiGLU FFN（面试常考） ============

class SwiGLUFFN(nn.Module):
    """SwiGLU FFN — LLaMA 系列

    相比标准 FFN (Linear -> ReLU -> Linear):
    标准 FFN:  H -> 4H -> H        参数量: 8H^2
    SwiGLU:   H -> (8/3)H -> H    参数量: (8/3+8/3+8/3)H^2 = 8H^2  一致
    """
    def __init__(self, H):
        super().__init__()
        H_ff = int(H * 8 / 3)          # 同等参数量时 hidden 缩到 8/3
        self.gate = nn.Linear(H, H_ff, bias=False)
        self.up = nn.Linear(H, H_ff, bias=False)
        self.down = nn.Linear(H_ff, H, bias=False)

    def forward(self, x):
        return self.down(silu(self.gate(x)) * self.up(x))


# ============ 可视化对比 ============

def compare_activations():
    """输出几种激活函数的数值对比"""
    x = torch.linspace(-5, 5, 200)

    print(f"{'x':>6} {'ReLU':>8} {'GELU':>8} {'SiLU':>8} {'LeakyReLU':>10} {'ELU':>8}")
    print("-" * 52)
    for v in [-5, -3, -1, 0, 1, 3, 5]:
        relu_v = relu(x)[torch.argmin((x - v).abs())].item()
        gelu_v = gelu(x)[torch.argmin((x - v).abs())].item()
        silu_v = silu(x)[torch.argmin((x - v).abs())].item()
        lrelu_v = leaky_relu(x)[torch.argmin((x - v).abs())].item()
        elu_v = elu(x)[torch.argmin((x - v).abs())].item()
        print(f"{v:>5}: {relu_v:>8.4f} {gelu_v:>8.4f} {silu_v:>8.4f} {lrelu_v:>10.4f} {elu_v:>8.4f}")


if __name__ == "__main__":
    x = torch.randn(2, 4)

    print(f"ReLU: {relu(x).norm().item():.4f}")
    print(f"GELU (exact): {gelu_exact(x).norm().item():.4f}")
    print(f"GELU (tanh):  {gelu(x).norm().item():.4f}")
    print(f"SiLU:         {silu(x).norm().item():.4f}")

    # 验证 GELU exact vs tanh 近似差异
    diff = (gelu_exact(x) - gelu(x)).abs().max().item()
    print(f"GELU exact vs tanh diff: {diff:.6f}")
    print(f"GELU torch match: {torch.allclose(gelu(x), F.gelu(x, approximate='tanh'))}")

    # 软max 验证
    print(f"\nSoftmax sum: {softmax(x[0]).sum().item():.4f}")
    print(f"Log-Softmax sum: {log_softmax(x[0]).exp().sum().item():.4f}")

    # SwiGLU FFN
    ffn = SwiGLUFFN(64)
    out = ffn(torch.randn(2, 4, 64))
    print(f"SwiGLU FFN out: {list(out.shape)}")

    print("\n--- 数值对比 ---")
    compare_activations()

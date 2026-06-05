"""
面试八股 · MFU (Model FLOPs Utilization) — GPU 利用效率

MFU = 实际 FLOPs/s / GPU 峰值 FLOPs/s

面试常考: "你训练的这个模型，GPU 利用率多少？"

核心概念:
  1. 理论 FLOPs: 根据模型结构算（非 embedding 部分为主）
  2. 峰值 FLOPs: GPU 出厂规格 (A100 bf16=312 TFLOPS, H100 bf16=989 TFLOPS)
  3. MFU: 实际/峰值，好模型通常 40-50%

参考:
  - PaLM paper Appendix B (Chowdhery et al., 2022)
  - nanoGPT model.py 中 estimate_mfu()
"""

import math


# ============ GPU 峰值 FLOPs 速查 ============

GPU_PEAK_FLOPS = {
    # (bf16/fp16, fp32)
    "A100":   (312e12, 19.5e12),
    "H100":   (989e12, 67e12),
    "H200":   (989e12, 67e12),
    "RTX4090": (165e12, 82.6e12),
    "RTX3090": (71e12, 35.6e12),
    "V100":   (31.4e12, 15.7e12),
}


def estimate_model_flops_per_token(n_layers, d_model, n_heads, block_size, vocab_size=None):
    """单 token 前向 + 反向 FLOPs 估算 (PaLM 公式)

    FLOPs = 6N + 12 × L × H × Q × T
    其中 N=non-embedding params, L=layers, H=heads, Q=head_dim, T=seq_len

    前向 ≈ 2N FLOPs/token, 反向 ≈ 4N FLOPs/token (Adam 梯度计算)
    """
    head_dim = d_model // n_heads
    N_non_emb = (
        n_layers * (
            4 * d_model * d_model           # Attention Q/K/V/O
            + 2 * d_model * d_model * 4      # FFN (approx 8*d²)
        )
    )

    # Attention: QK^T + AV matmul
    flops_per_token = (
        6 * N_non_emb                         # matmul dominates
        + 12 * n_layers * n_heads * head_dim * block_size  # attention
    )
    return flops_per_token


def compute_mfu(n_params: int, n_layers: int, d_model: int, n_heads: int,
                block_size: int, dt_per_step: float, gpu: str = "A100",
                grad_accum_steps: int = 1, world_size: int = 1) -> float:
    """计算 MFU (Model FLOPs Utilization)

    Args:
        n_params: 非 embedding 参数量
        n_layers, d_model, n_heads, block_size: 模型配置
        dt_per_step: 每 step 耗时 (秒)
        gpu: GPU 型号
        grad_accum_steps: 梯度累积步数
        world_size: GPU 数量

    Returns: MFU (0.0 ~ 1.0)
    """
    head_dim = d_model // n_heads

    # per-token FLOPs
    flops_per_token = 6 * n_params + 12 * n_layers * n_heads * head_dim * block_size

    # 前向+反向 总 FLOPs
    flops_per_fwdbwd = flops_per_token * block_size  # 每个 token 各算一次
    flops_per_iter = flops_per_fwdbwd * grad_accum_steps

    # 实际吞吐
    flops_achieved = flops_per_iter * world_size / dt_per_step

    # GPU 峰值
    peak = GPU_PEAK_FLOPS[gpu][0] * world_size  # bf16 peak

    return flops_achieved / peak


def print_mfu_analysis():
    """常见模型 MFU 估算"""
    print("=== GPU 峰值 FLOPs ===")
    for gpu, (bf16, fp32) in GPU_PEAK_FLOPS.items():
        print(f"  {gpu:>8}: bf16={bf16/1e12:.0f} TFLOPS, fp32={fp32/1e12:.1f} TFLOPS")

    print("\n=== MFU 典型值 ===")
    print("  GPT-3 175B (A100):     ~45-50%")
    print("  LLaMA 65B (A100):      ~50-55%")
    print("  PaLM 540B (TPUv4):     ~46%")
    print("  nanoGPT (A100, 1 GPU):  ~60-70% (小模型 HBM 带宽限制弱)")
    print("  理想 MFU: 50-60% (大模型), 受通信/编译限制")


if __name__ == "__main__":
    print_mfu_analysis()

    # 计算示例: 7B 模型
    flops = estimate_model_flops_per_token(
        n_layers=32, d_model=4096, n_heads=32, block_size=2048
    )
    print(f"\nLLaMA 7B 每 token FLOPs: ~{flops/1e9:.2f} GFLOPs/token")

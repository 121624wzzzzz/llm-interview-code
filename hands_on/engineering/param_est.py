"""
面试八股 · 参数量 / 显存 / FLOPs 估算

面试常考: "你这模型多少参数？训练要多少显存？推理 KV Cache 多大？"

公式速查:
  参数量:
    - Embedding:         vocab_size × d_model
    - Attention (MHA):   4 × d_model²                  (Q/K/V/O 各 d²)
    - Attention (GQA):   d² × (1 + 2/r + 1)             r = nh_q / nh_kv
    - FFN (ReLU):        2 × d_model × d_ff             (w1 + w2)
    - FFN (SwiGLU):      3 × d_model × d_ff             (gate + up + down)
    - LayerNorm:         2 × d_model                    (gamma + beta)

  显存 (训练, Adam):
    - 参数:  param_count × dtype_bytes
    - 梯度:  param_count × dtype_bytes
    - 优化器: param_count × dtype_bytes × 2  (m + v)
    - 激活:  取决于 batch × seq_len × d_model，约 10-20x 参数量

  KV Cache 显存 (推理):
    - 每层: 2 × B × S × d_model × dtype_bytes
    - 总:   2 × n_layers × B × S × d_model × dtype_bytes

  FLOPs (一次前向):
    - Attention:  4 × B × S × d_model² + 2 × B × S² × d_model
    - FFN:        2 × B × S × d_model × d_ff

易错点:
  - bias 是否计参: Linear bias = d_model，通常忽略
  - 训练显存估算: 有人只算参数，忘了梯度 + 优化器状态
  - KV Cache 算单位: 很多人混淆 bytes vs elements
"""

import math
from dataclasses import dataclass


@dataclass
class ModelConfig:
    """模型配置"""
    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    d_ff: int                     # FFN 中间维度
    max_seq_len: int = 2048
    ffn_type: str = "relu"        # "relu" or "swiglu"
    n_kv_heads: int | None = None # None = MHA, 否则 GQA
    use_bias: bool = False        # Linear 是否带 bias


# ============ 参数量估算 ============

def count_embedding(cfg: ModelConfig) -> int:
    return cfg.vocab_size * cfg.d_model

def count_attention(cfg: ModelConfig) -> int:
    """单层 Attention 参数量"""
    d = cfg.d_model
    if cfg.n_kv_heads is None:
        # MHA: 4 个 Linear，每个 d × d
        return 4 * d * d
    else:
        # GQA: Q = d×d, K = d × (d * n_kv/n_q), V = 同上, O = d×d
        kv_dim = d * cfg.n_kv_heads // cfg.n_heads
        return d * d + 2 * d * kv_dim + d * d

def count_ffn(cfg: ModelConfig) -> int:
    """单层 FFN 参数量"""
    if cfg.ffn_type == "relu":
        return 2 * cfg.d_model * cfg.d_ff
    elif cfg.ffn_type == "swiglu":
        return 3 * cfg.d_model * cfg.d_ff   # gate + up + down
    else:
        raise ValueError(f"Unknown FFN type: {cfg.ffn_type}")

def count_norm(cfg: ModelConfig) -> int:
    """单层 LayerNorm/RMSNorm 参数量"""
    return 2 * cfg.d_model

def total_parameters(cfg: ModelConfig, include_embedding: bool = True, include_lm_head: bool = True) -> dict:
    """逐组件参数统计

    Returns:
        {组件名: 参数量} 的字典
    """
    stats = {}

    # Embedding
    if include_embedding:
        stats["token_embedding"] = count_embedding(cfg)

    # 每层
    stats["attention"] = count_attention(cfg) * cfg.n_layers
    stats["ffn"] = count_ffn(cfg) * cfg.n_layers
    stats["layer_norm"] = count_norm(cfg) * cfg.n_layers * 2  # attn 前 + ffn 前

    # Final LayerNorm
    stats["final_ln"] = count_norm(cfg)

    # LM Head
    if include_lm_head:
        stats["lm_head"] = cfg.vocab_size * cfg.d_model

    stats["total"] = sum(stats.values())
    return stats


# ============ 显存估算 ============

def dtype_bytes(dtype: str = "fp16") -> int:
    return {"fp32": 4, "fp16": 2, "bf16": 2, "int8": 1}[dtype]

def estimate_training_memory(cfg: ModelConfig, batch_size: int, dtype: str = "fp16") -> dict:
    """训练显存估算（AdamW 优化器）

    Returns {组件: GB} 字典
    """
    n_params = total_parameters(cfg)["total"]
    db = dtype_bytes(dtype)
    gb = 1024 ** 3

    memory = {}
    # 参数
    memory["parameters"] = n_params * db / gb
    # 梯度
    memory["gradients"] = n_params * db / gb
    # Adam 状态 (m + v, 各 fp32)
    memory["adam_states"] = n_params * 4 * 2 / gb   # 2 个 fp32 状态
    # 激活 (粗略估算: ~12 * params, 逐层)
    act_per_token = cfg.d_model * cfg.n_layers * 12
    memory["activations"] = batch_size * cfg.max_seq_len * act_per_token * db / gb

    memory["total"] = sum(memory.values())
    memory["total_gb"] = round(memory["total"], 2)
    return memory


def estimate_kv_cache_memory(cfg: ModelConfig, batch_size: int, dtype: str = "fp16") -> dict:
    """推理时 KV Cache 显存估算

    KV Cache 形状: n_layers × 2 × B × S × nh_kv × head_dim
    """
    db = dtype_bytes(dtype)
    gb = 1024 ** 3
    nh_kv = cfg.n_kv_heads if cfg.n_kv_heads else cfg.n_heads
    head_dim = cfg.d_model // cfg.n_heads

    per_layer = 2 * batch_size * cfg.max_seq_len * nh_kv * head_dim * db
    total_bytes = per_layer * cfg.n_layers

    return {
        "per_layer_mb": round(per_layer / (1024**2), 2),
        "total_gb": round(total_bytes / gb, 2),
        "total_mb": round(total_bytes / (1024**2), 2),
    }


# ============ FLOPs 估算 ============

def estimate_flops(cfg: ModelConfig, batch_size: int, seq_len: int) -> dict:
    """单次前向 FLOPs 估算（单位: GFLOPs）

    规则: 矩阵乘法 (M×K) @ (K×N) = 2 × M × K × N FLOPs
    """
    d = cfg.d_model
    S = seq_len
    B = batch_size

    flops = {}

    # Embedding: lookup，不算 FLOPs
    flops["embedding"] = 0

    # Attention: QKV 投影 + 注意力计算 + 输出投影
    # QKV 投影: 3 × 2 × B × S × d²
    flops["qkv_proj"] = 3 * 2 * B * S * d * d
    # Q@K^T: 2 × B × nh × S² × hd
    flops["qk_matmul"] = 2 * B * cfg.n_heads * S * S * (d // cfg.n_heads)
    # attn@V: 2 × B × nh × S² × hd
    flops["av_matmul"] = 2 * B * cfg.n_heads * S * S * (d // cfg.n_heads)
    # 输出投影: 2 × B × S × d²
    flops["output_proj"] = 2 * B * S * d * d
    # Attention 合计
    flops["attention_total"] = flops["qkv_proj"] + flops["qk_matmul"] + flops["av_matmul"] + flops["output_proj"]

    # FFN
    if cfg.ffn_type == "relu":
        flops["ffn_total"] = 2 * B * S * (2 * d * cfg.d_ff)
    elif cfg.ffn_type == "swiglu":
        # gate + up + down，每个 2×B×S×d×d_ff
        flops["ffn_total"] = 2 * B * S * (3 * d * cfg.d_ff)

    # Norm + Residual: 相比 matmul 可忽略
    flops["norm_residual"] = 0

    # LM Head: 2 × B × S × d × vocab_size
    flops["lm_head"] = 2 * B * S * d * cfg.vocab_size

    flops["total_per_layer"] = flops["attention_total"] + flops["ffn_total"]
    flops["total"] = flops["total_per_layer"] * cfg.n_layers + flops["lm_head"]

    # 转 GFLOPs
    for k in flops:
        flops[k] = round(flops[k] / 1e9, 2)

    return flops


# ============ 速查表 ============

def param_summary(cfg: ModelConfig) -> None:
    """打印完整的参数/显存/FLOPs 速查"""
    print("=" * 60)
    print(f"{'LLaMA 7B 规模估算' if cfg.d_model == 4096 else '自定义配置'}")
    print("=" * 60)

    # 参数量
    stats = total_parameters(cfg)
    print(f"\n=== 参数量 ===")
    print(f"  Embedding:  {stats['token_embedding']/1e6:.1f}M")
    print(f"  Attention:  {stats['attention']/1e6:.1f}M  ({cfg.n_layers} 层)")
    print(f"  FFN:        {stats['ffn']/1e6:.1f}M  ({cfg.ffn_type})")
    print(f"  LayerNorm:  {stats['layer_norm']/1e6:.1f}M")
    print(f"  LM Head:    {stats['lm_head']/1e6:.1f}M")
    print(f"  ---------------------------------------------")
    print(f"  Total:      {stats['total']/1e6:.1f}M  ({stats['total']/1e9:.2f}B)")

    # KV Cache
    kv = estimate_kv_cache_memory(cfg, batch_size=1)
    print(f"\n=== KV Cache 显存 (B=1, S={cfg.max_seq_len}) ===")
    print(f"  每层: {kv['per_layer_mb']} MB")
    print(f"  总计: {kv['total_mb']} MB ({kv['total_gb']} GB)")

    # 训练显存
    mem = estimate_training_memory(cfg, batch_size=1)
    print(f"\n=== 训练显存估算 (B=1, Adam, fp16) ===")
    for k, v in mem.items():
        if k != "total":
            print(f"  {k}: {v:.2f} GB")
    print(f"  ---------------------------------------------")
    print(f"  Total: {mem['total_gb']} GB")

    # FLOPs
    flops = estimate_flops(cfg, batch_size=1, seq_len=cfg.max_seq_len)
    print(f"\n=== FLOPs (B=1, S={cfg.max_seq_len}) ===")
    print(f"  Attention/层: {flops['attention_total']} GFLOPs")
    print(f"  FFN/层:       {flops['ffn_total']} GFLOPs")
    print(f"  LM Head:      {flops['lm_head']} GFLOPs")
    print(f"  ---------------------------------------------")
    print(f"  Total: {flops['total']} GFLOPs ({flops['total']/1000:.3f} TFLOPs)")


# ============ 测试 ============
if __name__ == "__main__":
    # LLaMA 7B 规模
    llama7b = ModelConfig(
        vocab_size=32000,
        d_model=4096,
        n_layers=32,
        n_heads=32,
        d_ff=11008,
        max_seq_len=2048,
        ffn_type="swiglu",
        n_kv_heads=None,  # MHA
    )
    param_summary(llama7b)

    print()

    # GQA 版本 (LLaMA 2 70B 风格)
    llama70b = ModelConfig(
        vocab_size=32000,
        d_model=8192,
        n_layers=80,
        n_heads=64,
        d_ff=28672,
        max_seq_len=4096,
        ffn_type="swiglu",
        n_kv_heads=8,     # GQA: 64 Q heads, 8 KV heads
    )
    param_summary(llama70b)

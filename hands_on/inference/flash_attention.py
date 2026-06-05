"""
面试八股 · Flash Attention — Online Softmax + Tiling

核心: 标准 Attention 需要 O(S²) HBM 读写，Flash Attention 分块计算
      用 SRAM 暂存中间结果，softmax 用 online-update 避免反复读写 HBM

算法三要素:
  1. Tiling:  把 Q/K/V 切块，逐块加载到 SRAM 计算
  2. Online Softmax: 用 running max/l 对 softmax 做增量归一化
  3. Recomputation: 反向传播时重算 attention 值，不存中间激活

Flash Attention v1: O(S²d) HBM 读写 → O(S²d² / M) 块
Flash Attention v2: 更好地利用 GPU，减少 non-matmul FLOPs，改并行策略

面试追问:
  Q: Flash Attention 节省了什么？为什么不是省计算？
     => 省的是 HBM 读写（IO-aware），计算量不变甚至略增
  Q: online softmax 怎么更新的？
     => 维护 m (max), l (sum_exp)，新块来时: m'=max(m,m_new), l'=exp(m-m')*l + exp(m_new-m')*l_new
  Q: 为什么训练时也用 Flash Attention？
     => recomputation: 反向重算 softmax，不存中间结果，节省 ~8x 激活显存

参考:
  - Flash Attention (Dao et al., 2022): https://arxiv.org/abs/2205.14135
  - Flash Attention v2 (Dao, 2023): https://arxiv.org/abs/2307.08691
  - nanoGPT model.py 中 torch.nn.functional.scaled_dot_product_attention 的使用
"""

import math
import torch
import torch.nn.functional as F


# ============ Online Softmax（Flash Attention 的核心子过程） ============

def online_softmax_update(m_old, l_old, x_new):
    """增量更新 softmax 的分母和 max

    已知前 t 个元素的 max=m_old, sum_exp=l_old，加入第 t+1 个元素 x_new：
      m' = max(m_old, x_new)
      l' = exp(m_old - m') * l_old + exp(x_new - m') * 1

    Returns: (m', l')
    面试时能写出这个 update 就是加分项
    """
    m_new = torch.max(m_old, x_new)
    l_new = torch.exp(m_old - m_new) * l_old + torch.exp(x_new - m_new)
    return m_new, l_new


def online_softmax(x):
    """用 online-update 实现数值稳定的 softmax

    遍历序列元素，逐步更新 max 和 sum_exp，避免一次性计算全部 exp
    """
    m = torch.full((x.shape[0], 1), float('-inf'), device=x.device)
    l = torch.zeros((x.shape[0], 1), device=x.device)
    for i in range(x.shape[1]):
        m, l = online_softmax_update(m, l, x[:, i:i+1])
    return torch.exp(x - m) / l


# ============ Flash Attention 手动 tiling 版 ============

def flash_attention_forward(Q, K, V, block_size=32):
    """Flash Attention 前向 — 手工 tiling 版（教育用）

    实际 PyTorch >= 2.0 用 F.scaled_dot_product_attention 即可

    Args:
        Q, K, V: (B, nh, S, hd)
        block_size: SRAM 能容纳的块大小（本演示用小的）

    Returns:
        out: (B, nh, S, hd)
    """
    B, nh, S, hd = Q.shape
    scale = 1.0 / math.sqrt(hd)
    Tr = block_size  # Q 的块大小（行方向）
    Tc = block_size  # K/V 的块大小（列方向）

    out = torch.zeros_like(Q)
    O = torch.zeros(B, nh, S, hd, device=Q.device)

    # 对 Q 的每一块（outer loop）
    for i in range(0, S, Tr):
        i_end = min(i + Tr, S)
        Qi = Q[:, :, i:i_end, :]  # (B, nh, Tr, hd)

        # 记录 online softmax 状态
        m_i = torch.full((B, nh, i_end - i, 1), float('-inf'), device=Q.device)
        l_i = torch.zeros((B, nh, i_end - i, 1), device=Q.device)
        Oi = torch.zeros(B, nh, i_end - i, hd, device=Q.device)

        # 对 K/V 的每一块（inner loop，rescale）
        for j in range(0, S, Tc):
            j_end = min(j + Tc, S)
            Kj = K[:, :, j:j_end, :]
            Vj = V[:, :, j:j_end, :]

            # S_ij = Qi @ Kj^T / sqrt(d) ... (B, nh, Tr, Tc)
            S_ij = torch.matmul(Qi, Kj.transpose(-2, -1)) * scale

            # online softmax update
            m_ij = S_ij.max(dim=-1, keepdim=True).values
            P_ij = torch.exp(S_ij - m_ij)

            m_new = torch.maximum(m_i, m_ij)
            alpha = torch.exp(m_i - m_new)
            beta = torch.exp(m_ij - m_new)

            l_i = alpha * l_i + beta * P_ij.sum(dim=-1, keepdim=True)
            Oi = alpha * Oi + beta * torch.matmul(P_ij, Vj)
            m_i = m_new

        # rescale output block
        O[:, :, i:i_end, :] = Oi / l_i

    return O


# ============ 标准 Attention vs Flash Attention — 时/空对比 ============

def standard_attention(Q, K, V):
    """标准 self-attention 实现 — 生成 S×S 中间矩阵"""
    scale = 1.0 / math.sqrt(Q.shape[-1])
    attn = torch.matmul(Q, K.transpose(-2, -1)) * scale
    attn = F.softmax(attn, dim=-1)
    return torch.matmul(attn, V)


# ============ Flash Attention 估算函数 ============

def estimate_flash_memory_savings(S, d, block_size=32):
    """估算 Flash Attention vs 标准 Attention 的 HBM 读写

    标准: ~S² d  +  S²  (attn 矩阵 fp16)
    Flash: ~S² d² / M  （M = SRAM 大小，block ≈ sqrt(M/4d)）
    """
    hbm_size = block_size * block_size * 4  # 简化的 on-chip SRAM
    standard_rw = S * S * (d + 1) * 2       # QK^T + softmax + out, fp16
    flash_blocks = (S / block_size) ** 2
    flash_rw = flash_blocks * block_size * block_size * d * 2

    print(f"=== Flash Attention 显存 vs 计算 ===")
    print(f"序列长度 S={S}, head_dim={d}, block={block_size}")
    print(f"标准 Attention HBM 读写: ~{standard_rw / 1e6:.1f}M elements")
    print(f"Flash Attention HBM 读写: ~{flash_rw / 1e6:.1f}M elements")
    print(f"理论加速比: ~{standard_rw / flash_rw:.1f}x")


def flops_comparison(S, d):
    """Attention FLOPs 对比"""
    matmul_flops = 2 * S * S * d      # Q@K^T + attn@V 均为 O(S²d)
    softmax_flops = S * S * 5         # exp + sum + div（近似）
    total = 2 * matmul_flops + softmax_flops
    print(f"\nAttention FLOPs (S={S}, d={d}):")
    print(f"  matmul:  {2 * matmul_flops / 1e6:.1f}M FLOPs")
    print(f"  softmax: {softmax_flops / 1e6:.1f}M FLOPs")
    print(f"  total:   {total / 1e6:.1f}M FLOPs")


if __name__ == "__main__":
    # 1. Online softmax 验证
    x = torch.randn(2, 10)
    online = online_softmax(x)
    torch_softmax = F.softmax(x, dim=-1)
    print(f"online softmax == torch: {torch.allclose(online, torch_softmax, atol=1e-6)}")

    # 2. Flash Attention (tiling) vs 标准 Attention
    B, nh, S, hd = 1, 4, 16, 32
    Q = torch.randn(B, nh, S, hd)
    K = torch.randn(B, nh, S, hd)
    V = torch.randn(B, nh, S, hd)

    out_std = standard_attention(Q, K, V)
    out_flash = flash_attention_forward(Q, K, V, block_size=8)
    diff = (out_std - out_flash).abs().max().item()
    print(f"flash vs standard max diff: {diff:.6f}  (数值误差 < 1e-2 即正确)")

    # 3. 用 PyTorch 2.0+ 的 F.scaled_dot_product_attention（自动选 Flash Attention）
    if hasattr(F, 'scaled_dot_product_attention'):
        out_sdpa = F.scaled_dot_product_attention(Q, K, V)
        print(f"SDPA (auto Flash): {out_sdpa.shape}, max diff: {(out_std - out_sdpa).abs().max().item():.6f}")

    # 4. 显存估算
    estimate_flash_memory_savings(S=2048, d=64, block_size=64)

    # 5. FLOPs 分析
    flops_comparison(S=2048, d=64)

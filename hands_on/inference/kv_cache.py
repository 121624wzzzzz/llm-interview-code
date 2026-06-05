"""
面试八股 · KV Cache + PagedAttention

KV Cache: 自回归生成时缓存历史 K/V，每步只算新 token
  复杂度: O(S²) → O(S) per step
  显存:   每层 2 × B × S × hd × dtype_bytes

PagedAttention (vLLM): 把 KV Cache 分页管理，类似 OS virtual memory
  核心: 不分配连续显存，用页表管理非连续块
  效果: 显存碎片率从 ~40% 降到 < 4%，batch throughput 提升 2-4×

面试追问:
  Q: 为什么只缓存 K 和 V，不缓存 Q？
     => Q 只用一次，用完就丢；K/V 每步都要和新的 Q 做 attention
  Q: MQA/GQA 的 KV Cache 节省多少？
     => MQA: 1/nh 倍，GQA: nh_kv/nh_q 倍
  Q: PagedAttention 怎么解决碎片问题？
     => 类似虚拟内存分页，按需分配固定大小的 KV block
  Q: 如果序列超长，cache 溢出怎么办？
     => Sliding Window / Rolling Cache / 外推 position encoding

参考:
  - vLLM (Kwon et al., 2023): https://arxiv.org/abs/2309.06180
  - Awesome-LLM-Interview notes/03_推理与优化/09_KV_Cache.md
"""

import math
import torch
import torch.nn.functional as F


def kv_cache_demo():
    """KV Cache 核心逻辑 — 白板演示版"""
    B, nh, S, hd = 1, 4, 0, 8
    k_cache = torch.zeros(B, nh, 0, hd)
    v_cache = torch.zeros(B, nh, 0, hd)

    for step in range(4):
        q = torch.randn(B, nh, 1, hd)
        k_new = torch.randn(B, nh, 1, hd)
        v_new = torch.randn(B, nh, 1, hd)

        # 拼接历史
        k = torch.cat([k_cache, k_new], dim=2)
        v = torch.cat([v_cache, v_new], dim=2)

        # Attention（只 Q 是短的）
        attn = torch.matmul(q, k.transpose(-2, -1)) / (hd ** 0.5)
        out = torch.matmul(F.softmax(attn, dim=-1), v)

        # 更新缓存
        k_cache, v_cache = k, v

    print(f"最终 cache seq_len: {k_cache.size(2)}")
    print(f"输出 shape: {list(out.shape)}")

    # 计算量对比
    S_full = 1024
    ops_cache = S_full * (S_full + 1) // 2
    ops_full = S_full ** 2
    print(f"KV Cache 加速比: ~{ops_full / ops_cache:.1f}x (seq={S_full})")


# ============ KV Cache 显存估算 ============

def kv_cache_memory(n_layers: int, batch_size: int, seq_len: int, d_model: int,
                    n_heads: int, n_kv_heads: int = None, dtype: str = "fp16"):
    """KV Cache 显存估算，支持 MHA/GQA/MQA"""
    bytes_per = {"fp32": 4, "fp16": 2, "bf16": 2}[dtype]
    head_dim = d_model // n_heads
    nh_kv = n_kv_heads if n_kv_heads else n_heads

    # 每层: K + V = 2 × B × nh_kv × S × head_dim × bytes
    per_layer = 2 * batch_size * nh_kv * seq_len * head_dim * bytes_per
    total = per_layer * n_layers
    gb = total / (1024 ** 3)

    return {"per_layer_mb": per_layer / (1024**2), "total_gb": gb}


# ============ PagedAttention 概念实现 ============

class PageTable:
    """PagedAttention 页表 — 模拟 vLLM 的分块管理

    核心:
      - KV Cache 按 block_size 个 token 分组
      - 页表记录: logical block → physical block 的映射
      - 不连续分配: 每来新 token 按需分配一个 page
    """

    def __init__(self, max_seq_len: int, block_size: int):
        self.block_size = block_size
        self.num_blocks = (max_seq_len + block_size - 1) // block_size
        self.table = [-1] * self.num_blocks  # logical->physical
        self.used_blocks = 0

    def allocate(self, seq_len: int) -> int:
        """为新序列分配页表项（返回使用的 block 数）"""
        needed = (seq_len + self.block_size - 1) // self.block_size
        for i in range(self.num_blocks):
            if needed == 0:
                break
            if self.table[i] == -1:
                self.table[i] = self.used_blocks
                self.used_blocks += 1
                needed -= 1
        return self.used_blocks

    def free(self):
        """释放页表"""
        self.table = [-1] * self.num_blocks
        self.used_blocks = 0

    def utilization(self) -> float:
        """显存利用率

        连续分配: 每序列预分配 max_len 空间 -> ~60% 利用率
        PagedAttention: 按需分配 -> 接近 100% 利用率
        """
        return self.used_blocks / self.num_blocks


def paged_cache_demo():
    """演示 PagedAttention vs 连续分配"""
    max_len, block = 1024, 16
    pt = PageTable(max_len, block)

    # 模拟: 4 个序列，长度分别为 100, 200, 50, 800
    seq_lens = [100, 200, 50, 800]
    continuous = sum(max_len for _ in seq_lens)   # 每个预分配 max
    paged = 0
    for sl in seq_lens:
        paged += pt.allocate(sl) * block

    print(f"\n--- PagedAttention vs 连续分配 ---")
    print(f"序列长度: {seq_lens}")
    print(f"连续分配 tokens: {continuous} (每个预分配 max_len)")
    print(f"PagedAttention tokens: {paged}")
    print(f"节省显存: {(1 - paged/continuous) * 100:.0f}%")


# ============ GQA/MQA KV Cache 对比 ============

def kv_cache_gqa_comparison():
    """演示 GQA/MQA 对 KV Cache 的节省"""
    d_model = 4096
    n_heads = 32
    B, S, L = 1, 2048, 32

    print(f"\n--- KV Cache: MHA vs GQA vs MQA ---")
    print(f"(L={L}, B={B}, S={S}, d={d_model})")

    for desc, nh, nkv in [("MHA", 32, 32), ("GQA(4:1)", 32, 8), ("MQA", 32, 1)]:
        mem = kv_cache_memory(L, B, S, d_model, nh, nkv)
        print(f"{desc:>10}: {mem['total_gb']:.2f} GB")


if __name__ == "__main__":
    kv_cache_demo()
    paged_cache_demo()
    kv_cache_gqa_comparison()

"""
面试八股 · Top-K / Top-P 采样

面试高频追问:
  Q: temperature -> 0 和 -> ∞ 分别什么效果？
     → 0: 退化为 argmax（贪婪），∞: 均匀采样（乱选）
  Q: Top-K 和 Top-P 哪个更好？
     → Top-P 自适应，概率平坦时多保留，集中时少保留
  Q: 同时用 Top-K + Top-P 你怎么实现？
     → 先 Top-K 截断，再 Top-P 截断，最后采样

易错点:
  - top_p 要至少保留一个 token（mask 时第一个不 mask）
  - multinomial 输入要是概率（和为 1），不是 logits
"""

import torch
import torch.nn.functional as F

def top_k(logits, k, t=1.0):
    """Top-K 采样 < 5 行"""
    if t > 0:
        logits = logits / t
    topk, idx = torch.topk(logits, k, dim=-1)
    return idx.gather(-1, torch.multinomial(F.softmax(topk, dim=-1), 1)).squeeze(-1)

def top_p(logits, p, t=1.0):
    """Top-P (Nucleus) 采样 < 10 行"""
    if t > 0:
        logits = logits / t
    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
    cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

    mask = cum_probs > p
    mask[..., 1:] = mask[..., :-1].clone()  # 至少留一个
    mask[..., 0] = False
    sorted_logits[mask] = float('-inf')

    return sorted_idx.gather(-1, torch.multinomial(F.softmax(sorted_logits, dim=-1), 1)).squeeze(-1)


if __name__ == "__main__":
    logits = torch.randn(1, 100) * 2
    print(f"Top-K (k=10):  {top_k(logits, k=10).item()}")
    print(f"Top-P (p=0.9): {top_p(logits, p=0.9).item()}")

    # Temperature 对比
    probs = lambda t: F.softmax(logits / t, dim=-1)
    print(f"t=0.5 top3: {probs(0.5).topk(3).values[0].tolist()}")
    print(f"t=1.0 top3: {probs(1.0).topk(3).values[0].tolist()}")
    print(f"t=2.0 top3: {probs(2.0).topk(3).values[0].tolist()}")

"""
面试八股 · 交叉熵损失 (Cross-Entropy Loss)

核心:
  Loss = -log(softmax(z)_y) = -z_y + log(sum_j exp(z_j))

两个关键考点:
  1. 数值稳定性: exp(x) 可能上溢出，减 max_logit 再 exp
  2. 梯度推导: dL/dz_i = softmax(z)_i - [i == y]

易错点:
  - var(unbiased=False) — biased 才是 N 而不是 N-1
  - 手撕时先写公式再写代码，面试官看重推导过程
"""

import torch
import torch.nn.functional as F


def cross_entropy(logits, targets):
    """手撕版 — 5 行核心 (B,V) -> 标量 loss"""
    max_val = logits.max(dim=-1, keepdim=True).values
    log_softmax = logits - max_val - torch.log((logits - max_val).exp().sum(dim=-1, keepdim=True))
    return -log_softmax.gather(1, targets.unsqueeze(1)).mean()


def cross_entropy_loss(logits, targets, ignore_index=-100):
    """完整版 — 带 padding mask"""
    B, V = logits.shape
    max_val = logits.max(dim=-1, keepdim=True).values
    log_softmax = logits - max_val - torch.log((logits - max_val).exp().sum(dim=-1, keepdim=True))

    nll = -log_softmax[torch.arange(B), targets]
    mask = (targets != ignore_index).float()
    return (nll * mask).sum() / mask.sum().clamp(min=1)


if __name__ == "__main__":
    B, V = 4, 100
    logits = torch.randn(B, V)
    targets = torch.randint(0, V, (B,))

    l1 = cross_entropy_loss(logits, targets)
    l2 = F.cross_entropy(logits, targets)
    print(f"实现: {l1.item():.6f}, PyTorch: {l2.item():.6f}, diff: {abs(l1-l2):.2e}")

    # 梯度推导验证
    z = torch.tensor([2., 1., 0.1], requires_grad=True)
    F.cross_entropy(z.unsqueeze(0), torch.tensor([0])).backward()
    p = F.softmax(z, dim=0)
    grad = p.clone(); grad[0] -= 1
    print(f"梯度匹配: {torch.allclose(z.grad, grad)}")

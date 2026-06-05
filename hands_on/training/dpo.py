"""
面试八股 · DPO (Direct Preference Optimization)

核心公式:
  L_DPO = -E[ log σ(β * (log π_θ(y_w|x)/π_ref(y_w|x) - log π_θ(y_l|x)/π_ref(y_l|x))) ]

对比 RLHF:
  RLHF: SFT → Reward Model → PPO（三步，复杂）
  DPO:  直接用偏好对 (y_w > y_l) 优化模型（一步，稳定）

面试追问:
  Q: DPO vs RLHF/PPO 的核心区别？
     => DPO 跳过显式 RM，把策略优化为隐式奖励函数的闭式解
     => loss = -log σ(β * (implicit_reward_w - implicit_reward_l))
  Q: β 参数的作用？
     => 控制偏离参考模型的程度。β→0: 自由优化，可能崩；β→∞: 锁死参考
  Q: DPO 需要 reference model 吗？
     => 需要。推理时只要 trained model，训练时需要 ref 算 KL 隐式惩罚
  Q: 和 RLHF 比 DPO 的优缺点？
     => 优点: 简单、稳定、不需要 RM 训练
     => 缺点: 对偏好数据分布敏感，分布外泛化不如 RLHF
  Q: 为什么 DPO 理论等价于 RLHF？
     => Bradley-Terry 模型 + 闭式解的等价性（详见论文推导）

参考:
  - DPO (Rafailov et al., 2023): https://arxiv.org/abs/2305.18290
  - LLMs-from-scratch ch07/04_preference-tuning-with-dpo
  - Awesome-LLM-Interview notes/02_训练与对齐/07_RLHF_DPO_PPO.md
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============ 核心 DPO Loss ============

def dpo_loss(logps_chosen, logps_rejected, logps_ref_chosen, logps_ref_rejected, beta=0.1):
    """DPO 损失 — 白板手撕版 ~6 行

    Args:
        logps_chosen:   (B,) 当前模型在 chosen 回答上的 log-prob
        logps_rejected: (B,) 当前模型在 rejected 回答上的 log-prob
        logps_ref_chosen:   (B,) 参考模型在 chosen 上的 log-prob
        logps_ref_rejected: (B,) 参考模型在 rejected 上的 log-prob
        beta: KL 惩罚系数

    Returns: scalar loss

    推导:
      implicit_reward = β * (log π_θ - log π_ref)
      loss = -log σ(r_w - r_l)
    """
    r_w = beta * (logps_chosen - logps_ref_chosen)    # chosen 隐含奖励
    r_l = beta * (logps_rejected - logps_ref_rejected) # rejected 隐含奖励
    return -F.logsigmoid(r_w - r_l).mean()


def dpo_loss_stable(logps_chosen, logps_rejected, logps_ref_chosen, logps_ref_rejected, beta=0.1, label_smoothing=0.0):
    """数值稳定版 DPO loss

    加上了 label_smoothing（面试加分项: "DPO 容易过拟合，可加 smooth"）
    """
    r_w = beta * (logps_chosen - logps_ref_chosen)
    r_l = beta * (logps_rejected - logps_ref_rejected)
    logits = r_w - r_l  # (B,)
    losses = -F.logsigmoid(logits)

    if label_smoothing > 0:
        # 双向平滑
        losses = (1 - label_smoothing) * losses + label_smoothing * (-F.logsigmoid(-logits))

    return losses.mean()


# ============ DPO 训练器（示意） ============

class DPODataCollator:
    """DPO 数据整理: chosen/rejected 对

    面试考点: DPO 要求 (prompt, chosen, rejected) 三元组
    """
    def __init__(self, tokenizer, max_length=512):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, batch):
        """batch: [{prompt, chosen, rejected}, ...]"""
        prompts = [item['prompt'] for item in batch]
        chosen = [item['chosen'] for item in batch]
        rejected = [item['rejected'] for item in batch]
        return {'prompt': prompts, 'chosen': chosen, 'rejected': rejected}


# ============ 模拟训练演示 ============

def dpo_training_demo():
    """DPO 训练过程中 chosen/rejected reward 的动态变化"""
    torch.manual_seed(42)

    # 模拟: 模型对 chosen/rejected 的 log-prob
    #   - 参考模型: chosen= -2.0, rejected= -2.5 → r_w > r_l → DPO 认为应该选 chosen
    #   - 当前模型从初始化开始，逐步逼近
    logp_ref_c = -2.0
    logp_ref_r = -2.5
    beta = 0.1

    print("=== DPO 训练模拟 ===")
    print(f"ref: chosen logp={logp_ref_c:.2f}, rejected logp={logp_ref_r:.2f}")
    print(f"beta={beta}")
    print(f"{'step':>5} {'logp_c':>8} {'logp_r':>8} {'r_w-r_l':>8} {'loss':>8}")
    print("-" * 44)

    logp_c = torch.tensor([-3.0], requires_grad=True)   # 初始时 chosen logp 反而更低
    logp_r = torch.tensor([-1.0], requires_grad=True)

    lr = 2.0
    for step in range(10):
        logp_ref_c_t = torch.tensor([logp_ref_c])
        logp_ref_r_t = torch.tensor([logp_ref_r])
        loss = dpo_loss(logp_c, logp_r, logp_ref_c_t, logp_ref_r_t, beta)
        loss.backward()

        with torch.no_grad():
            logp_c -= lr * logp_c.grad
            logp_r -= lr * logp_r.grad
            logp_c.grad.zero_()
            logp_r.grad.zero_()

        r_diff = beta * (logp_c.item() - logp_ref_c) - beta * (logp_r.item() - logp_ref_r)
        print(f"{step:>5} {logp_c.item():>8.3f} {logp_r.item():>8.3f} {r_diff:>8.3f} {loss.item():>8.4f}")

    print(f"\n训练后: chosen logp={logp_c.item():.3f} > rejected logp={logp_r.item():.3f} OK")


# ============ 与 RLHF 的对比 ============

def rlhf_vs_dpo():
    """DPO vs RLHF 对比"""
    print("""
=== DPO vs RLHF 对比 ===

                    RLHF                          DPO
───────────────────────────────────────────────────────────
流程          SFT → RM → PPO (3步)          直接偏好优化 (1步)
需要 RM       是（额外训练）                 否
需要 ref      是（PPO 用 ref 算 KL）         是（隐式 KL 惩罚）
显存          4 个模型（Actor/Critic/ref/RM） 2 个模型（policy/ref）
稳定性        相对难训                        相对稳定
超参敏感      高                              低
偏好数据量    需大量排序数据                  更高效利用偏好对

DPO 公式:  L = -log σ( β * (log π/π_ref | chosen - log π/π_ref | rejected) )
RLHF 等价: 把 DPO 推导成 Bradley-Terry 偏好模型 + 闭式解
""")


if __name__ == "__main__":
    # 1. 验证 DPO loss 基本性质
    # chosen logp 高于 rejected 时 loss 应该低
    loss_good = dpo_loss(
        torch.tensor([-1.0]), torch.tensor([-4.0]),
        torch.tensor([-2.0]), torch.tensor([-2.0]),
        beta=0.1
    )
    loss_bad = dpo_loss(
        torch.tensor([-4.0]), torch.tensor([-1.0]),
        torch.tensor([-2.0]), torch.tensor([-2.0]),
        beta=0.1
    )
    print(f"DPO loss (chosen > rejected): {loss_good.item():.4f}")
    print(f"DPO loss (rejected > chosen): {loss_bad.item():.4f}")
    print(f"loss_good < loss_bad: {loss_good < loss_bad}  (DPO 正确学习偏好)")

    # 2. 训练模拟
    print()
    dpo_training_demo()

    # 3. DPO vs RLHF 对比
    rlhf_vs_dpo()

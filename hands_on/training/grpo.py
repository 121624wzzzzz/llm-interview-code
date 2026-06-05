"""
面试八股 · GRPO (Group Relative Policy Optimization) + PPO

GRPO (DeepSeek-R1 用): PPO 的简化版，不需要 Critic 网络
  - 用同一 prompt 的 group 内相对奖励代替 Critic 的 value
  - 优势: A_i = (r_i - mean(r_group)) / std(r_group)
  - 比 PPO: 省一个 Critic 网络，显存减半

PPO (InstructGPT 用): 经典的 RLHF 对齐算法
  - 需要 4 个模型: Actor, Critic, Reference, Reward Model
  - Clip surrogate objective + KL penalty

面试追问:
  Q: GRPO vs PPO 的核心区别？
     => GRPO 去掉 Critic，用 group 相对奖励算 advantage
     => 不需要 Value Network，显存和计算量大约减半
  Q: 为什么 GRPO 适合 deep reasoning？
     => group 内多样本天然适合长 CoT 的 verify 和 self-consistency
  Q: PPO 的 clip 起什么作用？
     => 限制策略更新幅度，防止一步跑太远导致 reward hacking
  Q: KL 惩罚为什么不能去掉？
     => 没了会 reward hacking: 模型学会骗 RM 而不是真正变好

参考:
  - PPO (Schulman et al., 2017): https://arxiv.org/abs/1707.06347
  - GRPO (DeepSeek, 2025): https://arxiv.org/abs/2401.06760
  - Awesome-LLM-Interview notes/02_训练与对齐/07_RLHF_DPO_PPO.md
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============ GRPO ============

def compute_grpo_advantage(rewards: torch.Tensor, group_size: int) -> torch.Tensor:
    """GRPO: group 内标准化算 advantage — 白板手撕版 ~3 行

    Args:
        rewards: (B,) 每个 response 的 reward
        group_size: 每个 prompt 采样多少条 response (如 4/8/16)

    Returns: advantages (B,)

    核心: A_i = (r_i - mean(r_group)) / std(r_group)
    """
    rew = rewards.view(-1, group_size)           # (n_prompts, group_size)
    mean = rew.mean(dim=1, keepdim=True)
    std = rew.std(dim=1, keepdim=True, unbiased=False) + 1e-8
    advantages = (rew - mean) / std
    return advantages.view(-1)


def grpo_loss(logprobs_current, logprobs_old, advantages, clip_eps=0.2, beta=0.01, kl_ref=None):
    """GRPO loss — 手撕版

    Args:
        logprobs_current: (B,) policy 当前 log-prob
        logprobs_old:     (B,) 采样时 log-prob（importance sampling）
        advantages:       (B,) GRPO group-normalized advantage
        clip_eps:         PPO-style clip ratio
        beta:             KL penalty 系数
        kl_ref:           (B,) 偏离 reference 的 KL（可选）

    Returns: scalar loss

    公式: L = -min(ratio*A, clip(ratio)*A) + beta*KL
           ratio = exp(log_pi_current - log_pi_old)
    """
    ratio = torch.exp(logprobs_current - logprobs_old)  # (B,)
    clipped = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps)

    # PPO clip: 取 min 保证更新保守
    policy_loss = -torch.min(ratio * advantages, clipped * advantages).mean()

    # KL 惩罚（可选）
    kl_loss = torch.tensor(0.0)
    if kl_ref is not None:
        kl_loss = beta * kl_ref.mean()

    return policy_loss + kl_loss


def grpo_training_demo():
    """GRPO 训练模拟: 逐步提升 chosen 相比 group 均值的 reward"""
    torch.manual_seed(42)

    print("=== GRPO 训练模拟 ===")
    print(f"{'step':>5} {'rewards(per group)':>35} {'advantages':>30} {'loss':>8}")
    print("-" * 80)

    # 模拟: 2 prompts, 各 4 responses
    logp_old = torch.tensor([-2.0, -2.1, -1.9, -2.0, -2.5, -2.4, -2.6, -2.3])
    logp = torch.tensor([-3.0, -3.1, -2.9, -3.0, -3.5, -3.4, -3.6, -3.3],
                         requires_grad=True)
    # rewards: 前 4 个 group 的均值略高
    rewards = torch.tensor([0.8, 0.6, 0.7, 0.9, 0.3, 0.4, 0.2, 0.5])

    lr = 0.5
    for step in range(8):
        advantage = compute_grpo_advantage(rewards, group_size=4)
        loss = grpo_loss(logp, logp_old, advantage, clip_eps=0.2)

        loss.backward()
        with torch.no_grad():
            logp -= lr * logp.grad
            logp.grad.zero_()

        if step % 2 == 0:
            print(f"{step:>5} {rewards.tolist()} {advantage.tolist()} {loss.item():.4f}")

    print(f"\n训练后 logprobs: {logp.detach().tolist()}")
    print("趋势: chosen 在 group 内拉开距离 OK")


# ============ PPO ============

def ppo_loss(logprobs_current, logprobs_old, advantages, values, returns, clip_eps=0.2, value_coef=0.5, entropy_coef=0.01):
    """PPO loss — Actor + Critic

    Args:
        logprobs_current, logprobs_old: (B,)
        advantages: (B,) GAE 计算的 advantage
        values:      (B,) Critic 预测的 value
        returns:     (B,) 实际 return (reward + gamma*V_next)

    Returns: total_loss, policy_loss, value_loss, entropy

    公式:
      L_policy = -min(ratio*A, clip(ratio)*A)
      L_value   = (V - R)^2
      L_entropy = -entropy (鼓励探索)
      L_total   = L_policy + value_coef*L_value - entropy_coef*L_entropy
    """
    ratio = torch.exp(logprobs_current - logprobs_old)
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    # Clip loss
    clip_1 = ratio * advantages
    clip_2 = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * advantages
    policy_loss = -torch.min(clip_1, clip_2).mean()

    # Value loss
    value_loss = F.mse_loss(values, returns)

    # Entropy bonus
    entropy = -(logprobs_current * torch.exp(logprobs_current)).mean()

    total = policy_loss + value_coef * value_loss - entropy_coef * entropy
    return total, policy_loss, value_loss, entropy


# ============ GRPO vs PPO 对比 ============

def grpo_vs_ppo_comparison():
    print("""
=== GRPO vs PPO 对比 ===

                    PPO                         GRPO
─────────────────────────────────────────────────────────────
模型数量          4 个 (Actor/Critic/ref/RM)   2 个 (Policy/ref)
Critic             需要                         不需要
Advantage            GAE (需 Value Network)       group 相对标准化
显存               高                            低 (~50%)
训练稳定           中等                          较高
代表                InstructGPT                  DeepSeek-R1
适用场景           通用对话对齐                  深度推理/长CoT

GRPO 优点:
  - 去掉 Critic: 少一个同等规模的网络
  - Group 内对比自然适合 verify/self-consistency
  - 更适合 reward model 打分场景 (数学/代码)
""")


if __name__ == "__main__":
    # 1. GRPO advantage 验证
    rewards = torch.tensor([0.9, 0.5, 0.3, 0.7, 0.2, 0.1, 0.8, 0.4])
    adv = compute_grpo_advantage(rewards, group_size=4)
    print(f"GRPO advantages: {adv.tolist()}")
    print(f"group1 mean={rewards[:4].mean():.3f} -> advantages sum={adv[:4].sum():.3f} (should be ~0)")

    # 2. GRPO 训练模拟
    grpo_training_demo()

    # 3. PPO 验证
    B = 8
    lp_c = torch.randn(B)
    lp_o = torch.randn(B)
    a = torch.randn(B)
    v = torch.randn(B)
    r = torch.randn(B)
    loss, pl, vl, ent = ppo_loss(lp_c, lp_o, a, v, r)
    print(f"\nPPO total loss: {loss.item():.4f} (policy={pl.item():.4f}, value={vl.item():.4f}, entropy={ent.item():.4f})")

    # 4. 对比
    grpo_vs_ppo_comparison()

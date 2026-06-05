"""
面试八股 · MoE (Mixture of Experts)

核心思想: 多个 FFN "专家" + 一个门控路由，每次只激活 top-k 个专家
           等价于在同等计算量下把 FFN 参数翻数倍

架构:
           ┌─ Expert_1 ─┐
    x ─── Gate ─ Expert_2 ─── ∑ ─→ out
           └─ Expert_3 ─┘

Switch Transformer (Google, 2021):  k=1，每次只路由到 1 个专家
DeepSeek MoE (2024):                k=2，fine-grained experts + shared expert

面试追问:
  Q: MoE 节省了什么？代价是？
     => FLOPs 不变/略增（只激活 k 个 expert），参数量翻 N 倍 → 显存大
  Q: 负载均衡损失 (load balancing loss) 怎么算？
     => 鼓励 token 均匀分配到各 expert 的辅助损失
  Q: Switch Transformer 的 k=1 有什么问题？
     => 路由效率低，专家利用率不均，容量因子需要设很大
  Q: DeepSeek MoE 相比 Switch 改进在哪？
     => 细粒度专家（更多小专家）+ 共享专家捕捉公共知识

易错点:
  - top-k 路由一定要加 noise（训练时），否则 collapse
  - 负载均衡损失的系数需要调
  - capacity factor: 每个 expert 处理的 token 数上限
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============ Router（门控路由） ============

class Router(nn.Module):
    """Top-K 门控路由

    输入 x: (B*S, d)
    输出:
        dispatch_weights: (B*S, n_experts)   — 每个 token 分配到各 expert 的权重
        aux_loss:        标量               — 负载均衡辅助损失
    """
    def __init__(self, d_model: int, n_experts: int, top_k: int = 2, add_noise: bool = True):
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.add_noise = add_noise
        self.gate = nn.Linear(d_model, n_experts, bias=False)

        # 噪声参数（训练时加噪声，促进探索）
        self.w_noise = nn.Linear(d_model, n_experts, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B*S, d)
        logits = self.gate(x)                                    # (N, n_experts)

        if self.training and self.add_noise:
            noise = torch.randn_like(logits) * F.softplus(self.w_noise(x))
            logits = logits + noise

        # Top-K 选取
        top_k_logits, top_k_indices = torch.topk(logits, self.top_k, dim=-1)  # (N, k)

        # 构造权重：只保留 top-k 的 softmax，其余为 0
        weights = F.softmax(top_k_logits, dim=-1)                # (N, k)
        zeros = torch.full_like(logits, float('-inf'))           # (N, n_experts)
        dispatch_weights = torch.scatter(zeros, 1, top_k_indices, weights)
        dispatch_weights = F.softmax(dispatch_weights, dim=-1)   # 再 softmax 确保归一化

        # 负载均衡损失: 鼓励均匀分配
        # 每个 expert 被分配的概率 ≈ 平均路由概率
        route_prob = F.softmax(logits, dim=-1)                   # (N, n_experts)
        expert_load = torch.zeros(self.n_experts, device=x.device)
        for i in range(self.n_experts):
            expert_load[i] = (top_k_indices == i).any(dim=-1).float().mean()
        route_avg = route_prob.mean(dim=0)                       # (n_experts,)
        aux_loss = self.n_experts * (expert_load * route_avg).sum()

        return dispatch_weights, aux_loss


# ============ Expert（专家） ============

class Expert(nn.Module):
    """单个 FFN 专家 — 标准两层 MLP"""
    def __init__(self, d_model: int, d_ff: int | None = None):
        super().__init__()
        d_ff = d_ff or d_model * 4
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.act = nn.GELU(approximate='tanh')

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(self.act(self.w1(x)))


# ============ MoE Layer ============

class MoELayer(nn.Module):
    """MoE FFN 层

    Args:
        d_model: 模型维度
        n_experts: 专家总数
        top_k: 每个 token 激活的专家数
        d_ff: FFN 中间维度（每个专家内部）
        capacity_factor: 容量因子（每个 expert 最多处理 tokens/N * capacity_factor 个 token）
    """
    def __init__(self, d_model: int, n_experts: int, top_k: int = 2,
                 d_ff: int | None = None, capacity_factor: float = 1.0):
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.capacity_factor = capacity_factor

        self.router = Router(d_model, n_experts, top_k)
        self.experts = nn.ModuleList([
            Expert(d_model, d_ff) for _ in range(n_experts)
        ])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, S, d_model)
        B, S, d = x.shape
        N = B * S
        x_flat = x.view(N, d)                                   # (N, d)

        dispatch_weights, aux_loss = self.router(x_flat)         # (N, n_expts), scalar
        _, top_k_indices = torch.topk(dispatch_weights, self.top_k, dim=-1)

        # 容量计算
        capacity = int(N / self.n_experts * self.capacity_factor) + 1

        outputs = torch.zeros_like(x_flat)                       # (N, d)

        for expert_idx in range(self.n_experts):
            # 哪些 token 被路由到这个 expert
            mask = (top_k_indices == expert_idx).any(dim=-1)     # (N,)
            selected = mask.nonzero(as_tuple=True)[0]            # 选中 token 的索引
            n_selected = selected.size(0)

            if n_selected == 0:
                continue

            # 容量截断（超过 capacity 的部分丢弃）
            if n_selected > capacity:
                selected = selected[:capacity]
                n_selected = capacity

            expert_out = self.experts[expert_idx](x_flat[selected])  # (n, d)
            # 乘以该 expert 的路由权重
            weight = dispatch_weights[selected, expert_idx].unsqueeze(-1)  # (n, 1)
            outputs.index_add_(0, selected, expert_out * weight)

        return outputs.view(B, S, d), aux_loss


# ============ Switch Transformer 变体 (k=1) ============

class SwitchRouter(nn.Module):
    """Switch Transformer 路由 — k=1，带负载均衡 loss"""
    def __init__(self, d_model: int, n_experts: int):
        super().__init__()
        self.n_experts = n_experts
        self.gate = nn.Linear(d_model, n_experts, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.gate(x)                                    # (N, n_experts)
        probs = F.softmax(logits, dim=-1)

        # 选最大概率的 expert
        weights, indices = torch.max(probs, dim=-1)              # (N,), (N,)

        # 构造 one-hot dispatch
        dispatch = F.one_hot(indices, num_classes=self.n_experts).float()  # (N, n_experts)
        # 乘以概率作为权重
        dispatch = dispatch * weights.unsqueeze(-1)

        # 负载均衡 loss（Switch: 鼓励均匀）
        # fraction of tokens routed to each expert
        fraction = dispatch.mean(dim=0)                          # (n_experts,)
        # average probability assigned to each expert
        prob_avg = probs.mean(dim=0)                             # (n_experts,)
        aux_loss = self.n_experts * (fraction * prob_avg).sum()

        return dispatch, indices, aux_loss


class SwitchMoELayer(nn.Module):
    """Switch Transformer — k=1 的 MoE"""
    def __init__(self, d_model: int, n_experts: int, d_ff: int | None = None, capacity_factor: float = 1.0):
        super().__init__()
        self.n_experts = n_experts
        self.capacity_factor = capacity_factor
        self.router = SwitchRouter(d_model, n_experts)
        self.experts = nn.ModuleList([
            Expert(d_model, d_ff) for _ in range(n_experts)
        ])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, S, d = x.shape
        N = B * S
        x_flat = x.view(N, d)

        dispatch, indices, aux_loss = self.router(x_flat)        # (N, n_expts), (N,), scalar
        capacity = int(N / self.n_experts * self.capacity_factor) + 1

        outputs = torch.zeros_like(x_flat)

        for expert_idx in range(self.n_experts):
            mask = indices == expert_idx
            selected = mask.nonzero(as_tuple=True)[0]

            if selected.size(0) == 0:
                continue
            if selected.size(0) > capacity:
                selected = selected[:capacity]

            weight = dispatch[selected, expert_idx].unsqueeze(-1)
            outputs.index_add_(0, selected,
                               self.experts[expert_idx](x_flat[selected]) * weight)

        return outputs.view(B, S, d), aux_loss


# ============ 测试 ============
if __name__ == "__main__":
    B, S, d = 2, 8, 64
    x = torch.randn(B, S, d)

    # MoE (top-k=2)
    moe = MoELayer(d, n_experts=4, top_k=2)
    out, loss = moe(x)
    print(f"MoE (k=2, 4 experts) out: {list(out.shape)}")
    print(f"负载均衡 loss: {loss.item():.4f}")

    # Switch Transformer (k=1)
    switch = SwitchMoELayer(d, n_experts=4)
    out, loss = switch(x)
    print(f"Switch (k=1, 4 experts) out: {list(out.shape)}")

    # 参数量对比
    ff_params = sum(p.numel() for p in Expert(d).parameters())
    moe_params = sum(p.numel() for p in moe.parameters())
    print(f"\n单个 FFN 参数量: {ff_params:,}")
    print(f"MoE (4 experts) 参数量: {moe_params:,}")
    print(f"实际前向 FLOPs 等价于: {moe.top_k} 个 expert")
    print(f"参数量倍数: ~{moe_params / ff_params:.1f}x")

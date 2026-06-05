"""
面试八股 · LoRA (Low-Rank Adaptation)

核心思想: 冻结预训练权重 W ∈ R^{d×k}，插入低秩分解 BA
            W + ΔW = W + BA,  B ∈ R^{d×r}, A ∈ R^{r×k},  r << min(d,k)

推理时:    BA 可以合并回 W（W_merged = W + BA），零额外延迟

面试追问:
  Q: LoRA 为什么有效？
     => 本质假设：预训练模型的任务相关变化在一个低秩子空间内
  Q: r 怎么选？大了会怎样？
     => 典型  4/8/16/32，r 过大会过拟合且失去低秩优势
  Q: 为什么不直接 fine-tune 部分层？
     => LoRA 不改原始权重，多任务部署只需存 BA，切换零成本
  Q: scaling alpha 是什么？
     => output = Wx + (alpha/r) * BAx，alpha 控制 ΔW 的更新幅度

易错点:
  - dropout 加在 BAx 上，不是加在输入 x 上
  - 初始化：A 用 Kaiming uniform，B 用 zeros（初始 ΔW=0）
  - merge/unmerge 注意 requires_grad 状态
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALayer(nn.Module):
    """单个 LoRA 低秩适配层

    Args:
        in_dim: 输入维度
        out_dim: 输出维度
        r: 秩 (rank)
        alpha: 缩放系数，默认用 r 相同的值
        dropout: dropout 概率
    """
    def __init__(self, in_dim: int, out_dim: int, r: int = 8, alpha: int | None = None, dropout: float = 0.0):
        super().__init__()
        assert r > 0, "rank 必须 > 0"
        self.r = r
        self.alpha = alpha if alpha is not None else r
        self.scaling = self.alpha / r

        self.A = nn.Parameter(torch.randn(r, in_dim) * 0.01)       # (r, in_dim)
        self.B = nn.Parameter(torch.zeros(out_dim, r))              # (out_dim, r)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """返回 ΔWx = BAx，形状与 Wx 相同"""
        return self.dropout(x @ self.A.T) @ self.B.T  # (..., out_dim)


class LinearWithLoRA(nn.Module):
    """将 LoRA 应用到一个 Linear 层上

    训练时: y = Wx + BAx
    推理时: W_merged = W + BA, y = W_merged * x (通过 merge() / unmerge())
    """
    def __init__(self, in_dim: int, out_dim: int, r: int = 8, alpha: int | None = None, dropout: float = 0.0, bias: bool = True):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=bias)
        self.lora = LoRALayer(in_dim, out_dim, r, alpha, dropout)
        # 冻结原权重
        self.linear.weight.requires_grad = False
        if self.linear.bias is not None:
            self.linear.bias.requires_grad = False
        self.merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.merged:
            return F.linear(x, self.W_merged, self.linear.bias)
        return self.linear(x) + self.lora(x)

    @torch.no_grad()
    def merge(self):
        """将 BA 合并回 W（推理时用）"""
        if self.merged:
            return
        self.W_merged = self.linear.weight + self.lora.B @ self.lora.A  # (out_dim, in_dim)
        self.merged = True

    @torch.no_grad()
    def unmerge(self):
        """恢复原始 W（继续训练时用）"""
        self.merged = False


# ============ 应用 LoRA 到模型 ============

def apply_lora(model: nn.Module, target_modules: list[str], r: int = 8, alpha: int | None = None, dropout: float = 0.0):
    """将模型中指定名称的 Linear 替换为 LinearWithLoRA

    Args:
        model: 要适配的模型
        target_modules: 模块名列表（如 ["q_proj", "v_proj"]）
        r, alpha, dropout: LoRA 参数

    Returns:
        替换后的模型，以及新增的可训练参数量

    用法:
        model = apply_lora(model, ["q_proj", "v_proj"], r=8)
        # 只有 LoRA 参数需要梯度
        optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)
    """
    total_lora_params = 0
    for name, child in model.named_modules():
        if any(target in name for target in target_modules):
            if isinstance(child, nn.Linear):
                parent = _get_parent(model, name)
                child_name = name.split(".")[-1]
                lora_linear = LinearWithLoRA(
                    child.in_features, child.out_features, r, alpha, dropout,
                    bias=child.bias is not None,
                )
                # 复制原权重
                lora_linear.linear.weight.data = child.weight.data
                if child.bias is not None:
                    lora_linear.linear.bias.data = child.bias.data
                setattr(parent, child_name, lora_linear)
                total_lora_params += 2 * r * child.in_features  # B + A
    return model, total_lora_params


def _get_parent(model: nn.Module, name: str):
    """根据名称找到父模块"""
    parts = name.split(".")
    parent = model
    for p in parts[:-1]:
        parent = getattr(parent, p)
    return parent


# ============ DoRA (Weight-Decomposed Low-Rank Adaptation) ============

class DoRALayer(nn.Module):
    """DoRA: LoRA + 权重分解 (magnitude + direction)

    W = m * (W_0 + BA) / ||W_0 + BA||_c

    核心: 把权重分解为 magnitude (标量) 和 direction (单位向量)
         只对 direction 做低秩适配，magnitude 也单独训练

    论文: DoRA (Liu et al., 2024): https://arxiv.org/abs/2402.09353
    面试: "DoRA 相比 LoRA 好在哪？" -> 解耦大小和方向，学习更稳定
    """
    def __init__(self, in_dim: int, out_dim: int, r: int = 8, alpha: float = 1.0, dropout: float = 0.0):
        super().__init__()
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

        # LoRA: BA = B(r×in) @ A(in×r)
        self.lora_A = nn.Parameter(torch.randn(r, in_dim) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(out_dim, r))

        # Magnitude vector (初始化为 ||W|| column-wise)
        self.magnitude = nn.Parameter(torch.ones(out_dim, 1))

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (..., in_dim)
            weight: (out_dim, in_dim) 原始冻结权重

        Returns: (..., out_dim)
        """
        delta_w = self.lora_B @ self.lora_A  # (out_dim, in_dim)
        w_prime = weight + self.scaling * delta_w  # (out_dim, in_dim)

        # 列归一化 -> direction
        w_norm = w_prime.norm(p=2, dim=1, keepdim=True)  # (out_dim, 1)
        direction = w_prime / (w_norm + 1e-8)

        # magnitude * direction
        w_dora = self.magnitude * direction  # (out_dim, in_dim)
        return self.dropout(x @ w_dora.T)


# ============ LoRA 参数量速查 ============

def lora_param_count(in_dim: int, out_dim: int, r: int) -> int:
    """LoRA 增加的参数量"""
    return r * (in_dim + out_dim)


# ============ 测试 ============
if __name__ == "__main__":
    # 单个 LoRA 层测试
    lora = LinearWithLoRA(64, 128, r=8)
    x = torch.randn(2, 64)
    out = lora(x)
    print(f"LoRA forward: {list(out.shape)}")
    print(f"LoRA 参数量: {lora_param_count(64, 128, 8)}  (BA: {8 * 64} + {8 * 128})")

    # merge/unmerge 测试
    out_before = lora(x)
    lora.merge()
    out_merged = lora(x)
    lora.unmerge()
    out_after = lora(x)
    print(f"merge 前后一致: {torch.allclose(out_before, out_merged)}")
    print(f"unmerge 后恢复: {torch.allclose(out_before, out_after)}")

    # 应用 LoRA 到模型
    dummy = nn.ModuleDict({
        "q_proj": nn.Linear(64, 64),
        "k_proj": nn.Linear(64, 64),
        "v_proj": nn.Linear(64, 64),
        "o_proj": nn.Linear(64, 64),
    })
    model, added = apply_lora(dummy, ["q_proj", "v_proj"], r=4)
    print(f"\n应用 LoRA 到 q_proj, v_proj: 新增 {added} 参数")
    print(f"总参数量: {sum(p.numel() for p in model.parameters())}")
    lora_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"可训练参数量: {lora_params}  (只 % 中的 LoRA 参数)")

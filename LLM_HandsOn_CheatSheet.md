# 大模型面试常见手撕算法题汇总

> 持续更新 · 每个实现都有完整可运行的 PyTorch 代码 → [hands_on/](hands_on/)

---

## 目录

所有代码见 [hands_on/](hands_on/) 目录，每个文件可直接 `python hands_on/<name>.py` 运行。

---

## 1. 多头自注意力 (Multi-Head Self-Attention)

**面试频率**: ⭐⭐⭐⭐⭐（必考）  **代码**: [attention.py](hands_on/attention.py)

**核心公式**: `Attention(Q, K, V) = softmax(Q@K^T / sqrt(d_k)) @ V`

**维度流转**: `(B,S,H) → Linear → split heads → (B,nh,S,hd) → Q@K^T → (B,nh,S,S) → @V → (B,nh,S,hd) → concat → (B,S,H) → Wo`

**易错点**:
- 缩放因子是 `sqrt(head_dim)` 不是 `sqrt(hidden_size)`
- transpose(1,2) 后必须 `contiguous()` 再 `view()`
- split/merge 时的维度顺序：(B, S, nh, hd) ↔ (B, nh, S, hd)

---

## 2. Transformer Encoder Block

**面试频率**: ⭐⭐⭐⭐⭐  **代码**: [transformer_block.py](hands_on/transformer_block.py)

**结构**: `x → LN → MHA → +res → LN → FFN → +res`

**考点**: Pre-LN vs Post-LN（Pre-LN 训练稳定，GPT/LLaMA 都用）、残差连接缓解梯度消失

---

## 3. Transformer Decoder Block

**面试频率**: ⭐⭐⭐⭐  **代码**: [transformer_block.py](hands_on/transformer_block.py)

比 Encoder 多 **Cross-Attention**（Q 来自 Decoder，K/V 来自 Encoder）+ Causal Mask

---

## 4. RoPE 旋转位置编码

**面试频率**: ⭐⭐⭐⭐  **代码**: [positional_encoding.py](hands_on/positional_encoding.py)

**核心思想**: 对 Q/K 按 2D 配对施加旋转，使 `Q_i·K_j` 仅依赖相对位置 (i-j)。将最后维度视为复数，乘以 `e^{imθ}` 实现旋转。

**追问**: 为什么只对 Q/K 不对 V？（V 不参与位置相关内积）

---

## 5. Layer Normalization / RMS Norm

**面试频率**: ⭐⭐⭐⭐⭐  **代码**: [normalization.py](hands_on/normalization.py)

| | LayerNorm | RMSNorm |
|---|---|---|
| 公式 | `γ·(x-μ)/√(σ²+ε) + β` | `w·x/√(mean(x²)+ε)` |
| 参数 | γ + β (2d) | w (d) |
| 使用者 | BERT/GPT-2 | LLaMA 全系列 |
| 速度 | 基准 | 快 ~10% |

**追问**: RMSNorm 为什么可去掉均值？（实验证明几乎无损）

---

## 6. GELU / SwiGLU 激活函数

**面试频率**: ⭐⭐⭐  **代码**: [activations.py](hands_on/activations.py)

| 激活函数 | 公式 | 使用者 |
|---|---|---|
| ReLU | `max(0, x)` | Transformer 原版 |
| GELU | `0.5x(1+tanh(√(2/π)(x+0.044715x³)))` | GPT-2/BERT |
| SiLU | `x·σ(x)` | LLaMA gate |
| Softmax | `exp(x_i)/Σexp(x_j)` | 输出层 |
| SwiGLU | `SiLU(xWg) ⊙ (xWu) @ Wd` | LLaMA FFN |

**追问**: GELU vs ReLU（0 附近可微，负区间保留梯度）；SwiGLU vs 标准 FFN（多一个 gate，同等参数量 hidden 缩到 8/3）

---

## 7. 交叉熵损失 (Cross-Entropy Loss)

**面试频率**: ⭐⭐⭐⭐  **代码**: [loss.py](hands_on/loss.py)

**核心**: `Loss = -log(softmax(z)[y]) = -z_y + log(Σexp(z_j))`

**关键**: 减 max_logits 防溢出；梯度 `∂L/∂z_i = softmax(z)_i - [i==y]`；ignore_index 屏蔽 padding

---

## 8. KV Cache（推理加速）

**面试频率**: ⭐⭐⭐⭐  **代码**: [kv_cache.py](hands_on/kv_cache.py)

**核心**: 自回归时已生成 token 的 K/V 缓存直接拼接，计算量从 O(S²) → O(S)

**追问**: 为什么 V 也要缓存？（softmax(QK^T) 每步不同，V 的加权和必须全量重算）

---

## 9. Top-K / Top-P 采样

**面试频率**: ⭐⭐⭐  **代码**: [sampling.py](hands_on/sampling.py)

- **Top-K**: 取概率最高的 k 个 → 重新归一化 → 采样
- **Top-P**: 按概率降序，保留累积 ≤ p 的 token
- **Temperature**: `logits / T`，T→0 贪婪，T→∞ 均匀

**易错点**: Top-P mask 第一个不 mask（至少保留一个 token）

---

## 10. Sinusoidal 位置编码

**面试频率**: ⭐⭐⭐  **代码**: [positional_encoding.py](hands_on/positional_encoding.py)

- 偶数维: `sin(pos / 10000^(2i/d))`
- 奇数维: `cos(pos / 10000^(2i/d))`
- `div_term` 用 `exp(-log(10000)/d * arange)` 实现（等价且稳定）

---

## 11. 完整 GPT-2 风格 Decoder-only 模型

**面试频率**: ⭐⭐⭐  **代码**: [minigpt.py](hands_on/minigpt.py)

**结构**: TokenEmb + PosEmb → N×DecoderBlock (Pre-LN) → Final LN → LM Head

**考点**: Weight Tying（emb 和 lm_head 共享参数）、causal mask 生成

---

## 12. LoRA 低秩适配

**面试频率**: ⭐⭐⭐⭐  **代码**: [lora.py](hands_on/lora.py)

**核心**: `W + ΔW = W + BA`，B∈R^(d×r)，A∈R^(r×k)，r≪min(d,k)

**关键操作**: 训练时 `y=Wx+BAx`；推理时 merge → `W_merged = W+BA`；多任务切换只需换一组 BA

**追问**: rank 怎么选？（典型 4/8/16/32）、初始化为什么 B=0 A=Kaiming？（初始 ΔW=0）

---

## 13. MoE 混合专家

**面试频率**: ⭐⭐⭐  **代码**: [moe.py](hands_on/moe.py)

**核心**: N 个 FFN 专家 + 门控路由，每 token 只激活 top-k 个。FLOPs 不变，参数量翻 N 倍。

| 变体 | k | 特点 |
|---|---|---|
| Switch Transformer | 1 | 每次只路由到 1 个专家 |
| DeepSeek MoE | 2 | 细粒度专家 + 共享专家 |

**易错点**: 训练加噪声防路由 collapse、负载均衡 loss 系数需要调

---

## 14. 参数量 / 显存 / FLOPs 估算

**面试频率**: ⭐⭐⭐  **代码**: [param_est.py](hands_on/param_est.py)

```
Attention (MHA):   4d²                 每层
FFN (ReLU):        2d·d_ff             每层
FFN (SwiGLU):      3d·d_ff             每层
KV Cache:          2 × L × B × S × d × bytes
训练显存 (Adam):   参数(fp16) + 梯度(fp16) + m(fp32) + v(fp32) + 激活
Attention FLOPs:   4BSd² + 2BS²d
FFN FLOPs:         2BSd·d_ff
```

**易错点**: 训练显存容易漏算优化器状态；KV Cache 区分 bytes vs elements

---

## 15. 高频考点速记表

| 知识点 | 频率 | 关键易错点 |
|--------|------|-----------|
| Multi-Head Attention | ⭐⭐⭐⭐⭐ | transpose 维度、缩放因子、`contiguous()` |
| LayerNorm / RMSNorm | ⭐⭐⭐⭐⭐ | `unbiased=False`、RMSNorm 没有 beta |
| KV Cache | ⭐⭐⭐⭐ | 拼接方向、cache 更新时机 |
| RoPE | ⭐⭐⭐⭐ | 复数乘法的 view 操作 |
| Cross-Entropy | ⭐⭐⭐⭐ | 数值稳定性 (减 max)、ignore_index |
| LoRA | ⭐⭐⭐⭐ | rank 选择、merge/unmerge、init B=0 A=Kaiming |
| GELU / SwiGLU | ⭐⭐⭐ | GELU tanh 近似、SwiGLU 的 gate 机制 |
| Top-K / Top-P | ⭐⭐⭐ | mask 写法、至少保留一个 token |
| MoE | ⭐⭐⭐ | top-k 路由、负载均衡 loss、Switch vs DeepSeek |
| MQA / GQA | ⭐⭐⭐ | 多 Q head 共享 K/V（参数量和 KV Cache 节省）|
| Param / 显存 / FLOPs | ⭐⭐⭐ | 4d²、2BS²d、Adam 两个 fp32 状态 |
| Flash Attention | ⭐⭐ | 分块 + recompute 减少 HBM 访问 |
| Weight Tying | ⭐ | emb 和 lm_head 共享参数 |

---

## 附录：面试 tips

1. **先画图再说代码** — MHA 画 QKV → split → matmul → softmax → concat → output
2. **关注 shape 变化** — 每一步标注 tensor shape，面试官最看重
3. **数值稳定性** — softmax/exp 前减 max，是加分项
4. **命名规范** — `B, S, H, nh, hd` 比 `dim1, dim2` 专业
5. **手写注意** — `transpose` vs `permute`、`view` vs `reshape` 的区别

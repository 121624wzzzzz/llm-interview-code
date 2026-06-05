# PyTorch 常用 API 参考手册

> 面向 LLM 手撕代码场景，覆盖 `hands_on/` 中实际使用的所有 PyTorch API。
> 每个函数附带签名、说明、示例，以及与 NumPy 的对照。

---

## 目录

- [1. 核心数据结构](#1-核心数据结构)
- [2. 模型构建 (nn.Module)](#2-模型构建-nnmodule)
- [3. 常用网络层 (nn.Layer)](#3-常用网络层-nnlayer)
- [4. 张量创建](#4-张量创建)
- [5. 张量操作（维度变换）](#5-张量操作维度变换)
- [6. 张量操作（索引与切片）](#6-张量操作索引与切片)
- [7. 数学运算](#7-数学运算)
- [8. 归约操作](#8-归约操作)
- [9. 激活函数](#9-激活函数)
- [10. 损失函数](#10-损失函数)
- [11. 函数式 API (torch.nn.functional)](#11-函数式-api-torchnnfunctional)
- [12. 上下文管理器](#12-上下文管理器)
- [13. 初始化与随机数](#13-初始化与随机数)
- [14. 面试高频易错点](#14-面试高频易错点)
- [15. LLM 代码中的维度命名约定](#15-llm-代码中的维度命名约定)

---

## 1. 核心数据结构

### `torch.Tensor`
```python
# PyTorch 的核心：多维数组，类似 NumPy 的 ndarray，但可在 GPU 上运行
x = torch.tensor([1, 2, 3])           # 从 Python 列表创建
x = torch.tensor([1, 2, 3], device='cuda')  # 放到 GPU
x = torch.tensor([1, 2, 3], dtype=torch.float16)  # fp16
```
[官方文档](https://pytorch.org/docs/stable/tensors.html)

### `nn.Parameter`
```python
# Tensor 的子类，被 nn.Module 自动追踪为可训练参数
w = nn.Parameter(torch.randn(64, 64))
# 与普通 Tensor 的区别：会自动出现在 model.parameters() 中
```
**面试要点**：`nn.Parameter` 是 Tensor 的包装，唯一区别是 `requires_grad=True` 默认开启且被 Module 追踪。

### Tensor 常用属性与方法
```python
x = torch.randn(2, 4, 64)

# --- 形状相关 ---
x.shape          # torch.Size([2, 4, 64])
x.size()         # 同 .shape，可传参: x.size(0) → 2
x.dim()          # 维度数: 3
x.numel()        # 元素总数: 512

# --- 设备与类型 ---
x.device         # device(type='cpu') 或 device(type='cuda', index=0)
x.dtype          # torch.float32
x.to('cuda')     # 移动到 GPU
x.float()        # 转 float32
x.half()         # 转 float16 (fp16)
x.int()          # 转 int32
x.long()         # 转 int64

# --- autograd 相关 ---
x.requires_grad  # 是否需要梯度（bool）
x.grad           # 梯度张量（反向传播后才有值）
x.item()         # 标量张量 → Python float
x.data           # 绕过 autograd 直接访问底层 tensor（慎用）
x.detach()       # 从计算图分离，返回不需要梯度的副本

# --- 其他常用 ---
x.abs()          # 逐元素绝对值
x.t()            # 2D tensor 转置（等价于 .transpose(0,1)）
x.round()        # 四舍五入
x.nonzero()      # 返回非零元素的索引
x.clone()        # 深拷贝
```
**面试要点**：
- `.item()` 用于取出 loss 的 Python 值（log 或打印），但会打断计算图
- `.data` 可以绕过 autograd，但推荐用 `.detach()` 代替
- `.t()` 仅对 2D tensor 有效，多维请用 `.transpose()`

---

## 2. 模型构建 (nn.Module)

### `nn.Module`
```python
import torch.nn as nn

class MyModel(nn.Module):
    def __init__(self):
        super().__init__()        # 必须调用！
        self.linear = nn.Linear(64, 10)

    def forward(self, x):         # 必须实现 forward
        return self.linear(x)

model = MyModel()
model.train()   # 训练模式（启用 dropout/batchnorm）
model.eval()    # 推理模式
```
**关键方法**：
| 方法 | 说明 |
|------|------|
| `model.parameters()` | 返回所有可训练参数 |
| `model.named_parameters()` | 返回 (name, param) 对 |
| `model.to(device)` | 移动到 GPU/CPU |
| `model.train()` / `model.eval()` | 切换训练/推理模式 |
| `model.state_dict()` | 获取参数字典（保存 checkpoint 用） |
| `model.load_state_dict(d)` | 加载参数字典 |

### `nn.ModuleList`
```python
# 类似 Python list，但会将子模块注册到 parameters() 中
self.layers = nn.ModuleList([DecoderLayer(...) for _ in range(12)])
```
**面试要点**：必须用 `nn.ModuleList` 而不是 Python `list`，否则子模块的 parameters 不会被追踪。

### `nn.ModuleDict`
```python
# 类似 Python dict，会注册子模块
self.experts = nn.ModuleDict({'e0': Expert(), 'e1': Expert()})
```

---

## 3. 常用网络层 (nn.Layer)

### `nn.Linear` ⭐⭐⭐⭐⭐
```python
layer = nn.Linear(in_features, out_features, bias=True)
# 数学: y = x @ W^T + b
# W 形状: (out_features, in_features) — 注意是转置的！
```
**面试要点**：参数量 = `in_features × out_features + out_features`（含 bias）。

### `nn.Embedding` ⭐⭐⭐⭐
```python
emb = nn.Embedding(num_embeddings, embedding_dim)
# 本质：一个查找表，把整数索引映射为稠密向量
x = emb(input_ids)  # input_ids: (B, S) → output: (B, S, d)
```

### `nn.LayerNorm` ⭐⭐⭐⭐⭐
```python
ln = nn.LayerNorm(normalized_shape, eps=1e-5)
# 对最后一维做归一化：(x - mean) / sqrt(var + eps) * gamma + beta
```
**面试要点**：`normalized_shape` 通常是 `hidden_size`（整数），对最后一维做归一化。

### `nn.Dropout`
```python
drop = nn.Dropout(p=0.1)
# 训练时随机置零 p 比例的元素，推理时自动关闭
```

### `nn.Identity`
```python
# "什么都不做"层，占位用
layer = nn.Identity()  # forward(x) → x
```

### `nn.GELU`
```python
act = nn.GELU(approximate='tanh')  # GPT-2/BERT 风格
```

---

## 4. 张量创建

| 函数 | 说明 | 示例 |
|------|------|------|
| `torch.randn(*size)` | 标准正态分布 N(0,1) | `torch.randn(2, 4, 64)` |
| `torch.zeros(*size)` | 全零 | `torch.zeros(2, 3)` |
| `torch.ones(*size)` | 全一 | `torch.ones(4)` |
| `torch.arange(start, end, step)` | 等差序列 | `torch.arange(0, 10, 2)` |
| `torch.linspace(start, end, steps)` | 等分序列 | `torch.linspace(0, 1, 100)` |
| `torch.randint(low, high, size)` | 整数均匀分布 | `torch.randint(0, 1000, (2, 16))` |
| `torch.full(size, value)` | 填充常量 | `torch.full((2, 3), -1e9)` |
| `torch.tensor(data)` | 从 Python 对象创建 | `torch.tensor([1,2,3])` |
| `x.new_zeros(*size)` | 继承 dtype/device 的全零 | `x.new_zeros(4, 8)` |

**`_like` 族**（继承形状 + dtype + device）：
```python
torch.zeros_like(x)   # 形状同 x 的全零张量
torch.ones_like(x)
torch.randn_like(x)
torch.full_like(x, -1e9)
```

---

## 5. 张量操作（维度变换）

> LLM 代码中的维度流转非常频繁，这些是最高频的操作。

### `view` / `reshape` ⭐⭐⭐⭐⭐
```python
x = torch.randn(2, 4, 64)           # (B, S, H)
x = x.view(2, 4, 4, 16)             # (B, S, nh, hd) — 重新解释形状，不拷贝数据
x = x.reshape(2, 4, 64)             # 类似 view，但在不连续时可能拷贝

# view 要求张量在内存中连续，不满足时会报错
# reshape 更宽容，会自动处理
```

### `transpose` ⭐⭐⭐⭐⭐
```python
x = torch.randn(2, 4, 4, 16)        # (B, S, nh, hd)
x = x.transpose(1, 2)               # (B, nh, S, hd) — 交换 dim1 和 dim2
```
**面试易错**：`transpose` 不改变数据在内存中的顺序（只改 stride），所以之后必须 `.contiguous()` 才能 `view`。

### `permute`
```python
# transpose 的通用版，可以重排任意多个维度
x = x.permute(0, 2, 1, 3)           # 等价于 transpose(1, 2)
```

### `unsqueeze` / `squeeze`
```python
x = torch.randn(4, 64)              # (S, H)
x = x.unsqueeze(0)                   # (1, S, H) — 在第 0 维前插入一维
x = x.squeeze(0)                     # (S, H) — 移除大小为 1 的维度
x = x.unsqueeze(-1)                  # (S, H, 1) — 在最后插入一维
```

### `contiguous` ⭐⭐⭐⭐⭐
```python
# 确保张量在内存中连续排列（transpose/permute 后必须调用才能 view）
x = x.transpose(1, 2).contiguous().view(B, nh, S, hd)
```
**面试要点**：`transpose(1,2)` 后必须 `contiguous()` 再 `view()`，这是高频坑点。

### `cat` / `stack`
```python
torch.cat([x, y], dim=-1)            # 沿 dim 拼接，不增加新维度
torch.stack([x, y], dim=0)           # 沿 dim 堆叠，增加新维度
```

### `expand`
```python
x = torch.randn(1, 64)              # (1, H)
x = x.expand(4, 64)                  # (4, H) — 广播，不拷贝数据
```

### `repeat` / `repeat_interleave` ⭐⭐⭐
```python
# repeat: 整体复制，按各维度倍数复制
x = torch.randn(2, 4)               # (2, 4)
x.repeat(1, 3)                       # (2, 12) — dim1 不变，dim2 复制 3 次

# repeat_interleave: 逐元素交织复制，沿指定维度
x = torch.tensor([[1,2],[3,4]])     # (2, 2)
x.repeat_interleave(3, dim=1)        # (2, 6)
# tensor([[1,1,1,2,2,2],
#         [3,3,3,4,4,4]])

# GQA (分组查询注意力) 中的典型用法：
# K/V heads 数少，需复制以匹配 Q heads 数
kv = self.k(x).view(b, l, -1, self.d // self.qh).transpose(1, 2)  # (B, kh, S, hd)
kv = kv.repeat_interleave(self.qh // self.kh, dim=1)               # (B, qh, S, hd)
```
**面试要点**：
- `repeat` = 整体块复制，`repeat_interleave` = 逐元素交织复制
- GQA 中 K/V 的 head 数少于 Q，用 `repeat_interleave` 广播对齐
- 都不拷贝数据（返回 view），高效

---

## 6. 张量操作（索引与切片）

### `gather`
```python
# 沿指定维度按索引收集值
# 常用于从 logits 中取出 target 对应位置的概率
output = x.gather(dim, index)
# 例：从 (B, V) logits 中取 targets 位置的 log prob
log_probs = logits.gather(1, targets.unsqueeze(1))  # (B, 1)
```

### `scatter`
```python
# gather 的逆操作：按索引写入值
x.scatter(dim, index, src)
# 常用于 MoE 中将 expert 输出写回原位置
```

### `index_add`
```python
# 按索引累加值（类似 scatter_add，但更常用）
x.index_add(dim, index, source)
# 常用于 MoE 中汇总多个 expert 的输出
# 例：将 expert_1 和 expert_2 的输出按 token 索引加回
output.index_add(0, indices, expert_output)
```

### `nonzero`
```python
# 返回非零元素的索引，常用于获取 mask 中有效位置
indices = mask.nonzero(as_tuple=False)  # (N, ndim)
indices = mask.nonzero(as_tuple=True)   # 返回每维索引的 tuple，方便广播
```

### `masked_fill`
```python
# 按 mask 填充值，常用于因果遮罩
x = x.masked_fill(mask == 0, float('-inf'))  # 将 mask=0 的位置填 -inf
```

### `where`
```python
torch.where(condition, x, y)  # condition 为 True 取 x，否则取 y
```

---

## 7. 数学运算

| 操作 | 说明 | LLM 中的用途 |
|------|------|-------------|
| `torch.matmul(a, b)` 或 `a @ b` | 矩阵乘法 | Q@K^T、attn@V |
| `torch.bmm(a, b)` | 批量矩阵乘法 (B,*,*) | 批次 attention |
| `torch.outer(a, b)` | 外积 | 低秩分解 |
| `torch.exp(x)` | e^x | softmax |
| `torch.log(x)` | ln(x) | cross-entropy log |
| `torch.sqrt(x)` | √x | RMSNorm, attention scale |
| `torch.sin(x)` / `torch.cos(x)` | 三角函数 | RoPE / Sinusoidal PE |
| `torch.tanh(x)` | tanh | GELU 近似 |
| `torch.erf(x)` | 误差函数 | 精确 GELU |
| `torch.rsqrt(x)` | 1/√x | RMSNorm |
| `torch.sort(x, dim)` | 沿 dim 排序，返回 (values, indices) | Top-P 采样排序 |
| `torch.view_as_complex(x)` | 将最后一对实数视为复数 | RoPE 旋转 |
| `torch.view_as_real(x)` | 复数 → 实数对（逆操作） | RoPE 逆变换 |
| `torch.polar(abs, angle)` | 从极坐标创建复数 | RoPE 预计算 |

---

## 8. 归约操作

| 操作 | 说明 | 示例 |
|------|------|------|
| `x.sum(dim)` | 沿 dim 求和 | `x.sum(dim=-1)` |
| `x.mean(dim)` | 沿 dim 求均值 | `x.mean(dim=-1, keepdim=True)` |
| `x.max(dim)` | 返回 (values, indices) | `values, idx = x.max(dim=-1)` |
| `x.min(dim)` | 返回 (values, indices) | — |
| `torch.maximum(a, b)` | 逐元素取大值 | `torch.maximum(x, 0)` |
| `torch.topk(x, k)` | 返回最大的 k 个值及索引 | Top-K 采样 |
| `x.argmin(dim)` | 返回最小值的索引 | — |
| `x.cumsum(dim)` | 沿 dim 累积和 | Top-P 采样 |

**`keepdim` 参数**：设为 `True` 保留归约维度，避免广播出错。
```python
x.mean(-1, keepdim=True)  # (B, S) → (B, S, 1) 而非 (B, S)
```

---

## 9. 激活函数

| 函数 | 公式 | LLM 使用者 |
|------|------|-----------|
| `F.softmax(x, dim=-1)` | `exp(x)/Σexp(x)` | Attention 核心，最高频 |
| `F.gelu(x)` | `0.5x(1+tanh(√(2/π)(x+0.044715x³)))` | GPT-2/BERT FFN |
| `F.silu(x)` / `torch.silu(x)` | `x·σ(x)` | LLaMA gate / SwiGLU |
| `F.relu(x)` | `max(0, x)` | Transformer 原版 FFN（现在少用） |
| `F.log_softmax(x, dim=-1)` | `log(softmax(x))` | NLL Loss |
| `F.sigmoid(x)` / `torch.sigmoid(x)` | `1/(1+e^(-x))` | LSTM、门控机制 |
| `F.tanh(x)` | `(e^x-e^(-x))/(e^x+e^(-x))` | RNN（LLM 中极少用） |
| `F.softplus(x)` | `log(1+e^x)` | smooth ReLU（几乎不用） |

**面试要点**：GELU vs ReLU（0 附近可微，负区间保留梯度）；SwiGLU（多一个 gate，同等参数量 hidden 缩到 8/3）。

---

## 10. 损失函数

### `F.cross_entropy` ⭐⭐⭐⭐
```python
# 等价于 log_softmax + nll_loss
loss = F.cross_entropy(logits, targets, ignore_index=-100)
# logits: (B, V, ...) — 未归一化的分数
# targets: (B, ...) — 类别索引
# ignore_index: 忽略的标签值（padding 用）
```

**面试要点**：
- 输入是 **logits** 不是 softmax 后的概率
- 数值稳定技巧：内部会先减 max_logits 防溢出
- 梯度：`∂L/∂z = softmax(z) - one_hot(target)`

### `F.mse_loss`
```python
loss = F.mse_loss(pred, target)  # 均方误差
```

---

## 11. 函数式 API (torch.nn.functional)

> `F.xxx` 与 `nn.Xxx` 的区别：`F.xxx` 是无状态的纯函数，`nn.Xxx` 是有可学习参数的 Module。

| 函数 | 对应 Module | 说明 |
|------|------------|------|
| `F.linear(x, w, b)` | `nn.Linear` | `x@w.T + b` |
| `F.softmax(x, dim)` | — | softmax |
| `F.log_softmax(x, dim)` | — | log-softmax |
| `F.cross_entropy(x, t)` | `nn.CrossEntropyLoss` | CE loss |
| `F.gelu(x)` | `nn.GELU` | GELU 激活 |
| `F.silu(x)` | `nn.SiLU` | SiLU 激活 |
| `F.scaled_dot_product_attention(Q,K,V)` | — | PyTorch 2.0+ 内置 SDPA |
| `F.one_hot(x, num_classes)` | — | 转为 one-hot |
| `F.cosine_similarity(a, b)` | — | 余弦相似度 |
| `F.logsigmoid(x)` | — | `log(1/(1+e^(-x)))`，DPO loss 中用于 sigmoid 后的 log |
| `F.softplus(x)` | `nn.Softplus` | `log(1+e^x)`，smooth ReLU |

**`F.scaled_dot_product_attention` (PyTorch 2.0+)**：
```python
# 内置 Flash Attention，自动选择最优实现
out = F.scaled_dot_product_attention(Q, K, V, attn_mask=mask, is_causal=True)
```

---

## 12. 上下文管理器

### `torch.no_grad()` ⭐⭐⭐⭐⭐
```python
with torch.no_grad():
    output = model(x)  # 不计算梯度，节省显存
# 推理/生成时必须使用
```

### `torch.inference_mode()` (PyTorch 1.9+)
```python
with torch.inference_mode():   # 比 no_grad 更快，但禁止修改张量
    output = model(x)
```

---

## 13. 初始化与随机数

### `torch.manual_seed`
```python
torch.manual_seed(42)  # 固定随机种子，保证可复现
```

### `nn.init`
```python
nn.init.normal_(tensor, mean=0.0, std=0.02)   # 正态分布初始化（GPT-2 用）
nn.init.zeros_(tensor)                          # 全零初始化
nn.init.kaiming_uniform_(tensor)                # Kaiming 初始化（ReLU 网络）
nn.init.xavier_uniform_(tensor)                # Xavier 初始化（tanh 网络）
```
**面试要点**：LoRA 中 A 用 kaiming 初始化，B 用零初始化（保证初始 ΔW=0）。

### `torch.multinomial`
```python
# 按概率采样，用于文本生成
next_token = torch.multinomial(probs, num_samples=1)  # (V,) → (1,)
```

### `torch.allclose`
```python
# 检查两个张量是否近似相等（用于梯度验证）
torch.allclose(a, b, rtol=1e-5, atol=1e-8)
```

---

## 14. 面试高频易错点

### 1. `transpose` + `view` 报错
```python
# ❌ 错误
x = x.transpose(1, 2).view(B, -1, hd)  # RuntimeError!

# ✅ 正确
x = x.transpose(1, 2).contiguous().view(B, -1, hd)
```

### 2. `nn.Linear` 的权重形状
```python
nn.Linear(in_features, out_features)
# W: (out_features, in_features) 不是 (in_features, out_features)！
# y = x @ W^T + b
```

### 3. `softmax` 的 dim 参数
```python
# Attention: 对最后一维（head_dim）做 softmax
attn = F.softmax(scores, dim=-1)  # ✅
attn = F.softmax(scores, dim=2)   # 硬编码，不通用
```

### 4. `LayerNorm` vs `BatchNorm`
```python
# LayerNorm: 对最后一维归一化（NLP 标配）
nn.LayerNorm(hidden_size)         # 传入 int → 对最后一维

# BatchNorm: 对 batch 维归一化（CV 常用，NLP 不适用）
nn.BatchNorm1d(hidden_size)
```

### 5. `numel()` vs `nelement()`
```python
p.numel()  # ✅ 返回参数总数
```

### 6. `module.eval()` 忘记调用
```python
# ❌ 推理时不调用 eval()，dropout 仍然生效，输出不稳定
# ✅ 推理前必须
model.eval()
with torch.no_grad():
    output = model(x)
```

### 7. `nn.ModuleList` vs Python `list`
```python
# ❌ Python list — 子模块参数不会被 model.parameters() 追踪
self.layers = [DecoderLayer() for _ in range(12)]

# ✅ nn.ModuleList — 会被正确追踪
self.layers = nn.ModuleList([DecoderLayer() for _ in range(12)])
```

---

## 15. LLM 代码中的维度命名约定

LLM 代码中常见的单字母维度缩写：

| 符号 | 全称 | 含义 | 典型值 |
|------|------|------|--------|
| `B` | Batch | 批次大小 | 1 ~ 2048 |
| `S` / `T` | Sequence / Time | 序列长度 | 128 ~ 8192 |
| `H` / `d_model` | Hidden size | 隐藏维度 | 768 ~ 8192 |
| `V` | Vocab size | 词汇表大小 | 32000 ~ 128000 |
| `nh` / `n_heads` | Number of heads | 头数 | 12 ~ 128 |
| `hd` / `d_k` / `d_v` | Head dim | 每头维度 | 64 / 128 |
| `L` / `n_layers` | Number of layers | 层数 | 12 ~ 96 |
| `d_ff` / `H_ff` | FFN hidden | 前馈网络中间维度 | 4×H (ReLU) / 8/3×H (SwiGLU) |

典型维度流转（Multi-Head Attention）：
```
(B, S, H) → Linear → split heads → (B, nh, S, hd)
  → Q@K^T → (B, nh, S, S)
  → softmax → (B, nh, S, S)
  → @V → (B, nh, S, hd)
  → transpose + contiguous → (B, S, nh, hd)
  → view → (B, S, H)
  → Wo → (B, S, H)
```

---

> **参考**：[PyTorch 官方文档](https://pytorch.org/docs/stable/) · 本项目 `hands_on/` 全部代码

# 大模型面试手撕代码合集

面试八股风格，每段代码短小精悍、白板可写，附带面试追问和易错点。

## 模块

```text
hands_on/
├── attention.py               # 多头自注意力 (MHA / GQA / MQA / Cross-Attention)
├── normalization.py            # LayerNorm / RMSNorm
├── positional_encoding.py      # Sinusoidal / RoPE / ALiBi / YaRN / NTK-Aware
├── loss.py                     # Cross-Entropy 从零实现
├── sampling.py                 # Top-K / Top-P 采样
├── activations.py              # ReLU/GELU/SiLU/SwiGLU 等激活函数
├── transformer_block.py        # Encoder / Decoder Block (Pre-LN)
├── kv_cache.py                 # KV Cache / PagedAttention / GQA-MQA 显存对比
├── flash_attention.py          # Flash Attention (tiling + online softmax)
├── lora.py                     # LoRA / DoRA 低秩适配
├── moe.py                      # MoE 混合专家 (Switch / Top-K Routing)
├── dpo.py                      # DPO 直接偏好优化
├── grpo.py                     # GRPO / PPO 策略优化
├── quantization.py             # INT8/INT4 量化 (对称/P-C/AWQ/GPTQ概念)
├── bpe_tokenizer.py            # BPE 分词器 (训练/编码/解码)
├── param_est.py                # 参数量 / 显存 / FLOPs 估算
├── mfu.py                      # MFU (Model FLOPs Utilization) GPU 利用效率
├── minigpt.py                  # 完整 MiniGPT (训练 + 自回归生成)
└── __init__.py
```

每个文件直接运行: `python hands_on/attention.py`
使用环境: `/d/DevTools/anaconda3/envs/mycvwork/` (PyTorch 2.5.1 + CUDA 12.1)

## 模块速查

| 模块 | 面试频率 | 核心考点 |
|------|---------|---------|
| attention.py | ⭐⭐⭐⭐⭐ | transpose/split/merge 维度流转、GQA/MQA 差别、Cross-Attention |
| normalization.py | ⭐⭐⭐⭐⭐ | RMSNorm 去掉均值、unbiased=False |
| flash_attention.py | ⭐⭐⭐ | online softmax incremental update、tiling 原理 |
| positional_encoding.py | ⭐⭐⭐⭐ | RoPE vs ALiBi vs YaRN、外推方法对比 |
| transformer_block.py | ⭐⭐⭐⭐⭐ | Pre-LN vs Post-LN、Decoder Cross-Attn 的 Q/K/V 来源 |
| kv_cache.py | ⭐⭐⭐⭐ | PagedAttention 分页原理、GQA MQA 对 cache 的节省 |
| loss.py | ⭐⭐⭐⭐ | 数值稳定性(减max)、梯度推导、ignore_index |
| sampling.py | ⭐⭐⭐ | Top-P 至少保留一个 token、temperature 效应 |
| activations.py | ⭐⭐⭐ | SwiGLU 的 gate 机制、GELU tanh 近似 |
| lora.py | ⭐⭐⭐⭐ | rank 选择、merge/unmerge、B=0 A=Kaiming 初始化、DoRA |
| moe.py | ⭐⭐⭐ | top-k 路由、负载均衡 loss、Switch vs DeepSeek |
| dpo.py | ⭐⭐⭐⭐ | DPO vs RLHF 对比、beta KL 惩罚系数 |
| grpo.py | ⭐⭐⭐ | GRPO vs PPO、group 相对 advantage、去掉 Critic |
| quantization.py | ⭐⭐⭐ | 对称量化、per-channel vs per-tensor、AWQ salient channel |
| bpe_tokenizer.py | ⭐⭐⭐⭐ | BPE vs WordPiece vs Unigram、统计-合并-编解码 |
| param_est.py | ⭐⭐⭐ | 4d²、2BS²d、Adam 两个 fp32 状态、KV Cache 显存 |
| mfu.py | ⭐⭐ | MFU 公式、GPU 峰值 FLOPs、PaLM Appendix B |
| minigpt.py | ⭐⭐⭐ | Weight Tying、causal mask、自回归生成 |

## 推荐的开源面试项目

### 面试手撕代码

| 项目 | 特点 |
| --- | --- |
| [MxcYixuan/AI-Interview-Code](https://github.com/MxcYixuan/AI-Interview-Code) | Self-Attention 四重境界 / MHA / GQA / Decoder / LoRA / AUC，配视频解析 |
| [bbruceyuan/AI-Interview-Code](https://github.com/bbruceyuan/AI-Interview-Code) | 从 Self-Attention 到完整 Decoder，带参数计算和显存估算 |
| [ch3nboyu/Transformer-interview](https://github.com/ch3nboyu/Transformer-interview) | Transformer 八股文 + 代码实现 |
| [nirex0/transformer-architecture](https://github.com/nirex0/transformer-architecture) | 忠实原论文的单文件实现，注释详尽 |

### 面经 + 八股文

| 项目 | 特点 |
| --- | --- |
| [laoshan-song/Awesome-LLM-Interview](https://github.com/laoshan-song/Awesome-LLM-Interview) | LLM 面试知识点精华：Transformer / RLHF / DPO / LoRA / KV Cache / MoE / 分布式 |
| [Junvate/LLM-Algorithm-Intern-Guide](https://github.com/Junvate/LLM-Algorithm-Intern-Guide) | 2026 届大模型算法岗面经，DeepSeek/Qwen 报告解析 + 手撕 PPO/RoPE/Transformer |

### 系统学习

| 项目 | 特点 |
| --- | --- |
| [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) | 极简 GPT，model.py ~300 行，理解架构的最佳起点 |
| [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) | 章节式系统学习，tokenization 到 RLHF 全覆盖 |

## 学习路径

1. **短时间刷面经** -> laoshan-song/Awesome-LLM-Interview
2. **手撕代码专项** -> bbruceyuan/AI-Interview-Code + 本项目 hands_on/
3. **系统深入** -> rasbt/LLMs-from-scratch + karpathy/nanoGPT

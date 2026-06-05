"""完整 MiniGPT — 小型 Decoder-only 语言模型

结构 (GPT-2 风格):
    Token Embedding + Position Embedding
    → N × Transformer Decoder Layer (Pre-LN, Causal Attention)
    → Final LayerNorm → LM Head (vocab projection)

对比 nanoGPT: ~300 行，本实现 ~100 行，面试手撕友好
"""

import os, sys
if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F

from hands_on.core.attention import MultiHeadAttention
from hands_on.core.transformer_block import FFN


class DecoderLayer(nn.Module):
    """单个 Decoder 层 — 白板可写"""
    def __init__(self, hidden_size, num_heads, ffn_size=None, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(hidden_size, num_heads)
        self.ffn = FFN(hidden_size, ffn_size)
        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.dropout(self.self_attn(self.norm1(x)))
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x


class MiniGPT(nn.Module):
    """GPT-2 风格 Decoder-only LM

    支持 Weight Tying、训练前向、自回归生成
    """
    def __init__(self, vocab_size=50257, hidden_size=768, num_heads=12,
                 num_layers=12, max_seq_len=1024, dropout=0.1):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, hidden_size)
        self.position_embedding = nn.Embedding(max_seq_len, hidden_size)
        self.layers = nn.ModuleList([
            DecoderLayer(hidden_size, num_heads, hidden_size * 4, dropout)
            for _ in range(num_layers)
        ])
        self.ln_f = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

        # Weight Tying（GPT-2 标配）
        self.lm_head.weight = self.token_embedding.weight
        self.max_seq_len = max_seq_len
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, input_ids):
        """返回 logits (B, S, V)"""
        B, S = input_ids.shape
        pos = torch.arange(S, device=input_ids.device).unsqueeze(0)
        x = self.token_embedding(input_ids) + self.position_embedding(pos)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(self.ln_f(x))

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens=100, temperature=1.0, top_k=50):
        """自回归生成"""
        from hands_on.inference.sampling import top_k as top_k_fn
        for _ in range(max_new_tokens):
            if input_ids.size(1) > self.max_seq_len:
                input_ids = input_ids[:, -self.max_seq_len:]
            logits = self(input_ids)[:, -1, :]
            next_token = top_k_fn(logits, k=top_k, t=temperature)
            input_ids = torch.cat([input_ids, next_token.unsqueeze(-1)], dim=1)
        return input_ids


if __name__ == "__main__":
    cfg = dict(vocab_size=1000, hidden_size=64, num_heads=4,
               num_layers=4, max_seq_len=128)
    model = MiniGPT(**cfg)
    print(f"参数量: {sum(p.numel() for p in model.parameters()):,}")

    # 训练前向
    x = torch.randint(0, cfg["vocab_size"], (2, 16))
    logits = model(x)
    print(f"前向 logits: {logits.shape}")  # (2, 16, 1000)

    # 自回归生成
    prompt = torch.randint(0, cfg["vocab_size"], (1, 4))
    out = model.generate(prompt, max_new_tokens=10)
    print(f"生成: {prompt.shape} -> {out.shape}  OK")

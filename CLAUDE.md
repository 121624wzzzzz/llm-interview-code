# CLAUDE.md

This is an LLM handwritten interview code collection.

## Project Overview

`hands_on/` — 18 PyTorch modules, each runnable standalone:

```text
hands_on/
├── core/          # attention, normalization, pos_encoding, activations, transformer_block
├── inference/     # kv_cache, flash_attention, sampling
├── training/      # loss, dpo, grpo
├── efficient/     # lora, moe, quantization
├── engineering/   # param_est, mfu
├── model/         # minigpt
└── tokenizer/     # bpe_tokenizer
```

## Running

```bash
python hands_on/core/attention.py    # any module, standalone
python hands_on/model/minigpt.py     # full MiniGPT demo
```

Python env: `d:\DevTools\anaconda3\envs\mycvwork` (PyTorch 2.5.1 + CUDA 12.1)

## Build / Test

No build system. Each `.py` file has a `if __name__ == "__main__"` block for self-demo.

## Code Style

- Dimension names: `B, S, H, nh, hd` (batch, seq_len, hidden_size, num_heads, head_dim)
- Each file targets ~100 lines, whiteboard-friendly
- All modules include: formula comment, interview follow-ups, common pitfalls

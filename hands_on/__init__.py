"""面试八股 · 大模型手撕代码合集

每个模块独立可运行，短小精悍、白板可写。
环境: /d/DevTools/anaconda3/envs/mycvwork/ (PyTorch 2.5.1 + CUDA 12.1)

参考仓库:
  - https://github.com/MxcYixuan/AI-Interview-Code
  - https://github.com/bbruceyuan/AI-Interview-Code
  - https://github.com/ch3nboyu/Transformer-interview
  - https://github.com/nirex0/transformer-architecture
  - https://github.com/karpathy/nanoGPT
  - https://github.com/rasbt/LLMs-from-scratch
  - https://github.com/laoshan-song/Awesome-LLM-Interview
"""

# --- core: attention ---
from .core.attention import (
    MultiHeadAttention, GroupedQueryAttention, MultiQueryAttention,
    scaled_dot_product_attention,
)

# --- core: normalization ---
from .core.normalization import LayerNorm, RMSNorm

# --- core: positional encoding ---
from .core.positional_encoding import (
    sinusoidal_pe, precompute_freqs_cis, apply_rope,
    apply_alibi, get_alibi_slopes,
    ntk_aware_freqs_cis, yarn_freqs_cis,
)

# --- training: loss ---
from .training.loss import cross_entropy_loss

# --- inference: sampling ---
from .inference.sampling import top_k, top_p

# --- core: activations ---
from .core.activations import gelu, silu, swiglu

# --- inference: flash attention ---
from .inference.flash_attention import (
    flash_attention_forward, standard_attention,
    online_softmax, estimate_flash_memory_savings,
)

# --- training: DPO ---
from .training.dpo import dpo_loss, dpo_loss_stable

# --- tokenizer: BPE ---
from .tokenizer.bpe_tokenizer import BPETokenizer, get_stats_v2 as get_stats, merge

# --- core: transformer blocks ---
from .core.transformer_block import FFN, SwiGLUFFN, EncoderBlock, DecoderBlock

# --- inference: KV cache ---
from .inference.kv_cache import kv_cache_demo, kv_cache_memory, PageTable

# --- efficient: MoE ---
from .efficient.moe import MoELayer, SwitchMoELayer, Expert

# --- efficient: LoRA ---
from .efficient.lora import LinearWithLoRA, apply_lora, DoRALayer

# --- engineering: param estimation ---
from .engineering.param_est import ModelConfig, total_parameters, estimate_training_memory, estimate_kv_cache_memory

# --- efficient: quantization ---
from .efficient.quantization import symmetric_quantize, symmetric_dequantize, per_channel_quantize, QuantizedLinear

# --- training: GRPO ---
from .training.grpo import compute_grpo_advantage, grpo_loss, ppo_loss

# --- engineering: MFU ---
from .engineering.mfu import compute_mfu, GPU_PEAK_FLOPS

# --- model: MiniGPT ---
from .model.minigpt import MiniGPT, DecoderLayer

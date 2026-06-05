"""
面试八股 · BPE (Byte-Pair Encoding) Tokenizer

核心: 迭代合并最高频的 token pair，直到满足 vocab_size
      训练: 统计所有 pair 频率 → 合并最高频 pair → 重复
      编码: 贪心匹配最长 token（或直接 apply merges）

BPE 三部曲:
  1. 初始化: 每个字符为一个 token，加特殊 token <|endoftext|>
  2. 训练:  统计所有相邻 pair 频率，合并最高频 pair
  3. 编码:  按 merge 顺序逐对合并

常见变体:
  - BPE (GPT-2):     字节级 BPE，不处理 raw bytes
  - BPE (GPT-4):     更激进的 regex pre-tokenization
  - WordPiece (BERT): 用 likelihood 而非 frequency 选 merge
  - Unigram (T5):    从大词表开始裁剪
  - SentencePiece:   统一处理所有语言（空格也编码）

面试追问:
  Q: BPE vs WordPiece 区别？
     => BPE 按频率合并，WordPiece 按 (p(pair)/p(a)/p(b)) 选最大化似然的 pair
  Q: BPE 为什么能处理未见过的词？
     => 子词级别，通过子词组合表示新词
  Q: BPE 的缺点？中文适用吗？
     => 中文无空格分隔，需先分词；BPE 可能导致奇怪的子词切分

参考:
  - bbruceyuan/AI-Interview-Code 目录中列出 BPE 手撕
  - LLMs-from-scratch ch02 有 BPE 训练章节
  - Sennrich et al. (2016): Neural Machine Translation of Rare Words with Subword Units
"""

from collections import defaultdict
from typing import Dict, List, Tuple


# ============ BPE 核心算法 ============

def get_stats(ids: List[int]) -> Dict[Tuple[int, int], int]:
    """统计所有相邻 pair 的出现次数 — 一行核心"""
    return {
        pair: ids[i:i+2].count(pair)
        for pair in set(zip(ids, ids[1:]))
    }
    # 等价简化版（面试手撕用）:
    # counts = {}
    # for pair in zip(ids, ids[:-1]):
    #     counts[pair] = counts.get(pair, 0) + 1
    # return counts


def get_stats_v2(ids: List[int]) -> Dict[Tuple[int, int], int]:
    """统计 pair 频率 — 通俗版（面试推荐）"""
    counts = {}
    for i in range(len(ids) - 1):
        pair = (ids[i], ids[i + 1])
        counts[pair] = counts.get(pair, 0) + 1
    return counts


def merge(ids: List[int], pair: Tuple[int, int], new_id: int) -> List[int]:
    """将指定 pair 替换为新 token id — 核心操作"""
    new_ids = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            new_ids.append(new_id)
            i += 2
        else:
            new_ids.append(ids[i])
            i += 1
    return new_ids


# ============ BPE Tokenizer 完整实现 ============

class BPETokenizer:
    """字节级 BPE Tokenizer（GPT-2 风格简化版）

    面试重点: 理解 train/encode/decode 三个方法
    """
    def __init__(self, vocab_size: int = 256, special_tokens: List[str] = None):
        """
        Args:
            vocab_size: 目标词表大小
            special_tokens: 特殊 token 列表（如 ["<|endoftext|>"]）
        """
        self.vocab_size = vocab_size
        self.special_tokens = special_tokens or []
        # merges: {(int, int) -> int} — pair 到新 id
        self.merges: Dict[Tuple[int, int], int] = {}
        # vocab: {int -> bytes} — id 到原始字节
        self.vocab: Dict[int, bytes] = {}

    def train(self, text: str):
        """在文本上训练 BPE

        面试手撕: 能写出 while len(vocab) < vocab_size 的主循环
        """
        # 1. 初始: 每个 byte 一个 token（0-255）
        ids = list(text.encode('utf-8'))
        for i in range(256):
            self.vocab[i] = bytes([i])

        # 2. 迭代合并
        num_merges = self.vocab_size - 256
        for merge_id in range(256, self.vocab_size):
            stats = get_stats_v2(ids)
            if not stats:
                break
            # 选最高频 pair
            best_pair = max(stats, key=stats.get)
            # 合并
            ids = merge(ids, best_pair, merge_id)
            # 记录 merge 和 vocab
            self.merges[best_pair] = merge_id
            self.vocab[merge_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

        return len(self.merges)

    def encode(self, text: str) -> List[int]:
        """编码: 文本 → token ids

        策略: 按 merge 顺序（频率从高到低）逐对合并
        """
        ids = list(text.encode('utf-8'))
        if not ids:
            return ids

        # 反复扫描，直到无法合并
        while len(ids) > 1:
            # 找最小 merge_id 的 pair（即最早 merge = 最高频）
            stats = get_stats_v2(ids)
            pair = min(stats, key=lambda p: self.merges.get(p, float('inf')))
            if pair not in self.merges:
                break
            ids = merge(ids, pair, self.merges[pair])
        return ids

    def decode(self, ids: List[int]) -> str:
        """解码: token ids → 文本"""
        tokens = b''.join(self.vocab.get(i, b'') for i in ids)
        return tokens.decode('utf-8', errors='replace')


# ============ BPE 训练演示 ============

def bpe_training_demo():
    """BPE 训练过程可视化"""
    print("=== BPE 训练演示 ===")
    # 构造训练文本（重复 pattern 让 BPE 有东西学）
    text = "low low low low lowest lower lower low "
    text += "high high high higher highest high "
    text += text * 3

    tokenizer = BPETokenizer(vocab_size=276)  # 256 + 20 merges
    n = tokenizer.train(text)

    print(f"原始字节数: {len(text.encode('utf-8'))}")
    print(f"BPE 合并数: {n}")
    print(f"压缩后 token 数: {len(tokenizer.encode(text))}")
    print(f"压缩比: {len(text.encode('utf-8')) / len(tokenizer.encode(text)):.1f}x")

    # 展示几个 merge
    print(f"\n最早 5 个 merge (最高频):")
    for i, ((a, b), mid) in enumerate(list(tokenizer.merges.items())[:5]):
        tok_a = tokenizer.vocab[a].decode('utf-8', errors='replace')
        tok_b = tokenizer.vocab[b].decode('utf-8', errors='replace')
        merged = tokenizer.vocab[mid].decode('utf-8', errors='replace')
        print(f"  #{i}: {repr(tok_a)} + {repr(tok_b)} -> {repr(merged)}")


# ============ 编码/解码验证 ============

def roundtrip_test():
    """编码/解码 roundtrip 测试"""
    text = "The quick brown fox jumps over the lazy dog"
    tokenizer = BPETokenizer(vocab_size=300)
    tokenizer.train(text * 10)

    encoded = tokenizer.encode(text)
    decoded = tokenizer.decode(encoded)
    print(f"\n=== Roundtrip 测试 ===")
    print(f"原文: {text}")
    print(f"编码: {encoded} ({len(encoded)} tokens)")
    print(f"解码: {decoded}")
    print(f"一致: {text == decoded}")


if __name__ == "__main__":
    bpe_training_demo()
    roundtrip_test()

    # 面试常考: BPE vs WordPiece vs Unigram 对比
    print("""
=== BPE vs WordPiece vs Unigram ===

          BPE              WordPiece         Unigram
方向       bottom-up        bottom-up         top-down (prune)
选 pair    最高频           max p(pair)/p(a)p(b)   loss 最小增量
代表       GPT-2/4          BERT              T5
特点       简单直观         概率驱动           多语言友好
中文       不定             不定              更好(SentencePiece)
""")

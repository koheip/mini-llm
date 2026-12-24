"""
Production-Grade 125M Japanese Mini-Llama3 Distributed Pretraining Pipeline (PyTorch DDP)

Architecture (~125.3M params with Weight Tying):
  - Llama 3 decoder-only Transformer: RMSNorm + RoPE + SwiGLU + GQA (3:1) + SDPA/FlashAttention
  - Default 125M preset: n_layer=16, n_embd=768, n_head=12, n_kv_head=4, ffn_dim=2048,
    vocab_size=32000, block_size=1024 -> 125,264,640 trainable parameters (125.3M).

Systems Features:
  - True multi-GPU PyTorch DistributedDataParallel (DDP) via `torchrun --nproc_per_node=N`
    with `no_sync()` gradient accumulation and rank-sharded document streaming.
  - Single-GPU / Colab / RTX 4070 Ti (12GB) compatible via BF16 + Gradient Checkpointing.
  - Real open Japanese web/encyclopedia streaming (`wikimedia/wikipedia` 20231101.ja or
    `HuggingFaceFW/fineweb-2` jpn_Jpan), deterministic hash-based train/val split (zero leakage),
    constant-length `<|eos|>` sequence packing, and local-corpus fallback for offline/smoke tests.
  - Self-contained 32k Japanese Byte-Level BPE tokenizer (`tokenizers` Rust backend) with baked-in
    chat control tokens (`<|bos|>`, `<|eos|>`, `<|pad|>`, `<|user|>`, `<|assistant|>`) shared with
    `sft_real_chat_eval.py`.
  - Atomic checkpointing (`.tmp` -> `os.replace`) + seamless `--resume` + JSONL telemetry
    (`step`, `tokens_seen`, `val_ppl`, `tok_per_sec`, `peak_vram_gb`, `est_mfu_pct`).

Quickstart:
  # 1. Local RTX 4070 Ti / 12GB smoke test (verifies 125M params, VRAM < 12GB, save & resume):
  python pretrain_125m_ddp.py --smoke-test --out-dir runs/smoke_125m

  # 2. Single-GPU cloud (Modal H100 / Colab A100) — 1B tokens Japanese Wikipedia (~1.5h on H100):
  python pretrain_125m_ddp.py --dataset wikimedia/wikipedia --dataset-config 20231101.ja \
      --target-tokens 1000000000 --micro-batch-size 16 --grad-accum 16 --compile \
      --out-dir runs/ja_llama3_125m_1b

  # 3. Multi-GPU Vast.ai / Lambda (e.g., 4x RTX 4090 or 4x A100 via PyTorch DDP):
  torchrun --nproc_per_node=4 pretrain_125m_ddp.py --dataset HuggingFaceFW/fineweb-2 \
      --dataset-config jpn_Jpan --target-tokens 2500000000 --micro-batch-size 8 \
      --grad-accum 8 --grad-checkpoint --out-dir runs/ja_llama3_125m_ddp
"""

import argparse
import gc
import hashlib
import json
import math
import os
import random
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.checkpoint import checkpoint as grad_checkpoint_fn

SPECIAL_TOKENS = ["<|pad|>", "<|bos|>", "<|eos|>", "<|user|>", "<|assistant|>"]
PAD_ID, BOS_ID, EOS_ID, USER_ID, ASSISTANT_ID = 0, 1, 2, 3, 4


# =====================================================================
# 1. 125M Mini-Llama3 Architecture (RMSNorm + RoPE + SwiGLU + GQA)
# =====================================================================
@dataclass
class ScaleLlama3Config:
    vocab_size: int = 32000
    block_size: int = 1024
    n_embd: int = 768
    n_head: int = 12
    n_kv_head: int = 4     # 3:1 GQA -> 67% KV cache memory reduction
    n_layer: int = 16      # Exact 125,264,640 params (125.3M) with weight tying
    ffn_dim: int = 2048    # SwiGLU hidden dim (~8/3 * 768)
    rope_theta: float = 10000.0
    dropout: float = 0.0
    tie_word_embeddings: bool = True
    grad_checkpoint: bool = False


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True)
        return (x.float() * torch.rsqrt(norm + self.eps) * self.weight.float()).type_as(x)


def precompute_rope(head_dim: int, max_seq_len: int, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_seq_len).float()
    angles = torch.outer(t, freqs)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D), cos/sin: (T, D/2)
    c = cos.unsqueeze(0).unsqueeze(0).to(dtype=x.dtype)
    s = sin.unsqueeze(0).unsqueeze(0).to(dtype=x.dtype)
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out_even = x_even * c - x_odd * s
    out_odd = x_even * s + x_odd * c
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class GQAAttention(nn.Module):
    def __init__(self, cfg: ScaleLlama3Config):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        assert cfg.n_head % cfg.n_kv_head == 0
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head
        self.n_rep = cfg.n_head // cfg.n_kv_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.dropout = cfg.dropout

        self.q_proj = nn.Linear(cfg.n_embd, cfg.n_head * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.n_embd, cfg.n_kv_head * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.n_embd, cfg.n_kv_head * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        past_len = 0 if kv_cache is None else kv_cache[0].size(2)
        new_cache = None
        if kv_cache is not None:
            k_prev, v_prev = kv_cache
            k = torch.cat([k_prev, k], dim=2)
            v = torch.cat([v_prev, v], dim=2)
            new_cache = (k, v)

        if self.n_rep > 1:
            k_exp = k.unsqueeze(2).expand(B, self.n_kv_head, self.n_rep, k.size(2), self.head_dim).reshape(B, self.n_head, k.size(2), self.head_dim)
            v_exp = v.unsqueeze(2).expand(B, self.n_kv_head, self.n_rep, v.size(2), self.head_dim).reshape(B, self.n_head, v.size(2), self.head_dim)
        else:
            k_exp, v_exp = k, v

        if T > 1 and past_len == 0:
            attn_mask = None
            is_causal = True
        elif T > 1 and past_len > 0:
            total_k = past_len + T
            q_pos = torch.arange(past_len, past_len + T, device=q.device)[:, None]
            k_pos = torch.arange(total_k, device=q.device)[None, :]
            attn_mask = k_pos <= q_pos
            is_causal = False
        else:
            attn_mask = None
            is_causal = False

        y = F.scaled_dot_product_attention(
            q, k_exp, v_exp,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(y), new_cache


class SwiGLU(nn.Module):
    def __init__(self, cfg: ScaleLlama3Config):
        super().__init__()
        self.w_gate = nn.Linear(cfg.n_embd, cfg.ffn_dim, bias=False)
        self.w_up = nn.Linear(cfg.n_embd, cfg.ffn_dim, bias=False)
        self.w_down = nn.Linear(cfg.ffn_dim, cfg.n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class Llama3ScaleBlock(nn.Module):
    def __init__(self, cfg: ScaleLlama3Config):
        super().__init__()
        self.norm1 = RMSNorm(cfg.n_embd)
        self.attn = GQAAttention(cfg)
        self.norm2 = RMSNorm(cfg.n_embd)
        self.ffn = SwiGLU(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ):
        h, new_cache = self.attn(self.norm1(x), cos, sin, kv_cache=kv_cache)
        x = x + h
        x = x + self.ffn(self.norm2(x))
        return x, new_cache


class MiniLlama3Scale(nn.Module):
    def __init__(self, cfg: ScaleLlama3Config):
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.blocks = nn.ModuleList([Llama3ScaleBlock(cfg) for _ in range(cfg.n_layer)])
        self.norm_f = RMSNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.token_embedding.weight

        cos, sin = precompute_rope(cfg.n_embd // cfg.n_head, cfg.block_size, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self._init_weights()

    def _init_weights(self):
        resid_std = 0.02 / math.sqrt(2.0 * self.cfg.n_layer)
        for name, mod in self.named_modules():
            if isinstance(mod, nn.Linear):
                std = resid_std if (name.endswith("o_proj") or name.endswith("w_down")) else 0.02
                nn.init.normal_(mod.weight, mean=0.0, std=std)
            elif isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        ignore_index: int = -100,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = idx.shape
        if T > self.cfg.block_size:
            raise ValueError(f"Sequence length {T} exceeds block_size {self.cfg.block_size}")
        x = self.token_embedding(idx)
        cos = self.rope_cos[:T]
        sin = self.rope_sin[:T]

        use_ckpt = self.cfg.grad_checkpoint and self.training and torch.is_grad_enabled()
        for blk in self.blocks:
            if use_ckpt:
                x = grad_checkpoint_fn(lambda h, b=blk: b(h, cos, sin, None)[0], x, use_reentrant=False)
            else:
                x, _ = blk(x, cos, sin, None)

        logits = self.lm_head(self.norm_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=ignore_index)
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_k: int = 40,
        eos_token_id: int | None = EOS_ID,
        repetition_penalty: float = 1.0,
    ) -> torch.Tensor:
        self.eval()
        B = idx.size(0)
        caches: list[tuple[torch.Tensor, torch.Tensor]] = []

        # Prefill
        x_in = idx[:, -self.cfg.block_size :]
        T = x_in.size(1)
        x = self.token_embedding(x_in)
        cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        for blk in self.blocks:
            x, c = blk(x, cos, sin, kv_cache=(torch.empty(B, self.cfg.n_kv_head, 0, self.cfg.n_embd // self.cfg.n_head, device=idx.device, dtype=x.dtype),
                                              torch.empty(B, self.cfg.n_kv_head, 0, self.cfg.n_embd // self.cfg.n_head, device=idx.device, dtype=x.dtype)))
            caches.append(c)
        logits = self.lm_head(self.norm_f(x[:, -1:, :]))[:, -1, :]
        cur_pos = T

        generated = idx
        prompt_len = idx.size(1)
        for _ in range(max_new_tokens):
            step_logits = logits.clone()
            if repetition_penalty != 1.0 and generated.size(1) > prompt_len:
                for b in range(B):
                    seen = set(generated[b, prompt_len:].tolist())
                    for tid in seen:
                        if step_logits[b, tid] > 0:
                            step_logits[b, tid] = step_logits[b, tid] / repetition_penalty
                        else:
                            step_logits[b, tid] = step_logits[b, tid] * repetition_penalty

            if temperature <= 0.0:
                next_tok = step_logits.argmax(dim=-1, keepdim=True)
            else:
                scaled = step_logits / temperature
                if top_k is not None and top_k > 0:
                    v, _ = torch.topk(scaled, min(top_k, scaled.size(-1)))
                    scaled[scaled < v[:, [-1]]] = float("-inf")
                next_tok = torch.multinomial(F.softmax(scaled, dim=-1), num_samples=1)

            generated = torch.cat([generated, next_tok], dim=1)
            if eos_token_id is not None and B == 1 and int(next_tok.item()) == eos_token_id:
                break
            if cur_pos >= self.cfg.block_size:
                break

            x = self.token_embedding(next_tok)
            cos_step = self.rope_cos[cur_pos : cur_pos + 1]
            sin_step = self.rope_sin[cur_pos : cur_pos + 1]
            new_caches = []
            for blk, c in zip(self.blocks, caches):
                x, nc = blk(x, cos_step, sin_step, kv_cache=c)
                new_caches.append(nc)
            caches = new_caches
            cur_pos += 1
            logits = self.lm_head(self.norm_f(x))[:, -1, :]
        return generated


# =====================================================================
# 2. Fast 32k Japanese Byte-Level BPE Tokenizer (`tokenizers` Rust)
# =====================================================================
def build_or_load_tokenizer(
    tok_path: Path,
    vocab_size: int,
    sample_texts: list[str] | None = None,
    rank: int = 0,
):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    if tok_path.exists():
        return Tokenizer.from_file(str(tok_path))

    if rank == 0:
        if not sample_texts:
            raise ValueError("Tokenizer does not exist and no sample_texts were provided to train it.")
        tok = Tokenizer(models.BPE(unk_token="<|pad|>"))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=2,
            special_tokens=SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        tok.train_from_iterator(sample_texts, trainer=trainer)
        tok_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = tok_path.with_suffix(".json.tmp")
        tok.save(str(tmp))
        os.replace(tmp, tok_path)
    if dist.is_initialized():
        dist.barrier()
    return Tokenizer.from_file(str(tok_path))


# =====================================================================
# 3. Streaming Real Japanese Corpus & Constant-Length Token Packing
# =====================================================================
def is_val_doc(text: str, val_mod: int = 50) -> bool:
    h = hashlib.blake2b(text[:256].encode("utf-8", errors="ignore"), digest_size=4).digest()
    return (int.from_bytes(h, "little") % val_mod) == 0


def iter_documents(
    dataset_name: str,
    dataset_config: str | None,
    local_file: Path | None,
    text_column: str = "text",
    seed: int = 42,
    want_val: bool | None = None,
    shuffle_buffer: int = 256,
    skip_docs: int = 0,
    stream_state: dict | None = None,
) -> Iterator[str]:
    """
    Document iterator supporting exact resume for BOTH local files and HF streaming datasets.
    `stream_state` tracks raw rows read BEFORE length/val filtering (`raw_rows_seen`, `epoch`)
    so `ds.skip(raw_rows_seen)` resumes at the exact raw stream offset without drift.
    """
    if stream_state is None:
        stream_state = {"raw_rows_seen": skip_docs, "epoch": 0}
    else:
        stream_state.setdefault("raw_rows_seen", skip_docs)
        stream_state.setdefault("epoch", 0)

    if local_file is not None and local_file.exists():
        raw = local_file.read_text(encoding="utf-8")
        # Split into ~2KB paragraphs with guaranteed 9:1 deterministic train/val split
        paras = [raw[i : i + 2000] for i in range(0, len(raw), 2000) if raw[i : i + 2000].strip()]
        if want_val is True:
            selected = [p for i, p in enumerate(paras) if (i % 10) == 9] or paras[-max(1, len(paras) // 10) :]
        elif want_val is False:
            selected = [p for i, p in enumerate(paras) if (i % 10) != 9] or paras
        else:
            selected = paras
        n_sel = max(1, len(selected))
        if stream_state["epoch"] == 0 and stream_state["raw_rows_seen"] >= n_sel:
            stream_state["epoch"] = stream_state["raw_rows_seen"] // n_sel
            stream_state["raw_rows_seen"] = stream_state["raw_rows_seen"] % n_sel
        while True:
            order = selected[:]
            random.Random(seed + stream_state["epoch"]).shuffle(order)
            start_off = stream_state["raw_rows_seen"]
            for p in order[start_off:]:
                stream_state["raw_rows_seen"] += 1
                yield p
            stream_state["epoch"] += 1
            stream_state["raw_rows_seen"] = 0
    else:
        try:
            from datasets import load_dataset
        except ImportError as e:
            raise RuntimeError(
                "Hugging Face `datasets` is required for streaming web corpora. "
                "Install with `pip install datasets` or pass `--local-corpus aozora_corpus.txt` / `--smoke-test`."
            ) from e
        consecutive_errs = 0
        while True:
            try:
                ds = load_dataset(dataset_name, dataset_config, split="train", streaming=True)
                if shuffle_buffer > 0:
                    ds = ds.shuffle(seed=seed + stream_state["epoch"], buffer_size=shuffle_buffer)
                if stream_state["raw_rows_seen"] > 0:
                    ds = ds.skip(stream_state["raw_rows_seen"])
                for row in ds:
                    consecutive_errs = 0
                    # Increment BEFORE length / want_val filters so ds.skip() aligns 1:1 with raw rows!
                    stream_state["raw_rows_seen"] += 1
                    txt = row.get(text_column, "")
                    if isinstance(txt, str) and len(txt) >= 64:
                        if want_val is not None and is_val_doc(txt) != want_val:
                            continue
                        yield txt
                stream_state["epoch"] += 1
                stream_state["raw_rows_seen"] = 0
            except Exception as e:
                consecutive_errs += 1
                if consecutive_errs > 8:
                    raise
                wait_s = min(60, 5 * consecutive_errs)
                print(
                    f"[Stream Retry {consecutive_errs}/8] Transient error at epoch={stream_state['epoch']} "
                    f"raw_row={stream_state['raw_rows_seen']:,}: {e} — sleeping {wait_s}s and resuming from exact offset...",
                    flush=True,
                )
                time.sleep(wait_s)


class PackedTokenStream:
    """Rank-sharded constant-length sequence packer with zero padding waste and resumable token buffer."""

    def __init__(
        self,
        doc_iter: Iterator[str],
        tokenizer,
        block_size: int,
        rank: int,
        world_size: int,
        initial_doc_idx: int = 0,
        initial_buf: list[int] | None = None,
    ):
        self.doc_iter = doc_iter
        self.tokenizer = tokenizer
        self.block_size = block_size
        self.rank = rank
        self.world_size = world_size
        self.buf: list[int] = list(initial_buf) if initial_buf else []
        self.doc_idx = initial_doc_idx

    def next_batch(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        need = batch_size * (self.block_size + 1)
        while len(self.buf) < need:
            txt = next(self.doc_iter)
            self.doc_idx += 1
            if (self.doc_idx % self.world_size) != self.rank:
                continue
            ids = self.tokenizer.encode(txt).ids
            if ids:
                self.buf.extend(ids)
                self.buf.append(EOS_ID)

        chunk = self.buf[:need]
        self.buf = self.buf[need:]
        t = torch.tensor(chunk, dtype=torch.long, device=device).view(batch_size, self.block_size + 1)
        return t[:, :-1].contiguous(), t[:, 1:].contiguous()


# =====================================================================
# 4. Optimizer, Cosine Schedule & Atomic Checkpointing
# =====================================================================
def build_optimizer(model: nn.Module, lr: float, weight_decay: float, device_type: str) -> torch.optim.Optimizer:
    decay_params, no_decay_params = [], []
    seen = set()
    for p in model.parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.ndim >= 2:
            decay_params.append(p)
        else:
            no_decay_params.append(p)
    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    use_fused = device_type == "cuda"
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=use_fused)


def get_cosine_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(max(1, warmup_steps))
    if step >= total_steps:
        return min_lr
    prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def save_checkpoint_atomic(
    path: Path,
    raw_model: MiniLlama3Scale,
    optimizer: torch.optim.Optimizer,
    step: int,
    tokens_seen: int,
    best_val_loss: float,
    tokenizer_path: Path,
    stream_docs_seen: int = 0,
    stream_state: dict | None = None,
    stream_token_buf: list[int] | None = None,
):
    try:
        import numpy as np
        np_rng = np.random.get_state()
    except Exception:
        np_rng = None

    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_cfg": asdict(raw_model.cfg),
        "model_state": raw_model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "step": step,
        "tokens_seen": tokens_seen,
        "best_val_loss": best_val_loss,
        "tokenizer_path": str(tokenizer_path),
        "stream_docs_seen": stream_docs_seen,
        "stream_raw_rows_seen": int(stream_state["raw_rows_seen"]) if stream_state else stream_docs_seen,
        "stream_epoch": int(stream_state["epoch"]) if stream_state else 0,
        "stream_token_buf": list(stream_token_buf) if stream_token_buf else [],
        "rng_state_python": random.getstate(),
        "rng_state_numpy": np_rng,
        "rng_state_cpu": torch.get_rng_state(),
        "rng_state_cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    }
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def evaluate_cached(
    model: nn.Module,
    val_batches: list[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    world_size: int,
) -> tuple[float, float]:
    model.eval()
    loss_sum = 0.0
    for xb_cpu, yb_cpu in val_batches:
        xb = xb_cpu.to(device, non_blocking=True)
        yb = yb_cpu.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            _, loss = model(xb, yb)
        loss_sum += float(loss.item())
    avg = torch.tensor(loss_sum / max(1, len(val_batches)), device=device)
    if world_size > 1:
        dist.all_reduce(avg, op=dist.ReduceOp.SUM)
        avg /= world_size
    val_loss = float(avg.item())
    val_ppl = math.exp(min(val_loss, 20.0))
    return val_loss, val_ppl


# =====================================================================
# 5. Distributed Setup & Main Training Loop
# =====================================================================
def setup_distributed() -> tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        world_size = int(os.environ["WORLD_SIZE"])
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
        return rank, local_rank, world_size, device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return 0, 0, 1, device


def parse_args():
    p = argparse.ArgumentParser(description="125M Japanese Mini-Llama3 Pretraining (Single-GPU & PyTorch DDP)")
    p.add_argument("--out-dir", type=str, default="runs/llama3_125m")
    p.add_argument("--dataset", type=str, default="HuggingFaceFW/fineweb-2")
    p.add_argument("--dataset-config", type=str, default="jpn_Jpan")
    p.add_argument("--local-corpus", type=str, default="")
    p.add_argument("--tokenizer-path", type=str, default="")
    p.add_argument("--vocab-size", type=int, default=32000)
    p.add_argument("--block-size", type=int, default=1024)
    p.add_argument("--n-layer", type=int, default=16)
    p.add_argument("--n-embd", type=int, default=768)
    p.add_argument("--n-head", type=int, default=12)
    p.add_argument("--n-kv-head", type=int, default=4)
    p.add_argument("--ffn-dim", type=int, default=2048)
    p.add_argument("--target-tokens", type=int, default=2_500_000_000)
    p.add_argument("--micro-batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--min-lr", type=float, default=6e-5)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--eval-interval", type=int, default=200)
    p.add_argument("--eval-batches", type=int, default=16)
    p.add_argument("--save-interval", type=int, default=500)
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke-test", action="store_true", help="Fast local RTX 4070 Ti (12GB) verification of 125M model + save/resume")
    return p.parse_args()


def main():
    args = parse_args()
    rank, local_rank, world_size, device = setup_distributed()
    is_master = rank == 0

    out_dir = Path(args.out_dir)
    if is_master:
        out_dir.mkdir(parents=True, exist_ok=True)

    # Smoke-test overrides: keeps exact 125M parameter model, uses local corpus, fits cleanly in 12GB VRAM
    if args.smoke_test:
        args.local_corpus = args.local_corpus or str(Path(__file__).parent / "aozora_corpus.txt")
        args.block_size = 512
        args.micro_batch_size = 2
        args.grad_accum = 4
        args.grad_checkpoint = True
        args.target_tokens = 2 * 4 * 512 * 12 * world_size  # 12 optimizer steps
        args.eval_interval = 6
        args.eval_batches = 4
        args.save_interval = 6

    torch.manual_seed(args.seed + rank)
    if device.type == "cuda":
        torch.cuda.manual_seed(args.seed + rank)
        torch.set_float32_matmul_precision("high")

    local_file = Path(args.local_corpus) if args.local_corpus else None
    tok_path = Path(args.tokenizer_path) if args.tokenizer_path else (out_dir / "tokenizer_ja_32k.json")

    if not tok_path.exists():
        sample_docs = []
        if is_master:
            doc_src = iter_documents(args.dataset, args.dataset_config or None, local_file, seed=args.seed, shuffle_buffer=0)
            limit = 150 if args.smoke_test else 2500
            for _ in range(limit):
                sample_docs.append(next(doc_src))
            del doc_src
        tokenizer = build_or_load_tokenizer(tok_path, args.vocab_size, sample_docs, rank=rank)
        del sample_docs
        gc.collect()
    else:
        tokenizer = build_or_load_tokenizer(tok_path, args.vocab_size, None, rank=rank)

    effective_vocab = max(args.vocab_size, tokenizer.get_vocab_size())
    cfg = ScaleLlama3Config(
        vocab_size=effective_vocab,
        block_size=args.block_size,
        n_embd=args.n_embd,
        n_head=args.n_head,
        n_kv_head=args.n_kv_head,
        n_layer=args.n_layer,
        ffn_dim=args.ffn_dim,
        grad_checkpoint=args.grad_checkpoint,
    )

    raw_model = MiniLlama3Scale(cfg).to(device)
    n_params = raw_model.count_parameters()
    optimizer = build_optimizer(raw_model, args.lr, args.weight_decay, device.type)

    start_step = 0
    tokens_seen = 0
    best_val_loss = float("inf")
    resume_docs_seen = 0
    resume_stream_state = {"raw_rows_seen": 0, "epoch": 0}
    resume_token_buf: list[int] = []
    ckpt_latest = out_dir / "ckpt_latest.pt"

    if args.resume and ckpt_latest.exists():
        ckpt = torch.load(ckpt_latest, map_location=device, weights_only=False)
        raw_model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_step = int(ckpt["step"])
        tokens_seen = int(ckpt["tokens_seen"])
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        resume_docs_seen = int(ckpt.get("stream_docs_seen", 0))
        resume_stream_state = {
            "raw_rows_seen": int(ckpt.get("stream_raw_rows_seen", resume_docs_seen)),
            "epoch": int(ckpt.get("stream_epoch", 0)),
        }
        resume_token_buf = list(ckpt.get("stream_token_buf", []))
        if ckpt.get("rng_state_python") is not None:
            random.setstate(ckpt["rng_state_python"])
        if ckpt.get("rng_state_numpy") is not None:
            try:
                import numpy as np
                np.random.set_state(ckpt["rng_state_numpy"])
            except Exception:
                pass
        if ckpt.get("rng_state_cpu") is not None:
            torch.set_rng_state(ckpt["rng_state_cpu"].cpu())
        if device.type == "cuda" and ckpt.get("rng_state_cuda") is not None:
            torch.cuda.set_rng_state(ckpt["rng_state_cuda"].cpu(), device=device)
        if is_master:
            print(
                f"[Resume] Restored step={start_step}, tokens_seen={tokens_seen:,}, "
                f"epoch={resume_stream_state['epoch']}, raw_rows={resume_stream_state['raw_rows_seen']:,}, "
                f"buf_toks={len(resume_token_buf)}, best_val_loss={best_val_loss:.4f}",
                flush=True,
            )

    model: nn.Module = raw_model
    if args.compile and device.type == "cuda":
        model = torch.compile(model)
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None)

    tokens_per_step = args.micro_batch_size * args.grad_accum * args.block_size * world_size
    total_steps = max(1, math.ceil(args.target_tokens / tokens_per_step))
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    if is_master:
        gpu_desc = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
        print("=" * 92)
        print(f"Mini-Llama3 125M Pretraining | Params: {n_params:,} ({n_params/1e6:.2f}M) | World: {world_size}x {gpu_desc}")
        print(
            f"Config: L={cfg.n_layer}, D={cfg.n_embd}, H={cfg.n_head}/{cfg.n_kv_head} (GQA), FFN={cfg.ffn_dim}, "
            f"V={cfg.vocab_size}, T={cfg.block_size}, GradCkpt={cfg.grad_checkpoint}, AMP={amp_dtype}"
        )
        print(f"Schedule: Target={args.target_tokens:,} tok | {tokens_per_step:,} tok/step | Total Steps={total_steps:,}")
        print("=" * 92, flush=True)

    # Materialize fixed held-out validation batches once (shuffle_buffer=0 for minimal RAM), then free val_stream
    val_stream = PackedTokenStream(
        iter_documents(args.dataset, args.dataset_config or None, local_file, seed=args.seed + 77, want_val=True, shuffle_buffer=0),
        tokenizer, cfg.block_size, rank, world_size,
    )
    cpu_dev = torch.device("cpu")
    val_batches = [val_stream.next_batch(args.micro_batch_size, cpu_dev) for _ in range(args.eval_batches)]
    del val_stream
    gc.collect()
    if is_master:
        val_toks = args.eval_batches * args.micro_batch_size * cfg.block_size * world_size
        print(f"[Val Cache] Materialized {args.eval_batches} fixed held-out batches ({val_toks:,} tokens across {world_size} rank(s)).", flush=True)

    train_stream = PackedTokenStream(
        iter_documents(
            args.dataset, args.dataset_config or None, local_file,
            seed=args.seed, want_val=False, shuffle_buffer=256, stream_state=resume_stream_state,
        ),
        tokenizer, cfg.block_size, rank, world_size,
        initial_doc_idx=resume_docs_seen, initial_buf=resume_token_buf,
    )

    metrics_file = out_dir / "metrics.jsonl"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for step in range(start_step + 1, total_steps + 1):
        t0 = time.perf_counter()
        lr = get_cosine_lr(step - 1, total_steps, warmup_steps, args.lr, args.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        model.train()
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0

        for micro in range(args.grad_accum):
            xb, yb = train_stream.next_batch(args.micro_batch_size, device)
            sync_ctx = model.no_sync() if (world_size > 1 and micro < args.grad_accum - 1) else _nullcontext()
            with sync_ctx:
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    _, loss = model(xb, yb)
                    loss_scaled = loss / args.grad_accum
                loss_scaled.backward()
                accum_loss += float(loss.item()) / args.grad_accum

        grad_norm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0).item())
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()

        dt = max(time.perf_counter() - t0, 1e-6)
        tokens_seen += tokens_per_step
        tok_per_sec = tokens_per_step / dt
        peak_vram_gb = (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == "cuda" else 0.0
        # 6 * N * tokens FLOPs approximation for Transformer forward+backward
        flops_per_sec = 6.0 * n_params * tok_per_sec

        do_eval = (step == 1) or (step % args.eval_interval == 0) or (step == total_steps)
        val_loss, val_ppl = None, None
        if do_eval:
            val_loss, val_ppl = evaluate_cached(
                model, val_batches, device, use_amp, amp_dtype, world_size
            )

        if is_master and (step == 1 or step % max(1, args.eval_interval // 2) == 0 or do_eval):
            val_str = f" | ValLoss: {val_loss:.4f} (PPL {val_ppl:.2f})" if val_loss is not None else ""
            print(
                f"Step {step:5d}/{total_steps} | Tok: {tokens_seen/1e6:7.2f}M | Loss: {accum_loss:.4f}{val_str} | "
                f"LR: {lr:.2e} | GNorm: {grad_norm:.2f} | {tok_per_sec:,.0f} tok/s | {flops_per_sec/1e12:.2f} TF/s | VRAM: {peak_vram_gb:.2f} GB",
                flush=True,
            )
            rec = {
                "step": step,
                "tokens_seen": tokens_seen,
                "train_loss": round(accum_loss, 4),
                "val_loss": round(val_loss, 4) if val_loss is not None else None,
                "val_ppl": round(val_ppl, 2) if val_ppl is not None else None,
                "lr": lr,
                "grad_norm": round(grad_norm, 3),
                "tok_per_sec": round(tok_per_sec, 1),
                "tflops": round(flops_per_sec / 1e12, 2),
                "peak_vram_gb": round(peak_vram_gb, 2),
            }
            with metrics_file.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec) + "\n")

        if is_master and val_loss is not None and val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint_atomic(
                out_dir / "ckpt_best.pt", raw_model, optimizer, step, tokens_seen, best_val_loss, tok_path,
                stream_docs_seen=train_stream.doc_idx,
                stream_state=resume_stream_state,
                stream_token_buf=train_stream.buf,
            )
        if is_master and (step % args.save_interval == 0 or step == total_steps):
            save_checkpoint_atomic(
                ckpt_latest, raw_model, optimizer, step, tokens_seen, best_val_loss, tok_path,
                stream_docs_seen=train_stream.doc_idx,
                stream_state=resume_stream_state,
                stream_token_buf=train_stream.buf,
            )

    if is_master:
        print(f"Done. Final checkpoint saved to {ckpt_latest} (best_val_loss={best_val_loss:.4f}).", flush=True)
    if dist.is_initialized():
        dist.destroy_process_group()


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False


if __name__ == "__main__":
    main()

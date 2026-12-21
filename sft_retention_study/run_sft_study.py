"""
Controlled Multi-Seed Study: Knowledge Retention vs. Instruction Following
in a 125.26M Japanese Language Model (`Mini-Llama3-125M`).

Compares 6 ISO-corpus conditions from the exact same pretrained `mini_llama3_ja_125m_base_fp16.pt`:
  - C0_base:          Pretrained 125.26M Base (0 SFT steps)
  - C1_full_sft_3ep:  Full-Parameter SFT (3 epochs, lr=1.5e-4)
  - C2_full_sft_1ep:  Early-Stopped Full-Parameter SFT (1 epoch, lr=1.5e-4)
  - C3_lora_r16_3ep:  From-Scratch LoRA SFT (r=16, alpha=32 on Q/K/V/O + SwiGLU, 2.77% params, 3 ep, lr=3e-4)
  - C3b_lora_r16_emb: Causal Ablation: LoRA r=16 + Unfrozen Tied Token Embedding / LM Head (22.39% params, 3 ep, lr=3e-4)
  - C3d_lora_r16_low: Reviewer Control: LoRA r=16 (3e-4) + Unfrozen Tied Token Embedding / LM Head at 1/10 LR (3e-5)
  - C3e_lora_r16_003: LR Sweep Control: LoRA r=16 (3e-4) + Unfrozen Tied Token Embedding / LM Head at 0.03x LR (9e-6)
  - C3f_lora_r16_001: LR Sweep Control: LoRA r=16 (3e-4) + Unfrozen Tied Token Embedding / LM Head at 0.01x LR (3e-6)
  - C3c_lora_r16_spc: Surgical Fix: LoRA r=16 + Gradient-Masked Special-Token Rows Only (IDs 0..4 = 3,840 params, 0 lexical drift)
  - C4_replay_20pct:  Full SFT + 20% FineWeb-2 Pretraining Replay (3 epochs, lr=1.5e-4)
  - C5_kl_anchor:     Full SFT + Forward-KL Anchor to Frozen Base (beta=0.10, 3 epochs, lr=1.5e-4)

Multi-Axis Evaluation Suite (batched on GPU for fast, exact scoring):
  1. Instruction Following: Dolly-15k-ja Held-Out Assistant Val PPL (overall + structured vs creative)
  2. Generation Quality:    30 fixed unseen Dolly prompts -> 4-gram repetition rate & clean <eos> stop rate
  3. External Benchmark 1:  JGLUE JCommonsenseQA v1.1 (1,119 5-choice items, raw & byte-norm + per-item hits)
  4. External Benchmark 2:  JGLUE JNLI v1.1 (2,434 3-choice items, raw & byte-norm + per-item hits)
  5. Knowledge Retention:   Tokenizer-agnostic BPC on unseen FineWeb-2 Modern Web & Aozora Literary OOD

Each (condition, seed) result saves atomically to `sft_retention_study/results/{cond}_s{seed}.json`
so runs can be piloted on 1 seed and seamlessly extended to 5 seeds without recomputing completed seeds.
"""

import argparse
import copy
import json
import math
import os
import random
import statistics
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path

warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from distill_experiment import split_by_chunks
from pretrain_125m_ddp import (
    ASSISTANT_ID,
    BOS_ID,
    EOS_ID,
    PAD_ID,
    USER_ID,
    MiniLlama3Scale,
    ScaleLlama3Config,
    build_optimizer,
    get_cosine_lr,
)
from sft_real_chat_eval import (
    collate_padded,
    deduplicate_sft_rows,
    evaluate_sft_heldout,
    load_real_japanese_sft_data,
    tokenize_sft_example,
)

STUDY_DIR = Path(__file__).resolve().parent
CACHE_DIR = STUDY_DIR / "data_cache"
RESULTS_DIR = STUDY_DIR / "results"

JNLI_LABEL_MAP = {"entailment": 0, "contradiction": 1, "neutral": 2}
JNLI_CHOICES = ["含意", "矛盾", "中立"]

STRUCTURED_CATS = {"closed_qa", "classification", "information_extraction", "summarization"}
CREATIVE_CATS = {"brainstorming", "creative_writing"}


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =====================================================================
# 1. From-Scratch LoRA Wrapper (Zero External PEFT Dependencies)
# =====================================================================
class LoRALinear(nn.Module):
    """Low-Rank Adaptation layer wrapping a frozen nn.Linear."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0, dropout: float = 0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scale = alpha / float(r)
        self.drop = nn.Dropout(dropout)
        dev, dt = base.weight.device, base.weight.dtype
        self.lora_a = nn.Parameter(torch.empty(r, base.in_features, device=dev, dtype=dt))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(self.drop(x), self.lora_a), self.lora_b) * self.scale
        return out + delta

    @torch.no_grad()
    def merged_linear(self) -> nn.Linear:
        w = self.base.weight.data + (self.lora_b.data @ self.lora_a.data) * self.scale
        lin = nn.Linear(self.base.in_features, self.base.out_features, bias=(self.base.bias is not None),
                        device=self.base.weight.device, dtype=self.base.weight.dtype)
        lin.weight.copy_(w)
        if self.base.bias is not None:
            lin.bias.copy_(self.base.bias.data)
        return lin


def inject_lora(model: MiniLlama3Scale, r: int = 16, alpha: float = 32.0, unfreeze_embed: bool = False) -> int:
    """Freeze all base weights and attach LoRA adapters to Attention (Q/K/V/O) & SwiGLU projections."""
    for p in model.parameters():
        p.requires_grad_(False)
    for blk in model.blocks:
        blk.attn.q_proj = LoRALinear(blk.attn.q_proj, r=r, alpha=alpha)
        blk.attn.k_proj = LoRALinear(blk.attn.k_proj, r=r, alpha=alpha)
        blk.attn.v_proj = LoRALinear(blk.attn.v_proj, r=r, alpha=alpha)
        blk.attn.o_proj = LoRALinear(blk.attn.o_proj, r=r, alpha=alpha)
        blk.ffn.w_gate = LoRALinear(blk.ffn.w_gate, r=r, alpha=alpha)
        blk.ffn.w_up = LoRALinear(blk.ffn.w_up, r=r, alpha=alpha)
        blk.ffn.w_down = LoRALinear(blk.ffn.w_down, r=r, alpha=alpha)
    if unfreeze_embed:
        # Tied token_embedding / lm_head + final RMSNorm (standard PEFT modules_to_save for chat tokens)
        model.token_embedding.weight.requires_grad_(True)
        model.norm_f.weight.requires_grad_(True)
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def merge_lora_in_place(model: MiniLlama3Scale):
    for blk in model.blocks:
        for parent, attr in [
            (blk.attn, "q_proj"), (blk.attn, "k_proj"), (blk.attn, "v_proj"), (blk.attn, "o_proj"),
            (blk.ffn, "w_gate"), (blk.ffn, "w_up"), (blk.ffn, "w_down"),
        ]:
            mod = getattr(parent, attr)
            if isinstance(mod, LoRALinear):
                setattr(parent, attr, mod.merged_linear())


# =====================================================================
# 2. Fast Batched Multi-Axis Evaluator
# =====================================================================
@torch.no_grad()
def eval_mc_batched(
    model: MiniLlama3Scale,
    tokenizer: Tokenizer,
    items: list[tuple[str, list[str], int]],
    device: torch.device,
    batch_size: int = 32,
) -> tuple[dict, list[int], list[int]]:
    """
    Batched 0-shot multiple-choice log-likelihood evaluator.
    Causal attention ensures right-padding never affects real tokens.
    """
    model.eval()
    t0 = time.perf_counter()

    # Flatten all (item_idx, choice_idx, full_ids, c_len, n_bytes)
    flat_seqs = []
    for i, (prompt, choices, _) in enumerate(items):
        p_ids = [BOS_ID] + tokenizer.encode(prompt).ids
        for ci, ch in enumerate(choices):
            c_ids = tokenizer.encode(ch).ids
            if not c_ids:
                flat_seqs.append((i, ci, [BOS_ID, PAD_ID], 0, 1))
                continue
            full = (p_ids + c_ids)[-model.cfg.block_size :]
            c_len = min(len(c_ids), len(full) - 1)
            flat_seqs.append((i, ci, full, c_len, max(1, len(ch.encode("utf-8")))))

    n_items = len(items)
    n_choices = len(items[0][1])
    raw_mat = [[1e9] * n_choices for _ in range(n_items)]
    norm_mat = [[1e9] * n_choices for _ in range(n_items)]

    # Sort by sequence length to minimize padding compute waste!
    order = sorted(range(len(flat_seqs)), key=lambda k: len(flat_seqs[k][2]))
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    for b0 in range(0, len(order), batch_size):
        b_idxs = order[b0 : b0 + batch_size]
        seqs = [flat_seqs[k] for k in b_idxs]
        max_len = max(len(s[2]) for s in seqs)
        x = torch.full((len(seqs), max_len), PAD_ID, dtype=torch.long)
        for row_i, (_, _, full, _, _) in enumerate(seqs):
            x[row_i, : len(full)] = torch.tensor(full, dtype=torch.long)
        x = x.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits, _ = model(x)
        logits_f = logits.float()

        for row_i, (item_i, ci, full, c_len, n_bytes) in enumerate(seqs):
            if c_len <= 0:
                continue
            L = len(full)
            pred_l = logits_f[row_i, L - c_len - 1 : L - 1]
            tgt = x[row_i, L - c_len : L]
            nll = float(F.cross_entropy(pred_l, tgt, reduction="sum").item())
            raw_mat[item_i][ci] = nll
            norm_mat[item_i][ci] = nll / float(n_bytes)

    hits_raw, hits_norm = [], []
    for i, (_, _, label) in enumerate(items):
        hits_raw.append(1 if int(min(range(n_choices), key=lambda k: raw_mat[i][k])) == label else 0)
        hits_norm.append(1 if int(min(range(n_choices), key=lambda k: norm_mat[i][k])) == label else 0)

    summary = {
        "n_items": n_items,
        "acc_raw_pct": round(100.0 * sum(hits_raw) / n_items, 2),
        "acc_byte_norm_pct": round(100.0 * sum(hits_norm) / n_items, 2),
        "eval_sec": round(time.perf_counter() - t0, 1),
    }
    return summary, hits_raw, hits_norm


@torch.no_grad()
def eval_bpc_batched(
    model: MiniLlama3Scale,
    tokenizer: Tokenizer,
    texts: list[str],
    device: torch.device,
    chunk_len: int = 512,
    batch_size: int = 16,
) -> dict:
    model.eval()
    chunks = []
    total_chars = 0
    total_bytes = 0

    for txt in texts:
        ids = tokenizer.encode(txt).ids
        if len(ids) < 2:
            continue
        ids = [BOS_ID] + ids
        total_chars += len(txt)
        total_bytes += len(txt.encode("utf-8"))
        for s0 in range(0, len(ids) - 1, chunk_len - 1):
            ch = ids[s0 : s0 + chunk_len]
            if len(ch) >= 2:
                chunks.append(ch)

    total_nll = 0.0
    total_toks = 0
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    for b0 in range(0, len(chunks), batch_size):
        batch = chunks[b0 : b0 + batch_size]
        max_len = max(len(c) for c in batch)
        x = torch.full((len(batch), max_len), PAD_ID, dtype=torch.long)
        y = torch.full((len(batch), max_len), -100, dtype=torch.long)
        for ri, c in enumerate(batch):
            x[ri, : len(c) - 1] = torch.tensor(c[:-1], dtype=torch.long)
            y[ri, : len(c) - 1] = torch.tensor(c[1:], dtype=torch.long)
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits, _ = model(x)
        loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100, reduction="sum")
        total_nll += float(loss.item())
        total_toks += int((y != -100).sum().item())

    bpc = (total_nll / math.log(2.0)) / max(1, total_chars)
    bpb = (total_nll / math.log(2.0)) / max(1, total_bytes)
    return {
        "bpc": round(bpc, 4),
        "bpb": round(bpb, 4),
        "char_ppl": round(2.0 ** bpc, 2),
        "total_chars": total_chars,
        "total_tokens": total_toks,
    }


@torch.no_grad()
def eval_generation_quality(
    model: MiniLlama3Scale,
    tokenizer: Tokenizer,
    prompts: list[str],
    device: torch.device,
    max_new_tokens: int = 96,
    rep_penalty: float = 1.0,
) -> dict:
    """Quantify 4-gram repetition degeneration & clean <eos> stopping on fixed unseen Dolly prompts."""
    model.eval()
    eos_stops = 0
    rep4_rates = []
    lengths = []

    for q in prompts:
        ids = [BOS_ID, USER_ID] + tokenizer.encode(q).ids + [ASSISTANT_ID]
        idx = torch.tensor([ids], dtype=torch.long, device=device)
        gen = model.generate(idx, max_new_tokens=max_new_tokens, temperature=0.0, eos_token_id=EOS_ID, repetition_penalty=rep_penalty)
        new_ids = gen[0, len(ids) :].tolist()
        if EOS_ID in new_ids:
            eos_stops += 1
            new_ids = new_ids[: new_ids.index(EOS_ID)]
        lengths.append(len(new_ids))
        if len(new_ids) >= 4:
            ngrams = [tuple(new_ids[j : j + 4]) for j in range(len(new_ids) - 3)]
            rep4 = 1.0 - (len(set(ngrams)) / float(len(ngrams)))
        else:
            rep4 = 0.0
        rep4_rates.append(rep4)

    return {
        "n_prompts": len(prompts),
        "eos_stop_rate_pct": round(100.0 * eos_stops / max(1, len(prompts)), 1),
        "mean_4gram_rep_pct": round(100.0 * sum(rep4_rates) / max(1, len(rep4_rates)), 2),
        "mean_len_tokens": round(sum(lengths) / max(1, len(lengths)), 1),
    }


def evaluate_all_axes(
    model: MiniLlama3Scale,
    tokenizer: Tokenizer,
    val_dolly_tok: list,
    val_gen_prompts: list[str],
    jcqa_items: list,
    jnli_items: list,
    fw2_val_texts: list[str],
    aozora_val_chunks: list[str],
    device: torch.device,
) -> tuple[dict, dict]:
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    # 1. Held-out Dolly Assistant Val PPL
    dolly_res = evaluate_sft_heldout(model, val_dolly_tok, batch_size=8, device=device, use_amp=use_amp, amp_dtype=amp_dtype)
    per_cat = dolly_res["per_category"]
    struct_nll = sum(per_cat[c]["loss"] * per_cat[c]["tokens"] for c in STRUCTURED_CATS if c in per_cat)
    struct_tok = sum(per_cat[c]["tokens"] for c in STRUCTURED_CATS if c in per_cat)
    creat_nll = sum(per_cat[c]["loss"] * per_cat[c]["tokens"] for c in CREATIVE_CATS if c in per_cat)
    creat_tok = sum(per_cat[c]["tokens"] for c in CREATIVE_CATS if c in per_cat)
    dolly_res["structured_val_ppl"] = round(math.exp(struct_nll / max(1, struct_tok)), 2)
    dolly_res["creative_val_ppl"] = round(math.exp(creat_nll / max(1, creat_tok)), 2)

    # 2. Generation quality (greedy, rep_penalty=1.0)
    gen_res = eval_generation_quality(model, tokenizer, val_gen_prompts, device, max_new_tokens=96, rep_penalty=1.0)

    # 3 & 4. JGLUE JCommonsenseQA & JNLI
    jcqa_res, jcqa_raw_hits, jcqa_norm_hits = eval_mc_batched(model, tokenizer, jcqa_items, device, batch_size=32)
    jnli_res, jnli_raw_hits, jnli_norm_hits = eval_mc_batched(model, tokenizer, jnli_items, device, batch_size=32)

    # 5. Knowledge retention BPC (unseen FineWeb-2 modern web + Aozora literary OOD)
    fw2_bpc = eval_bpc_batched(model, tokenizer, fw2_val_texts, device, chunk_len=512, batch_size=16)
    aoz_bpc = eval_bpc_batched(model, tokenizer, aozora_val_chunks, device, chunk_len=512, batch_size=16)

    metrics = {
        "dolly_sft": dolly_res,
        "generation_greedy": gen_res,
        "jcommonsenseqa": jcqa_res,
        "jnli": jnli_res,
        "fineweb2_unseen_bpc": fw2_bpc,
        "aozora_ood_bpc": aoz_bpc,
    }
    hits = {
        "jcqa_raw": jcqa_raw_hits,
        "jcqa_norm": jcqa_norm_hits,
        "jnli_raw": jnli_raw_hits,
        "jnli_norm": jnli_norm_hits,
    }
    return metrics, hits


# =====================================================================
# 3. Controlled Training Loop for All 5 SFT Conditions
# =====================================================================
def build_replay_chunks(replay_texts: list[str], tokenizer: Tokenizer, seq_len: int = 512) -> list[list[int]]:
    buf: list[int] = []
    for txt in replay_texts:
        ids = tokenizer.encode(txt).ids
        if ids:
            buf.extend(ids)
            buf.append(EOS_ID)
    chunks = []
    step = seq_len + 1
    for i in range(0, len(buf) - step + 1, step):
        chunks.append(buf[i : i + step])
    return chunks


def train_condition(
    cond_name: str,
    seed: int,
    base_ckpt: dict,
    ref_model: MiniLlama3Scale | None,
    train_data: list,
    replay_chunks: list[list[int]],
    device: torch.device,
) -> tuple[MiniLlama3Scale, dict]:
    seed_everything(seed)
    cfg = ScaleLlama3Config(**base_ckpt["model_cfg"])
    cfg.grad_checkpoint = True
    model = MiniLlama3Scale(cfg).to(device)
    model.load_state_dict({k: v.float() for k, v in base_ckpt["model_state"].items()})

    # Condition-specific hyperparameters
    epochs = 1 if cond_name == "C2_full_sft_1ep" else 3
    lr = 3.0e-4 if cond_name in ("C3_lora_r16_3ep", "C3b_lora_r16_emb", "C3d_lora_r16_low", "C3e_lora_r16_003", "C3f_lora_r16_001", "C3c_lora_r16_spc") else 1.5e-4
    replay_weight = 0.20 if cond_name == "C4_replay_20pct" else 0.0
    kl_beta = 0.10 if cond_name == "C5_kl_anchor" else 0.0

    special_hook = None
    if cond_name == "C3_lora_r16_3ep":
        trainable_params = inject_lora(model, r=16, alpha=32.0, unfreeze_embed=False)
    elif cond_name in ("C3b_lora_r16_emb", "C3d_lora_r16_low", "C3e_lora_r16_003", "C3f_lora_r16_001"):
        trainable_params = inject_lora(model, r=16, alpha=32.0, unfreeze_embed=True)
    elif cond_name == "C3c_lora_r16_spc":
        n_lora = inject_lora(model, r=16, alpha=32.0, unfreeze_embed=False)
        model.token_embedding.weight.requires_grad_(True)
        special_mask = torch.zeros_like(model.token_embedding.weight)
        special_mask[:5, :] = 1.0  # ONLY PAD(0), BOS(1), EOS(2), USER(3), ASSISTANT(4)
        special_hook = model.token_embedding.weight.register_hook(lambda g: g * special_mask)
        trainable_params = n_lora + 5 * cfg.n_embd  # exact active params (+3,840)
    else:
        trainable_params = model.count_parameters()

    # Exact same effective batch size (32) across all conditions
    batch_size = 8
    grad_accum = 4
    eff_batch = batch_size * grad_accum
    steps_per_epoch = max(1, math.ceil(len(train_data) / eff_batch))
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(1, int(total_steps * 0.08))

    if cond_name == "C3c_lora_r16_spc":
        # Crucial: zero weight_decay on token_embedding so frozen lexical rows [5:] stay bit-exact!
        lora_decay = [p for n, p in model.named_parameters() if p.requires_grad and "token_embedding" not in n]
        groups = [
            {"params": lora_decay, "weight_decay": 0.01, "lr_mult": 1.0},
            {"params": [model.token_embedding.weight], "weight_decay": 0.0, "lr_mult": 1.0},
        ]
        optimizer = torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=(device.type == "cuda"))
    elif cond_name in ("C3d_lora_r16_low", "C3e_lora_r16_003", "C3f_lora_r16_001"):
        # Decoupled head LR controls: 0.1x (3e-5), 0.03x (9e-6), 0.01x (3e-6)
        head_mult = {"C3d_lora_r16_low": 0.1, "C3e_lora_r16_003": 0.03, "C3f_lora_r16_001": 0.01}[cond_name]
        lora_decay = [p for n, p in model.named_parameters() if p.requires_grad and "token_embedding" not in n and "norm_f" not in n]
        groups = [
            {"params": lora_decay, "weight_decay": 0.01, "lr_mult": 1.0},
            {"params": [model.token_embedding.weight], "weight_decay": 0.01, "lr_mult": head_mult},
            {"params": [model.norm_f.weight], "weight_decay": 0.0, "lr_mult": head_mult},
        ]
        optimizer = torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=(device.type == "cuda"))
    else:
        optimizer = build_optimizer(model, lr=lr, weight_decay=0.01, device_type=device.type)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    rng = random.Random(seed)
    order = list(range(len(train_data)))
    n_replay = len(replay_chunks)
    global_step = 0
    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for ep in range(1, epochs + 1):
        rng.shuffle(order)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        micro_count = 0
        accum_ce = 0.0
        accum_aux = 0.0

        for idx0 in range(0, len(order), batch_size):
            batch_items = [train_data[i] for i in order[idx0 : idx0 + batch_size]]
            xb, yb = collate_padded(batch_items, device)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits, ce_loss = model(xb, yb, ignore_index=-100)
                aux_val = 0.0

                if kl_beta > 0.0 and ref_model is not None:
                    with torch.no_grad():
                        ref_logits, _ = ref_model(xb)
                    valid = (yb != -100)
                    # Forward KL: KL(P_base || P_theta) on assistant tokens (exact fp32 log_softmax, low-fragmentation)
                    s_l = logits[valid]
                    if s_l.numel() > 0:
                        r_l = ref_logits[valid]
                        kl_loss = F.kl_div(
                            F.log_softmax(s_l, dim=-1, dtype=torch.float32),
                            F.log_softmax(r_l, dim=-1, dtype=torch.float32),
                            reduction="batchmean",
                            log_target=True,
                        )
                        loss = ce_loss + kl_beta * kl_loss
                        aux_val = float(kl_loss.item())
                        del r_l
                    else:
                        loss = ce_loss
                    del ref_logits, s_l
                elif replay_weight > 0.0 and n_replay > 0:
                    # Sample 2 FineWeb-2 pretraining replay chunks (512 tok each) per micro-batch
                    r_idxs = [rng.randrange(n_replay) for _ in range(2)]
                    rt = torch.tensor([replay_chunks[ri] for ri in r_idxs], dtype=torch.long, device=device)
                    _, rep_loss = model(rt[:, :-1], rt[:, 1:])
                    loss = (1.0 - replay_weight) * ce_loss + replay_weight * rep_loss
                    aux_val = float(rep_loss.item())
                else:
                    loss = ce_loss

                (loss / grad_accum).backward()

            accum_ce += float(ce_loss.item()) / grad_accum
            accum_aux += aux_val / grad_accum
            micro_count += 1

            is_last = (idx0 + batch_size) >= len(order)
            if micro_count == grad_accum or is_last:
                cur_lr = get_cosine_lr(global_step, total_steps, warmup_steps, lr, lr * 0.1)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr * pg.get("lr_mult", 1.0)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if kl_beta > 0.0 and device.type == "cuda" and global_step % 50 == 0:
                    torch.cuda.empty_cache()
                if global_step == 1 or global_step % max(1, total_steps // 4) == 0 or global_step == total_steps:
                    aux_str = f" | Aux: {accum_aux:.3f}" if (kl_beta > 0 or replay_weight > 0) else ""
                    print(
                        f"    [{cond_name} s{seed}] Ep {ep}/{epochs} Step {global_step:4d}/{total_steps} | "
                        f"SFT-CE: {accum_ce:.4f}{aux_str} | LR: {cur_lr:.2e}",
                        flush=True,
                    )
                micro_count = 0
                accum_ce = 0.0
                accum_aux = 0.0

    if special_hook is not None:
        special_hook.remove()
        # Verify bit-exact preservation of all 31,995 non-special vocabulary rows
        base_emb = base_ckpt["model_state"]["token_embedding.weight"].float().to(device)
        max_lex_drift = float((model.token_embedding.weight.data[5:] - base_emb[5:]).abs().max().item())
        assert max_lex_drift == 0.0, f"Lexical embedding drift detected in C3c: {max_lex_drift}"
        del base_emb

    if cond_name in ("C3_lora_r16_3ep", "C3b_lora_r16_emb", "C3d_lora_r16_low", "C3e_lora_r16_003", "C3f_lora_r16_001", "C3c_lora_r16_spc"):
        merge_lora_in_place(model)

    train_meta = {
        "condition": cond_name,
        "seed": seed,
        "epochs": epochs,
        "lr": lr,
        "trainable_params": trainable_params,
        "total_steps": global_step,
        "replay_weight": replay_weight,
        "kl_beta": kl_beta,
        "train_sec": round(time.perf_counter() - t0, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2) if device.type == "cuda" else 0.0,
    }
    return model.eval(), train_meta


def parse_args():
    p = argparse.ArgumentParser(description="125M Japanese SFT Knowledge-Retention Multi-Seed Study")
    p.add_argument("--seeds", type=int, nargs="+", default=[42], help="Seeds to run (e.g. --seeds 42 for pilot; --seeds 42 123 777 2025 9999 for full 5-seed)")
    p.add_argument(
        "--conditions", type=str, nargs="+",
        default=["C0_base", "C1_full_sft_3ep", "C2_full_sft_1ep", "C3_lora_r16_3ep", "C3b_lora_r16_emb", "C3d_lora_r16_low", "C3e_lora_r16_003", "C3f_lora_r16_001", "C3c_lora_r16_spc", "C4_replay_20pct", "C5_kl_anchor"],
    )
    p.add_argument("--force", action="store_true", help="Re-run even if result JSON already exists")
    return p.parse_args()


def main():
    args = parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    print("=" * 94)
    print(f"125.26M SFT Knowledge-Retention Study | Device: {gpu_name} | Seeds: {args.seeds}")
    print(f"Conditions: {args.conditions}")
    print("=" * 94, flush=True)

    # Load shared base checkpoint & tokenizer
    base_ckpt = torch.load(ROOT / "mini_llama3_ja_125m_base_fp16.pt", map_location="cpu", weights_only=False)
    tok = Tokenizer.from_file(str(ROOT / "runs_125m_logs" / "tokenizer_ja_32k.json"))
    cfg = ScaleLlama3Config(**base_ckpt["model_cfg"])

    # Load & split deduplicated Dolly-15k-ja (fixed val split across all runs for apples-to-apples comparison!)
    raw_dolly = load_real_japanese_sft_data("kunishou/databricks-dolly-15k-ja")
    unique_dolly, dedup_removed = deduplicate_sft_rows(raw_dolly)
    rng_split = random.Random(42)
    rng_split.shuffle(unique_dolly)
    n_val = max(100, int(len(unique_dolly) * 0.05))
    val_rows = unique_dolly[:n_val]
    train_rows = unique_dolly[n_val:]

    train_tok = [x for r in train_rows if (x := tokenize_sft_example(r, tok, max_len=cfg.block_size)) is not None]
    val_tok = [x for r in val_rows if (x := tokenize_sft_example(r, tok, max_len=cfg.block_size)) is not None]
    val_gen_prompts = [r["instruction"] for r in val_rows[:30]]
    print(f"[Dolly-15k-ja] Unique={len(unique_dolly):,} (-{dedup_removed} dups) | Train={len(train_tok):,} | Fixed Val={len(val_tok):,}", flush=True)

    # Load cached JGLUE & FineWeb-2 & Aozora evaluation suites
    jcqa_raw = [json.loads(l) for l in (CACHE_DIR / "jcommonsenseqa_valid.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    jcqa_items = [(f"質問：{r['question']}\n答え：", [r[f"choice{c}"] for c in range(5)], int(r["label"])) for r in jcqa_raw]

    jnli_raw = [json.loads(l) for l in (CACHE_DIR / "jnli_valid.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    jnli_items = [(f"前提：{r['sentence1']}\n仮説：{r['sentence2']}\n関係：", JNLI_CHOICES, JNLI_LABEL_MAP[r["label"]]) for r in jnli_raw]

    replay_texts = [json.loads(l)["text"] for l in (CACHE_DIR / "replay_fineweb2_ja.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    fw2_val_texts = [json.loads(l)["text"] for l in (CACHE_DIR / "val_fineweb2_ja.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    replay_chunks = build_replay_chunks(replay_texts, tok, seq_len=512)

    aozora_text = (ROOT / "aozora_corpus.txt").read_text(encoding="utf-8")
    _, aozora_val = split_by_chunks(aozora_text, val_ratio=0.1, chunk_len=2500)
    aozora_val_chunks = [aozora_val[i : i + 1000] for i in range(0, len(aozora_val), 1000) if aozora_val[i : i + 1000].strip()]
    print(f"[Suites] JCQA={len(jcqa_items):,} | JNLI={len(jnli_items):,} | FW2 Replay={len(replay_chunks):,} chunks | FW2 Unseen Val={len(fw2_val_texts)} docs", flush=True)

    # Keep frozen Base model in BF16 for KL Anchor condition (~250 MB VRAM!)
    ref_model = None
    if "C5_kl_anchor" in args.conditions:
        ref_cfg = ScaleLlama3Config(**base_ckpt["model_cfg"])
        ref_model = MiniLlama3Scale(ref_cfg).to(device=device, dtype=torch.bfloat16).eval()
        ref_model.load_state_dict({k: v.to(dtype=torch.bfloat16) for k, v in base_ckpt["model_state"].items()})
        for p in ref_model.parameters():
            p.requires_grad_(False)

    # 1. Evaluate C0_base once
    if "C0_base" in args.conditions:
        out_base = RESULTS_DIR / "C0_base_s0.json"
        if args.force or not out_base.exists():
            print("\n=== Evaluating C0_base (Pretrained 125.26M Base) ===", flush=True)
            m_base = MiniLlama3Scale(ScaleLlama3Config(**base_ckpt["model_cfg"])).to(device).eval()
            m_base.load_state_dict({k: v.float() for k, v in base_ckpt["model_state"].items()})
            met, hits = evaluate_all_axes(m_base, tok, val_tok, val_gen_prompts, jcqa_items, jnli_items, fw2_val_texts, aozora_val_chunks, device)
            payload = {"meta": {"condition": "C0_base", "seed": 0, "trainable_params": 0, "train_sec": 0.0}, "metrics": met, "hits": hits}
            out_base.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            del m_base
            torch.cuda.empty_cache()
        else:
            payload = json.loads(out_base.read_text(encoding="utf-8"))
        m = payload["metrics"]
        print(
            f"  [C0_base] DollyPPL={m['dolly_sft']['assistant_val_ppl']:.2f} (Struct={m['dolly_sft']['structured_val_ppl']:.2f}, Creat={m['dolly_sft']['creative_val_ppl']:.2f}) | "
            f"JCQA={m['jcommonsenseqa']['acc_raw_pct']:.2f}%/{m['jcommonsenseqa']['acc_byte_norm_pct']:.2f}% | "
            f"JNLI={m['jnli']['acc_raw_pct']:.2f}% | FW2-BPC={m['fineweb2_unseen_bpc']['bpc']:.4f} | Aoz-BPC={m['aozora_ood_bpc']['bpc']:.4f} | "
            f"Rep4={m['generation_greedy']['mean_4gram_rep_pct']:.1f}% | EOS={m['generation_greedy']['eos_stop_rate_pct']:.1f}%",
            flush=True,
        )

    # 2. Run all trainable conditions across requested seeds
    train_conds = [c for c in args.conditions if c != "C0_base"]
    for seed in args.seeds:
        for cond in train_conds:
            out_f = RESULTS_DIR / f"{cond}_s{seed}.json"
            if out_f.exists() and not args.force:
                payload = json.loads(out_f.read_text(encoding="utf-8"))
                m = payload["metrics"]
                print(f"  [SKIP existing {cond} s{seed}] DollyPPL={m['dolly_sft']['assistant_val_ppl']:.2f} | FW2-BPC={m['fineweb2_unseen_bpc']['bpc']:.4f} | Aoz-BPC={m['aozora_ood_bpc']['bpc']:.4f}", flush=True)
                continue

            print(f"\n=== Training {cond} | Seed {seed} ===", flush=True)
            model, meta = train_condition(cond, seed, base_ckpt, ref_model if cond == "C5_kl_anchor" else None, train_tok, replay_chunks, device)
            met, hits = evaluate_all_axes(model, tok, val_tok, val_gen_prompts, jcqa_items, jnli_items, fw2_val_texts, aozora_val_chunks, device)
            payload = {"meta": meta, "metrics": met, "hits": hits}
            tmp = out_f.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, out_f)
            print(
                f"  [DONE {cond} s{seed} ({meta['train_sec']}s, {meta['peak_vram_gb']}GB)] "
                f"DollyPPL={met['dolly_sft']['assistant_val_ppl']:.2f} (Struct={met['dolly_sft']['structured_val_ppl']:.2f}, Creat={met['dolly_sft']['creative_val_ppl']:.2f}) | "
                f"JCQA={met['jcommonsenseqa']['acc_raw_pct']:.2f}%/{met['jcommonsenseqa']['acc_byte_norm_pct']:.2f}% | "
                f"JNLI={met['jnli']['acc_raw_pct']:.2f}% | FW2-BPC={met['fineweb2_unseen_bpc']['bpc']:.4f} | Aoz-BPC={met['aozora_ood_bpc']['bpc']:.4f} | "
                f"Rep4={met['generation_greedy']['mean_4gram_rep_pct']:.1f}% | EOS={met['generation_greedy']['eos_stop_rate_pct']:.1f}%",
                flush=True,
            )
            del model
            torch.cuda.empty_cache()

    print("\nAll requested runs finished cleanly!", flush=True)


if __name__ == "__main__":
    main()

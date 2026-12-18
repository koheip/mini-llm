"""
Cross-Model Generalization Replication Study on `llm-jp/llm-jp-3-150m`
(NII LLM-jp, LlamaForCausalLM, 155M params, 2.1T pretraining tokens, 99,584 vocab, UNTIED embed_tokens & lm_head).

Tests whether the three headline phenomena observed on our self-pretrained tied-embedding `Mini-Llama3-125M`
generalize to an independently pretrained, untied-embedding public Japanese LLM:
  1. Likelihood-Generation Decoupling under standard frozen-head LoRA (`E2_lora_r16_3ep`)
  2. Catastrophic Lexical Drift under standard PEFT `modules_to_save=["embed_tokens", "lm_head"]` (`E3_lora_r16_fullhead`)
  3. Pareto-optimal resolution via Special-Token-Only Embedding Adaptation (`E4_lora_r16_spectok`, +5,120 floats = 0.003%)

Uses the EXACT same deduplicated Dolly-15k-ja train/val split, 30 generation prompts, JGLUE JCommonsenseQA (1,119),
JGLUE JNLI (2,434), strictly unseen FineWeb-2 Modern Web BPC (71 docs), and Aozora Literary OOD BPC.
Results save atomically to `sft_retention_study/results_external/{cond}_s{seed}.json`.
"""

import argparse
import json
import math
import os
import random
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
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from distill_experiment import split_by_chunks
from pretrain_125m_ddp import get_cosine_lr
from sft_real_chat_eval import deduplicate_sft_rows, load_real_japanese_sft_data
from sft_retention_study.run_sft_study import (
    CREATIVE_CATS,
    JNLI_CHOICES,
    JNLI_LABEL_MAP,
    LoRALinear,
    STRUCTURED_CATS,
    seed_everything,
)

STUDY_DIR = Path(__file__).resolve().parent
CACHE_DIR = STUDY_DIR / "data_cache"
EXT_RESULTS_DIR = STUDY_DIR / "results_external"

MODEL_ID = "llm-jp/llm-jp-3-150m"
# Unused reserved vocabulary slots within llm-jp-3-150m's 99,584-row embedding/lm_head tables
EXT_USER_ID = 99574
EXT_ASST_ID = 99575


def inject_hf_llama_lora(model, r: int = 16, alpha: float = 32.0, unfreeze_head_mode: str = "none"):
    """
    Attach from-scratch LoRALinear adapters to all Attention (Q/K/V/O) & SwiGLU (gate/up/down) layers
    of a Hugging Face LlamaForCausalLM.
    unfreeze_head_mode:
      - 'none':     freeze embed_tokens and lm_head (standard LoRA)
      - 'full':     unfreeze full embed_tokens, lm_head, and final norm (standard PEFT modules_to_save)
      - 'special':  gradient-mask ONLY the 5 special control rows {BOS, EOS, PAD, USER, ASST}
                    in both embed_tokens and lm_head (zero lexical drift on 99,579 content rows)
    """
    for p in model.parameters():
        p.requires_grad_(False)

    for layer in model.model.layers:
        layer.self_attn.q_proj = LoRALinear(layer.self_attn.q_proj, r=r, alpha=alpha)
        layer.self_attn.k_proj = LoRALinear(layer.self_attn.k_proj, r=r, alpha=alpha)
        layer.self_attn.v_proj = LoRALinear(layer.self_attn.v_proj, r=r, alpha=alpha)
        layer.self_attn.o_proj = LoRALinear(layer.self_attn.o_proj, r=r, alpha=alpha)
        layer.mlp.gate_proj = LoRALinear(layer.mlp.gate_proj, r=r, alpha=alpha)
        layer.mlp.up_proj = LoRALinear(layer.mlp.up_proj, r=r, alpha=alpha)
        layer.mlp.down_proj = LoRALinear(layer.mlp.down_proj, r=r, alpha=alpha)

    hooks = []
    n_lora = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if unfreeze_head_mode == "full":
        model.model.embed_tokens.weight.requires_grad_(True)
        model.lm_head.weight.requires_grad_(True)
        model.model.norm.weight.requires_grad_(True)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    elif unfreeze_head_mode == "special":
        spec_ids = [1, 2, 4, EXT_USER_ID, EXT_ASST_ID]  # BOS, EOS, PAD, USER, ASST
        for mat in (model.model.embed_tokens.weight, model.lm_head.weight):
            mat.requires_grad_(True)
            mask = torch.zeros_like(mat)
            mask[spec_ids, :] = 1.0
            hooks.append(mat.register_hook(lambda g, m=mask: g * m))
        trainable = n_lora + 2 * len(spec_ids) * model.config.hidden_size
    else:
        trainable = n_lora

    return trainable, hooks


def merge_hf_llama_lora(model):
    for layer in model.model.layers:
        for parent, attr in [
            (layer.self_attn, "q_proj"), (layer.self_attn, "k_proj"),
            (layer.self_attn, "v_proj"), (layer.self_attn, "o_proj"),
            (layer.mlp, "gate_proj"), (layer.mlp, "up_proj"), (layer.mlp, "down_proj"),
        ]:
            mod = getattr(parent, attr)
            if isinstance(mod, LoRALinear):
                setattr(parent, attr, mod.merged_linear())


def tokenize_dolly_hf(row: dict, tok, max_len: int = 1024):
    inst = (row.get("instruction") or "").strip()
    inp = (row.get("input") or "").strip()
    out = (row.get("output") or "").strip()
    if not inst or not out:
        return None
    prompt = f"{inst}\n入力：{inp}" if inp else inst
    p_ids = [tok.bos_token_id, EXT_USER_ID] + tok.encode(prompt, add_special_tokens=False) + [EXT_ASST_ID]
    a_ids = tok.encode(out, add_special_tokens=False) + [tok.eos_token_id]
    if len(p_ids) >= max_len - 8:
        p_ids = p_ids[: max_len - 16] + [EXT_ASST_ID]
    full = (p_ids + a_ids)[: max_len + 1]
    if len(full) < 4:
        return None
    x_ids = full[:-1]
    y_ids = full[1:]
    prompt_y_len = max(0, len(p_ids) - 1)
    y_masked = [-100] * prompt_y_len + y_ids[prompt_y_len:]
    if all(t == -100 for t in y_masked):
        return None
    return x_ids, y_masked, (row.get("category") or "unknown")


def collate_hf(batch, pad_id: int, device: torch.device):
    max_len = max(len(x) for x, _, _ in batch)
    xb = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    yb = torch.full((len(batch), max_len), -100, dtype=torch.long)
    for i, (x, y, _) in enumerate(batch):
        xb[i, : len(x)] = torch.tensor(x, dtype=torch.long)
        yb[i, : len(y)] = torch.tensor(y, dtype=torch.long)
    return xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)


@torch.no_grad()
def eval_dolly_hf(model, val_tok: list, pad_id: int, device: torch.device, batch_size: int = 8) -> dict:
    model.eval()
    total_nll = 0.0
    total_toks = 0
    cat_nll = defaultdict(float)
    cat_toks = defaultdict(int)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    for b0 in range(0, len(val_tok), batch_size):
        batch = val_tok[b0 : b0 + batch_size]
        xb, yb = collate_hf(batch, pad_id, device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits = model(input_ids=xb, use_cache=False).logits
        logits_f = logits.float()
        for i, (_, _, cat) in enumerate(batch):
            loss_sum = float(F.cross_entropy(logits_f[i], yb[i], ignore_index=-100, reduction="sum").item())
            n_t = int((yb[i] != -100).sum().item())
            total_nll += loss_sum
            total_toks += n_t
            cat_nll[cat] += loss_sum
            cat_toks[cat] += n_t

    per_cat = {}
    for c in sorted(cat_toks):
        avg = cat_nll[c] / max(1, cat_toks[c])
        per_cat[c] = {"loss": round(avg, 4), "ppl": round(math.exp(min(avg, 20.0)), 2), "tokens": cat_toks[c]}

    struct_nll = sum(cat_nll[c] for c in STRUCTURED_CATS if c in cat_toks)
    struct_tok = sum(cat_toks[c] for c in STRUCTURED_CATS if c in cat_toks)
    creat_nll = sum(cat_nll[c] for c in CREATIVE_CATS if c in cat_toks)
    creat_tok = sum(cat_toks[c] for c in CREATIVE_CATS if c in cat_toks)
    avg_all = total_nll / max(1, total_toks)
    return {
        "assistant_val_loss": round(avg_all, 4),
        "assistant_val_ppl": round(math.exp(min(avg_all, 20.0)), 2),
        "structured_val_ppl": round(math.exp(min(struct_nll / max(1, struct_tok), 20.0)), 2),
        "creative_val_ppl": round(math.exp(min(creat_nll / max(1, creat_tok), 20.0)), 2),
        "assistant_tokens": total_toks,
        "per_category": per_cat,
    }


@torch.no_grad()
def eval_mc_hf(model, tok, items: list, device: torch.device, batch_size: int = 32):
    model.eval()
    t0 = time.perf_counter()
    flat_seqs = []
    for i, (prompt, choices, _) in enumerate(items):
        p_ids = [tok.bos_token_id] + tok.encode(prompt, add_special_tokens=False)
        for ci, ch in enumerate(choices):
            c_ids = tok.encode(ch, add_special_tokens=False)
            if not c_ids:
                flat_seqs.append((i, ci, [tok.bos_token_id, tok.pad_token_id], 0, 1))
                continue
            full = (p_ids + c_ids)[-1024:]
            c_len = min(len(c_ids), len(full) - 1)
            flat_seqs.append((i, ci, full, c_len, max(1, len(ch.encode("utf-8")))))

    n_items = len(items)
    n_choices = len(items[0][1])
    raw_mat = [[1e9] * n_choices for _ in range(n_items)]
    norm_mat = [[1e9] * n_choices for _ in range(n_items)]
    order = sorted(range(len(flat_seqs)), key=lambda k: len(flat_seqs[k][2]))
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    for b0 in range(0, len(order), batch_size):
        seqs = [flat_seqs[k] for k in order[b0 : b0 + batch_size]]
        max_len = max(len(s[2]) for s in seqs)
        x = torch.full((len(seqs), max_len), tok.pad_token_id, dtype=torch.long)
        for ri, (_, _, full, _, _) in enumerate(seqs):
            x[ri, : len(full)] = torch.tensor(full, dtype=torch.long)
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits = model(input_ids=x, use_cache=False).logits
        logits_f = logits.float()
        for ri, (item_i, ci, full, c_len, n_bytes) in enumerate(seqs):
            if c_len <= 0:
                continue
            L = len(full)
            nll = float(F.cross_entropy(logits_f[ri, L - c_len - 1 : L - 1], x[ri, L - c_len : L], reduction="sum").item())
            raw_mat[item_i][ci] = nll
            norm_mat[item_i][ci] = nll / float(n_bytes)

    hits_raw = [1 if int(min(range(n_choices), key=lambda k: raw_mat[i][k])) == items[i][2] else 0 for i in range(n_items)]
    hits_norm = [1 if int(min(range(n_choices), key=lambda k: norm_mat[i][k])) == items[i][2] else 0 for i in range(n_items)]
    summary = {
        "n_items": n_items,
        "acc_raw_pct": round(100.0 * sum(hits_raw) / n_items, 2),
        "acc_byte_norm_pct": round(100.0 * sum(hits_norm) / n_items, 2),
        "eval_sec": round(time.perf_counter() - t0, 1),
    }
    return summary, hits_raw, hits_norm


@torch.no_grad()
def eval_bpc_hf(model, tok, texts: list[str], device: torch.device, chunk_len: int = 512, batch_size: int = 16) -> dict:
    model.eval()
    chunks = []
    total_chars = 0
    total_bytes = 0
    for txt in texts:
        ids = tok.encode(txt, add_special_tokens=False)
        if len(ids) < 2:
            continue
        ids = [tok.bos_token_id] + ids
        total_chars += len(txt)
        total_bytes += len(txt.encode("utf-8"))
        for s0 in range(0, len(ids) - 1, chunk_len - 1):
            ch = ids[s0 : s0 + chunk_len]
            if len(ch) >= 2:
                chunks.append(ch)

    total_nll = 0.0
    total_toks = 0
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    for b0 in range(0, len(chunks), batch_size):
        batch = chunks[b0 : b0 + batch_size]
        max_len = max(len(c) for c in batch)
        x = torch.full((len(batch), max_len), tok.pad_token_id, dtype=torch.long)
        y = torch.full((len(batch), max_len), -100, dtype=torch.long)
        for ri, c in enumerate(batch):
            x[ri, : len(c) - 1] = torch.tensor(c[:-1], dtype=torch.long)
            y[ri, : len(c) - 1] = torch.tensor(c[1:], dtype=torch.long)
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits = model(input_ids=x, use_cache=False).logits
        loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100, reduction="sum")
        total_nll += float(loss.item())
        total_toks += int((y != -100).sum().item())

    bpc = (total_nll / math.log(2.0)) / max(1, total_chars)
    bpb = (total_nll / math.log(2.0)) / max(1, total_bytes)
    return {"bpc": round(bpc, 4), "bpb": round(bpb, 4), "char_ppl": round(2.0 ** bpc, 2), "total_chars": total_chars, "total_tokens": total_toks}


@torch.no_grad()
def eval_gen_hf(model, tok, prompts: list[str], device: torch.device, max_new_tokens: int = 96) -> dict:
    model.eval()
    eos_stops = 0
    rep4_rates = []
    lengths = []
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    for q in prompts:
        ids = [tok.bos_token_id, EXT_USER_ID] + tok.encode(q, add_special_tokens=False) + [EXT_ASST_ID]
        idx = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            gen = model.generate(
                input_ids=idx,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=tok.eos_token_id,
                pad_token_id=tok.pad_token_id,
                use_cache=True,
            )
        new_ids = gen[0, len(ids) :].tolist()
        if tok.eos_token_id in new_ids:
            eos_stops += 1
            new_ids = new_ids[: new_ids.index(tok.eos_token_id)]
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


def evaluate_all_hf(model, tok, val_tok, val_prompts, jcqa_items, jnli_items, fw2_val_texts, aozora_chunks, device):
    dolly_res = eval_dolly_hf(model, val_tok, tok.pad_token_id, device, batch_size=8)
    gen_res = eval_gen_hf(model, tok, val_prompts, device, max_new_tokens=96)
    jcqa_res, jcqa_raw, jcqa_norm = eval_mc_hf(model, tok, jcqa_items, device, batch_size=32)
    jnli_res, jnli_raw, jnli_norm = eval_mc_hf(model, tok, jnli_items, device, batch_size=32)
    fw2_bpc = eval_bpc_hf(model, tok, fw2_val_texts, device, chunk_len=512, batch_size=16)
    aoz_bpc = eval_bpc_hf(model, tok, aozora_chunks, device, chunk_len=512, batch_size=16)
    metrics = {
        "dolly_sft": dolly_res,
        "generation_greedy": gen_res,
        "jcommonsenseqa": jcqa_res,
        "jnli": jnli_res,
        "fineweb2_unseen_bpc": fw2_bpc,
        "aozora_ood_bpc": aoz_bpc,
    }
    hits = {"jcqa_raw": jcqa_raw, "jcqa_norm": jcqa_norm, "jnli_raw": jnli_raw, "jnli_norm": jnli_norm}
    return metrics, hits


def train_ext_condition(cond_name: str, seed: int, train_data: list, pad_id: int, device: torch.device):
    seed_everything(seed)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32, use_kernels=False).to(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    epochs = 3
    lr = 1.5e-4 if cond_name == "E1_full_sft_3ep" else 3.0e-4
    hooks = []
    base_emb_snap = None
    base_head_snap = None

    if cond_name == "E1_full_sft_3ep":
        trainable_params = sum(p.numel() for p in model.parameters())
    elif cond_name == "E2_lora_r16_3ep":
        trainable_params, hooks = inject_hf_llama_lora(model, r=16, alpha=32.0, unfreeze_head_mode="none")
    elif cond_name == "E3_lora_r16_fullhead":
        trainable_params, hooks = inject_hf_llama_lora(model, r=16, alpha=32.0, unfreeze_head_mode="full")
    elif cond_name == "E3b_lora_r16_fullhead_lowlr":
        trainable_params, hooks = inject_hf_llama_lora(model, r=16, alpha=32.0, unfreeze_head_mode="full")
    elif cond_name == "E4_lora_r16_spectok":
        base_emb_snap = model.model.embed_tokens.weight.detach().clone().cpu()
        base_head_snap = model.lm_head.weight.detach().clone().cpu()
        trainable_params, hooks = inject_hf_llama_lora(model, r=16, alpha=32.0, unfreeze_head_mode="special")
    else:
        raise ValueError(f"Unknown condition: {cond_name}")

    batch_size = 4
    grad_accum = 8
    eff_batch = batch_size * grad_accum
    steps_per_epoch = max(1, math.ceil(len(train_data) / eff_batch))
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(1, int(total_steps * 0.08))

    if cond_name == "E4_lora_r16_spectok":
        lora_decay = [p for n, p in model.named_parameters() if p.requires_grad and "embed_tokens" not in n and "lm_head" not in n]
        groups = [
            {"params": lora_decay, "weight_decay": 0.01, "lr_mult": 1.0},
            {"params": [model.model.embed_tokens.weight, model.lm_head.weight], "weight_decay": 0.0, "lr_mult": 1.0},
        ]
    elif cond_name == "E3b_lora_r16_fullhead_lowlr":
        lora_decay = [p for n, p in model.named_parameters() if p.requires_grad and "embed_tokens" not in n and "lm_head" not in n and ".norm." not in n]
        head_decay = [model.model.embed_tokens.weight, model.lm_head.weight]
        head_nodecay = [model.model.norm.weight]
        groups = [
            {"params": lora_decay, "weight_decay": 0.01, "lr_mult": 1.0},
            {"params": head_decay, "weight_decay": 0.01, "lr_mult": 0.1},
            {"params": head_nodecay, "weight_decay": 0.0, "lr_mult": 0.1},
        ]
    else:
        decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
        no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
        groups = [{"params": decay, "weight_decay": 0.01, "lr_mult": 1.0}, {"params": no_decay, "weight_decay": 0.0, "lr_mult": 1.0}]

    optimizer = torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=(device.type == "cuda"))
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    rng = random.Random(seed)
    order = list(range(len(train_data)))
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

        for idx0 in range(0, len(order), batch_size):
            batch = [train_data[i] for i in order[idx0 : idx0 + batch_size]]
            xb, yb = collate_hf(batch, pad_id, device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                # Exact-math masked lm_head: only project assistant tokens (yb != -100) to avoid giant 99.6k-vocab logits!
                hidden = model.model(input_ids=xb, use_cache=False).last_hidden_state
                valid = (yb != -100)
                if valid.any():
                    v_logits = model.lm_head(hidden[valid])
                    ce_loss = F.cross_entropy(v_logits.float(), yb[valid])
                    (ce_loss / grad_accum).backward()
                    accum_ce += float(ce_loss.item()) / grad_accum
                del hidden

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
                if device.type == "cuda" and global_step % 100 == 0:
                    torch.cuda.empty_cache()
                if global_step == 1 or global_step % max(1, total_steps // 4) == 0 or global_step == total_steps:
                    print(f"    [{cond_name} s{seed}] Ep {ep}/{epochs} Step {global_step:4d}/{total_steps} | SFT-CE: {accum_ce:.4f} | LR: {cur_lr:.2e}", flush=True)
                micro_count = 0
                accum_ce = 0.0

    for h in hooks:
        h.remove()

    if cond_name == "E4_lora_r16_spectok":
        # Verify bit-exact 0.0 lexical drift on all 99,579 non-special rows of BOTH embed_tokens and lm_head!
        spec_set = {1, 2, 4, EXT_USER_ID, EXT_ASST_ID}
        lex_idx = torch.tensor([i for i in range(model.config.vocab_size) if i not in spec_set], dtype=torch.long)
        d_emb = float((model.model.embed_tokens.weight.detach().cpu()[lex_idx] - base_emb_snap[lex_idx]).abs().max().item())
        d_head = float((model.lm_head.weight.detach().cpu()[lex_idx] - base_head_snap[lex_idx]).abs().max().item())
        assert d_emb == 0.0 and d_head == 0.0, f"Lexical drift detected in E4: emb={d_emb}, head={d_head}"

    if cond_name != "E1_full_sft_3ep":
        merge_hf_llama_lora(model)

    meta = {
        "model_id": MODEL_ID,
        "condition": cond_name,
        "seed": seed,
        "epochs": epochs,
        "lr": lr,
        "trainable_params": trainable_params,
        "total_params": sum(p.numel() for p in model.parameters()),
        "total_steps": global_step,
        "train_sec": round(time.perf_counter() - t0, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2) if device.type == "cuda" else 0.0,
    }
    return model.eval(), meta


def parse_args():
    p = argparse.ArgumentParser(description="Cross-model replication on llm-jp/llm-jp-3-150m")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 777])
    p.add_argument(
        "--conditions", type=str, nargs="+",
        default=["E0_base", "E1_full_sft_3ep", "E2_lora_r16_3ep", "E3_lora_r16_fullhead", "E3b_lora_r16_fullhead_lowlr", "E4_lora_r16_spectok"],
    )
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    EXT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    print("=" * 94)
    print(f"External Cross-Model Replication: {MODEL_ID} | Device: {gpu_name} | Seeds: {args.seeds}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)

    # Exact same deduplicated Dolly-15k-ja split (seed 42)
    raw_dolly = load_real_japanese_sft_data("kunishou/databricks-dolly-15k-ja")
    unique_dolly, dedup_removed = deduplicate_sft_rows(raw_dolly)
    rng_split = random.Random(42)
    rng_split.shuffle(unique_dolly)
    n_val = max(100, int(len(unique_dolly) * 0.05))
    val_rows = unique_dolly[:n_val]
    train_rows = unique_dolly[n_val:]

    train_tok = [x for r in train_rows if (x := tokenize_dolly_hf(r, tok, max_len=1024)) is not None]
    val_tok = [x for r in val_rows if (x := tokenize_dolly_hf(r, tok, max_len=1024)) is not None]
    val_prompts = [r["instruction"] for r in val_rows[:30]]

    jcqa_raw = [json.loads(l) for l in (CACHE_DIR / "jcommonsenseqa_valid.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    jcqa_items = [(f"質問：{r['question']}\n答え：", [r[f"choice{c}"] for c in range(5)], int(r["label"])) for r in jcqa_raw]
    jnli_raw = [json.loads(l) for l in (CACHE_DIR / "jnli_valid.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    jnli_items = [(f"前提：{r['sentence1']}\n仮説：{r['sentence2']}\n関係：", JNLI_CHOICES, JNLI_LABEL_MAP[r["label"]]) for r in jnli_raw]
    fw2_val_texts = [json.loads(l)["text"] for l in (CACHE_DIR / "val_fineweb2_ja.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    aozora_text = (ROOT / "aozora_corpus.txt").read_text(encoding="utf-8")
    _, aozora_val = split_by_chunks(aozora_text, val_ratio=0.1, chunk_len=2500)
    aozora_chunks = [aozora_val[i : i + 1000] for i in range(0, len(aozora_val), 1000) if aozora_val[i : i + 1000].strip()]

    if "E0_base" in args.conditions:
        out_base = EXT_RESULTS_DIR / "E0_base_s0.json"
        if args.force or not out_base.exists():
            print("\n=== Evaluating E0_base (llm-jp/llm-jp-3-150m) ===", flush=True)
            m_base = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32, use_kernels=False).to(device).eval()
            met, hits = evaluate_all_hf(m_base, tok, val_tok, val_prompts, jcqa_items, jnli_items, fw2_val_texts, aozora_chunks, device)
            payload = {"meta": {"model_id": MODEL_ID, "condition": "E0_base", "seed": 0, "trainable_params": 0, "total_params": sum(p.numel() for p in m_base.parameters()), "train_sec": 0.0}, "metrics": met, "hits": hits}
            out_base.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            del m_base
            torch.cuda.empty_cache()
        else:
            payload = json.loads(out_base.read_text(encoding="utf-8"))
        m = payload["metrics"]
        print(
            f"  [E0_base] DollyPPL={m['dolly_sft']['assistant_val_ppl']:.2f} | JCQA={m['jcommonsenseqa']['acc_raw_pct']:.2f}%/{m['jcommonsenseqa']['acc_byte_norm_pct']:.2f}% | "
            f"JNLI={m['jnli']['acc_raw_pct']:.2f}% | FW2-BPC={m['fineweb2_unseen_bpc']['bpc']:.4f} | Aoz-BPC={m['aozora_ood_bpc']['bpc']:.4f} | "
            f"Rep4={m['generation_greedy']['mean_4gram_rep_pct']:.1f}% | EOS={m['generation_greedy']['eos_stop_rate_pct']:.1f}%",
            flush=True,
        )

    train_conds = [c for c in args.conditions if c != "E0_base"]
    for seed in args.seeds:
        for cond in train_conds:
            out_f = EXT_RESULTS_DIR / f"{cond}_s{seed}.json"
            if out_f.exists() and not args.force:
                m = json.loads(out_f.read_text(encoding="utf-8"))["metrics"]
                print(f"  [SKIP existing {cond} s{seed}] DollyPPL={m['dolly_sft']['assistant_val_ppl']:.2f} | FW2-BPC={m['fineweb2_unseen_bpc']['bpc']:.4f}", flush=True)
                continue
            print(f"\n=== Training {cond} | Seed {seed} ===", flush=True)
            model, meta = train_ext_condition(cond, seed, train_tok, tok.pad_token_id, device)
            met, hits = evaluate_all_hf(model, tok, val_tok, val_prompts, jcqa_items, jnli_items, fw2_val_texts, aozora_chunks, device)
            payload = {"meta": meta, "metrics": met, "hits": hits}
            tmp = out_f.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, out_f)
            print(
                f"  [DONE {cond} s{seed} ({meta['train_sec']}s, {meta['peak_vram_gb']}GB)] "
                f"DollyPPL={met['dolly_sft']['assistant_val_ppl']:.2f} | JCQA={met['jcommonsenseqa']['acc_raw_pct']:.2f}%/{met['jcommonsenseqa']['acc_byte_norm_pct']:.2f}% | "
                f"JNLI={met['jnli']['acc_raw_pct']:.2f}% | FW2-BPC={met['fineweb2_unseen_bpc']['bpc']:.4f} | Aoz-BPC={met['aozora_ood_bpc']['bpc']:.4f} | "
                f"Rep4={met['generation_greedy']['mean_4gram_rep_pct']:.1f}% | EOS={met['generation_greedy']['eos_stop_rate_pct']:.1f}%",
                flush=True,
            )
            del model
            torch.cuda.empty_cache()

    print("\nExternal cross-model replication finished cleanly!", flush=True)


if __name__ == "__main__":
    main()

"""
Pre-Registered Follow-Up Study (Steps 1 & 2):
  1. 300-Prompt Stratified Greedy Generation Evaluation (with length controls & per-prompt outputs)
     across 4 primary LoRA head conditions x 5 seeds = 20 models:
       - C3_lora_r16_3ep   (Frozen head, 0x LR)
       - C3c_lora_r16_spc  (5 control rows, 1.0x LR, WD=0)
       - C3e_lora_r16_003  (Full head, 0.03x LR, WD=0.01)
       - C3f_lora_r16_001  (Full head, 0.01x LR, WD=0.01)
  2. Weight-Decay Isolation Control (C3g_lora_r16_emb_wd0):
       - Full tied embedding/head at 1.0x LR with weight_decay=0.0 (5 seeds)
       - Evaluates BOTH the full 5-axis suite (saved to results/C3g_lora_r16_emb_wd0_s{seed}.json)
         AND the 300-prompt generation suite!

Pre-registered primary comparisons: C3c vs C3, C3c vs C3e, C3c vs C3f.
Pre-registered primary metrics: Clean <eos> stop rate, 4-gram repetition rate,
and fixed-prefix 4-gram repetition (first 32 & 48 tokens) to rule out length confounding.
Every (cond, seed) saves atomically to `sft_retention_study/results_gen300/{cond}_s{seed}.json`.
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
    get_cosine_lr,
)
from sft_real_chat_eval import (
    collate_padded,
    deduplicate_sft_rows,
    load_real_japanese_sft_data,
    tokenize_sft_example,
)
from sft_retention_study.run_sft_study import (
    CACHE_DIR,
    JNLI_CHOICES,
    JNLI_LABEL_MAP,
    RESULTS_DIR,
    evaluate_all_axes,
    inject_lora,
    merge_lora_in_place,
    seed_everything,
    train_condition,
)

STUDY_DIR = Path(__file__).resolve().parent
GEN300_DIR = STUDY_DIR / "results_gen300"


def build_stratified_300_prompts(val_rows: list[dict], target_n: int = 300, seed: int = 42) -> list[dict]:
    """Deterministically sample 300 unseen Dolly-15k-ja validation prompts stratified across categories."""
    by_cat = defaultdict(list)
    for idx, r in enumerate(val_rows):
        cat = r.get("category") or "unknown"
        by_cat[cat].append({"val_idx": idx, "category": cat, "instruction": r["instruction"], "input": r.get("input") or ""})

    rng = random.Random(seed)
    cats = sorted(by_cat.keys())
    for c in cats:
        rng.shuffle(by_cat[c])

    selected = []
    # Round-robin stratified sampling until target_n prompts are collected
    ptrs = {c: 0 for c in cats}
    while len(selected) < target_n:
        progressed = False
        for c in cats:
            if ptrs[c] < len(by_cat[c]) and len(selected) < target_n:
                selected.append(by_cat[c][ptrs[c]])
                ptrs[c] += 1
                progressed = True
        if not progressed:
            break
    return selected


def ngram_rep_rate(ids: list[int], n: int = 4) -> float:
    if len(ids) < n:
        return 0.0
    ngrams = [tuple(ids[j : j + n]) for j in range(len(ids) - n + 1)]
    return 1.0 - (len(set(ngrams)) / float(len(ngrams)))


@torch.no_grad()
def eval_generation_300(
    model: MiniLlama3Scale,
    tokenizer: Tokenizer,
    prompt_records: list[dict],
    device: torch.device,
    max_new_tokens: int = 96,
) -> dict:
    """Evaluate 300 unseen prompts with per-prompt saving and length-controlled repetition metrics."""
    model.eval()
    t0 = time.perf_counter()
    per_prompt = []

    for rec in prompt_records:
        inst = rec["instruction"].strip()
        inp = rec["input"].strip()
        q = f"{inst}\n入力：{inp}" if inp else inst
        ids = [BOS_ID, USER_ID] + tokenizer.encode(q).ids[: 1024 - max_new_tokens - 4] + [ASSISTANT_ID]
        idx = torch.tensor([ids], dtype=torch.long, device=device)
        gen = model.generate(idx, max_new_tokens=max_new_tokens, temperature=0.0, eos_token_id=EOS_ID, repetition_penalty=1.0)
        raw_new = gen[0, len(ids) :].tolist()
        hit_eos = EOS_ID in raw_new
        clean_ids = raw_new[: raw_new.index(EOS_ID)] if hit_eos else raw_new
        gen_len = len(clean_ids)
        hit_max = (not hit_eos) and (len(raw_new) >= max_new_tokens)
        is_empty = gen_len < 4

        rep4_full = ngram_rep_rate(clean_ids, 4)
        rep4_p32 = ngram_rep_rate(clean_ids[:32], 4) if gen_len >= 32 else None
        rep4_p48 = ngram_rep_rate(clean_ids[:48], 4) if gen_len >= 48 else None

        per_prompt.append({
            "val_idx": rec["val_idx"],
            "category": rec["category"],
            "hit_eos": int(hit_eos),
            "hit_max": int(hit_max),
            "is_empty": int(is_empty),
            "gen_len": gen_len,
            "rep4_full": round(rep4_full * 100.0, 2),
            "rep4_p32": round(rep4_p32 * 100.0, 2) if rep4_p32 is not None else None,
            "rep4_p48": round(rep4_p48 * 100.0, 2) if rep4_p48 is not None else None,
        })

    n = len(per_prompt)
    p32_vals = [x["rep4_p32"] for x in per_prompt if x["rep4_p32"] is not None]
    p48_vals = [x["rep4_p48"] for x in per_prompt if x["rep4_p48"] is not None]
    summary = {
        "n_prompts": n,
        "eos_stop_rate_pct": round(100.0 * sum(x["hit_eos"] for x in per_prompt) / n, 2),
        "max_len_hit_pct": round(100.0 * sum(x["hit_max"] for x in per_prompt) / n, 2),
        "empty_rate_pct": round(100.0 * sum(x["is_empty"] for x in per_prompt) / n, 2),
        "mean_len_tokens": round(sum(x["gen_len"] for x in per_prompt) / n, 2),
        "mean_4gram_rep_pct": round(sum(x["rep4_full"] for x in per_prompt) / n, 2),
        "mean_4gram_rep_p32_pct": round(sum(p32_vals) / max(1, len(p32_vals)), 2),
        "n_ge_32": len(p32_vals),
        "mean_4gram_rep_p48_pct": round(sum(p48_vals) / max(1, len(p48_vals)), 2),
        "n_ge_48": len(p48_vals),
        "eval_sec": round(time.perf_counter() - t0, 1),
    }
    return {"summary": summary, "per_prompt": per_prompt}


def train_c3g_wd0(seed: int, base_ckpt: dict, train_data: list, device: torch.device):
    """C3g: Full tied token_embedding/lm_head + norm_f at 1.0x LR with weight_decay=0.0 (WD isolation control)."""
    seed_everything(seed)
    cfg = ScaleLlama3Config(**base_ckpt["model_cfg"])
    cfg.grad_checkpoint = True
    model = MiniLlama3Scale(cfg).to(device)
    model.load_state_dict({k: v.float() for k, v in base_ckpt["model_state"].items()})
    trainable_params = inject_lora(model, r=16, alpha=32.0, unfreeze_embed=True)

    epochs = 3
    lr = 3.0e-4
    batch_size = 8
    grad_accum = 4
    eff_batch = batch_size * grad_accum
    total_steps = max(1, math.ceil(len(train_data) / eff_batch)) * epochs
    warmup_steps = max(1, int(total_steps * 0.08))

    lora_decay = [p for n, p in model.named_parameters() if p.requires_grad and "token_embedding" not in n and "norm_f" not in n]
    groups = [
        {"params": lora_decay, "weight_decay": 0.01},
        {"params": [model.token_embedding.weight, model.norm_f.weight], "weight_decay": 0.0},
    ]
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
            xb, yb = collate_padded([train_data[i] for i in order[idx0 : idx0 + batch_size]], device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                _, ce_loss = model(xb, yb, ignore_index=-100)
                (ce_loss / grad_accum).backward()
            accum_ce += float(ce_loss.item()) / grad_accum
            micro_count += 1
            if micro_count == grad_accum or (idx0 + batch_size) >= len(order):
                cur_lr = get_cosine_lr(global_step, total_steps, warmup_steps, lr, lr * 0.1)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if global_step == 1 or global_step % max(1, total_steps // 4) == 0 or global_step == total_steps:
                    print(f"    [C3g_lora_r16_emb_wd0 s{seed}] Ep {ep}/{epochs} Step {global_step:4d}/{total_steps} | SFT-CE: {accum_ce:.4f} | LR: {cur_lr:.2e}", flush=True)
                micro_count = 0
                accum_ce = 0.0

    merge_lora_in_place(model)
    meta = {
        "condition": "C3g_lora_r16_emb_wd0",
        "seed": seed,
        "epochs": epochs,
        "lr": lr,
        "trainable_params": trainable_params,
        "total_steps": global_step,
        "embed_weight_decay": 0.0,
        "train_sec": round(time.perf_counter() - t0, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2) if device.type == "cuda" else 0.0,
    }
    return model.eval(), meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 777, 2025, 9999])
    p.add_argument(
        "--conditions", type=str, nargs="+",
        default=["C3_lora_r16_3ep", "C3c_lora_r16_spc", "C3e_lora_r16_003", "C3f_lora_r16_001", "C3g_lora_r16_emb_wd0"],
    )
    args = p.parse_args()

    GEN300_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    print("=" * 96)
    print(f"Pre-Registered 300-Prompt Gen + WD=0 Isolation | Seeds: {args.seeds}")
    print(f"Conditions: {args.conditions}")
    print("=" * 96, flush=True)

    base_ckpt = torch.load(ROOT / "mini_llama3_ja_125m_base_fp16.pt", map_location="cpu", weights_only=False)
    tok = Tokenizer.from_file(str(ROOT / "runs_125m_logs" / "tokenizer_ja_32k.json"))
    cfg = ScaleLlama3Config(**base_ckpt["model_cfg"])

    raw_dolly = load_real_japanese_sft_data("kunishou/databricks-dolly-15k-ja")
    unique_dolly, _ = deduplicate_sft_rows(raw_dolly)
    rng_split = random.Random(42)
    rng_split.shuffle(unique_dolly)
    n_val = max(100, int(len(unique_dolly) * 0.05))
    val_rows = unique_dolly[:n_val]
    train_rows = unique_dolly[n_val:]

    train_tok = [x for r in train_rows if (x := tokenize_sft_example(r, tok, max_len=cfg.block_size)) is not None]
    val_tok = [x for r in val_rows if (x := tokenize_sft_example(r, tok, max_len=cfg.block_size)) is not None]
    val_gen_prompts_30 = [r["instruction"] for r in val_rows[:30]]

    prompts_300 = build_stratified_300_prompts(val_rows, target_n=300, seed=42)
    (STUDY_DIR / "eval_300_prompts.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in prompts_300), encoding="utf-8"
    )
    print(f"[300-Prompt Suite] Saved {len(prompts_300)} stratified unseen prompts.", flush=True)

    # Load 5-axis suites for C3g full evaluation
    jcqa_raw = [json.loads(l) for l in (CACHE_DIR / "jcommonsenseqa_valid.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    jcqa_items = [(f"質問：{r['question']}\n答え：", [r[f"choice{c}"] for c in range(5)], int(r["label"])) for r in jcqa_raw]
    jnli_raw = [json.loads(l) for l in (CACHE_DIR / "jnli_valid.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    jnli_items = [(f"前提：{r['sentence1']}\n仮説：{r['sentence2']}\n関係：", JNLI_CHOICES, JNLI_LABEL_MAP[r["label"]]) for r in jnli_raw]
    fw2_val_texts = [json.loads(l)["text"] for l in (CACHE_DIR / "val_fineweb2_ja.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    aozora_text = (ROOT / "aozora_corpus.txt").read_text(encoding="utf-8")
    _, aozora_val = split_by_chunks(aozora_text, val_ratio=0.1, chunk_len=2500)
    aozora_val_chunks = [aozora_val[i : i + 1000] for i in range(0, len(aozora_val), 1000) if aozora_val[i : i + 1000].strip()]

    for seed in args.seeds:
        for cond in args.conditions:
            out_g = GEN300_DIR / f"{cond}_s{seed}.json"
            out_r = RESULTS_DIR / f"{cond}_s{seed}.json"
            need_full_r = (cond == "C3g_lora_r16_emb_wd0") and (not out_r.exists())
            if out_g.exists() and not need_full_r:
                s = json.loads(out_g.read_text(encoding="utf-8"))["summary"]
                print(f"  [SKIP existing {cond} s{seed}] EOS={s['eos_stop_rate_pct']}% | Rep4={s['mean_4gram_rep_pct']}% | P32={s['mean_4gram_rep_p32_pct']}% | Len={s['mean_len_tokens']}", flush=True)
                continue

            print(f"\n=== Running {cond} | Seed {seed} ===", flush=True)
            if cond == "C3g_lora_r16_emb_wd0":
                model, meta = train_c3g_wd0(seed, base_ckpt, train_tok, device)
                if not out_r.exists():
                    met, hits = evaluate_all_axes(model, tok, val_tok, val_gen_prompts_30, jcqa_items, jnli_items, fw2_val_texts, aozora_val_chunks, device)
                    tmp_r = out_r.with_suffix(".json.tmp")
                    tmp_r.write_text(json.dumps({"meta": meta, "metrics": met, "hits": hits}, ensure_ascii=False), encoding="utf-8")
                    os.replace(tmp_r, out_r)
                    print(
                        f"  [C3g 5-AXIS s{seed}] DollyPPL={met['dolly_sft']['assistant_val_ppl']:.2f} | "
                        f"FW2-BPC={met['fineweb2_unseen_bpc']['bpc']:.4f} | Aoz-BPC={met['aozora_ood_bpc']['bpc']:.4f} | "
                        f"JCQA-N={met['jcommonsenseqa']['acc_byte_norm_pct']:.2f}% | JNLI={met['jnli']['acc_raw_pct']:.2f}%",
                        flush=True,
                    )
            else:
                model, meta = train_condition(cond, seed, base_ckpt, None, train_tok, [], device)

            gen300 = eval_generation_300(model, tok, prompts_300, device, max_new_tokens=96)
            tmp_g = out_g.with_suffix(".json.tmp")
            tmp_g.write_text(json.dumps({"meta": meta, **gen300}, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp_g, out_g)
            s = gen300["summary"]
            print(
                f"  [DONE 300-GEN {cond} s{seed} ({s['eval_sec']}s)] "
                f"EOS={s['eos_stop_rate_pct']}% | MaxHit={s['max_len_hit_pct']}% | Empty={s['empty_rate_pct']}% | "
                f"Len={s['mean_len_tokens']} | Rep4={s['mean_4gram_rep_pct']}% | Rep4@32={s['mean_4gram_rep_p32_pct']}% | Rep4@48={s['mean_4gram_rep_p48_pct']}%",
                flush=True,
            )
            del model
            torch.cuda.empty_cache()

    print("\nAll 300-prompt generation & WD=0 runs finished cleanly!", flush=True)


if __name__ == "__main__":
    main()

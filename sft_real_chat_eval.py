"""
Real Public-Dataset Japanese Chat SFT & External Benchmark Evaluator

Directly replaces synthetic template-based post-training evaluation with real open
Japanese instruction-response data (`kunishou/databricks-dolly-15k-ja`, 15,015 pairs)
loaded from Hugging Face (supports both `datasets` and direct `huggingface_hub` download).

Features:
  - Strict 95% train / 5% held-out validation split (deterministic seed, zero template crafting).
  - Assistant-only cross-entropy loss masking (`ignore_index=-100` on `<|user|>` prompt & `<|pad|>`).
  - Before-vs-After SFT held-out Assistant Perplexity (overall + per-category breakdown).
  - Unfiltered free-form Japanese chat probes (including open questions like
    "君の正体を教えてくれる？" and general-knowledge / coding queries) saved to JSON.
  - Works on both 125M pretrained checkpoints (`pretrain_125m_ddp.py`) and local RTX 4070 Ti smoke tests.

Usage:
  # Full SFT on pretrained 125M checkpoint:
  python sft_real_chat_eval.py --ckpt runs/ja_llama3_125m/ckpt_best.pt --out-dir runs/ja_llama3_125m/sft

  # Local RTX 4070 Ti smoke test on smoke checkpoint:
  python sft_real_chat_eval.py --ckpt runs/smoke_125m/ckpt_latest.pt --out-dir runs/smoke_125m/sft --smoke-test
"""

import argparse
import json
import math
import os
import random
import re
import time
import unicodedata
import warnings
from collections import defaultdict
from pathlib import Path

warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
import torch
from tokenizers import Tokenizer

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

FREEFORM_PROBES = [
    "君の正体を教えてくれる？",
    "日本の首都はどこですか？簡潔に答えてください。",
    "機械学習における過学習とは何ですか？",
    "Pythonでリストの要素を逆順にする方法を教えてください。",
    "夏目漱石の代表的な小説を2つ挙げてください。",
]


def _norm_key(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text or "").strip()).lower()


def deduplicate_sft_rows(rows: list[dict]) -> tuple[list[dict], int]:
    """Deduplicate by normalized (instruction, input) BEFORE train/val split to prevent leakage."""
    seen: set[tuple[str, str]] = set()
    unique: list[dict] = []
    for r in rows:
        key = (_norm_key(r.get("instruction", "")), _norm_key(r.get("input", "")))
        if key in seen:
            continue
        seen.add(key)
        unique.append(r)
    return unique, len(rows) - len(unique)


def load_real_japanese_sft_data(dataset_repo: str = "kunishou/databricks-dolly-15k-ja") -> list[dict]:
    """Load real open Japanese instruction-response pairs from Hugging Face."""
    rows: list[dict] = []

    # Path 1: Hugging Face `datasets` library (if installed)
    try:
        from datasets import load_dataset

        ds = load_dataset(dataset_repo, split="train")
        for r in ds:
            inst = str(r.get("instruction", "")).strip()
            inp = str(r.get("input", r.get("context", "")) or "").strip()
            out = str(r.get("output", r.get("response", ""))).strip()
            cat = str(r.get("category", "general") or "general").strip()
            if inst and out:
                rows.append({"instruction": inst, "input": inp, "output": out, "category": cat})
        if rows:
            return rows
    except Exception:
        pass

    # Path 2: Direct `huggingface_hub` JSON download (works without `datasets` installed!)
    from huggingface_hub import hf_hub_download

    candidates = [
        ("kunishou/databricks-dolly-15k-ja", "databricks-dolly-15k-ja.json"),
        ("fujiki/japanese_alpaca_data", "japanese_alpaca_data.json"),
    ]
    if dataset_repo not in [c[0] for c in candidates]:
        candidates.insert(0, (dataset_repo, f"{dataset_repo.split('/')[-1]}.json"))

    last_err = None
    for repo, fname in candidates:
        try:
            local_json = hf_hub_download(repo_id=repo, filename=fname, repo_type="dataset")
            raw = json.loads(Path(local_json).read_text(encoding="utf-8"))
            for r in raw:
                inst = str(r.get("instruction", "")).strip()
                inp = str(r.get("input", r.get("context", "")) or "").strip()
                out = str(r.get("output", r.get("response", ""))).strip()
                cat = str(r.get("category", "general") or "general").strip()
                if inst and out:
                    rows.append({"instruction": inst, "input": inp, "output": out, "category": cat})
            if rows:
                print(f"[Data] Loaded {len(rows):,} real Japanese instruction pairs from `{repo}/{fname}`.", flush=True)
                return rows
        except Exception as e:
            last_err = e

    raise RuntimeError(f"Failed to download real Japanese SFT dataset from Hugging Face: {last_err}")


def tokenize_sft_example(ex: dict, tokenizer: Tokenizer, max_len: int) -> tuple[list[int], list[int], str] | None:
    """
    Format: <|bos|><|user|>{prompt}<|assistant|>{response}<|eos|>
    Returns (input_ids, target_ids_with_prompt_masked_to_-100, category).
    """
    prompt_text = ex["instruction"]
    if ex.get("input"):
        prompt_text = f"{prompt_text}\n\n参考情報:\n{ex['input']}"

    prompt_ids = [BOS_ID, USER_ID] + tokenizer.encode(prompt_text).ids + [ASSISTANT_ID]
    resp_ids = tokenizer.encode(ex["output"]).ids + [EOS_ID]

    # Reserve at least 16 tokens for assistant response
    if len(prompt_ids) >= max_len - 16:
        prompt_ids = prompt_ids[: max_len - 17] + [ASSISTANT_ID]

    full = (prompt_ids + resp_ids)[: max_len + 1]
    if len(full) <= len(prompt_ids) + 1:
        return None

    x = full[:-1]
    y = full[1:]
    # Mask everything before the first assistant response token
    prompt_mask_len = len(prompt_ids) - 1
    for i in range(min(prompt_mask_len, len(y))):
        y[i] = -100
    return x, y, ex.get("category", "general")


def collate_padded(batch: list[tuple[list[int], list[int], str]], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    max_t = max(len(x) for x, _, _ in batch)
    B = len(batch)
    x_t = torch.full((B, max_t), PAD_ID, dtype=torch.long)
    y_t = torch.full((B, max_t), -100, dtype=torch.long)
    for i, (x, y, _) in enumerate(batch):
        x_t[i, : len(x)] = torch.tensor(x, dtype=torch.long)
        y_t[i, : len(y)] = torch.tensor(y, dtype=torch.long)
    return x_t.to(device), y_t.to(device)


@torch.no_grad()
def evaluate_sft_heldout(
    model: MiniLlama3Scale,
    val_examples: list[tuple[list[int], list[int], str]],
    batch_size: int,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> dict:
    model.eval()
    total_nll = 0.0
    total_toks = 0
    cat_nll: dict[str, float] = defaultdict(float)
    cat_toks: dict[str, int] = defaultdict(int)

    for i in range(0, len(val_examples), batch_size):
        chunk = val_examples[i : i + batch_size]
        xb, yb = collate_padded(chunk, device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits, _ = model(xb)
        per_tok = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            yb.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).view(yb.shape)
        valid = yb != -100
        total_nll += float(per_tok[valid].sum().item())
        total_toks += int(valid.sum().item())

        for b_idx, (_, _, cat) in enumerate(chunk):
            m = valid[b_idx]
            cat_nll[cat] += float(per_tok[b_idx][m].sum().item())
            cat_toks[cat] += int(m.sum().item())

    avg_loss = total_nll / max(1, total_toks)
    per_cat = {}
    for cat in sorted(cat_toks.keys()):
        cl = cat_nll[cat] / max(1, cat_toks[cat])
        per_cat[cat] = {"loss": round(cl, 4), "ppl": round(math.exp(min(cl, 20.0)), 2), "tokens": cat_toks[cat]}

    return {
        "assistant_val_loss": round(avg_loss, 4),
        "assistant_val_ppl": round(math.exp(min(avg_loss, 20.0)), 2),
        "assistant_val_tokens": total_toks,
        "per_category": per_cat,
    }


@torch.no_grad()
def run_freeform_probes(
    model: MiniLlama3Scale,
    tokenizer: Tokenizer,
    device: torch.device,
    max_new_tokens: int = 80,
) -> list[dict]:
    model.eval()
    outputs = []
    for prompt in FREEFORM_PROBES:
        ids = [BOS_ID, USER_ID] + tokenizer.encode(prompt).ids + [ASSISTANT_ID]
        idx = torch.tensor([ids], dtype=torch.long, device=device)
        gen = model.generate(idx, max_new_tokens=max_new_tokens, temperature=0.7, top_k=40, eos_token_id=EOS_ID)
        new_ids = gen[0, len(ids) :].tolist()
        if EOS_ID in new_ids:
            new_ids = new_ids[: new_ids.index(EOS_ID)]
        reply = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        outputs.append({"prompt": prompt, "reply": reply})
    return outputs


def parse_args():
    p = argparse.ArgumentParser(description="Real Public-Dataset Japanese Chat SFT & External Evaluator")
    p.add_argument("--ckpt", type=str, required=True, help="Path to pretrained MiniLlama3Scale checkpoint (.pt)")
    p.add_argument("--tokenizer-path", type=str, default="", help="Optional override for tokenizer JSON path")
    p.add_argument("--dataset", type=str, default="kunishou/databricks-dolly-15k-ja")
    p.add_argument("--out-dir", type=str, default="runs/sft_dolly_ja")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--val-ratio", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--smoke-test", action="store_true", help="Fast local verification on 256 train / 64 val real Dolly-15k-ja pairs")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    ckpt_path = Path(args.ckpt)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ScaleLlama3Config(**ckpt["model_cfg"])
    if args.grad_checkpoint or args.smoke_test:
        cfg.grad_checkpoint = True
    model = MiniLlama3Scale(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])

    tok_path = Path(args.tokenizer_path) if args.tokenizer_path else Path(ckpt["tokenizer_path"])
    tokenizer = Tokenizer.from_file(str(tok_path))

    raw_rows = load_real_japanese_sft_data(args.dataset)
    raw_count = len(raw_rows)
    unique_rows, dedup_removed = deduplicate_sft_rows(raw_rows)
    print(f"[Dedup] Raw={raw_count:,} -> Unique={len(unique_rows):,} (removed {dedup_removed:,} duplicate prompts before split)", flush=True)

    rng = random.Random(args.seed)
    rng.shuffle(unique_rows)

    tokenized = []
    for r in unique_rows:
        item = tokenize_sft_example(r, tokenizer, max_len=cfg.block_size)
        if item is not None:
            tokenized.append(item)

    if args.smoke_test:
        train_data = tokenized[:128]
        val_data = tokenized[128:160]
        args.epochs = 1
        args.batch_size = 2
        args.grad_accum = 4
    else:
        n_val = max(100, int(len(tokenized) * args.val_ratio))
        val_data = tokenized[:n_val]
        train_data = tokenized[n_val:]

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    print("=" * 88)
    print(f"Real-Data Japanese Chat SFT | Model: {model.count_parameters()/1e6:.2f}M | Dataset: {args.dataset}")
    print(f"Split: Train={len(train_data):,} / Held-Out Val={len(val_data):,} | Device={device}")
    print("=" * 88, flush=True)

    pre_eval = evaluate_sft_heldout(model, val_data, args.batch_size, device, use_amp, amp_dtype)
    pre_probes = run_freeform_probes(model, tokenizer, device, max_new_tokens=48 if args.smoke_test else 96)
    print(
        f"[Before SFT] Held-Out Dolly-15k-ja Assistant ValLoss={pre_eval['assistant_val_loss']:.4f} | "
        f"ValPPL={pre_eval['assistant_val_ppl']:.2f}",
        flush=True,
    )

    optimizer = build_optimizer(model, args.lr, args.weight_decay, device.type)
    eff_batch = args.batch_size * args.grad_accum
    steps_per_epoch = max(1, math.ceil(len(train_data) / eff_batch))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(total_steps * 0.08))

    global_step = 0
    t0 = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        rng.shuffle(train_data)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        micro_count = 0
        accum_loss = 0.0

        for idx in range(0, len(train_data), args.batch_size):
            batch = train_data[idx : idx + args.batch_size]
            xb, yb = collate_padded(batch, device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                _, loss = model(xb, yb, ignore_index=-100)
                loss_scaled = loss / args.grad_accum
            loss_scaled.backward()
            accum_loss += float(loss.item()) / args.grad_accum
            micro_count += 1

            is_last = (idx + args.batch_size) >= len(train_data)
            if micro_count == args.grad_accum or is_last:
                lr = get_cosine_lr(global_step, total_steps, warmup_steps, args.lr, args.lr * 0.1)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if global_step == 1 or global_step % max(1, total_steps // 6) == 0 or global_step == total_steps:
                    print(
                        f"  Epoch {ep}/{args.epochs} | Step {global_step:4d}/{total_steps} | "
                        f"Assistant CE: {accum_loss:.4f} | LR: {lr:.2e}",
                        flush=True,
                    )
                micro_count = 0
                accum_loss = 0.0

    post_eval = evaluate_sft_heldout(model, val_data, args.batch_size, device, use_amp, amp_dtype)
    post_probes = run_freeform_probes(model, tokenizer, device, max_new_tokens=48 if args.smoke_test else 96)
    elapsed = round(time.perf_counter() - t0, 1)

    print(
        f"[After  SFT] Held-Out Dolly-15k-ja Assistant ValLoss={post_eval['assistant_val_loss']:.4f} | "
        f"ValPPL={post_eval['assistant_val_ppl']:.2f} ({elapsed}s)",
        flush=True,
    )

    sft_ckpt = out_dir / "ckpt_sft_dolly_ja.pt"
    tmp = sft_ckpt.with_suffix(".pt.tmp")
    torch.save(
        {
            "model_cfg": ckpt["model_cfg"],
            "model_state": model.state_dict(),
            "tokenizer_path": str(tok_path),
            "dataset": args.dataset,
            "before_sft": pre_eval,
            "after_sft": post_eval,
        },
        tmp,
    )
    os.replace(tmp, sft_ckpt)

    report = {
        "ckpt_source": str(ckpt_path),
        "dataset": args.dataset,
        "raw_examples": raw_count,
        "dedup_removed": dedup_removed,
        "unique_examples": len(unique_rows),
        "train_examples": len(train_data),
        "val_examples": len(val_data),
        "smoke_test": args.smoke_test,
        "train_sec": elapsed,
        "before_sft": pre_eval,
        "after_sft": post_eval,
        "freeform_probes_before": pre_probes,
        "freeform_probes_after": post_probes,
    }
    report_path = out_dir / "sft_eval_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved SFT checkpoint -> {sft_ckpt}\nSaved external eval report -> {report_path}", flush=True)


if __name__ == "__main__":
    main()

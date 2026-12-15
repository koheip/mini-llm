"""
External Japanese Benchmark & Tokenizer-Agnostic Fair BPC/BPB Evaluation Suite (125M vs rinna-110M)

Evaluates our from-scratch 125.26M Mini-Llama3 models (Base & Dolly-15k-ja SFT) head-to-head
against the public ~110M Japanese baseline (`rinna/japanese-gpt2-small`, MIT license) on:
  1. JGLUE `JCommonsenseQA` v1.1 validation set (1,119 real 5-choice questions; random = 20.0%)
     via standard 0-shot choice log-likelihood (both raw sum NLL and UTF-8 byte-normalized NLL).
  2. Tokenizer-agnostic Bits-Per-Character (BPC) & Bits-Per-UTF-8-Byte (BPB) on two shared
     held-out Japanese text suites:
       - Suite A: Modern Japanese held-out `databricks-dolly-15k-ja` responses (200 unseen texts)
       - Suite B: Literary Japanese held-out Aozora Bunko validation split (25,000 chars)
  3. Reproducible free-form decoding ablation (`repetition_penalty=1.0` vs `1.2`) using
     `MiniLlama3Scale.generate()` directly from `pretrain_125m_ddp.py`.

Outputs:
  - runs_125m_logs/external_benchmark_125m.json
  - runs_125m_logs/decoding_ablation_125m.json
"""

import json
import math
import random
import time
import urllib.request
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer

from distill_experiment import split_by_chunks
from pretrain_125m_ddp import (
    ASSISTANT_ID,
    BOS_ID,
    EOS_ID,
    USER_ID,
    MiniLlama3Scale,
    ScaleLlama3Config,
)
from sft_real_chat_eval import (
    FREEFORM_PROBES,
    deduplicate_sft_rows,
    load_real_japanese_sft_data,
)

JCOMMONSENSEQA_URL = (
    "https://raw.githubusercontent.com/yahoojapan/JGLUE/v1.1.0/datasets/jcommonsenseqa-v1.1/valid-v1.1.json"
)


def load_jcommonsenseqa(cache_path: Path) -> list[dict]:
    if not cache_path.exists():
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(JCOMMONSENSEQA_URL, str(cache_path))
    rows = []
    for line in cache_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


class MiniLlama3Wrapper:
    def __init__(self, name: str, ckpt_path: Path, tok_path: Path, device: str):
        self.name = name
        self.device = device
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        self.cfg = ScaleLlama3Config(**ck["model_cfg"])
        self.model = MiniLlama3Scale(self.cfg).to(device).eval()
        self.model.load_state_dict({k: v.float() for k, v in ck["model_state"].items()})
        self.tok = Tokenizer.from_file(str(tok_path))
        self.n_params = self.model.count_parameters()
        self.block_size = self.cfg.block_size
        self.bos_id = BOS_ID

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text).ids

    def unk_rate(self, ids: list[int]) -> float:
        return 0.0  # Byte-level BPE has 0% OOV

    @torch.no_grad()
    def logits_of(self, ids: list[int]) -> torch.Tensor:
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(self.device == "cuda")):
            logits, _ = self.model(x)
        return logits[0].float()


class HFGPT2Wrapper:
    def __init__(self, repo_id: str, device: str):
        self.name = repo_id
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(repo_id, use_fast=False)
        self.model = AutoModelForCausalLM.from_pretrained(repo_id).to(device).eval()
        self.n_params = sum(p.numel() for p in self.model.parameters())
        self.block_size = int(getattr(self.model.config, "n_positions", 1024))
        self.bos_id = self.tok.bos_token_id
        self.unk_id = self.tok.unk_token_id

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False)

    def unk_rate(self, ids: list[int]) -> float:
        if not ids or self.unk_id is None:
            return 0.0
        return sum(1 for i in ids if i == self.unk_id) / float(len(ids))

    @torch.no_grad()
    def logits_of(self, ids: list[int]) -> torch.Tensor:
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(self.device == "cuda")):
            out = self.model(x).logits
        return out[0].float()


@torch.no_grad()
def eval_jcommonsenseqa(wrapper, rows: list[dict]) -> dict:
    """Standard 0-shot log-likelihood evaluation on 5-choice JCommonsenseQA."""
    correct_raw = 0
    correct_norm = 0
    t0 = time.perf_counter()

    for row in rows:
        prompt = f"質問：{row['question']}\n答え："
        p_ids = wrapper.encode(prompt)
        if wrapper.bos_id is not None:
            p_ids = [wrapper.bos_id] + p_ids

        raw_scores = []
        norm_scores = []
        for ci in range(5):
            choice = row[f"choice{ci}"]
            c_ids = wrapper.encode(choice)
            if not c_ids:
                raw_scores.append(1e9)
                norm_scores.append(1e9)
                continue
            full_ids = (p_ids + c_ids)[-wrapper.block_size :]
            c_len = min(len(c_ids), len(full_ids) - 1)
            logits = wrapper.logits_of(full_ids)
            # Log-probs for predicting the choice tokens conditioned on the prompt
            pred_logits = logits[-(c_len + 1) : -1]
            targets = torch.tensor(full_ids[-c_len:], dtype=torch.long, device=logits.device)
            nll = float(F.cross_entropy(pred_logits, targets, reduction="sum").item())
            raw_scores.append(nll)
            n_bytes = max(1, len(choice.encode("utf-8")))
            norm_scores.append(nll / n_bytes)

        label = int(row["label"])
        if int(min(range(5), key=lambda k: raw_scores[k])) == label:
            correct_raw += 1
        if int(min(range(5), key=lambda k: norm_scores[k])) == label:
            correct_norm += 1

    n = len(rows)
    return {
        "n_questions": n,
        "random_baseline_pct": 20.0,
        "acc_raw_pct": round(100.0 * correct_raw / n, 2),
        "acc_byte_norm_pct": round(100.0 * correct_norm / n, 2),
        "eval_sec": round(time.perf_counter() - t0, 1),
    }


@torch.no_grad()
def eval_fair_bpc_bpb(wrapper, texts: list[str], max_chunk_tokens: int = 512) -> dict:
    """Tokenizer-agnostic Bits Per Character (BPC) & Bits Per UTF-8 Byte (BPB) over shared texts."""
    total_nll_nats = 0.0
    total_tokens = 0
    total_chars = 0
    total_bytes = 0
    total_unk = 0

    for txt in texts:
        ids = wrapper.encode(txt)
        if len(ids) < 2:
            continue
        if wrapper.bos_id is not None:
            ids = [wrapper.bos_id] + ids
        total_chars += len(txt)
        total_bytes += len(txt.encode("utf-8"))
        total_unk += int(round(wrapper.unk_rate(ids) * len(ids)))

        # Non-overlapping contiguous blocks up to max_chunk_tokens
        stride = min(max_chunk_tokens, wrapper.block_size)
        for s0 in range(0, len(ids) - 1, stride - 1):
            chunk = ids[s0 : s0 + stride]
            if len(chunk) < 2:
                break
            logits = wrapper.logits_of(chunk)
            targets = torch.tensor(chunk[1:], dtype=torch.long, device=logits.device)
            nll = float(F.cross_entropy(logits[:-1], targets, reduction="sum").item())
            total_nll_nats += nll
            total_tokens += len(chunk) - 1

    ln2 = math.log(2.0)
    bpc = (total_nll_nats / ln2) / max(1, total_chars)
    bpb = (total_nll_nats / ln2) / max(1, total_bytes)
    tok_ppl = math.exp(min(total_nll_nats / max(1, total_tokens), 20.0))
    return {
        "bpc": round(bpc, 4),
        "bpb": round(bpb, 4),
        "char_ppl": round(2.0 ** bpc, 2),
        "token_ppl": round(tok_ppl, 2),
        "total_chars": total_chars,
        "total_bytes": total_bytes,
        "total_tokens": total_tokens,
        "unk_pct": round(100.0 * total_unk / max(1, total_tokens), 2),
    }


@torch.no_grad()
def run_reproducible_decoding_ablation(sft_wrapper: MiniLlama3Wrapper, out_path: Path) -> dict:
    """Reproduce decoding comparison using MiniLlama3Scale.generate(..., repetition_penalty=...)."""
    results = {}
    for rp in [1.0, 1.2]:
        probes = []
        for q in FREEFORM_PROBES:
            ids = [BOS_ID, USER_ID] + sft_wrapper.encode(q) + [ASSISTANT_ID]
            idx = torch.tensor([ids], dtype=torch.long, device=sft_wrapper.device)
            torch.manual_seed(42)
            gen = sft_wrapper.model.generate(
                idx,
                max_new_tokens=80,
                temperature=0.7,
                top_k=40,
                eos_token_id=EOS_ID,
                repetition_penalty=rp,
            )
            new_ids = gen[0, len(ids) :].tolist()
            if EOS_ID in new_ids:
                new_ids = new_ids[: new_ids.index(EOS_ID)]
            reply = sft_wrapper.tok.decode(new_ids, skip_special_tokens=True).strip()
            probes.append({"prompt": q, "reply": reply})
        results[f"rep_penalty_{rp:.1f}"] = probes

    payload = {
        "script": "eval_125m_benchmarks.py (calls MiniLlama3Scale.generate in pretrain_125m_ddp.py)",
        "checkpoint": "mini_llama3_ja_125m_sft_fp16.pt",
        "decoding_params": {"temperature": 0.7, "top_k": 40, "max_new_tokens": 80, "seed": 42},
        "ablation": results,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def main():
    base_dir = Path(__file__).parent
    log_dir = base_dir / "runs_125m_logs"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    print("=" * 92)
    print(f"External Japanese Benchmark Suite | Device: {device.upper()} ({gpu_name})")
    print("=" * 92, flush=True)

    # 1. Load JGLUE JCommonsenseQA v1.1 validation set (1,119 questions)
    jcqa_cache = base_dir / "runs" / "jcommonsenseqa_valid_v1.1.json"
    jcqa_rows = load_jcommonsenseqa(jcqa_cache)
    print(f"[JCommonsenseQA] Loaded {len(jcqa_rows):,} validation questions (5-choice, random=20.0%).", flush=True)

    # 2. Build shared held-out Japanese text suites for tokenizer-agnostic BPC/BPB
    raw_dolly = load_real_japanese_sft_data("kunishou/databricks-dolly-15k-ja")
    unique_dolly, _ = deduplicate_sft_rows(raw_dolly)
    random.Random(42).shuffle(unique_dolly)
    n_val = max(100, int(len(unique_dolly) * 0.05))
    dolly_val_texts = [
        f"{r['instruction']}\n{r['output']}" for r in unique_dolly[: min(200, n_val)]
    ]

    aozora_text = (base_dir / "aozora_corpus.txt").read_text(encoding="utf-8")
    _, aozora_val = split_by_chunks(aozora_text, val_ratio=0.1, chunk_len=2500)
    aozora_val_chunks = [aozora_val[i : i + 1000] for i in range(0, len(aozora_val), 1000) if aozora_val[i : i + 1000].strip()]

    tok_path = log_dir / "tokenizer_ja_32k.json"
    wrappers = [
        MiniLlama3Wrapper("Mini-Llama3-125M Base (2.5B FineWeb-2)", base_dir / "mini_llama3_ja_125m_base_fp16.pt", tok_path, device),
        MiniLlama3Wrapper("Mini-Llama3-125M SFT (Dolly-15k-ja)", base_dir / "mini_llama3_ja_125m_sft_fp16.pt", tok_path, device),
        HFGPT2Wrapper("rinna/japanese-gpt2-small", device),
    ]

    report = {
        "device": gpu_name,
        "jcommonsenseqa_source": JCOMMONSENSEQA_URL,
        "models": {},
    }

    for w in wrappers:
        print(f"\n--- Evaluating: {w.name} ({w.n_params:,} params) ---", flush=True)
        jcqa_res = eval_jcommonsenseqa(w, jcqa_rows)
        bpc_dolly = eval_fair_bpc_bpb(w, dolly_val_texts)
        bpc_aozora = eval_fair_bpc_bpb(w, aozora_val_chunks)
        report["models"][w.name] = {
            "params": w.n_params,
            "jcommonsenseqa": jcqa_res,
            "heldout_dolly_modern_ja": bpc_dolly,
            "heldout_aozora_literary_ja": bpc_aozora,
        }
        print(
            f"  JCommonsenseQA: raw={jcqa_res['acc_raw_pct']:.2f}% | byte_norm={jcqa_res['acc_byte_norm_pct']:.2f}% ({jcqa_res['eval_sec']}s)\n"
            f"  Modern Ja (Dolly Val):    BPC={bpc_dolly['bpc']:.4f} | BPB={bpc_dolly['bpb']:.4f} | CharPPL={bpc_dolly['char_ppl']:.2f} | UNK={bpc_dolly['unk_pct']:.2f}%\n"
            f"  Literary Ja (Aozora Val): BPC={bpc_aozora['bpc']:.4f} | BPB={bpc_aozora['bpb']:.4f} | CharPPL={bpc_aozora['char_ppl']:.2f} | UNK={bpc_aozora['unk_pct']:.2f}%",
            flush=True,
        )

    # 3. Reproduce decoding_ablation_125m.json using MiniLlama3Scale.generate()
    sft_w = wrappers[1]
    dec = run_reproducible_decoding_ablation(sft_w, log_dir / "decoding_ablation_125m.json")
    print("\n--- Reproducible Decoding Ablation (rep_penalty=1.2 via MiniLlama3Scale.generate) ---", flush=True)
    for p in dec["ablation"]["rep_penalty_1.2"]:
        print(f"  Q: {p['prompt']}\n  A: {p['reply']}", flush=True)

    out_bench = log_dir / "external_benchmark_125m.json"
    out_bench.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved external benchmark report -> {out_bench}", flush=True)


if __name__ == "__main__":
    main()

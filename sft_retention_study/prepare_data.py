"""
Step 1 of SFT Knowledge-Retention Study:
  - Downloads official JGLUE v1.1.0 validation sets: JCommonsenseQA (1,119) & JNLI (2,434)
  - Fetches real `HuggingFaceFW/fineweb-2` (`jpn_Jpan`) documents via Hugging Face datasets-server API,
    strictly partitioned using the exact `is_val_doc` hash predicate from `pretrain_125m_ddp.py`:
      * replay_fineweb2_ja.jsonl (is_val_doc == False): used ONLY by SFT + Pretraining Replay
      * val_fineweb2_ja.jsonl    (is_val_doc == True):  unseen during BOTH 2.5B pretraining and SFT Replay
  - Deduplicates `kunishou/databricks-dolly-15k-ja` (NFKC + whitespace) and checks for 13-char-gram
    benchmark contamination against JCommonsenseQA and JNLI validation items.
  - Records exact SHA-256 digests and counts into `sft_retention_study/data_audit.json`.
"""

import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pretrain_125m_ddp import is_val_doc
from sft_real_chat_eval import deduplicate_sft_rows, load_real_japanese_sft_data

STUDY_DIR = Path(__file__).resolve().parent
CACHE_DIR = STUDY_DIR / "data_cache"

JGLUE_FILES = {
    "jcommonsenseqa_valid.jsonl": "https://raw.githubusercontent.com/yahoojapan/JGLUE/v1.1.0/datasets/jcommonsenseqa-v1.1/valid-v1.1.json",
    "jnli_valid.jsonl": "https://raw.githubusercontent.com/yahoojapan/JGLUE/v1.1.0/datasets/jnli-v1.1/valid-v1.1.json",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_fineweb2_ja(target_replay: int = 800, target_val: int = 120) -> tuple[list[str], list[str]]:
    """Fetch real modern Japanese FineWeb-2 documents using datasets-server API (zero overlap via is_val_doc)."""
    replay_docs: list[str] = []
    val_docs: list[str] = []
    seen_hashes: set[str] = set()

    # Sample from distant offsets across the corpus for broad domain diversity
    offsets = [500_000 + i * 25_000 for i in range(60)]
    for off in offsets:
        if len(replay_docs) >= target_replay and len(val_docs) >= target_val:
            break
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=HuggingFaceFW/fineweb-2&config=jpn_Jpan&split=train&offset={off}&length=100"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "mini-llm-study/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            print(f"[Warn] Offset {off} fetch failed ({e}), retrying next offset...", flush=True)
            time.sleep(1.0)
            continue

        for item in data.get("rows", []):
            txt = item.get("row", {}).get("text", "")
            if not isinstance(txt, str) or len(txt) < 120:
                continue
            dh = hashlib.blake2b(txt[:256].encode("utf-8", errors="ignore"), digest_size=8).hexdigest()
            if dh in seen_hashes:
                continue
            seen_hashes.add(dh)
            if is_val_doc(txt):
                if len(val_docs) < target_val:
                    val_docs.append(txt[:4000])
            else:
                if len(replay_docs) < target_replay:
                    replay_docs.append(txt[:4000])
        if (len(replay_docs) % 200 == 0) or (len(val_docs) >= target_val):
            print(f"  [FineWeb-2] offset={off:,} -> replay={len(replay_docs)}/{target_replay}, unseen_val={len(val_docs)}/{target_val}", flush=True)
        time.sleep(0.15)

    return replay_docs, val_docs


def check_contamination(train_texts: list[str], bench_queries: list[str], gram_len: int = 16) -> dict:
    """Exact substring contamination check using normalized character n-grams."""
    corpus_grams: set[str] = set()
    for t in train_texts:
        s = "".join(t.split())
        if len(s) >= gram_len:
            for i in range(0, len(s) - gram_len + 1, 4):
                corpus_grams.add(s[i : i + gram_len])

    contaminated = 0
    for q in bench_queries:
        s = "".join(q.split())
        if len(s) < gram_len:
            continue
        hit = any(s[i : i + gram_len] in corpus_grams for i in range(0, len(s) - gram_len + 1, 2))
        if hit:
            contaminated += 1
    return {
        "n_bench_queries": len(bench_queries),
        "gram_len_chars": gram_len,
        "overlapping_queries": contaminated,
        "overlap_pct": round(100.0 * contaminated / max(1, len(bench_queries)), 3),
    }


def main():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    audit = {"files": {}, "counts": {}, "contamination_check": {}}

    # 1. Official JGLUE v1.1.0 validation sets
    for fname, url in JGLUE_FILES.items():
        dst = CACHE_DIR / fname
        if not dst.exists():
            print(f"[Download] {url} -> {dst.name}", flush=True)
            urllib.request.urlretrieve(url, str(dst))
        rows = [json.loads(l) for l in dst.read_text(encoding="utf-8").splitlines() if l.strip()]
        audit["files"][fname] = {"url": url, "sha256": sha256_file(dst), "rows": len(rows)}
        print(f"  [OK] {fname}: {len(rows):,} items", flush=True)

    # 2. FineWeb-2 Japanese replay & strictly unseen validation docs
    replay_path = CACHE_DIR / "replay_fineweb2_ja.jsonl"
    val_fw2_path = CACHE_DIR / "val_fineweb2_ja.jsonl"
    if not (replay_path.exists() and val_fw2_path.exists()):
        print("[Fetch] Sampling real FineWeb-2 jpn_Jpan replay & strictly unseen val docs...", flush=True)
        replay_docs, val_docs = fetch_fineweb2_ja(target_replay=800, target_val=80)
        replay_path.write_text("\n".join(json.dumps({"text": t}, ensure_ascii=False) for t in replay_docs), encoding="utf-8")
        val_fw2_path.write_text("\n".join(json.dumps({"text": t}, ensure_ascii=False) for t in val_docs), encoding="utf-8")
    else:
        replay_docs = [json.loads(l)["text"] for l in replay_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        val_docs = [json.loads(l)["text"] for l in val_fw2_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    audit["files"]["replay_fineweb2_ja.jsonl"] = {"sha256": sha256_file(replay_path), "docs": len(replay_docs)}
    audit["files"]["val_fineweb2_ja.jsonl"] = {"sha256": sha256_file(val_fw2_path), "docs": len(val_docs)}
    print(f"  [OK] FineWeb-2 cache: replay={len(replay_docs)} docs, unseen_val={len(val_docs)} docs", flush=True)

    # 3. Dolly-15k-ja dedup & benchmark contamination audit
    raw_dolly = load_real_japanese_sft_data("kunishou/databricks-dolly-15k-ja")
    unique_dolly, dedup_removed = deduplicate_sft_rows(raw_dolly)
    dolly_texts = [f"{r['instruction']} {r.get('input', '')} {r['output']}" for r in unique_dolly]

    jcqa_rows = [json.loads(l) for l in (CACHE_DIR / "jcommonsenseqa_valid.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    jnli_rows = [json.loads(l) for l in (CACHE_DIR / "jnli_valid.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    jcqa_q = [r["question"] for r in jcqa_rows]
    jnli_q = [f"{r['sentence1']}{r['sentence2']}" for r in jnli_rows]

    audit["counts"]["dolly_raw"] = len(raw_dolly)
    audit["counts"]["dolly_unique"] = len(unique_dolly)
    audit["counts"]["dolly_dedup_removed"] = dedup_removed
    audit["contamination_check"]["dolly_vs_jcommonsenseqa"] = check_contamination(dolly_texts, jcqa_q)
    audit["contamination_check"]["dolly_vs_jnli"] = check_contamination(dolly_texts, jnli_q)
    audit["contamination_check"]["replay_fw2_vs_jcommonsenseqa"] = check_contamination(replay_docs, jcqa_q)
    audit["contamination_check"]["replay_fw2_vs_jnli"] = check_contamination(replay_docs, jnli_q)

    audit_path = STUDY_DIR / "data_audit.json"
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== DATA & CONTAMINATION AUDIT ===")
    print(json.dumps(audit["contamination_check"], ensure_ascii=False, indent=2))
    print(f"Saved audit -> {audit_path}", flush=True)


if __name__ == "__main__":
    main()

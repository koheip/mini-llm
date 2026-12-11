import heapq
import json
import math
import time
import warnings
from dataclasses import asdict
from pathlib import Path

warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
import torch
import torch.nn as nn
import torch.nn.functional as F

from distill_experiment import split_by_chunks
from llama3_bpe_experiment import (
    ByteBPETokenizer,
    Llama3Config,
    MiniLlama3,
    evaluate_bpc,
    get_batch,
)
from moe_experiment import MiniLlama3MoE, MoEConfig


def _encode_chunk_heap(ranks: dict[tuple[int, int], tuple[int, int]], chunk: str) -> list[int]:
    """O(L log L) の最小ヒープ＋双方向連結リストによる高速 Byte-BPE エンコーダ（bpe.encode と完全等価）。"""
    ids = list(chunk.encode("utf-8"))
    n = len(ids)
    if n < 2:
        return ids
    prev_idx = [i - 1 for i in range(n)]
    next_idx = [i + 1 for i in range(n)]
    next_idx[-1] = -1
    alive = [True] * n

    heap = []
    for i in range(n - 1):
        info = ranks.get((ids[i], ids[i + 1]))
        if info is not None:
            heapq.heappush(heap, (info[0], i, ids[i], ids[i + 1], info[1]))

    while heap:
        rank, i, a, b, new_id = heapq.heappop(heap)
        if not alive[i]:
            continue
        j = next_idx[i]
        if j == -1 or not alive[j] or ids[i] != a or ids[j] != b:
            continue
        ids[i] = new_id
        alive[j] = False
        q = next_idx[j]
        next_idx[i] = q
        if q != -1:
            prev_idx[q] = i
        p = prev_idx[i]
        if p != -1 and alive[p]:
            info = ranks.get((ids[p], new_id))
            if info is not None:
                heapq.heappush(heap, (info[0], p, ids[p], new_id, info[1]))
        if q != -1 and alive[q]:
            info = ranks.get((new_id, ids[q]))
            if info is not None:
                heapq.heappush(heap, (info[0], i, new_id, ids[q], info[1]))

    out = []
    cur = 0
    while cur != -1:
        if alive[cur]:
            out.append(ids[cur])
        cur = next_idx[cur]
    return out


def encode_corpus_fast(bpe: ByteBPETokenizer, text: str, chunk_size: int = 512) -> list[int]:
    """
    数百万文字のコーパスを O(L log L) ヒープ版 Byte-BPE で高速エンコードする。
    """
    t0 = time.perf_counter()
    all_ids: list[int] = []
    ranks = bpe.merge_ranks
    lines = text.splitlines(keepends=True)
    buf = ""
    for line in lines:
        if len(buf) + len(line) > chunk_size and buf:
            all_ids.extend(_encode_chunk_heap(ranks, buf))
            buf = line
        else:
            buf += line
    if buf:
        all_ids.extend(_encode_chunk_heap(ranks, buf))
    elapsed = time.perf_counter() - t0
    print(f"   └ エンコード完了: {len(text):,}文字 → {len(all_ids):,}トークン ({len(text)/len(all_ids):.3f}文字/tk, {elapsed:.1f}秒)", flush=True)
    return all_ids


@torch.no_grad()
def evaluate_bpc_strided(
    model: nn.Module,
    val_ids: torch.Tensor,
    block_size: int,
    val_num_chars: int,
    device: str,
    is_moe: bool = False,
    max_windows: int = 256,
) -> dict:
    """
    大規模検証データ（30万〜40万文字）全体から均等間隔に最大 max_windows ウィンドウを抽出し、
    ValLoss / TokenPPL / BPC (Bits-Per-Character) / 文字換算PPL を厳密算出する。
    """
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    n = len(val_ids) - block_size - 1
    step = max(block_size, n // max_windows)
    starts = list(range(0, n, step))[:max_windows]

    for b in range(0, len(starts), 32):
        batch_s = starts[b : b + 32]
        xb = torch.stack([val_ids[s : s + block_size] for s in batch_s], dim=0)
        yb = torch.stack([val_ids[s + 1 : s + block_size + 1] for s in batch_s], dim=0)
        with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
            if is_moe:
                logits, _ = model(xb)
            else:
                logits = model(xb)
            loss_sum = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1), reduction="sum")
        total_nll += loss_sum.item()
        total_tokens += yb.numel()

    avg_token_loss = total_nll / total_tokens
    # 検証コーパス全体の文字/トークン比を使って BPC を厳密算出
    tokens_per_char = len(val_ids) / val_num_chars
    bpc = (avg_token_loss * tokens_per_char) / math.log(2.0)
    return {
        "val_token_loss": round(avg_token_loss, 4),
        "val_token_ppl": round(math.exp(avg_token_loss), 2),
        "val_bpc": round(bpc, 4),
        "val_char_ppl": round(2.0 ** bpc, 2),
    }


def train_scaling_model(
    model: nn.Module,
    train_ids: torch.Tensor,
    val_ids: torch.Tensor,
    block_size: int,
    val_num_chars: int,
    device: str,
    steps: int = 1200,
    batch_size: int = 32,
    grad_accum: int = 2,
    lr: float = 1.5e-3,
    is_moe: bool = False,
    aux_coef: float = 0.03,
    label: str = "Model",
) -> tuple[dict, list[dict]]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.08, betas=(0.9, 0.95))
    warmup = max(50, steps // 15)

    def lr_lambda(s):
        if s < warmup:
            return (s + 1) / warmup
        progress = (s - warmup) / max(1, steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    best_bpc = float("inf")
    best_metrics = None
    best_state = None
    history = []
    t0 = time.perf_counter()
    eval_every = max(150, steps // 6)

    for step in range(1, steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        accum_ce = 0.0
        for _ in range(grad_accum):
            xb, yb = get_batch(train_ids, block_size, batch_size, device)
            with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                if is_moe:
                    logits, aux_loss = model(xb)
                    ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1))
                    loss = (ce + aux_coef * aux_loss) / grad_accum
                else:
                    logits = model(xb)
                    ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1))
                    loss = ce / grad_accum
            loss.backward()
            accum_ce += ce.item() / grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step == 1 or step % eval_every == 0 or step == steps:
            m = evaluate_bpc_strided(model, val_ids, block_size, val_num_chars, device, is_moe=is_moe)
            tokens_seen = step * batch_size * grad_accum * block_size
            row = {"step": step, "tokens_seen_m": round(tokens_seen / 1e6, 2), "train_loss": round(accum_ce, 4), **m}
            history.append(row)
            print(
                f"[{label:<30}] Step {step:4d}/{steps} ({row['tokens_seen_m']:5.1f}M tk) | "
                f"TokenLoss: {m['val_token_loss']:.4f} | BPC: {m['val_bpc']:.4f} | 文字換算PPL: {m['val_char_ppl']:6.2f}",
                flush=True,
            )
            if m["val_bpc"] < best_bpc:
                best_bpc = m["val_bpc"]
                best_metrics = dict(m)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    elapsed = round(time.perf_counter() - t0, 1)
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    best_metrics["train_time_sec"] = elapsed
    return best_metrics, history


def main():
    base_dir = Path(__file__).parent
    corpus_path = base_dir / "aozora_large_corpus.txt"
    meta = json.loads((base_dir / "aozora_large_meta.json").read_text(encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"

    print("=" * 94)
    print("🚀 実験G：データ＆モデル・スケーリング則実証 ＆ 1,500万パラメータ本気版 Mini-Llama3-JA")
    print(f"🖥️  使用デバイス: {device.upper()} ({gpu_name}) | PyTorch {torch.__version__}")
    print("=" * 94)

    text = corpus_path.read_text(encoding="utf-8")
    train_text, val_text = split_by_chunks(text, val_ratio=0.1, chunk_len=5000)
    val_num_chars = len(val_text)
    print(
        f"📚 青空文庫大規模コーパス: {meta['total_works']}作品 / 計 {len(text):,}文字 (ユニーク {meta['unique_chars']:,}字)\n"
        f"   └ 学習 (90%): {len(train_text):,}文字 / 未知検証 (10%): {val_num_chars:,}文字"
    )

    # 1. 4,096語彙 Byte-BPE を全作家均等サンプル(60万文字)から高速学習
    bpe = ByteBPETokenizer()
    sample_stride = max(1, len(train_text) // 600_000)
    bpe_sample = "".join(train_text[i : i + 2000] for i in range(0, len(train_text), 2000 * sample_stride))[:600_000]
    bpe.train(bpe_sample, target_vocab_size=4096, verbose=True)
    bpe.save(base_dir / "bpe_4096_tokenizer.json")

    print("⚙️ 学習・検証コーパスを Byte-BPE エンコード中...", flush=True)
    # ヒープ版エンコーダの厳密一致を検証
    assert _encode_chunk_heap(bpe.merge_ranks, val_text[:200]) == bpe.encode(val_text[:200]), "BPE heap encode mismatch!"
    train_list = encode_corpus_fast(bpe, train_text)
    val_list = encode_corpus_fast(bpe, val_text)
    # 小データ対照群(25万文字)も全作家から均等サンプリングして「純粋なデータ量差(14.4倍)」を厳密検証
    sm_stride = max(1, len(train_text) // 250_000)
    small_train_text = "".join(train_text[i : i + 5000] for i in range(0, len(train_text), 5000 * sm_stride))[:250_000]
    small_train_list = encode_corpus_fast(bpe, small_train_text)

    train_ids = torch.tensor(train_list, dtype=torch.long, device=device)
    val_ids = torch.tensor(val_list, dtype=torch.long, device=device)
    small_train_ids = torch.tensor(small_train_list, dtype=torch.long, device=device)

    V = bpe.vocab_size
    BLOCK = 256  # 約 450日本語文字の長文文脈！
    chars_per_tok = round(len(val_text) / len(val_list), 3)
    print(f"📏 実質文脈長: {BLOCK} tokens ≒ 約 {int(BLOCK * chars_per_tok)} 日本語文字（従来の約3.5倍！）\n")

    # ------------------------------------------------------------------
    # ① スケーリング対照1：小データ (25万文字) × Dense Llama 3 (3.4M)
    # ------------------------------------------------------------------
    dense3m_cfg = Llama3Config(vocab_size=V, block_size=BLOCK, n_embd=256, n_head=8, n_kv_head=2, n_layer=4, ffn_dim=768, dropout=0.1)
    torch.manual_seed(42)
    m_small = MiniLlama3(dense3m_cfg).to(device)
    print(f"📉 [1/4] 小データ(25万文字) × Dense 3.6M | 総/稼働: {m_small.count_parameters():,}")
    small_m, small_h = train_scaling_model(
        m_small, small_train_ids, val_ids, BLOCK, val_num_chars, device,
        steps=750, batch_size=32, grad_accum=1, lr=1.5e-3, is_moe=False, label="① 小データ(25万字) Dense 3.6M"
    )
    small_m["total_params"] = m_small.count_parameters()
    small_m["active_params"] = m_small.count_parameters()
    print("-" * 94)

    # ------------------------------------------------------------------
    # ② スケーリング対照2：大データ (~3.6M文字) × Dense Llama 3 (3.6M)
    # ------------------------------------------------------------------
    torch.manual_seed(42)
    m_dense_lg = MiniLlama3(dense3m_cfg).to(device)
    print(f"📈 [2/4] 大データ({len(train_text)//10000}万文字) × Dense 3.6M | 総/稼働: {m_dense_lg.count_parameters():,}")
    dense_lg_m, dense_lg_h = train_scaling_model(
        m_dense_lg, train_ids, val_ids, BLOCK, val_num_chars, device,
        steps=1050, batch_size=32, grad_accum=2, lr=1.5e-3, is_moe=False, label="② 大データ Dense 3.6M"
    )
    dense_lg_m["total_params"] = m_dense_lg.count_parameters()
    dense_lg_m["active_params"] = m_dense_lg.count_parameters()
    print("-" * 94)

    # ------------------------------------------------------------------
    # ③ MoEスケーリング逆転実証：大データ × Sparse MoE (10.7M総 / 3.6M稼働 = ISO-FLOPs!)
    # ------------------------------------------------------------------
    moe_lg_cfg = MoEConfig(vocab_size=V, block_size=BLOCK, n_embd=256, n_head=8, n_kv_head=2, n_layer=4, n_experts=8, top_k=2, expert_ffn_dim=384, dropout=0.1)
    torch.manual_seed(42)
    m_moe_lg = MiniLlama3MoE(moe_lg_cfg).to(device)
    print(
        f"🧠 [3/4] 大データ × Sparse MoE (8Exp Top-2) | 総: {m_moe_lg.count_total_parameters():,} / "
        f"稼働: {m_moe_lg.count_active_parameters():,} (Dense 3.6Mと同一稼働FLOPs！)"
    )
    moe_lg_m, moe_lg_h = train_scaling_model(
        m_moe_lg, train_ids, val_ids, BLOCK, val_num_chars, device,
        steps=1050, batch_size=32, grad_accum=2, lr=1.5e-3, is_moe=True, aux_coef=0.02, label="③ 大データ Sparse MoE(10.7M/3.6M)"
    )
    moe_lg_m["total_params"] = m_moe_lg.count_total_parameters()
    moe_lg_m["active_params"] = m_moe_lg.count_active_parameters()
    torch.save({k: v.half().cpu() for k, v in m_moe_lg.state_dict().items()}, base_dir / "mini_llama3_moe_11m.pt")
    print("-" * 94)

    # ------------------------------------------------------------------
    # ④ 本気版フラッグシップ：Mini-Llama3-JA-15M (8層・384次元・SwiGLU 1152・約15.3Mパラメータ)
    # ------------------------------------------------------------------
    flag_cfg = Llama3Config(vocab_size=V, block_size=BLOCK, n_embd=384, n_head=6, n_kv_head=2, n_layer=8, ffn_dim=1152, dropout=0.1)
    torch.manual_seed(42)
    m_15m = MiniLlama3(flag_cfg).to(device)
    print(f"🏆 [4/4] フラッグシップ本気版 Mini-Llama3-JA-15M (8層/384d/GQA) | パラメータ数: {m_15m.count_parameters():,}")
    flag_m, flag_h = train_scaling_model(
        m_15m, train_ids, val_ids, BLOCK, val_num_chars, device,
        steps=1500, batch_size=32, grad_accum=2, lr=1.2e-3, is_moe=False, label="④ 本気版 Mini-Llama3-JA-15M"
    )
    flag_m["total_params"] = m_15m.count_parameters()
    flag_m["active_params"] = m_15m.count_parameters()
    torch.save({k: v.half().cpu() for k, v in m_15m.state_dict().items()}, base_dir / "mini_llama3_ja_15m.pt")

    # 生成サンプル（本気版 15M の日本語長文生成力！）
    prompts = [
        "私はその人を常に先生と",
        "夜更けの暗い路地を歩きながら、男はふと足を止めた。",
        "「それは本当なのですか」と女は静かに尋ねた。",
    ]
    gens = {}
    print("\n" + "=" * 94)
    print("🖋️  フラッグシップ本気版 Mini-Llama3-JA-15M の長文生成サンプル（KV-Cache 推論）")
    print("=" * 94)
    for pr in prompts:
        torch.manual_seed(42)
        p_ids = torch.tensor([bpe.encode(pr)], dtype=torch.long, device=device)
        out_ids = m_15m.generate(p_ids, max_new_tokens=90, temperature=0.75, top_k=40, use_cache=True)[0].tolist()
        gen_txt = bpe.decode(out_ids)
        gens[pr] = gen_txt
        print(f"▶ プロンプト「{pr}」:\n{gen_txt}\n")

    # 最終比較テーブル
    print("=" * 94)
    print(f"📊 実験G スケーリング則 最終比較（未知検証 {val_num_chars:,}文字 / {meta['total_works']}作品）")
    print("=" * 94)
    print(f"{'モデル / 条件':<36} | {'総パラメータ':>10} | {'稼働':>10} | {'BPC(低=良)':>10} | {'文字換算PPL':>10} | {'学習時間':>8}")
    print("-" * 94)
    for name, m in [
        ("① 小データ(25万字) Dense 3.6M", small_m),
        ("② 大データ Dense 3.6M", dense_lg_m),
        ("🧠 ③ 大データ Sparse MoE (ISO-FLOPs)", moe_lg_m),
        ("🏆 ④ 本気版 Mini-Llama3-JA-15M", flag_m),
    ]:
        print(
            f"{name:<36} | {m['total_params']:>10,} | {m['active_params']:>10,} | "
            f"{m['val_bpc']:>10.4f} | {m['val_char_ppl']:>10.2f} | {m['train_time_sec']:>6.1f}秒"
        )
    print("=" * 94)

    moe_gain_bpc = round(dense_lg_m["val_bpc"] - moe_lg_m["val_bpc"], 4)
    moe_gain_ppl = round(dense_lg_m["val_char_ppl"] - moe_lg_m["val_char_ppl"], 2)
    print(f"🔥 大データでの MoE スケーリング逆転 (③MoE vs ②Dense, 同一3.6M稼働): BPC {moe_gain_bpc:+.4f}改善 / 文字換算PPL {moe_gain_ppl:+.2f}低減！")

    out = {
        "device": gpu_name,
        "torch_version": torch.__version__,
        "corpus": {"works": meta["total_works"], "total_chars": len(text), "train_chars": len(train_text), "val_chars": val_num_chars, "bpe_vocab": V, "chars_per_token": chars_per_tok},
        "summary": {"small_data_dense_3m": small_m, "large_data_dense_3m": dense_lg_m, "large_data_moe_11m": moe_lg_m, "flagship_llama3_15m": flag_m},
        "moe_reversal_gain": {"bpc_reduction": moe_gain_bpc, "char_ppl_reduction": moe_gain_ppl},
        "history": {"small_data_dense_3m": small_h, "large_data_dense_3m": dense_lg_h, "large_data_moe_11m": moe_lg_h, "flagship_llama3_15m": flag_h},
        "generations_15m": gens,
    }
    (base_dir / "scaling_15m_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n💾 全結果を scaling_15m_results.json に保存しました。")


if __name__ == "__main__":
    main()

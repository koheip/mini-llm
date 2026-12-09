import copy
import json
import math
import time
import warnings
from collections import Counter
from pathlib import Path

warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
import torch
import torch.nn as nn
import torch.nn.functional as F

from distill_experiment import GPTConfig, MiniGPT, evaluate_model, get_batch, split_by_chunks


# ==========================================
# バッチ並列生成（GPUで数百文を一瞬で生成）
# ==========================================
@torch.no_grad()
def generate_batch(
    model: MiniGPT,
    prompts: torch.Tensor,
    max_new_tokens: int = 112,
    temperature: float = 0.85,
    top_k: int = 50,
) -> torch.Tensor:
    model.eval()
    idx = prompts.clone()
    use_amp = idx.device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.cfg.block_size :]
        with torch.amp.autocast(device_type=idx.device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(idx_cond)[:, -1, :] / temperature
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float("-inf")
        probs = F.softmax(logits.float(), dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, next_id), dim=1)
    return idx


# ==========================================
# 生成テキストの品質・多様性メトリクス計算
# ==========================================
def score_sequence_quality(text: str) -> float:
    """
    RSI用 自己評価スコア（0〜100点）
    1. 反復破綻のなさ（3-gram重複の少なさ: 45点）
    2. 文字種バランス・極端な連打のなさ（25点）
    3. 日本語としての句読点・文構造の自然さ（30点）
    """
    if len(text) < 20:
        return 0.0

    # 1. 3-gramのユニーク率（繰り返しループを厳しく検知）
    ngrams3 = [text[i : i + 3] for i in range(len(text) - 2)]
    distinct3 = len(set(ngrams3)) / max(1, len(ngrams3))
    rep_score = min(45.0, distinct3 * 52.0)

    # 2. 同一文字の連続・過度の偏りチェック
    same_char_runs = sum(1 for i in range(len(text) - 2) if text[i] == text[i + 1] == text[i + 2])
    char_ratio = len(set(text)) / len(text)
    balance_score = max(0.0, 25.0 - same_char_runs * 8.0) * min(1.0, char_ratio / 0.35)

    # 3. 句点「。」や読点「、」が自然な密度で出現しているか
    punct_count = text.count("。") + text.count("、")
    punct_density = punct_count / len(text)
    if 0.03 <= punct_density <= 0.14:
        punct_score = 30.0
    else:
        punct_score = max(0.0, 30.0 - abs(punct_density - 0.08) * 250.0)

    return round(rep_score + balance_score + punct_score, 2)


def measure_corpus_diversity(texts: list[str]) -> dict:
    """生成コーパス全体の語彙多様性・エントロピー・品質スコアを計測（モデル崩壊の検知指標）"""
    joined = "".join(texts)
    total_chars = len(joined)
    counts = Counter(joined)
    unique_chars = len(counts)

    # Shannon Entropy (bits/char)
    entropy = 0.0
    for c in counts.values():
        p = c / total_chars
        entropy -= p * math.log2(p)

    # Distinct-2 / Distinct-3（表現の多様性）
    bigrams = [t[i : i + 2] for t in texts for i in range(len(t) - 1)]
    trigrams = [t[i : i + 3] for t in texts for i in range(len(t) - 2)]
    distinct2 = len(set(bigrams)) / max(1, len(bigrams))
    distinct3 = len(set(trigrams)) / max(1, len(trigrams))

    avg_quality = sum(score_sequence_quality(t) for t in texts) / max(1, len(texts))
    return {
        "unique_chars": unique_chars,
        "entropy_bits": round(entropy, 3),
        "distinct2": round(distinct2 * 100, 2),
        "distinct3": round(distinct3 * 100, 2),
        "avg_quality": round(avg_quality, 2),
    }


# ==========================================
# 1世代分の学習（素のCE vs KL自己蒸留付き）
# ==========================================
def train_one_generation(
    model: MiniGPT,
    synth_seqs: torch.Tensor,
    device: str,
    steps: int = 120,
    batch_size: int = 64,
    lr: float = 4e-4,
    ref_teacher: MiniGPT | None = None,
    kl_alpha: float = 0.5,
    kl_temp: float = 1.0,
):
    """
    synth_seqs: (N_seq, BLOCK_SIZE + 1) の自己生成トークン列
    ref_teacher が指定された場合、Forward-KL自己蒸留アンカーを加えて学習する
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    n_seq = synth_seqs.size(0)
    model.train()
    for _ in range(steps):
        idx = torch.randint(0, n_seq, (batch_size,), device=device)
        batch = synth_seqs[idx]
        xb = batch[:, :-1]
        yb = batch[:, 1:]

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
            logits = model(xb)
            V = logits.size(-1)
            ce_loss = F.cross_entropy(logits.reshape(-1, V), yb.reshape(-1))

            if ref_teacher is not None:
                with torch.no_grad():
                    ref_logits = ref_teacher(xb)
                s_log_probs = F.log_softmax(logits.reshape(-1, V).float() / kl_temp, dim=-1)
                t_probs = F.softmax(ref_logits.reshape(-1, V).float() / kl_temp, dim=-1)
                kl_loss = F.kl_div(s_log_probs, t_probs, reduction="batchmean") * (kl_temp ** 2)
                loss = (1.0 - kl_alpha) * ce_loss + kl_alpha * kl_loss
            else:
                loss = ce_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()


# ==========================================
# 10世代の再帰ループ実行エンジン
# ==========================================
def run_condition(
    name: str,
    base_state: dict,
    cfg: GPTConfig,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    decode,
    device: str,
    generations: int = 10,
    n_prompts: int = 160,
    best_of_n: int = 1,
    use_self_distill: bool = False,
    kl_alpha: float = 0.55,
    steps_per_gen: int = 120,
    prompt_len: int = 16,
) -> tuple[list[dict], list[str]]:
    model = MiniGPT(cfg).to(device)
    model.load_state_dict({k: v.to(device) for k, v in base_state.items()})

    ref_teacher = None
    if use_self_distill:
        ref_teacher = MiniGPT(cfg).to(device)
        ref_teacher.load_state_dict({k: v.to(device) for k, v in base_state.items()})
        ref_teacher.eval()
        for p in ref_teacher.parameters():
            p.requires_grad_(False)

    # Gen 0（初期状態）の評価
    torch.manual_seed(999)
    eval_starts = torch.randint(0, len(val_data) - prompt_len - 1, (80,), device=device)
    eval_prompts = torch.stack([val_data[s : s + prompt_len] for s in eval_starts])

    gen0_val = evaluate_model(model, val_data, cfg.block_size, batch_size=64, device=device)
    gen0_samples = generate_batch(model, eval_prompts, max_new_tokens=cfg.block_size - prompt_len, temperature=0.85, top_k=50)
    gen0_texts = [decode(seq.tolist()) for seq in gen0_samples]
    gen0_div = measure_corpus_diversity(gen0_texts)

    logs = [{"gen": 0, **gen0_val, **gen0_div}]
    sample_snapshots = [gen0_texts[0]]

    print(
        f"\n▶ [{name}] 開始 (Best-of-{best_of_n} / KL自己蒸留={'ON' if use_self_distill else 'OFF'})",
        flush=True,
    )
    print(
        f"  Gen  0 | ValLoss: {gen0_val['val_loss']:.4f} | PPL: {gen0_val['val_ppl']:6.2f} | "
        f"Top1: {gen0_val['top1_acc']:5.2f}% | 語彙数: {gen0_div['unique_chars']:3d} | "
        f"Distinct-3: {gen0_div['distinct3']:5.2f}% | Entropy: {gen0_div['entropy_bits']:.3f} | "
        f"品質: {gen0_div['avg_quality']:5.2f}",
        flush=True,
    )

    new_tokens = cfg.block_size + 1 - prompt_len  # (BLOCK_SIZE + 1)長にして入力x・正解yを作成

    for g in range(1, generations + 1):
        # 1. 固定シードでプロンプトを切り出し（全条件で同じ出発プロンプトを使用）
        torch.manual_seed(1000 + g)
        starts = torch.randint(0, len(train_data) - prompt_len - 1, (n_prompts,), device=device)
        prompts = torch.stack([train_data[s : s + prompt_len] for s in starts])

        # 2. 自己生成（Best-of-N 探索）
        if best_of_n == 1:
            selected_seqs = generate_batch(model, prompts, max_new_tokens=new_tokens, temperature=0.85, top_k=50)
        else:
            expanded = prompts.repeat_interleave(best_of_n, dim=0)
            all_cands = generate_batch(model, expanded, max_new_tokens=new_tokens, temperature=0.85, top_k=50)
            all_cands_reshaped = all_cands.view(n_prompts, best_of_n, -1)
            chosen = []
            for i in range(n_prompts):
                best_seq = None
                best_sc = -1.0
                for k in range(best_of_n):
                    seq_t = all_cands_reshaped[i, k]
                    txt = decode(seq_t[prompt_len:].tolist())
                    sc = score_sequence_quality(txt)
                    if sc > best_sc:
                        best_sc = sc
                        best_seq = seq_t
                chosen.append(best_seq)
            selected_seqs = torch.stack(chosen, dim=0)

        # 3. 100% 自己生成データ上で次世代モデルを学習（KL自己蒸留の有無だけを比較）
        train_one_generation(
            model,
            selected_seqs,
            device=device,
            steps=steps_per_gen,
            batch_size=64,
            lr=4e-4,
            ref_teacher=ref_teacher,
            kl_alpha=kl_alpha,
            kl_temp=1.0,
        )

        # 4. 未知の人間テキスト（Validation）での汎化性能と、生成テキストの多様性・品質を評価
        val_m = evaluate_model(model, val_data, cfg.block_size, batch_size=64, device=device)
        torch.manual_seed(999)
        eval_out = generate_batch(model, eval_prompts, max_new_tokens=cfg.block_size - prompt_len, temperature=0.85, top_k=50)
        eval_texts = [decode(seq.tolist()) for seq in eval_out]
        div_m = measure_corpus_diversity(eval_texts)

        logs.append({"gen": g, **val_m, **div_m})
        if g in (5, generations):
            sample_snapshots.append(eval_texts[0])

        print(
            f"  Gen {g:2d} | ValLoss: {val_m['val_loss']:.4f} | PPL: {val_m['val_ppl']:6.2f} | "
            f"Top1: {val_m['top1_acc']:5.2f}% | 語彙数: {div_m['unique_chars']:3d} | "
            f"Distinct-3: {div_m['distinct3']:5.2f}% | Entropy: {div_m['entropy_bits']:.3f} | "
            f"品質: {div_m['avg_quality']:5.2f}",
            flush=True,
        )

    return logs, sample_snapshots


# ==========================================
# メイン実験：3条件 × 10世代 モデル崩壊＆自己蒸留RSI検証
# ==========================================
def main():
    base_dir = Path(__file__).parent
    corpus_path = base_dir / "aozora_corpus.txt"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"

    print("=" * 88)
    print("🧬 テーマB：自己蒸留 × RSI（10世代再帰学習におけるモデル崩壊の再現と防止実験）")
    print(f"🖥️  使用デバイス: {device.upper()} ({gpu_name}) | PyTorch {torch.__version__}")
    print("=" * 88)

    text = corpus_path.read_text(encoding="utf-8")
    chars = sorted(list(set(text)))
    vocab_size = len(chars)
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    encode = lambda s: [stoi[c] for c in s if c in stoi]
    decode = lambda l: "".join([itos[i] for i in l])

    train_text, val_text = split_by_chunks(text, val_ratio=0.1, chunk_len=2500)
    train_data = torch.tensor(encode(train_text), dtype=torch.long, device=device)
    val_data = torch.tensor(encode(val_text), dtype=torch.long, device=device)

    # Gen 0 モデルの学習（約1.1Mパラメータの日本語Mini-GPT）
    cfg = GPTConfig(vocab_size=vocab_size, block_size=128, n_embd=128, n_head=4, n_layer=4, dropout=0.1)
    torch.manual_seed(42)
    gen0_model = MiniGPT(cfg).to(device)
    print(f"🌱 [準備] 第0世代ベースモデル (Gen 0) 学習中 | パラメータ数: {gen0_model.count_parameters():,}")

    optimizer = torch.optim.AdamW(gen0_model.parameters(), lr=2e-3, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=1500, eta_min=1e-4)
    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    t0 = time.perf_counter()
    for step in range(1, 1501):
        gen0_model.train()
        xb, yb = get_batch(train_data, cfg.block_size, 64, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
            logits = gen0_model(xb)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gen0_model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
    base_val = evaluate_model(gen0_model, val_data, cfg.block_size, 64, device)
    print(
        f"✅ Gen 0 学習完了 ({time.perf_counter()-t0:.1f}秒) | "
        f"ValLoss: {base_val['val_loss']:.4f} | PPL: {base_val['val_ppl']:.2f} | Top1: {base_val['top1_acc']:.2f}%"
    )
    base_state = {k: v.detach().cpu().clone() for k, v in gen0_model.state_dict().items()}

    # 3条件を完全に同じGen 0・同じ初期プロンプトから10世代走らせる
    GENS = 10
    logs_naive, snap_naive = run_condition(
        "① 素の再帰学習 (Naive / モデル崩壊)",
        base_state, cfg, train_data, val_data, decode, device,
        generations=GENS, n_prompts=160, best_of_n=1, use_self_distill=False, steps_per_gen=120,
    )
    logs_rsi, snap_rsi = run_condition(
        "② 素のRSI (Best-of-3 / KLなし)",
        base_state, cfg, train_data, val_data, decode, device,
        generations=GENS, n_prompts=160, best_of_n=3, use_self_distill=False, steps_per_gen=120,
    )
    logs_sdrsi, snap_sdrsi = run_condition(
        "③ 提案手法: 自己蒸留×RSI (Best-of-3 + Forward-KL)",
        base_state, cfg, train_data, val_data, decode, device,
        generations=GENS, n_prompts=160, best_of_n=3, use_self_distill=True, kl_alpha=0.55, steps_per_gen=120,
    )

    # 最終比較テーブル表示（Gen 0 vs Gen 10）
    print("\n" + "=" * 88)
    print("📊 10世代後の最終比較（Gen 0 → Gen 10 におけるモデル崩壊の度合い）")
    print("=" * 88)
    print(
        f"{'条件':<34} | {'ValPPL(低=良)':>12} | {'Top1正答率':>9} | {'使用語彙数':>8} | {'Distinct-3':>10} | {'出力品質':>8}"
    )
    print("-" * 88)
    for label, row in [
        ("Gen 0（ベースライン・人間データ学習）", logs_naive[0]),
        ("① 素の再帰学習 (Gen 10)", logs_naive[-1]),
        ("② 素のRSI [Best-of-3] (Gen 10)", logs_rsi[-1]),
        ("③ 自己蒸留×RSI [提案手法] (Gen 10)", logs_sdrsi[-1]),
    ]:
        print(
            f"{label:<34} | {row['val_ppl']:>12.2f} | {row['top1_acc']:>8.2f}% | "
            f"{row['unique_chars']:>7d}字 | {row['distinct3']:>9.2f}% | {row['avg_quality']:>7.2f}点"
        )
    print("=" * 88)

    print("\n【第10世代（Gen 10）における生成テキストの変質比較】")
    print(f"🌱 Gen 0 (初期)         : {snap_naive[0][:95]}...")
    print(f"💀 ① 素の再帰学習(Gen10): {snap_naive[-1][:95]}...")
    print(f"⚠️ ② 素のRSI(Gen10)     : {snap_rsi[-1][:95]}...")
    print(f"✨ ③ 自己蒸留×RSI(Gen10): {snap_sdrsi[-1][:95]}...")

    out = {
        "device": gpu_name,
        "torch_version": torch.__version__,
        "generations": GENS,
        "model_params": gen0_model.count_parameters(),
        "conditions": {
            "naive_recursive": {"logs": logs_naive, "snapshots": {"gen0": snap_naive[0], "gen5": snap_naive[1], "gen10": snap_naive[2]}},
            "plain_rsi_best_of_3": {"logs": logs_rsi, "snapshots": {"gen0": snap_rsi[0], "gen5": snap_rsi[1], "gen10": snap_rsi[2]}},
            "self_distilled_rsi": {"logs": logs_sdrsi, "snapshots": {"gen0": snap_sdrsi[0], "gen5": snap_sdrsi[1], "gen10": snap_sdrsi[2]}},
        },
    }
    (base_dir / "self_distill_rsi_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n💾 全10世代の詳細ログを self_distill_rsi_results.json に保存しました。")


if __name__ == "__main__":
    main()

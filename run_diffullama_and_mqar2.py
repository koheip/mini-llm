"""
実験K 最終精密化：
  1. DiffuLLaMA / Dream-7B 方式 (ICLR 2025):
     - From-Scratch 離散拡散LLM の「双方向対称性プラトー（サンプル効率の壁: NELBO-BPC 7.05）」を実証した上で、
     - 同一4.07Mの Mini-Llama3 を学習（36秒）→ 因果マスクを外して MDLM 拡散目的関数で適応学習（DiffuLLaMA, 50秒）！
     - 並列ノイズ除去（░░░░ → 自然な日本語）＆ 双方向穴埋め（左＋右文脈から中央を生成）を美しく実証する！
  2. MQAR (Associative Recall) 精密比較:
     - Induction Head 理論（2層のAttentionが必要）を踏まえ、
       Llama 3 (3層Attn) vs Mamba-2 (5層SSM, Attnゼロ) vs Hybrid-2A (MLML: 2層Mamba + 2層Attn, KVキャッシュ50%減)
       を SEQ=64, ペア数 4 / 8 / 12 で対決！
"""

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
from llama3_bpe_experiment import Llama3Config, get_batch
from post_transformer_experiment import (
    HybridConfig,
    MambaConfig,
    MiniDiffusionLLM,
    MiniJambaHybrid,
    MiniLlama3Long,
    MiniMamba,
    decode_with_mask,
    eval_ar_bpc,
    make_mqar_batch,
    train_lm_model,
)
from scaling_15m_experiment import encode_corpus_fast
from sft_dpo_chat_15m import load_bpe_tokenizer


@torch.no_grad()
def eval_mdlm_rb(model: MiniDiffusionLLM, val_ids: torch.Tensor, block_size: int, val_num_chars: int, device: str) -> dict:
    """Rao-Blackwell 化（各サンプル厳密 k=round(t*L) マスク）16点グリッド NELBO-BPC 評価。"""
    model.eval()
    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    n = len(val_ids) - block_size - 1
    max_windows = 80
    step = max(block_size, n // max_windows)
    starts = list(range(0, n, step))[:max_windows]
    t_grid = torch.linspace(0.05, 0.98, 16, device=device)

    rng_s = torch.get_rng_state()
    cuda_s = torch.cuda.get_rng_state() if device == "cuda" else None
    torch.manual_seed(2026)

    total = 0.0
    cnt = 0
    for b in range(0, len(starts), 16):
        bs = starts[b : b + 16]
        xb = torch.stack([val_ids[s : s + block_size] for s in bs], dim=0)
        B, L = xb.shape
        for tv in t_grid:
            k = max(1, int(round(float(tv.item()) * L)))
            ranks = torch.rand(B, L, device=device).argsort(dim=1).argsort(dim=1)
            mask = ranks < k
            x_t = torch.where(mask, torch.full_like(xb, model.mask_token_id), xb)
            with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                logits = model(x_t)
                ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), xb.reshape(-1), reduction="none").view(B, L)
                loss = ((ce * mask.float()).sum(dim=1) / mask.float().sum(dim=1).clamp(min=1.0)).mean()
            total += float(loss.item())
            cnt += 1

    torch.set_rng_state(rng_s)
    if cuda_s is not None:
        torch.cuda.set_rng_state(cuda_s)

    avg_nelbo = total / cnt
    tokens_per_char = len(val_ids) / val_num_chars
    bpc = (avg_nelbo * tokens_per_char) / math.log(2.0)
    return {
        "val_token_loss": round(avg_nelbo, 4),
        "val_token_ppl": round(math.exp(min(avg_nelbo, 20.0)), 2),
        "val_bpc": round(bpc, 4),
        "val_char_ppl": round(2.0 ** bpc, 2),
    }


def adapt_ar_to_diffullama(m_llama: MiniLlama3Long, mask_id: int, device: str) -> MiniDiffusionLLM:
    """
    DiffuLLaMA (ICLR 2025) / Dream-7B 方式:
    AR Mini-Llama3 の重みを 100% そのまま双方向 Diffusion LLM へ移植し、
    [MASK] トークン用の1行のみ平均埋め込みで初期化する！
    """
    l_cfg = m_llama.cfg
    d_cfg = Llama3Config(
        vocab_size=l_cfg.vocab_size + 1,
        block_size=l_cfg.block_size,
        n_embd=l_cfg.n_embd,
        n_head=l_cfg.n_head,
        n_kv_head=l_cfg.n_kv_head,
        n_layer=l_cfg.n_layer,
        ffn_dim=l_cfg.ffn_dim,
        rope_theta=l_cfg.rope_theta,
        dropout=0.05,
    )
    m_diff = MiniDiffusionLLM(d_cfg, mask_token_id=mask_id, max_rope_len=1024).to(device)
    with torch.no_grad():
        m_diff.token_embedding.weight[: l_cfg.vocab_size].copy_(m_llama.token_embedding.weight)
        m_diff.token_embedding.weight[mask_id].copy_(m_llama.token_embedding.weight.mean(dim=0))
        m_diff.norm_f.weight.copy_(m_llama.norm_f.weight)
        for db, lb in zip(m_diff.blocks, m_llama.blocks):
            db.norm1.weight.copy_(lb.norm1.weight)
            db.norm2.weight.copy_(lb.norm2.weight)
            db.attn.wq.weight.copy_(lb.attn.wq.weight)
            db.attn.wk.weight.copy_(lb.attn.wk.weight)
            db.attn.wv.weight.copy_(lb.attn.wv.weight)
            db.attn.wo.weight.copy_(lb.attn.wo.weight)
            db.ffn.w_gate.weight.copy_(lb.ffn.w_gate.weight)
            db.ffn.w_up.weight.copy_(lb.ffn.w_up.weight)
            db.ffn.w_down.weight.copy_(lb.ffn.w_down.weight)
    return m_diff


def run_diffullama(base_dir: Path, device: str):
    print("=" * 94)
    print("🌀 [1/2] DiffuLLaMA (AR → 双方向マスク拡散LLM 適応, ICLR 2025 / Dream-7B 方式)")
    print("=" * 94, flush=True)

    text = (base_dir / "aozora_large_corpus.txt").read_text(encoding="utf-8")
    train_text, val_text = split_by_chunks(text, val_ratio=0.1, chunk_len=5000)
    val_num_chars = len(val_text)
    bpe = load_bpe_tokenizer(base_dir / "bpe_4096_tokenizer.json")
    train_ids = torch.tensor(encode_corpus_fast(bpe, train_text), dtype=torch.long, device=device)
    val_ids = torch.tensor(encode_corpus_fast(bpe, val_text), dtype=torch.long, device=device)

    V = bpe.vocab_size
    MASK_ID = V
    BLOCK = 256
    BS = 16
    GA = 2

    # 1) 4.07M Mini-Llama3 を再現学習（36秒）してチェックポイントも保存
    llama_cfg = Llama3Config(vocab_size=V, block_size=BLOCK, n_embd=256, n_head=8, n_kv_head=2, n_layer=4, ffn_dim=768, dropout=0.1)
    torch.manual_seed(42)
    m_llama = MiniLlama3Long(llama_cfg, max_rope_len=4096).to(device)
    llama_m, _ = train_lm_model(
        m_llama, train_ids, val_ids, BLOCK, val_num_chars, device,
        steps=1200, batch_size=BS, grad_accum=GA, lr=1.5e-3, is_diffusion=False, label="AR Seed Llama 3"
    )
    torch.save({"config": asdict(llama_cfg), "model_state": {k: v.half().cpu() for k, v in m_llama.state_dict().items()}}, base_dir / "mini_llama3_ja_4m.pt")

    # 2) AR -> 双方向マスク拡散適応 (DiffuLLaMA, 1,400 steps ≒ 約50秒)
    m_diff = adapt_ar_to_diffullama(m_llama, MASK_ID, device)
    STEPS = 1400
    opt = torch.optim.AdamW(m_diff.parameters(), lr=8e-4, weight_decay=0.05, betas=(0.9, 0.95))
    warmup = 100
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, STEPS - warmup)))
    )
    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    best_bpc = float("inf")
    best_m = None
    best_sd = None
    history = []
    t0 = time.perf_counter()

    # Step 0 (適応直前)
    m0 = eval_mdlm_rb(m_diff, val_ids, BLOCK, val_num_chars, device)
    history.append({"step": 0, "tokens_seen_m": 0.0, **m0})
    print(f"[④b DiffuLLaMA適応 ] Step    0/{STEPS} ( 0.00M tk) | NELBO: {m0['val_token_loss']:.4f} | NELBO-BPC: {m0['val_bpc']:.4f} | 文字PPL上限: {m0['val_char_ppl']:6.2f}", flush=True)

    for step in range(1, STEPS + 1):
        m_diff.train()
        opt.zero_grad(set_to_none=True)
        accum = 0.0
        for _ in range(GA):
            xb, _ = get_batch(train_ids, BLOCK, BS, device)
            B, L = xb.shape
            u = (torch.arange(B, device=device, dtype=torch.float32) + torch.rand(B, device=device)) / B
            t = 0.03 + 0.97 * u
            ranks = torch.rand(B, L, device=device).argsort(dim=1).argsort(dim=1)
            k = (t * L).round().long().clamp(min=1, max=L)
            mask = ranks < k.unsqueeze(1)
            x_t = torch.where(mask, torch.full_like(xb, MASK_ID), xb)
            with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                logits = m_diff(x_t)
                ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), xb.reshape(-1), reduction="none").view(B, L)
                loss = (((ce * mask.float()).sum(dim=1) / mask.float().sum(dim=1).clamp(min=1.0)).mean()) / GA
            loss.backward()
            accum += float(loss.item())
        torch.nn.utils.clip_grad_norm_(m_diff.parameters(), 1.0)
        opt.step()
        sched.step()

        if step in (200, 400, 600, 800, 1000, 1200, 1400):
            m = eval_mdlm_rb(m_diff, val_ids, BLOCK, val_num_chars, device)
            tk_m = round((step * BS * GA * BLOCK) / 1e6, 2)
            history.append({"step": step, "tokens_seen_m": tk_m, "train_loss": round(accum, 4), **m})
            print(
                f"[④b DiffuLLaMA適応 ] Step {step:4d}/{STEPS} ({tk_m:5.2f}M tk) | "
                f"NELBO: {m['val_token_loss']:.4f} | NELBO-BPC: {m['val_bpc']:.4f} | 文字PPL上限: {m['val_char_ppl']:6.2f}",
                flush=True,
            )
            if m["val_bpc"] < best_bpc:
                best_bpc = m["val_bpc"]
                best_m = dict(m)
                best_sd = {k: v.detach().cpu().clone() for k, v in m_diff.state_dict().items()}

    elapsed = round(time.perf_counter() - t0, 1)
    m_diff.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    best_m["params"] = m_diff.count_parameters()
    best_m["train_time_sec"] = elapsed

    # 生成 & 並列ノイズ除去軌跡 & 双方向穴埋めデモ
    prompt_str = "吾輩は猫である。"
    prompt_ids = bpe.encode(prompt_str)
    torch.manual_seed(42)
    diff_ids, diff_traj = m_diff.sample_parallel(prompt_ids, gen_len=36, num_steps=16, temperature=0.75, top_k=30, record_trajectory=True)
    gen_diff = decode_with_mask(bpe, diff_ids, MASK_ID)
    diff_steps_text = [{"step": s, "text": decode_with_mask(bpe, ids, MASK_ID).replace("\n", " ")} for s, ids in enumerate(diff_traj)]

    infill_prefix = "夜が更けて、"
    infill_suffix = "と彼は静かに答えた。"
    torch.manual_seed(42)
    infill_ids, infill_traj = m_diff.sample_parallel(
        bpe.encode(infill_prefix), gen_len=14, suffix_ids=bpe.encode(infill_suffix), num_steps=10, temperature=0.7, top_k=30, record_trajectory=True
    )
    infill_text = decode_with_mask(bpe, infill_ids, MASK_ID).replace("\n", " ")

    # 2つ目の穴埋め例（有名冒頭）
    infill2_prefix = "吾輩は"
    infill2_suffix = "名前はまだ無い。"
    torch.manual_seed(12)
    infill2_ids, _ = m_diff.sample_parallel(
        bpe.encode(infill2_prefix), gen_len=8, suffix_ids=bpe.encode(infill2_suffix), num_steps=6, temperature=0.65, top_k=20
    )
    infill2_text = decode_with_mask(bpe, infill2_ids, MASK_ID).replace("\n", " ")

    print("\n🌀 [DiffuLLaMA 並列ノイズ除去の軌跡 (全16ステップ中ピックアップ)]")
    for pick in [0, 4, 8, 12, 16]:
        print(f"   Step {pick:2d}/16: {diff_steps_text[pick]['text'][:95]}")
    print(f"\n🧩 [双方向穴埋め 1] 「{infill_prefix}」 + [MASK×14] + 「{infill_suffix}」")
    print(f"   → {infill_text}")
    print(f"🧩 [双方向穴埋め 2] 「{infill2_prefix}」 + [MASK×8] + 「{infill2_suffix}」")
    print(f"   → {infill2_text}", flush=True)

    # 速度再計測 (64トークン)
    prompt_dummy = [10, 20, 30, 40, 50, 60, 70, 80]
    diff_speed = []
    with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
        for k_steps in [8, 16, 32, 64]:
            _ = m_diff.sample_parallel(prompt_dummy, gen_len=64, num_steps=k_steps)
            if device == "cuda":
                torch.cuda.synchronize()
            ts = time.perf_counter()
            for _ in range(3):
                _ = m_diff.sample_parallel(prompt_dummy, gen_len=64, num_steps=k_steps)
            if device == "cuda":
                torch.cuda.synchronize()
            ms = ((time.perf_counter() - ts) / 3.0) * 1000.0
            diff_speed.append({"steps": k_steps, "tokens_per_step": round(64 / k_steps, 1), "total_ms": round(ms, 2)})

    torch.save(
        {"config": asdict(m_diff.cfg), "mask_token_id": MASK_ID, "model_state": {k: v.half().cpu() for k, v in m_diff.state_dict().items()}},
        base_dir / "mini_diffusion_ja_4m.pt",
    )
    return best_m, history, gen_diff, diff_steps_text, infill_text, infill2_text, diff_speed


def run_mqar_induction(device: str) -> dict:
    """
    Induction Head 理論（2層Attentionの必要性）を実証する MQAR ベンチマーク:
      - Llama 3    : 4層 Attention (MHA 4H)
      - Mamba-2    : 6層 Pure SSM (Attentionゼロ)
      - Hybrid-1A  : MMLM  (3層 Mamba + 1層 Attention → KV 75%減, ただし1層ではInduction Headが形成しにくい)
      - Hybrid-2A  : MLML  (2層 Mamba + 2層 Attention → KV 50%減, 2層でInduction Head完成！)
    SEQ = 64, ペア数 = 4 / 8 / 12 (未知ランダムKey→Value)
    """
    print("\n" + "=" * 94)
    print("🧠 [2/2] MQAR（干し草の針・連想記憶）4モデル対決：Induction Head 相転移の実証")
    print("   └ Llama 3 (4層Attn) vs Mamba-2 (0層Attn) vs Hybrid-1A (1層Attn) vs Hybrid-2A (2層Attn)")
    print("=" * 94, flush=True)

    V_mq = 128
    SEQ = 64
    D = 128
    pair_levels = [4, 8, 12]

    models = {}
    torch.manual_seed(123)
    models["llama3"] = MiniLlama3Long(
        Llama3Config(vocab_size=V_mq, block_size=SEQ, n_embd=D, n_head=4, n_kv_head=4, n_layer=3, ffn_dim=320, dropout=0.0),
        max_rope_len=128,
    ).to(device)

    torch.manual_seed(123)
    models["mamba"] = MiniMamba(
        MambaConfig(vocab_size=V_mq, block_size=SEQ, n_embd=D, n_layer=5, expand=2, n_heads=8, ngroups=2, d_state=16, d_conv=4, chunk_size=32, dropout=0.0, use_checkpoint=False)
    ).to(device)

    torch.manual_seed(123)
    models["hybrid_1attn"] = MiniJambaHybrid(
        HybridConfig(vocab_size=V_mq, block_size=SEQ, n_embd=D, layer_pattern="MMLM", n_head=4, n_kv_head=4, ffn_dim=320, expand=2, ssm_heads=8, ngroups=2, d_state=16, d_conv=4, chunk_size=32, dropout=0.0, use_checkpoint=False),
        max_rope_len=128,
    ).to(device)

    torch.manual_seed(123)
    models["hybrid_2attn"] = MiniJambaHybrid(
        HybridConfig(vocab_size=V_mq, block_size=SEQ, n_embd=D, layer_pattern="MLML", n_head=4, n_kv_head=4, ffn_dim=320, expand=2, ssm_heads=8, ngroups=2, d_state=16, d_conv=4, chunk_size=32, dropout=0.0, use_checkpoint=False),
        max_rope_len=128,
    ).to(device)

    mqar_out = {}
    steps = 1500
    batch_size = 64

    for name, model in models.items():
        n_params = model.count_parameters()
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-4)
        t0 = time.perf_counter()

        for step in range(1, steps + 1):
            model.train()
            n_pairs = pair_levels[step % len(pair_levels)]
            xb, yb, _ = make_mqar_batch(batch_size, n_pairs, SEQ, V_mq, device)
            logits = model(xb)
            loss = F.cross_entropy(logits.reshape(-1, V_mq), yb.reshape(-1), ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

        model.eval()
        acc = {}
        with torch.no_grad():
            for np_ in pair_levels:
                torch.manual_seed(9600 + np_)
                correct = 0
                total = 0
                for _ in range(12):
                    xb, yb, mask = make_mqar_batch(64, np_, SEQ, V_mq, device)
                    preds = model(xb).argmax(dim=-1)
                    correct += int(((preds == yb) & mask).sum().item())
                    total += int(mask.sum().item())
                acc[f"acc_pairs_{np_}"] = round(100.0 * correct / total, 2)

        elapsed = round(time.perf_counter() - t0, 1)
        mqar_out[name] = {"params": n_params, "train_sec": elapsed, **acc}
        print(
            f"   [{name:<12}] Params: {n_params:7,} ({elapsed:4.1f}s) | "
            f"4ペア: {acc['acc_pairs_4']:6.2f}% | 8ペア: {acc['acc_pairs_8']:6.2f}% | 12ペア: {acc['acc_pairs_12']:6.2f}%",
            flush=True,
        )

    return mqar_out


def main():
    base_dir = Path(__file__).parent
    device = "cuda" if torch.cuda.is_available() else "cpu"

    diff_m, diff_h, gen_diff, diff_steps, infill1, infill2, diff_speed = run_diffullama(base_dir, device)
    mqar_res = run_mqar_induction(device)

    json_path = base_dir / "post_transformer_results.json"
    data = json.loads(json_path.read_text(encoding="utf-8"))

    # From-scratch Diffusion の既存記録を保持しつつ、DiffuLLaMA 適応結果も記録！
    if "diffusion_scratch" not in data["benchmark1_lm"]:
        data["benchmark1_lm"]["diffusion_scratch"] = data["benchmark1_lm"]["diffusion"]
    data["benchmark1_lm"]["diffusion_diffullama"] = {**diff_m, "history": diff_h}

    ar_ms = data["benchmark2_inference_scaling"]["ar_llama3_64tok_ms"]
    for row in diff_speed:
        row["speedup_vs_ar"] = round(ar_ms / max(row["total_ms"], 1e-3), 2)
    data["benchmark2_inference_scaling"]["diffusion_parallel"] = diff_speed
    data["benchmark3_mqar"] = mqar_res
    data["samples"]["diffusion"] = gen_diff
    data["samples"]["diffusion_trajectory"] = diff_steps
    data["samples"]["diffusion_infilling"]["result"] = infill1
    data["samples"]["diffusion_infilling_2"] = {"prefix": "吾輩は", "suffix": "名前はまだ無い。", "result": infill2}

    json_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n✅ {json_path.name} を最終結果で更新完了！", flush=True)


if __name__ == "__main__":
    main()

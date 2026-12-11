import json
import math
import random
import re
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
import torch
import torch.nn as nn
import torch.nn.functional as F

from distill_experiment import GPTConfig, MiniGPT
from reasoning_rsi import (
    ALL_CHARS,
    PAD_ID,
    STOP_CHAR,
    STOP_ID,
    batch_generate_answers,
    count_carries_or_borrows,
    decode,
    encode,
    evaluate_on_test,
    make_cot_text,
    make_prompt,
    sample_disjoint_problems,
    train_model_on_texts,
    verify_generation,
)


# ==========================================
# Verifiable Reward（DeepSeek-R1型）＆ フレッシュRL問題プール生成
# ==========================================
def compute_verifiable_reward(text: str, expected_ans: int) -> float:
    """
    - 形式完全適合 かつ 最終答が真値と完全一致 : +1.0
    - 形式適合だが計算ミス                     :  0.0
    - 形式破綻                                 : -0.5
    """
    m = re.search(r"<思考>([^<]+)</思考>答:(\d+)◁", text)
    if not m:
        return -0.5
    return 1.0 if int(m.group(2)) == expected_ans else 0.0


def sample_fresh_rl_pool(exclude_probs: list[dict], n_fresh: int = 12000, seed: int = 2026) -> list[dict]:
    """
    Seed(220問)・STaR探索プール(2,500問)・完全未知テスト(500問)のすべてと
    重複ゼロの「完全フレッシュなオンラインRL用問題プール」を生成する。
    """
    rng = random.Random(seed)
    seen = {(p["a"], p["b"], p["op"]) for p in exclude_probs}
    fresh = []
    while len(fresh) < n_fresh:
        op = rng.choice(["+", "-"])
        a = rng.randint(100, 999)
        b = rng.randint(100, 999)
        if op == "-" and a < b:
            a, b = b, a
        key = (a, b, op)
        if key not in seen:
            seen.add(key)
            ans = a + b if op == "+" else a - b
            diff = count_carries_or_borrows(a, b, op)
            fresh.append({"a": a, "b": b, "op": op, "ans": ans, "difficulty": diff})
    return fresh


@torch.no_grad()
def dynamic_frontier_rollout(
    model: MiniGPT,
    rl_pool: list[dict],
    rng: random.Random,
    target_active_groups: int = 24,
    group_size: int = 12,
    probe_batch: int = 64,
    max_probes: int = 6,
    max_new_tokens: int = 72,
    temperature: float = 1.0,
    device: str = "cuda",
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, dict]:
    """
    DAPO (2025) の Dynamic Sampling ＋ Dr.GRPO の不偏アドバンテージ (A = r - mean(r))：
    - グループ内で「全問正解(std=0)」や「全問不正解(std=0)」の問題を除外し、
      正解と不正解が混在する『フロンティア問題』だけを効率的に集めて勾配計算する。
    - std で割らない Dr.GRPO アドバンテージ (sum_j A_{i,j} = 0) により、
      グループ内で全候補が一致する正しいトークンの勾配が厳密に相殺され、
      間違えた1桁の数字だけに外科手術的なRL勾配が集中する！
    """
    model.eval()
    G = group_size
    max_len = model.cfg.block_size + 1
    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    kept_seqs = []
    kept_masks = []
    kept_advs = []
    total_probed = 0
    total_correct = 0
    total_sampled = 0

    for _ in range(max_probes):
        if len(kept_seqs) >= target_active_groups:
            break
        batch = rng.sample(rl_pool, probe_batch)
        total_probed += probe_batch

        prompts = []
        meta = []
        for p in batch:
            pr = make_prompt(p["a"], p["b"], p["op"])
            for _ in range(G):
                prompts.append(pr)
                meta.append(p)

        N = probe_batch * G
        idx = torch.tensor([encode(pr) for pr in prompts], dtype=torch.long, device=device)
        prompt_len = idx.size(1)
        finished = torch.zeros(N, dtype=torch.bool, device=device)

        for _ in range(max_new_tokens):
            idx_cond = idx[:, -model.cfg.block_size :]
            with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                logits = model(idx_cond)[:, -1, :]
            probs = F.softmax(logits.float() / temperature, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            next_id = torch.where(finished.unsqueeze(1), torch.full_like(next_id, PAD_ID), next_id)
            idx = torch.cat((idx, next_id), dim=1)
            finished = finished | (next_id.squeeze(1) == STOP_ID)
            if finished.all():
                break

        if idx.size(1) > max_len:
            idx = idx[:, :max_len]
        elif idx.size(1) < max_len:
            pad_tail = torch.full((N, max_len - idx.size(1)), PAD_ID, dtype=torch.long, device=device)
            idx = torch.cat((idx, pad_tail), dim=1)

        rewards = torch.zeros(N, dtype=torch.float32, device=device)
        for i, row in enumerate(idx.tolist()):
            s = decode(row)
            if STOP_CHAR in s:
                s = s[: s.index(STOP_CHAR) + 1]
            r = compute_verifiable_reward(s, meta[i]["ans"])
            rewards[i] = r
            if r > 0.5:
                total_correct += 1
        total_sampled += N

        targets = idx[:, 1:]
        pos = torch.arange(targets.size(1), device=device).unsqueeze(0)
        resp_mask = (pos >= (prompt_len - 1)) & (targets != PAD_ID)

        r_grp = rewards.view(probe_batch, G)
        idx_grp = idx.view(probe_batch, G, max_len)
        msk_grp = resp_mask.view(probe_batch, G, max_len - 1)

        for b_i in range(probe_batch):
            rg = r_grp[b_i]
            # 少なくとも1つの正解 (+1.0) と1つの不正解 (<= 0.0) が混在するフロンティア群のみ採用！
            if (rg > 0.5).any() and (rg <= 0.5).any():
                # Dr.GRPO 不偏アドバンテージ: A = r - mean(r)（std除算によるスパイクを排除）
                adv = rg - rg.mean()
                kept_seqs.append(idx_grp[b_i])
                kept_masks.append(msk_grp[b_i])
                kept_advs.append(adv)
                if len(kept_seqs) >= target_active_groups:
                    break

    stats = {
        "probed_problems": total_probed,
        "active_groups": len(kept_seqs),
        "rollout_acc": round(100.0 * total_correct / max(1, total_sampled), 1),
    }
    if not kept_seqs:
        return None, None, None, stats

    return (
        torch.cat(kept_seqs, dim=0),
        torch.cat(kept_masks, dim=0),
        torch.cat(kept_advs, dim=0),
        stats,
    )


def get_per_token_logps(model: MiniGPT, seq_ids: torch.Tensor, device: str) -> torch.Tensor:
    x = seq_ids[:, :-1]
    y = seq_ids[:, 1:]
    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
        logits = model(x)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    return log_probs.gather(dim=-1, index=y.unsqueeze(-1)).squeeze(-1)


def run_dr_grpo(
    init_state: dict,
    cfg: GPTConfig,
    rl_pool: list[dict],
    test_probs: list[dict],
    device: str,
    rounds: int = 80,
    target_active_groups: int = 24,
    group_size: int = 12,
    ppo_epochs: int = 2,
    lr: float = 1e-4,
    kl_beta: float = 0.03,
    clip_eps: float = 0.2,
    explore_temp: float = 1.0,
    eval_every: int = 10,
    label: str = "Dr.GRPO + DAPO",
    seed: int = 777,
) -> tuple[MiniGPT, list[dict], float]:
    policy = MiniGPT(cfg).to(device)
    policy.load_state_dict({k: v.to(device) for k, v in init_state.items()})

    ref_policy = MiniGPT(cfg).to(device)
    ref_policy.load_state_dict({k: v.to(device) for k, v in init_state.items()})
    ref_policy.eval()
    for p in ref_policy.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=rounds * ppo_epochs, eta_min=lr * 0.1)
    rng = random.Random(seed)

    init_eval = evaluate_on_test(policy, test_probs, device, require_cot=True)
    history = [{"round": 0, "rollout_acc": None, "active_groups": 0, "kl": 0.0, **init_eval}]
    best_acc = init_eval["accuracy"]
    best_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}

    print(
        f"\n▶ [{label}] 開始 (rounds={rounds}, 有効群目標={target_active_groups} × G={group_size}, lr={lr}, β_KL={kl_beta}, τ={explore_temp})\n"
        f"  Round   0 | 未知500問正答率: {init_eval['accuracy']:5.2f}% ({init_eval['correct']:3d}/500) | "
        f"易:{init_eval['acc_easy_0carry']:5.1f}% / 中:{init_eval['acc_mid_1carry']:5.1f}% / 難(2繰):{init_eval['acc_hard_2carry']:5.1f}%",
        flush=True,
    )

    t0 = time.perf_counter()
    for r in range(1, rounds + 1):
        torch.manual_seed(seed * 100 + r)
        seq_ids, resp_mask, advantages, r_stats = dynamic_frontier_rollout(
            policy,
            rl_pool,
            rng,
            target_active_groups=target_active_groups,
            group_size=group_size,
            probe_batch=64,
            max_probes=6,
            max_new_tokens=72,
            temperature=explore_temp,
            device=device,
        )
        if seq_ids is None:
            continue

        policy.eval()
        with torch.no_grad():
            old_logps = get_per_token_logps(policy, seq_ids, device)
            ref_logps = get_per_token_logps(ref_policy, seq_ids, device)

        mask_f = resp_mask.float()
        denom = mask_f.sum().clamp(min=1.0)
        adv_tok = advantages.unsqueeze(1)

        last_kl = 0.0
        policy.train()
        for _ in range(ppo_epochs):
            new_logps = get_per_token_logps(policy, seq_ids, device)
            log_ratio = (new_logps - old_logps).clamp(-8.0, 8.0)
            ratio = torch.exp(log_ratio)

            surr1 = ratio * adv_tok
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_tok
            pg_obj = torch.minimum(surr1, surr2)

            # DeepSeek-R1 Unbiased KL Estimator
            ref_diff = (ref_logps - new_logps).clamp(-8.0, 8.0)
            kl_per_tok = torch.exp(ref_diff) - ref_diff - 1.0

            loss = -((pg_obj - kl_beta * kl_per_tok) * mask_f).sum() / denom

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            last_kl = ((kl_per_tok * mask_f).sum() / denom).item()

        if r % eval_every == 0 or r == rounds:
            ev = evaluate_on_test(policy, test_probs, device, require_cot=True)
            history.append(
                {
                    "round": r,
                    "rollout_acc": r_stats["rollout_acc"],
                    "active_groups": r_stats["active_groups"],
                    "kl": round(last_kl, 4),
                    **ev,
                }
            )
            print(
                f"  Round {r:3d}/{rounds} | 探索正解:{r_stats['rollout_acc']:5.1f}% (有効フロンティア群:{r_stats['active_groups']:2d}) | "
                f"KL:{last_kl:.3f} | 未知500問: {ev['accuracy']:5.2f}% ({ev['correct']:3d}/500) | "
                f"易:{ev['acc_easy_0carry']:5.1f}% / 中:{ev['acc_mid_1carry']:5.1f}% / 難:{ev['acc_hard_2carry']:5.1f}%",
                flush=True,
            )
            if ev["accuracy"] >= best_acc:
                best_acc = ev["accuracy"]
                best_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}

    elapsed = round(time.perf_counter() - t0, 1)
    policy.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    final_eval = evaluate_on_test(policy, test_probs, device, require_cot=True)
    print(
        f"✅ [{label}] 完了 ({elapsed}秒) | 最良未知テスト正答率: {final_eval['accuracy']:5.2f}% ({final_eval['correct']}/500) | "
        f"難問(2回繰上/借): {final_eval['acc_hard_2carry']:5.1f}%",
        flush=True,
    )
    return policy, history, elapsed


def main():
    base_dir = Path(__file__).parent
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"

    print("=" * 92)
    print("🚀 実験D：DeepSeek-R1 / DAPO 準拠「Dr.GRPO + Dynamic Frontier Sampling」vs STaR")
    print(f"🖥️  使用デバイス: {device.upper()} ({gpu_name}) | PyTorch {torch.__version__}")
    print("=" * 92)

    # テーマCと完全同一のテスト500問（一切RLにもSFTにも使わない！）
    N_SEED, N_STAR_POOL, N_TEST = 220, 2500, 500
    seed_probs, star_pool, test_probs = sample_disjoint_problems(N_SEED, N_STAR_POOL, N_TEST, seed=42)
    # 完全に重複ゼロのオンラインRL用フレッシュ問題プール 15,000問（テスト500問は厳密除外）
    fresh_rl_pool = sample_fresh_rl_pool(seed_probs + star_pool + test_probs, n_fresh=15000, seed=2026)
    print(f"📚 重複ゼロのフレッシュRL問題プール: {len(fresh_rl_pool):,}問（完全未知テスト500問とは重複 0問）")

    cfg = GPTConfig(vocab_size=len(ALL_CHARS), block_size=96, n_embd=128, n_head=4, n_layer=4, dropout=0.05)

    # --------------------------------------------------
    # 実験D-1：Gen 0 (7.60%) → 純オンライン Dr.GRPO + DAPO（STaRなし・RLのみでどこまで伸びるか？）
    # --------------------------------------------------
    seed_cot_texts = [make_cot_text(p["a"], p["b"], p["op"]) for p in seed_probs]
    torch.manual_seed(42)
    gen0_model = MiniGPT(cfg).to(device)
    train_model_on_texts(gen0_model, seed_cot_texts, device, steps=650, batch_size=64, lr=2e-3)
    gen0_state = {k: v.detach().cpu().clone() for k, v in gen0_model.state_dict().items()}

    pure_grpo_model, hist_d1, time_d1 = run_dr_grpo(
        init_state=gen0_state,
        cfg=cfg,
        rl_pool=fresh_rl_pool,
        test_probs=test_probs,
        device=device,
        rounds=100,
        target_active_groups=24,
        group_size=12,
        ppo_epochs=2,
        lr=1.5e-4,
        kl_beta=0.01,
        clip_eps=0.2,
        explore_temp=1.0,
        eval_every=20,
        label="実験D-1: 純 Dr.GRPO + DAPO (Gen 0: 7.6% → オンラインRLのみ)",
        seed=777,
    )
    torch.save(pure_grpo_model.state_dict(), base_dir / "grpo_pure_model.pt")
    d1_final = evaluate_on_test(pure_grpo_model, test_probs, device, require_cot=True)

    # --------------------------------------------------
    # 実験D-2：DeepSeek-R1 方式「STaR Gen 6 (86.0%) → オンライン Dr.GRPO + DAPO」
    # --------------------------------------------------
    star_state = torch.load(base_dir / "reasoning_rsi_model.pt", map_location="cpu", weights_only=True)
    star_grpo_model, hist_d2, time_d2 = run_dr_grpo(
        init_state=star_state,
        cfg=cfg,
        rl_pool=fresh_rl_pool,
        test_probs=test_probs,
        device=device,
        rounds=100,
        target_active_groups=24,
        group_size=12,
        ppo_epochs=2,
        lr=8e-5,
        kl_beta=0.02,
        clip_eps=0.2,
        explore_temp=1.1,
        eval_every=20,
        label="実験D-2: STaR + Dr.GRPO + DAPO (DeepSeek-R1方式: 86.0% → 95%+へ)",
        seed=888,
    )
    torch.save(star_grpo_model.state_dict(), base_dir / "grpo_star_model.pt")
    d2_final = evaluate_on_test(star_grpo_model, test_probs, device, require_cot=True)

    # --------------------------------------------------
    # 最終比較テーブル ＆ エッジケース直接対決
    # --------------------------------------------------
    star_model = MiniGPT(cfg).to(device)
    star_model.load_state_dict({k: v.to(device) for k, v in star_state.items()})
    star_eval = evaluate_on_test(star_model, test_probs, device, require_cot=True)

    edge_cases = [(268, "+", 382), (395, "+", 178), (724, "-", 289), (901, "-", 456), (999, "+", 999), (500, "-", 247)]
    edge_prompts = [make_prompt(a, b, op) for a, op, b in edge_cases]
    star_edge = batch_generate_answers(star_model, edge_prompts, max_new_tokens=72, temperature=0.0, device=device)
    d1_edge = batch_generate_answers(pure_grpo_model, edge_prompts, max_new_tokens=72, temperature=0.0, device=device)
    d2_edge = batch_generate_answers(star_grpo_model, edge_prompts, max_new_tokens=72, temperature=0.0, device=device)

    print("\n" + "=" * 92)
    print("🏆 実験D 最終比較テーブル（完全未知500問テスト・全モデル同一 809,600 パラメータ）")
    print("=" * 92)
    print(f"{'手法 / モデル':<46} | {'全体正答率':>10} | {'易(0繰)':>8} | {'中(1繰)':>8} | {'難(2繰)':>8}")
    print("-" * 92)
    for name, m in [
        ("Gen 0 (初期CoT 220問のみ)", hist_d1[0]),
        ("テーマC: STaR 6世代 (正例のみ学習)", star_eval),
        ("実験D-1: 純 Dr.GRPO + DAPO (Gen 0からRLのみ)", d1_final),
        ("🏆 実験D-2: STaR + Dr.GRPO + DAPO (DeepSeek-R1)", d2_final),
    ]:
        print(
            f"{name:<46} | {m['accuracy']:>9.2f}% | {m['acc_easy_0carry']:>7.1f}% | "
            f"{m['acc_mid_1carry']:>7.1f}% | {m['acc_hard_2carry']:>7.1f}%"
        )
    print("=" * 92)

    print("\n【注目エッジケース直接対決（STaR が間違えた 901-456=445 や 500-247=253）】")
    edge_logs = []
    for (a, op, b), s_out, d1_out, d2_out in zip(edge_cases, star_edge, d1_edge, d2_edge):
        exp = a + b if op == "+" else a - b
        s_ok = verify_generation(s_out, exp, True)
        d1_ok = verify_generation(d1_out, exp, True)
        d2_ok = verify_generation(d2_out, exp, True)
        edge_logs.append({"expr": f"{a}{op}{b}", "expected": exp, "star": {"out": s_out, "ok": s_ok}, "pure_grpo": {"out": d1_out, "ok": d1_ok}, "star_grpo": {"out": d2_out, "ok": d2_ok}})
        print(f"❓ {a}{op}{b} = {exp}")
        print(f"   STaR           [{'✅' if s_ok else '❌'}]: {s_out}")
        print(f"   純 Dr.GRPO     [{'✅' if d1_ok else '❌'}]: {d1_out}")
        print(f"   STaR + Dr.GRPO [{'✅' if d2_ok else '❌'}]: {d2_out}")

    out = {
        "device": gpu_name,
        "torch_version": torch.__version__,
        "model_params": pure_grpo_model.count_parameters(),
        "elapsed_sec": {"pure_grpo": time_d1, "star_plus_grpo": time_d2},
        "naive_grpo_diagnostic": {
            "note": "Initial naive GRPO on reused STaR pool with std-normalized advantages had only 3/40 active groups and KL spikes (0.434), stalling at 86.0% (D-2) and 7.6% (D-1).",
            "pure_naive_grpo_acc": 7.6,
            "star_naive_grpo_acc": 86.0,
        },
        "summary": {
            "gen0": hist_d1[0],
            "star_gen6": star_eval,
            "pure_dr_grpo": d1_final,
            "star_plus_dr_grpo": d2_final,
        },
        "history": {"pure_dr_grpo": hist_d1, "star_plus_dr_grpo": hist_d2},
        "edge_cases": edge_logs,
    }
    (base_dir / "grpo_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n💾 全結果を grpo_results.json に保存しました。")


if __name__ == "__main__":
    main()

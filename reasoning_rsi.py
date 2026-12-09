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

STOP_CHAR = "◁"
PAD_CHAR = "□"


# ==========================================
# 3桁加減算の自動問題生成 & 途中式（CoT）＆ 検証器
# ==========================================
def make_cot_text(a: int, b: int, op: str) -> str:
    """人間が用意する初期シード用の途中式（Chain-of-Thought）"""
    a0, a1, a2 = a % 10, (a // 10) % 10, a // 100
    b0, b1, b2 = b % 10, (b // 10) % 10, b // 100
    if op == "+":
        s0 = a0 + b0
        r0, c0 = s0 % 10, s0 // 10
        s1 = a1 + b1 + c0
        r1, c1 = s1 % 10, s1 // 10
        s2 = a2 + b2 + c1
        ans = a + b
        return (
            f"問:{a}+{b}=<思考>"
            f"1位:{a0}+{b0}={s0}(残{r0}繰{c0});"
            f"10位:{a1}+{b1}+{c0}={s1}(残{r1}繰{c1});"
            f"100位:{a2}+{b2}+{c1}={s2}"
            f"</思考>答:{ans}{STOP_CHAR}"
        )
    else:
        if a0 < b0:
            r0, br0 = a0 + 10 - b0, 1
            st0 = f"{a0}+10-{b0}={r0}(借1)"
        else:
            r0, br0 = a0 - b0, 0
            st0 = f"{a0}-{b0}={r0}(借0)"

        t1 = a1 - br0
        if t1 < b1:
            r1, br1 = t1 + 10 - b1, 1
            st1 = f"{a1}-{br0}+10-{b1}={r1}(借1)"
        else:
            r1, br1 = t1 - b1, 0
            st1 = f"{a1}-{br0}-{b1}={r1}(借0)"

        r2 = a2 - br1 - b2
        st2 = f"{a2}-{br1}-{b2}={r2}"
        ans = a - b
        return f"問:{a}-{b}=<思考>1位:{st0};10位:{st1};100位:{st2}</思考>答:{ans}{STOP_CHAR}"


def make_direct_text(a: int, b: int, op: str) -> str:
    """比較用：途中式なしの直接回答フォーマット（No-CoT Baseline）"""
    ans = a + b if op == "+" else a - b
    return f"問:{a}{op}{b}=答:{ans}{STOP_CHAR}"


def make_prompt(a: int, b: int, op: str) -> str:
    return f"問:{a}{op}{b}="


def count_carries_or_borrows(a: int, b: int, op: str) -> int:
    """繰り上がり・繰り下がりの回数を数える（難易度分析用: 0回=易, 1回=中, 2回=難）"""
    a0, a1 = a % 10, (a // 10) % 10
    b0, b1 = b % 10, (b // 10) % 10
    if op == "+":
        c0 = 1 if (a0 + b0) >= 10 else 0
        c1 = 1 if (a1 + b1 + c0) >= 10 else 0
        return c0 + c1
    else:
        br0 = 1 if a0 < b0 else 0
        br1 = 1 if (a1 - br0) < b1 else 0
        return br0 + br1


def sample_disjoint_problems(n_seed: int, n_unlabeled: int, n_test: int, seed: int = 42):
    """シード・探索用（答え未ラベル）・完全未知テストの3集合を重複ゼロで生成"""
    rng = random.Random(seed)
    seen = set()
    all_probs = []
    total = n_seed + n_unlabeled + n_test
    while len(all_probs) < total:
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
            all_probs.append({"a": a, "b": b, "op": op, "ans": ans, "difficulty": diff})

    return (
        all_probs[:n_seed],
        all_probs[n_seed : n_seed + n_unlabeled],
        all_probs[n_seed + n_unlabeled :],
    )


def verify_generation(text: str, expected_ans: int, require_cot: bool = True) -> bool:
    """Verifiable Reward（厳密自動検証器：DeepSeek-R1 / STaR方式）"""
    if require_cot:
        m = re.search(r"<思考>([^<]+)</思考>答:(\d+)◁", text)
        if not m:
            return False
        return int(m.group(2)) == expected_ans
    else:
        m = re.search(r"=答:(\d+)◁", text)
        if not m:
            return False
        return int(m.group(1)) == expected_ans


# ==========================================
# トークナイザー・バッチ化・高速GPU生成
# ==========================================
ALL_CHARS = sorted(
    list(
        set(
            "0123456789+-=(),;:<>/"
            "問答思考位残繰借"
            + STOP_CHAR
            + PAD_CHAR
        )
    )
)
STOI = {ch: i for i, ch in enumerate(ALL_CHARS)}
ITOS = {i: ch for i, ch in enumerate(ALL_CHARS)}
PAD_ID = STOI[PAD_CHAR]
STOP_ID = STOI[STOP_CHAR]
EQ_ID = STOI["="]


def encode(s: str) -> list[int]:
    return [STOI[c] for c in s if c in STOI]


def decode(ids: list[int]) -> str:
    return "".join(ITOS[i] for i in ids if i != PAD_ID)


def build_dataset_tensors(texts: list[str], block_size: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """プロンプト部分（'=' まで）とPAD部分のLossを -100 でマスクし、思考＆回答部分のみ学習する"""
    xs, ys = [], []
    for t in texts:
        ids = encode(t)[: block_size + 1]
        pad_len = (block_size + 1) - len(ids)
        seq = ids + [PAD_ID] * pad_len
        x = seq[:-1]
        y = seq[1:]

        # '=' より前の問題文（問:XXX+YYY=）と PAD は予測対象外（-100）にマスク
        eq_pos = x.index(EQ_ID) if EQ_ID in x else 0
        masked_y = []
        for idx_pos, target_id in enumerate(y):
            if idx_pos < eq_pos or target_id == PAD_ID:
                masked_y.append(-100)
            else:
                masked_y.append(target_id)
        xs.append(x)
        ys.append(masked_y)

    return torch.tensor(xs, dtype=torch.long, device=device), torch.tensor(ys, dtype=torch.long, device=device)


@torch.no_grad()
def batch_generate_answers(
    model: MiniGPT,
    prompts: list[str],
    max_new_tokens: int,
    temperature: float,
    device: str,
    batch_size: int = 512,
) -> list[str]:
    """プロンプト長が同一（例: '問:478+365=' はすべて10文字）であることを活かした超高速GPU並列生成"""
    model.eval()
    results = []
    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        idx = torch.tensor([encode(p) for p in chunk], dtype=torch.long, device=device)
        finished = torch.zeros(len(chunk), dtype=torch.bool, device=device)

        for _ in range(max_new_tokens):
            idx_cond = idx[:, -model.cfg.block_size :]
            with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                logits = model(idx_cond)[:, -1, :]

            if temperature <= 0.0:
                next_id = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                probs = F.softmax(logits.float() / temperature, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)

            next_id = torch.where(finished.unsqueeze(1), torch.full_like(next_id, PAD_ID), next_id)
            idx = torch.cat((idx, next_id), dim=1)
            finished = finished | (next_id.squeeze(1) == STOP_ID)
            if finished.all():
                break

        for row in idx.tolist():
            s = decode(row)
            if STOP_CHAR in s:
                s = s[: s.index(STOP_CHAR) + 1]
            results.append(s)

    return results


# ==========================================
# 学習・評価関数
# ==========================================
def train_model_on_texts(
    model: MiniGPT,
    texts: list[str],
    device: str,
    steps: int,
    batch_size: int = 128,
    lr: float = 2e-3,
    ref_model: MiniGPT | None = None,
    kl_alpha: float = 0.0,
):
    X, Y = build_dataset_tensors(texts, model.cfg.block_size, device)
    n = X.size(0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=lr * 0.1)
    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    model.train()
    last_loss = 0.0
    for _ in range(steps):
        ix = torch.randint(0, n, (min(batch_size, n),), device=device)
        xb, yb = X[ix], Y[ix]
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
            logits = model(xb)
            V = logits.size(-1)
            ce_loss = F.cross_entropy(logits.reshape(-1, V), yb.reshape(-1), ignore_index=-100)
            if ref_model is not None and kl_alpha > 0.0:
                with torch.no_grad():
                    ref_logits = ref_model(xb)
                valid_mask = yb.reshape(-1) != -100
                s_lp = F.log_softmax(logits.reshape(-1, V)[valid_mask].float(), dim=-1)
                t_p = F.softmax(ref_logits.reshape(-1, V)[valid_mask].float(), dim=-1)
                kl_loss = F.kl_div(s_lp, t_p, reduction="batchmean")
                loss = (1.0 - kl_alpha) * ce_loss + kl_alpha * kl_loss
            else:
                loss = ce_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        last_loss = loss.item()
    return round(last_loss, 4)


def evaluate_on_test(model: MiniGPT, test_probs: list[dict], device: str, require_cot: bool = True) -> dict:
    """完全未知の500問に対する Greedy (Pass@1) 正答率を全体・難易度別に計測"""
    prompts = [make_prompt(p["a"], p["b"], p["op"]) for p in test_probs]
    max_tok = 72 if require_cot else 12
    outs = batch_generate_answers(model, prompts, max_new_tokens=max_tok, temperature=0.0, device=device)

    correct = 0
    by_diff = {0: [0, 0], 1: [0, 0], 2: [0, 0]}
    samples = []
    for p, out in zip(test_probs, outs):
        ok = verify_generation(out, p["ans"], require_cot=require_cot)
        if ok:
            correct += 1
            by_diff[p["difficulty"]][0] += 1
        by_diff[p["difficulty"]][1] += 1
        if len(samples) < 6:
            samples.append({"problem": make_prompt(p["a"], p["b"], p["op"]), "expected": p["ans"], "difficulty": p["difficulty"], "output": out, "correct": ok})

    return {
        "accuracy": round(100.0 * correct / len(test_probs), 2),
        "correct": correct,
        "total": len(test_probs),
        "acc_easy_0carry": round(100.0 * by_diff[0][0] / max(1, by_diff[0][1]), 1),
        "acc_mid_1carry": round(100.0 * by_diff[1][0] / max(1, by_diff[1][1]), 1),
        "acc_hard_2carry": round(100.0 * by_diff[2][0] / max(1, by_diff[2][1]), 1),
        "samples": samples,
    }


# ==========================================
# メイン：テーマC 思考型RSI（ミニSTaR / DeepSeek-R1風）実験
# ==========================================
def main():
    base_dir = Path(__file__).parent
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"

    print("=" * 84)
    print("🧠 テーマC：思考型RSI（ミニ DeepSeek-R1 / STaR）— 3桁加減算の自力推論獲得実験")
    print(f"🖥️  使用デバイス: {device.upper()} ({gpu_name}) | PyTorch {torch.__version__}")
    print("=" * 84)

    # 重複ゼロの3分割データセット作成
    N_SEED = 220         # 人間が教える初期シード例（たった220問だけ！）
    N_UNLABELED = 2500   # 途中式なしの未知探索問題（自力で試行錯誤して解く）
    N_TEST = 500         # 完全未知の最終評価テスト（学習には一切使わない）
    seed_probs, unlabeled_probs, test_probs = sample_disjoint_problems(N_SEED, N_UNLABELED, N_TEST, seed=42)

    print(
        f"📚 問題セット構成（3桁の足し算・引き算、すべて重複ゼロ）:\n"
        f"   ・初期教師データ (Seed CoT)     : {N_SEED:,}問（人間が途中式を教えるのはこれだけ）\n"
        f"   ・自己探索プール (Unlabeled)    : {N_UNLABELED:,}問（途中式なし・正誤判定のみ自動検証）\n"
        f"   ・完全未知テスト (Held-out Test): {N_TEST:,}問（汎化性能の厳密測定用）\n"
    )

    cfg = GPTConfig(vocab_size=len(ALL_CHARS), block_size=96, n_embd=128, n_head=4, n_layer=4, dropout=0.05)

    # --------------------------------------------------
    # 比較対象1：思考なしモデル（No-CoT Direct Baseline）
    # --------------------------------------------------
    torch.manual_seed(42)
    direct_model = MiniGPT(cfg).to(device)
    direct_texts = [make_direct_text(p["a"], p["b"], p["op"]) for p in seed_probs]
    train_model_on_texts(direct_model, direct_texts, device, steps=700, batch_size=64, lr=2e-3)
    direct_eval = evaluate_on_test(direct_model, test_probs, device, require_cot=False)
    print(
        f"📌 [比較対象: 思考なし Direct (220問のみ)] "
        f"未知テスト正答率: {direct_eval['accuracy']:5.2f}% ({direct_eval['correct']}/{N_TEST}) | "
        f"繰上0回:{direct_eval['acc_easy_0carry']}% / 1回:{direct_eval['acc_mid_1carry']}% / 2回:{direct_eval['acc_hard_2carry']}%"
    )
    print("-" * 84)

    # --------------------------------------------------
    # Gen 0：初期シード220問の途中式（CoT）だけを学習した出発点
    # --------------------------------------------------
    seed_cot_texts = [make_cot_text(p["a"], p["b"], p["op"]) for p in seed_probs]
    torch.manual_seed(42)
    model = MiniGPT(cfg).to(device)
    print(f"🌱 [Gen 0: 初期思考モデル (Seed 220問のCoTのみ)] パラメータ数: {model.count_parameters():,}")
    loss0 = train_model_on_texts(model, seed_cot_texts, device, steps=650, batch_size=64, lr=2e-3)
    eval0 = evaluate_on_test(model, test_probs, device, require_cot=True)
    print(
        f"   Gen 0 | 未知テスト正答率: {eval0['accuracy']:5.2f}% ({eval0['correct']:3d}/{N_TEST}) | "
        f"繰上0回:{eval0['acc_easy_0carry']:5.1f}% / 1回:{eval0['acc_mid_1carry']:5.1f}% / 2回(難):{eval0['acc_hard_2carry']:5.1f}% | "
        f"Loss: {loss0:.4f}"
    )

    # --------------------------------------------------
    # Gen 1 → Gen 6：思考型RSIループ（STaR / Verifiable Self-Play）
    # --------------------------------------------------
    GENS = 6
    K_ATTEMPTS = 8  # 各未知問題に対し最大8通りの思考プロセスを自力探索
    solved_bank: dict[tuple, str] = {}  # (a, b, op) -> モデル自身が発見した正解CoTトレース
    gen_logs = [{"gen": 0, "dataset_size": len(seed_cot_texts), "self_solved_total": 0, "train_loss": loss0, **eval0}]

    t_start = time.perf_counter()
    for g in range(1, GENS + 1):
        # 1. 自己探索（Self-Play）：まだ解けていない問題を含むプールから K=8 通りの途中式を試行生成
        unsolved = [p for p in unlabeled_probs if (p["a"], p["b"], p["op"]) not in solved_bank]
        # 毎回最大 900 問の未解決問題に挑戦（×8試行 = 最大7,200トレースをGPU並列探索）
        rng = random.Random(200 + g)
        batch_probs = rng.sample(unsolved, min(900, len(unsolved))) if unsolved else []

        expanded_prompts = []
        expanded_meta = []
        for p in batch_probs:
            pr = make_prompt(p["a"], p["b"], p["op"])
            for _ in range(K_ATTEMPTS):
                expanded_prompts.append(pr)
                expanded_meta.append(p)

        explore_temp = max(0.55, 0.90 - (g - 1) * 0.06)
        torch.manual_seed(300 + g)
        cands = batch_generate_answers(model, expanded_prompts, max_new_tokens=72, temperature=explore_temp, device=device, batch_size=512)

        # 2. 厳密自動検証（Verifiable Reward）：正解に到達した思考プロセスだけを回収
        newly_solved = 0
        for p, out in zip(expanded_meta, cands):
            key = (p["a"], p["b"], p["op"])
            if key in solved_bank:
                continue
            if verify_generation(out, p["ans"], require_cot=True):
                solved_bank[key] = out
                newly_solved += 1

        # 3. 再帰的自己学習（STaR方式：初期シード＋自力で発見した正解思考トレースで次世代をゼロ初期化から再学習し過学習を防ぐ）
        combined_texts = seed_cot_texts + list(solved_bank.values())
        torch.manual_seed(42)  # STaR原論文通り、毎世代フレッシュな初期重みから拡張データで再学習（過学習・崩壊防止）
        model = MiniGPT(cfg).to(device)
        train_steps = 650 + g * 150
        loss_g = train_model_on_texts(model, combined_texts, device, steps=train_steps, batch_size=128, lr=2e-3)

        # 4. 完全未知テスト500問で実力測定
        eval_g = evaluate_on_test(model, test_probs, device, require_cot=True)
        gen_logs.append(
            {
                "gen": g,
                "newly_solved": newly_solved,
                "self_solved_total": len(solved_bank),
                "dataset_size": len(combined_texts),
                "train_loss": loss_g,
                **eval_g,
            }
        )
        print(
            f"🧬 Gen {g} | 新規自力解決: +{newly_solved:4d}問 (累計 {len(solved_bank):4d}/{N_UNLABELED}) | "
            f"未知テスト正答率: {eval_g['accuracy']:5.2f}% ({eval_g['correct']:3d}/{N_TEST}) | "
            f"易:{eval_g['acc_easy_0carry']:5.1f}% / 中:{eval_g['acc_mid_1carry']:5.1f}% / 難(2繰):{eval_g['acc_hard_2carry']:5.1f}%",
            flush=True,
        )

    elapsed = round(time.perf_counter() - t_start, 1)
    torch.save(model.state_dict(), base_dir / "reasoning_rsi_model.pt")

    # --------------------------------------------------
    # 最終サマリー表示
    # --------------------------------------------------
    final_eval = gen_logs[-1]
    print("\n" + "=" * 84)
    print(f"🏆 テーマC 最終成果サマリー（総実行時間: {elapsed}秒 / RTX 4070 Ti）")
    print("=" * 84)
    print(f"  ・思考なしモデル (No-CoT, 220問)         : 未知テスト正答率 {direct_eval['accuracy']:5.2f}%")
    print(f"  ・Gen 0 (思考ありCoT, 220問のみ・RSI前)  : 未知テスト正答率 {eval0['accuracy']:5.2f}% (難問: {eval0['acc_hard_2carry']}%)")
    print(
        f"  ・Gen {GENS} (思考型RSI 6世代後・人間の追加教師0問): 未知テスト正答率 "
        f"{final_eval['accuracy']:5.2f}% (難問: {final_eval['acc_hard_2carry']}%) "
        f"【+{final_eval['accuracy'] - eval0['accuracy']:.2f}ポイント向上！】"
    )
    print("=" * 84)

    print("\n【同一の未知テスト問題に対する Gen 0 vs Gen 6 の思考プロセス進化例】")
    for s0, s6 in zip(eval0["samples"][:5], final_eval["samples"][:5]):
        m0 = "✅正解" if s0["correct"] else "❌不正解"
        m6 = "✅正解" if s6["correct"] else "❌不正解"
        print(f"❓ {s0['problem']} (正解={s0['expected']}, 繰上/借 {s0['difficulty']}回)")
        print(f"   Gen 0 [{m0}]: {s0['output']}")
        print(f"   Gen 6 [{m6}]: {s6['output']}")

    result = {
        "device": gpu_name,
        "torch_version": torch.__version__,
        "model_params": model.count_parameters(),
        "elapsed_sec": elapsed,
        "setup": {"n_seed": N_SEED, "n_unlabeled": N_UNLABELED, "n_test": N_TEST, "generations": GENS, "k_attempts": K_ATTEMPTS},
        "direct_no_cot": direct_eval,
        "generations": gen_logs,
    }
    (base_dir / "reasoning_rsi_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n💾 詳細ログを reasoning_rsi_results.json に保存しました。")


if __name__ == "__main__":
    main()

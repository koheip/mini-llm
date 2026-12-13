"""
実験N（後半：Regime 2「原子ステップ分解CoT × 推論時スケーリング則＆Compute-Optimal逆転」）
  前半（2桁×2桁掛け算・未分解Step3）で見出した「検証器過最適化（Verifier Over-Optimization）」と対比し、
  全3ステップ（1位 / 10位 / 100位）が原子的に検証可能な3桁加減算（実験C/D：完全未知500問）で
  ORM vs PRM vs PRM重み付き多数決 vs Step-Level PRM Beam Search (N=1..32) を厳密計測！

対象モデル（各 809K Mini-GPT・完全未知500問）:
  - 弱方策 (RL前): reasoning_rsi_model.pt (STaR Gen 6,    Greedy = 86.00%)
  - 強方策 (RL後): grpo_star_model.pt     (Dr.GRPO + DAPO, Greedy = 91.60%)
"""

import json
import random
import re
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path

warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
import torch
import torch.nn.functional as F

from distill_experiment import GPTConfig, MiniGPT
from grpo_reasoning import sample_fresh_rl_pool
from reasoning_rsi import (
    ALL_CHARS,
    PAD_ID,
    STOP_CHAR,
    STOP_ID,
    batch_generate_answers,
    decode,
    encode,
    make_cot_text,
    make_prompt,
    sample_disjoint_problems,
    verify_generation,
)
from test_time_scaling_prm import (
    StepVerifierTransformer,
    compute_auroc,
    score_prefix_last_batch,
    score_traces_batch,
    train_verifier,
)


class Tok3Digit:
    def __init__(self):
        self.vocab_size = len(ALL_CHARS)
        self.pad_id = PAD_ID
        self.stop_id = STOP_ID
        self.stoi = {c: i for i, c in enumerate(ALL_CHARS)}

    def encode(self, s: str) -> list[int]:
        return encode(s)

    def decode(self, ids: list[int]) -> str:
        return decode(ids)


def extract_3digit_answer(text: str) -> int | None:
    m = re.search(r"答:(\d+)", text.split(STOP_CHAR)[0])
    return int(m.group(1)) if m else None


def label_3digit_steps(prob: dict, full_text: str) -> tuple[int, int, int, int]:
    """
    3桁加減算 CoT の 1位 / 10位 / 100位 各ステップの厳密累積正誤 (s1, s2, s3, final_ok) を判定。
    （検証器学習データ構築専用・未知テスト500問の推論時には一切使わない！）
    """
    gold = make_cot_text(prob["a"], prob["b"], prob["op"])
    g_m = re.search(r"<思考>([^<]+)</思考>", gold)
    assert g_m is not None
    gold_steps = g_m.group(1).split(";")  # [1位:..., 10位:..., 100位:...]

    final_ok = int(verify_generation(full_text, prob["ans"], require_cot=True))
    m = re.search(r"<思考>([^<]+)", full_text.split(STOP_CHAR)[0])
    if not m:
        return 0, 0, 0, final_ok
    body = m.group(1).split("</思考>")[0]
    parts = body.split(";")

    s1 = int(len(parts) >= 1 and parts[0].strip() == gold_steps[0].strip())
    s2 = int(s1 == 1 and len(parts) >= 2 and parts[1].strip() == gold_steps[1].strip())
    s3 = int(s2 == 1 and len(parts) >= 3 and parts[2].strip() == gold_steps[2].strip() and final_ok == 1)
    return s1, s2, s3, final_ok


def find_step_pos_3d(full_ids: list[int], prompt_len: int, semi_id: int, stop_id: int) -> tuple[int, int, int]:
    last_i = len(full_ids) - 1
    semis = [i for i in range(prompt_len, len(full_ids)) if full_ids[i] == semi_id]
    p1 = semis[0] if len(semis) >= 1 else last_i
    p2 = semis[1] if len(semis) >= 2 else last_i
    stops = [i for i in range(prompt_len, len(full_ids)) if full_ids[i] == stop_id]
    p3 = stops[0] if stops else last_i
    return p1, p2, p3


@torch.no_grad()
def gpt_continue_until_batch(
    model: MiniGPT,
    prefix_ids_list: list[list[int]],
    stop_tid: int,
    device: str,
    max_new: int = 30,
    temperature: float = 0.85,
) -> list[list[int]]:
    """MiniGPT 用：同一長グループ分割による高速バッチ継続生成（';' または '◁' まで）。"""
    model.eval()
    results: list[list[int] | None] = [None] * len(prefix_ids_list)
    by_len: dict[int, list[int]] = defaultdict(list)
    for i, ids in enumerate(prefix_ids_list):
        by_len[len(ids)].append(i)

    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    for plen, idxs in by_len.items():
        for b0 in range(0, len(idxs), 512):
            chunk = idxs[b0 : b0 + 512]
            B = len(chunk)
            x = torch.tensor([prefix_ids_list[i] for i in chunk], dtype=torch.long, device=device)
            finished = torch.zeros(B, dtype=torch.bool, device=device)
            gen = [[] for _ in range(B)]

            for _ in range(max_new):
                if x.size(1) >= model.cfg.block_size:
                    break
                with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                    out = model(x)
                    logits = out[0] if isinstance(out, tuple) else out
                sl = logits[:, -1, :].float()
                if temperature <= 1e-4:
                    nxt = sl.argmax(dim=-1, keepdim=True)
                else:
                    probs = F.softmax(sl / temperature, dim=-1)
                    nxt = torch.multinomial(probs, num_samples=1)
                n_list = nxt.squeeze(-1).tolist()
                for bi in range(B):
                    if not finished[bi]:
                        tid = n_list[bi]
                        gen[bi].append(tid)
                        if tid == stop_tid or tid == STOP_ID:
                            finished[bi] = True
                if finished.all():
                    break
                x = torch.cat([x, nxt], dim=1)

            for bi, orig_i in enumerate(chunk):
                results[orig_i] = (prefix_ids_list[orig_i] + gen[bi])[: model.cfg.block_size]

    return results  # type: ignore


@torch.no_grad()
def run_beam_3digit(
    model: MiniGPT,
    prm: StepVerifierTransformer,
    tok: Tok3Digit,
    probs: list[dict],
    budget_n: int,
    device: str,
    temperature: float = 0.85,
) -> dict:
    """
    重複排除付き Step-Level PRM Beam Search（1位 → 10位 → 100位＆答 の3段枝刈り）。
    同一プレフィックスのコピーばかりでビームが埋まる多様性崩壊を防ぐため、
    ユニーク候補を優先保持した上で PRM スコア上位 B 本を選択する。
    """
    semi_id = tok.stoi[";"]
    B_beam = max(2, budget_n // 2) if budget_n >= 4 else 1
    M_exp = max(1, budget_n // B_beam)
    actual_n = B_beam * M_exp

    n_p = len(probs)
    p_ids = [encode(make_prompt(p["a"], p["b"], p["op"])) for p in probs]

    def select_diverse_topk(cands: list[tuple], k: int):
        # まずユニークなトークン列ごとに最高スコアを保持し、足りなければ残りで補充
        seen_seq = {}
        for c in cands:
            key = tuple(c[0])
            if key not in seen_seq or c[-1] > seen_seq[key][-1]:
                seen_seq[key] = c
        uniq = sorted(seen_seq.values(), key=lambda x: -x[-1])
        if len(uniq) >= k:
            return uniq[:k]
        # ユニーク数が k 未満なら高スコア順に補充
        out = list(uniq)
        cands_s = sorted(cands, key=lambda x: -x[-1])
        for c in cands_s:
            if len(out) >= k:
                break
            out.append(c)
        return out

    # Step 1 (1位まで)
    s1_in = [p_ids[i] for i in range(n_p) for _ in range(actual_n)]
    s1_out = gpt_continue_until_batch(model, s1_in, semi_id, device, max_new=26, temperature=temperature)
    s1_sc = score_prefix_last_batch(prm, s1_out, device)
    surv1 = []
    for i in range(n_p):
        cs = [(s1_out[i * actual_n + k], s1_sc[i * actual_n + k]) for k in range(actual_n)]
        surv1.append(select_diverse_topk(cs, B_beam))

    # Step 2 (10位まで)
    s2_in, s2_prev = [], []
    for i in range(n_p):
        for seq, sc1 in surv1[i]:
            for _ in range(M_exp):
                s2_in.append(seq)
                s2_prev.append(sc1)
    s2_out = gpt_continue_until_batch(model, s2_in, semi_id, device, max_new=28, temperature=temperature)
    s2_sc = score_prefix_last_batch(prm, s2_out, device)
    surv2 = []
    for i in range(n_p):
        cs = []
        for k in range(actual_n):
            idx = i * actual_n + k
            sc1 = s2_prev[idx]
            sc2 = s2_sc[idx]
            cs.append((s2_out[idx], sc1, sc2, sc1 * sc2))
        surv2.append(select_diverse_topk(cs, B_beam))

    # Step 3 (100位＆答◁ まで)
    s3_in, s3_prev = [], []
    for i in range(n_p):
        for seq, sc1, sc2, _ in surv2[i]:
            for _ in range(M_exp):
                s3_in.append(seq)
                s3_prev.append((sc1, sc2))
    s3_out = gpt_continue_until_batch(model, s3_in, STOP_ID, device, max_new=30, temperature=temperature)
    s3_sc = score_prefix_last_batch(prm, s3_out, device)

    hits_top1 = hits_wmaj = 0
    dh, dt = defaultdict(int), defaultdict(int)
    per_ok, per_best = [], []
    for i, p in enumerate(probs):
        dt[p["difficulty"]] += 1
        best_sc = -1.0
        best_txt = ""
        ans_w = defaultdict(float)
        for k in range(actual_n):
            idx = i * actual_n + k
            sc1, sc2 = s3_prev[idx]
            sc3 = s3_sc[idx]
            tot = sc1 * sc2 * sc3
            txt = decode(s3_out[idx])
            if tot > best_sc:
                best_sc = tot
                best_txt = txt
            a_val = extract_3digit_answer(txt)
            if a_val is not None:
                ans_w[a_val] += tot
        ok1 = verify_generation(best_txt, p["ans"], require_cot=True)
        w_ans = max(ans_w.items(), key=lambda kv: kv[1])[0] if ans_w else None
        okw = w_ans == p["ans"]
        hits_top1 += int(ok1)
        hits_wmaj += int(okw)
        dh[p["difficulty"]] += int(okw)
        per_ok.append(okw)
        per_best.append({"txt": best_txt, "score": round(best_sc, 4), "ok": okw})

    return {
        "n": actual_n,
        "beam_width": B_beam,
        "top1_acc": round(100.0 * hits_top1 / n_p, 2),
        "acc": round(100.0 * hits_wmaj / n_p, 2),
        "by_difficulty": {
            "easy_0carry": round(100.0 * dh[0] / max(1, dt[0]), 2),
            "mid_1carry": round(100.0 * dh[1] / max(1, dt[1]), 2),
            "hard_2carry": round(100.0 * dh[2] / max(1, dt[2]), 2),
        },
        "per_ok": per_ok,
        "per_best": per_best,
    }


def main():
    base_dir = Path(__file__).parent
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    random.seed(42)

    print("=" * 98)
    print("🚀 実験N（Regime 2）：原子ステップ分解CoT × 推論時スケーリング則＆Compute-Optimal 逆転実証")
    print("   対象: 実験C/D 809K Mini-GPT（STaR 86.0% vs Dr.GRPO 91.6%）× 完全未知 3桁加減算 500問")
    print("=" * 98, flush=True)

    tok = Tok3Digit()
    semi_id = tok.stoi[";"]
    seed_probs, star_probs, test_probs = sample_disjoint_problems(220, 2500, 500, seed=42)
    fresh_pool = sample_fresh_rl_pool(seed_probs + star_probs + test_probs, n_fresh=2600, seed=777)

    cfg = GPTConfig(vocab_size=len(ALL_CHARS), block_size=96, n_embd=128, n_head=4, n_layer=4, dropout=0.0)

    def load_gpt(path: Path) -> MiniGPT:
        m = MiniGPT(cfg).to(device)
        sd = torch.load(path, map_location="cpu", weights_only=True)
        m.load_state_dict({k: v.float() for k, v in sd.items()})
        return m.eval()

    m_star = load_gpt(base_dir / "reasoning_rsi_model.pt")
    m_grpo = load_gpt(base_dir / "grpo_star_model.pt")

    # Phase 0: Greedy ベースライン
    def eval_greedy_3d(m: MiniGPT, lbl: str):
        prompts = [make_prompt(p["a"], p["b"], p["op"]) for p in test_probs]
        outs = batch_generate_answers(m, prompts, max_new_tokens=72, temperature=0.0, device=device, batch_size=256)
        hits = 0
        dh, dt = defaultdict(int), defaultdict(int)
        per_ok, per_txt = [], []
        for p, txt in zip(test_probs, outs):
            ok = verify_generation(txt, p["ans"], require_cot=True)
            hits += int(ok)
            dt[p["difficulty"]] += 1
            dh[p["difficulty"]] += int(ok)
            per_ok.append(ok)
            per_txt.append(txt)
        acc = round(100.0 * hits / len(test_probs), 2)
        by_d = {
            "easy_0carry": round(100.0 * dh[0] / max(1, dt[0]), 2),
            "mid_1carry": round(100.0 * dh[1] / max(1, dt[1]), 2),
            "hard_2carry": round(100.0 * dh[2] / max(1, dt[2]), 2),
        }
        print(f"   📌 [Greedy N=1 | {lbl:<14}] 500問: {acc:6.2f}% (0繰:{by_d['easy_0carry']:5.1f}% | 1繰:{by_d['mid_1carry']:5.1f}% | 2繰難:{by_d['hard_2carry']:5.1f}%)", flush=True)
        return {"acc": acc, "by_difficulty": by_d, "per_ok": per_ok, "per_txt": per_txt}

    g_star = eval_greedy_3d(m_star, "STaR Gen 6")
    g_grpo = eval_greedy_3d(m_grpo, "Dr.GRPO+DAPO")

    # Phase 1: 検証器学習用ロールアウト（2,600問 × STaR 4本 + GRPO 4本 = 20,800本, T=0.95 で多様な誤答を収集）
    t0 = time.perf_counter()
    print("\n📡 [Phase 1] 原子3ステップ (1位/10位/100位) 検証用ロールアウト 20,800本を収集中...", flush=True)
    p_rep = [make_prompt(p["a"], p["b"], p["op"]) for p in fresh_pool for _ in range(4)]
    o_star = batch_generate_answers(m_star, p_rep, max_new_tokens=72, temperature=0.95, device=device, batch_size=512)
    o_grpo = batch_generate_answers(m_grpo, p_rep, max_new_tokens=72, temperature=0.95, device=device, batch_size=512)

    train_samples = []
    st_cnt = Counter()
    for i, p in enumerate(fresh_pool):
        plen = len(encode(make_prompt(p["a"], p["b"], p["op"])))
        for txt in o_star[i * 4 : (i + 1) * 4] + o_grpo[i * 4 : (i + 1) * 4]:
            ids = encode(txt)[:96]
            s1, s2, s3, fok = label_3digit_steps(p, txt)
            p1, p2, p3 = find_step_pos_3d(ids, plen, semi_id, STOP_ID)
            train_samples.append({"ids": ids, "p1": p1, "p2": p2, "p3": p3, "s1": s1, "s2": s2, "s3": s3, "final_ok": fok})
            st_cnt["n"] += 1
            st_cnt["s1"] += s1
            st_cnt["s2"] += s2
            st_cnt["s3"] += s3
            st_cnt["fok"] += fok

    print(
        f"   ✅ 収集完了 ({time.perf_counter()-t0:.1f}s) | 総数: {st_cnt['n']:,}本 | "
        f"Step1正:{100*st_cnt['s1']/st_cnt['n']:.1f}% | Step2正:{100*st_cnt['s2']/st_cnt['n']:.1f}% | 最終正:{100*st_cnt['fok']/st_cnt['n']:.1f}%",
        flush=True,
    )

    # Phase 2: ISO-Param ORM vs PRM 学習（各 ~594K パラメータ）
    print("\n🧠 [Phase 2] ISO-Param ORM vs PRM 学習中...", flush=True)
    orm, t_orm = train_verifier(train_samples, mode="orm", tok=tok, device=device, steps=1800, batch_size=96, lr=2.0e-3)
    prm, t_prm = train_verifier(train_samples, mode="prm", tok=tok, device=device, steps=1800, batch_size=96, lr=2.0e-3)
    print(f"   ✅ 学習完了 | 検証器: {prm.count_parameters():,} params | ORM {t_orm}s | PRM {t_prm}s", flush=True)

    # Phase 3: 未知500問 × N=32 ロールアウト（T=0.85）評価
    budgets = [1, 2, 4, 8, 16, 32]
    N_MAX = 32
    print(f"\n🎲 [Phase 3] 未知500問 × N={N_MAX} (T=0.85) スケーリング計測中...", flush=True)

    def eval_policy_3d(model: MiniGPT, lbl: str):
        ts = time.perf_counter()
        rep_p = [make_prompt(p["a"], p["b"], p["op"]) for p in test_probs for _ in range(N_MAX)]
        outs = batch_generate_answers(model, rep_p, max_new_tokens=72, temperature=0.85, device=device, batch_size=512)
        traces, metas = [], []
        for i, p in enumerate(test_probs):
            plen = len(encode(make_prompt(p["a"], p["b"], p["op"])))
            for k in range(N_MAX):
                txt = outs[i * N_MAX + k]
                ids = encode(txt)[:96]
                p1, p2, p3 = find_step_pos_3d(ids, plen, semi_id, STOP_ID)
                s1, s2, s3, fok = label_3digit_steps(p, txt)
                traces.append((ids, p1, p2, p3))
                metas.append((i, txt, extract_3digit_answer(txt), bool(fok), s1, s2, s3))

        o_sc = score_traces_batch(orm, traces, device)
        p_sc = score_traces_batch(prm, traces, device)

        per_item = [[] for _ in range(len(test_probs))]
        yf, y1, y2, y3 = [], [], [], []
        so, sp, sp1, sp2, sp3 = [], [], [], [], []
        for (i, txt, ans, ok, s1, s2, s3), osc, psc in zip(metas, o_sc, p_sc):
            prod = psc[0] * psc[1] * psc[2]
            per_item[i].append({"txt": txt, "ans": ans, "ok": ok, "orm_p": osc[2], "prm_prod": prod, "p1": psc[0], "p2": psc[1], "p3": psc[2]})
            yf.append(int(ok)); y1.append(s1); y2.append(s2); y3.append(s3)
            so.append(osc[2]); sp.append(prod); sp1.append(psc[0]); sp2.append(psc[1]); sp3.append(psc[2])

        auroc = {
            "orm_final_auroc": compute_auroc(yf, so),
            "prm_final_auroc": compute_auroc(yf, sp),
            "prm_step1_auroc": compute_auroc(y1, sp1),
            "prm_step2_auroc": compute_auroc(y2, sp2),
            "prm_step3_auroc": compute_auroc(y3, sp3),
            "elapsed_sec": round(time.perf_counter() - ts, 1),
        }

        curves = {m: [] for m in ("maj", "orm_bon", "prm_bon", "prm_wmaj", "pass_at_n")}
        diff_n16 = {m: defaultdict(int) for m in ("maj", "orm_bon", "prm_bon", "prm_wmaj")}
        dt = Counter(p["difficulty"] for p in test_probs)
        for N in budgets:
            hm = ho = hp = hpw = hpa = 0
            for i, p in enumerate(test_probs):
                sub = per_item[i][:N]
                exp = p["ans"]
                hpa += int(any(r["ok"] for r in sub))
                cnt = Counter(r["ans"] for r in sub if r["ans"] is not None)
                m_ans = cnt.most_common(1)[0][0] if cnt else None
                ok_m = m_ans == exp
                ok_o = max(sub, key=lambda r: r["orm_p"])["ok"]
                ok_p = max(sub, key=lambda r: r["prm_prod"])["ok"]
                wm = defaultdict(float)
                for r in sub:
                    if r["ans"] is not None:
                        wm[r["ans"]] += r["prm_prod"]
                pw_ans = max(wm.items(), key=lambda kv: kv[1])[0] if wm else None
                ok_pw = pw_ans == exp
                hm += int(ok_m); ho += int(ok_o); hp += int(ok_p); hpw += int(ok_pw)
                if N == 16:
                    d = p["difficulty"]
                    diff_n16["maj"][d] += int(ok_m)
                    diff_n16["orm_bon"][d] += int(ok_o)
                    diff_n16["prm_bon"][d] += int(ok_p)
                    diff_n16["prm_wmaj"][d] += int(ok_pw)
            curves["maj"].append({"n": N, "acc": round(100.0 * hm / len(test_probs), 2)})
            curves["orm_bon"].append({"n": N, "acc": round(100.0 * ho / len(test_probs), 2)})
            curves["prm_bon"].append({"n": N, "acc": round(100.0 * hp / len(test_probs), 2)})
            curves["prm_wmaj"].append({"n": N, "acc": round(100.0 * hpw / len(test_probs), 2)})
            curves["pass_at_n"].append({"n": N, "acc": round(100.0 * hpa / len(test_probs), 2)})

        diff_out = {
            m: {
                "easy_0carry": round(100.0 * diff_n16[m][0] / max(1, dt[0]), 2),
                "mid_1carry": round(100.0 * diff_n16[m][1] / max(1, dt[1]), 2),
                "hard_2carry": round(100.0 * diff_n16[m][2] / max(1, dt[2]), 2),
            }
            for m in ("maj", "orm_bon", "prm_bon", "prm_wmaj")
        }
        print(
            f"   ✅ [{lbl:<12}] ({auroc['elapsed_sec']}s) | AUROC: ORM {auroc['orm_final_auroc']}% vs PRM {auroc['prm_final_auroc']}% "
            f"(Step1:{auroc['prm_step1_auroc']}% / Step2:{auroc['prm_step2_auroc']}% / Step3:{auroc['prm_step3_auroc']}%)",
            flush=True,
        )
        return auroc, curves, diff_out

    star_auroc, star_curves, star_diff16 = eval_policy_3d(m_star, "STaR Gen 6")
    grpo_auroc, grpo_curves, grpo_diff16 = eval_policy_3d(m_grpo, "Dr.GRPO+DAPO")

    # Phase 4: Step-Level PRM Beam Search (N = 4, 8, 16, 32)
    print("\n🔦 [Phase 4] 重複排除付き Step-Level PRM Beam Search 実行中...", flush=True)
    star_beam, grpo_beam = [], []
    rescue_3d = []
    for Nb in [4, 8, 16, 32]:
        tb = time.perf_counter()
        bs = run_beam_3digit(m_star, prm, tok, test_probs, Nb, device, temperature=0.85)
        bg = run_beam_3digit(m_grpo, prm, tok, test_probs, Nb, device, temperature=0.85)
        star_beam.append({k: bs[k] for k in ("n", "beam_width", "top1_acc", "acc", "by_difficulty")})
        grpo_beam.append({k: bg[k] for k in ("n", "beam_width", "top1_acc", "acc", "by_difficulty")})
        print(
            f"   🔦 N={Nb:2d} (B={bg['beam_width']:2d}, {time.perf_counter()-tb:4.1f}s) | "
            f"STaR PRM-Beam: {bs['acc']:6.2f}% (難2繰:{bs['by_difficulty']['hard_2carry']:5.1f}%) | "
            f"Dr.GRPO PRM-Beam: {bg['acc']:6.2f}% (難2繰:{bg['by_difficulty']['hard_2carry']:5.1f}%)",
            flush=True,
        )
        if Nb == 16:
            for i, p in enumerate(test_probs):
                if p["difficulty"] == 2 and (not g_star["per_ok"][i]) and bs["per_ok"][i] and len(rescue_3d) < 4:
                    rescue_3d.append({
                        "prompt": make_prompt(p["a"], p["b"], p["op"]),
                        "answer": p["ans"],
                        "star_greedy": g_star["per_txt"][i],
                        "star_prm_beam": bs["per_best"][i]["txt"],
                        "prm_score": bs["per_best"][i]["score"],
                    })

    # サマリー表
    print("\n" + "=" * 98)
    print("🏆 Regime 2（原子3ステップ CoT：完全未知 3桁加減算 500問）スケーリング比較")
    print("=" * 98)
    sb_map = {r["n"]: r["acc"] for r in star_beam}
    gb_map = {r["n"]: r["acc"] for r in grpo_beam}
    print("▼ 弱方策 STaR Gen 6 (Greedy 86.00%) ← 強方策 Dr.GRPO Greedy (91.60%) を何倍の計算量で逆転するか？")
    print(f"{'予算 N':>6} | {'Maj@N':>8} | {'ORM-BoN':>8} | {'PRM-BoN':>8} | {'PRM重み付':>9} | {'PRM-Beam':>9} | {'Pass@N':>8} | 判定")
    print("-" * 98)
    for idx_b, N in enumerate(budgets):
        b_s = f"{sb_map[N]:8.2f}%" if N in sb_map else f"{'—':>9}"
        best_n = max(star_curves["prm_bon"][idx_b]["acc"], star_curves["prm_wmaj"][idx_b]["acc"], sb_map.get(N, 0.0))
        tag = "🔥 Dr.GRPO Greedy (91.6%) を逆転!" if best_n > g_grpo["acc"] else ""
        print(
            f"{N:6d} | {star_curves['maj'][idx_b]['acc']:7.2f}% | {star_curves['orm_bon'][idx_b]['acc']:7.2f}% | "
            f"{star_curves['prm_bon'][idx_b]['acc']:7.2f}% | {star_curves['prm_wmaj'][idx_b]['acc']:8.2f}% | "
            f"{b_s} | {star_curves['pass_at_n'][idx_b]['acc']:7.2f}% | {tag}"
        )

    print("\n▼ 強方策 Dr.GRPO + DAPO (Greedy 91.60%) のさらなる伸び")
    for idx_b, N in enumerate(budgets):
        b_g = f"{gb_map[N]:8.2f}%" if N in gb_map else f"{'—':>9}"
        print(
            f"{N:6d} | {grpo_curves['maj'][idx_b]['acc']:7.2f}% | {grpo_curves['orm_bon'][idx_b]['acc']:7.2f}% | "
            f"{grpo_curves['prm_bon'][idx_b]['acc']:7.2f}% | {grpo_curves['prm_wmaj'][idx_b]['acc']:8.2f}% | "
            f"{b_g} | {grpo_curves['pass_at_n'][idx_b]['acc']:7.2f}%"
        )

    # 既存 test_time_scaling_results.json に Regime 1 + Regime 2 を統合保存
    torch.save({k: v.half().cpu() for k, v in prm.state_dict().items()}, base_dir / "prm_verifier_3digit.pt")
    r_path = base_dir / "test_time_scaling_results.json"
    reg1 = json.loads(r_path.read_text(encoding="utf-8"))
    if "regime1_coarse_mult" in reg1:
        reg1 = reg1["regime1_coarse_mult"]

    combined = {
        "regime1_coarse_mult": reg1,
        "regime2_atomic_3digit": {
            "policy_params": sum(p.numel() for p in m_grpo.parameters()),
            "verifier_params": prm.count_parameters(),
            "test_problems": len(test_probs),
            "verifier_train_rollouts": st_cnt["n"],
            "greedy": {
                "star": {"acc": g_star["acc"], "by_difficulty": g_star["by_difficulty"]},
                "grpo": {"acc": g_grpo["acc"], "by_difficulty": g_grpo["by_difficulty"]},
            },
            "verifier_auroc": {"star_rollouts": star_auroc, "grpo_rollouts": grpo_auroc},
            "star_scaling": {"curves": star_curves, "diff_n16": star_diff16, "prm_beam": star_beam},
            "grpo_scaling": {"curves": grpo_curves, "diff_n16": grpo_diff16, "prm_beam": grpo_beam},
            "rescue_examples": rescue_3d,
        },
    }
    r_path.write_text(json.dumps(combined, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n💾 統合結果保存完了: test_time_scaling_results.json + prm_verifier_3digit.pt")
    print("=" * 98, flush=True)


if __name__ == "__main__":
    main()

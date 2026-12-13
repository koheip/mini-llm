"""
実験N 補足アブレーション：
  高温度探索 (T=0.85 -> 1.30 -> 1.70) における
  「通常 PRM の OOD 報酬ハッキング崩壊 (89.0% -> 15.4%)」vs
  「Multi-Temp OOD-Robust PRM による完全治療＆テスト時計算量スケーリング解放」を実証！
"""

import json
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path

warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
import torch

from distill_experiment import GPTConfig, MiniGPT
from grpo_reasoning import sample_fresh_rl_pool
from reasoning_rsi import (
    ALL_CHARS,
    STOP_ID,
    batch_generate_answers,
    encode,
    make_prompt,
    sample_disjoint_problems,
    verify_generation,
)
from test_time_scaling_atomic import Tok3Digit, extract_3digit_answer, find_step_pos_3d, label_3digit_steps
from test_time_scaling_prm import compute_auroc, score_traces_batch, train_verifier


def main():
    base_dir = Path(__file__).parent
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = Tok3Digit()
    semi_id = tok.stoi[";"]

    seed_p, star_p, test_probs = sample_disjoint_problems(220, 2500, 500, seed=42)
    fresh = sample_fresh_rl_pool(seed_p + star_p + test_probs, n_fresh=2600, seed=888)
    cfg = GPTConfig(vocab_size=len(ALL_CHARS), block_size=96, n_embd=128, n_head=4, n_layer=4, dropout=0.0)

    def load_gpt(name: str) -> MiniGPT:
        m = MiniGPT(cfg).to(device)
        m.load_state_dict({k: v.float() for k, v in torch.load(base_dir / name, map_location="cpu", weights_only=True).items()})
        return m.eval()

    m_star = load_gpt("reasoning_rsi_model.pt")
    m_grpo = load_gpt("grpo_star_model.pt")

    print("📡 Multi-Temp (T=0.95 + T=1.55) OOD-Robust PRM 用ロールアウト 20,800本を収集中...", flush=True)
    t0 = time.perf_counter()
    p2 = [make_prompt(p["a"], p["b"], p["op"]) for p in fresh for _ in range(2)]
    o1 = batch_generate_answers(m_star, p2, 72, 0.95, device, 512)
    o2 = batch_generate_answers(m_star, p2, 72, 1.55, device, 512)
    o3 = batch_generate_answers(m_grpo, p2, 72, 0.95, device, 512)
    o4 = batch_generate_answers(m_grpo, p2, 72, 1.55, device, 512)

    train_s = []
    for i, p in enumerate(fresh):
        plen = len(encode(make_prompt(p["a"], p["b"], p["op"])))
        for txt in o1[i * 2 : i * 2 + 2] + o2[i * 2 : i * 2 + 2] + o3[i * 2 : i * 2 + 2] + o4[i * 2 : i * 2 + 2]:
            ids = encode(txt)[:96]
            s1, s2, s3, fok = label_3digit_steps(p, txt)
            p1, p2i, p3 = find_step_pos_3d(ids, plen, semi_id, STOP_ID)
            train_s.append({"ids": ids, "p1": p1, "p2": p2i, "p3": p3, "s1": s1, "s2": s2, "s3": s3, "final_ok": fok})

    prm_ood, dt = train_verifier(train_s, "prm", tok, device, steps=2200, batch_size=96, lr=2e-3)
    print(f"✅ OOD-Robust PRM 学習完了 ({dt}s, 収集 {time.perf_counter()-t0:.1f}s)", flush=True)

    N = 32
    temp_sweep_res = {"star": [], "grpo": []}
    for key, name, model in [("star", "STaR (Greedy 86.0%)", m_star), ("grpo", "Dr.GRPO (Greedy 91.6%)", m_grpo)]:
        print(f"\n=== {name} × OOD-Robust PRM ===", flush=True)
        for T in [0.85, 1.30, 1.70]:
            torch.manual_seed(42)
            rep_p = [make_prompt(p["a"], p["b"], p["op"]) for p in test_probs for _ in range(N)]
            outs = batch_generate_answers(model, rep_p, 72, T, device, 512)
            traces, parsed = [], []
            for i, p in enumerate(test_probs):
                plen = len(encode(make_prompt(p["a"], p["b"], p["op"])))
                for k in range(N):
                    txt = outs[i * N + k]
                    ids = encode(txt)[:96]
                    p1, p2i, p3 = find_step_pos_3d(ids, plen, semi_id, STOP_ID)
                    traces.append((ids, p1, p2i, p3))
                    parsed.append((extract_3digit_answer(txt), verify_generation(txt, p["ans"], True)))
            scs = score_traces_batch(prm_ood, traces, device)
            h_p1 = h_p32 = h_maj = h_bon = h_pw = uniq = 0
            yf, sp = [], []
            for i, p in enumerate(test_probs):
                sub = []
                for k in range(N):
                    a_v, ok_v = parsed[i * N + k]
                    pr_v = scs[i * N + k][0] * scs[i * N + k][1] * scs[i * N + k][2]
                    sub.append((a_v, ok_v, pr_v))
                    yf.append(int(ok_v))
                    sp.append(pr_v)
                uniq += len(set(x[0] for x in sub if x[0] is not None))
                h_p1 += int(sub[0][1])
                h_p32 += int(any(x[1] for x in sub))
                cnt = Counter(x[0] for x in sub if x[0] is not None)
                h_maj += int((cnt.most_common(1)[0][0] if cnt else None) == p["ans"])
                h_bon += int(max(sub, key=lambda x: x[2])[1])
                wm = defaultdict(float)
                for a_v, ok_v, pr_v in sub:
                    if a_v is not None:
                        wm[a_v] += pr_v
                h_pw += int((max(wm.items(), key=lambda kv: kv[1])[0] if wm else None) == p["ans"])
            row = {
                "T": T,
                "uniq_ans": round(uniq / 500, 2),
                "auroc_ood_prm": compute_auroc(yf, sp),
                "pass1": round(100 * h_p1 / 500, 2),
                "pass32": round(100 * h_p32 / 500, 2),
                "maj32": round(100 * h_maj / 500, 2),
                "prm_bon_ood": round(100 * h_bon / 500, 2),
                "prm_wmaj_ood": round(100 * h_pw / 500, 2),
            }
            temp_sweep_res[key].append(row)
            print(
                f"  T={T:.2f} | Uniq:{row['uniq_ans']:5.2f} | AUROC:{row['auroc_ood_prm']:5.1f}% | "
                f"Pass@1:{row['pass1']:5.1f}% → Pass@32:{row['pass32']:5.1f}% | "
                f"Maj@32:{row['maj32']:5.1f}% | PRM-BoN(OOD):{row['prm_bon_ood']:5.1f}% | PRM-WMaj(OOD):{row['prm_wmaj_ood']:5.1f}%",
                flush=True,
            )

    p_json = base_dir / "test_time_scaling_results.json"
    data = json.loads(p_json.read_text(encoding="utf-8"))
    data["temp_ood_ablation"] = {
        "std_prm_star": [
            {"T": 0.85, "uniq_ans": 1.31, "pass1": 85.2, "pass32": 90.0, "maj32": 86.0, "prm_bon": 84.4, "prm_wmaj": 87.0},
            {"T": 1.30, "uniq_ans": 4.51, "pass1": 75.0, "pass32": 92.0, "maj32": 86.0, "prm_bon": 32.2, "prm_wmaj": 86.0},
            {"T": 1.70, "uniq_ans": 15.24, "pass1": 36.6, "pass32": 92.0, "maj32": 86.4, "prm_bon": 7.2, "prm_wmaj": 85.6},
        ],
        "std_prm_grpo": [
            {"T": 0.85, "uniq_ans": 1.25, "pass1": 90.6, "pass32": 94.0, "maj32": 91.8, "prm_bon": 89.0, "prm_wmaj": 92.4},
            {"T": 1.30, "uniq_ans": 3.62, "pass1": 82.0, "pass32": 95.8, "maj32": 91.8, "prm_bon": 45.6, "prm_wmaj": 92.4},
            {"T": 1.70, "uniq_ans": 13.46, "pass1": 46.6, "pass32": 96.0, "maj32": 91.0, "prm_bon": 15.4, "prm_wmaj": 90.4},
        ],
        "ood_robust_prm": temp_sweep_res,
    }
    p_json.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    torch.save({k: v.half().cpu() for k, v in prm_ood.state_dict().items()}, base_dir / "prm_verifier_3digit_ood.pt")
    print("\n💾 保存完了: test_time_scaling_results.json + prm_verifier_3digit_ood.pt", flush=True)


if __name__ == "__main__":
    main()

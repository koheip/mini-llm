"""
実験N：推論時スケーリング則「Process Reward Model (PRM) ＆ ステップ単位 Beam Search」
  ― OpenAI o1 / Lightman et al. (2023) "Let's Verify Step by Step" / Snell et al. (2024) の自作日本語1.59M実証 ―

対象モデル（実験J 学習済み 1.59M Mini-Llama3・完全未知の2桁×2桁掛け算 400問）:
  - 強方策 (RL後): reasoning_hard_grpo.pt  (Dr.GRPO + DAPO, Greedy N=1 = 60.25%)
  - 弱方策 (RL前): reasoning_hard_star.pt  (STaR Gen 5,     Greedy N=1 = 51.25%)

検証する4つの柱:
  1. 同一サイズ (~600K) 検証器対決：Outcome Reward Model (ORM) vs Process Reward Model (PRM)
     → 2桁×2桁掛け算の3ステップ (<思考>Step1;Step2;和:Step3</思考>答:...) について
       ORM（最終正誤のみ学習）vs PRM（3ステップ全ての途中検証を学習）の AUROC・早期誤り検知力を比較。
  2. 推論時計算量スケーリング曲線 (N = 1, 2, 4, 8, 16, 32)：
     Greedy vs Majority Voting (Maj@N) vs ORM-BoN vs PRM-BoN vs PRM重み付き多数決 vs Step-Level PRM Beam Search vs Oracle Pass@N
  3. Compute-Optimal 逆転実証（Snell et al. 2024）：
     RL前の弱い方策 STaR (Greedy 51.25%) に推論時計算量 (PRM-Beam / PRM重み付き) を与えると、
     何倍の思考コストで RL後の強い方策 Dr.GRPO Greedy (60.25%) を逆転・凌駕するか実測！
  4. 難易度別最適配分（Easy 3桁 / Mid 4桁 / Hard >=50×50）：
     最難関4桁掛け算ほど Step-Level PRM Beam Search の途中枝刈り効果が最大化することを実証。
"""

import json
import math
import random
import re
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path

warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from llama3_bpe_experiment import Llama3Config, MiniLlama3
from reasoning_hard_grpo import (
    STOP_CHAR,
    CharTok,
    build_python_code_pool,
    generate_batch_kv,
    make_mult_item,
    verify_mult_output,
)


# ============================================================
# 1. 厳密3ステップ検証ラベル生成（検証器の学習データ構築専用・テスト時は未使用！）
# ============================================================
def extract_mult_answer(gen: str) -> int | None:
    s = gen.split(STOP_CHAR)[0]
    if "答:" not in s:
        return None
    ans_str = s.split("答:")[-1].strip()
    if ans_str.isdigit():
        return int(ans_str)
    return None


def parse_prompt_ab(prompt: str) -> tuple[int, int]:
    m = re.search(r"計算:(\d+)\*(\d+)=", prompt)
    assert m is not None, f"Invalid prompt: {prompt}"
    return int(m.group(1)), int(m.group(2))


def label_mult_steps(prompt: str, gen: str) -> tuple[int, int, int, int]:
    """
    2桁×2桁掛け算の生成 CoT から 3ステップの累積正誤 (s1, s2, s3, final_ok) を厳密判定。
    形式: <思考>b0*a0=u0,b0*a1+c0=u1->p1;b1*a0=v0,b1*a1+c1=v1->p2;和:p1+p2=ans</思考>答:ans◁
    """
    a, b = parse_prompt_ab(prompt)
    b1, b0 = divmod(b, 10)
    exp_p1 = a * b0
    exp_p2 = a * b1 * 10
    exp_ans = a * b

    clean = gen.split(STOP_CHAR)[0]
    final_ans = extract_mult_answer(gen)
    final_ok = int(final_ans == exp_ans)

    # <思考> 部分を分解
    body = clean
    if "<思考>" in body:
        body = body.split("<思考>", 1)[1]
    if "</思考>" in body:
        body = body.split("</思考>", 1)[0]
    parts = body.split(";")

    s1_ok = 0
    if len(parts) >= 1 and "->" in parts[0]:
        p1_str = parts[0].split("->")[-1].strip()
        if p1_str.isdigit() and int(p1_str) == exp_p1:
            s1_ok = 1

    s2_ok = 0
    if s1_ok == 1 and len(parts) >= 2 and "->" in parts[1]:
        p2_str = parts[1].split("->")[-1].strip()
        if p2_str.isdigit() and int(p2_str) == exp_p2:
            s2_ok = 1

    s3_ok = 1 if (s1_ok == 1 and s2_ok == 1 and final_ok == 1) else 0
    return s1_ok, s2_ok, s3_ok, final_ok


def find_step_positions(full_ids: list[int], prompt_len: int, semi_id: int, stop_id: int) -> tuple[int, int, int]:
    """
    full_ids 内で Step 1 (最初の ';'), Step 2 (2番目の ';'), Step 3 (末尾 / '◁') の位置を特定。
    見つからない場合はシーケンス末尾インデックスを返す。
    """
    last_idx = len(full_ids) - 1
    semis = [i for i in range(prompt_len, len(full_ids)) if full_ids[i] == semi_id]
    pos1 = semis[0] if len(semis) >= 1 else last_idx
    pos2 = semis[1] if len(semis) >= 2 else last_idx
    stops = [i for i in range(prompt_len, len(full_ids)) if full_ids[i] == stop_id]
    pos3 = stops[0] if stops else last_idx
    return pos1, pos2, pos3


# ============================================================
# 2. ISO-Param ニューラル検証器（ORM vs PRM：各 ~600K パラメータ）
# ============================================================
class StepVerifierTransformer(nn.Module):
    """
    Causal MiniLlama3 エンコーダ（~600K）を用いた軽量検証器。
    Causal 構造のため、Step 1 の ';' 時点での隠れ状態は「Step 1 までの情報のみ」を参照し、
    推論時の Step-Level Beam Search で途中プレフィックスを厳密にリアルタイム採点できる！
    """

    def __init__(self, vocab_size: int, block_size: int = 128, n_embd: int = 128, n_head: int = 4, n_kv_head: int = 2, n_layer: int = 3, ffn_dim: int = 384):
        super().__init__()
        self.cfg = Llama3Config(
            vocab_size=vocab_size,
            block_size=block_size,
            n_embd=n_embd,
            n_head=n_head,
            n_kv_head=n_kv_head,
            n_layer=n_layer,
            ffn_dim=ffn_dim,
            dropout=0.05,
        )
        self.backbone = MiniLlama3(self.cfg)
        self.head = nn.Linear(n_embd, 1)

    def encode_hidden(self, idx: torch.Tensor) -> torch.Tensor:
        m = self.backbone
        _, T = idx.shape
        x = m.token_embedding(idx)
        cos = m.rope_cos[:T]
        sin = m.rope_sin[:T]
        for blk in m.blocks:
            x, _ = blk(x, cos, sin, kv_cache=None)
        return m.norm_f(x)  # (B, T, C)

    def forward_logits(self, idx: torch.Tensor) -> torch.Tensor:
        h = self.encode_hidden(idx)
        return self.head(h).squeeze(-1)  # (B, T)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def compute_auroc(labels: list[int], scores: list[float]) -> float:
    """外部ライブラリ不要の厳密 AUROC（Mann-Whitney U 統計量ベース）。"""
    pairs = sorted(zip(scores, labels), key=lambda x: x[0])
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            if pairs[k][1] == 1:
                rank_sum += avg_rank
        i = j
    return round(100.0 * (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg), 2)


def train_verifier(
    train_samples: list[dict],
    mode: str,  # "orm" or "prm"
    tok: CharTok,
    device: str,
    steps: int = 1600,
    batch_size: int = 96,
    lr: float = 2.0e-3,
) -> tuple[StepVerifierTransformer, float]:
    torch.manual_seed(42 if mode == "prm" else 43)
    rng = random.Random(100 if mode == "prm" else 101)
    model = StepVerifierTransformer(vocab_size=tok.vocab_size, block_size=128).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    t0 = time.perf_counter()

    for _ in range(1, steps + 1):
        model.train()
        batch = [train_samples[rng.randrange(len(train_samples))] for _ in range(batch_size)]
        max_len = max(len(x["ids"]) for x in batch)
        xb = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
        for bi, item in enumerate(batch):
            L = len(item["ids"])
            xb[bi, :L] = torch.tensor(item["ids"], dtype=torch.long)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
            all_logits = model.forward_logits(xb)  # (B, T)

        logits_f = all_logits.float()
        if mode == "orm":
            pos3 = torch.tensor([x["p3"] for x in batch], dtype=torch.long, device=device)
            y3 = torch.tensor([x["final_ok"] for x in batch], dtype=torch.float32, device=device)
            pred = logits_f[torch.arange(batch_size, device=device), pos3]
            loss = F.binary_cross_entropy_with_logits(pred, y3)
        else:
            # PRM: 3ステップすべての位置 (p1, p2, p3) に緻密な途中監督を課す！
            ar = torch.arange(batch_size, device=device)
            p1 = torch.tensor([x["p1"] for x in batch], dtype=torch.long, device=device)
            p2 = torch.tensor([x["p2"] for x in batch], dtype=torch.long, device=device)
            p3 = torch.tensor([x["p3"] for x in batch], dtype=torch.long, device=device)
            y1 = torch.tensor([x["s1"] for x in batch], dtype=torch.float32, device=device)
            y2 = torch.tensor([x["s2"] for x in batch], dtype=torch.float32, device=device)
            y3 = torch.tensor([x["s3"] for x in batch], dtype=torch.float32, device=device)
            l1 = F.binary_cross_entropy_with_logits(logits_f[ar, p1], y1)
            l2 = F.binary_cross_entropy_with_logits(logits_f[ar, p2], y2)
            l3 = F.binary_cross_entropy_with_logits(logits_f[ar, p3], y3)
            loss = (l1 + l2 + l3) / 3.0

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    return model.eval(), round(time.perf_counter() - t0, 1)


@torch.no_grad()
def score_traces_batch(
    verifier: StepVerifierTransformer,
    traces: list[tuple[list[int], int, int, int]],  # (full_ids, p1, p2, p3)
    device: str,
    batch_size: int = 256,
) -> list[tuple[float, float, float]]:
    """全トレースの (P(s1), P(s2), P(s3)) を高速一括推論。"""
    verifier.eval()
    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    out = []
    for s in range(0, len(traces), batch_size):
        chunk = traces[s : s + batch_size]
        B = len(chunk)
        max_len = max(len(c[0]) for c in chunk)
        xb = torch.zeros((B, max_len), dtype=torch.long, device=device)
        p1 = torch.zeros(B, dtype=torch.long, device=device)
        p2 = torch.zeros(B, dtype=torch.long, device=device)
        p3 = torch.zeros(B, dtype=torch.long, device=device)
        for bi, (ids, i1, i2, i3) in enumerate(chunk):
            xb[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            p1[bi] = i1
            p2[bi] = i2
            p3[bi] = i3
        with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
            lg = verifier.forward_logits(xb)
        probs = torch.sigmoid(lg.float())
        ar = torch.arange(B, device=device)
        v1 = probs[ar, p1].tolist()
        v2 = probs[ar, p2].tolist()
        v3 = probs[ar, p3].tolist()
        out.extend(zip(v1, v2, v3))
    return out


@torch.no_grad()
def score_prefix_last_batch(verifier: StepVerifierTransformer, seqs: list[list[int]], device: str, batch_size: int = 256) -> list[float]:
    """Step-Level Beam Search 用：各プレフィックスの最終トークン位置での PRM 確率を一括推論。"""
    verifier.eval()
    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    out = []
    for s in range(0, len(seqs), batch_size):
        chunk = seqs[s : s + batch_size]
        B = len(chunk)
        max_len = max(len(c) for c in chunk)
        xb = torch.zeros((B, max_len), dtype=torch.long, device=device)
        last_pos = torch.zeros(B, dtype=torch.long, device=device)
        for bi, ids in enumerate(chunk):
            xb[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            last_pos[bi] = len(ids) - 1
        with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
            lg = verifier.forward_logits(xb)
        probs = torch.sigmoid(lg.float())[torch.arange(B, device=device), last_pos]
        out.extend(probs.tolist())
    return out


# ============================================================
# 3. ステップ停止付き GPU バッチ生成（Step-Level PRM Beam Search 専用）
# ============================================================
@torch.no_grad()
def generate_until_char_batch(
    model: MiniLlama3,
    tok: CharTok,
    prefix_ids_list: list[list[int]],
    stop_tid: int,
    device: str,
    max_new: int = 34,
    temperature: float = 0.72,
) -> list[list[int]]:
    """
    任意のトークン列リストから stop_tid (';' または '◁') に到達するまで
    左パディング不使用の同一長グループ分割＋KV-Cache で高速バッチ継続生成する。
    """
    model.eval()
    results: list[list[int] | None] = [None] * len(prefix_ids_list)
    by_len: dict[int, list[int]] = defaultdict(list)
    for idx, ids in enumerate(prefix_ids_list):
        by_len[len(ids)].append(idx)

    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    for plen, idxs in by_len.items():
        for b0 in range(0, len(idxs), 256):
            chunk = idxs[b0 : b0 + 256]
            B = len(chunk)
            x = torch.tensor([prefix_ids_list[i] for i in chunk], dtype=torch.long, device=device)
            with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                logits, caches = model(x, kv_caches=[None] * model.cfg.n_layer, start_pos=0)

            finished = torch.zeros(B, dtype=torch.bool, device=device)
            gen_toks = [[] for _ in range(B)]
            pos = plen

            for _ in range(max_new):
                if pos >= model.cfg.block_size - 1:
                    break
                step_l = logits[:, -1, :].float()
                if temperature <= 1e-4:
                    nxt = step_l.argmax(dim=-1, keepdim=True)
                else:
                    probs = F.softmax(step_l / temperature, dim=-1)
                    nxt = torch.multinomial(probs, num_samples=1)
                nxt_list = nxt.squeeze(-1).tolist()
                for bi in range(B):
                    if not finished[bi]:
                        tid = nxt_list[bi]
                        gen_toks[bi].append(tid)
                        if tid == stop_tid or tid == tok.stop_id:
                            finished[bi] = True
                if finished.all():
                    break
                with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                    logits, caches = model(nxt, kv_caches=caches, start_pos=pos)
                pos += 1

            for bi, orig_idx in enumerate(chunk):
                results[orig_idx] = (prefix_ids_list[orig_idx] + gen_toks[bi])[: model.cfg.block_size]

    return results  # type: ignore


@torch.no_grad()
def run_prm_beam_search(
    gen_model: MiniLlama3,
    prm: StepVerifierTransformer,
    tok: CharTok,
    items: list[dict],
    budget_n: int,
    device: str,
    temperature: float = 0.72,
    capture_trace_idx: int | None = None,
) -> dict:
    """
    Snell et al. (2024) 方式 Step-Level PRM Beam Search（計算量 N と完全一致する展開数）:
      - Step 1: 各問題から N 本の Step 1 (';' まで) を並列生成 → PRM で採点し上位 B 本へ枝刈り
      - Step 2: B 本のビームを各 M = N // B 本ずつ拡張 (2番目の ';' まで) → PRM(s1)*PRM(s2) で上位 B 本へ枝刈り
      - Step 3: B 本のビームを各 M 本ずつ最終回答 ('◁' まで) 完了 → PRM(s1)*PRM(s2)*PRM(s3) で重み付き多数決！
    """
    semi_id = tok.stoi[";"]
    stop_id = tok.stop_id
    B_beam = max(2, budget_n // 2) if budget_n >= 4 else 1
    M_exp = max(1, budget_n // B_beam)
    actual_n = B_beam * M_exp

    n_prob = len(items)
    p_ids_list = [tok.encode(it["prompt"]) for it in items]

    # --- Step 1 ---
    s1_in = [p_ids_list[i] for i in range(n_prob) for _ in range(actual_n)]
    s1_out = generate_until_char_batch(gen_model, tok, s1_in, semi_id, device, max_new=30, temperature=temperature)
    s1_scores = score_prefix_last_batch(prm, s1_out, device)

    # 上位 B_beam を選択
    surviving_s1: list[list[tuple[list[int], float]]] = []
    trace_log = {}
    for i in range(n_prob):
        cands = [(s1_out[i * actual_n + k], s1_scores[i * actual_n + k]) for k in range(actual_n)]
        cands.sort(key=lambda x: -x[1])
        surviving_s1.append(cands[:B_beam])
        if capture_trace_idx == i:
            trace_log["step1_top"] = [(tok.decode(c[0][len(p_ids_list[i]) :]), round(c[1], 3)) for c in cands[:3]]
            trace_log["step1_pruned_worst"] = (tok.decode(cands[-1][0][len(p_ids_list[i]) :]), round(cands[-1][1], 3))

    # --- Step 2 ---
    s2_in = []
    s2_prev_sc = []
    for i in range(n_prob):
        for seq, sc1 in surviving_s1[i]:
            for _ in range(M_exp):
                s2_in.append(seq)
                s2_prev_sc.append(sc1)
    s2_out = generate_until_char_batch(gen_model, tok, s2_in, semi_id, device, max_new=30, temperature=temperature)
    s2_scores = score_prefix_last_batch(prm, s2_out, device)

    surviving_s2: list[list[tuple[list[int], float, float]]] = []
    for i in range(n_prob):
        cands = []
        for k in range(actual_n):
            idx = i * actual_n + k
            sc1 = s2_prev_sc[idx]
            sc2 = s2_scores[idx]
            cands.append((s2_out[idx], sc1, sc2, sc1 * sc2))
        cands.sort(key=lambda x: -x[3])
        surviving_s2.append([(c[0], c[1], c[2]) for c in cands[:B_beam]])
        if capture_trace_idx == i:
            trace_log["step2_top"] = [(tok.decode(c[0][len(p_ids_list[i]) :]), round(c[1], 3), round(c[2], 3)) for c in cands[:2]]

    # --- Step 3 (Completion) ---
    s3_in = []
    s3_prev = []
    for i in range(n_prob):
        for seq, sc1, sc2 in surviving_s2[i]:
            for _ in range(M_exp):
                s3_in.append(seq)
                s3_prev.append((sc1, sc2))
    s3_out = generate_until_char_batch(gen_model, tok, s3_in, stop_id, device, max_new=32, temperature=temperature)
    s3_scores = score_prefix_last_batch(prm, s3_out, device)

    # 最終採点（PRM-Beam Top1 & PRM-Beam Weighted Majority）
    hits_top1 = 0
    hits_wmaj = 0
    by_diff_hit = defaultdict(int)
    by_diff_tot = defaultdict(int)
    per_item_ok = []
    per_item_best = []

    for i in range(n_prob):
        it = items[i]
        plen = len(p_ids_list[i])
        by_diff_tot[it["difficulty"]] += 1
        best_sc = -1.0
        best_gen = ""
        ans_weights: dict[int, float] = defaultdict(float)

        for k in range(actual_n):
            idx = i * actual_n + k
            sc1, sc2 = s3_prev[idx]
            sc3 = s3_scores[idx]
            tot_sc = sc1 * sc2 * sc3
            gen_s = tok.decode(s3_out[idx][plen:])
            if tot_sc > best_sc:
                best_sc = tot_sc
                best_gen = gen_s
            ans = extract_mult_answer(gen_s)
            if ans is not None:
                ans_weights[ans] += tot_sc

        ok_top1 = verify_mult_output(best_gen, it["answer"])
        wmaj_ans = max(ans_weights.items(), key=lambda kv: kv[1])[0] if ans_weights else None
        ok_wmaj = wmaj_ans == it["answer"]

        hits_top1 += int(ok_top1)
        hits_wmaj += int(ok_wmaj)
        by_diff_hit[it["difficulty"]] += int(ok_wmaj)
        per_item_ok.append(ok_wmaj)
        per_item_best.append({"gen": best_gen, "score": round(best_sc, 4), "ok": ok_wmaj})

    return {
        "budget_n": actual_n,
        "beam_width": B_beam,
        "beam_top1_acc": round(100.0 * hits_top1 / n_prob, 2),
        "beam_wmaj_acc": round(100.0 * hits_wmaj / n_prob, 2),
        "by_difficulty": {
            d: round(100.0 * by_diff_hit[d] / max(1, by_diff_tot[d]), 2)
            for d in ("easy_3digit", "mid_4digit", "hard_4digit")
        },
        "per_item_ok": per_item_ok,
        "per_item_best": per_item_best,
        "trace_log": trace_log,
    }


# ============================================================
# 4. メイン実験：PRM学習 → N=1..32 スケーリング曲線 → 弱方策逆転実証
# ============================================================
def evaluate_scaling_from_rollouts(
    items: list[dict],
    rollouts_per_item: list[list[dict]],  # each dict: gen, ans, ok, orm_p, prm_prod, prm_min
    budgets: list[int],
) -> dict:
    """同一の N_max=32 ロールアウトから N=1,2,4,8,16,32 の全手法を厳密比較。"""
    n_prob = len(items)
    curves = {m: [] for m in ("maj", "orm_bon", "prm_bon", "prm_wmaj", "pass_at_n")}
    diff_at_16 = {m: defaultdict(int) for m in ("maj", "orm_bon", "prm_wmaj")}
    diff_tot = Counter(it["difficulty"] for it in items)

    for N in budgets:
        h_maj = h_orm = h_prm = h_pw = h_pass = 0
        for i, it in enumerate(items):
            sub = rollouts_per_item[i][:N]
            exp = it["answer"]

            # Pass@N (Oracle)
            if any(r["ok"] for r in sub):
                h_pass += 1

            # Majority Voting
            ans_cnt = Counter(r["ans"] for r in sub if r["ans"] is not None)
            maj_ans = ans_cnt.most_common(1)[0][0] if ans_cnt else None
            ok_maj = maj_ans == exp
            h_maj += int(ok_maj)

            # ORM Best-of-N
            best_orm = max(sub, key=lambda r: r["orm_p"])
            ok_orm = best_orm["ok"]
            h_orm += int(ok_orm)

            # PRM Best-of-N
            best_prm = max(sub, key=lambda r: r["prm_prod"])
            ok_prm = best_prm["ok"]
            h_prm += int(ok_prm)

            # PRM-Weighted Majority Voting (Snell et al. 2024)
            w_map = defaultdict(float)
            for r in sub:
                if r["ans"] is not None:
                    w_map[r["ans"]] += r["prm_prod"]
            pw_ans = max(w_map.items(), key=lambda kv: kv[1])[0] if w_map else None
            ok_pw = pw_ans == exp
            h_pw += int(ok_pw)

            if N == 16:
                d = it["difficulty"]
                diff_at_16["maj"][d] += int(ok_maj)
                diff_at_16["orm_bon"][d] += int(ok_orm)
                diff_at_16["prm_wmaj"][d] += int(ok_pw)

        curves["maj"].append({"n": N, "acc": round(100.0 * h_maj / n_prob, 2)})
        curves["orm_bon"].append({"n": N, "acc": round(100.0 * h_orm / n_prob, 2)})
        curves["prm_bon"].append({"n": N, "acc": round(100.0 * h_prm / n_prob, 2)})
        curves["prm_wmaj"].append({"n": N, "acc": round(100.0 * h_pw / n_prob, 2)})
        curves["pass_at_n"].append({"n": N, "acc": round(100.0 * h_pass / n_prob, 2)})

    diff_breakdown_n16 = {
        m: {d: round(100.0 * diff_at_16[m][d] / max(1, diff_tot[d]), 2) for d in ("easy_3digit", "mid_4digit", "hard_4digit")}
        for m in ("maj", "orm_bon", "prm_wmaj")
    }
    return {"curves": curves, "diff_breakdown_n16": diff_breakdown_n16}


def main():
    base_dir = Path(__file__).parent
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    torch.manual_seed(42)
    random.seed(42)

    print("=" * 98)
    print("🚀 実験N：推論時スケーリング則「Process Reward Model (PRM) ＆ Step-Level Beam Search」")
    print("   対象: 実験J 1.59M Mini-Llama3（Dr.GRPO vs STaR）× 完全未知 2桁×2桁掛け算 400問")
    print(f"🖥️  使用デバイス: {device.upper()} ({gpu_name}) | PyTorch {torch.__version__}")
    print("=" * 98, flush=True)

    # 1. 実験Jと完全同一の分割・トークナイザーを復元（未知Test 400問は絶対非重複）
    rng = random.Random(42)
    all_mult = [make_mult_item(a, b) for a in range(11, 100) for b in range(11, 100)]
    rng.shuffle(all_mult)
    seed_mult = all_mult[:300]
    test_mult = all_mult[6300:6700]  # 実験Jと全く同じ400問！
    verifier_train_pool = all_mult[3000:5200]  # 2,200問（test_mult と完全非重複）

    all_code = build_python_code_pool()
    rng.shuffle(all_code)
    seed_code = all_code[:90]
    test_code = all_code[510:660]

    tok = CharTok([it["full"] for it in seed_mult + seed_code + test_mult + test_code])
    semi_id = tok.stoi[";"]
    stop_id = tok.stop_id
    cfg = Llama3Config(vocab_size=tok.vocab_size, block_size=128, n_embd=192, n_head=6, n_kv_head=2, n_layer=4, ffn_dim=512, dropout=0.0)

    def load_policy(path: Path) -> MiniLlama3:
        m = MiniLlama3(cfg).to(device)
        sd = torch.load(path, map_location="cpu", weights_only=True)
        m.load_state_dict({k: v.float() for k, v in sd.items()})
        return m.eval()

    m_grpo = load_policy(base_dir / "reasoning_hard_grpo.pt")
    m_star = load_policy(base_dir / "reasoning_hard_star.pt")

    # 基準 Greedy (N=1) 検証（実験Jの数値 60.25% / 51.25% を厳密再確認）
    def eval_greedy(model: MiniLlama3, lbl: str):
        outs = generate_batch_kv(model, tok, [it["prompt"] for it in test_mult], device, max_new=76, temperature=0.0)
        hits = 0
        dh, dt = defaultdict(int), defaultdict(int)
        per_ok, per_gen = [], []
        for it, (_, g) in zip(test_mult, outs):
            ok = verify_mult_output(g, it["answer"])
            hits += int(ok)
            dt[it["difficulty"]] += 1
            dh[it["difficulty"]] += int(ok)
            per_ok.append(ok)
            per_gen.append(g)
        acc = round(100.0 * hits / len(test_mult), 2)
        by_d = {d: round(100.0 * dh[d] / max(1, dt[d]), 2) for d in ("easy_3digit", "mid_4digit", "hard_4digit")}
        print(f"   📌 [Greedy N=1 | {lbl:<18}] 400問正答率: {acc:6.2f}% (Easy:{by_d['easy_3digit']:5.1f}% | Mid:{by_d['mid_4digit']:5.1f}% | Hard:{by_d['hard_4digit']:5.1f}%)", flush=True)
        return {"acc": acc, "by_difficulty": by_d, "per_ok": per_ok, "per_gen": per_gen}

    print("\n📊 [Phase 0] Greedy (N=1) ベースライン確認（実験J 未知400問）", flush=True)
    greedy_grpo = eval_greedy(m_grpo, "Dr.GRPO + DAPO")
    greedy_star = eval_greedy(m_star, "STaR Gen 5")

    # 2. 検証器学習用ロールアウト収集（非重複2,200問 × GRPO 6本 + STaR 2本 = 17,600本）
    print("\n📡 [Phase 1] ORM / PRM 学習用ロールアウトを収集＆3ステップ厳密ラベル付け中...", flush=True)
    t0 = time.perf_counter()
    p_grpo = [it["prompt"] for it in verifier_train_pool for _ in range(6)]
    p_star = [it["prompt"] for it in verifier_train_pool for _ in range(2)]
    out_g = generate_batch_kv(m_grpo, tok, p_grpo, device, max_new=76, temperature=0.72)
    out_s = generate_batch_kv(m_star, tok, p_star, device, max_new=76, temperature=0.72)

    train_ver_samples = []
    step_stats = Counter()
    for idx_it, it in enumerate(verifier_train_pool):
        p_ids = tok.encode(it["prompt"])
        all_roll = [out_g[idx_it * 6 + k] for k in range(6)] + [out_s[idx_it * 2 + k] for k in range(2)]
        for gen_ids, gen_s in all_roll:
            full = (p_ids + gen_ids)[:128]
            s1, s2, s3, fok = label_mult_steps(it["prompt"], gen_s)
            p1, p2, p3 = find_step_positions(full, len(p_ids), semi_id, stop_id)
            train_ver_samples.append({"ids": full, "p1": p1, "p2": p2, "p3": p3, "s1": s1, "s2": s2, "s3": s3, "final_ok": fok})
            step_stats["n"] += 1
            step_stats["s1"] += s1
            step_stats["s2"] += s2
            step_stats["s3"] += s3
            step_stats["fok"] += fok

    print(
        f"   ✅ 収集完了 ({time.perf_counter()-t0:.1f}s) | 総ロールアウト: {step_stats['n']:,}本 | "
        f"Step1正答:{100*step_stats['s1']/step_stats['n']:.1f}% | Step2正答:{100*step_stats['s2']/step_stats['n']:.1f}% | "
        f"最終正答:{100*step_stats['fok']/step_stats['n']:.1f}%",
        flush=True,
    )

    # 3. ISO-Param ORM vs PRM 学習（各 ~600K パラメータ）
    print("\n🧠 [Phase 2] ISO-Param 検証器学習（ORM 最終正誤のみ vs PRM 3ステップ途中検証）", flush=True)
    orm, t_orm = train_verifier(train_ver_samples, mode="orm", tok=tok, device=device, steps=1800, batch_size=96, lr=2.0e-3)
    prm, t_prm = train_verifier(train_ver_samples, mode="prm", tok=tok, device=device, steps=1800, batch_size=96, lr=2.0e-3)
    ver_params = prm.count_parameters()
    print(f"   ✅ 学習完了 | 検証器パラメータ数: {ver_params:,} (生成器の {100*ver_params/m_grpo.count_parameters():.1f}%) | ORM: {t_orm}s | PRM: {t_prm}s", flush=True)

    # 4. 未知400問 × N=32 ロールアウト収集（Dr.GRPO & STaR 両方）
    budgets = [1, 2, 4, 8, 16, 32]
    N_MAX = 32
    print(f"\n🎲 [Phase 3] 完全未知400問 × N={N_MAX} ロールアウト生成＆検証器採点中（Dr.GRPO & STaR）...", flush=True)

    def collect_and_score_policy(policy: MiniLlama3, lbl: str):
        t_s = time.perf_counter()
        rep_p = [it["prompt"] for it in test_mult for _ in range(N_MAX)]
        outs = generate_batch_kv(policy, tok, rep_p, device, max_new=76, temperature=0.72)

        trace_tuples = []
        meta_list = []
        for i, it in enumerate(test_mult):
            p_ids = tok.encode(it["prompt"])
            for k in range(N_MAX):
                g_ids, g_s = outs[i * N_MAX + k]
                full = (p_ids + g_ids)[:128]
                p1, p2, p3 = find_step_positions(full, len(p_ids), semi_id, stop_id)
                s1, s2, s3, fok = label_mult_steps(it["prompt"], g_s)
                trace_tuples.append((full, p1, p2, p3))
                meta_list.append((i, g_s, extract_mult_answer(g_s), bool(fok), s1, s2, s3))

        orm_scores = score_traces_batch(orm, trace_tuples, device)
        prm_scores = score_traces_batch(prm, trace_tuples, device)

        per_item = [[] for _ in range(len(test_mult))]
        y_fok, y_s1, y_s2 = [], [], []
        sc_orm_f, sc_prm_f, sc_prm_s1, sc_prm_s2 = [], [], [], []

        for (i, g_s, ans, ok, s1, s2, s3), o_sc, p_sc in zip(meta_list, orm_scores, prm_scores):
            orm_p = o_sc[2]
            prm_prod = p_sc[0] * p_sc[1] * p_sc[2]
            prm_min = min(p_sc[0], p_sc[1], p_sc[2])
            per_item[i].append({
                "gen": g_s,
                "ans": ans,
                "ok": ok,
                "orm_p": orm_p,
                "prm_p1": p_sc[0],
                "prm_p2": p_sc[1],
                "prm_p3": p_sc[2],
                "prm_prod": prm_prod,
                "prm_min": prm_min,
            })
            y_fok.append(int(ok))
            y_s1.append(s1)
            y_s2.append(s2)
            sc_orm_f.append(orm_p)
            sc_prm_f.append(prm_prod)
            sc_prm_s1.append(p_sc[0])
            sc_prm_s2.append(p_sc[1])

        auroc_info = {
            "orm_final_auroc": compute_auroc(y_fok, sc_orm_f),
            "prm_final_auroc": compute_auroc(y_fok, sc_prm_f),
            "prm_step1_auroc": compute_auroc(y_s1, sc_prm_s1),
            "prm_step2_auroc": compute_auroc(y_s2, sc_prm_s2),
            "elapsed_sec": round(time.perf_counter() - t_s, 1),
        }
        scaling = evaluate_scaling_from_rollouts(test_mult, per_item, budgets)
        print(
            f"   ✅ [{lbl:<14}] ({auroc_info['elapsed_sec']}s) | "
            f"Final AUROC: ORM {auroc_info['orm_final_auroc']}% vs PRM {auroc_info['prm_final_auroc']}% | "
            f"PRM途中検知 Step1: {auroc_info['prm_step1_auroc']}% / Step2: {auroc_info['prm_step2_auroc']}%",
            flush=True,
        )
        return per_item, auroc_info, scaling

    _, grpo_auroc, grpo_scaling = collect_and_score_policy(m_grpo, "Dr.GRPO + DAPO")
    _, star_auroc, star_scaling = collect_and_score_policy(m_star, "STaR Gen 5")

    # 5. Step-Level PRM Beam Search（計算量 N = 4, 8, 16, 32 で途中枝刈りの威力を実測！）
    print("\n🔦 [Phase 4] Step-Level PRM Beam Search（途中ステップ枝刈り探索）実行中...", flush=True)
    beam_budgets = [4, 8, 16, 32]
    grpo_beam_curve = []
    star_beam_curve = []

    # Greedyが間違えた最難関4桁問題を1問ピックアップして救出トレースを記録
    rescue_candidates = [i for i, it in enumerate(test_mult) if it["difficulty"] == "hard_4digit" and not greedy_grpo["per_ok"][i]]
    cap_idx = rescue_candidates[0] if rescue_candidates else 0

    grpo_beam_n16_detail = None
    rescue_examples = []

    for N_b in beam_budgets:
        t_b = time.perf_counter()
        rb_g = run_prm_beam_search(m_grpo, prm, tok, test_mult, N_b, device, temperature=0.72, capture_trace_idx=(cap_idx if N_b == 16 else None))
        rb_s = run_prm_beam_search(m_star, prm, tok, test_mult, N_b, device, temperature=0.72)
        dt_b = round(time.perf_counter() - t_b, 1)
        grpo_beam_curve.append({"n": N_b, "beam_width": rb_g["beam_width"], "top1_acc": rb_g["beam_top1_acc"], "acc": rb_g["beam_wmaj_acc"], "by_difficulty": rb_g["by_difficulty"]})
        star_beam_curve.append({"n": N_b, "beam_width": rb_s["beam_width"], "top1_acc": rb_s["beam_top1_acc"], "acc": rb_s["beam_wmaj_acc"], "by_difficulty": rb_s["by_difficulty"]})
        print(
            f"   🔦 N={N_b:2d} (B={rb_g['beam_width']:2d}, {dt_b:4.1f}s) | "
            f"Dr.GRPO PRM-Beam: {rb_g['beam_wmaj_acc']:6.2f}% (Hard:{rb_g['by_difficulty']['hard_4digit']:5.1f}%) | "
            f"STaR PRM-Beam: {rb_s['beam_wmaj_acc']:6.2f}% (Hard:{rb_s['by_difficulty']['hard_4digit']:5.1f}%)",
            flush=True,
        )
        if N_b == 16:
            grpo_beam_n16_detail = rb_g
            # Greedy 誤答 → PRM-Beam 正答に救出された難問トップ4を抽出
            for idx_r in rescue_candidates:
                if rb_g["per_item_ok"][idx_r] and len(rescue_examples) < 4:
                    it = test_mult[idx_r]
                    rescue_examples.append({
                        "prompt": it["prompt"],
                        "answer": it["answer"],
                        "greedy_gen": greedy_grpo["per_gen"][idx_r],
                        "beam_gen": rb_g["per_item_best"][idx_r]["gen"],
                        "beam_prm_score": rb_g["per_item_best"][idx_r]["score"],
                    })

    # 6. 最終サマリー表出力
    print("\n" + "=" * 98)
    print("🏆 実験N 最終結果（Dr.GRPO 1.59M × 完全未知 2桁×2桁掛け算 400問）")
    print("=" * 98)
    print(f"{'予算 N':>6} | {'Greedy':>8} | {'Maj@N':>8} | {'ORM-BoN':>8} | {'PRM-BoN':>8} | {'PRM重み付':>9} | {'PRM-Beam':>9} | {'Pass@N(上限)':>12}")
    print("-" * 98)
    beam_map = {r["n"]: r["acc"] for r in grpo_beam_curve}
    for idx_b, N in enumerate(budgets):
        b_str = f"{beam_map[N]:8.2f}%" if N in beam_map else f"{'—':>9}"
        print(
            f"{N:6d} | {greedy_grpo['acc']:7.2f}% | "
            f"{grpo_scaling['curves']['maj'][idx_b]['acc']:7.2f}% | "
            f"{grpo_scaling['curves']['orm_bon'][idx_b]['acc']:7.2f}% | "
            f"{grpo_scaling['curves']['prm_bon'][idx_b]['acc']:7.2f}% | "
            f"{grpo_scaling['curves']['prm_wmaj'][idx_b]['acc']:8.2f}% | "
            f"{b_str} | "
            f"{grpo_scaling['curves']['pass_at_n'][idx_b]['acc']:11.2f}%"
        )

    print("\n🔄 Compute-Optimal 逆転実証：弱方策 STaR (Greedy 51.25%) vs 強方策 Dr.GRPO Greedy (60.25%)")
    s_beam_map = {r["n"]: r["acc"] for r in star_beam_curve}
    for idx_b, N in enumerate(budgets):
        pw = star_scaling["curves"]["prm_wmaj"][idx_b]["acc"]
        sb = s_beam_map.get(N)
        beat = "✅ Dr.GRPO Greedy (60.25%) を逆転！" if max(pw, sb or 0.0) > greedy_grpo["acc"] else ""
        sb_str = f" | PRM-Beam: {sb:6.2f}%" if sb is not None else ""
        print(f"   N={N:2d} | STaR Maj@N: {star_scaling['curves']['maj'][idx_b]['acc']:6.2f}% | STaR PRM重み付: {pw:6.2f}%{sb_str}  {beat}")

    print("\n💡 Greedy誤答 → PRM-Beam(N=16) 救出例（最難関 >=50×50）：")
    for ex in rescue_examples[:3]:
        print(f"   問題 {ex['prompt']} (正解 {ex['answer']})")
        print(f"     ❌ Greedy  : {ex['greedy_gen']}")
        print(f"     ✅ PRM-Beam: {ex['beam_gen']}  (PRM={ex['beam_prm_score']})")

    # 7. PRM 重み (FP16) ＆ JSON 結果保存
    torch.save({k: v.half().cpu() for k, v in prm.state_dict().items()}, base_dir / "prm_verifier_mult.pt")
    out_data = {
        "device": gpu_name,
        "generator_params": m_grpo.count_parameters(),
        "verifier_params": ver_params,
        "test_problems": len(test_mult),
        "verifier_train_rollouts": step_stats["n"],
        "verifier_train_sec": {"orm": t_orm, "prm": t_prm},
        "greedy": {
            "grpo": {"acc": greedy_grpo["acc"], "by_difficulty": greedy_grpo["by_difficulty"]},
            "star": {"acc": greedy_star["acc"], "by_difficulty": greedy_star["by_difficulty"]},
        },
        "verifier_auroc": {"grpo_rollouts": grpo_auroc, "star_rollouts": star_auroc},
        "grpo_scaling": {**grpo_scaling, "prm_beam": grpo_beam_curve},
        "star_scaling": {**star_scaling, "prm_beam": star_beam_curve},
        "difficulty_n16_grpo": {
            "greedy": greedy_grpo["by_difficulty"],
            **grpo_scaling["diff_breakdown_n16"],
            "prm_beam": grpo_beam_n16_detail["by_difficulty"] if grpo_beam_n16_detail else {},
        },
        "rescue_examples": rescue_examples,
        "beam_trace_demo": grpo_beam_n16_detail["trace_log"] if grpo_beam_n16_detail else {},
    }
    (base_dir / "test_time_scaling_results.json").write_text(json.dumps(out_data, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n💾 保存完了: test_time_scaling_results.json + prm_verifier_mult.pt")
    print("=" * 98, flush=True)


if __name__ == "__main__":
    main()

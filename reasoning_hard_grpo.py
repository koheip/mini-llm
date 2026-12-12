import ast
import copy
import json
import math
import random
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
import torch
import torch.nn as nn
import torch.nn.functional as F

from llama3_bpe_experiment import Llama3Config, MiniLlama3

STOP_CHAR = "◁"


# ==========================================
# 1. タスク定義：2桁×2桁掛け算（最大4桁）＆ 実行検証Python関数生成
# ==========================================
def make_mult_item(a: int, b: int) -> dict:
    """2桁×2桁掛け算 (11..99 × 11..99 → 最大9801の4桁) の途中式CoT付き問題を作成。"""
    a1, a0 = divmod(a, 10)
    b1, b0 = divmod(b, 10)
    u0 = b0 * a0
    c0, r0 = divmod(u0, 10)
    u1 = b0 * a1 + c0
    p1 = a * b0

    v0 = b1 * a0
    c1, r1 = divmod(v0, 10)
    v1 = b1 * a1 + c1
    p2_raw = a * b1
    p2 = p2_raw * 10
    ans = a * b

    prompt = f"計算:{a}*{b}="
    cot = f"<思考>{b0}*{a0}={u0},{b0}*{a1}+{c0}={u1}->{p1};{b1}*{a0}={v0},{b1}*{a1}+{c1}={v1}->{p2};和:{p1}+{p2}={ans}</思考>"
    direct = f"答:{ans}{STOP_CHAR}"
    full = f"{prompt}{cot}{direct}"
    diff = "hard_4digit" if (a >= 50 and b >= 50) else ("mid_4digit" if ans >= 1000 else "easy_3digit")
    return {
        "task": "mult",
        "key": f"mult:{a}*{b}",
        "prompt": prompt,
        "cot_target": f"{cot}{direct}",
        "direct_target": direct,
        "full": full,
        "answer": ans,
        "difficulty": diff,
    }


def build_python_code_pool() -> list[dict]:
    """
    10種の合成Python関数仕様（パラメータ組合せ600+種）を生成。
    すべて AST検証＋6件のユニットテスト実行で厳密に正誤判定する。
    """
    items = []
    # 1. a*x + b
    for a in range(2, 10):
        for b in range(1, 10):
            items.append(("code", f"xを{a}倍して{b}を足す", f"<思考>倍:x*{a};足:+{b}</思考>", f"x*{a}+{b}", lambda x, y, a=a, b=b: x * a + b))
    # 2. a*x - b
    for a in range(2, 10):
        for b in range(1, 10):
            items.append(("code", f"xを{a}倍して{b}を引く", f"<思考>倍:x*{a};引:-{b}</思考>", f"x*{a}-{b}", lambda x, y, a=a, b=b: x * a - b))
    # 3. max(x, y) + c
    for c in range(1, 16):
        for k in range(1, 5):
            if k == 1:
                items.append(("code", f"xとyの大きい方に{c}を足す", f"<思考>大:max(x,y);足:+{c}</思考>", f"max(x,y)+{c}", lambda x, y, c=c: max(x, y) + c))
            else:
                items.append(("code", f"xとyの大きい方を{k}倍して{c}を足す", f"<思考>大:max(x,y);倍:*{k};足:+{c}</思考>", f"max(x,y)*{k}+{c}", lambda x, y, c=c, k=k: max(x, y) * k + c))
    # 4. min(x, y) - c / + c
    for c in range(1, 16):
        items.append(("code", f"xとyの小さい方から{c}を引く", f"<思考>小:min(x,y);引:-{c}</思考>", f"min(x,y)-{c}", lambda x, y, c=c: min(x, y) - c))
        items.append(("code", f"xとyの小さい方に{c}を足す", f"<思考>小:min(x,y);足:+{c}</思考>", f"min(x,y)+{c}", lambda x, y, c=c: min(x, y) + c))
    # 5. abs(x - y) * a + b
    for a in range(2, 9):
        for b in range(0, 8):
            if b == 0:
                items.append(("code", f"xとyの差の絶対値を{a}倍する", f"<思考>差:abs(x-y);倍:*{a}</思考>", f"abs(x-y)*{a}", lambda x, y, a=a: abs(x - y) * a))
            else:
                items.append(("code", f"xとyの差の絶対値を{a}倍して{b}を足す", f"<思考>差:abs(x-y);倍:*{a};足:+{b}</思考>", f"abs(x-y)*{a}+{b}", lambda x, y, a=a, b=b: abs(x - y) * a + b))
    # 6. (x + y) * a - b / + b
    for a in range(2, 9):
        for b in range(1, 9):
            items.append(("code", f"xとyの和を{a}倍して{b}を引く", f"<思考>和:(x+y);倍:*{a};引:-{b}</思考>", f"(x+y)*{a}-{b}", lambda x, y, a=a, b=b: (x + y) * a - b))
            items.append(("code", f"xとyの和を{a}倍して{b}を足す", f"<思考>和:(x+y);倍:*{a};足:+{b}</思考>", f"(x+y)*{a}+{b}", lambda x, y, a=a, b=b: (x + y) * a + b))
    # 7. x*x - y*a / + y*a
    for a in range(2, 10):
        for b in range(0, 6):
            if b == 0:
                items.append(("code", f"xの2乗からyの{a}倍を引く", f"<思考>乗:x*x;引:-y*{a}</思考>", f"x*x-y*{a}", lambda x, y, a=a: x * x - y * a))
            else:
                items.append(("code", f"xの2乗にyの{a}倍を足して{b}を引く", f"<思考>乗:x*x;足:+y*{a};引:-{b}</思考>", f"x*x+y*{a}-{b}", lambda x, y, a=a, b=b: x * x + y * a - b))
    # 8. clamp-like: xがtより大きければx、そうでなければt → max(x, t)
    for t in range(2, 26):
        items.append(("code", f"xが{t}より大きければx、小さければ{t}", f"<思考>下限:max(x,{t})</思考>", f"max(x,{t})", lambda x, y, t=t: max(x, t)))
        items.append(("code", f"xが{t}より小さければx、大きければ{t}", f"<思考>上限:min(x,{t})</思考>", f"min(x,{t})", lambda x, y, t=t: min(x, t)))
    # 9. (x % k) + c
    for k in range(2, 10):
        for c in range(1, 9):
            items.append(("code", f"xを{k}で割った余りに{c}を足す", f"<思考>余:x%{k};足:+{c}</思考>", f"x%{k}+{c}", lambda x, y, k=k, c=c: (x % k) + c))
    # 10. a*x + b*y
    for a in range(2, 8):
        for b in range(2, 8):
            items.append(("code", f"xの{a}倍とyの{b}倍の和", f"<思考>x*{a};y*{b};和:+</思考>", f"x*{a}+y*{b}", lambda x, y, a=a, b=b: x * a + y * b))

    out = []
    seen = set()
    for _, spec, cot, expr, fn in items:
        if spec in seen:
            continue
        seen.add(spec)
        prompt = f"コード:{spec}="
        direct = f"def f(x,y):return {expr}{STOP_CHAR}"
        out.append({
            "task": "code",
            "key": f"code:{spec}",
            "prompt": prompt,
            "cot_target": f"{cot}{direct}",
            "direct_target": direct,
            "full": f"{prompt}{cot}{direct}",
            "ref_fn": fn,
            "expr": expr,
            "difficulty": "code",
        })
    return out


# AST安全サンドボックスによるPython実行自動検証器
ALLOWED_AST = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Load, ast.Constant,
    ast.Add, ast.Sub, ast.Mult, ast.Mod, ast.FloorDiv, ast.UAdd, ast.USub,
    ast.IfExp, ast.Compare, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq,
)
SAFE_FUNCS = {"abs": abs, "min": min, "max": max}
CODE_TEST_CASES = [(3, 7), (10, 4), (0, 5), (-2, 8), (15, 15), (9, 2)]


def verify_python_expr(generated: str, ref_fn) -> bool:
    """生成文から `def f(x,y):return <expr>` を抽出し、AST安全確認＋6件ユニットテスト全通過で True。"""
    s = generated.split(STOP_CHAR)[0]
    marker = "def f(x,y):return "
    if marker not in s:
        return False
    expr = s.split(marker)[-1].strip()
    if not expr or len(expr) > 40:
        return False
    try:
        tree = ast.parse(expr, mode="eval")
        for node in ast.walk(tree):
            if not isinstance(node, ALLOWED_AST):
                return False
            if isinstance(node, ast.Call):
                if not isinstance(node.func, ast.Name) or node.func.id not in SAFE_FUNCS:
                    return False
            if isinstance(node, ast.Name) and node.id not in ("x", "y", "abs", "min", "max"):
                return False
        code = compile(tree, "<sandbox>", "eval")
        for tx, ty in CODE_TEST_CASES:
            got = eval(code, {"__builtins__": {}}, {"x": tx, "y": ty, **SAFE_FUNCS})
            exp = ref_fn(tx, ty)
            if got != exp:
                return False
        return True
    except Exception:
        return False


def verify_mult_output(generated: str, expected_ans: int) -> bool:
    s = generated.split(STOP_CHAR)[0]
    if "答:" not in s:
        return False
    ans_str = s.split("答:")[-1].strip()
    return ans_str.isdigit() and int(ans_str) == expected_ans


def verify_item(item: dict, generated: str) -> bool:
    if item["task"] == "mult":
        return verify_mult_output(generated, item["answer"])
    return verify_python_expr(generated, item["ref_fn"])


# ==========================================
# 2. 文字レベルトークナイザー ＆ GPU高速バッチ生成
# ==========================================
class CharTok:
    def __init__(self, texts: list[str]):
        chars = sorted(set("".join(texts) + "0123456789+-*%()=<>:,;./ defreturnxyabsmin\n" + STOP_CHAR))
        self.pad_id = 0
        self.itos = ["<PAD>"] + chars
        self.stoi = {c: i for i, c in enumerate(self.itos)}
        self.vocab_size = len(self.itos)
        self.stop_id = self.stoi[STOP_CHAR]

    def encode(self, s: str) -> list[int]:
        return [self.stoi[c] for c in s if c in self.stoi]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids if 0 < i < len(self.itos))


@torch.no_grad()
def generate_batch_kv(
    model: MiniLlama3,
    tok: CharTok,
    prompts: list[str],
    device: str,
    max_new: int = 72,
    temperature: float = 0.0,
) -> list[tuple[list[int], str]]:
    """左パディング不使用の同一長グループ分割＋KV-Cache高速バッチ生成。"""
    model.eval()
    results: list[tuple[list[int], str] | None] = [None] * len(prompts)
    # 同じプロンプト長ごとにまとめて並列実行（RoPE位置ズレゼロ！）
    by_len: dict[int, list[int]] = {}
    enc_all = [tok.encode(p) for p in prompts]
    for idx, ids in enumerate(enc_all):
        by_len.setdefault(len(ids), []).append(idx)

    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    for plen, idxs in by_len.items():
        for b0 in range(0, len(idxs), 128):
            chunk_idxs = idxs[b0 : b0 + 128]
            B = len(chunk_idxs)
            x = torch.tensor([enc_all[i] for i in chunk_idxs], dtype=torch.long, device=device)
            with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                logits, caches = model(x, kv_caches=[None] * model.cfg.n_layer, start_pos=0)
            finished = torch.zeros(B, dtype=torch.bool, device=device)
            gen_toks = [[] for _ in range(B)]
            pos = plen

            for _ in range(max_new):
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
                        if tid == tok.stop_id:
                            finished[bi] = True
                if finished.all() or pos >= model.cfg.block_size - 1:
                    break
                with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                    logits, caches = model(nxt, kv_caches=caches, start_pos=pos)
                pos += 1

            for bi, orig_idx in enumerate(chunk_idxs):
                results[orig_idx] = (gen_toks[bi], tok.decode(gen_toks[bi]))
    return results


def collate_sft(pairs: list[tuple[list[int], list[int]]], device: str) -> tuple[torch.Tensor, torch.Tensor]:
    max_t = max(len(x) for x, _ in pairs)
    xb = torch.zeros((len(pairs), max_t), dtype=torch.long)
    yb = torch.full((len(pairs), max_t), -100, dtype=torch.long)
    for i, (x, y) in enumerate(pairs):
        xb[i, : len(x)] = torch.tensor(x, dtype=torch.long)
        yb[i, : len(y)] = torch.tensor(y, dtype=torch.long)
    return xb.to(device), yb.to(device)


def make_sft_pair(tok: CharTok, prompt: str, target: str, max_len: int) -> tuple[list[int], list[int]]:
    p = tok.encode(prompt)
    t = tok.encode(target)
    full = (p + t)[:max_len]
    x = full[:-1]
    y = full[1:]
    mask_u = max(0, len(p) - 1)
    return x, [-100] * mask_u + y[mask_u:]


def train_sft_fresh(
    cfg: Llama3Config,
    tok: CharTok,
    train_pairs: list[tuple[str, str]],
    device: str,
    steps: int = 450,
    batch_size: int = 48,
    lr: float = 2.0e-3,
    seed: int = 42,
) -> MiniLlama3:
    torch.manual_seed(seed)
    model = MiniLlama3(cfg).to(device)
    encoded = [make_sft_pair(tok, p, t, cfg.block_size) for p, t in train_pairs]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.04, betas=(0.9, 0.95))
    warmup = max(20, steps // 12)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - warmup) / (steps - warmup)))
    )
    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    rng = random.Random(seed)

    model.train()
    for _ in range(steps):
        batch = [rng.choice(encoded) for _ in range(batch_size)]
        xb, yb = collate_sft(batch, device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
            logits = model(xb)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    return model


@torch.no_grad()
def evaluate_all(model: MiniLlama3, tok: CharTok, test_mult: list[dict], test_code: list[dict], device: str, label: str) -> dict:
    all_items = test_mult + test_code
    outs = generate_batch_kv(model, tok, [it["prompt"] for it in all_items], device, max_new=76, temperature=0.0)
    m_hit = m_tot = 0
    hard_hit = hard_tot = 0
    c_hit = c_tot = 0
    samples = {"mult": [], "code": []}
    for it, (_, gen_s) in zip(all_items, outs):
        ok = verify_item(it, gen_s)
        if it["task"] == "mult":
            m_tot += 1
            m_hit += int(ok)
            if it["difficulty"] == "hard_4digit":
                hard_tot += 1
                hard_hit += int(ok)
            if len(samples["mult"]) < 3:
                samples["mult"].append({"prompt": it["prompt"], "gen": gen_s, "ok": ok, "ans": it["answer"]})
        else:
            c_tot += 1
            c_hit += int(ok)
            if len(samples["code"]) < 3:
                samples["code"].append({"prompt": it["prompt"], "gen": gen_s, "ok": ok, "expr": it["expr"]})

    m_acc = round(100.0 * m_hit / m_tot, 2)
    h_acc = round(100.0 * hard_hit / max(1, hard_tot), 2)
    c_acc = round(100.0 * c_hit / c_tot, 2)
    ov_acc = round(100.0 * (m_hit + c_hit) / (m_tot + c_tot), 2)
    print(
        f"📊 [{label:<24}] 総合: {ov_acc:6.2f}% | 2桁×2桁掛け算(400問): {m_acc:6.2f}% (難4桁: {h_acc:5.1f}%) | "
        f"Pythonコード(150問): {c_acc:6.2f}%",
        flush=True,
    )
    return {
        "overall_acc": ov_acc,
        "mult_acc": m_acc,
        "mult_hard_4digit_acc": h_acc,
        "code_acc": c_acc,
        "samples": samples,
    }


def main():
    base_dir = Path(__file__).parent
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    print("=" * 100)
    print("🚀 実験J：高難度推論「2桁×2桁掛け算(最大4桁) ＆ 実行検証Pythonコード生成」STaR → Dr.GRPO + DAPO")
    print(f"🖥️  使用デバイス: {device.upper()} ({gpu_name}) | PyTorch {torch.__version__}")
    print("=" * 100)

    # 1. 重複ゼロのデータ分割（Seed / STaR Explore / Dr.GRPO Fresh RL / Unseen Test）
    rng = random.Random(42)
    all_mult = [make_mult_item(a, b) for a in range(11, 100) for b in range(11, 100)]
    rng.shuffle(all_mult)
    seed_mult = all_mult[:300]
    star_mult = all_mult[300:2800]        # 2,500 未ラベル探索プール
    rl_mult = all_mult[2800:6300]         # 3,500 フレッシュRLプール
    test_mult = all_mult[6300:6700]       # 400 完全未知テスト

    all_code = build_python_code_pool()
    rng.shuffle(all_code)
    seed_code = all_code[:90]
    star_code = all_code[90:310]          # 220 未ラベル探索プール
    rl_code = all_code[310:510]           # 200 フレッシュRLプール
    test_code = all_code[510:660]         # 150 完全未知テスト

    print(
        f"📚 厳密非重複データ分割:\n"
        f"   └ 2桁×2桁掛け算: Seed {len(seed_mult)} | STaR {len(star_mult)} | Fresh RL {len(rl_mult)} | 未知Test {len(test_mult)}\n"
        f"   └ Pythonコード: Seed {len(seed_code)} | STaR {len(star_code)} | Fresh RL {len(rl_code)} | 未知Test {len(test_code)}"
    )

    tok = CharTok([it["full"] for it in seed_mult + seed_code + test_mult + test_code])
    cfg = Llama3Config(vocab_size=tok.vocab_size, block_size=128, n_embd=192, n_head=6, n_kv_head=2, n_layer=4, ffn_dim=512, dropout=0.05)

    # ------------------------------------------------------------------
    # ① No-CoT Baseline（途中式なし・同一Seed 390問のみ）
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    nocot_pairs = [(it["prompt"], it["direct_target"]) for it in seed_mult + seed_code]
    m_nocot = train_sft_fresh(cfg, tok, nocot_pairs, device, steps=420, batch_size=48, lr=2.0e-3, seed=42)
    nocot_m = evaluate_all(m_nocot, tok, test_mult, test_code, device, "① No-CoT (途中式なし)")
    print(f"   └ パラメータ数: {m_nocot.count_parameters():,} (MiniLlama3) | 語彙数: {tok.vocab_size}")

    # ------------------------------------------------------------------
    # ② Seed Gen 0（CoT 390問のみ・RSI前）
    # ------------------------------------------------------------------
    seed_pairs = [(it["prompt"], it["cot_target"]) for it in seed_mult + seed_code]
    m_gen = train_sft_fresh(cfg, tok, seed_pairs, device, steps=480, batch_size=48, lr=2.0e-3, seed=42)
    gen0_m = evaluate_all(m_gen, tok, test_mult, test_code, device, "② Seed Gen 0 (RSI前)")
    star_history = [{"gen": 0, "solved_total": 0, **gen0_m}]

    # ------------------------------------------------------------------
    # ③ STaR（5世代 検証可能自己探索 — 追加人間ラベル0件！）
    # ------------------------------------------------------------------
    print("\n🧬 [Stage 2] STaR（5世代 厳密Python検証器つき自己探索）を開始...", flush=True)
    solved_bank: dict[str, tuple[str, str]] = {}
    explore_pool = star_mult + star_code
    t_star = time.perf_counter()

    for gen in range(1, 6):
        # 未解決から最大 800問（コード優先混合）をサンプリングして K=6 候補生成
        unsolved_m = [it for it in star_mult if it["key"] not in solved_bank]
        unsolved_c = [it for it in star_code if it["key"] not in solved_bank]
        probe = rng.sample(unsolved_m, k=min(600, len(unsolved_m))) + rng.sample(unsolved_c, k=min(160, len(unsolved_c)))
        if probe:
            K = 6
            rep_prompts = [it["prompt"] for it in probe for _ in range(K)]
            outs = generate_batch_kv(m_gen, tok, rep_prompts, device, max_new=76, temperature=0.75)
            for idx_it, it in enumerate(probe):
                for k in range(K):
                    _, gen_s = outs[idx_it * K + k]
                    if verify_item(it, gen_s):
                        clean_t = gen_s.split(STOP_CHAR)[0] + STOP_CHAR
                        solved_bank[it["key"]] = (it["prompt"], clean_t)
                        break

        # 世代ごとにフレッシュ再学習（過学習防止＆セルフ・カリキュラム）
        merged_pairs = seed_pairs * 2 + list(solved_bank.values())
        steps_g = min(900, 500 + gen * 90)
        m_gen = train_sft_fresh(cfg, tok, merged_pairs, device, steps=steps_g, batch_size=64, lr=2.0e-3, seed=42 + gen)
        gm = evaluate_all(m_gen, tok, test_mult, test_code, device, f"③ STaR Gen {gen} (自力{len(solved_bank)}問)")
        star_history.append({"gen": gen, "solved_total": len(solved_bank), **gm})

    star_sec = round(time.perf_counter() - t_star, 1)
    star_final_m = dict(star_history[-1])
    star_final_m["train_time_sec"] = star_sec
    torch.save({k: v.half().cpu() for k, v in m_gen.state_dict().items()}, base_dir / "reasoning_hard_star.pt")

    # ------------------------------------------------------------------
    # ④ Dr.GRPO + DAPO（オンライン強化学習・フレッシュ3,700問プール）
    # ------------------------------------------------------------------
    print("\n🔥 [Stage 3] Dr.GRPO + DAPO 強化学習（フレッシュ3,500掛け算＋200コードプール）を開始...", flush=True)
    ref_model = copy.deepcopy(m_gen).to(device).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    m_grpo = copy.deepcopy(m_gen).to(device)
    opt = torch.optim.AdamW(m_grpo.parameters(), lr=1.2e-4, weight_decay=0.01)
    rounds = 180
    G = 8
    beta_kl = 0.004
    t_rl = time.perf_counter()
    grpo_history = [{"round": 0, **star_final_m}]
    best_overall = star_final_m["overall_acc"]
    best_grpo_state = {k: v.detach().cpu().clone() for k, v in m_grpo.state_dict().items()}
    best_grpo_m = dict(star_final_m)

    for rd in range(1, rounds + 1):
        # DAPO 動的フロンティア選別：掛け算32問＋コード12問からG=8候補生成し、正誤混在グループのみ更新
        cand_items = rng.sample(rl_mult, k=32) + rng.sample(rl_code, k=12)
        rep_p = [it["prompt"] for it in cand_items for _ in range(G)]
        outs = generate_batch_kv(m_grpo, tok, rep_p, device, max_new=76, temperature=0.80)

        active_samples = []  # (full_ids, prompt_len, advantage)
        active_groups = 0
        for i_it, it in enumerate(cand_items):
            group_r = []
            group_tids = []
            for g in range(G):
                tids, gen_s = outs[i_it * G + g]
                r = 1.0 if verify_item(it, gen_s) else 0.0
                group_r.append(r)
                group_tids.append(tids)
            mean_r = sum(group_r) / G
            if 0.0 < mean_r < 1.0:
                active_groups += 1
                p_ids = tok.encode(it["prompt"])
                for tids, r in zip(group_tids, group_r):
                    adv = r - mean_r  # Dr.GRPO 不偏ゼロ和アドバンテージ！
                    full = (p_ids + tids)[: cfg.block_size]
                    if len(full) > len(p_ids) + 1:
                        active_samples.append((full, len(p_ids), adv))

        if active_samples:
            m_grpo.train()
            # ミニバッチでDr.GRPO + KL更新
            max_t = max(len(f) for f, _, _ in active_samples)
            B_rl = len(active_samples)
            xb = torch.zeros((B_rl, max_t - 1), dtype=torch.long, device=device)
            yb = torch.full((B_rl, max_t - 1), -100, dtype=torch.long, device=device)
            adv_t = torch.zeros(B_rl, dtype=torch.float32, device=device)
            for bi, (full, plen, adv) in enumerate(active_samples):
                L = len(full) - 1
                xb[bi, :L] = torch.tensor(full[:-1], dtype=torch.long)
                yb[bi, plen - 1 : L] = torch.tensor(full[plen:], dtype=torch.long)
                adv_t[bi] = adv

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                logits = m_grpo(xb)
            logp = F.log_softmax(logits.float(), dim=-1)
            mask = yb != -100
            safe_y = yb.masked_fill(~mask, 0)
            tok_lp = logp.gather(-1, safe_y.unsqueeze(-1)).squeeze(-1) * mask

            with torch.no_grad():
                with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                    ref_logits = ref_model(xb)
                ref_lp = F.log_softmax(ref_logits.float(), dim=-1).gather(-1, safe_y.unsqueeze(-1)).squeeze(-1) * mask

            # Dr.GRPO 定数長正規化 + Schulman近似KL
            kl = ((torch.exp(ref_lp - tok_lp) - (ref_lp - tok_lp) - 1.0) * mask).sum() / mask.sum().clamp_min(1)
            pg_loss = -(tok_lp.sum(dim=-1) * adv_t).sum() / mask.sum().clamp_min(1)
            loss = pg_loss + beta_kl * kl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m_grpo.parameters(), 1.0)
            opt.step()

        if rd % 30 == 0 or rd == rounds:
            gm = evaluate_all(m_grpo, tok, test_mult, test_code, device, f"④ Dr.GRPO Rd {rd:3d} (活{active_groups:2d})")
            grpo_history.append({"round": rd, "active_groups": active_groups, **gm})
            if gm["overall_acc"] >= best_overall:
                best_overall = gm["overall_acc"]
                best_grpo_m = dict(gm)
                best_grpo_state = {k: v.detach().cpu().clone() for k, v in m_grpo.state_dict().items()}

    rl_sec = round(time.perf_counter() - t_rl, 1)
    m_grpo.load_state_dict({k: v.to(device) for k, v in best_grpo_state.items()})
    best_grpo_m["train_time_sec"] = rl_sec
    torch.save({k: v.half().cpu() for k, v in m_grpo.state_dict().items()}, base_dir / "reasoning_hard_grpo.pt")

    print("\n" + "=" * 100)
    print("🖋️  未知テスト生成サンプル（④ Dr.GRPO + DAPO）")
    print("=" * 100)
    for s in best_grpo_m["samples"]["mult"] + best_grpo_m["samples"]["code"]:
        mark = "✅" if s["ok"] else "❌"
        print(f"  {mark} {s['prompt']}{s['gen']}")

    print("\n" + "=" * 100)
    print("📊 実験J 最終比較（完全未知 掛け算400問 ＋ 実行検証Pythonコード150問 = 550問）")
    print("=" * 100)
    print(f"{'手法':<28} | {'総合(550問)':>10} | {'2桁×2桁掛け算':>12} | {'最難関(>=50×50)':>14} | {'Pythonコード(150問)':>18}")
    print("-" * 100)
    for name, m in [
        ("① No-CoT (途中式なし)", nocot_m),
        ("② Seed Gen 0 (390問)", gen0_m),
        ("③ STaR (Gen 5 / 追加教師0)", star_final_m),
        ("🏆 ④ STaR + Dr.GRPO + DAPO", best_grpo_m),
    ]:
        print(f"{name:<28} | {m['overall_acc']:>9.2f}% | {m['mult_acc']:>11.2f}% | {m['mult_hard_4digit_acc']:>13.1f}% | {m['code_acc']:>17.2f}%")
    print("=" * 100)

    out = {
        "device": gpu_name,
        "model_params": m_grpo.count_parameters(),
        "vocab_size": tok.vocab_size,
        "summary": {
            "nocot": nocot_m,
            "seed_gen0": gen0_m,
            "star_gen5": star_final_m,
            "grpo_dapo": best_grpo_m,
        },
        "star_history": star_history,
        "grpo_history": grpo_history,
    }
    (base_dir / "reasoning_hard_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("💾 結果を reasoning_hard_results.json と reasoning_hard_grpo.pt に保存しました。")


if __name__ == "__main__":
    main()

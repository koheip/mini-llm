"""
実験Q：自律ツール利用エージェント「Mini-Agent（Tool-Use × 複数ステップ自己修正 × 適応コスト判断 Dr.GRPO）」
  ― 外部サンドボックス（calc / get）と複数ターン対話しながら、
    ① 暗記不可能な動的変数をツール検索して解き、
    ② ツールが一時エラーや構文エラーを返したら自ら原因を直してリトライ（自己修正）し、
    ③ 簡単な暗算問題ではツールを呼ばず難問だけツールを使う「適応コスト判断」を強化学習で創発させる！ ―

ISO-Param 4条件厳密対決（同一 1.7M Mini-Llama3: RoPE + RMSNorm + SwiGLU + GQA）:
  ① No-Tool CoT Baseline     : ツール無し思考モデル（Tier 1 暗算は解けるが Tier 2 複雑計算・Tier 3 動的変数は崩壊）
  ② SFT Tool-Use Agent       : 模倣学習エージェント（環境トークン <obs>...</obs> は損失マスク）
  ③ Agentic Dr.GRPO (Acc)    : マルチターン実サンドボックス対話 + 動的エラー注入下でのオンライン強化学習
  ④ Agentic Dr.GRPO (Cost)   : ツール1回ごとに微小コスト (-0.07) を付与 → 「暗算 vs ツール」自律選別を創発！

評価（完全未知 600問 = Easy 200 + Hard 200 + Dynamic-Var 200 ＋ 動的エラー注入テスト 200問）:
  - Tier別正答率（Easy / Hard / Dynamic-Var / 総合）
  - 動的エラー注入（1回目ツール強制タイムアウト）からの自己修正リカバリ率
  - ツール呼び出し回数（Easy vs Hard vs Dynamic-Var）による「適応コスト判断」の定量実証
"""

import ast
import copy
import json
import math
import operator
import random
import re
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from llama3_bpe_experiment import Llama3Config, MiniLlama3


# ============================================================
# 1. 専用エージェント・トークナイザー（特殊構造タグを1トークン化）
# ============================================================
SPECIAL_TOKENS = [
    "<PAD>",
    "<EOS>",
    "<Q>",
    "<T>",      # 思考/行動開始
    "<TOOL>",   # ツール呼び出し開始
    "</TOOL>",  # ツール呼び出し終了
    "<OBS>",    # 環境観測開始（損失マスク対象！）
    "</OBS>",   # 環境観測終了
    "<ANS>",    # 最終回答開始
    "</ANS>",   # 最終回答終了
]

BASE_CHARS = list(
    "0123456789+-*()=,:;._/ ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz\n"
    "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをんがぎぐげござじずぜぞだぢづでどばびぶべぼぱぴぷぺぽっゃゅょー"
    "エラータイムアウト再試行構文未定義変数暗算計算確認検索取得結果積和差商値合計個答問"
)


class AgentTokenizer:
    def __init__(self):
        seen = set()
        self.itos: list[str] = []
        for t in SPECIAL_TOKENS + BASE_CHARS:
            if t not in seen:
                seen.add(t)
                self.itos.append(t)
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        self.pad_id = self.stoi["<PAD>"]
        self.eos_id = self.stoi["<EOS>"]
        self.tool_open_id = self.stoi["<TOOL>"]
        self.tool_close_id = self.stoi["</TOOL>"]
        self.obs_open_id = self.stoi["<OBS>"]
        self.obs_close_id = self.stoi["</OBS>"]
        self.ans_open_id = self.stoi["<ANS>"]
        self.ans_close_id = self.stoi["</ANS>"]
        self.vocab_size = len(self.itos)
        # Regex splitting special tags first
        esc = [re.escape(t) for t in sorted(SPECIAL_TOKENS, key=len, reverse=True)]
        self._pat = re.compile("(" + "|".join(esc) + ")")

    def encode(self, text: str) -> list[int]:
        ids = []
        for part in self._pat.split(text):
            if not part:
                continue
            if part in self.stoi:
                ids.append(self.stoi[part])
            else:
                for ch in part:
                    if ch in self.stoi:
                        ids.append(self.stoi[ch])
        return ids

    def decode(self, ids: list[int], skip_special_pad_eos: bool = True) -> str:
        out = []
        for i in ids:
            if i < 0 or i >= self.vocab_size:
                continue
            tok = self.itos[i]
            if skip_special_pad_eos and tok in ("<PAD>", "<EOS>"):
                continue
            out.append(tok)
        return "".join(out)


# ============================================================
# 2. 安全な決定論的ツール実行サンドボックス（calc / get + エラー注入）
# ============================================================
_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def safe_eval_arith(expr: str) -> tuple[bool, str]:
    expr = expr.strip()
    if not expr or len(expr) > 48:
        return False, "ERR:構文"
    if not re.fullmatch(r"[0-9+\-*/%()\s]+", expr):
        return False, "ERR:構文"
    try:
        node = ast.parse(expr, mode="eval").body

        def _eval(n):
            if isinstance(n, ast.Constant) and isinstance(n.value, int):
                return int(n.value)
            if isinstance(n, ast.UnaryOp) and type(n.op) in _SAFE_OPS:
                return _SAFE_OPS[type(n.op)](_eval(n.operand))
            if isinstance(n, ast.BinOp) and type(n.op) in _SAFE_OPS:
                lv = _eval(n.left)
                rv = _eval(n.right)
                if isinstance(n.op, (ast.FloorDiv, ast.Mod)) and rv == 0:
                    raise ZeroDivisionError()
                return _SAFE_OPS[type(n.op)](lv, rv)
            raise ValueError("unsafe")

        val = _eval(node)
        if abs(val) > 10_000_000:
            return False, "ERR:範囲"
        return True, str(val)
    except ZeroDivisionError:
        return False, "ERR:ゼロ除算"
    except Exception:
        return False, "ERR:構文"


class ToolSandbox:
    """エピソード固有の動的変数テーブル + 決定論的電卓 + オプションの一時タイムアウト注入。"""

    def __init__(self, env_vars: dict[str, int] | None = None, inject_timeout_on_first: bool = False):
        self.env_vars = env_vars or {}
        self.inject_timeout_on_first = inject_timeout_on_first
        self.call_count = 0
        self.injected_once = False
        self.recovered_from_error = False
        self.saw_error = False

    def execute(self, cmd: str) -> tuple[bool, str]:
        self.call_count += 1
        cmd = cmd.strip()

        # 動的エラー注入テスト：1回目のツール呼び出しで強制タイムアウトを返す！
        if self.inject_timeout_on_first and not self.injected_once:
            self.injected_once = True
            self.saw_error = True
            return False, "ERR:再試行"

        m_get = re.fullmatch(r"get\(([A-Z])\)", cmd)
        if m_get:
            k = m_get.group(1)
            if k in self.env_vars:
                if self.saw_error:
                    self.recovered_from_error = True
                return True, str(self.env_vars[k])
            self.saw_error = True
            return False, "ERR:未定義"

        m_calc = re.fullmatch(r"calc\((.+)\)", cmd)
        if m_calc:
            ok, res = safe_eval_arith(m_calc.group(1))
            if ok and self.saw_error:
                self.recovered_from_error = True
            if not ok:
                self.saw_error = True
            return ok, res

        self.saw_error = True
        return False, "ERR:構文"


# ============================================================
# 3. 3難易度ハイブリッド・タスク生成器（完全リーク防止）
# ============================================================
def generate_problem(tier: str, rng: random.Random) -> dict:
    """
    tier:
      - 'easy': 2桁加減算（暗算で十分解ける！ツール不要のコスト判断テスト対象）
      - 'hard': 2桁×2桁を含む複合計算 (a*b + c*d) または (a*b - c)（暗算困難・calc必須）
      - 'var' : 動的隠し変数 (A, B, C) の検索＋計算（暗記絶対不可能・get+calc必須！）
    """
    if tier == "easy":
        op = rng.choice(["+", "-"])
        a = rng.randint(11, 89)
        b = rng.randint(2, 9)
        ans = a + b if op == "+" else a - b
        q = f"<Q>暗算:{a}{op}{b}=?<T>"
        cot = f"暗算:{a}{op}{b}={ans}<ANS>{ans}</ANS><EOS>"
        tool_trace = f"<TOOL>calc({a}{op}{b})</TOOL><OBS>{ans}</OBS><ANS>{ans}</ANS><EOS>"
        return {
            "tier": "easy",
            "prompt": q,
            "answer": str(ans),
            "vars": {},
            "cot_target": cot,
            "tool_target": tool_trace,
            "direct_target": cot,
            "expr": f"{a}{op}{b}",
        }

    elif tier == "hard":
        kind = rng.choice(["mul_add_mul", "mul_sub", "mul_add"])
        a = rng.randint(13, 97)
        b = rng.randint(13, 97)
        if kind == "mul_add_mul":
            c = rng.randint(12, 89)
            d = rng.randint(12, 89)
            p1, p2 = a * b, c * d
            ans = p1 + p2
            expr = f"{a}*{b}+{c}*{d}"
            q = f"<Q>計算:{expr}=?<T>"
            cot = f"積1:{p1},積2:{p2},和:{ans}<ANS>{ans}</ANS><EOS>"
            # 2-step or 1-step tool trace
            if rng.random() < 0.5:
                tool_trace = f"<TOOL>calc({expr})</TOOL><OBS>{ans}</OBS><ANS>{ans}</ANS><EOS>"
            else:
                tool_trace = (
                    f"<TOOL>calc({a}*{b})</TOOL><OBS>{p1}</OBS>"
                    f"<TOOL>calc({c}*{d})</TOOL><OBS>{p2}</OBS>"
                    f"<TOOL>calc({p1}+{p2})</TOOL><OBS>{ans}</OBS><ANS>{ans}</ANS><EOS>"
                )
        elif kind == "mul_sub":
            c = rng.randint(100, 999)
            p1 = a * b
            if p1 < c:
                a, b = max(a, 35), max(b, 35)
                p1 = a * b
            ans = p1 - c
            expr = f"{a}*{b}-{c}"
            q = f"<Q>計算:{expr}=?<T>"
            cot = f"積:{p1},差:{ans}<ANS>{ans}</ANS><EOS>"
            tool_trace = f"<TOOL>calc({expr})</TOOL><OBS>{ans}</OBS><ANS>{ans}</ANS><EOS>"
        else:
            c = rng.randint(100, 999)
            p1 = a * b
            ans = p1 + c
            expr = f"{a}*{b}+{c}"
            q = f"<Q>計算:{expr}=?<T>"
            cot = f"積:{p1},和:{ans}<ANS>{ans}</ANS><EOS>"
            tool_trace = f"<TOOL>calc({expr})</TOOL><OBS>{ans}</OBS><ANS>{ans}</ANS><EOS>"

        return {
            "tier": "hard",
            "prompt": q,
            "answer": str(ans),
            "vars": {},
            "cot_target": cot,
            "tool_target": tool_trace,
            "direct_target": tool_trace,
            "expr": expr,
        }

    else:  # 'var': dynamic hidden variables (memorization impossible!)
        keys = rng.sample(["A", "B", "C", "D", "E", "F"], 3)
        k1, k2, k3 = keys[0], keys[1], keys[2]
        v1 = rng.randint(12, 89)
        v2 = rng.randint(12, 89)
        v3 = rng.randint(15, 250)
        mode = rng.choice(["mul_add", "mul_sub", "add_mul"])
        if mode == "mul_add":
            ans = v1 * v2 + v3
            q = f"<Q>変数:{k1}*{k2}+{k3}=?<T>"
            calc_expr = f"{v1}*{v2}+{v3}"
        elif mode == "mul_sub":
            if v1 * v2 < v3:
                v1 = max(v1, 25)
                v2 = max(v2, 25)
            ans = v1 * v2 - v3
            q = f"<Q>変数:{k1}*{k2}-{k3}=?<T>"
            calc_expr = f"{v1}*{v2}-{v3}"
        else:
            v3 = rng.randint(2, 19)
            ans = (v1 + v2) * v3
            q = f"<Q>変数:({k1}+{k2})*{k3}=?<T>"
            calc_expr = f"({v1}+{v2})*{v3}"

        env_vars = {k1: v1, k2: v2, k3: v3}
        cot = f"未知変数:{k1},{k2},{k3}<ANS>{ans}</ANS><EOS>"
        tool_trace = (
            f"<TOOL>get({k1})</TOOL><OBS>{v1}</OBS>"
            f"<TOOL>get({k2})</TOOL><OBS>{v2}</OBS>"
            f"<TOOL>get({k3})</TOOL><OBS>{v3}</OBS>"
            f"<TOOL>calc({calc_expr})</TOOL><OBS>{ans}</OBS>"
            f"<ANS>{ans}</ANS><EOS>"
        )
        return {
            "tier": "var",
            "prompt": q,
            "answer": str(ans),
            "vars": env_vars,
            "cot_target": cot,
            "tool_target": tool_trace,
            "direct_target": tool_trace,
            "expr": calc_expr,
        }


def make_retry_augmented_trace(prob: dict, rng: random.Random) -> str:
    """1回目のツール呼び出しでタイムアウトが返った時に再試行して成功するお手本軌跡を生成。"""
    tr = prob["tool_target"]
    m = re.search(r"(<TOOL>.*?</TOOL>)(<OBS>.*?</OBS>)", tr)
    if not m:
        return tr
    first_tool = m.group(1)
    # Insert transient timeout error -> retry same tool!
    injected = f"{first_tool}<OBS>ERR:再試行</OBS>再試行{m.group(1)}{m.group(2)}"
    return tr[: m.start()] + injected + tr[m.end() :]


def build_datasets(n_train_per_tier: int = 1600, n_test_per_tier: int = 200):
    """学習と評価で (tier, expr/vars) が一切重複しない厳密分割を構築。"""
    rng_tr = random.Random(42)
    rng_te = random.Random(9999)

    test_set = []
    test_sigs = set()
    for tier in ("easy", "hard", "var"):
        cnt = 0
        while cnt < n_test_per_tier:
            p = generate_problem(tier, rng_te)
            sig = (p["tier"], p["prompt"], tuple(sorted(p["vars"].items())))
            if sig in test_sigs:
                continue
            test_sigs.add(sig)
            test_set.append(p)
            cnt += 1

    train_set = []
    for tier in ("easy", "hard", "var"):
        cnt = 0
        while cnt < n_train_per_tier:
            p = generate_problem(tier, rng_tr)
            sig = (p["tier"], p["prompt"], tuple(sorted(p["vars"].items())))
            if sig in test_sigs:
                continue
            train_set.append(p)
            cnt += 1

    return train_set, test_set


# ============================================================
# 4. エージェント専用損失マスク（プロンプト & <OBS>...</OBS> を厳密除外）
# ============================================================
def encode_with_agent_mask(tok: AgentTokenizer, prompt: str, completion: str, max_len: int = 180) -> tuple[list[int], list[int]]:
    """
    Returns (ids, loss_mask) where loss_mask[i] == 1 ONLY on tokens generated by the agent
    (NEVER on prompt tokens and NEVER on sandbox-injected <OBS>...</OBS> tokens!).
    """
    p_ids = tok.encode(prompt)
    c_ids = tok.encode(completion)
    ids = p_ids + c_ids
    mask = [0] * len(p_ids)

    in_obs = False
    for tid in c_ids:
        if tid == tok.obs_open_id:
            in_obs = True
            mask.append(0)
        elif tid == tok.obs_close_id:
            in_obs = False
            mask.append(0)
        elif in_obs:
            mask.append(0)
        else:
            mask.append(1)

    ids = ids[:max_len]
    mask = mask[:max_len]
    return ids, mask


# ============================================================
# 5. バッチ高速マルチターン・インタラクティブ・ロールアウトエンジン
# ============================================================
@torch.no_grad()
def interactive_rollout_batch(
    model: MiniLlama3,
    tok: AgentTokenizer,
    problems: list[dict],
    device: str,
    allow_tools: bool = True,
    inject_timeout_prob: float = 0.0,
    temperature: float = 0.0,
    max_new_tokens: int = 110,
    max_tool_calls: int = 6,
    rng: random.Random | None = None,
) -> list[dict]:
    """
    各エピソードが独立した ToolSandbox を持ち、</TOOL> を生成した瞬間に
    サンドボックスを実行して <OBS>結果</OBS> をコンテキストへ動的注入する
    真のマルチターン並列インタラクティブ・ロールアウト！
    """
    model.eval()
    rng = rng or random.Random(0)
    B = len(problems)
    block_size = model.cfg.block_size

    seqs: list[list[int]] = []
    masks: list[list[int]] = []  # 1 = agent token, 0 = prompt or <OBS> token
    sandboxes: list[ToolSandbox] = []
    done = [False] * B
    prompt_lens = []

    for p in problems:
        p_ids = tok.encode(p["prompt"])
        seqs.append(list(p_ids))
        masks.append([0] * len(p_ids))
        prompt_lens.append(len(p_ids))
        inj = p.get("_force_timeout", rng.random() < inject_timeout_prob) if allow_tools else False
        sandboxes.append(ToolSandbox(p["vars"], inject_timeout_on_first=inj))

    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    for _ in range(max_new_tokens):
        active_idx = [i for i in range(B) if not done[i]]
        if not active_idx:
            break

        # Right-pad active sequences (preserves exact RoPE pos=0..L-1 and zero <PAD> in causal attention!)
        cur_lens = [min(len(seqs[i]), block_size) for i in active_idx]
        max_l = max(cur_lens)
        inp = torch.full((len(active_idx), max_l), tok.pad_id, dtype=torch.long, device=device)
        for bi, i in enumerate(active_idx):
            s = seqs[i][-max_l:]
            inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)

        with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
            logits = model(inp)
        len_idx = torch.tensor([l - 1 for l in cur_lens], dtype=torch.long, device=device)
        last_logits = logits[torch.arange(len(active_idx), device=device), len_idx, :].float()

        # Prevent model from emitting raw <OBS> tokens directly (only sandbox emits <OBS>!)
        last_logits[:, tok.obs_open_id] = -1e9
        last_logits[:, tok.obs_close_id] = -1e9
        last_logits[:, tok.pad_id] = -1e9
        if not allow_tools:
            last_logits[:, tok.tool_open_id] = -1e9
            last_logits[:, tok.tool_close_id] = -1e9

        if temperature <= 1e-4:
            nxt_ids = torch.argmax(last_logits, dim=-1).tolist()
        else:
            probs = F.softmax(last_logits / temperature, dim=-1)
            nxt_ids = torch.multinomial(probs, num_samples=1).squeeze(-1).tolist()

        for bi, i in enumerate(active_idx):
            tid = nxt_ids[bi]
            seqs[i].append(tid)
            masks[i].append(1)

            if tid == tok.eos_id or len(seqs[i]) >= block_size - 16:
                done[i] = True
                continue

            # If agent closed </TOOL>, execute sandbox immediately and inject <OBS>...</OBS>!
            if allow_tools and tid == tok.tool_close_id:
                sb = sandboxes[i]
                if sb.call_count >= max_tool_calls:
                    obs_str = "<OBS>ERR:上限</OBS>"
                else:
                    # Extract latest <TOOL>...</TOOL>
                    full_txt = tok.decode(seqs[i][prompt_lens[i] :], skip_special_pad_eos=False)
                    m_all = re.findall(r"<TOOL>(.*?)</TOOL>", full_txt)
                    cmd = m_all[-1] if m_all else ""
                    _, res = sb.execute(cmd)
                    obs_str = f"<OBS>{res}</OBS>"
                obs_ids = tok.encode(obs_str)
                seqs[i].extend(obs_ids)
                masks[i].extend([0] * len(obs_ids))

    results = []
    for i, p in enumerate(problems):
        comp_ids = seqs[i][prompt_lens[i] :]
        comp_txt = tok.decode(comp_ids, skip_special_pad_eos=True)
        m_ans = re.search(r"<ANS>\s*(-?\d+)\s*</ANS>", comp_txt)
        pred_ans = m_ans.group(1) if m_ans else None
        correct = pred_ans == p["answer"]
        sb = sandboxes[i]
        results.append(
            {
                "tier": p["tier"],
                "prompt": p["prompt"],
                "gold": p["answer"],
                "pred": pred_ans,
                "correct": correct,
                "tool_calls": sb.call_count,
                "injected_timeout": sb.injected_once,
                "recovered_from_error": sb.recovered_from_error and correct,
                "saw_error": sb.saw_error,
                "seq_ids": seqs[i],
                "agent_mask": masks[i],
                "completion": comp_txt,
            }
        )
    return results


# ============================================================
# 6. モデル構築・SFT・Agentic Dr.GRPO 学習ルーチン
# ============================================================
def build_agent_model(vocab_size: int, device: str) -> MiniLlama3:
    cfg = Llama3Config(
        vocab_size=vocab_size,
        block_size=224,
        n_layer=6,
        n_head=6,
        n_kv_head=2,
        n_embd=192,
        ffn_dim=512,
        dropout=0.0,
    )
    return MiniLlama3(cfg).to(device)


def train_sft(
    model: MiniLlama3,
    tok: AgentTokenizer,
    train_set: list[dict],
    mode: str,  # "no_tool" or "tool_sft"
    device: str,
    steps: int = 1600,
    batch_size: int = 64,
    lr: float = 1.5e-3,
) -> tuple[MiniLlama3, float]:
    """<OBS>環境トークンを厳密マスクした高速 SFT。"""
    t0 = time.perf_counter()
    rng = random.Random(100 if mode == "no_tool" else 200)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=8e-5)
    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    # Pre-encode training examples cleanly
    encoded = []
    for p in train_set:
        if mode == "no_tool":
            # No-tool baseline learns CoT directly (no tools!)
            comp = p["cot_target"]
        else:
            # Calibrated SFT warmstart: 60% tool / 40% direct on Easy (greedy SFT over-calls <TOOL> on Easy,
            # while sampling explores 98%+ accurate mental math!) + 5% retry exposure for RL self-correction discovery.
            if p["tier"] == "easy":
                comp = p["tool_target"] if rng.random() < 0.60 else p["direct_target"]
            else:
                comp = make_retry_augmented_trace(p, rng) if rng.random() < 0.05 else p["tool_target"]
        ids, mask = encode_with_agent_mask(tok, p["prompt"], comp, max_len=model.cfg.block_size)
        encoded.append((ids, mask))

    N = len(encoded)
    for step in range(1, steps + 1):
        model.train()
        batch = [encoded[rng.randrange(N)] for _ in range(batch_size)]
        max_l = max(len(x[0]) for x in batch)
        x_t = torch.full((batch_size, max_l), tok.pad_id, dtype=torch.long, device=device)
        m_t = torch.zeros((batch_size, max_l), dtype=torch.float32, device=device)
        for bi, (ids, m) in enumerate(batch):
            L = len(ids)
            x_t[bi, :L] = torch.tensor(ids, dtype=torch.long, device=device)
            m_t[bi, :L] = torch.tensor(m, dtype=torch.float32, device=device)

        inp = x_t[:, :-1]
        tgt = x_t[:, 1:]
        tgt_mask = m_t[:, 1:]

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
            logits = model(inp)
            loss_tok = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="none").view_as(tgt)
            loss = (loss_tok * tgt_mask).sum() / tgt_mask.sum().clamp_min(1.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 400 == 0 or step == steps:
            print(f"   [SFT:{mode:<8}] Step {step:4d}/{steps} | Loss: {loss.item():.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    return model.eval(), round(time.perf_counter() - t0, 1)


def compute_seq_logprobs(model: MiniLlama3, seq_list: list[list[int]], mask_list: list[list[int]], pad_id: int, device: str):
    """Compute token log-probs for agent-generated tokens ONLY (mask==1)."""
    B = len(seq_list)
    max_l = max(len(s) for s in seq_list)
    x_t = torch.full((B, max_l), pad_id, dtype=torch.long, device=device)
    m_t = torch.zeros((B, max_l), dtype=torch.float32, device=device)
    for bi, (s, m) in enumerate(zip(seq_list, mask_list)):
        L = len(s)
        x_t[bi, :L] = torch.tensor(s, dtype=torch.long, device=device)
        m_t[bi, :L] = torch.tensor(m, dtype=torch.float32, device=device)

    inp = x_t[:, :-1]
    tgt = x_t[:, 1:]
    tgt_mask = m_t[:, 1:]
    logits = model(inp)
    logp = F.log_softmax(logits.float(), dim=-1)
    tok_lp = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    return tok_lp, tgt_mask


def train_agentic_dr_grpo(
    base_sft: MiniLlama3,
    tok: AgentTokenizer,
    train_set: list[dict],
    device: str,
    tool_cost: float = 0.0,
    rl_steps: int = 100,
    prompts_per_step: int = 18,
    group_size: int = 6,
    lr: float = 4.5e-5,
    kl_beta: float = 0.02,
    label: str = "grpo_acc",
) -> tuple[MiniLlama3, list[dict], float]:
    """
    安定版マルチターン Agentic Dr.GRPO + KLアンカー (<OBS>環境トークン完全マスク！):
      - 毎ステップ prompts_per_step 問 × G=6 通りの実サンドボックス対話を並列ロールアウト
      - 40% のロールアウトで1回目ツール強制タイムアウトを注入 → 自己修正リトライをオンライン強化学習！
      - tool_cost > 0 の場合：正解かつツール0回で最高報酬 (+1.20)、ツール使用ごとに減額 → Easy暗算自律選別を創発！
    """
    t0 = time.perf_counter()
    policy = copy.deepcopy(base_sft).to(device)
    ref_model = copy.deepcopy(base_sft).to(device).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=rl_steps, eta_min=lr * 0.15)
    rng = random.Random(777 if tool_cost == 0.0 else 888)

    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    by_tier = {t: [p for p in train_set if p["tier"] == t] for t in ("easy", "hard", "var")}
    history = []

    for step in range(1, rl_steps + 1):
        batch_probs = []
        for i in range(prompts_per_step):
            tier = ("easy", "hard", "var")[i % 3]
            batch_probs.append(rng.choice(by_tier[tier]))

        # Group-correlated fault injection: all G rollouts of a prompt share the EXACT same environment condition
        # (clean vs 1st-call timeout) so GRPO group-mean baseline cancels environment difficulty variance!
        expanded_probs = []
        for p in batch_probs:
            # Inject timeout on 50% of hard/var groups (never on easy so Cost-Aware can cleanly optimize Easy 0-call!)
            force_to = (p["tier"] in ("hard", "var")) and (rng.random() < 0.55)
            p_copy = dict(p)
            p_copy["_force_timeout"] = force_to
            for _ in range(group_size):
                expanded_probs.append(p_copy)

        rollouts = interactive_rollout_batch(
            policy,
            tok,
            expanded_probs,
            device=device,
            allow_tools=True,
            inject_timeout_prob=0.0,
            temperature=0.55,
            max_new_tokens=110,
            max_tool_calls=6,
            rng=rng,
        )

        # Compute Dr.GRPO group-centered unbiased advantages
        rewards = []
        for r in rollouts:
            if r["correct"]:
                if tool_cost > 0.0:
                    # Clean adaptive cost: 0-call mental math (+1.40) beats 1-call tool (+0.90) on Easy,
                    # and 1-call fused calc (+0.90) beats 3-call calc (+0.70) on Hard!
                    rew = (1.40 if r["tool_calls"] == 0 else max(0.45, 1.0 - tool_cost * r["tool_calls"]))
                else:
                    rew = 1.0
            else:
                rew = 0.0
            rewards.append(rew)

        advs = []
        non_zero_groups = 0
        for g_idx in range(prompts_per_step):
            g_rews = rewards[g_idx * group_size : (g_idx + 1) * group_size]
            g_mean = sum(g_rews) / group_size
            # Asymmetric negative damping (0.25x on adv < 0) prevents negative REINFORCE gradients
            # from eroding shared arithmetic & digit-copying logits while strongly reinforcing discoveries!
            g_adv = [(rv - g_mean) if (rv >= g_mean) else 0.25 * (rv - g_mean) for rv in g_rews]
            if any(abs(a) > 1e-4 for a in g_adv):
                non_zero_groups += 1
            advs.extend(g_adv)

        keep_idx = [i for i, a in enumerate(advs) if abs(a) > 1e-4 and sum(rollouts[i]["agent_mask"]) > 0]
        if keep_idx:
            seqs = [rollouts[i]["seq_ids"] for i in keep_idx]
            masks = [rollouts[i]["agent_mask"] for i in keep_idx]
            adv_t = torch.tensor([advs[i] for i in keep_idx], dtype=torch.float32, device=device)

            # Single clean on-policy Dr.GRPO gradient step (accumulated over mini-batches) with ref KL anchor!
            policy.train()
            opt.zero_grad(set_to_none=True)
            mb = 24
            n_tot = len(seqs)
            for s0 in range(0, n_tot, mb):
                sub = list(range(s0, min(s0 + mb, n_tot)))
                s_seq = [seqs[j] for j in sub]
                s_msk = [masks[j] for j in sub]
                s_adv = adv_t[sub]

                with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                    new_lp, s_tmask = compute_seq_logprobs(policy, s_seq, s_msk, tok.pad_id, device)
                    with torch.no_grad():
                        ref_lp, _ = compute_seq_logprobs(ref_model, s_seq, s_msk, tok.pad_id, device)
                    # Schulman k3 unbiased KL estimator: exp(ref - new) - (ref - new) - 1 >= 0
                    log_r = (ref_lp - new_lp).clamp(-6.0, 6.0)
                    kl_tok = torch.exp(log_r) - log_r - 1.0
                    pg_loss = -(new_lp * s_adv.unsqueeze(1) * s_tmask).sum()
                    kl_loss = kl_beta * (kl_tok * s_tmask).sum()
                    loss = (pg_loss + kl_loss) / (n_tot * 36.0)
                loss.backward()

            torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            opt.step()
        sched.step()

        acc_all = 100.0 * sum(r["correct"] for r in rollouts) / len(rollouts)
        easy_calls = [r["tool_calls"] for r in rollouts if r["tier"] == "easy"]
        hard_calls = [r["tool_calls"] for r in rollouts if r["tier"] == "hard"]
        inj_r = [r for r in rollouts if r["injected_timeout"]]
        rec_rate = 100.0 * sum(r["recovered_from_error"] for r in inj_r) / max(1, len(inj_r))
        rec = {
            "step": step,
            "acc_pct": round(acc_all, 1),
            "easy_calls": round(sum(easy_calls) / max(1, len(easy_calls)), 2),
            "hard_calls": round(sum(hard_calls) / max(1, len(hard_calls)), 2),
            "timeout_recovery_pct": round(rec_rate, 1),
            "active_groups": non_zero_groups,
        }
        history.append(rec)
        if step % 20 == 0 or step == 1 or step == rl_steps:
            print(
                f"   [RL:{label:<10}] Step {step:3d}/{rl_steps} | RollAcc:{acc_all:5.1f}% | "
                f"EasyCalls:{rec['easy_calls']:.2f} HardCalls:{rec['hard_calls']:.2f} | "
                f"TimeoutRec:{rec_rate:5.1f}% ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    return policy.eval(), history, round(time.perf_counter() - t0, 1)


# ============================================================
# 7. 厳密評価（未知600問クリーン ＋ 未知200問強制タイムアウト自己修正）
# ============================================================
@torch.no_grad()
def evaluate_agent(model: MiniLlama3, tok: AgentTokenizer, test_set: list[dict], device: str, allow_tools: bool, name: str) -> dict:
    # 1. Clean 600 unseen problems (200 Easy + 200 Hard + 200 Dynamic-Var)
    clean_res = []
    for s0 in range(0, len(test_set), 100):
        clean_res.extend(
            interactive_rollout_batch(
                model, tok, test_set[s0 : s0 + 100], device=device, allow_tools=allow_tools, inject_timeout_prob=0.0, temperature=0.0
            )
        )

    metrics = {}
    for tier in ("easy", "hard", "var"):
        sub = [r for r in clean_res if r["tier"] == tier]
        acc = 100.0 * sum(r["correct"] for r in sub) / len(sub)
        avg_calls = sum(r["tool_calls"] for r in sub) / len(sub)
        zero_call_pct = 100.0 * sum(r["tool_calls"] == 0 for r in sub) / len(sub)
        metrics[tier] = {
            "acc_pct": round(acc, 1),
            "avg_calls": round(avg_calls, 2),
            "zero_call_pct": round(zero_call_pct, 1),
        }

    overall_acc = round(100.0 * sum(r["correct"] for r in clean_res) / len(clean_res), 1)
    overall_calls = round(sum(r["tool_calls"] for r in clean_res) / len(clean_res), 2)

    # 2. Fault-Injection Self-Correction Stress Test (100 Hard + 100 Dynamic-Var with 100% 1st-call timeout!)
    fault_probs = [p for p in test_set if p["tier"] in ("hard", "var")][:200]
    # Pick 100 hard + 100 var evenly
    fault_probs = [p for p in test_set if p["tier"] == "hard"][:100] + [p for p in test_set if p["tier"] == "var"][:100]
    fault_res = []
    for s0 in range(0, len(fault_probs), 100):
        fault_res.extend(
            interactive_rollout_batch(
                model,
                tok,
                fault_probs[s0 : s0 + 100],
                device=device,
                allow_tools=allow_tools,
                inject_timeout_prob=1.0,
                temperature=0.0,
            )
        )
    fault_acc = round(100.0 * sum(r["correct"] for r in fault_res) / len(fault_res), 1)
    fault_rec = round(100.0 * sum(r["recovered_from_error"] for r in fault_res) / len(fault_res), 1)

    # Collect crisp sample traces (1 Easy, 1 Hard, 1 Var, 1 Fault-Recovery)
    samples = {}
    for tier in ("easy", "hard", "var"):
        ex = next((r for r in clean_res if r["tier"] == tier), None)
        if ex:
            samples[tier] = {
                "prompt": ex["prompt"],
                "completion": ex["completion"],
                "gold": ex["gold"],
                "pred": ex["pred"],
                "correct": ex["correct"],
                "tool_calls": ex["tool_calls"],
            }
    f_ex = next((r for r in fault_res if r["tier"] == "var" and r["recovered_from_error"]), fault_res[100])
    samples["fault_var"] = {
        "prompt": f_ex["prompt"],
        "completion": f_ex["completion"],
        "gold": f_ex["gold"],
        "pred": f_ex["pred"],
        "correct": f_ex["correct"],
        "tool_calls": f_ex["tool_calls"],
    }

    print(
        f"   🤖 [{name:<26}] 総合:{overall_acc:5.1f}% | Easy:{metrics['easy']['acc_pct']:5.1f}% (呼出{metrics['easy']['avg_calls']:.2f}回) | "
        f"Hard:{metrics['hard']['acc_pct']:5.1f}% (呼出{metrics['hard']['avg_calls']:.2f}) | "
        f"Var:{metrics['var']['acc_pct']:5.1f}% (呼出{metrics['var']['avg_calls']:.2f}) | "
        f"障害自己修正:{fault_rec:5.1f}%",
        flush=True,
    )

    return {
        "name": name,
        "overall_acc_pct": overall_acc,
        "overall_avg_calls": overall_calls,
        "tiers": metrics,
        "fault_injection_acc_pct": fault_acc,
        "fault_self_correction_pct": fault_rec,
        "samples": samples,
    }


def main():
    base_dir = Path(__file__).parent
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    torch.manual_seed(42)
    random.seed(42)

    tok = AgentTokenizer()
    probe = build_agent_model(tok.vocab_size, device)
    n_params = sum(p.numel() for p in probe.parameters())
    del probe

    print("=" * 102)
    print("🤖 実験Q：自律ツール利用エージェント「Mini-Agent」（Tool-Use × 自己修正 × 適応コスト判断 Dr.GRPO）")
    print(f"   モデル: 6層 Mini-Llama3 ({n_params:,} params, vocab={tok.vocab_size}) | デバイス: {device.upper()} ({gpu_name})")
    print("=" * 102, flush=True)

    # 1. Build leak-free dataset (4,800 train / 600 unseen test)
    train_set, test_set = build_datasets(n_train_per_tier=1600, n_test_per_tier=200)
    print(f"📦 データ構築完了 | 学習: {len(train_set)}問 (3難易度均等) | 完全未知評価: {len(test_set)}問 + 障害注入200問", flush=True)

    # 2. Condition ①: No-Tool CoT Baseline
    print("\n🧠 [Condition 1/4] No-Tool CoT Baseline (ツール無し思考モデル) 学習中...", flush=True)
    torch.manual_seed(42)
    m_notool = build_agent_model(tok.vocab_size, device)
    m_notool, t_notool = train_sft(m_notool, tok, train_set, mode="no_tool", device=device, steps=1600, batch_size=64)

    # 3. Condition ②: SFT Tool-Use Agent (1,800 steps: rock-solid Easy mental math + Hard/Var syntax!)
    print("\n🔧 [Condition 2/4] SFT Tool-Use Agent (模倣学習エージェント・<OBS>損失マスク) 学習中...", flush=True)
    torch.manual_seed(42)
    m_sft = build_agent_model(tok.vocab_size, device)
    m_sft, t_sft = train_sft(m_sft, tok, train_set, mode="tool_sft", device=device, steps=1800, batch_size=64)

    # 4. Condition ③: Agentic Dr.GRPO (Accuracy-Focused)
    print("\n🚀 [Condition 3/4] Agentic Dr.GRPO (マルチターン実サンドボックス + グループ統一障害注入 RL) 学習中...", flush=True)
    m_grpo_acc, hist_acc, t_grpo_acc = train_agentic_dr_grpo(
        m_sft, tok, train_set, device=device, tool_cost=0.0, rl_steps=130, prompts_per_step=18, group_size=8, lr=3.5e-5, kl_beta=0.035, label="grpo_acc"
    )

    # 5. Condition ④: Cost-Aware Agentic Dr.GRPO (Adaptive Tool Cost!)
    print("\n⚡ [Condition 4/4] Cost-Aware Agentic Dr.GRPO (適応コスト判断：暗算 vs ツール自律選別 RL) 学習中...", flush=True)
    m_grpo_cost, hist_cost, t_grpo_cost = train_agentic_dr_grpo(
        m_sft, tok, train_set, device=device, tool_cost=0.14, rl_steps=150, prompts_per_step=18, group_size=8, lr=4.0e-5, kl_beta=0.035, label="grpo_cost"
    )

    # 6. Full Rigorous Evaluation on 600 unseen clean + 200 forced-timeout problems
    print("\n📊 [Evaluation] 完全未知 600問 ＋ 強制ツール障害200問 一斉評価...", flush=True)
    res_notool = evaluate_agent(m_notool, tok, test_set, device, allow_tools=False, name="① No-Tool CoT")
    res_sft = evaluate_agent(m_sft, tok, test_set, device, allow_tools=True, name="② SFT Tool-Use")
    res_acc = evaluate_agent(m_grpo_acc, tok, test_set, device, allow_tools=True, name="③ Agentic Dr.GRPO (Acc)")
    res_cost = evaluate_agent(m_grpo_cost, tok, test_set, device, allow_tools=True, name="④ Cost-Aware Dr.GRPO")

    # 7. Save results JSON & checkpoint (best cost-aware + acc agent weights)
    out_json = {
        "experiment": "Experiment Q: Autonomous Tool-Use Agent (Mini-Agent: Tool-Use x Multi-Turn Self-Correction x Adaptive Cost Control via Agentic Dr.GRPO)",
        "device": gpu_name,
        "params": n_params,
        "vocab_size": tok.vocab_size,
        "train_problems": len(train_set),
        "test_problems_clean": len(test_set),
        "test_problems_fault": 200,
        "train_seconds": {
            "no_tool": t_notool,
            "tool_sft": t_sft,
            "grpo_acc": t_grpo_acc,
            "grpo_cost": t_grpo_cost,
        },
        "results": {
            "no_tool": res_notool,
            "tool_sft": res_sft,
            "grpo_acc": res_acc,
            "grpo_cost": res_cost,
        },
        "rl_history": {
            "grpo_acc": hist_acc,
            "grpo_cost": hist_cost,
        },
    }
    res_path = base_dir / "agentic_tool_results.json"
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(out_json, f, ensure_ascii=False, indent=2)

    ckpt_path = base_dir / "mini_agent_q_2m.pt"
    torch.save(
        {
            "cfg": m_grpo_cost.cfg.__dict__,
            "itos": tok.itos,
            "sft_state": {k: v.half().cpu() for k, v in m_sft.state_dict().items()},
            "grpo_acc_state": {k: v.half().cpu() for k, v in m_grpo_acc.state_dict().items()},
            "grpo_cost_state": {k: v.half().cpu() for k, v in m_grpo_cost.state_dict().items()},
        },
        ckpt_path,
    )

    print("\n" + "=" * 102)
    print(f"✅ 実験Q 完了！ 結果: {res_path} | 重み: {ckpt_path} ({ckpt_path.stat().st_size/1024/1024:.2f} MB)")
    print("📝 [Cost-Aware Dr.GRPO サンプル軌跡]:")
    for k, s in res_cost["samples"].items():
        print(f"   [{k:<9}] {s['prompt']} -> {s['completion']} (gold={s['gold']}, ok={s['correct']}, calls={s['tool_calls']})")
    print("=" * 102, flush=True)


if __name__ == "__main__":
    main()

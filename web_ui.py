import json
import math
import re
import time
import warnings
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
import torch
import torch.nn as nn
import torch.nn.functional as F

from distill_experiment import GPTConfig, MiniGPT as FastMiniGPT
from reasoning_rsi import (
    ALL_CHARS as REASON_CHARS,
    ITOS as REASON_ITOS,
    STOP_CHAR as REASON_STOP_CHAR,
    STOP_ID as REASON_STOP_ID,
    count_carries_or_borrows,
    encode as reason_encode,
    verify_generation,
)

# ==========================================
# ハイパーパラメータ設定
# ==========================================
BATCH_SIZE = 32
BLOCK_SIZE = 96
N_EMBD = 128
N_HEAD = 4
N_LAYER = 4
DROPOUT = 0.05
LEARNING_RATE = 2e-3
STOP_CHAR = "◁"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

base_dir = Path(__file__).parent
data_path = base_dir / "chat_data.txt"
model_path = base_dir / "chat_model.pt"
reasoning_model_path = base_dir / "reasoning_rsi_model.pt"


# ==========================================
# チャット用 Transformer モデル定義
# ==========================================
class CausalSelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.c_attn = nn.Linear(N_EMBD, 3 * N_EMBD)
        self.c_proj = nn.Linear(N_EMBD, N_EMBD)
        self.dropout = nn.Dropout(DROPOUT)
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(BLOCK_SIZE, BLOCK_SIZE)).view(1, 1, BLOCK_SIZE, BLOCK_SIZE),
        )

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(N_EMBD, dim=2)
        head_dim = C // N_HEAD
        q = q.view(B, T, N_HEAD, head_dim).transpose(1, 2)
        k = k.view(B, T, N_HEAD, head_dim).transpose(1, 2)
        v = v.view(B, T, N_HEAD, head_dim).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(head_dim))
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.dropout(att)

        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class TransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(N_EMBD)
        self.attn = CausalSelfAttention()
        self.ln2 = nn.LayerNorm(N_EMBD)
        self.mlp = nn.Sequential(
            nn.Linear(N_EMBD, 4 * N_EMBD),
            nn.GELU(),
            nn.Linear(4 * N_EMBD, N_EMBD),
            nn.Dropout(DROPOUT),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class ChatMiniGPT(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.token_embedding = nn.Embedding(vocab_size, N_EMBD)
        self.position_embedding = nn.Embedding(BLOCK_SIZE, N_EMBD)
        self.blocks = nn.Sequential(*[TransformerBlock() for _ in range(N_LAYER)])
        self.ln_f = nn.LayerNorm(N_EMBD)
        self.lm_head = nn.Linear(N_EMBD, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding(idx)
        pos_emb = self.position_embedding(torch.arange(T, device=idx.device))
        x = self.ln_f(self.blocks(tok_emb + pos_emb))
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, self.vocab_size), targets.view(-1))
        return logits, loss


# ==========================================
# チャット用エンジン
# ==========================================
class MiniLLMEngine:
    def __init__(self):
        self.stoi = {}
        self.itos = {}
        self.vocab_size = 0
        self.stop_token_id = 0
        self.model = None
        self.load_or_init()

    def build_vocab(self, text: str):
        if STOP_CHAR not in text:
            text += STOP_CHAR
        chars = sorted(list(set(text)))
        self.vocab_size = len(chars)
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}
        self.stop_token_id = self.stoi[STOP_CHAR]

    def encode(self, s: str) -> list[int]:
        return [self.stoi[c] for c in s if c in self.stoi]

    def decode(self, ids: list[int]) -> str:
        return "".join([self.itos[i] for i in ids if i in self.itos])

    def load_or_init(self):
        text = data_path.read_text(encoding="utf-8")
        self.build_vocab(text)
        self.model = ChatMiniGPT(self.vocab_size).to(DEVICE)
        if model_path.exists():
            try:
                state = torch.load(model_path, map_location=DEVICE, weights_only=True)
                self.model.load_state_dict(state)
                print(f"チャットモデル ({model_path.name}) を {DEVICE.upper()} に読み込みました。")
                return
            except Exception:
                pass
        print("初期チャットモデルの学習を実行します...")
        self.train_model(steps=800)

    def train_model(self, steps: int = 800) -> dict:
        text = data_path.read_text(encoding="utf-8")
        self.build_vocab(text)
        self.model = ChatMiniGPT(self.vocab_size).to(DEVICE)
        data = torch.tensor(self.encode(text), dtype=torch.long, device=DEVICE)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=LEARNING_RATE)
        history = []
        self.model.train()
        for step in range(1, steps + 1):
            ix = torch.randint(len(data) - BLOCK_SIZE, (BATCH_SIZE,), device=DEVICE)
            xb = torch.stack([data[i : i + BLOCK_SIZE] for i in ix])
            yb = torch.stack([data[i + 1 : i + BLOCK_SIZE + 1] for i in ix])
            _, loss = self.model(xb, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if step == 1 or step % 200 == 0 or step == steps:
                history.append({"step": step, "loss": round(loss.item(), 4)})

        torch.save(self.model.state_dict(), model_path)
        return {"vocab_size": self.vocab_size, "history": history}

    @torch.no_grad()
    def chat(self, user_input: str, temperature: float = 0.3, max_new_tokens: int = 80) -> dict:
        self.model.eval()
        prompt = f"ユーザー: {user_input}\nAI: "
        encoded_prompt = self.encode(prompt)
        unknown_chars = [c for c in user_input if c not in self.stoi]

        idx = torch.tensor([encoded_prompt], dtype=torch.long, device=DEVICE)
        generated_ids = []
        first_token_candidates = []

        temp = max(0.05, float(temperature))
        for step_idx in range(max_new_tokens):
            idx_cond = idx[:, -BLOCK_SIZE:]
            logits, _ = self.model(idx_cond)
            next_logits = logits[:, -1, :] / temp
            probs = F.softmax(next_logits, dim=-1)

            if step_idx == 0:
                top_probs, top_indices = torch.topk(probs[0], k=min(5, self.vocab_size))
                for p, tid in zip(top_probs.tolist(), top_indices.tolist()):
                    ch = self.itos[tid]
                    label = "[終了記号]" if ch == STOP_CHAR else ("\\n" if ch == "\n" else ch)
                    first_token_candidates.append({"char": label, "prob": round(p * 100, 1)})

            next_id = torch.multinomial(probs, num_samples=1)
            token_id = next_id.item()
            if token_id == self.stop_token_id:
                break
            generated_ids.append(token_id)
            idx = torch.cat((idx, next_id), dim=1)

        return {
            "reply": self.decode(generated_ids).strip(),
            "unknown_chars": unknown_chars,
            "first_candidates": first_token_candidates,
        }


# ==========================================
# テーマC：思考型RSI（3桁加減算）リアルタイム推論エンジン
# ==========================================
class ReasoningEngine:
    def __init__(self):
        self.model = None
        self.available = False
        self.load()

    def load(self):
        if not reasoning_model_path.exists():
            print("⚠️ reasoning_rsi_model.pt が見つかりません（python reasoning_rsi.py で作成できます）。")
            return
        cfg = GPTConfig(vocab_size=len(REASON_CHARS), block_size=96, n_embd=128, n_head=4, n_layer=4, dropout=0.05)
        self.model = FastMiniGPT(cfg).to(DEVICE)
        state = torch.load(reasoning_model_path, map_location=DEVICE, weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()
        self.available = True
        print(f"思考型RSIモデル ({reasoning_model_path.name}) を {DEVICE.upper()} に読み込みました。")

    @staticmethod
    def parse_expression(expr: str) -> tuple[int, int, str] | None:
        cleaned = expr.replace(" ", "").replace("＋", "+").replace("－", "-").replace("−", "-")
        m = re.fullmatch(r"(\d{3})([+-])(\d{3})", cleaned)
        if not m:
            return None
        a, op, b = int(m.group(1)), m.group(2), int(m.group(3))
        if op == "-" and a < b:
            return None
        return a, b, op

    @torch.no_grad()
    def stream_solve(self, a: int, b: int, op: str, temperature: float = 0.0, delay_ms: int = 35):
        """1文字ずつリアルタイムに推論し、トークンと確信度(確率)を逐次yieldする"""
        prompt = f"問:{a}{op}{b}="
        expected = a + b if op == "+" else a - b
        difficulty = count_carries_or_borrows(a, b, op)
        yield {
            "type": "start",
            "prompt": prompt,
            "expected": expected,
            "difficulty": difficulty,
        }

        if not self.available:
            yield {"type": "error", "message": "reasoning_rsi_model.pt が読み込まれていません。"}
            return

        idx = torch.tensor([reason_encode(prompt)], dtype=torch.long, device=DEVICE)
        full_output = prompt
        token_confs = []

        for _ in range(74):
            idx_cond = idx[:, -self.model.cfg.block_size :]
            logits = self.model(idx_cond)[:, -1, :]
            probs = F.softmax(logits.float() / max(0.05, temperature) if temperature > 0 else logits.float(), dim=-1)

            if temperature <= 0.0:
                next_id = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                next_id = torch.multinomial(probs, num_samples=1)

            tid = next_id.item()
            ch = REASON_ITOS[tid]
            conf = round(probs[0, tid].item() * 100.0, 1)

            top_p, top_i = torch.topk(probs[0], k=3)
            top3 = [{"char": REASON_ITOS[i], "prob": round(p * 100.0, 1)} for p, i in zip(top_p.tolist(), top_i.tolist())]

            full_output += ch
            idx = torch.cat((idx, next_id), dim=1)

            if tid == REASON_STOP_ID:
                break

            token_confs.append(conf)
            yield {"type": "token", "char": ch, "prob": conf, "top3": top3}
            if delay_ms > 0:
                time.sleep(delay_ms / 1000.0)

        is_correct = verify_generation(full_output, expected, require_cot=True)
        m_ans = re.search(r"答:(\d+)", full_output)
        predicted_ans = int(m_ans.group(1)) if m_ans else None
        avg_conf = round(sum(token_confs) / max(1, len(token_confs)), 1)

        yield {
            "type": "done",
            "full_output": full_output,
            "expected": expected,
            "predicted": predicted_ans,
            "correct": is_correct,
            "avg_confidence": avg_conf,
        }


engine = MiniLLMEngine()
reasoning_engine = ReasoningEngine()

# ==========================================
# ブラウザ用 HTML / CSS / JS（チャット + 思考型RSI 2モード統合UI）
# ==========================================
HTML_PAGE = """<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>自作ミニGPT &amp; 思考型RSI ローカルWeb UI</title>
<style>
  :root {
    --bg: #0f172a;
    --panel: #1e293b;
    --border: #334155;
    --accent: #38bdf8;
    --accent-hover: #0284c7;
    --purple: #a78bfa;
    --green: #4ade80;
    --red: #f87171;
    --amber: #fbbf24;
    --text: #f8fafc;
    --subtext: #94a3b8;
    --user-msg: #0284c7;
    --ai-msg: #334155;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: "Segoe UI", "Hiragino Sans", "Meiryo", sans-serif;
    background: var(--bg);
    color: var(--text);
    height: 100vh;
    display: flex;
    flex-direction: column;
  }
  header {
    padding: 12px 24px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
  }
  header h1 { font-size: 1.15rem; display: flex; align-items: center; gap: 8px; }
  .tabs { display: flex; gap: 8px; }
  .tab-btn {
    padding: 8px 16px;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: var(--bg);
    color: var(--subtext);
    font-weight: 700;
    font-size: 0.88rem;
    cursor: pointer;
    transition: 0.15s;
  }
  .tab-btn:hover { color: var(--text); border-color: var(--accent); }
  .tab-btn.active {
    background: var(--accent);
    color: #0f172a;
    border-color: var(--accent);
  }
  .badge {
    font-size: 0.76rem;
    background: rgba(56, 189, 248, 0.15);
    color: var(--accent);
    padding: 4px 10px;
    border-radius: 999px;
    border: 1px solid rgba(56, 189, 248, 0.3);
  }
  .view-container { flex: 1; display: none; overflow: hidden; }
  .view-container.active { display: grid; }

  /* タブ1：チャットビュー */
  #chatView { grid-template-columns: 1fr 420px; }
  .chat-section {
    display: flex;
    flex-direction: column;
    border-right: 1px solid var(--border);
    overflow: hidden;
  }
  .chat-log {
    flex: 1;
    padding: 20px;
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .msg-row { display: flex; flex-direction: column; max-width: 80%; }
  .msg-row.user { align-self: flex-end; align-items: flex-end; }
  .msg-row.ai { align-self: flex-start; align-items: flex-start; }
  .msg-label { font-size: 0.75rem; color: var(--subtext); margin-bottom: 4px; }
  .msg-bubble {
    padding: 12px 16px;
    border-radius: 14px;
    line-height: 1.5;
    font-size: 0.95rem;
    white-space: pre-wrap;
  }
  .msg-row.user .msg-bubble { background: var(--user-msg); color: #fff; border-bottom-right-radius: 4px; }
  .msg-row.ai .msg-bubble { background: var(--ai-msg); color: var(--text); border-bottom-left-radius: 4px; }
  .msg-meta {
    margin-top: 6px;
    font-size: 0.75rem;
    color: var(--subtext);
    background: rgba(255,255,255,0.04);
    padding: 6px 10px;
    border-radius: 8px;
  }
  .chips {
    padding: 10px 20px;
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    border-top: 1px solid var(--border);
    background: rgba(30, 41, 59, 0.5);
  }
  .chip {
    font-size: 0.8rem;
    background: var(--panel);
    color: var(--accent);
    border: 1px solid var(--border);
    padding: 5px 12px;
    border-radius: 999px;
    cursor: pointer;
    transition: 0.15s;
  }
  .chip:hover { background: var(--border); }
  .input-bar {
    padding: 14px 20px;
    background: var(--panel);
    border-top: 1px solid var(--border);
    display: flex;
    gap: 10px;
  }
  input[type="text"], input[type="number"], select {
    padding: 11px 14px;
    border-radius: 10px;
    border: 1px solid var(--border);
    background: var(--bg);
    color: var(--text);
    font-size: 0.95rem;
    outline: none;
  }
  .input-bar input { flex: 1; }
  input:focus, select:focus { border-color: var(--accent); }
  button.primary {
    padding: 10px 18px;
    border-radius: 10px;
    border: none;
    background: var(--accent);
    color: #0f172a;
    font-weight: 700;
    cursor: pointer;
    transition: 0.15s;
  }
  button.primary:hover { background: var(--accent-hover); color: #fff; }
  button.secondary {
    padding: 10px 14px;
    border-radius: 10px;
    border: 1px solid var(--border);
    background: var(--panel);
    color: var(--text);
    font-weight: 600;
    cursor: pointer;
  }
  button.secondary:hover { border-color: var(--purple); color: var(--purple); }
  button:disabled { opacity: 0.5; cursor: not-allowed; }
  .side-panel {
    background: var(--panel);
    padding: 18px;
    display: flex;
    flex-direction: column;
    gap: 14px;
    overflow-y: auto;
  }
  .card {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .card h2 { font-size: 0.95rem; color: var(--accent); }
  .card p { font-size: 0.8rem; color: var(--subtext); line-height: 1.45; }
  .slider-row { display: flex; justify-content: space-between; align-items: center; font-size: 0.85rem; }
  textarea {
    width: 100%;
    height: 220px;
    background: #0b1120;
    color: #e2e8f0;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px;
    font-family: Consolas, monospace;
    font-size: 0.82rem;
    line-height: 1.5;
    resize: vertical;
  }
  .status-box { font-size: 0.8rem; color: var(--green); min-height: 1.2em; white-space: pre-line; }

  /* タブ2：思考型RSI（リアルタイム<思考>ビュー） */
  #reasonView { grid-template-columns: 1fr 390px; }
  .reason-main {
    padding: 24px;
    display: flex;
    flex-direction: column;
    gap: 18px;
    overflow-y: auto;
    border-right: 1px solid var(--border);
  }
  .calc-input-box {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 18px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  .calc-row {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }
  .calc-row input[type="number"] {
    width: 110px;
    font-size: 1.25rem;
    font-weight: 700;
    text-align: center;
    font-family: Consolas, monospace;
  }
  .calc-row select {
    font-size: 1.25rem;
    font-weight: 700;
    width: 68px;
    text-align: center;
  }
  .thinking-stage {
    background: #0b1120;
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 20px;
    display: flex;
    flex-direction: column;
    gap: 14px;
    min-height: 260px;
  }
  .stage-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid var(--border);
    padding-bottom: 10px;
  }
  .phase-pill {
    font-size: 0.82rem;
    font-weight: 700;
    padding: 4px 12px;
    border-radius: 999px;
    background: rgba(167, 139, 250, 0.15);
    color: var(--purple);
    border: 1px solid rgba(167, 139, 250, 0.35);
  }
  .cot-box {
    background: rgba(167, 139, 250, 0.08);
    border-left: 4px solid var(--purple);
    border-radius: 8px;
    padding: 14px 16px;
    font-family: Consolas, "Meiryo", monospace;
    font-size: 1.05rem;
    line-height: 1.8;
    min-height: 84px;
    color: #e9d5ff;
    white-space: pre-wrap;
    word-break: break-all;
  }
  .cursor {
    display: inline-block;
    width: 9px;
    height: 1.1em;
    background: var(--purple);
    vertical-align: middle;
    animation: blink 0.7s infinite;
    margin-left: 2px;
  }
  @keyframes blink { 0%, 50% { opacity: 1; } 51%, 100% { opacity: 0; } }
  .answer-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: var(--panel);
    border-radius: 10px;
    padding: 14px 18px;
  }
  .answer-val { font-size: 1.5rem; font-weight: 800; font-family: Consolas, monospace; color: var(--accent); }
  .verdict-badge {
    font-size: 0.95rem;
    font-weight: 800;
    padding: 6px 14px;
    border-radius: 999px;
  }
  .verdict-ok { background: rgba(74, 222, 128, 0.16); color: var(--green); border: 1px solid var(--green); }
  .verdict-ng { background: rgba(248, 113, 113, 0.16); color: var(--red); border: 1px solid var(--red); }
  .live-prob-box {
    font-size: 0.82rem;
    color: var(--subtext);
    display: flex;
    gap: 14px;
    flex-wrap: wrap;
    align-items: center;
  }
  .prob-tag {
    background: var(--panel);
    border: 1px solid var(--border);
    padding: 3px 9px;
    border-radius: 6px;
    font-family: Consolas, monospace;
    color: var(--text);
  }
  .history-list {
    display: flex;
    flex-direction: column;
    gap: 8px;
    max-height: 360px;
    overflow-y: auto;
  }
  .hist-item {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
    font-size: 0.82rem;
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .hist-top { display: flex; justify-content: space-between; font-weight: 700; }
  .hist-trace { font-family: Consolas, monospace; font-size: 0.76rem; color: var(--subtext); }
</style>
</head>
<body>
<header>
  <h1>🤖 自作ミニGPT 研究ラボ</h1>
  <div class="tabs">
    <button class="tab-btn active" id="tabReason" onclick="switchTab('reason')">🧠 思考型RSI（3桁計算）</button>
    <button class="tab-btn" id="tabChat" onclick="switchTab('chat')">💬 日本語チャット &amp; RSI</button>
  </div>
  <span class="badge">RTX 4070 Ti / PyTorch フルスクラッチ</span>
</header>

<!-- タブ2（デフォルト表示）：思考型RSI リアルタイム<思考>モード -->
<div class="view-container active" id="reasonView">
  <section class="reason-main">
    <div class="calc-input-box">
      <div style="display:flex; justify-content:space-between; align-items:center;">
        <h2 style="font-size:1.05rem; color:var(--purple);">🧠 テーマC：思考型RSIモデル（Gen 6 / 未知テスト86.0%）に3桁の計算を出題</h2>
        <span style="font-size:0.8rem; color:var(--subtext);">80.9万パラメータ・追加人間教師0問で自力獲得</span>
      </div>
      <form class="calc-row" onsubmit="startReasoning(event)">
        <input type="number" id="numA" min="100" max="999" value="268" required>
        <select id="calcOp">
          <option value="+" selected>＋</option>
          <option value="-">－</option>
        </select>
        <input type="number" id="numB" min="100" max="999" value="382" required>
        <span style="font-size:1.3rem; font-weight:700;">＝</span>
        <button type="submit" class="primary" id="solveBtn">🧠 リアルタイム思考で解く</button>
        <button type="button" class="secondary" onclick="randomHardProblem()">🎲 ランダム難問（2回連続繰上/借）</button>
      </form>
      <div style="display:flex; gap:8px; flex-wrap:wrap; align-items:center;">
        <span style="font-size:0.78rem; color:var(--subtext);">おすすめ例題:</span>
        <span class="chip" onclick="setProblem(268, '+', 382)">268+382 (2回繰上)</span>
        <span class="chip" onclick="setProblem(395, '+', 178)">395+178 (2回繰上)</span>
        <span class="chip" onclick="setProblem(724, '-', 289)">724-289 (2回繰下)</span>
        <span class="chip" onclick="setProblem(901, '-', 456)">901-456 (0からの借)</span>
        <span class="chip" onclick="setProblem(999, '+', 999)">999+999 (最大難問)</span>
      </div>
    </div>

    <div class="thinking-stage">
      <div class="stage-header">
        <div>
          <span style="font-size:1.05rem; font-weight:700;" id="stageProblem">問題: 268 + 382</span>
          <span style="font-size:0.82rem; color:var(--amber); margin-left:10px;" id="stageDiff"></span>
        </div>
        <span class="phase-pill" id="phasePill">待機中</span>
      </div>

      <div>
        <div style="font-size:0.8rem; color:var(--purple); margin-bottom:6px; font-weight:700;">💭 &lt;思考&gt; モデルのリアルタイム思考プロセス（1文字ずつ自己回帰生成）</div>
        <div class="cot-box" id="cotBox">上の「🧠 リアルタイム思考で解く」ボタンを押すと、AIが1の位 → 10の位 → 100の位の順に自分で考えながら解く様子が表示されます。</div>
      </div>

      <div class="live-prob-box" id="liveProbBox">
        <span>🔍 生成トークン確信度: <strong id="latestToken">-</strong></span>
        <span id="top3Box"></span>
      </div>

      <div class="answer-row">
        <div>
          <div style="font-size:0.78rem; color:var(--subtext);">AIの最終回答</div>
          <div class="answer-val" id="answerVal">—</div>
        </div>
        <div id="verdictBox"></div>
      </div>
    </div>
  </section>

  <aside class="side-panel">
    <div class="card">
      <h2>⚙️ 思考スピード＆探索設定</h2>
      <div class="slider-row">
        <span>表示ウェイト: <strong id="speedVal">40</strong> ms/文字</span>
        <input type="range" id="speedSlider" min="0" max="120" step="10" value="40"
               oninput="document.getElementById('speedVal').textContent = this.value">
      </div>
      <div class="slider-row">
        <span>Temperature: <strong id="rTempVal">0.0</strong> (0=決定論)</span>
        <input type="range" id="rTempSlider" min="0.0" max="1.0" step="0.1" value="0.0"
               oninput="document.getElementById('rTempVal').textContent = this.value">
      </div>
      <p>RTX 4070 Ti上では実計算が0.05秒で終わるため、思考過程を目で追えるようにウェイトを調整できます（0msにすると最速表示）。</p>
    </div>

    <div class="card" style="flex:1;">
      <div style="display:flex; justify-content:space-between; align-items:center;">
        <h2>📜 リアルタイム検証ログ</h2>
        <span style="font-size:0.82rem; font-weight:700; color:var(--green);" id="sessionScore">0 / 0 正解</span>
      </div>
      <p>AIの回答をPythonの厳密計算（Verifiable Reward）で即座に自動採点した履歴です。</p>
      <div class="history-list" id="reasonHistory"></div>
    </div>
  </aside>
</div>

<!-- タブ1：従来の日本語チャット & 会話RSIビュー -->
<div class="view-container" id="chatView">
  <section class="chat-section">
    <div class="chat-log" id="chatLog">
      <div class="msg-row ai">
        <span class="msg-label">🤖 ミニGPT</span>
        <div class="msg-bubble">こんにちは！あなたのPCの中で動いている自作ミニGPTです。下のボタンをクリックするか、自由に話しかけてみてください！</div>
      </div>
    </div>

    <div class="chips">
      <span class="chip" onclick="sendPreset('こんにちは')">こんにちは</span>
      <span class="chip" onclick="sendPreset('あなたは誰ですか？')">あなたは誰ですか？</span>
      <span class="chip" onclick="sendPreset('LLMって何？')">LLMって何？</span>
      <span class="chip" onclick="sendPreset('Attentionって何？')">Attentionって何？</span>
      <span class="chip" onclick="sendPreset('疲れた')">疲れた</span>
      <span class="chip" onclick="sendPreset('おすすめのご飯は？')">おすすめのご飯は？</span>
    </div>

    <form class="input-bar" onsubmit="handleSend(event)">
      <input type="text" id="userInput" placeholder="メッセージを入力（例：こんにちは、LLMって何？ など）" autocomplete="off">
      <button type="submit" class="primary" id="sendBtn">送信</button>
    </form>
  </section>

  <aside class="side-panel">
    <div class="card">
      <h2>⚙️ 生成パラメータ (Temperature)</h2>
      <div class="slider-row">
        <span>ランダム性（創造性）: <strong id="tempVal">0.3</strong></span>
        <input type="range" id="tempSlider" min="0.1" max="1.2" step="0.1" value="0.3"
               oninput="document.getElementById('tempVal').textContent = this.value">
      </div>
      <p>低いほど学習データに忠実に答え、高いほど色んな文字をランダムに組み合わせます。</p>
    </div>

    <div class="card">
      <h2>🧬 会話RSI（再帰的自己改善）ループ</h2>
      <p>AI自身が応用質問に対する返答を複数生成・100点満点で自己採点し、高得点の回答だけを学習データに追加して自己進化します。</p>
      <button class="primary" id="rsiBtn" onclick="runRSI()">🧬 RSI自己改善を実行（2世代）</button>
      <div class="status-box" id="rsiStatus"></div>
    </div>

    <div class="card" style="flex:1;">
      <h2>📚 学習データ編集 &amp; その場で再学習</h2>
      <p>会話データ（<code>chat_data.txt</code>）を編集して再学習できます（AI返答の末尾に <code>◁</code> が必要です）。</p>
      <textarea id="dataEditor" spellcheck="false"></textarea>
      <button class="primary" id="trainBtn" onclick="retrainModel()">🔄 保存して再学習する</button>
      <div class="status-box" id="trainStatus"></div>
    </div>
  </aside>
</div>

<script>
// タブ切り替え
function switchTab(name) {
  document.getElementById('reasonView').classList.toggle('active', name === 'reason');
  document.getElementById('chatView').classList.toggle('active', name === 'chat');
  document.getElementById('tabReason').classList.toggle('active', name === 'reason');
  document.getElementById('tabChat').classList.toggle('active', name === 'chat');
}

// ==========================================
// 思考型RSI（リアルタイムSSEストリーミング）
// ==========================================
let currentEventSource = null;
let sessionTotal = 0;
let sessionCorrect = 0;

function setProblem(a, op, b) {
  document.getElementById('numA').value = a;
  document.getElementById('calcOp').value = op;
  document.getElementById('numB').value = b;
  startReasoning(new Event('submit'));
}

function randomHardProblem() {
  // 2回連続繰り上がり・繰り下がりが起きる難問を生成
  const op = Math.random() < 0.5 ? '+' : '-';
  let a, b;
  for (let tries = 0; tries < 200; tries++) {
    a = Math.floor(Math.random() * 900) + 100;
    b = Math.floor(Math.random() * 900) + 100;
    if (op === '-' && a < b) { [a, b] = [b, a]; }
    const a0 = a % 10, a1 = Math.floor(a / 10) % 10;
    const b0 = b % 10, b1 = Math.floor(b / 10) % 10;
    if (op === '+' && (a0 + b0 >= 10) && (a1 + b1 + 1 >= 10)) break;
    if (op === '-' && (a0 < b0) && (a1 - 1 < b1)) break;
  }
  setProblem(a, op, b);
}

function formatCotText(raw) {
  return raw.replace(/;/g, '\\n').replace('<思考>', '').replace('</思考>', '');
}

function startReasoning(e) {
  e.preventDefault();
  let a = parseInt(document.getElementById('numA').value, 10);
  let b = parseInt(document.getElementById('numB').value, 10);
  const op = document.getElementById('calcOp').value;
  if (isNaN(a) || isNaN(b) || a < 100 || a > 999 || b < 100 || b > 999) {
    alert('100〜999の3桁の整数を入力してください！');
    return;
  }
  if (op === '-' && a < b) {
    [a, b] = [b, a];
    document.getElementById('numA').value = a;
    document.getElementById('numB').value = b;
  }

  if (currentEventSource) { currentEventSource.close(); }

  const delay = document.getElementById('speedSlider').value;
  const temp = document.getElementById('rTempSlider').value;
  const solveBtn = document.getElementById('solveBtn');
  const cotBox = document.getElementById('cotBox');
  const phasePill = document.getElementById('phasePill');
  const answerVal = document.getElementById('answerVal');
  const verdictBox = document.getElementById('verdictBox');
  const stageProblem = document.getElementById('stageProblem');
  const stageDiff = document.getElementById('stageDiff');

  solveBtn.disabled = true;
  stageProblem.textContent = `問題: ${a} ${op} ${b} = ?`;
  stageDiff.textContent = '';
  phasePill.textContent = '⏳ 思考開始...';
  cotBox.innerHTML = '<span class="cursor"></span>';
  answerVal.textContent = '思考中...';
  verdictBox.innerHTML = '';

  let rawBuffer = '';
  const url = `/api/reason_stream?a=${a}&b=${b}&op=${encodeURIComponent(op)}&delay=${delay}&temp=${temp}`;
  const es = new EventSource(url);
  currentEventSource = es;

  es.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.type === 'start') {
      const diffLabels = ['易 (繰上/借 0回)', '中 (繰上/借 1回)', '難 (繰上/借 2回連続🔥)'];
      stageDiff.textContent = `難易度: ${diffLabels[msg.difficulty] || ''}`;
      phasePill.textContent = '💭 <思考> プロセス生成中...';
    } else if (msg.type === 'token') {
      rawBuffer += msg.char;
      document.getElementById('latestToken').textContent = `「${msg.char}」 (${msg.prob}%)`;
      document.getElementById('top3Box').innerHTML = msg.top3
        .map(t => `<span class="prob-tag">${t.char}: ${t.prob}%</span>`)
        .join(' ');

      if (rawBuffer.includes('</思考>')) {
        phasePill.textContent = '💡 最終回答を出力中...';
        const parts = rawBuffer.split('</思考>');
        cotBox.textContent = formatCotText(parts[0]);
        const ansPart = (parts[1] || '').replace('答:', '');
        answerVal.textContent = ansPart || '...';
      } else {
        cotBox.innerHTML = '';
        cotBox.appendChild(document.createTextNode(formatCotText(rawBuffer)));
        const cur = document.createElement('span');
        cur.className = 'cursor';
        cotBox.appendChild(cur);
      }
    } else if (msg.type === 'done') {
      es.close();
      solveBtn.disabled = false;
      phasePill.textContent = `✅ 推論完了 (平均確信度 ${msg.avg_confidence}%)`;
      answerVal.textContent = msg.predicted !== null ? String(msg.predicted) : '(抽出不可)';

      sessionTotal += 1;
      if (msg.correct) {
        sessionCorrect += 1;
        verdictBox.innerHTML = `<span class="verdict-badge verdict-ok">✅ Python自動検証: 正解！(真値 ${msg.expected})</span>`;
      } else {
        verdictBox.innerHTML = `<span class="verdict-badge verdict-ng">❌ 不正解 (真値 ${msg.expected})</span>`;
      }
      document.getElementById('sessionScore').textContent = `${sessionCorrect} / ${sessionTotal} 正解 (${Math.round(100 * sessionCorrect / sessionTotal)}%)`;

      const item = document.createElement('div');
      item.className = 'hist-item';
      const mark = msg.correct ? '✅' : '❌';
      const color = msg.correct ? 'var(--green)' : 'var(--red)';
      const cotOnly = (rawBuffer.split('</思考>')[0] || '').replace('<思考>', '');
      item.innerHTML = `
        <div class="hist-top">
          <span>${mark} ${a} ${op} ${b} = ${msg.predicted ?? '?'}</span>
          <span style="color:${color};">真値: ${msg.expected}</span>
        </div>
        <div class="hist-trace">${cotOnly}</div>
      `;
      const hist = document.getElementById('reasonHistory');
      hist.insertBefore(item, hist.firstChild);
    } else if (msg.type === 'error') {
      es.close();
      solveBtn.disabled = false;
      cotBox.textContent = 'エラー: ' + msg.message;
    }
  };

  es.onerror = () => {
    es.close();
    solveBtn.disabled = false;
  };
}

// ==========================================
// 従来のチャット & 会話RSI機能
// ==========================================
const chatLog = document.getElementById('chatLog');
const userInput = document.getElementById('userInput');
const sendBtn = document.getElementById('sendBtn');
const dataEditor = document.getElementById('dataEditor');
const trainBtn = document.getElementById('trainBtn');
const trainStatus = document.getElementById('trainStatus');

async function loadData() {
  const res = await fetch('/api/data');
  const data = await res.json();
  dataEditor.value = data.text;
}
loadData();

function sendPreset(text) {
  userInput.value = text;
  handleSend(new Event('submit'));
}

function appendMessage(role, text, metaHtml = '') {
  const row = document.createElement('div');
  row.className = 'msg-row ' + role;
  const label = document.createElement('span');
  label.className = 'msg-label';
  label.textContent = role === 'user' ? '👤 あなた' : '🤖 ミニGPT';
  const bubble = document.createElement('div');
  bubble.className = 'msg-bubble';
  bubble.textContent = text;
  row.appendChild(label);
  row.appendChild(bubble);
  if (metaHtml) {
    const meta = document.createElement('div');
    meta.className = 'msg-meta';
    meta.innerHTML = metaHtml;
    row.appendChild(meta);
  }
  chatLog.appendChild(row);
  chatLog.scrollTop = chatLog.scrollHeight;
}

async function handleSend(e) {
  e.preventDefault();
  const msg = userInput.value.trim();
  if (!msg) return;
  userInput.value = '';
  appendMessage('user', msg);
  sendBtn.disabled = true;

  try {
    const temp = parseFloat(document.getElementById('tempSlider').value);
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({message: msg, temperature: temp})
    });
    const data = await res.json();
    let meta = '';
    if (data.first_candidates && data.first_candidates.length > 0) {
      const cands = data.first_candidates.map(c => `「${c.char}」(${c.prob}%)`).join(' / ');
      meta += `🔍 最初の1文字目の予測確率トップ: ${cands}`;
    }
    if (data.unknown_chars && data.unknown_chars.length > 0) {
      meta += `<br>⚠️ 未学習の文字（無視されました）: ${data.unknown_chars.join(', ')}`;
    }
    appendMessage('ai', data.reply || '（返答が空でした）', meta);
  } catch (err) {
    appendMessage('ai', 'エラーが発生しました: ' + err);
  } finally {
    sendBtn.disabled = false;
    userInput.focus();
  }
}

async function retrainModel() {
  trainBtn.disabled = true;
  trainStatus.style.color = '#38bdf8';
  trainStatus.textContent = '⏳ 学習データを保存し、モデルを再学習しています...';
  try {
    const res = await fetch('/api/train', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text: dataEditor.value, steps: 800})
    });
    const data = await res.json();
    const lastLoss = data.history[data.history.length - 1].loss;
    trainStatus.style.color = '#4ade80';
    trainStatus.textContent = `✅ 再学習完了！ (文字種類数: ${data.vocab_size}文字 / 最終誤差 Loss: ${lastLoss})`;
  } catch (err) {
    trainStatus.style.color = '#f87171';
    trainStatus.textContent = 'エラー: ' + err;
  } finally {
    trainBtn.disabled = false;
  }
}

async function runRSI() {
  const rsiBtn = document.getElementById('rsiBtn');
  const rsiStatus = document.getElementById('rsiStatus');
  rsiBtn.disabled = true;
  rsiStatus.style.color = '#38bdf8';
  rsiStatus.textContent = '🧬 自己生成 → 自己採点 → 厳選データの再帰学習を実行中...';
  try {
    const res = await fetch('/api/rsi', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({generations: 2})
    });
    const data = await res.json();
    await loadData();
    const lines = data.generations.map(
      g => `第${g.generation}世代: 平均自己評価 ${g.avg_best_score}点 / Loss ${g.final_loss}`
    ).join('\\n');
    rsiStatus.style.color = '#4ade80';
    rsiStatus.textContent = `✅ RSI自己改善完了！（合成データ採用: ${data.synthetic_data_count}件）\\n${lines}`;
  } catch (err) {
    rsiStatus.style.color = '#f87171';
    rsiStatus.textContent = 'エラー: ' + err;
  } finally {
    rsiBtn.disabled = false;
  }
}
</script>
</body>
</html>
"""


class WebUIHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _send_json(self, payload: dict, status: int = 200):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/" or parsed.path.startswith("/index"):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif parsed.path == "/api/data":
            text = data_path.read_text(encoding="utf-8")
            self._send_json({"text": text})
        elif parsed.path == "/api/reason_stream":
            qs = parse_qs(parsed.query)
            try:
                a = int(qs.get("a", ["268"])[0])
                b = int(qs.get("b", ["382"])[0])
                op = qs.get("op", ["+"])[0]
                delay = int(qs.get("delay", ["40"])[0])
                temp = float(qs.get("temp", ["0.0"])[0])
                if op not in ("+", "-") or not (100 <= a <= 999) or not (100 <= b <= 999):
                    raise ValueError("Invalid range")
                if op == "-" and a < b:
                    a, b = b, a
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            try:
                for event in reasoning_engine.stream_solve(a, b, op, temperature=temp, delay_ms=delay):
                    chunk = f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode("utf-8")
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
        else:
            self.send_error(404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
        req = json.loads(raw)

        if self.path == "/api/chat":
            msg = req.get("message", "")
            temp = float(req.get("temperature", 0.3))
            result = engine.chat(msg, temperature=temp)
            self._send_json(result)
        elif self.path == "/api/train":
            new_text = req.get("text", "").strip()
            steps = int(req.get("steps", 800))
            if new_text:
                data_path.write_text(new_text + "\n", encoding="utf-8")
            info = engine.train_model(steps=steps)
            self._send_json(info)
        elif self.path == "/api/rsi":
            from rsi_gpt import RSISelfImprover

            gens = int(req.get("generations", 2))
            improver = RSISelfImprover(engine)
            res = improver.run_rsi_cycle(generations=gens, candidates_per_prompt=5, score_threshold=75.0, steps_per_gen=300)
            self._send_json(res)
        else:
            self.send_error(404)


if __name__ == "__main__":
    server = None
    for candidate_port in (8765, 8080, 7860, 5000, 0):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", candidate_port), WebUIHandler)
            break
        except OSError:
            continue
    actual_port = server.server_address[1]
    url = f"http://localhost:{actual_port}"
    print("=" * 60, flush=True)
    print("🚀 ミニGPT & 思考型RSI 統合 Web UI サーバーを起動しました！", flush=True)
    print(f"🌐 ブラウザで開くURL: {url}", flush=True)
    print("（終了するにはこのウィンドウを閉じるか Ctrl+C を押してください）", flush=True)
    print("=" * 60, flush=True)
    try:
        webbrowser.open(url)
    except Exception:
        pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nサーバーを停止しました。")

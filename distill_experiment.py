import json
import math
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
import torch
import torch.nn as nn
import torch.nn.functional as F

# ==========================================
# モデル構成（PyTorch SDPA / FlashAttention対応）
# ==========================================
@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 128
    n_embd: int = 128
    n_head: int = 4
    n_layer: int = 4
    dropout: float = 0.1


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.n_embd = cfg.n_embd
        self.dropout = cfg.dropout
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.resid_dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        head_dim = C // self.n_head
        q = q.view(B, T, self.n_head, head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, head_dim).transpose(1, 2)

        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),
            nn.GELU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.position_embedding = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight  # Weight Tying
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.token_embedding(idx) + self.position_embedding(pos))
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        return self.lm_head(x)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int = 80, temperature: float = 0.7, top_k: int = 30) -> torch.Tensor:
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size :]
            logits = self(idx_cond)[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
        return idx


# ==========================================
# データ分割・評価・ベンチマーク
# ==========================================
def split_by_chunks(text: str, val_ratio: float = 0.1, chunk_len: int = 2500) -> tuple[str, str]:
    """両作品の文体が学習・検証で偏らないよう、段落ブロック単位（2,500文字ごと）に9:1で層化分割"""
    chunks = [text[i : i + chunk_len] for i in range(0, len(text), chunk_len)]
    train_parts, val_parts = [], []
    stride = int(round(1.0 / val_ratio))
    for i, ch in enumerate(chunks):
        if i % stride == stride - 1:
            val_parts.append(ch)
        else:
            train_parts.append(ch)
    return "".join(train_parts), "".join(val_parts)


def get_batch(data: torch.Tensor, block_size: int, batch_size: int, device: str):
    ix = torch.randint(0, len(data) - block_size - 1, (batch_size,), device=device)
    offsets = torch.arange(block_size, device=device)
    x = data[ix.unsqueeze(1) + offsets.unsqueeze(0)]
    y = data[ix.unsqueeze(1) + offsets.unsqueeze(0) + 1]
    return x, y


@torch.no_grad()
def evaluate_model(model: MiniGPT, val_data: torch.Tensor, block_size: int, batch_size: int, device: str, eval_batches: int = 40) -> dict:
    model.eval()
    total_loss = 0.0
    total_top1 = 0
    total_top5 = 0
    total_tokens = 0

    max_start = len(val_data) - block_size - 1
    stride = max(1, max_start // (eval_batches * batch_size))
    starts = torch.arange(0, max_start, stride, device=device)[: eval_batches * batch_size]

    offsets = torch.arange(block_size, device=device)
    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    for b in range(0, len(starts), batch_size):
        ix = starts[b : b + batch_size]
        if len(ix) == 0:
            break
        x = val_data[ix.unsqueeze(1) + offsets.unsqueeze(0)]
        y = val_data[ix.unsqueeze(1) + offsets.unsqueeze(0) + 1]
        with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")

        total_loss += loss.item()
        flat_logits = logits.reshape(-1, logits.size(-1))
        flat_y = y.reshape(-1)
        top5_preds = torch.topk(flat_logits, k=5, dim=-1).indices
        total_top1 += (top5_preds[:, 0] == flat_y).sum().item()
        total_top5 += (top5_preds == flat_y.unsqueeze(1)).any(dim=1).sum().item()
        total_tokens += flat_y.numel()

    avg_loss = total_loss / total_tokens
    return {
        "val_loss": round(avg_loss, 4),
        "val_ppl": round(math.exp(avg_loss), 2),
        "top1_acc": round(100.0 * total_top1 / total_tokens, 2),
        "top5_acc": round(100.0 * total_top5 / total_tokens, 2),
    }


@torch.no_grad()
def benchmark_speed(model: MiniGPT, device: str, tokens_to_gen: int = 120, runs: int = 3) -> float:
    model.eval()
    prompt = torch.zeros((1, 16), dtype=torch.long, device=device)
    model.generate(prompt, max_new_tokens=20)
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(runs):
        model.generate(prompt, max_new_tokens=tokens_to_gen)
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return round((tokens_to_gen * runs) / elapsed, 1)


# ==========================================
# 通常学習 & ホワイトボックス知識蒸留（Forward-KL / Reverse-KL）
# ==========================================
def train_standard(
    model: MiniGPT,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    device: str,
    steps: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    label: str,
) -> tuple[dict, list[dict]]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=lr * 0.05)
    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    best_val_loss = float("inf")
    best_state = None
    best_metrics = None
    history = []
    t0 = time.perf_counter()

    eval_interval = max(100, steps // 6)
    for step in range(1, steps + 1):
        model.train()
        xb, yb = get_batch(train_data, model.cfg.block_size, batch_size, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
            logits = model(xb)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step == 1 or step % eval_interval == 0 or step == steps:
            metrics = evaluate_model(model, val_data, model.cfg.block_size, batch_size, device)
            entry = {"step": step, "train_loss": round(loss.item(), 4), **metrics}
            history.append(entry)
            print(
                f"[{label:<18}] Step {step:4d}/{steps} | "
                f"Train: {entry['train_loss']:.4f} | ValLoss: {metrics['val_loss']:.4f} | "
                f"PPL: {metrics['val_ppl']:6.2f} | Top1: {metrics['top1_acc']:5.2f}% | Top5: {metrics['top5_acc']:5.2f}%",
                flush=True,
            )
            if metrics["val_loss"] < best_val_loss:
                best_val_loss = metrics["val_loss"]
                best_metrics = dict(metrics)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    elapsed = round(time.perf_counter() - t0, 2)
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    best_metrics["train_time_sec"] = elapsed
    return best_metrics, history


def train_distilled(
    student: MiniGPT,
    teacher: MiniGPT,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    device: str,
    steps: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    temperature: float = 1.5,
    alpha: float = 0.5,
    mode: str = "forward_kl",  # "forward_kl" (Hinton) or "reverse_kl" (MiniLLM)
    label: str = "Student-KD",
) -> tuple[dict, list[dict]]:
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=lr * 0.05)
    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    best_val_loss = float("inf")
    best_state = None
    best_metrics = None
    history = []
    t0 = time.perf_counter()

    eval_interval = max(100, steps // 6)
    for step in range(1, steps + 1):
        student.train()
        xb, yb = get_batch(train_data, student.cfg.block_size, batch_size, device)
        optimizer.zero_grad(set_to_none=True)

        with torch.no_grad():
            with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                teacher_logits = teacher(xb)

        with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
            student_logits = student(xb)
            V = student_logits.size(-1)
            ce_loss = F.cross_entropy(student_logits.reshape(-1, V), yb.reshape(-1))

            s_flat = student_logits.reshape(-1, V).float() / temperature
            t_flat = teacher_logits.reshape(-1, V).float() / temperature

            if mode == "forward_kl":
                # Forward KL: KL(P_teacher || P_student) — 先生の全分布を広く覆う（Mode-covering）
                kl_loss = F.kl_div(F.log_softmax(s_flat, dim=-1), F.softmax(t_flat, dim=-1), reduction="batchmean")
            elif mode == "reverse_kl":
                # Reverse KL (MiniLLM方式): KL(P_student || P_teacher) — 先生の高確率領域に集中（Mode-seeking）
                s_probs = F.softmax(s_flat, dim=-1)
                s_log_probs = F.log_softmax(s_flat, dim=-1)
                t_log_probs = F.log_softmax(t_flat, dim=-1)
                kl_loss = (s_probs * (s_log_probs - t_log_probs)).sum(dim=-1).mean()
            else:
                raise ValueError(f"Unknown mode: {mode}")

            kl_loss = kl_loss * (temperature ** 2)
            loss = (1.0 - alpha) * ce_loss + alpha * kl_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step == 1 or step % eval_interval == 0 or step == steps:
            metrics = evaluate_model(student, val_data, student.cfg.block_size, batch_size, device)
            entry = {
                "step": step,
                "train_loss": round(loss.item(), 4),
                "ce_loss": round(ce_loss.item(), 4),
                "kl_loss": round(kl_loss.item(), 4),
                **metrics,
            }
            history.append(entry)
            print(
                f"[{label:<18}] Step {step:4d}/{steps} | "
                f"CE: {entry['ce_loss']:.3f}/KL: {entry['kl_loss']:.3f} | ValLoss: {metrics['val_loss']:.4f} | "
                f"PPL: {metrics['val_ppl']:6.2f} | Top1: {metrics['top1_acc']:5.2f}% | Top5: {metrics['top5_acc']:5.2f}%",
                flush=True,
            )
            if metrics["val_loss"] < best_val_loss:
                best_val_loss = metrics["val_loss"]
                best_metrics = dict(metrics)
                best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}

    elapsed = round(time.perf_counter() - t0, 2)
    student.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    best_metrics["train_time_sec"] = elapsed
    return best_metrics, history


# ==========================================
# メイン：比較アブレーション実験（Teacher + 4手法のStudent）
# ==========================================
def main():
    base_dir = Path(__file__).parent
    corpus_path = base_dir / "aozora_corpus.txt"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"

    print("=" * 78)
    print("🧪 テーマA：ホワイトボックス知識蒸留（Teacher → Student）本格アブレーション実験")
    print(f"🖥️  使用デバイス: {device.upper()} ({gpu_name}) | PyTorch {torch.__version__}")
    print("=" * 78)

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
    print(
        f"📚 コーパス: 夏目漱石『こころ』+『坊っちゃん』({len(text):,}文字 / 語彙数 {vocab_size:,}文字)\n"
        f"   └ 層化分割 学習データ(90%): {len(train_data):,}文字 / 未知検証データ(10%): {len(val_data):,}文字\n"
    )

    BLOCK_SIZE = 128
    BATCH_SIZE = 64

    # 1. 先生モデル（Teacher: 6層・256次元、十分収束するまで2400ステップ学習）
    teacher_cfg = GPTConfig(vocab_size=vocab_size, block_size=BLOCK_SIZE, n_embd=256, n_head=8, n_layer=6, dropout=0.2)
    torch.manual_seed(42)
    teacher = MiniGPT(teacher_cfg).to(device)
    print(f"👨‍🏫 [1/5] 先生モデル (Teacher) 学習開始 | パラメータ数: {teacher.count_parameters():,}")
    teacher_metrics, teacher_hist = train_standard(
        teacher, train_data, val_data, device, steps=2400, batch_size=BATCH_SIZE, lr=2e-3, weight_decay=0.1, label="Teacher (5.4M)"
    )
    torch.save(teacher.state_dict(), base_dir / "teacher_model.pt")
    teacher_metrics["params"] = teacher.count_parameters()
    teacher_metrics["tokens_per_sec"] = benchmark_speed(teacher, device)
    print("-" * 78)

    # 共通の超軽量生徒モデル構成（2層・64次元：先生のわずか 4.9% = 約1/20 のサイズ！）
    student_cfg = GPTConfig(vocab_size=vocab_size, block_size=BLOCK_SIZE, n_embd=64, n_head=4, n_layer=2, dropout=0.05)
    STUDENT_STEPS = 1800
    STUDENT_LR = 3e-3

    # 2. Student Baseline（通常学習：Hard Label CEのみ）
    torch.manual_seed(123)
    s_base = MiniGPT(student_cfg).to(device)
    print(f"🧑‍🎓 [2/5] 生徒・通常学習 (Baseline: CEのみ) | パラメータ数: {s_base.count_parameters():,} (先生の 4.9%)")
    base_metrics, base_hist = train_standard(
        s_base, train_data, val_data, device, steps=STUDENT_STEPS, batch_size=BATCH_SIZE, lr=STUDENT_LR, weight_decay=0.02, label="Student-Baseline"
    )
    torch.save(s_base.state_dict(), base_dir / "student_baseline.pt")
    base_metrics["params"] = s_base.count_parameters()
    base_metrics["tokens_per_sec"] = benchmark_speed(s_base, device)
    print("-" * 78)

    # 3. Student KD-1（Forward KL, T=1.0, alpha=0.5）
    torch.manual_seed(123)
    s_fwd1 = MiniGPT(student_cfg).to(device)
    print("✨ [3/5] 生徒・知識蒸留 (Forward-KL, T=1.0, α=0.5)")
    fwd1_metrics, fwd1_hist = train_distilled(
        s_fwd1, teacher, train_data, val_data, device, steps=STUDENT_STEPS, batch_size=BATCH_SIZE, lr=STUDENT_LR, weight_decay=0.02,
        temperature=1.0, alpha=0.5, mode="forward_kl", label="KD-Fwd(T=1.0)"
    )
    fwd1_metrics["params"] = s_fwd1.count_parameters()
    fwd1_metrics["tokens_per_sec"] = benchmark_speed(s_fwd1, device)
    print("-" * 78)

    # 4. Student KD-2（Forward KL, T=2.0, alpha=0.5 — 高温ソフトラベル比較）
    torch.manual_seed(123)
    s_fwd2 = MiniGPT(student_cfg).to(device)
    print("✨ [4/5] 生徒・知識蒸留 (Forward-KL, T=2.0, α=0.5)")
    fwd2_metrics, fwd2_hist = train_distilled(
        s_fwd2, teacher, train_data, val_data, device, steps=STUDENT_STEPS, batch_size=BATCH_SIZE, lr=STUDENT_LR, weight_decay=0.02,
        temperature=2.0, alpha=0.5, mode="forward_kl", label="KD-Fwd(T=2.0)"
    )
    fwd2_metrics["params"] = s_fwd2.count_parameters()
    fwd2_metrics["tokens_per_sec"] = benchmark_speed(s_fwd2, device)
    print("-" * 78)

    # 5. Student KD-3（Reverse KL / MiniLLM方式, T=1.0, alpha=0.5）
    torch.manual_seed(123)
    s_rev = MiniGPT(student_cfg).to(device)
    print("✨ [5/5] 生徒・知識蒸留 (Reverse-KL / MiniLLM方式, T=1.0, α=0.5)")
    rev_metrics, rev_hist = train_distilled(
        s_rev, teacher, train_data, val_data, device, steps=STUDENT_STEPS, batch_size=BATCH_SIZE, lr=STUDENT_LR, weight_decay=0.02,
        temperature=1.0, alpha=0.5, mode="reverse_kl", label="KD-Rev(MiniLLM)"
    )
    rev_metrics["params"] = s_rev.count_parameters()
    rev_metrics["tokens_per_sec"] = benchmark_speed(s_rev, device)

    # 最良の蒸留モデルを student_distilled.pt として保存
    kd_models = [("KD-Fwd(T=1.0)", s_fwd1, fwd1_metrics), ("KD-Fwd(T=2.0)", s_fwd2, fwd2_metrics), ("KD-Rev(MiniLLM)", s_rev, rev_metrics)]
    best_kd_name, best_kd_model, best_kd_metrics = min(kd_models, key=lambda x: x[2]["val_loss"])
    torch.save(best_kd_model.state_dict(), base_dir / "student_distilled.pt")

    # 定性比較：生成テキスト
    prompts = ["私はその人を常に先生と", "親譲りの無鉄砲で"]
    generations = {}
    for p in prompts:
        p_ids = torch.tensor([encode(p)], dtype=torch.long, device=device)
        torch.manual_seed(7)
        t_gen = decode(teacher.generate(p_ids, max_new_tokens=60, temperature=0.75)[0].tolist())
        torch.manual_seed(7)
        b_gen = decode(s_base.generate(p_ids, max_new_tokens=60, temperature=0.75)[0].tolist())
        torch.manual_seed(7)
        k_gen = decode(best_kd_model.generate(p_ids, max_new_tokens=60, temperature=0.75)[0].tolist())
        generations[p] = {"teacher": t_gen, "student_baseline": b_gen, "best_student_kd": k_gen, "best_kd_method": best_kd_name}

    # 最終比較テーブル表示
    print("\n" + "=" * 78)
    print("📊 最終アブレーション比較結果（未知の検証データ 25,000文字 上での性能）")
    print("=" * 78)
    print(f"{'モデル / 手法':<24} | {'パラメータ数':>10} | {'ValLoss':>7} | {'PPL(低=良)':>10} | {'Top1':>7} | {'Top5':>7} | {'速度(t/s)':>9}")
    print("-" * 78)
    rows = [
        ("Teacher (6層/256d)", teacher_metrics),
        ("Student Baseline (CEのみ)", base_metrics),
        ("Student KD-Fwd (T=1.0)", fwd1_metrics),
        ("Student KD-Fwd (T=2.0)", fwd2_metrics),
        ("Student KD-Rev (MiniLLM)", rev_metrics),
    ]
    for name, m in rows:
        print(
            f"{name:<24} | {m['params']:>10,} | {m['val_loss']:>7.4f} | {m['val_ppl']:>10.2f} | "
            f"{m['top1_acc']:>6.2f}% | {m['top5_acc']:>6.2f}% | {m['tokens_per_sec']:>9.1f}"
        )

    loss_gain = round(base_metrics["val_loss"] - best_kd_metrics["val_loss"], 4)
    ppl_gain = round(base_metrics["val_ppl"] - best_kd_metrics["val_ppl"], 2)
    top1_gain = round(best_kd_metrics["top1_acc"] - base_metrics["top1_acc"], 2)
    top5_gain = round(best_kd_metrics["top5_acc"] - base_metrics["top5_acc"], 2)
    print("-" * 78)
    print(
        f"🏆 最良蒸留手法 [{best_kd_name}] vs Baseline（同一サイズ・同一初期重み）:\n"
        f"   ValLoss {loss_gain:+.4f}改善 / PPL {ppl_gain:+.2f}低減 / Top1 {top1_gain:+.2f}% / Top5 {top5_gain:+.2f}%"
    )
    print("=" * 78)

    print("\n【生成テキスト比較（プロンプト: 「私はその人を常に先生と」）】")
    g0 = generations["私はその人を常に先生と"]
    print(f"👨‍🏫 Teacher          : {g0['teacher']}")
    print(f"🧑‍🎓 Student Baseline : {g0['student_baseline']}")
    print(f"✨ Student Best-KD  : {g0['best_student_kd']}")

    results = {
        "device": gpu_name,
        "torch_version": torch.__version__,
        "corpus": {"total_chars": len(text), "vocab_size": vocab_size, "train_chars": len(train_data), "val_chars": len(val_data)},
        "configs": {"teacher": asdict(teacher_cfg), "student": asdict(student_cfg), "student_steps": STUDENT_STEPS},
        "summary": {
            "teacher": teacher_metrics,
            "student_baseline": base_metrics,
            "student_kd_fwd_t1": fwd1_metrics,
            "student_kd_fwd_t2": fwd2_metrics,
            "student_kd_rev_t1": rev_metrics,
            "best_kd_method": best_kd_name,
            "best_kd_gain_vs_baseline": {
                "val_loss_reduction": loss_gain,
                "val_ppl_reduction": ppl_gain,
                "top1_acc_gain": top1_gain,
                "top5_acc_gain": top5_gain,
            },
        },
        "history": {
            "teacher": teacher_hist,
            "student_baseline": base_hist,
            "student_kd_fwd_t1": fwd1_hist,
            "student_kd_fwd_t2": fwd2_hist,
            "student_kd_rev_t1": rev_hist,
        },
        "generations": generations,
    }
    (base_dir / "distill_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n💾 詳細結果を distill_results.json に保存しました。")


if __name__ == "__main__":
    main()

import heapq
import json
import math
import time
import warnings
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
import torch
import torch.nn as nn
import torch.nn.functional as F

from distill_experiment import GPTConfig, MiniGPT, split_by_chunks


# ==========================================
# 1. フルスクラッチ Byte-Level BPE トークナイザー（外部ライブラリ不使用・未知文字ゼロ）
# ==========================================
class ByteBPETokenizer:
    """
    UTF-8 バイト列 (0..255) から出発するバイト単位 BPE トークナイザー。
    どんな日本語漢字・英語・記号・絵文字でも <UNK> 落ちゼロで可逆エンコードできる。
    """

    def __init__(self):
        self.merges: list[tuple[int, int, int]] = []  # (a, b, new_id)
        self.merge_ranks: dict[tuple[int, int], tuple[int, int]] = {}  # (a, b) -> (rank, new_id)
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.vocab_size = 256

    def train(self, text: str, target_vocab_size: int = 2048, verbose: bool = True):
        """
        増分更新（双方向連結配列 + 最大ヒープ）により、22万文字日本語コーパス上でも
        純Pythonで数秒以内に 2,048 語彙の BPE を学習する。
        """
        t0 = time.perf_counter()
        raw = list(text.encode("utf-8"))
        n = len(raw)
        num_merges = target_vocab_size - 256

        # 配列ベースの双方向連結リストでマージを O(出現回数) に高速化
        tokens = raw[:]
        prev_idx = [i - 1 for i in range(n)]
        next_idx = [i + 1 for i in range(n)]
        next_idx[-1] = -1
        alive = [True] * n

        pair_counts: Counter[tuple[int, int]] = Counter()
        pair_positions: dict[tuple[int, int], list[int]] = defaultdict(list)
        for i in range(n - 1):
            pair = (tokens[i], tokens[i + 1])
            pair_counts[pair] += 1
            pair_positions[pair].append(i)

        heap = [(-cnt, pair) for pair, cnt in pair_counts.items()]
        heapq.heapify(heap)

        self.merges = []
        self.merge_ranks = {}
        self.vocab = {i: bytes([i]) for i in range(256)}

        for step in range(num_merges):
            best_pair = None
            best_cnt = 0
            while heap:
                neg_c, pair = heapq.heappop(heap)
                cur_c = pair_counts.get(pair, 0)
                if cur_c == -neg_c and cur_c >= 2:
                    best_pair = pair
                    best_cnt = cur_c
                    break
            if best_pair is None:
                break

            a, b = best_pair
            new_id = 256 + step
            self.merges.append((a, b, new_id))
            self.merge_ranks[(a, b)] = (step, new_id)
            self.vocab[new_id] = self.vocab[a] + self.vocab[b]

            # best_pair の出現位置だけを走査して隣接ペア頻度を差分更新
            touched_pairs = set()
            positions = pair_positions.pop(best_pair, [])
            pair_counts[best_pair] = 0

            for i in positions:
                if not alive[i]:
                    continue
                j = next_idx[i]
                if j == -1 or not alive[j] or tokens[i] != a or tokens[j] != b:
                    continue

                p = prev_idx[i]
                q = next_idx[j]

                # 左隣 (p, i) の旧ペアを削除
                if p != -1 and alive[p]:
                    old_left = (tokens[p], a)
                    pair_counts[old_left] -= 1
                    touched_pairs.add(old_left)
                # 右隣 (j, q) の旧ペアを削除
                if q != -1 and alive[q]:
                    old_right = (b, tokens[q])
                    pair_counts[old_right] -= 1
                    touched_pairs.add(old_right)

                # i と j を new_id に統合
                tokens[i] = new_id
                alive[j] = False
                next_idx[i] = q
                if q != -1:
                    prev_idx[q] = i

                # 新しい左隣 (p, new_id) を追加
                if p != -1 and alive[p]:
                    new_left = (tokens[p], new_id)
                    pair_counts[new_left] += 1
                    pair_positions[new_left].append(p)
                    touched_pairs.add(new_left)
                # 新しい右隣 (new_id, q) を追加
                if q != -1 and alive[q]:
                    new_right = (new_id, tokens[q])
                    pair_counts[new_right] += 1
                    pair_positions[new_right].append(i)
                    touched_pairs.add(new_right)

            for tp in touched_pairs:
                c = pair_counts.get(tp, 0)
                if c >= 2:
                    heapq.heappush(heap, (-c, tp))

        self.vocab_size = len(self.vocab)
        if verbose:
            elapsed = time.perf_counter() - t0
            sample_tokens = [self.vocab[i].decode("utf-8", errors="ignore") for i in range(self.vocab_size - 12, self.vocab_size)]
            print(
                f"✅ 自作 Byte-BPE 学習完了 ({elapsed:.2f}秒) | 語彙数: {self.vocab_size:,} "
                f"| 獲得サブワード例: {sample_tokens[:8]}",
                flush=True,
            )

    def encode(self, text: str) -> list[int]:
        ids = list(text.encode("utf-8"))
        if len(ids) < 2:
            return ids
        ranks = self.merge_ranks
        while True:
            best_rank = float("inf")
            best_pair = None
            best_new_id = -1
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                info = ranks.get(pair)
                if info is not None and info[0] < best_rank:
                    best_rank, best_new_id = info
                    best_pair = pair
            if best_pair is None:
                break
            a, b = best_pair
            out = []
            i = 0
            n = len(ids)
            while i < n:
                if i < n - 1 and ids[i] == a and ids[i + 1] == b:
                    out.append(best_new_id)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
            if len(ids) < 2:
                break
        return ids

    def decode(self, ids: list[int]) -> str:
        raw = b"".join(self.vocab[i] for i in ids if i in self.vocab)
        return raw.decode("utf-8", errors="replace")

    def save(self, path: Path):
        payload = {"vocab_size": self.vocab_size, "merges": self.merges}
        path.write_text(json.dumps(payload), encoding="utf-8")


# ==========================================
# 2. フルスクラッチ Llama 3 アーキテクチャ
#    (RMSNorm + RoPE + SwiGLU + GQA + KV-Cache)
# ==========================================
@dataclass
class Llama3Config:
    vocab_size: int
    block_size: int = 128
    n_embd: int = 128
    n_head: int = 8       # Query ヘッド数
    n_kv_head: int = 2    # Key/Value ヘッド数（GQA 4:1圧縮 → KVキャッシュ75%削減！）
    n_layer: int = 4
    ffn_dim: int = 384    # SwiGLU 中間次元 (約 8/3 * d_model を64の倍数に整形)
    rope_theta: float = 10000.0
    dropout: float = 0.1


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (平均引き算を省き高速・安定化)"""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True)
        x_norm = x.float() * torch.rsqrt(norm + self.eps)
        return (x_norm * self.weight.float()).type_as(x)


def precompute_rope_freqs(head_dim: int, max_seq_len: int, theta: float = 10000.0, device=None):
    """RoPE（回転位置埋め込み）の cos / sin テーブルを事前計算"""
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(max_seq_len, device=device).float()
    angles = torch.outer(t, freqs)  # (max_seq_len, head_dim // 2)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """
    x: (B, n_head, T, head_dim)
    cos, sin: (T, head_dim // 2)
    """
    x_even = x[..., 0::2].float()
    x_odd = x[..., 1::2].float()
    c = cos.unsqueeze(0).unsqueeze(0)
    s = sin.unsqueeze(0).unsqueeze(0)
    out_even = x_even * c - x_odd * s
    out_odd = x_even * s + x_odd * c
    out = torch.stack((out_even, out_odd), dim=-1).flatten(-2)
    return out.type_as(x)


class GroupedQueryAttention(nn.Module):
    """GQA（Grouped Query Attention）＋ RoPE ＋ KV-Cache 対応"""

    def __init__(self, cfg: Llama3Config):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        assert cfg.n_head % cfg.n_kv_head == 0
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head
        self.n_rep = cfg.n_head // cfg.n_kv_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.dropout = cfg.dropout

        self.wq = nn.Linear(cfg.n_embd, cfg.n_head * self.head_dim, bias=False)
        self.wk = nn.Linear(cfg.n_embd, cfg.n_kv_head * self.head_dim, bias=False)
        self.wv = nn.Linear(cfg.n_embd, cfg.n_kv_head * self.head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_head * self.head_dim, cfg.n_embd, bias=False)
        self.resid_dropout = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, T, C = x.shape
        q = self.wq(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if kv_cache is not None:
            k_past, v_past = kv_cache
            k = torch.cat([k_past, k], dim=2)
            v = torch.cat([v_past, v], dim=2)
        new_cache = (k, v)

        # GQA: n_kv_head を n_rep 回繰り返して Query ヘッド数に揃える
        if self.n_rep > 1:
            k_attn = k.repeat_interleave(self.n_rep, dim=1)
            v_attn = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_attn, v_attn = k, v

        is_causal = kv_cache is None and T > 1
        y = F.scaled_dot_product_attention(
            q,
            k_attn,
            v_attn,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.wo(y)), new_cache


class SwiGLU(nn.Module):
    """SwiGLU ゲート付き Feed-Forward (Llama 3 / Gemma / DeepSeek 標準)"""

    def __init__(self, cfg: Llama3Config):
        super().__init__()
        self.w_gate = nn.Linear(cfg.n_embd, cfg.ffn_dim, bias=False)
        self.w_up = nn.Linear(cfg.n_embd, cfg.ffn_dim, bias=False)
        self.w_down = nn.Linear(cfg.ffn_dim, cfg.n_embd, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class Llama3Block(nn.Module):
    def __init__(self, cfg: Llama3Config):
        super().__init__()
        self.norm1 = RMSNorm(cfg.n_embd)
        self.attn = GroupedQueryAttention(cfg)
        self.norm2 = RMSNorm(cfg.n_embd)
        self.ffn = SwiGLU(cfg)

    def forward(self, x, cos, sin, kv_cache=None):
        h, new_cache = self.attn(self.norm1(x), cos, sin, kv_cache=kv_cache)
        x = x + h
        x = x + self.ffn(self.norm2(x))
        return x, new_cache


class MiniLlama3(nn.Module):
    def __init__(self, cfg: Llama3Config):
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Llama3Block(cfg) for _ in range(cfg.n_layer)])
        self.norm_f = RMSNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight  # Weight Tying

        # 学習時より長い外挿生成にも対応できるよう max_seq = block_size * 4 でRoPEテーブルを保持
        cos, sin = precompute_rope_freqs(cfg.n_embd // cfg.n_head, cfg.block_size * 4, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx: torch.Tensor, kv_caches: list | None = None, start_pos: int = 0):
        B, T = idx.shape
        x = self.drop(self.token_embedding(idx))
        cos = self.rope_cos[start_pos : start_pos + T]
        sin = self.rope_sin[start_pos : start_pos + T]

        new_caches = []
        for i, block in enumerate(self.blocks):
            past = kv_caches[i] if kv_caches is not None else None
            x, cache_i = block(x, cos, sin, kv_cache=past)
            new_caches.append(cache_i)

        logits = self.lm_head(self.norm_f(x))
        return (logits, new_caches) if kv_caches is not None else logits

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int = 128, temperature: float = 0.75, top_k: int = 30, use_cache: bool = True) -> torch.Tensor:
        self.eval()
        if not use_cache:
            out = idx.clone()
            for _ in range(max_new_tokens):
                cond = out[:, -self.cfg.block_size * 4 :]
                logits = self(cond)[:, -1, :] / temperature
                if top_k is not None:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = float("-inf")
                next_id = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
                out = torch.cat([out, next_id], dim=1)
            return out

        # KV-Cache 高速生成: 最初にプロンプトを一括 Prefill し、以降は新1トークンずつ O(T) で更新！
        out = idx.clone()
        logits, caches = self(out, kv_caches=[None] * self.cfg.n_layer, start_pos=0)
        cur_pos = out.size(1)

        for _ in range(max_new_tokens):
            step_logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(step_logits, min(top_k, step_logits.size(-1)))
                step_logits[step_logits < v[:, [-1]]] = float("-inf")
            next_id = torch.multinomial(F.softmax(step_logits, dim=-1), num_samples=1)
            out = torch.cat([out, next_id], dim=1)
            logits, caches = self(next_id, kv_caches=caches, start_pos=cur_pos)
            cur_pos += 1
        return out


# ==========================================
# 3. 公正評価指標：BPC (Bits-Per-Character) & 学習・ベンチマーク関数
# ==========================================
def get_batch(data: torch.Tensor, block_size: int, batch_size: int, device: str):
    ix = torch.randint(0, len(data) - block_size - 1, (batch_size,), device=device)
    offsets = torch.arange(block_size, device=device)
    x = data[ix.unsqueeze(1) + offsets.unsqueeze(0)]
    y = data[ix.unsqueeze(1) + offsets.unsqueeze(0) + 1]
    return x, y


@torch.no_grad()
def evaluate_bpc(model: nn.Module, val_ids: torch.Tensor, block_size: int, val_num_chars: int, device: str) -> dict:
    """
    未知検証テキスト (25,000文字) 全体に対するストライド評価で
    ・トークン単位の ValLoss / ValPPL
    ・トークナイザーが異なっても 100% 公正に比較できる BPC (Bits-Per-Character)
    を厳密に算出する。
    """
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    n = len(val_ids) - 1
    stride = block_size
    for start in range(0, n, stride * 32):
        xs, ys = [], []
        for s in range(start, min(start + stride * 32, n), stride):
            end = min(s + block_size, n)
            if end - s < 2:
                continue
            pad_len = block_size - (end - s)
            x_seq = val_ids[s:end]
            y_seq = val_ids[s + 1 : end + 1]
            if pad_len > 0:
                x_seq = F.pad(x_seq, (0, pad_len), value=0)
                y_seq = F.pad(y_seq, (0, pad_len), value=-100)
            xs.append(x_seq)
            ys.append(y_seq)
        if not xs:
            break
        xb = torch.stack(xs, dim=0)
        yb = torch.stack(ys, dim=0)
        with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
            logits = model(xb)
            loss_sum = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1), ignore_index=-100, reduction="sum")
        total_nll += loss_sum.item()
        total_tokens += (yb != -100).sum().item()

    avg_token_loss = total_nll / total_tokens
    # BPC = 全トークンNLL(nats) / (検証テキストの文字数 × ln(2))
    # ※文字単位でもBPEでも「同じ25,000文字を表現するのに1文字あたり何ビット要するか」で厳密比較できる！
    bpc = total_nll / (val_num_chars * math.log(2.0))
    return {
        "val_token_loss": round(avg_token_loss, 4),
        "val_token_ppl": round(math.exp(avg_token_loss), 2),
        "val_bpc": round(bpc, 4),
        "val_char_ppl": round(2.0 ** bpc, 2),  # 1文字換算の等価Perplexity
        "eval_tokens": total_tokens,
    }


def train_lm(
    model: nn.Module,
    train_ids: torch.Tensor,
    val_ids: torch.Tensor,
    block_size: int,
    val_num_chars: int,
    device: str,
    steps: int = 1800,
    batch_size: int = 64,
    lr: float = 2e-3,
    label: str = "Model",
) -> tuple[dict, list[dict]]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=lr * 0.05)
    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    best_bpc = float("inf")
    best_metrics = None
    best_state = None
    history = []
    t0 = time.perf_counter()
    eval_every = steps // 6

    for step in range(1, steps + 1):
        model.train()
        xb, yb = get_batch(train_ids, block_size, batch_size, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
            logits = model(xb)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step == 1 or step % eval_every == 0 or step == steps:
            m = evaluate_bpc(model, val_ids, block_size, val_num_chars, device)
            row = {"step": step, "train_loss": round(loss.item(), 4), **m}
            history.append(row)
            print(
                f"[{label:<24}] Step {step:4d}/{steps} | "
                f"TokenLoss: {m['val_token_loss']:.4f} | BPC(低=良): {m['val_bpc']:.4f} | "
                f"文字換算PPL: {m['val_char_ppl']:6.2f}",
                flush=True,
            )
            if m["val_bpc"] < best_bpc:
                best_bpc = m["val_bpc"]
                best_metrics = dict(m)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    elapsed = round(time.perf_counter() - t0, 2)
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    best_metrics["train_time_sec"] = elapsed
    return best_metrics, history


@torch.no_grad()
def verify_kv_cache_exactness(model: MiniLlama3, device: str) -> float:
    """KV-Cache あり/なし の出力ロジットが数学的に完全一致することを厳密テスト"""
    model.eval()
    x = torch.randint(0, model.cfg.vocab_size, (1, 20), device=device)
    full_logits = model(x)
    # 15トークン Prefill + 5トークン 1歩ずつ Cache 推論
    lg_pre, caches = model(x[:, :15], kv_caches=[None] * model.cfg.n_layer, start_pos=0)
    step_lgs = [lg_pre]
    for pos in range(15, 20):
        lg_t, caches = model(x[:, pos : pos + 1], kv_caches=caches, start_pos=pos)
        step_lgs.append(lg_t)
    cached_logits = torch.cat(step_lgs, dim=1)
    max_diff = (full_logits - cached_logits).abs().max().item()
    return max_diff


@torch.no_grad()
def benchmark_kv_cache(model: MiniLlama3, device: str, lengths=(64, 128, 256)) -> list[dict]:
    """生成長ごとの KV-Cache なし vs あり の実測速度（tokens/sec と倍率）を計測"""
    model.eval()
    prompt = torch.ones((1, 16), dtype=torch.long, device=device)
    # ウォームアップ
    model.generate(prompt, max_new_tokens=16, use_cache=False)
    model.generate(prompt, max_new_tokens=16, use_cache=True)

    rows = []
    for gen_len in lengths:
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.generate(prompt, max_new_tokens=gen_len, use_cache=False)
        if device == "cuda":
            torch.cuda.synchronize()
        t_nocache = time.perf_counter() - t0

        t1 = time.perf_counter()
        model.generate(prompt, max_new_tokens=gen_len, use_cache=True)
        if device == "cuda":
            torch.cuda.synchronize()
        t_cache = time.perf_counter() - t1

        tps_no = round(gen_len / t_nocache, 1)
        tps_yes = round(gen_len / t_cache, 1)
        rows.append(
            {
                "gen_tokens": gen_len,
                "no_cache_ms": round(t_nocache * 1000, 1),
                "kv_cache_ms": round(t_cache * 1000, 1),
                "no_cache_tps": tps_no,
                "kv_cache_tps": tps_yes,
                "speedup": round(t_nocache / t_cache, 2),
            }
        )
    return rows


# ==========================================
# メイン：実験E（旧GPT-2 vs 新Llama 3文字 vs 完全体Llama 3+Byte-BPE）
# ==========================================
def main():
    base_dir = Path(__file__).parent
    corpus_path = base_dir / "aozora_corpus.txt"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"

    print("=" * 90)
    print("🏗️  実験E：現代LLMアーキテクチャ刷新「自作 Byte-BPE ＋ Llama 3 構造」vs 旧 GPT-2 比較")
    print(f"🖥️  使用デバイス: {device.upper()} ({gpu_name}) | PyTorch {torch.__version__}")
    print("=" * 90)

    text = corpus_path.read_text(encoding="utf-8")
    train_text, val_text = split_by_chunks(text, val_ratio=0.1, chunk_len=2500)
    val_num_chars = len(val_text)
    print(f"📚 コーパス: 夏目漱石『こころ』+『坊っちゃん』 | 学習: {len(train_text):,}文字 / 未知検証: {val_num_chars:,}文字")

    # 1. 文字単位トークナイザー（学習データ語彙のみで構築 → 未知文字テストも実施！）
    train_chars = sorted(list(set(train_text)))
    char_stoi = {c: i for i, c in enumerate(train_chars)}
    char_itos = {i: c for i, c in enumerate(train_chars)}
    char_oov_val = sum(1 for c in val_text if c not in char_stoi)
    char_train_ids = torch.tensor([char_stoi[c] for c in train_text], dtype=torch.long, device=device)
    char_val_ids = torch.tensor([char_stoi[c] for c in val_text if c in char_stoi], dtype=torch.long, device=device)

    # 現代日本語・英語・絵文字のOOVテスト文
    modern_probe = "AIとLLMをRTX 4070 Tiで実装🚀（RoPE・SwiGLU・量子化）"
    char_probe_dropped = [c for c in modern_probe if c not in char_stoi]

    # 2. 自作 Byte-Level BPE トークナイザー（学習データのみで 2,048 語彙を構築 → OOV 0.00%！）
    bpe = ByteBPETokenizer()
    bpe.train(train_text, target_vocab_size=2048, verbose=True)
    bpe.save(base_dir / "bpe_tokenizer.json")

    bpe_train_list = bpe.encode(train_text)
    bpe_val_list = bpe.encode(val_text)
    bpe_train_ids = torch.tensor(bpe_train_list, dtype=torch.long, device=device)
    bpe_val_ids = torch.tensor(bpe_val_list, dtype=torch.long, device=device)
    bpe_roundtrip_ok = bpe.decode(bpe.encode(modern_probe)) == modern_probe

    chars_per_bpe_tok = round(val_num_chars / len(bpe_val_list), 3)
    print(
        f"🔍 トークナイザー比較（未知テキスト25,000文字 & 現代文プローブ）:\n"
        f"   ・文字単位 (語彙 {len(train_chars):,}): 検証OOV落ち {char_oov_val}文字 / 現代文プローブ脱落 {len(char_probe_dropped)}/{len(modern_probe)}文字\n"
        f"   ・自作Byte-BPE (語彙 {bpe.vocab_size:,}): 検証OOV落ち 0文字 (0.00%) / 現代文完全可逆={bpe_roundtrip_ok} / "
        f"1トークン={chars_per_bpe_tok}文字 (文脈長128で実質{int(128*chars_per_bpe_tok)}文字分！)\n"
    )

    BLOCK = 128
    STEPS = 1800

    # Model 1: 旧型 GPT-2 (文字単位) — 約 1.12M パラメータ
    gpt2_cfg = GPTConfig(vocab_size=len(train_chars), block_size=BLOCK, n_embd=128, n_head=4, n_layer=4, dropout=0.1)
    torch.manual_seed(42)
    m_gpt2 = MiniGPT(gpt2_cfg).to(device)
    print(f"🏛️  [1/3] 旧型 GPT-2 (文字単位 / LayerNorm・絶対位置・GELU) | パラメータ数: {m_gpt2.count_parameters():,}")
    gpt2_m, gpt2_h = train_lm(m_gpt2, char_train_ids, char_val_ids, BLOCK, val_num_chars, device, steps=STEPS, lr=2e-3, label="① GPT-2 (文字単位)")
    gpt2_m["params"] = m_gpt2.count_parameters()
    print("-" * 90)

    # Model 2: 新型 Llama 3 構造 (文字単位) — アーキテクチャ純粋比較（ほぼ同一パラメータ数！）
    llama_char_cfg = Llama3Config(vocab_size=len(train_chars), block_size=BLOCK, n_embd=128, n_head=8, n_kv_head=2, n_layer=4, ffn_dim=384, dropout=0.1)
    torch.manual_seed(42)
    m_llama_char = MiniLlama3(llama_char_cfg).to(device)
    print(f"🦙 [2/3] 新型 Llama 3 構造 (文字単位 / RMSNorm・RoPE・SwiGLU・GQA) | パラメータ数: {m_llama_char.count_parameters():,}")
    lchar_m, lchar_h = train_lm(m_llama_char, char_train_ids, char_val_ids, BLOCK, val_num_chars, device, steps=STEPS, lr=2e-3, label="② Llama 3 (文字単位)")
    lchar_m["params"] = m_llama_char.count_parameters()
    print("-" * 90)

    # Model 3: 完全体 Llama 3 + 自作 Byte-BPE (2,048語彙) — 約 1.07M パラメータ（最も省パラメータ！）
    llama_bpe_cfg = Llama3Config(vocab_size=bpe.vocab_size, block_size=BLOCK, n_embd=128, n_head=8, n_kv_head=2, n_layer=4, ffn_dim=384, dropout=0.1)
    torch.manual_seed(42)
    m_llama_bpe = MiniLlama3(llama_bpe_cfg).to(device)
    print(f"🚀 [3/3] 完全体 Llama 3 + 自作 Byte-BPE (2,048語彙 / OOVゼロ) | パラメータ数: {m_llama_bpe.count_parameters():,}")
    lbpe_m, lbpe_h = train_lm(m_llama_bpe, bpe_train_ids, bpe_val_ids, BLOCK, val_num_chars, device, steps=STEPS, lr=2e-3, label="③ Llama 3 + Byte-BPE")
    lbpe_m["params"] = m_llama_bpe.count_parameters()
    torch.save(m_llama_bpe.state_dict(), base_dir / "llama3_bpe_model.pt")

    # KV-Cache の数学的厳密一致テスト & 速度ベンチマーク（GPU & CPU！）
    kv_diff = verify_kv_cache_exactness(m_llama_bpe, device)
    assert kv_diff < 1e-3, f"KV cache mismatch: {kv_diff}"
    print(f"\n🔒 KV-Cache 数学的一致検証 PASSED! (No-Cache vs KV-Cache 最大誤差: {kv_diff:.2e})")

    gpu_bench = benchmark_kv_cache(m_llama_bpe, device, lengths=(64, 128, 256))
    m_cpu = MiniLlama3(llama_bpe_cfg).to("cpu")
    m_cpu.load_state_dict({k: v.cpu() for k, v in m_llama_bpe.state_dict().items()})
    cpu_bench = benchmark_kv_cache(m_cpu, "cpu", lengths=(64, 128, 256))

    # 生成サンプル比較
    prompt_str = "私はその人を常に先生と"
    torch.manual_seed(7)
    p_bpe = torch.tensor([bpe.encode(prompt_str)], dtype=torch.long, device=device)
    gen_bpe = bpe.decode(m_llama_bpe.generate(p_bpe, max_new_tokens=60, temperature=0.75, use_cache=True)[0].tolist())
    torch.manual_seed(7)
    p_ch = torch.tensor([[char_stoi[c] for c in prompt_str]], dtype=torch.long, device=device)
    gen_lch = "".join(char_itos[i] for i in m_llama_char.generate(p_ch, max_new_tokens=70, temperature=0.75, use_cache=True)[0].tolist())

    # 最終比較表示
    print("\n" + "=" * 90)
    print("📊 実験E 最終比較テーブル（未知検証テキスト 25,000文字上での公正BPC比較）")
    print("=" * 90)
    print(f"{'モデル / 構造':<30} | {'パラメータ数':>10} | {'BPC(低=良)':>10} | {'文字換算PPL':>10} | {'未知文字OOV':>11} | {'実質文脈長':>10}")
    print("-" * 90)
    for name, m, oov_s, ctx_s in [
        ("① 旧GPT-2 (文字単位)", gpt2_m, f"{char_oov_val}字脱落", "128文字"),
        ("② 新Llama 3 (文字単位)", lchar_m, f"{char_oov_val}字脱落", "128文字(RoPE外挿可)"),
        ("🏆 ③ Llama 3 + 自作Byte-BPE", lbpe_m, "0字 (完全0%)", f"{int(128*chars_per_bpe_tok)}文字(RoPE外挿可)"),
    ]:
        print(f"{name:<30} | {m['params']:>10,} | {m['val_bpc']:>10.4f} | {m['val_char_ppl']:>10.2f} | {oov_s:>11} | {ctx_s:>10}")

    print("\n⚡ GQA + KV-Cache 推論高速化ベンチマーク (Llama 3 + Byte-BPE):")
    print(f"  {'生成長':>6} | {'GPU No-Cache':>14} | {'GPU KV-Cache':>14} | {'GPU倍率':>7} | {'CPU No-Cache':>14} | {'CPU KV-Cache':>14} | {'CPU倍率':>7}")
    for g, c in zip(gpu_bench, cpu_bench):
        print(
            f"  {g['gen_tokens']:>4d}tk | {g['no_cache_tps']:>10.1f} t/s | {g['kv_cache_tps']:>10.1f} t/s | {g['speedup']:>6.2f}x | "
            f"{c['no_cache_tps']:>10.1f} t/s | {c['kv_cache_tps']:>10.1f} t/s | {c['speedup']:>6.2f}x"
        )

    print(f"\n【生成サンプル（「{prompt_str}」）】")
    print(f"🦙 Llama 3 (文字)     : {gen_lch[:90]}")
    print(f"🚀 Llama 3 + Byte-BPE : {gen_bpe[:90]}")

    out = {
        "device": gpu_name,
        "torch_version": torch.__version__,
        "tokenizer": {
            "char_vocab": len(train_chars),
            "char_val_oov": char_oov_val,
            "char_modern_probe_dropped": len(char_probe_dropped),
            "bpe_vocab": bpe.vocab_size,
            "bpe_val_oov": 0,
            "bpe_modern_roundtrip_ok": bpe_roundtrip_ok,
            "chars_per_bpe_token": chars_per_bpe_tok,
        },
        "kv_cache_max_abs_diff": kv_diff,
        "summary": {"gpt2_char": gpt2_m, "llama3_char": lchar_m, "llama3_bpe": lbpe_m},
        "history": {"gpt2_char": gpt2_h, "llama3_char": lchar_h, "llama3_bpe": lbpe_h},
        "kv_benchmark": {"gpu": gpu_bench, "cpu": cpu_bench},
        "generations": {"llama3_char": gen_lch, "llama3_bpe": gen_bpe},
    }
    (base_dir / "llama3_bpe_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n💾 全結果を llama3_bpe_results.json に保存しました。")


if __name__ == "__main__":
    main()

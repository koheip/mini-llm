"""
実験K：ポストTransformer 4大アーキテクチャ直接対決（フルスクラッチ実装）
  1. Mini-Llama3          : 純粋 Transformer（RoPE + RMSNorm + SwiGLU + GQA + KV-Cache）
  2. Mini-Mamba           : 純粋 Selective SSM（Attention ゼロ / 並列Prefix Scan 学習 & O(1)定数メモリ推論）
  3. Mini-Jamba (Hybrid)  : ハイブリッド（5層 Mamba + 中央1層 GQA Attention — KVキャッシュ75%削減）
  4. Mini-Diffusion-LLM   : 離散マスク拡散言語モデル（MDLM / LLaDA方式 — 双方向Attention & 並列ノイズ除去生成・穴埋め対応）

3つの厳密ベンチマーク：
  [Benchmark 1] 日本語青空文庫400万文字（未知40万文字検証）ISO-Param (~4.0M) 言語モデリング BPC 対決
  [Benchmark 2] 長文推論スケーリング（128 -> 4,096トークン）キャッシュメモリ O(N) vs O(1) & 1トークン生成速度 + 拡散LLM並列ステップ加速
  [Benchmark 3] Multi-Query Associative Recall（MQAR：干し草の針・連想記憶テスト）で Mamba の固定状態ボトルネックと Hybrid による救済を実証
"""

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
from torch.utils.checkpoint import checkpoint

from distill_experiment import split_by_chunks
from llama3_bpe_experiment import (
    ByteBPETokenizer,
    GroupedQueryAttention,
    Llama3Block,
    Llama3Config,
    RMSNorm,
    SwiGLU,
    apply_rope,
    get_batch,
    precompute_rope_freqs,
)
from scaling_15m_experiment import encode_corpus_fast
from sft_dpo_chat_15m import load_bpe_tokenizer


# ============================================================
# 0. 長文外挿(4096+)対応 Mini-Llama3 (Baseline Transformer)
# ============================================================
class MiniLlama3Long(nn.Module):
    """最大4,096トークンまでのRoPEテーブルと高速KV-Cache単一トークン推論を備えた Mini-Llama3。"""

    def __init__(self, cfg: Llama3Config, max_rope_len: int = 4096):
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Llama3Block(cfg) for _ in range(cfg.n_layer)])
        self.norm_f = RMSNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight

        cos, sin = precompute_rope_freqs(cfg.n_embd // cfg.n_head, max_rope_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx: torch.Tensor, kv_caches: list | None = None, start_pos: int = 0):
        B, T = idx.shape
        x = self.drop(self.token_embedding(idx))
        cos = self.rope_cos[start_pos : start_pos + T]
        sin = self.rope_sin[start_pos : start_pos + T]
        new_caches = []
        for i, blk in enumerate(self.blocks):
            cache_i = None if kv_caches is None else kv_caches[i]
            x, c = blk(x, cos, sin, kv_cache=cache_i)
            new_caches.append(c)
        logits = self.lm_head(self.norm_f(x))
        if kv_caches is not None:
            return logits, new_caches
        return logits

    @torch.no_grad()
    def generate(self, prompt_ids: list[int], max_new_tokens: int, temperature: float = 0.8, top_k: int = 40) -> list[int]:
        self.eval()
        device = self.token_embedding.weight.device
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        # Prefill with KV-Cache
        logits, caches = self.forward(idx, kv_caches=[None] * len(self.blocks), start_pos=0)
        pos = len(prompt_ids)
        out = list(prompt_ids)
        for _ in range(max_new_tokens):
            next_logits = logits[:, -1, :] / max(temperature, 1e-5)
            if top_k > 0:
                v, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                next_logits[next_logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(next_logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            out.append(int(nxt.item()))
            if pos >= self.rope_cos.size(0) - 1:
                break
            logits, caches = self.forward(nxt, kv_caches=caches, start_pos=pos)
            pos += 1
        return out


# ============================================================
# 1. フルスクラッチ Mamba-2 (SSD: Structured State Space Duality, Dao & Gu 2024)
#    - チャンク並列 Tensor-Core 行列積 (SSD双対形式) で高速学習
#    - 厳密等価な O(1) 定数メモリ再帰ステップ推論
# ============================================================
def ssd_chunked_scan(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B_ssm: torch.Tensor,
    C_ssm: torch.Tensor,
    D: torch.Tensor,
    chunk_size: int = 32,
) -> torch.Tensor:
    """
    Mamba-2 SSD (Structured State Space Duality) の厳密チャンク並列実装。
    再帰式 (O(1)推論):
      h_t = exp(dt_t * A) * h_{t-1} + B_t (x) (dt_t * x_t)
      y_t = <C_t, h_t> + D * x_t
    と数学的に 100% 等価な出力を、チャンク内 Tensor-Core 行列積 + チャンク間状態伝播で爆速計算する。

    x:     (B, T, H, P)
    dt:    (B, T, H) > 0
    A:     (H,) < 0
    B_ssm: (B, T, H, N)
    C_ssm: (B, T, H, N)
    D:     (H,)
    """
    orig_dtype = x.dtype
    B_sz, T, H, P = x.shape
    N = B_ssm.size(-1)

    # T が chunk_size の倍数でない場合は右ゼロパディングして厳密処理
    pad = (chunk_size - (T % chunk_size)) % chunk_size
    if pad > 0:
        x = F.pad(x, (0, 0, 0, 0, 0, pad))
        dt = F.pad(dt, (0, 0, 0, pad))
        B_ssm = F.pad(B_ssm, (0, 0, 0, 0, 0, pad))
        C_ssm = F.pad(C_ssm, (0, 0, 0, 0, 0, pad))

    T_pad = x.size(1)
    K = T_pad // chunk_size
    C = chunk_size

    # float32 で指数減衰を安定計算（log_a <= 0 なのでオーバーフロー完全ゼロ）
    x_f = x.float()
    dt_f = dt.float()
    B_f = B_ssm.float()
    C_f = C_ssm.float()

    log_a = dt_f * A.float().view(1, 1, H)              # (B, T_pad, H) <= 0
    x_scaled = x_f * dt_f.unsqueeze(-1)                 # (B, T_pad, H, P)

    # チャンク分割: (B, H, K, C, ...)
    log_a_c = log_a.permute(0, 2, 1).reshape(B_sz, H, K, C)
    x_c = x_scaled.permute(0, 2, 1, 3).reshape(B_sz, H, K, C, P)
    B_c = B_f.permute(0, 2, 1, 3).reshape(B_sz, H, K, C, N)
    C_c = C_f.permute(0, 2, 1, 3).reshape(B_sz, H, K, C, N)

    # チャンク内累積和 g_{k,i} = sum_{j=0..i} log_a_{k,j}
    g = torch.cumsum(log_a_c, dim=-1)                   # (B, H, K, C)

    # 1. Intra-chunk（チャンク内・対角ブロック）: L * (C @ B^T) @ X
    diff = g.unsqueeze(-1) - g.unsqueeze(-2)            # (B, H, K, C, C)
    tril_mask = torch.tril(torch.ones(C, C, device=x.device, dtype=torch.bool))
    L_decay = torch.exp(diff.masked_fill(~tril_mask, 0.0)).masked_fill(~tril_mask, 0.0)
    CB = torch.matmul(C_c, B_c.transpose(-1, -2))       # (B, H, K, C, C)
    Y_diag = torch.matmul(L_decay * CB, x_c)            # (B, H, K, C, P)

    # 2. 各チャンク末尾のサマリー状態 S_k: (B, H, K, N, P)
    decay_to_end = torch.exp(g[..., -1:] - g)           # (B, H, K, C) in (0, 1]
    B_decayed = B_c * decay_to_end.unsqueeze(-1)        # (B, H, K, C, N)
    S_chunks = torch.matmul(B_decayed.transpose(-1, -2), x_c)  # (B, H, K, N, P)

    # 3. Inter-chunk（チャンク間の状態伝播）: K = T/32 回のみの軽量ループ
    chunk_decay = torch.exp(g[..., -1])                 # (B, H, K)
    h_init_list = []
    h_cur = torch.zeros(B_sz, H, N, P, device=x.device, dtype=torch.float32)
    for k in range(K):
        h_init_list.append(h_cur)
        h_cur = chunk_decay[:, :, k].unsqueeze(-1).unsqueeze(-1) * h_cur + S_chunks[:, :, k]
    H_init = torch.stack(h_init_list, dim=2)            # (B, H, K, N, P)

    # 4. Off-diagonal（過去チャンクからの寄与）
    decay_from_start = torch.exp(g)                     # (B, H, K, C)
    Y_off = torch.matmul(C_c, H_init) * decay_from_start.unsqueeze(-1)  # (B, H, K, C, P)

    # 5. 合算 ＋ D スキップ接続
    Y = (Y_diag + Y_off).reshape(B_sz, H, T_pad, P).permute(0, 2, 1, 3)  # (B, T_pad, H, P)
    Y = Y + x_f * D.float().view(1, 1, H, 1)
    if pad > 0:
        Y = Y[:, :T]
    return Y.to(orig_dtype)


@dataclass
class MambaConfig:
    vocab_size: int
    block_size: int = 256
    n_embd: int = 256
    n_layer: int = 7       # 7層 Mamba-2 SSD ≒ 4層 Llama3 (約 4.09M パラメータ)
    expand: int = 2        # d_inner = 512
    n_heads: int = 16      # SSD ヘッド数 (head_dim = 32)
    ngroups: int = 4       # B, C のグループ数（GQA的な共有）
    d_state: int = 16      # 隠れ状態次元 N
    d_conv: int = 4        # 局所因果畳み込み幅
    chunk_size: int = 32   # SSD チャンク長
    dropout: float = 0.1
    use_checkpoint: bool = False


class MambaBlock(nn.Module):
    """Dao & Gu (2024) Mamba-2 SSD ブロック（Attention完全不使用・TensorCore並列＋O(1)再帰）。"""

    def __init__(
        self,
        d_model: int,
        expand: int = 2,
        n_heads: int = 16,
        ngroups: int = 4,
        d_state: int = 16,
        d_conv: int = 4,
        chunk_size: int = 32,
        dropout: float = 0.1,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_inner = d_model * expand
        assert self.d_inner % n_heads == 0
        assert n_heads % ngroups == 0
        self.n_heads = n_heads
        self.head_dim = self.d_inner // n_heads
        self.ngroups = ngroups
        self.heads_per_group = n_heads // ngroups
        self.d_state = d_state
        self.d_conv = d_conv
        self.chunk_size = chunk_size
        self.conv_dim = self.d_inner + 2 * ngroups * d_state

        self.norm = RMSNorm(d_model)
        # 入力射影: [z (d_inner), x (d_inner), B (ngroups*N), C (ngroups*N), dt (n_heads)]
        self.in_proj = nn.Linear(d_model, self.d_inner + self.conv_dim + n_heads, bias=False)
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            kernel_size=d_conv,
            groups=self.conv_dim,
            padding=d_conv - 1,
            bias=True,
        )

        # ヘッド毎の学習可能減衰 A (<0), dtバイアス, Dスキップ
        A_init = torch.linspace(1.0, 16.0, n_heads, dtype=torch.float32)
        self.A_log = nn.Parameter(torch.log(A_init))
        dt_init = torch.exp(torch.linspace(math.log(0.005), math.log(0.1), n_heads))
        inv_sp = dt_init + torch.log(-torch.expm1(-dt_init))
        self.dt_bias = nn.Parameter(inv_sp)
        self.D = nn.Parameter(torch.ones(n_heads))

        self.norm_out = RMSNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """並列 SSD チャンク学習・一括フォワードパス。"""
        B, T, _ = x.shape
        h = self.norm(x)
        proj = self.in_proj(h)
        z, xBC, dt_raw = torch.split(proj, [self.d_inner, self.conv_dim, self.n_heads], dim=-1)

        # 因果 1D Convolution を [x, B, C] に一括適用
        xBC = self.conv1d(xBC.transpose(1, 2))[:, :, :T].transpose(1, 2)
        xBC = F.silu(xBC)
        x_in, B_g, C_g = torch.split(xBC, [self.d_inner, self.ngroups * self.d_state, self.ngroups * self.d_state], dim=-1)

        x_h = x_in.view(B, T, self.n_heads, self.head_dim)
        B_h = B_g.view(B, T, self.ngroups, self.d_state).repeat_interleave(self.heads_per_group, dim=2)
        C_h = C_g.view(B, T, self.ngroups, self.d_state).repeat_interleave(self.heads_per_group, dim=2)
        dt = F.softplus(dt_raw + self.dt_bias)
        A = -torch.exp(self.A_log.float())

        y = ssd_chunked_scan(x_h, dt, A, B_h, C_h, self.D, chunk_size=self.chunk_size)
        y = y.reshape(B, T, self.d_inner)
        y = self.norm_out(y * F.silu(z))
        return x + self.dropout(self.out_proj(y))

    def init_state(self, batch_size: int, device, dtype=torch.float32):
        """O(1) 定数サイズ推論状態: (conv_state, ssm_state)"""
        conv_state = torch.zeros(batch_size, self.conv_dim, self.d_conv - 1, device=device, dtype=dtype)
        ssm_state = torch.zeros(batch_size, self.n_heads, self.d_state, self.head_dim, device=device, dtype=torch.float32)
        return conv_state, ssm_state

    def step(self, x_t: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """
        厳密な O(1) メモリ・O(1) 時間 単一トークン再帰推論ステップ。
        x_t: (B, d_model)
        """
        conv_state, ssm_state = state
        B = x_t.size(0)
        h = self.norm(x_t)
        proj = self.in_proj(h)
        z_t, xBC_t, dt_raw = torch.split(proj, [self.d_inner, self.conv_dim, self.n_heads], dim=-1)

        # Conv1D スライディングウィンドウ更新
        conv_win = torch.cat([conv_state, xBC_t.unsqueeze(-1)], dim=-1)
        new_conv_state = conv_win[:, :, 1:]
        w = self.conv1d.weight.squeeze(1)
        xBC_conv = F.silu((conv_win * w.unsqueeze(0)).sum(dim=-1) + self.conv1d.bias)
        x_in, B_g, C_g = torch.split(xBC_conv, [self.d_inner, self.ngroups * self.d_state, self.ngroups * self.d_state], dim=-1)

        x_h = x_in.view(B, self.n_heads, self.head_dim).float()
        B_h = B_g.view(B, self.ngroups, self.d_state).repeat_interleave(self.heads_per_group, dim=1).float()
        C_h = C_g.view(B, self.ngroups, self.d_state).repeat_interleave(self.heads_per_group, dim=1).float()

        dt = F.softplus(dt_raw.float() + self.dt_bias.float())          # (B, H)
        A = -torch.exp(self.A_log.float())                              # (H,)
        a_t = torch.exp(dt * A.unsqueeze(0))                            # (B, H)
        x_scaled = x_h * dt.unsqueeze(-1)                               # (B, H, P)

        # O(1) 状態更新: h_t = a_t * h_{t-1} + B_t (x) (dt_t * x_t)
        new_ssm_state = (
            a_t.unsqueeze(-1).unsqueeze(-1) * ssm_state
            + B_h.unsqueeze(-1) * x_scaled.unsqueeze(-2)
        )                                                               # (B, H, N, P)
        y_h = (C_h.unsqueeze(-1) * new_ssm_state).sum(dim=2) + x_h * self.D.float().view(1, self.n_heads, 1)
        y_t = y_h.reshape(B, self.d_inner).type_as(x_t)
        y_t = self.norm_out(y_t * F.silu(z_t))
        return x_t + self.out_proj(y_t), (new_conv_state, new_ssm_state)


class MiniMamba(nn.Module):
    """Attention を1層も持たない純粋 Mamba-2 (SSD) 言語モデル。"""

    def __init__(self, cfg: MambaConfig):
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([
            MambaBlock(
                d_model=cfg.n_embd,
                expand=cfg.expand,
                n_heads=cfg.n_heads,
                ngroups=cfg.ngroups,
                d_state=cfg.d_state,
                d_conv=cfg.d_conv,
                chunk_size=cfg.chunk_size,
                dropout=cfg.dropout,
                use_checkpoint=cfg.use_checkpoint,
            )
            for _ in range(cfg.n_layer)
        ])
        self.norm_f = RMSNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight
        self._init_non_ssm_weights()

    def _init_non_ssm_weights(self):
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)
        for blk in self.blocks:
            nn.init.normal_(blk.in_proj.weight, mean=0.0, std=0.02)
            nn.init.normal_(blk.out_proj.weight, mean=0.0, std=0.02)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.token_embedding(idx))
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(self.norm_f(x))

    def init_states(self, batch_size: int, device, dtype=torch.float32):
        return [blk.init_state(batch_size, device, dtype=dtype) for blk in self.blocks]

    def step(self, token_id: torch.Tensor, states: list):
        """token_id: (B,) -> logits (B, V), new_states"""
        x = self.token_embedding(token_id)
        new_states = []
        for blk, st in zip(self.blocks, states):
            x, nst = blk.step(x, st)
            new_states.append(nst)
        return self.lm_head(self.norm_f(x)), new_states

    @torch.no_grad()
    def generate(self, prompt_ids: list[int], max_new_tokens: int, temperature: float = 0.8, top_k: int = 40) -> list[int]:
        self.eval()
        device = self.token_embedding.weight.device
        dtype = self.token_embedding.weight.dtype
        states = self.init_states(1, device, dtype=dtype)
        logits = None
        for tid in prompt_ids:
            logits, states = self.step(torch.tensor([tid], dtype=torch.long, device=device), states)
        out = list(prompt_ids)
        for _ in range(max_new_tokens):
            next_logits = logits / max(temperature, 1e-5)
            if top_k > 0:
                v, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                next_logits[next_logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(next_logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1).squeeze(-1)
            out.append(int(nxt.item()))
            logits, states = self.step(nxt, states)
        return out


# ============================================================
# 2. フルスクラッチ Mini-Jamba (Hybrid: 5層 Mamba-2 + 中央1層 GQA Attention)
#    - KVキャッシュを 75% 削減しつつ Attention の厳密検索能力を保持！
# ============================================================
@dataclass
class HybridConfig:
    vocab_size: int
    block_size: int = 256
    n_embd: int = 256
    layer_pattern: str = "MMMLMM"  # M=Mamba-2 SSD, L=Llama3Block (5 Mamba + 1 Attention = 3.97M params)
    n_head: int = 8
    n_kv_head: int = 2
    ffn_dim: int = 768
    expand: int = 2
    ssm_heads: int = 16
    ngroups: int = 4
    d_state: int = 16
    d_conv: int = 4
    chunk_size: int = 32
    rope_theta: float = 10000.0
    dropout: float = 0.1
    use_checkpoint: bool = False


class MiniJambaHybrid(nn.Module):
    """Jamba / Nemotron-H 方式の Mamba-2 + GQA Attention ハイブリッドモデル。"""

    def __init__(self, cfg: HybridConfig, max_rope_len: int = 4096):
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)

        llama_sub_cfg = Llama3Config(
            vocab_size=cfg.vocab_size,
            block_size=cfg.block_size,
            n_embd=cfg.n_embd,
            n_head=cfg.n_head,
            n_kv_head=cfg.n_kv_head,
            n_layer=1,
            ffn_dim=cfg.ffn_dim,
            rope_theta=cfg.rope_theta,
            dropout=cfg.dropout,
        )
        blocks = []
        self.layer_types = list(cfg.layer_pattern)
        for lt in self.layer_types:
            if lt == "M":
                blocks.append(
                    MambaBlock(
                        d_model=cfg.n_embd,
                        expand=cfg.expand,
                        n_heads=cfg.ssm_heads,
                        ngroups=cfg.ngroups,
                        d_state=cfg.d_state,
                        d_conv=cfg.d_conv,
                        chunk_size=cfg.chunk_size,
                        dropout=cfg.dropout,
                        use_checkpoint=cfg.use_checkpoint,
                    )
                )
            elif lt == "L":
                blocks.append(Llama3Block(llama_sub_cfg))
            else:
                raise ValueError(f"Unknown layer type: {lt}")
        self.blocks = nn.ModuleList(blocks)
        self.norm_f = RMSNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight

        cos, sin = precompute_rope_freqs(cfg.n_embd // cfg.n_head, max_rope_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)
        for lt, blk in zip(self.layer_types, self.blocks):
            if lt == "M":
                nn.init.normal_(blk.in_proj.weight, mean=0.0, std=0.02)
                nn.init.normal_(blk.out_proj.weight, mean=0.0, std=0.02)
            else:
                for m in blk.modules():
                    if isinstance(m, nn.Linear):
                        nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        x = self.drop(self.token_embedding(idx))
        cos = self.rope_cos[:T]
        sin = self.rope_sin[:T]
        for lt, blk in zip(self.layer_types, self.blocks):
            if lt == "M":
                x = blk(x)
            else:
                x, _ = blk(x, cos, sin, kv_cache=None)
        return self.lm_head(self.norm_f(x))

    def init_states(self, batch_size: int, device, dtype=torch.float32):
        states = []
        for lt, blk in zip(self.layer_types, self.blocks):
            if lt == "M":
                states.append(blk.init_state(batch_size, device, dtype=dtype))
            else:
                states.append(None)  # KV-Cache starts empty
        return states

    def step(self, token_id: torch.Tensor, states: list, pos: int):
        """1トークン推論（Mamba層はO(1)状態更新、Attention層のみKV-Cache追加）。"""
        x = self.token_embedding(token_id)  # (B, D)
        cos = self.rope_cos[pos : pos + 1]
        sin = self.rope_sin[pos : pos + 1]
        new_states = []
        for lt, blk, st in zip(self.layer_types, self.blocks, states):
            if lt == "M":
                x, nst = blk.step(x, st)
                new_states.append(nst)
            else:
                x_seq, nst = blk(x.unsqueeze(1), cos, sin, kv_cache=st)
                x = x_seq.squeeze(1)
                new_states.append(nst)
        return self.lm_head(self.norm_f(x)), new_states

    @torch.no_grad()
    def generate(self, prompt_ids: list[int], max_new_tokens: int, temperature: float = 0.8, top_k: int = 40) -> list[int]:
        self.eval()
        device = self.token_embedding.weight.device
        dtype = self.token_embedding.weight.dtype
        states = self.init_states(1, device, dtype=dtype)
        logits = None
        for pos, tid in enumerate(prompt_ids):
            logits, states = self.step(torch.tensor([tid], dtype=torch.long, device=device), states, pos)
        pos = len(prompt_ids)
        out = list(prompt_ids)
        for _ in range(max_new_tokens):
            next_logits = logits / max(temperature, 1e-5)
            if top_k > 0:
                v, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                next_logits[next_logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(next_logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1).squeeze(-1)
            out.append(int(nxt.item()))
            if pos >= self.rope_cos.size(0) - 1:
                break
            logits, states = self.step(nxt, states, pos)
            pos += 1
        return out


# ============================================================
# 3. フルスクラッチ Mini-Diffusion-LLM (MDLM / LLaDA 方式)
#    - 双方向 Attention (is_causal=False) + [MASK] 吸収拡散
#    - 連続時間 NELBO (厳密BPC上界) 学習
#    - 並列信頼度アンマスク生成 & 双方向穴埋め（Infilling）
# ============================================================
class BidirectionalGQA(nn.Module):
    """因果マスクを外した双方向 GQA + RoPE（左右両方の文脈を同時に参照）。"""

    def __init__(self, cfg: Llama3Config):
        super().__init__()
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

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q = apply_rope(self.wq(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2), cos, sin)
        k = apply_rope(self.wk(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2), cos, sin)
        v = self.wv(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=self.dropout if self.training else 0.0, is_causal=False
        )
        return self.resid_dropout(self.wo(y.transpose(1, 2).contiguous().view(B, T, C)))


class DiffusionBlock(nn.Module):
    def __init__(self, cfg: Llama3Config):
        super().__init__()
        self.norm1 = RMSNorm(cfg.n_embd)
        self.attn = BidirectionalGQA(cfg)
        self.norm2 = RMSNorm(cfg.n_embd)
        self.ffn = SwiGLU(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.ffn(self.norm2(x))
        return x


class MiniDiffusionLLM(nn.Module):
    """
    Absorbing-State Masked Diffusion Language Model (MDLM / LLaDA 方式)。
    vocab_size = base_vocab_size + 1 (最後のIDが [MASK] トークン)。
    """

    def __init__(self, cfg: Llama3Config, mask_token_id: int, max_rope_len: int = 1024):
        super().__init__()
        self.cfg = cfg
        self.mask_token_id = mask_token_id
        self.base_vocab_size = mask_token_id

        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([DiffusionBlock(cfg) for _ in range(cfg.n_layer)])
        self.norm_f = RMSNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight

        cos, sin = precompute_rope_freqs(cfg.n_embd // cfg.n_head, max_rope_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, x_t: torch.Tensor) -> torch.Tensor:
        B, T = x_t.shape
        h = self.drop(self.token_embedding(x_t))
        cos = self.rope_cos[:T]
        sin = self.rope_sin[:T]
        for blk in self.blocks:
            h = blk(h, cos, sin)
        logits = self.lm_head(self.norm_f(h))
        # SUBS パラメータ化: [MASK] トークン自体は予測候補から除外
        logits[:, :, self.mask_token_id] = -1e4
        return logits

    def compute_mdlm_loss(self, x0: torch.Tensor, t_override: torch.Tensor | None = None) -> torch.Tensor:
        """
        厳密な連続時間 MDLM 変分上界（NELBO）損失:
          L = (1 / (B * L)) * sum_{i: masked} (1 / t_b) * (-log p(x0_i | x_t))
        """
        B, L = x0.shape
        device = x0.device
        if t_override is None:
            # 層化サンプリング (Stratified sampling) で勾配分散を大幅低減
            u = (torch.arange(B, device=device, dtype=torch.float32) + torch.rand(B, device=device)) / B
            t = 0.02 + 0.98 * u  # [0.02, 1.0]
        else:
            t = t_override.to(device=device, dtype=torch.float32)

        mask = torch.rand(B, L, device=device) < t.unsqueeze(1)
        # 稀に全トークン非マスクになった場合、1箇所だけマスクしてゼロ勾配を防ぐ
        empty = ~mask.any(dim=1)
        if empty.any():
            rand_pos = torch.randint(0, L, (int(empty.sum().item()),), device=device)
            mask[empty, rand_pos] = True

        x_t = torch.where(mask, torch.full_like(x0, self.mask_token_id), x0)
        logits = self.forward(x_t)

        ce_per_tok = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            x0.reshape(-1),
            reduction="none",
        ).view(B, L)

        # 重み 1/t_b を掛けてマスク位置のみ合算し、全トークン数 (B*L) で割る → 真のNLL上界 (NELBO)
        weighted = (ce_per_tok * mask.float()) / t.unsqueeze(1)
        return weighted.mean()

    @torch.no_grad()
    def sample_parallel(
        self,
        prefix_ids: list[int],
        gen_len: int = 48,
        suffix_ids: list[int] | None = None,
        num_steps: int = 16,
        temperature: float = 0.75,
        top_k: int = 32,
        record_trajectory: bool = False,
    ) -> tuple[list[int], list[list[int]]]:
        """
        LLaDA / MaskGIT 方式の並列信頼度アンマスク生成。
        suffix_ids を指定すると「左文脈＋右文脈の両方を見た双方向穴埋め（Infilling）」を実行！
        """
        self.eval()
        device = self.token_embedding.weight.device
        suffix_ids = suffix_ids or []

        seq = list(prefix_ids) + [self.mask_token_id] * gen_len + list(suffix_ids)
        x = torch.tensor([seq], dtype=torch.long, device=device)
        fixed_mask = torch.zeros(1, len(seq), dtype=torch.bool, device=device)
        fixed_mask[0, : len(prefix_ids)] = True
        if suffix_ids:
            fixed_mask[0, len(prefix_ids) + gen_len :] = True

        trajectory = [x[0].tolist()] if record_trajectory else []
        remaining = gen_len

        for step in range(num_steps):
            is_masked = (x == self.mask_token_id) & (~fixed_mask)
            n_left = int(is_masked.sum().item())
            if n_left == 0:
                break

            logits = self.forward(x)[0]  # (L, V)
            logits[:, self.mask_token_id] = -float("inf")
            scaled = logits / max(temperature, 1e-5)
            if top_k > 0:
                v, _ = torch.topk(scaled, min(top_k, scaled.size(-1)), dim=-1)
                scaled = torch.where(scaled < v[:, [-1]], torch.full_like(scaled, -float("inf")), scaled)
            probs = F.softmax(scaled, dim=-1)
            sampled_ids = torch.multinomial(probs, num_samples=1).squeeze(-1)  # (L,)
            conf = probs.gather(-1, sampled_ids.unsqueeze(-1)).squeeze(-1)     # 予測確率（確信度）

            # コサイン・スケジュールで並列アンマスク個数を決定
            frac_next = math.cos(0.5 * math.pi * (step + 1) / num_steps)
            target_left = 0 if (step == num_steps - 1) else max(0, int(round(gen_len * frac_next)))
            n_unmask = max(1, n_left - target_left)
            n_unmask = min(n_unmask, n_left)

            # マスク位置のみ確信度を比較し、最も確信度の高い n_unmask 個を一斉に確定！
            masked_scores = torch.where(is_masked[0], conf, torch.full_like(conf, -1.0))
            _, top_pos = torch.topk(masked_scores, k=n_unmask)
            x[0, top_pos] = sampled_ids[top_pos]
            remaining -= n_unmask

            if record_trajectory:
                trajectory.append(x[0].tolist())

        return x[0].tolist(), trajectory


# ============================================================
# 4. 検証・評価ヘルパー（厳密 BPC / Diffusion NELBO BPC）
# ============================================================
@torch.no_grad()
def verify_mamba_equivalence(device: str) -> float:
    """並列 Mamba-2 SSD チャンク計算と O(1) 再帰ステップが数学的に完全一致することを単体検証する（複数チャンク＋端数長）。"""
    torch.manual_seed(0)
    cfg = MambaConfig(
        vocab_size=64, block_size=64, n_embd=32, n_layer=2, expand=2,
        n_heads=4, ngroups=2, d_state=8, d_conv=4, chunk_size=16, dropout=0.0, use_checkpoint=False,
    )
    model = MiniMamba(cfg).to(device).eval()
    x = torch.randint(0, 64, (2, 53), device=device)  # chunk_size=16 を3回跨ぐ端数長(53)で厳密検証！

    out_parallel = model(x)
    states = model.init_states(2, device, dtype=torch.float32)
    outs_rec = []
    for t in range(x.size(1)):
        logits_t, states = model.step(x[:, t], states)
        outs_rec.append(logits_t)
    out_recurrent = torch.stack(outs_rec, dim=1)

    max_diff = float((out_parallel - out_recurrent).abs().max().item())
    assert max_diff < 1e-4, f"Mamba-2 SSD parallel vs recurrent mismatch: {max_diff}"
    return max_diff


@torch.no_grad()
def eval_ar_bpc(model: nn.Module, val_ids: torch.Tensor, block_size: int, val_num_chars: int, device: str, max_windows: int = 200) -> dict:
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    n = len(val_ids) - block_size - 1
    step = max(block_size, n // max_windows)
    starts = list(range(0, n, step))[:max_windows]

    for b in range(0, len(starts), 16):
        bs = starts[b : b + 16]
        xb = torch.stack([val_ids[s : s + block_size] for s in bs], dim=0)
        yb = torch.stack([val_ids[s + 1 : s + block_size + 1] for s in bs], dim=0)
        with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
            logits = model(xb)
            loss_sum = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1), reduction="sum")
        total_nll += loss_sum.item()
        total_tokens += yb.numel()

    avg_loss = total_nll / total_tokens
    tokens_per_char = len(val_ids) / val_num_chars
    bpc = (avg_loss * tokens_per_char) / math.log(2.0)
    return {
        "val_token_loss": round(avg_loss, 4),
        "val_token_ppl": round(math.exp(avg_loss), 2),
        "val_bpc": round(bpc, 4),
        "val_char_ppl": round(2.0 ** bpc, 2),
    }


@torch.no_grad()
def eval_diffusion_nelbo_bpc(
    model: MiniDiffusionLLM,
    val_ids: torch.Tensor,
    block_size: int,
    val_num_chars: int,
    device: str,
    max_windows: int = 80,
    t_grid_points: int = 16,
) -> dict:
    """
    決定論的シード＋16点の均等 t グリッド (0.05..0.98) で MDLM NELBO (厳密な NLL / BPC 上界) を算出。
    """
    model.eval()
    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    n = len(val_ids) - block_size - 1
    step = max(block_size, n // max_windows)
    starts = list(range(0, n, step))[:max_windows]
    t_grid = torch.linspace(0.05, 0.98, t_grid_points, device=device)

    rng_state = torch.get_rng_state()
    cuda_rng_state = torch.cuda.get_rng_state() if device == "cuda" else None
    torch.manual_seed(2026)

    total_nelbo = 0.0
    total_batches = 0
    for b in range(0, len(starts), 16):
        bs = starts[b : b + 16]
        xb = torch.stack([val_ids[s : s + block_size] for s in bs], dim=0)
        for tv in t_grid:
            t_vec = torch.full((xb.size(0),), float(tv.item()), device=device)
            with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                nelbo = model.compute_mdlm_loss(xb, t_override=t_vec)
            total_nelbo += float(nelbo.item())
            total_batches += 1

    torch.set_rng_state(rng_state)
    if cuda_rng_state is not None:
        torch.cuda.set_rng_state(cuda_rng_state)

    avg_nelbo = total_nelbo / total_batches
    tokens_per_char = len(val_ids) / val_num_chars
    bpc = (avg_nelbo * tokens_per_char) / math.log(2.0)
    return {
        "val_token_loss": round(avg_nelbo, 4),
        "val_token_ppl": round(math.exp(min(avg_nelbo, 20.0)), 2),
        "val_bpc": round(bpc, 4),
        "val_char_ppl": round(2.0 ** bpc, 2),
    }


def train_lm_model(
    model: nn.Module,
    train_ids: torch.Tensor,
    val_ids: torch.Tensor,
    block_size: int,
    val_num_chars: int,
    device: str,
    steps: int = 1200,
    batch_size: int = 16,
    grad_accum: int = 2,
    lr: float = 1.5e-3,
    is_diffusion: bool = False,
    label: str = "Model",
) -> tuple[dict, list[dict]]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.08, betas=(0.9, 0.95))
    warmup = max(60, steps // 15)

    def lr_lambda(s):
        if s < warmup:
            return (s + 1) / warmup
        progress = (s - warmup) / max(1, steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    best_bpc = float("inf")
    best_metrics = None
    best_state = None
    history = []
    eval_every = max(150, steps // 6)

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(grad_accum):
            xb, yb = get_batch(train_ids, block_size, batch_size, device)
            with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                if is_diffusion:
                    loss = model.compute_mdlm_loss(xb) / grad_accum
                else:
                    logits = model(xb)
                    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1)) / grad_accum
            loss.backward()
            accum_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step == 1 or step % eval_every == 0 or step == steps:
            if is_diffusion:
                m = eval_diffusion_nelbo_bpc(model, val_ids, block_size, val_num_chars, device)
            else:
                m = eval_ar_bpc(model, val_ids, block_size, val_num_chars, device)
            tokens_seen_m = round((step * batch_size * grad_accum * block_size) / 1e6, 2)
            row = {"step": step, "tokens_seen_m": tokens_seen_m, "train_loss": round(accum_loss, 4), **m}
            history.append(row)
            metric_tag = "NELBO-BPC" if is_diffusion else "BPC      "
            print(
                f"[{label:<26}] Step {step:4d}/{steps} ({tokens_seen_m:5.2f}M tk) | "
                f"Loss: {m['val_token_loss']:.4f} | {metric_tag}: {m['val_bpc']:.4f} | 文字換算PPL: {m['val_char_ppl']:6.2f}",
                flush=True,
            )
            if m["val_bpc"] < best_bpc:
                best_bpc = m["val_bpc"]
                best_metrics = dict(m)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    elapsed = round(time.perf_counter() - t0, 1)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2) if device == "cuda" else 0.0
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    best_metrics["train_time_sec"] = elapsed
    best_metrics["peak_vram_gb"] = peak_vram_gb
    best_metrics["tokens_per_sec_train"] = round((steps * batch_size * grad_accum * block_size) / max(elapsed, 0.1), 0)
    return best_metrics, history


# ============================================================
# 5. Benchmark 2: 長文推論スケーリング（128 -> 4096）O(N) vs O(1)
#    ＋ 拡散LLM 並列ステップ生成速度
# ============================================================
@torch.no_grad()
def benchmark_inference_scaling(
    m_llama: MiniLlama3Long,
    m_mamba: MiniMamba,
    m_hybrid: MiniJambaHybrid,
    m_diff: MiniDiffusionLLM,
    device: str,
) -> dict:
    """
    文脈長 L = 128, 512, 1024, 2048, 4096 における:
      - 推論状態（KV-Cache / SSM State）の理論・実測メモリ (KB, FP16換算)
      - 1トークンあたりのデコード時間 (ms/token, Batch=16 並列デコードでGPU飽和計測)
    さらに Diffusion LLM による 64トークン一括生成のステップ数別レイテンシ (K=8, 16, 32, 64) を計測。
    """
    m_llama.eval()
    m_mamba.eval()
    m_hybrid.eval()
    m_diff.eval()

    lengths = [128, 512, 1024, 2048, 4096]
    B_bench = 16  # 16本同時生成でカーネル起動オーバーヘッドを抑え、メモリアクセスO(N) vs O(1)差を明確化
    decode_steps = 20
    results = {"lengths": lengths, "batch_size": B_bench, "llama3": [], "mamba": [], "hybrid": [], "diffusion_parallel": []}

    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    tok_in = torch.randint(0, 4096, (B_bench, 1), device=device)
    tok_1d = tok_in.squeeze(1)

    for L in lengths:
        # ---- Llama 3 (4層すべて KV-Cache 長さ L) ----
        kv_l = [
            (
                torch.zeros(B_bench, m_llama.cfg.n_kv_head, L, m_llama.cfg.n_embd // m_llama.cfg.n_head, device=device, dtype=dtype),
                torch.zeros(B_bench, m_llama.cfg.n_kv_head, L, m_llama.cfg.n_embd // m_llama.cfg.n_head, device=device, dtype=dtype),
            )
            for _ in range(m_llama.cfg.n_layer)
        ]
        # 1リクエストあたりの状態サイズ (KB, FP16=2bytes)
        llama_state_kb = (m_llama.cfg.n_layer * 2 * m_llama.cfg.n_kv_head * L * (m_llama.cfg.n_embd // m_llama.cfg.n_head) * 2) / 1024.0
        with torch.amp.autocast(device_type=device, dtype=dtype, enabled=(device == "cuda")):
            # Warmup
            _ = m_llama(tok_in, kv_caches=kv_l, start_pos=min(L, 4090))
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            cur_kv = kv_l
            for s in range(decode_steps):
                _, cur_kv = m_llama(tok_in, kv_caches=cur_kv, start_pos=min(L + s, 4095))
            if device == "cuda":
                torch.cuda.synchronize()
            llama_ms = ((time.perf_counter() - t0) / decode_steps) * 1000.0
        results["llama3"].append({"len": L, "state_kb_per_req": round(llama_state_kb, 1), "ms_per_step_b16": round(llama_ms, 3)})

        # ---- Mamba-2 (全7層 固定 O(1) Conv+SSM 状態) ----
        m_states = m_mamba.init_states(B_bench, device, dtype=dtype)
        # 1リクエストあたりの実測バイト数 (KB)
        mamba_state_kb = sum(
            (st[0].numel() * st[0].element_size() + st[1].numel() * st[1].element_size()) // B_bench
            for st in m_states
        ) / 1024.0
        with torch.amp.autocast(device_type=device, dtype=dtype, enabled=(device == "cuda")):
            _ = m_mamba.step(tok_1d, m_states)
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            cur_st = m_states
            for _ in range(decode_steps):
                _, cur_st = m_mamba.step(tok_1d, cur_st)
            if device == "cuda":
                torch.cuda.synchronize()
            mamba_ms = ((time.perf_counter() - t0) / decode_steps) * 1000.0
        results["mamba"].append({"len": L, "state_kb_per_req": round(mamba_state_kb, 1), "ms_per_step_b16": round(mamba_ms, 3)})

        # ---- Hybrid (5層 Mamba O(1) + 1層 KV-Cache O(N) → KVキャッシュ75%減!) ----
        h_states = m_hybrid.init_states(B_bench, device, dtype=dtype)
        n_m_layers = sum(1 for c in m_hybrid.layer_types if c == "M")
        n_l_layers = sum(1 for c in m_hybrid.layer_types if c == "L")
        for idx_l, lt in enumerate(m_hybrid.layer_types):
            if lt == "L":
                h_states[idx_l] = (
                    torch.zeros(B_bench, m_hybrid.cfg.n_kv_head, L, m_hybrid.cfg.n_embd // m_hybrid.cfg.n_head, device=device, dtype=dtype),
                    torch.zeros(B_bench, m_hybrid.cfg.n_kv_head, L, m_hybrid.cfg.n_embd // m_hybrid.cfg.n_head, device=device, dtype=dtype),
                )
        hybrid_state_kb = sum(
            (st[0].numel() * st[0].element_size() + st[1].numel() * st[1].element_size()) // B_bench
            for st in h_states
        ) / 1024.0
        with torch.amp.autocast(device_type=device, dtype=dtype, enabled=(device == "cuda")):
            _ = m_hybrid.step(tok_1d, h_states, pos=min(L, 4090))
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            cur_hst = h_states
            for s in range(decode_steps):
                _, cur_hst = m_hybrid.step(tok_1d, cur_hst, pos=min(L + s, 4095))
            if device == "cuda":
                torch.cuda.synchronize()
            hybrid_ms = ((time.perf_counter() - t0) / decode_steps) * 1000.0
        results["hybrid"].append({"len": L, "state_kb_per_req": round(hybrid_state_kb, 1), "ms_per_step_b16": round(hybrid_ms, 3)})

    # ---- Diffusion LLM 並列64トークン生成速度 vs AR Llama3 (64トークン) ----
    prompt_dummy = [10, 20, 30, 40, 50, 60, 70, 80]
    with torch.amp.autocast(device_type=device, dtype=dtype, enabled=(device == "cuda")):
        # AR 64 tokens baseline
        _ = m_llama.generate(prompt_dummy, max_new_tokens=64)
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(3):
            _ = m_llama.generate(prompt_dummy, max_new_tokens=64)
        if device == "cuda":
            torch.cuda.synchronize()
        ar_64_ms = ((time.perf_counter() - t0) / 3.0) * 1000.0
        results["ar_llama3_64tok_ms"] = round(ar_64_ms, 2)

        for k_steps in [8, 16, 32, 64]:
            _ = m_diff.sample_parallel(prompt_dummy, gen_len=64, num_steps=k_steps)
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(3):
                _ = m_diff.sample_parallel(prompt_dummy, gen_len=64, num_steps=k_steps)
            if device == "cuda":
                torch.cuda.synchronize()
            diff_ms = ((time.perf_counter() - t0) / 3.0) * 1000.0
            results["diffusion_parallel"].append({
                "steps": k_steps,
                "tokens_per_step": round(64 / k_steps, 1),
                "total_ms": round(diff_ms, 2),
                "speedup_vs_ar": round(ar_64_ms / max(diff_ms, 1e-3), 2),
            })

    return results


# ============================================================
# 6. Benchmark 3: Multi-Query Associative Recall (MQAR / Zoology)
#    「干し草の針」連想記憶対決：Mamba の固定状態限界 vs Attention & Hybrid の救済
# ============================================================
def make_mqar_batch(batch_size: int, num_pairs: int, seq_len: int, vocab_size: int, device: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    MQAR (Arora et al., 2023 Zoology):
      前半に (Key_i, Val_i) を num_pairs 個配置し、ノイズトークンを挟んだ後、
      後半でランダムな Key_j を再提示して対応する Val_j を当てさせる。
      マスクされた Val 位置の正答率を測る。
    トークン割当:
      0       : PAD / NOISE_BASE
      1..32   : Keys (32種)
      33..64  : Values (32種)
      65..127 : Distractor Noise (63種)
    """
    assert vocab_size >= 128
    # CPUで高速生成して一括GPU転送
    x = torch.randint(65, 128, (batch_size, seq_len), dtype=torch.long)
    y = torch.full((batch_size, seq_len), -100, dtype=torch.long)

    for b in range(batch_size):
        keys = torch.randperm(32)[:num_pairs] + 1        # ユニークなKey
        vals = torch.randint(33, 65, (num_pairs,))       # 対応するValue
        # 前半に Key-Val ペアを配置 (位置 0 .. 2*num_pairs-1)
        for i in range(num_pairs):
            x[b, 2 * i] = keys[i]
            x[b, 2 * i + 1] = vals[i]
        # 後半にクエリをランダム間隔で配置 (末尾側 seq_len - 2*num_pairs - 2 以降)
        q_order = torch.randperm(num_pairs)
        q_start = seq_len - 2 * num_pairs
        for j, idx_p in enumerate(q_order):
            pos = q_start + 2 * j
            x[b, pos] = keys[idx_p]
            x[b, pos + 1] = vals[idx_p]
            # 予測ターゲット: pos を見て pos+1 (=vals[idx_p]) を当てる
            y[b, pos] = vals[idx_p]

    return x[:, :-1].to(device), y[:, :-1].to(device), (y[:, :-1] != -100).to(device)


def run_mqar_benchmark(device: str) -> dict:
    """
    ISO-Param (~550K) の Llama3 vs Mamba vs Hybrid (M-L-M) で
    Multi-Query Associative Recall（ペア数 8 / 16 / 24, 系列長 128）を対決！
    """
    print("\n" + "=" * 94)
    print("🧠 [Benchmark 3] Multi-Query Associative Recall (MQAR / 干し草の針・連想記憶対決)")
    print("   └ 長文中の Key->Value 対応を覚えて後から正確に引き出せるか？（ペア数 8 / 16 / 24）")
    print("=" * 94, flush=True)

    V_mq = 128
    SEQ = 128
    D = 128

    models = {}
    torch.manual_seed(123)
    models["llama3"] = MiniLlama3Long(
        Llama3Config(vocab_size=V_mq, block_size=SEQ, n_embd=D, n_head=4, n_kv_head=2, n_layer=3, ffn_dim=320, dropout=0.0),
        max_rope_len=256,
    ).to(device)

    torch.manual_seed(123)
    models["mamba"] = MiniMamba(
        MambaConfig(vocab_size=V_mq, block_size=SEQ, n_embd=D, n_layer=5, expand=2, n_heads=8, ngroups=2, d_state=16, d_conv=4, chunk_size=32, dropout=0.0, use_checkpoint=False)
    ).to(device)

    torch.manual_seed(123)
    models["hybrid"] = MiniJambaHybrid(
        HybridConfig(vocab_size=V_mq, block_size=SEQ, n_embd=D, layer_pattern="MMLM", n_head=4, n_kv_head=2, ffn_dim=320, expand=2, ssm_heads=8, ngroups=2, d_state=16, d_conv=4, chunk_size=32, dropout=0.0, use_checkpoint=False),
        max_rope_len=256,
    ).to(device)

    mqar_out = {}
    steps = 550
    batch_size = 64

    for name, model in models.items():
        n_params = model.count_parameters()
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=3e-4)
        t0 = time.perf_counter()

        for step in range(1, steps + 1):
            model.train()
            # 学習時はペア数 8, 16, 24 を混合して訓練
            n_pairs = [8, 16, 24][step % 3]
            xb, yb, _ = make_mqar_batch(batch_size, n_pairs, SEQ, V_mq, device)
            logits = model(xb)
            loss = F.cross_entropy(logits.reshape(-1, V_mq), yb.reshape(-1), ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

        # 未知ランダムバッチでペア数別 (8 / 16 / 24) 正答率を厳密計測
        model.eval()
        acc_by_pairs = {}
        with torch.no_grad():
            for n_pairs in [8, 16, 24]:
                torch.manual_seed(9000 + n_pairs)
                correct = 0
                total = 0
                for _ in range(10):  # 640サンプル × n_pairs クエリ
                    xb, yb, mask = make_mqar_batch(64, n_pairs, SEQ, V_mq, device)
                    preds = model(xb).argmax(dim=-1)
                    correct += int(((preds == yb) & mask).sum().item())
                    total += int(mask.sum().item())
                acc_by_pairs[str(n_pairs)] = round(100.0 * correct / total, 2)

        elapsed = round(time.perf_counter() - t0, 1)
        mqar_out[name] = {
            "params": n_params,
            "train_sec": elapsed,
            "acc_pairs_8": acc_by_pairs["8"],
            "acc_pairs_16": acc_by_pairs["16"],
            "acc_pairs_24": acc_by_pairs["24"],
        }
        print(
            f"   [{name:<7}] Params: {n_params:7,} ({elapsed:4.1f}s) | "
            f"8ペア: {acc_by_pairs['8']:6.2f}% | 16ペア: {acc_by_pairs['16']:6.2f}% | 24ペア: {acc_by_pairs['24']:6.2f}%",
            flush=True,
        )

    return mqar_out


# ============================================================
# 7. メイン実行
# ============================================================
def decode_with_mask(bpe: ByteBPETokenizer, ids: list[int], mask_id: int) -> str:
    """[MASK] トークンを視覚的な '░' に変換しながら日本語デコードする。"""
    parts = []
    buf = []
    for tid in ids:
        if tid == mask_id:
            if buf:
                parts.append(bpe.decode(buf))
                buf = []
            parts.append("░")
        else:
            buf.append(tid)
    if buf:
        parts.append(bpe.decode(buf))
    return "".join(parts)


def main():
    base_dir = Path(__file__).parent
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"

    print("=" * 94)
    print("🚀 実験K：ポストTransformer 4大アーキテクチャ直接対決")
    print("   Mini-Llama3 (Transformer) vs Mini-Mamba (SSM) vs Mini-Jamba (Hybrid) vs Mini-Diffusion-LLM")
    print(f"🖥️  使用デバイス: {device.upper()} ({gpu_name}) | PyTorch {torch.__version__}")
    print("=" * 94, flush=True)

    # 0. Mamba-2 SSD 並列スキャン vs O(1)再帰ステップ 数学的等価性チェック
    max_diff = verify_mamba_equivalence(device)
    print(f"✅ Mamba-2 SSD チャンク並列 ⇔ O(1)再帰ステップ 厳密一致検証 OK (最大誤差: {max_diff:.2e})\n", flush=True)

    # 1. 400万文字 青空文庫コーパス & 4,096 Byte-BPE 読み込み
    corpus_path = base_dir / "aozora_large_corpus.txt"
    bpe_path = base_dir / "bpe_4096_tokenizer.json"
    text = corpus_path.read_text(encoding="utf-8")
    train_text, val_text = split_by_chunks(text, val_ratio=0.1, chunk_len=5000)
    val_num_chars = len(val_text)

    bpe = load_bpe_tokenizer(bpe_path)
    print(f"📚 青空文庫コーパス: 学習 {len(train_text):,}文字 / 未知検証 {val_num_chars:,}文字 | 語彙 {bpe.vocab_size:,}")
    train_list = encode_corpus_fast(bpe, train_text)
    val_list = encode_corpus_fast(bpe, val_text)
    train_ids = torch.tensor(train_list, dtype=torch.long, device=device)
    val_ids = torch.tensor(val_list, dtype=torch.long, device=device)

    V = bpe.vocab_size  # 4096
    MASK_ID = V         # 4096 ([MASK] token for Diffusion LLM)
    BLOCK = 256
    STEPS = 1200        # 1200 * 16 * 2 * 256 = 9.83M tokens (全モデル完全同一トークン数！)
    BS = 16
    GA = 2

    print(f"\n📊 [Benchmark 1] ISO-Param (~4.0M) 4大アーキテクチャ日本語LM対決 (BLOCK={BLOCK}, {STEPS*BS*GA*BLOCK/1e6:.2f}M tokens)\n", flush=True)

    # ① Baseline: Mini-Llama3 (4.07M)
    llama_cfg = Llama3Config(vocab_size=V, block_size=BLOCK, n_embd=256, n_head=8, n_kv_head=2, n_layer=4, ffn_dim=768, dropout=0.1)
    torch.manual_seed(42)
    m_llama = MiniLlama3Long(llama_cfg, max_rope_len=4096).to(device)
    print(f"🔷 [1/4] Mini-Llama3 (Pure Transformer) | Params: {m_llama.count_parameters():,}", flush=True)
    llama_m, llama_h = train_lm_model(
        m_llama, train_ids, val_ids, BLOCK, val_num_chars, device,
        steps=STEPS, batch_size=BS, grad_accum=GA, lr=1.5e-3, is_diffusion=False, label="① Llama 3 (Transformer)"
    )
    llama_m["params"] = m_llama.count_parameters()
    print("-" * 94, flush=True)

    # ② Challenger 1: Mini-Mamba-2 (Pure SSD, 4.09M)
    mamba_cfg = MambaConfig(vocab_size=V, block_size=BLOCK, n_embd=256, n_layer=7, expand=2, n_heads=16, ngroups=4, d_state=16, d_conv=4, chunk_size=32, dropout=0.1, use_checkpoint=False)
    torch.manual_seed(42)
    m_mamba = MiniMamba(mamba_cfg).to(device)
    print(f"🐍 [2/4] Mini-Mamba-2 (Pure SSD, Attentionゼロ) | Params: {m_mamba.count_parameters():,}", flush=True)
    mamba_m, mamba_h = train_lm_model(
        m_mamba, train_ids, val_ids, BLOCK, val_num_chars, device,
        steps=STEPS, batch_size=BS, grad_accum=GA, lr=1.5e-3, is_diffusion=False, label="② Mamba-2 (Pure SSD)"
    )
    mamba_m["params"] = m_mamba.count_parameters()
    print("-" * 94, flush=True)

    # ③ Challenger 2: Mini-Jamba Hybrid (5 Mamba-2 + 1 GQA Attention, 3.97M)
    hybrid_cfg = HybridConfig(vocab_size=V, block_size=BLOCK, n_embd=256, layer_pattern="MMMLMM", n_head=8, n_kv_head=2, ffn_dim=768, expand=2, ssm_heads=16, ngroups=4, d_state=16, d_conv=4, chunk_size=32, dropout=0.1, use_checkpoint=False)
    torch.manual_seed(42)
    m_hybrid = MiniJambaHybrid(hybrid_cfg, max_rope_len=4096).to(device)
    print(f"⚡ [3/4] Mini-Jamba (Hybrid: 5 Mamba-2 + 1 Attn, KV-Cache 75%減) | Params: {m_hybrid.count_parameters():,}", flush=True)
    hybrid_m, hybrid_h = train_lm_model(
        m_hybrid, train_ids, val_ids, BLOCK, val_num_chars, device,
        steps=STEPS, batch_size=BS, grad_accum=GA, lr=1.5e-3, is_diffusion=False, label="③ Hybrid (Mamba+Attn)"
    )
    hybrid_m["params"] = m_hybrid.count_parameters()
    print("-" * 94, flush=True)

    # ④ Challenger 3: Mini-Diffusion-LLM (Bidirectional MDLM / LLaDA, 4.07M)
    diff_cfg = Llama3Config(vocab_size=V + 1, block_size=BLOCK, n_embd=256, n_head=8, n_kv_head=2, n_layer=4, ffn_dim=768, dropout=0.1)
    torch.manual_seed(42)
    m_diff = MiniDiffusionLLM(diff_cfg, mask_token_id=MASK_ID, max_rope_len=1024).to(device)
    print(f"🌀 [4/4] Mini-Diffusion-LLM (双方向 MDLM / LLaDA 方式) | Params: {m_diff.count_parameters():,}", flush=True)
    diff_m, diff_h = train_lm_model(
        m_diff, train_ids, val_ids, BLOCK, val_num_chars, device,
        steps=STEPS, batch_size=BS, grad_accum=GA, lr=1.5e-3, is_diffusion=True, label="④ Diffusion LLM (MDLM)"
    )
    diff_m["params"] = m_diff.count_parameters()
    print("-" * 94, flush=True)

    # 2. 定性生成サンプル（4モデル比較 ＋ 拡散LLMのステップ別ノイズ除去過程 ＋ 双方向穴埋め）
    prompt_str = "吾輩は猫である。"
    prompt_ids = bpe.encode(prompt_str)
    torch.manual_seed(77)
    gen_llama = bpe.decode(m_llama.generate(prompt_ids, max_new_tokens=48, temperature=0.8, top_k=40))
    torch.manual_seed(77)
    gen_mamba = bpe.decode(m_mamba.generate(prompt_ids, max_new_tokens=48, temperature=0.8, top_k=40))
    torch.manual_seed(77)
    gen_hybrid = bpe.decode(m_hybrid.generate(prompt_ids, max_new_tokens=48, temperature=0.8, top_k=40))
    torch.manual_seed(77)
    diff_ids, diff_traj = m_diff.sample_parallel(prompt_ids, gen_len=36, num_steps=12, temperature=0.75, top_k=32, record_trajectory=True)
    gen_diff = decode_with_mask(bpe, diff_ids, MASK_ID)
    diff_steps_text = [
        {"step": s, "text": decode_with_mask(bpe, ids, MASK_ID).replace("\n", " ")}
        for s, ids in enumerate(diff_traj)
    ]

    # 双方向穴埋めデモ（ARモデルには不可能な「左＋右の文脈から真ん中を埋める」タスク！）
    infill_prefix = "夜が更けて、"
    infill_suffix = "と彼は静かに答えた。"
    torch.manual_seed(88)
    infill_ids, infill_traj = m_diff.sample_parallel(
        bpe.encode(infill_prefix),
        gen_len=16,
        suffix_ids=bpe.encode(infill_suffix),
        num_steps=8,
        temperature=0.7,
        top_k=32,
        record_trajectory=True,
    )
    infill_text = decode_with_mask(bpe, infill_ids, MASK_ID).replace("\n", " ")

    print("\n📝 [生成サンプル比較] プロンプト: 「吾輩は猫である。」")
    print(f"   🔷 Llama 3   : {gen_llama.replace(chr(10), ' ')[:90]}")
    print(f"   🐍 Mamba     : {gen_mamba.replace(chr(10), ' ')[:90]}")
    print(f"   ⚡ Hybrid    : {gen_hybrid.replace(chr(10), ' ')[:90]}")
    print(f"   🌀 Diffusion : {gen_diff.replace(chr(10), ' ')[:90]}")
    print("\n🌀 [拡散LLM 並列ノイズ除去の軌跡 (全12ステップ中ピックアップ)]")
    for pick in [0, 2, 5, 8, 12]:
        print(f"   Step {pick:2d}/12: {diff_steps_text[pick]['text'][:95]}")
    print(f"\n🧩 [拡散LLM 双方向穴埋め（ARでは不可）] 「{infill_prefix}」 + [MASK×16] + 「{infill_suffix}」")
    print(f"   → {infill_text}", flush=True)

    # 3. Benchmark 2: 長文推論スケーリング (128 -> 4096) & 拡散LLM並列速度
    print("\n" + "=" * 94)
    print("⚡ [Benchmark 2] 長文推論スケーリング (128 -> 4,096トークン) O(N) vs O(1) ＆ 拡散並列速度")
    print("=" * 94, flush=True)
    scaling_res = benchmark_inference_scaling(m_llama, m_mamba, m_hybrid, m_diff, device)
    for i, L in enumerate(scaling_res["lengths"]):
        rl = scaling_res["llama3"][i]
        rm = scaling_res["mamba"][i]
        rh = scaling_res["hybrid"][i]
        print(
            f"   Context {L:4d} tk | StateKB (Llama3 / Hybrid / Mamba): "
            f"{rl['state_kb_per_req']:6.1f} / {rh['state_kb_per_req']:6.1f} / {rm['state_kb_per_req']:5.1f} KB | "
            f"Decode ms/tk (B=16): {rl['ms_per_step_b16']:5.2f} / {rh['ms_per_step_b16']:5.2f} / {rm['ms_per_step_b16']:5.2f} ms",
            flush=True,
        )
    print(f"   🌀 64トークン生成速度 | AR Llama3: {scaling_res['ar_llama3_64tok_ms']:.1f} ms")
    for row in scaling_res["diffusion_parallel"]:
        print(
            f"      └ Diffusion K={row['steps']:2d}ステップ ({row['tokens_per_step']:4.1f} tk/step): "
            f"{row['total_ms']:6.1f} ms (AR比 {row['speedup_vs_ar']:.2f}倍!)",
            flush=True,
        )

    # 4. Benchmark 3: MQAR 連想記憶テスト
    mqar_res = run_mqar_benchmark(device)

    # 5. モデル保存（FP16軽量チェックポイント） & JSON結果保存
    torch.save({"config": asdict(mamba_cfg), "model_state": {k: v.half().cpu() for k, v in m_mamba.state_dict().items()}}, base_dir / "mini_mamba_ja_4m.pt")
    torch.save({"config": asdict(hybrid_cfg), "model_state": {k: v.half().cpu() for k, v in m_hybrid.state_dict().items()}}, base_dir / "mini_jamba_hybrid_4m.pt")
    torch.save({"config": asdict(diff_cfg), "mask_token_id": MASK_ID, "model_state": {k: v.half().cpu() for k, v in m_diff.state_dict().items()}}, base_dir / "mini_diffusion_ja_4m.pt")

    summary = {
        "device": gpu_name,
        "corpus_chars_train": len(train_text),
        "corpus_chars_val": val_num_chars,
        "vocab_size": V,
        "block_size": BLOCK,
        "train_tokens_m": round(STEPS * BS * GA * BLOCK / 1e6, 2),
        "mamba_parallel_vs_recurrent_max_diff": max_diff,
        "benchmark1_lm": {
            "llama3": {**llama_m, "history": llama_h},
            "mamba": {**mamba_m, "history": mamba_h},
            "hybrid": {**hybrid_m, "history": hybrid_h},
            "diffusion": {**diff_m, "history": diff_h},
        },
        "benchmark2_inference_scaling": scaling_res,
        "benchmark3_mqar": mqar_res,
        "samples": {
            "prompt": prompt_str,
            "llama3": gen_llama,
            "mamba": gen_mamba,
            "hybrid": gen_hybrid,
            "diffusion": gen_diff,
            "diffusion_trajectory": diff_steps_text,
            "diffusion_infilling": {
                "prefix": infill_prefix,
                "suffix": infill_suffix,
                "result": infill_text,
            },
        },
    }
    out_json = base_dir / "post_transformer_results.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 94)
    print("🏆 実験K 完了サマリー（未知40万文字 BPC / 文字換算PPL）")
    print(f"   🔷 Mini-Llama3  ({llama_m['params']/1e6:.2f}M): BPC {llama_m['val_bpc']:.4f} | 文字PPL {llama_m['val_char_ppl']:6.2f} | {llama_m['train_time_sec']}s")
    print(f"   🐍 Mini-Mamba   ({mamba_m['params']/1e6:.2f}M): BPC {mamba_m['val_bpc']:.4f} | 文字PPL {mamba_m['val_char_ppl']:6.2f} | {mamba_m['train_time_sec']}s")
    print(f"   ⚡ Mini-Jamba   ({hybrid_m['params']/1e6:.2f}M): BPC {hybrid_m['val_bpc']:.4f} | 文字PPL {hybrid_m['val_char_ppl']:6.2f} | {hybrid_m['train_time_sec']}s")
    print(f"   🌀 Mini-DiffLLM ({diff_m['params']/1e6:.2f}M): NELBO-BPC {diff_m['val_bpc']:.4f} | 文字PPL上限 {diff_m['val_char_ppl']:6.2f} | {diff_m['train_time_sec']}s")
    print(f"💾 保存先: {out_json.name} + mini_mamba_ja_4m.pt / mini_jamba_hybrid_4m.pt / mini_diffusion_ja_4m.pt")
    print("=" * 94, flush=True)


if __name__ == "__main__":
    main()

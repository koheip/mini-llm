"""
実験O：生成系マルチモーダル「Mini-DiT（Diffusion Transformer ＋ Rectified Flow Matching）」
  ― SD3 / Flux / Sora の心臓部（adaLN-Zero DiT + Cross-Attention + CFG）を日本語プロンプト条件でフルスクラッチ構築 ―

特徴:
  1. 実験L（Mini-LLaVA）と完全同一の 64×64 アンチエイリアス SDF 視覚世界を使用
     → テキスト → Mini-DiT（画像生成） → 実験Lの学習済み Mini-LLaVA（日本語再読解）という
       「自作モデル同士の完全閉ループ（Closed-Loop Multimodal Cycle-Consistency）」を実証！
  2. ISO-Param (~5.3M) 直接対決：Rectified Flow Matching (SD3/Flux方式) vs DDPM (ε予測 + DDIM)
     → 少数ステップ（K = 2, 4, 8, 16, 32）における収束速度・画像鮮明度・Mini-LLaVA認識率を比較。
  3. Classifier-Free Guidance (CFG スケール w ∈ {1.0, 2.0, 3.0, 4.5, 7.0}) の用量反応カーブを実測。
  4. Zero-Shot 未知組合せ生成（「紫の星」「緑の十字」を学習データから完全除外）：
     学習で一度も見たことがない色×形の組合せを純粋なガウスノイズから想像描画できるか客観検証！
"""

import copy
import json
import math
import random
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from llama3_bpe_experiment import Llama3Config
from vlm_llava_experiment import (
    BACKGROUNDS,
    COLORS,
    HELD_OUT_COMBOS,
    SHAPES,
    JaVLMTokenizer,
    MiniLLaVA,
    MiniViT,
    _sdf_shape,
    make_caption,
    render_scene,
    sample_scene,
)


# ============================================================
# 0. 日本語プロンプト単語レベルトークナイザー（意味単位の明確な条件付け）
#    ※ (紫, 星) と (緑, 十字) の組合せ自体は学習画像から完全除外！
# ============================================================
PROMPT_WORDS = [
    "<PAD>", "<SEP>",
    "白背景", "黒背景", "灰背景",
    "左上", "右上", "左下", "右下", "中央",
    "赤", "青", "緑", "黄", "紫", "橙",
    "丸", "四角", "三角", "星", "ひし形", "十字",
    "1個", "2個", "3個", "4個",
]
WORD2ID = {w: i for i, w in enumerate(PROMPT_WORDS)}


def caption_to_word_ids(caption: str, max_len: int = 20) -> list[int]:
    """日本語キャプション文をそのまま単語トークン列（背景 / 位置・色・形 / 個数）へ変換。"""
    ids = []
    # 背景
    for bg, _ in BACKGROUNDS:
        if bg in caption:
            ids.append(WORD2ID[bg])
            break
    # 各図形句（読点「、」区切り順に厳密抽出）
    clauses = caption.replace("白背景で", "").replace("黒背景で", "").replace("灰背景で", "").split("があり")[0].split("、")
    for cl in clauses:
        ids.append(WORD2ID["<SEP>"])
        for pos in ("左上", "右上", "左下", "右下", "中央"):
            if pos in cl:
                ids.append(WORD2ID[pos])
                break
        for col, _ in COLORS:
            if f"{col}の" in cl:
                ids.append(WORD2ID[col])
                break
        for shp in SHAPES:
            if shp in cl:
                ids.append(WORD2ID[shp])
                break
    for cnt in ("1個", "2個", "3個", "4個"):
        if cnt in caption:
            ids.append(WORD2ID[cnt])
            break
    ids = ids[:max_len]
    return ids + [0] * (max_len - len(ids))


def encode_captions(captions: list[str], tok: JaVLMTokenizer | None = None, max_len: int = 20) -> torch.Tensor:
    return torch.tensor([caption_to_word_ids(c, max_len=max_len) for c in captions], dtype=torch.long)


# ============================================================
# 1. 日本語プロンプト条件付け DiT (adaLN-Zero + Cross-Attention)
# ============================================================
class TimestepEmbedder(nn.Module):
    def __init__(self, dim: int, freq_dim: int = 128):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0) * 1000.0
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(emb)


class TextConditionEncoder(nn.Module):
    """日本語キャプション列を Bidirectional Transformer で符号化し、トークン列 + プール表現を返す。"""

    def __init__(self, vocab_size: int, max_len: int = 64, dim: int = 256, n_head: int = 8, n_layer: int = 2):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.pos_emb = nn.Parameter(torch.randn(1, max_len, dim) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=n_head,
            dim_feedforward=dim * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layer, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        # CFG 用の学習済み無条件ヌル表現（ドロップ時）
        self.null_tokens = nn.Parameter(torch.randn(1, max_len, dim) * 0.02)
        self.null_pool = nn.Parameter(torch.randn(1, dim) * 0.02)

    def forward(self, text_ids: torch.Tensor, pad_id: int = 0, drop_mask: torch.Tensor | None = None):
        B, L = text_ids.shape
        x = self.tok_emb(text_ids) + self.pos_emb[:, :L, :]
        pad_mask = text_ids == pad_id
        h = self.norm(self.encoder(x, src_key_padding_mask=pad_mask))
        # 非パディング平均プーリング
        valid = (~pad_mask).float().unsqueeze(-1)
        pool = (h * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)

        if drop_mask is not None:
            dm_tok = drop_mask.view(B, 1, 1)
            dm_pool = drop_mask.view(B, 1)
            h = torch.where(dm_tok, self.null_tokens[:, :L, :].expand(B, -1, -1), h)
            pool = torch.where(dm_pool, self.null_pool.expand(B, -1), pool)
            # ドロップ時はヌルトークン全体を可視にする
            pad_mask = torch.where(drop_mask.view(B, 1), torch.zeros_like(pad_mask), pad_mask)
        return h, pool, pad_mask


def build_2d_sincos_pos_embed(grid_size: int, dim: int) -> torch.Tensor:
    assert dim % 4 == 0
    quarter = dim // 4
    omega = torch.exp(-math.log(10000.0) * torch.arange(quarter, dtype=torch.float32) / quarter)
    gy, gx = torch.meshgrid(torch.arange(grid_size, dtype=torch.float32), torch.arange(grid_size, dtype=torch.float32), indexing="ij")
    out_y = gy.reshape(-1, 1) * omega.unsqueeze(0)
    out_x = gx.reshape(-1, 1) * omega.unsqueeze(0)
    emb = torch.cat([torch.sin(out_y), torch.cos(out_y), torch.sin(out_x), torch.cos(out_x)], dim=-1)
    return emb.unsqueeze(0)  # (1, G*G, dim)


class DiTBlock(nn.Module):
    """Peebles & Xie (2023) adaLN-Zero DiT Block ＋ Cross-Attention to Japanese Prompt Tokens."""

    def __init__(self, dim: int = 256, n_head: int = 8, mlp_ratio: float = 2.5):
        super().__init__()
        self.dim = dim
        self.n_head = n_head
        self.head_dim = dim // n_head

        # 1. Self-Attention (adaLN-Zero modulated)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

        # 2. Cross-Attention to Japanese text tokens
        self.norm_ca = nn.LayerNorm(dim, eps=1e-6)
        self.ca_q = nn.Linear(dim, dim, bias=True)
        self.ca_kv = nn.Linear(dim, dim * 2, bias=True)
        self.ca_proj = nn.Linear(dim, dim, bias=True)

        # 3. FFN (adaLN-Zero modulated)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        hid = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hid), nn.GELU(approximate="tanh"), nn.Linear(hid, dim))

        # adaLN-Zero: (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True))
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)
        # Cross-Attention 出力はゼロ初期化せず、Step 1 から即座に日本語プロンプト情報を各パッチへ伝達！

    def _modulate(self, x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, ctx_tokens: torch.Tensor, ctx_pad_mask: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN(cond).chunk(6, dim=-1)

        # Self-Attention
        h = self._modulate(self.norm1(x), shift_msa, scale_msa)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, N, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, N, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, N, self.n_head, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).contiguous().view(B, N, D)
        x = x + gate_msa.unsqueeze(1) * self.proj(attn)

        # Cross-Attention (画像パッチ → 非PAD日本語プロンプトトークンのみに厳密注意！)
        L = ctx_tokens.size(1)
        hc = self.norm_ca(x)
        cq = self.ca_q(hc).view(B, N, self.n_head, self.head_dim).transpose(1, 2)
        ck, cv = self.ca_kv(ctx_tokens).chunk(2, dim=-1)
        ck = ck.view(B, L, self.n_head, self.head_dim).transpose(1, 2)
        cv = cv.view(B, L, self.n_head, self.head_dim).transpose(1, 2)
        ca_mask = (~ctx_pad_mask).view(B, 1, 1, L)
        ca = F.scaled_dot_product_attention(cq, ck, cv, attn_mask=ca_mask)
        ca = ca.transpose(1, 2).contiguous().view(B, N, D)
        x = x + self.ca_proj(ca)

        # FFN
        x = x + gate_mlp.unsqueeze(1) * self.mlp(self._modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class MiniDiT(nn.Module):
    """64×64 RGB 画像用フルスクラッチ Diffusion Transformer (Patch=4 -> 256トークン, ~5.0M)。"""

    def __init__(self, vocab_size: int, img_size: int = 64, patch_size: int = 4, dim: int = 192, n_layer: int = 6, n_head: int = 6, max_text_len: int = 20):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid = img_size // patch_size
        self.dim = dim

        self.patch_embed = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)
        self.register_buffer("pos_embed", build_2d_sincos_pos_embed(self.grid, dim))
        self.t_embed = TimestepEmbedder(dim)
        self.text_enc = TextConditionEncoder(vocab_size, max_len=max_text_len, dim=dim, n_head=n_head, n_layer=2)

        self.blocks = nn.ModuleList([DiTBlock(dim=dim, n_head=n_head, mlp_ratio=2.5) for _ in range(n_layer)])

        self.final_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim, bias=True))
        self.final_linear = nn.Linear(dim, patch_size * patch_size * 3, bias=True)
        # パッチ境界の継ぎ目を消す軽量残差 Conv Refiner
        self.refine = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.SiLU(), nn.Conv2d(16, 3, 3, padding=1))
        nn.init.zeros_(self.final_adaLN[-1].weight)
        nn.init.zeros_(self.final_adaLN[-1].bias)
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        B = x.size(0)
        p = self.patch_size
        g = self.grid
        x = x.view(B, g, g, p, p, 3).permute(0, 5, 1, 3, 2, 4).contiguous()
        return x.view(B, 3, g * p, g * p)

    def forward(self, x_img: torch.Tensor, t: torch.Tensor, text_ids: torch.Tensor, pad_id: int = 0, drop_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.patch_embed(x_img).flatten(2).transpose(1, 2) + self.pos_embed
        t_emb = self.t_embed(t)
        ctx_tok, c_pool, ctx_pad = self.text_enc(text_ids, pad_id=pad_id, drop_mask=drop_mask)
        cond = t_emb + c_pool

        for blk in self.blocks:
            x = blk(x, cond, ctx_tok, ctx_pad)

        shift, scale = self.final_adaLN(cond).chunk(2, dim=-1)
        x = self.final_norm(x) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        img_out = self.unpatchify(self.final_linear(x))
        return img_out + self.refine(img_out)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ============================================================
# 2. Rectified Flow Matching vs DDPM (Cosine) 学習＆サンプラー
# ============================================================
def cosine_alpha_bar(t: torch.Tensor, s: float = 0.008) -> torch.Tensor:
    """Nichol & Dhariwal (2021) コサイン拡散スケジュール α_bar(t) for t ∈ [0, 1]."""
    f_t = torch.cos(((t + s) / (1.0 + s)) * math.pi * 0.5) ** 2
    f_0 = math.cos((s / (1.0 + s)) * math.pi * 0.5) ** 2
    return (f_t / f_0).clamp(1e-4, 0.9999)


def train_mini_dit(
    mode: str,  # "flow" or "ddpm"
    imgs_np: np.ndarray,
    fg_weights_np: np.ndarray,
    text_ids_t: torch.Tensor,
    vocab_size: int,
    pad_id: int,
    device: str,
    steps: int = 5600,
    batch_size: int = 64,
    lr: float = 8.0e-4,
) -> tuple[MiniDiT, MiniDiT, list[dict], float]:
    torch.manual_seed(42 if mode == "flow" else 43)
    model = MiniDiT(vocab_size=vocab_size).to(device)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)

    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    N = imgs_np.shape[0]
    imgs_gpu = torch.from_numpy(imgs_np).to(device)
    w_gpu = torch.from_numpy(fg_weights_np).to(device)  # (N, 1, 64, 64) 前景5倍重み
    txt_gpu = text_ids_t.to(device)

    history = []
    t0 = time.perf_counter()
    running_loss = 0.0

    for step in range(1, steps + 1):
        model.train()
        idx = torch.randint(0, N, (batch_size,), device=device)
        x1 = imgs_gpu[idx]  # clean image [-1, 1]
        wb = w_gpu[idx]
        tx = txt_gpu[idx]
        drop_mask = torch.rand(batch_size, device=device) < 0.12  # CFG unconditional drop

        if mode == "flow":
            # SD3 / Flux 方式：Logit-Normal 時間サンプリング + 直線補間 x_t = (1-t)x0 + t*x1
            u = torch.randn(batch_size, device=device) * 0.9
            t = torch.sigmoid(u).clamp(1e-3, 1.0 - 1e-3)
            x0 = torch.randn_like(x1)
            tv = t.view(batch_size, 1, 1, 1)
            xt = (1.0 - tv) * x0 + tv * x1
            target = x1 - x0  # velocity v*
        else:
            # DDPM (ε-prediction) + 安定コサインスケジュール (t ∈ [0.002, 0.96])
            t = torch.rand(batch_size, device=device) * 0.958 + 0.002
            ab = cosine_alpha_bar(t).view(batch_size, 1, 1, 1)
            eps = torch.randn_like(x1)
            xt = torch.sqrt(ab) * x1 + torch.sqrt(1.0 - ab) * eps
            target = eps

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
            pred = model(xt, t, tx, pad_id=pad_id, drop_mask=drop_mask)
            loss = (wb * (pred - target) ** 2).mean()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        # EMA 更新 (decay=0.995)
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(0.995).add_(pm, alpha=0.005)

        running_loss += float(loss.item())
        if step % 400 == 0 or step == steps:
            avg_l = running_loss / (400 if step % 400 == 0 else (step % 400))
            running_loss = 0.0
            el = round(time.perf_counter() - t0, 1)
            history.append({"step": step, "loss": round(avg_l, 5), "sec": el})
            print(f"   [{mode.upper():<4}] Step {step:4d}/{steps} | MSE Loss: {avg_l:.5f} ({el:.1f}s)", flush=True)

    return model.eval(), ema.eval(), history, round(time.perf_counter() - t0, 1)


@torch.no_grad()
def sample_dit(
    model: MiniDiT,
    mode: str,
    text_ids: torch.Tensor,
    pad_id: int,
    num_steps: int,
    cfg_scale: float,
    device: str,
    init_noise: torch.Tensor | None = None,
    return_traj: bool = False,
):
    """CFG 付き Euler ODE (Rectified Flow) または DDIM (DDPM) サンプラー。"""
    model.eval()
    B = text_ids.size(0)
    x = init_noise.clone().to(device) if init_noise is not None else torch.randn(B, 3, 64, 64, device=device)
    tx = text_ids.to(device)
    drop_false = torch.zeros(B, dtype=torch.bool, device=device)
    drop_true = torch.ones(B, dtype=torch.bool, device=device)
    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    traj = [x.clamp(-1.0, 1.0).cpu().numpy()] if return_traj else []

    def cfg_forward(x_in: torch.Tensor, t_val: float) -> torch.Tensor:
        t_vec = torch.full((B,), t_val, device=device, dtype=torch.float32)
        if abs(cfg_scale - 1.0) < 1e-4:
            with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                return model(x_in, t_vec, tx, pad_id=pad_id, drop_mask=drop_false).float()
        x2 = torch.cat([x_in, x_in], dim=0)
        t2 = torch.cat([t_vec, t_vec], dim=0)
        tx2 = torch.cat([tx, tx], dim=0)
        dm2 = torch.cat([drop_false, drop_true], dim=0)
        with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
            out2 = model(x2, t2, tx2, pad_id=pad_id, drop_mask=dm2).float()
        oc, ou = out2.chunk(2, dim=0)
        return ou + cfg_scale * (oc - ou)

    if mode == "flow":
        dt = 1.0 / num_steps
        for s in range(num_steps):
            t_cur = s / num_steps
            v = cfg_forward(x, t_cur)
            x = x + dt * v
            if return_traj:
                traj.append(x.clamp(-1.0, 1.0).cpu().numpy())
    else:
        # 決定的 DDIM (t: 0.96 -> 0.002, 数値安定・標準Song et al.式)
        ts = np.linspace(0.96, 0.002, num_steps + 1)
        for s in range(num_steps):
            t_cur = float(ts[s])
            t_nxt = float(ts[s + 1])
            eps_hat = cfg_forward(x, t_cur)
            ab_cur = float(cosine_alpha_bar(torch.tensor(t_cur)).item())
            ab_nxt = 1.0 if s == num_steps - 1 else float(cosine_alpha_bar(torch.tensor(t_nxt)).item())
            x0_pred = ((x - math.sqrt(1.0 - ab_cur) * eps_hat) / math.sqrt(ab_cur)).clamp(-1.3, 1.3)
            # 再導出した eps_dir を使って DDIM 更新（CFG 時の発散を防ぐ標準テクニック）
            eps_dir = (x - math.sqrt(ab_cur) * x0_pred) / math.sqrt(max(1.0 - ab_cur, 1e-6))
            if s == num_steps - 1:
                x = x0_pred
            else:
                x = math.sqrt(ab_nxt) * x0_pred + math.sqrt(1.0 - ab_nxt) * eps_dir
            if return_traj:
                traj.append(x.clamp(-1.0, 1.0).cpu().numpy())

    out = x.clamp(-1.0, 1.0)
    if return_traj:
        return out, traj
    return out


# ============================================================
# 3. 客観評価器（① 実験L Mini-LLaVA 閉ループ読解 ② ピクセル色・形テンプレート厳密照合）
# ============================================================
def load_frozen_mini_llava(base_dir: Path, device: str):
    ckpt = torch.load(base_dir / "mini_llava_ja_5m.pt", map_location="cpu", weights_only=True)
    tok = JaVLMTokenizer(ckpt["itos"][2:])
    assert tok.itos == ckpt["itos"], "Tokenizer itos mismatch!"
    vc = ckpt["vit_cfg"]
    vit = MiniViT(img_size=vc["img_size"], patch_size=vc["patch_size"], dim=vc["dim"], n_layer=vc["n_layer"], n_head=vc["n_head"], ffn_dim=vc["ffn_dim"])
    llm_cfg = Llama3Config(**ckpt["llm_cfg"])
    vlm = MiniLLaVA(vit, llm_cfg).to(device)
    vlm.load_state_dict({k: v.float() for k, v in ckpt["model_state"].items()})
    vlm.eval()
    return vlm, tok


def classify_object_pixels(gen_chw: np.ndarray, bg_name: str, obj: dict) -> tuple[str, str]:
    """
    生成画像 (3, 64, 64) [-1, 1] の指定スロット領域から、
    (1) 推定色名（背景との差が大きい前景ピクセルの平均RGBを6色パレットへ最近傍照合）
    (2) 推定形名（前景マスクと6種の標準SDF形状テンプレートの正規化相互相関で最大一致）
    を完全客観・決定的に算出する（特に Zero-Shot 紫の星・緑の十字の厳密評価に使用！）。
    """
    rgb01 = np.clip((gen_chw.transpose(1, 2, 0) + 1.0) * 0.5, 0.0, 1.0)  # (64, 64, 3)
    bg_rgb = np.array(dict(BACKGROUNDS)[bg_name], dtype=np.float32)

    # スロット中心 (pos -> 象限 or 中央)
    pos_centers = {"左上": (16.0, 16.0), "右上": (48.0, 16.0), "左下": (16.0, 48.0), "右下": (48.0, 48.0), "中央": (32.0, 32.0)}
    scx, scy = pos_centers[obj["pos"]]
    y0, y1 = max(0, int(scy - 15)), min(64, int(scy + 15))
    x0, x1 = max(0, int(scx - 15)), min(64, int(scx + 15))

    patch = rgb01[y0:y1, x0:x1]  # (H, W, 3)
    dist_bg = np.linalg.norm(patch - bg_rgb[None, None, :], axis=-1)
    fg_mask = dist_bg > 0.18
    if fg_mask.sum() < 12:
        return "なし", "なし"

    # 1. 前景平均RGBから最も近いパレット色を特定
    fg_rgb = patch[fg_mask].mean(axis=0)
    best_col = min(COLORS, key=lambda kv: float(np.linalg.norm(fg_rgb - np.array(kv[1], dtype=np.float32))))[0]

    # 2. 前景の重心・半径を推定し、6図形テンプレートとの IoU / 相関を比較
    yy, xx = np.mgrid[y0:y1, x0:x1]
    w_fg = np.clip(dist_bg - 0.12, 0.0, 1.0)
    w_sum = float(w_fg.sum()) + 1e-6
    cx = float((xx * w_fg).sum() / w_sum)
    cy = float((yy * w_fg).sum() / w_sum)
    area = float(fg_mask.sum())
    r_est = max(5.5, min(15.0, math.sqrt(area / math.pi) * 1.06))

    dx = xx - cx
    dy = yy - cy
    best_shp = "丸"
    best_iou = -1.0
    for sname in SHAPES:
        for r_mul in (0.90, 1.02, 1.15):
            sdf = _sdf_shape(sname, dx, dy, r_est * r_mul)
            t_mask = sdf <= 0.0
            inter = float((fg_mask & t_mask).sum())
            union = float((fg_mask | t_mask).sum()) + 1e-6
            iou = inter / union
            if iou > best_iou:
                best_iou = iou
                best_shp = sname
    return best_col, best_shp


@torch.no_grad()
def evaluate_generated_batch(
    gen_imgs: torch.Tensor,  # (B, 3, 64, 64) [-1, 1]
    metas: list[dict],
    vlm: MiniLLaVA,
    vlm_tok: JaVLMTokenizer,
    device: str,
) -> dict:
    """生成画像群を ①Mini-LLaVA 閉ループ再読解 ②客観ピクセル色・形・背景検証 で一括採点。"""
    B = len(metas)
    gen_np = gen_imgs.cpu().numpy()

    cap_exact = 0
    vlm_rec_hit = 0
    vlm_rec_tot = 0
    pix_col_hit = 0
    pix_shp_hit = 0
    pix_both_hit = 0
    pix_tot = 0
    sat_clip = float((gen_imgs.abs() > 0.995).float().mean().item() * 100.0)
    vlm_captions = []

    q_cap_ids = vlm_tok.encode("質問：この画像を日本語で説明してください。\n回答：")
    for i in range(B):
        meta = metas[i]
        gold_cap = make_caption(meta)
        img_t = gen_imgs[i : i + 1].to(device)

        # ① Mini-LLaVA 閉ループ完全キャプション
        pred_cap = vlm_tok.decode(vlm.generate_answer(img_t, q_cap_ids, vlm_tok.eos_id)).strip()
        vlm_captions.append(pred_cap)
        if pred_cap == gold_cap:
            cap_exact += 1

        # ② 各図形ごとの Mini-LLaVA 認識 ＋ 客観ピクセル色・形判定
        for obj in meta["objects"]:
            q_rec = "この画像の図形の色と形は何ですか？" if len(meta["objects"]) == 1 else f"{obj['pos']}にある図形の色と形は何ですか？"
            p_rec = vlm_tok.decode(vlm.generate_answer(img_t, vlm_tok.encode(f"質問：{q_rec}\n回答："), vlm_tok.eos_id)).strip()
            vlm_rec_tot += 1
            if p_rec == f"{obj['color']}の{obj['shape']}です。":
                vlm_rec_hit += 1

            p_col, p_shp = classify_object_pixels(gen_np[i], meta["bg"], obj)
            pix_tot += 1
            pix_col_hit += int(p_col == obj["color"])
            pix_shp_hit += int(p_shp == obj["shape"])
            pix_both_hit += int(p_col == obj["color"] and p_shp == obj["shape"])

    return {
        "vlm_caption_exact_pct": round(100.0 * cap_exact / B, 1),
        "vlm_recognition_pct": round(100.0 * vlm_rec_hit / max(1, vlm_rec_tot), 1),
        "pixel_color_pct": round(100.0 * pix_col_hit / max(1, pix_tot), 1),
        "pixel_shape_pct": round(100.0 * pix_shp_hit / max(1, pix_tot), 1),
        "pixel_both_pct": round(100.0 * pix_both_hit / max(1, pix_tot), 1),
        "clip_saturation_pct": round(sat_clip, 2),
        "vlm_captions": vlm_captions,
    }


def build_fg_weight(img_chw: np.ndarray, bg_name: str) -> np.ndarray:
    """前景図形ピクセルに5倍の空間重みを付与（平坦背景への勾配偏りを解消し星・十字をくっきり描画）。"""
    rgb01 = np.clip((img_chw.transpose(1, 2, 0) + 1.0) * 0.5, 0.0, 1.0)
    bg_rgb = np.array(dict(BACKGROUNDS)[bg_name], dtype=np.float32)
    dist = np.linalg.norm(rgb01 - bg_rgb[None, None, :], axis=-1)
    w = np.where(dist > 0.12, 5.0, 1.0).astype(np.float32)
    return w[None, :, :]  # (1, 64, 64)


# ============================================================
# 4. メイン実験
# ============================================================
def main():
    base_dir = Path(__file__).parent
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    torch.manual_seed(42)
    random.seed(42)

    print("=" * 98)
    print("🎨 実験O：生成系マルチモーダル「Mini-DiT（Diffusion Transformer ＋ Rectified Flow Matching）」")
    print("   SD3/Flux/Sora 方式 adaLN-Zero DiT + Cross-Attention × 実験L Mini-LLaVA 閉ループ検証")
    print(f"🖥️  使用デバイス: {device.upper()} ({gpu_name}) | PyTorch {torch.__version__}")
    print("=" * 98, flush=True)

    # 実験Lの学習済み Mini-LLaVA を外部評価審判（完全凍結）としてロード
    vlm, tok = load_frozen_mini_llava(base_dir, device)

    # 1. データ構築（学習 8,000枚：紫の星・緑の十字を完全除外 / 未知評価 64枚 / Zero-Shot未知組合せ 40枚）
    print("🖼️  [Phase 1] 64×64 RGB 学習 8,000枚（紫の星・緑の十字は完全除外）＆ 未知評価データ構築中...", flush=True)
    t0 = time.perf_counter()
    rng_tr = random.Random(2026)
    tr_imgs, tr_weights, tr_caps = [], [], []
    for _ in range(8000):
        img, meta = sample_scene(rng_tr, allow_heldout=False, force_heldout=False)
        tr_imgs.append(img)
        tr_weights.append(build_fg_weight(img, meta["bg"]))
        tr_caps.append(make_caption(meta))
    tr_imgs_np = np.stack(tr_imgs, axis=0)
    tr_w_np = np.stack(tr_weights, axis=0)
    tr_txt_t = encode_captions(tr_caps, max_len=20)

    rng_ev = random.Random(9001)
    ev_metas, ev_caps = [], []
    for _ in range(36):
        _, meta = sample_scene(rng_ev, allow_heldout=False, force_heldout=False)
        ev_metas.append(meta)
        ev_caps.append(make_caption(meta))
    ev_txt_t = encode_captions(ev_caps, max_len=20)

    # Zero-Shot 未知組合せテスト 40枚（単一図形 紫の星 20枚 + 緑の十字 20枚）
    rng_zs = random.Random(7777)
    zs_metas, zs_caps = [], []
    for idx_z in range(40):
        cname, sname = ("紫", "星") if idx_z < 20 else ("緑", "十字")
        bg_name, bg_rgb = rng_zs.choice(BACKGROUNDS)
        pos_c = rng_zs.choice([(32.0, 32.0), (16.0, 16.0), (48.0, 16.0), (16.0, 48.0), (48.0, 48.0)])
        cx, cy = pos_c[0], pos_c[1]
        pos_str = "中央" if pos_c == (32.0, 32.0) else (("左" if cx < 32 else "右") + ("上" if cy < 32 else "下"))
        meta = {"bg": bg_name, "objects": [{"color": cname, "rgb": dict(COLORS)[cname], "shape": sname, "cx": cx, "cy": cy, "r": 12.0, "pos": pos_str, "angle": 0.0}]}
        zs_metas.append(meta)
        zs_caps.append(make_caption(meta))
    zs_txt_t = encode_captions(zs_caps, max_len=20)
    print(f"   ✅ 構築完了 ({time.perf_counter()-t0:.1f}s) | 学習: 8,000枚 | 未知評価: 36枚 | Zero-Shot未知組合せ: 40枚 | 単語語彙: {len(PROMPT_WORDS)}", flush=True)

    # 2. ISO-Param 対決：Mini-DiT-Flow (Rectified Flow) vs Mini-DiT-DDPM (ε予測)
    print("\n🔥 [Phase 2] ISO-Param Mini-DiT (~5.0M) 対決学習（Rectified Flow Matching vs DDPM, 各5,600 steps）", flush=True)
    dit_vocab = len(PROMPT_WORDS)
    _, ema_flow, hist_flow, sec_flow = train_mini_dit("flow", tr_imgs_np, tr_w_np, tr_txt_t, dit_vocab, 0, device, steps=5600, batch_size=64, lr=8.0e-4)
    _, ema_ddpm, hist_ddpm, sec_ddpm = train_mini_dit("ddpm", tr_imgs_np, tr_w_np, tr_txt_t, dit_vocab, 0, device, steps=5600, batch_size=64, lr=8.0e-4)
    n_params = ema_flow.count_parameters()
    print(f"   ✅ 両モデル学習完了 | パラメータ数: {n_params:,} | Flow: {sec_flow}s | DDPM: {sec_ddpm}s", flush=True)
    torch.save(
        {
            "cfg": {"img_size": 64, "patch_size": 4, "dim": 192, "n_layer": 6, "n_head": 6, "vocab_size": dit_vocab, "max_text_len": 20},
            "prompt_words": PROMPT_WORDS,
            "ema_flow_state": {k: v.half().cpu() for k, v in ema_flow.state_dict().items()},
        },
        base_dir / "mini_dit_flow_5m.pt",
    )

    # 3. ステップ効率比較（K = 2, 4, 8, 16, 32, CFG w=3.0, 同一初期ノイズ）
    print("\n📊 [Phase 3] 推論ステップ効率比較（K = 2, 4, 8, 16, 32 | 同一初期ノイズ × Mini-LLaVA 閉ループ採点）", flush=True)
    torch.manual_seed(1234)
    fixed_noise_ev = torch.randn(len(ev_metas), 3, 64, 64, device=device)
    step_list = [2, 4, 8, 16, 32]
    step_comp = {"flow": [], "ddpm": []}

    for K in step_list:
        t_f = time.perf_counter()
        g_flow = sample_dit(ema_flow, "flow", ev_txt_t, tok.pad_id, num_steps=K, cfg_scale=3.0, device=device, init_noise=fixed_noise_ev)
        ms_f = round((time.perf_counter() - t_f) * 1000.0 / len(ev_metas), 2)
        m_flow = evaluate_generated_batch(g_flow, ev_metas, vlm, tok, device)
        m_flow.pop("vlm_captions")
        step_comp["flow"].append({"steps": K, "ms_per_img": ms_f, **m_flow})

        t_d = time.perf_counter()
        g_ddpm = sample_dit(ema_ddpm, "ddpm", ev_txt_t, tok.pad_id, num_steps=K, cfg_scale=3.0, device=device, init_noise=fixed_noise_ev)
        ms_d = round((time.perf_counter() - t_d) * 1000.0 / len(ev_metas), 2)
        m_ddpm = evaluate_generated_batch(g_ddpm, ev_metas, vlm, tok, device)
        m_ddpm.pop("vlm_captions")
        step_comp["ddpm"].append({"steps": K, "ms_per_img": ms_d, **m_ddpm})

        print(
            f"   K={K:2d} | Flow: VLM認識 {m_flow['vlm_recognition_pct']:5.1f}% / 完全説明 {m_flow['vlm_caption_exact_pct']:5.1f}% / Pixel {m_flow['pixel_both_pct']:5.1f}% ({ms_f:4.1f}ms) | "
            f"DDPM: VLM認識 {m_ddpm['vlm_recognition_pct']:5.1f}% / 完全説明 {m_ddpm['vlm_caption_exact_pct']:5.1f}% / Pixel {m_ddpm['pixel_both_pct']:5.1f}%",
            flush=True,
        )

    # 4. CFG スケール用量反応（w = 1.0, 2.0, 3.0, 4.5, 7.0 at K=16）
    print("\n🎛️  [Phase 4] Classifier-Free Guidance (CFG) スケール用量反応（Mini-DiT-Flow, K=16）", flush=True)
    cfg_curve = []
    for w in [1.0, 2.0, 3.0, 4.5, 7.0]:
        gf = sample_dit(ema_flow, "flow", ev_txt_t, tok.pad_id, num_steps=16, cfg_scale=w, device=device, init_noise=fixed_noise_ev)
        mf = evaluate_generated_batch(gf, ev_metas, vlm, tok, device)
        mf.pop("vlm_captions")
        cfg_curve.append({"cfg_scale": w, **mf})
        print(
            f"   CFG w={w:3.1f} | VLM認識: {mf['vlm_recognition_pct']:5.1f}% | 完全説明: {mf['vlm_caption_exact_pct']:5.1f}% | "
            f"Pixel色&形: {mf['pixel_both_pct']:5.1f}% | 飽和クリップ率: {mf['clip_saturation_pct']:4.1f}%",
            flush=True,
        )

    # 5. Zero-Shot 未知組合せ生成（「紫の星」「緑の十字」40枚・学習0回！）
    print("\n🧪 [Phase 5] Zero-Shot 未知組合せ生成テスト（学習0回：「紫の星」20枚 ＋ 「緑の十字」20枚）", flush=True)
    torch.manual_seed(2027)
    zs_noise = torch.randn(len(zs_metas), 3, 64, 64, device=device)
    zs_gen_flow = sample_dit(ema_flow, "flow", zs_txt_t, tok.pad_id, num_steps=16, cfg_scale=3.0, device=device, init_noise=zs_noise)
    zs_met_flow = evaluate_generated_batch(zs_gen_flow, zs_metas, vlm, tok, device)
    zs_caps_vlm = zs_met_flow.pop("vlm_captions")
    print(
        f"   🌟 Mini-DiT-Flow Zero-Shot (40枚): 客観ピクセル色 {zs_met_flow['pixel_color_pct']:5.1f}% | "
        f"客観ピクセル形 {zs_met_flow['pixel_shape_pct']:5.1f}% | 色＆形同時一致 {zs_met_flow['pixel_both_pct']:5.1f}% | "
        f"Mini-LLaVA再読解 {zs_met_flow['vlm_recognition_pct']:5.1f}%",
        flush=True,
    )

    # 6. Figure 15 用の高品質ギャラリー画像一式（ノイズ除去フィルムストリップ + 多様ギャラリー + Zero-Shot + Flow vs DDPM K=4比較）
    demo_prompts = [
        "白背景で左上に赤の丸、右下に青の星があり、計2個です。",
        "黒背景で左上に緑のひし形、右上に黄の三角、右下に青の十字があり、計3個です。",
        "灰背景で左上に赤の四角、右上に緑の丸、左下に青の三角、右下に橙の星があり、計4個です。",
        "白背景で中央に紫の星があり、計1個です。",  # Zero-Shot 学習0回！
        "黒背景で中央に緑の十字があり、計1個です。",  # Zero-Shot 学習0回！
        "白背景で左上に紫の星、右下に緑の十字があり、計2個です。",  # Double Zero-Shot!
    ]
    demo_txt_t = encode_captions(demo_prompts, max_len=20)
    torch.manual_seed(99)
    demo_noise = torch.randn(len(demo_prompts), 3, 64, 64, device=device)
    demo_flow_k16, demo_traj = sample_dit(ema_flow, "flow", demo_txt_t, tok.pad_id, num_steps=16, cfg_scale=3.0, device=device, init_noise=demo_noise, return_traj=True)
    demo_flow_k4 = sample_dit(ema_flow, "flow", demo_txt_t[:2], tok.pad_id, num_steps=4, cfg_scale=3.0, device=device, init_noise=demo_noise[:2])
    demo_ddpm_k4 = sample_dit(ema_ddpm, "ddpm", demo_txt_t[:2], tok.pad_id, num_steps=4, cfg_scale=3.0, device=device, init_noise=demo_noise[:2])

    # 各デモ画像を Mini-LLaVA に見せて日本語再読解させる！
    q_cap_ids = tok.encode("質問：この画像を日本語で説明してください。\n回答：")
    demo_vlm_readback = []
    for i in range(len(demo_prompts)):
        rb = tok.decode(vlm.generate_answer(demo_flow_k16[i : i + 1], q_cap_ids, tok.eos_id)).strip()
        demo_vlm_readback.append(rb)
        print(f"   🔄 閉ループ確認 [{i+1}]: Prompt=「{demo_prompts[i]}」 → Mini-LLaVA読解=「{rb}」", flush=True)

    # フィルムストリップはデモ[0]（白背景・左上赤丸・右下青星）の t=0, 3, 6, 9, 12, 16 (6コマ)
    filmstrip_idx = [0, 2, 4, 8, 12, 16]
    filmstrip_imgs = np.stack([demo_traj[k][0] for k in filmstrip_idx], axis=0)  # (6, 3, 64, 64)

    np.savez_compressed(
        base_dir / "dit_flow_gallery.npz",
        filmstrip_imgs=filmstrip_imgs,
        filmstrip_steps=np.array(filmstrip_idx),
        demo_flow_k16=demo_flow_k16.cpu().numpy(),
        demo_flow_k4=demo_flow_k4.cpu().numpy(),
        demo_ddpm_k4=demo_ddpm_k4.cpu().numpy(),
    )

    torch.save(
        {
            "cfg": {"img_size": 64, "patch_size": 4, "dim": 192, "n_layer": 6, "n_head": 6, "vocab_size": dit_vocab, "max_text_len": 20},
            "prompt_words": PROMPT_WORDS,
            "ema_flow_state": {k: v.half().cpu() for k, v in ema_flow.state_dict().items()},
        },
        base_dir / "mini_dit_flow_5m.pt",
    )

    out_data = {
        "device": gpu_name,
        "params": n_params,
        "train_images": 8000,
        "held_out_combos": [list(c) for c in sorted(HELD_OUT_COMBOS)],
        "train_sec": {"flow": sec_flow, "ddpm": sec_ddpm},
        "train_history": {"flow": hist_flow, "ddpm": hist_ddpm},
        "step_comparison": step_comp,
        "cfg_ablation": cfg_curve,
        "zeroshot_generation": zs_met_flow,
        "demo_prompts": demo_prompts,
        "demo_vlm_readback": demo_vlm_readback,
    }
    (base_dir / "dit_flow_results.json").write_text(json.dumps(out_data, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 98)
    print("🏆 実験O（フルスクラッチ Mini-DiT + Rectified Flow Matching）完了サマリー")
    f16 = [r for r in step_comp["flow"] if r["steps"] == 16][0]
    d16 = [r for r in step_comp["ddpm"] if r["steps"] == 16][0]
    f4 = [r for r in step_comp["flow"] if r["steps"] == 4][0]
    d4 = [r for r in step_comp["ddpm"] if r["steps"] == 4][0]
    print(f"   ⚡ K=4 少数ステップ: Flow VLM認識 {f4['vlm_recognition_pct']}% vs DDPM {d4['vlm_recognition_pct']}%")
    print(f"   🏆 K=16 標準生成  : Flow VLM認識 {f16['vlm_recognition_pct']}% / 完全説明 {f16['vlm_caption_exact_pct']}% | DDPM 認識 {d16['vlm_recognition_pct']}%")
    print(f"   🧪 Zero-Shot 紫の星/緑の十字: Pixel色 {zs_met_flow['pixel_color_pct']}% / 形 {zs_met_flow['pixel_shape_pct']}% / 色＆形 {zs_met_flow['pixel_both_pct']}%")
    print("💾 保存先: dit_flow_results.json + dit_flow_gallery.npz + mini_dit_flow_5m.pt")
    print("=" * 98, flush=True)


if __name__ == "__main__":
    main()

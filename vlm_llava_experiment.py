"""
実験L：画像が見える自作ミニVLM「Mini-LLaVA」（フルスクラッチ視覚言語モデル）
  - 視覚エンコーダ: フルスクラッチ Mini-ViT (64x64 RGB -> 8x8パッチ = 64視覚トークン, 4層 Bidirectional Transformer)
  - 接続プロジェクタ: LLaVA-1.5 方式 2層 MLP Multimodal Projector (192 -> 256 -> 256)
  - 言語デコーダ: フルスクラッチ Mini-Llama3 (4層 RoPE + RMSNorm + SwiGLU + GQA)
  - 本家 LLaVA 準拠の 3段階学習 + 厳密目隠し対照:
      Stage 0: Mini-CLIP 対照学習（画像と日本語テキストの意味空間を整列）
      Stage 1: LLaVA Feature Alignment（ViT凍結・Projector接続学習）
      Stage 2: LLaVA Visual Instruction Tuning（ViT + Projector + Llama 3 統合学習）
      Baseline: Blind LLM（画像ゼロ・目隠し対照でテキスト先入観からの当てずっぽう下限を実測）
  - 6つの厳密未知検証:
      1. 色・形認識（Object Recognition）
      2. 個数カウント（Counting 1..4個）
      3. 空間位置・相対関係（位置5種 + 左右比較 + 最大図形）
      4. 存在判定 Yes/No（反ハルシネーション 50/50 厳密バランス）
      5. 日本語シーン説明（Open Captioning 完全一致/要素一致）
      6. Zero-Shot 組合せ汎化（学習データから完全除外した「紫の星」「緑の十字」を初見で当てられるか！）
  - さらにクロスモーダル Attention 視線ヒートマップを抽出し、「AIが画像のどこを見て答えたか」を可視化！
"""

import json
import math
import random
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from llama3_bpe_experiment import Llama3Config, RMSNorm, SwiGLU, apply_rope, precompute_rope_freqs


# ============================================================
# 1. アンチエイリアス SDF 視覚シーン生成エンジン (64x64 RGB)
#    ※ 学習データから (紫, 星) と (緑, 十字) を完全除外し Zero-Shot 組合せ汎化を厳密検証！
# ============================================================
COLORS = [
    ("赤", (0.90, 0.18, 0.18)),
    ("青", (0.16, 0.42, 0.92)),
    ("緑", (0.14, 0.72, 0.30)),
    ("黄", (0.95, 0.80, 0.12)),
    ("紫", (0.62, 0.24, 0.86)),
    ("橙", (0.96, 0.50, 0.12)),
]
SHAPES = ["丸", "四角", "三角", "星", "ひし形", "十字"]
BACKGROUNDS = [
    ("白背景", (0.96, 0.96, 0.97)),
    ("黒背景", (0.10, 0.11, 0.14)),
    ("灰背景", (0.76, 0.78, 0.82)),
]
HELD_OUT_COMBOS = {("紫", "星"), ("緑", "十字")}  # 学習データに一切登場しない未知組合せ！

# 事前計算した 64x64 正規化座標グリッド [-1, 1]
_LIN = np.linspace(0.5, 63.5, 64, dtype=np.float32)
_GX, _GY = np.meshgrid(_LIN, _LIN)  # shape (64, 64)


def _sdf_shape(shape: str, dx: np.ndarray, dy: np.ndarray, r: float) -> np.ndarray:
    """各図形の符号付き距離関数 (SDF <= 0 が内部)。滑らかなアンチエイリアス描画を実現。"""
    if shape == "丸":
        return np.sqrt(dx * dx + dy * dy) - r
    if shape == "四角":
        s = r * 0.86
        ax = np.abs(dx) - s
        ay = np.abs(dy) - s
        return np.sqrt(np.maximum(ax, 0.0) ** 2 + np.maximum(ay, 0.0) ** 2) + np.minimum(np.maximum(ax, ay), 0.0)
    if shape == "ひし形":
        return (np.abs(dx) + np.abs(dy)) / 1.4142 - r * 0.88
    if shape == "十字":
        arm_w = r * 0.34
        arm_l = r * 0.96
        d1 = np.maximum(np.abs(dx) - arm_w, np.abs(dy) - arm_l)
        d2 = np.maximum(np.abs(dx) - arm_l, np.abs(dy) - arm_w)
        return np.minimum(d1, d2)
    if shape == "三角":
        # 上向き正三角形
        px = np.abs(dx)
        py = -(dy - r * 0.15)  # 上頂点を -y 方向に
        s = r * 1.05
        # 3辺の半平面距離
        d_bot = -py - s * 0.62
        d_side = px * 0.866025 + py * 0.5 - s * 0.52
        return np.maximum(d_bot, d_side)
    if shape == "星":
        # 5芒星（極座標半径変調）
        ang = np.arctan2(dy, dx) + math.pi / 2.0
        dist = np.sqrt(dx * dx + dy * dy)
        star_r = r * (0.72 + 0.34 * np.cos(5.0 * ang))
        return dist - star_r
    raise ValueError(shape)


def pos_name(cx: float, cy: float) -> str:
    if 24.0 <= cx <= 40.0 and 24.0 <= cy <= 40.0:
        return "中央"
    lr = "左" if cx < 32.0 else "右"
    tb = "上" if cy < 32.0 else "下"
    return lr + tb


def render_scene(objects: list[dict], bg_rgb: tuple[float, float, float], rng: random.Random) -> np.ndarray:
    """(3, 64, 64) float32 [-1, 1] の高品質アンチエイリアス画像を生成する。"""
    img = np.empty((64, 64, 3), dtype=np.float32)
    img[:, :, 0] = bg_rgb[0]
    img[:, :, 1] = bg_rgb[1]
    img[:, :, 2] = bg_rgb[2]

    # 微細な背景グラデーション（実画像風の質感・過学習防止）
    grad = ((_GX + _GY) / 128.0 - 0.5) * rng.uniform(-0.05, 0.05)
    img = np.clip(img + grad[:, :, None], 0.0, 1.0)

    for obj in objects:
        dx = _GX - obj["cx"]
        dy = _GY - obj["cy"]
        # わずかな回転ジッター（丸以外）
        ang = obj.get("angle", 0.0)
        if abs(ang) > 1e-4:
            ca, sa = math.cos(ang), math.sin(ang)
            rx = ca * dx - sa * dy
            ry = sa * dx + ca * dy
            dx, dy = rx, ry

        sdf = _sdf_shape(obj["shape"], dx, dy, obj["r"])
        alpha = np.clip(0.5 - sdf / 1.35, 0.0, 1.0)
        # 立体感のわずかな陰影
        shade = np.clip(1.0 - 0.14 * (dx + dy) / max(obj["r"], 1.0), 0.82, 1.12)
        col = np.array(obj["rgb"], dtype=np.float32)
        shaded = np.clip(col[None, None, :] * shade[:, :, None], 0.0, 1.0)
        img = img * (1.0 - alpha[:, :, None]) + shaded * alpha[:, :, None]

    # CHW, [-1, 1] 正規化
    return (img.transpose(2, 0, 1) * 2.0 - 1.0).astype(np.float32)


def sample_scene(rng: random.Random, allow_heldout: bool = False, force_heldout: bool = False) -> tuple[np.ndarray, dict]:
    """
    1枚のシーン画像とメタデータ（背景・配置図形リスト）を生成する。
    force_heldout=True のとき、学習に一切出ない (紫, 星) または (緑, 十字) を必ず含める！
    """
    bg_name, bg_rgb = rng.choice(BACKGROUNDS)
    n_obj = 1 if force_heldout and rng.random() < 0.55 else rng.choices([1, 2, 3, 4], weights=[28, 34, 24, 14])[0]

    # 非重複グリッド候補スロット（位置の曖昧さを排除）
    slots_quad = [
        (16.0, 16.0), (48.0, 16.0),
        (16.0, 48.0), (48.0, 48.0),
    ]
    if n_obj == 1 and rng.random() < 0.35:
        chosen_slots = [(32.0, 32.0)]
    else:
        chosen_slots = rng.sample(slots_quad, k=n_obj)

    objects = []
    used_cs = set()
    for i, (bx, by) in enumerate(chosen_slots):
        if force_heldout and i == 0:
            cname, sname = rng.choice(sorted(HELD_OUT_COMBOS))
            rgb = dict(COLORS)[cname]
        else:
            for _ in range(50):
                cname, rgb = rng.choice(COLORS)
                sname = rng.choice(SHAPES)
                if not allow_heldout and (cname, sname) in HELD_OUT_COMBOS:
                    continue
                if (cname, sname) not in used_cs:
                    break
        used_cs.add((cname, sname))
        jitter = 3.5 if (bx, by) != (32.0, 32.0) else 2.5
        cx = bx + rng.uniform(-jitter, jitter)
        cy = by + rng.uniform(-jitter, jitter)
        r = rng.uniform(7.2, 11.8) if n_obj > 1 else rng.uniform(9.0, 14.5)
        angle = rng.uniform(-0.14, 0.14) if sname in ("四角", "ひし形", "十字") else 0.0
        objects.append({
            "color": cname,
            "rgb": rgb,
            "shape": sname,
            "cx": cx,
            "cy": cy,
            "r": r,
            "pos": pos_name(cx, cy),
            "angle": angle,
        })

    img = render_scene(objects, bg_rgb, rng)
    meta = {"bg": bg_name, "objects": objects}
    return img, meta


def make_caption(meta: dict) -> str:
    objs = sorted(meta["objects"], key=lambda o: (o["cy"] > 32, o["cx"] > 32))
    desc = "、".join(f"{o['pos']}に{o['color']}の{o['shape']}" for o in objs)
    return f"{meta['bg']}で{desc}があり、計{len(objs)}個です。"


def make_qa_pairs(meta: dict, rng: random.Random, task_filter: str | None = None) -> list[tuple[str, str, str]]:
    """
    1枚の画像から多様な日本語VQA (task_type, question, answer) を生成する。
    """
    objs = meta["objects"]
    n = len(objs)
    pairs: list[tuple[str, str, str]] = []

    # 1. 色・形認識（Recognition: 統合 + 単一属性の分離学習で Zero-Shot 組合せ汎化を促進）
    o0 = rng.choice(objs)
    if n == 1:
        r_mode = rng.random()
        if r_mode < 0.60:
            pairs.append(("recognition", "この画像の図形の色と形は何ですか？", f"{o0['color']}の{o0['shape']}です。"))
        elif r_mode < 0.80:
            pairs.append(("recognition", "この画像の図形の形は何ですか？", f"{o0['shape']}です。"))
        else:
            pairs.append(("recognition", "この画像の図形の色は何色ですか？", f"{o0['color']}です。"))
    else:
        r_mode = rng.random()
        if r_mode < 0.65:
            pairs.append(("recognition", f"{o0['pos']}にある図形の色と形は何ですか？", f"{o0['color']}の{o0['shape']}です。"))
        elif r_mode < 0.85:
            pairs.append(("recognition", f"{o0['pos']}にある図形の形は何ですか？", f"{o0['shape']}です。"))
        else:
            pairs.append(("recognition", f"{o0['pos']}にある図形の色は何色ですか？", f"{o0['color']}です。"))

    # 2. 個数カウント（Counting）
    if rng.random() < 0.65:
        pairs.append(("counting", "この画像には図形が全部で何個ありますか？", f"{n}個です。"))
    else:
        target_col = rng.choice(COLORS)[0] if rng.random() < 0.35 else o0["color"]
        cnt_c = sum(1 for o in objs if o["color"] == target_col)
        pairs.append(("counting", f"{target_col}の図形は何個ありますか？", f"{cnt_c}個です。"))

    # 3. 空間位置・相対関係（Spatial）
    if n >= 2 and rng.random() < 0.55:
        a, b = rng.sample(objs, 2)
        if abs(a["cx"] - b["cx"]) >= 16.0:
            rel = "左" if a["cx"] < b["cx"] else "右"
            pairs.append(("spatial", f"{a['color']}の{a['shape']}は{b['color']}の{b['shape']}の左右どちらですか？", f"{rel}です。"))
        else:
            rel = "上" if a["cy"] < b["cy"] else "下"
            pairs.append(("spatial", f"{a['color']}の{a['shape']}は{b['color']}の{b['shape']}の上下どちらですか？", f"{rel}です。"))
    else:
        pairs.append(("spatial", f"{o0['color']}の{o0['shape']}はどこにありますか？", f"{o0['pos']}です。"))

    # 4. 存在判定 Yes/No（50% はい / 50% いいえ — 反ハルシネーション）
    if rng.random() < 0.5:
        t = rng.choice(objs)
        pairs.append(("yesno", f"この画像に{t['color']}の{t['shape']}はありますか？", "はい、あります。"))
    else:
        present = {(o["color"], o["shape"]) for o in objs}
        for _ in range(30):
            fc = rng.choice(COLORS)[0]
            fs = rng.choice(SHAPES)
            if (fc, fs) not in present and (fc, fs) not in HELD_OUT_COMBOS:
                break
        pairs.append(("yesno", f"この画像に{fc}の{fs}はありますか？", "いいえ、ありません。"))

    # 5. 日本語シーン説明（Captioning）
    pairs.append(("caption", "この画像を日本語で説明してください。", make_caption(meta)))

    if task_filter is not None:
        return [p for p in pairs if p[0] == task_filter]
    return pairs


# ============================================================
# 2. コンパクト日本語文字トークナイザー（高速・厳密・100%可逆）
# ============================================================
class JaVLMTokenizer:
    def __init__(self, chars: list[str]):
        self.pad_id = 0
        self.eos_id = 1
        self.itos = ["<PAD>", "◁"] + chars
        self.stoi = {c: i for i, c in enumerate(self.itos)}
        self.vocab_size = len(self.itos)

    @classmethod
    def build_from_texts(cls, texts: list[str]) -> "JaVLMTokenizer":
        s = sorted({ch for t in texts for ch in t if ch != "◁"})
        return cls(s)

    def encode(self, text: str) -> list[int]:
        return [self.stoi[c] for c in text if c in self.stoi]

    def decode(self, ids: list[int]) -> str:
        out = []
        for i in ids:
            if i == self.eos_id:
                break
            if 0 < i < len(self.itos):
                out.append(self.itos[i])
        return "".join(out)


# ============================================================
# 3. フルスクラッチ Mini-ViT（Vision Encoder）
# ============================================================
class ViTBlock(nn.Module):
    def __init__(self, dim: int, n_head: int, ffn_dim: int, dropout: float = 0.05):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.n_head = n_head
        self.head_dim = dim // n_head
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = RMSNorm(dim)
        self.w_gate = nn.Linear(dim, ffn_dim, bias=False)
        self.w_up = nn.Linear(dim, ffn_dim, bias=False)
        self.w_down = nn.Linear(ffn_dim, dim, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, N, 3, self.n_head, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        attn = attn.transpose(1, 2).contiguous().view(B, N, D)
        x = x + self.drop(self.proj(attn))
        h2 = self.norm2(x)
        x = x + self.drop(self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2)))
        return x


class MiniViT(nn.Module):
    """
    Early-Conv Hybrid ViT (Xiao et al., NeurIPS 2021 方式):
      64x64 RGB -> 3段3x3畳み込みステム (64->32->16->8, 輪郭・角・形状を高解像抽出)
      -> 8x8 = 64視覚トークン -> 4層 Bidirectional Transformer。
    """

    def __init__(self, img_size: int = 64, patch_size: int = 8, dim: int = 192, n_layer: int = 4, n_head: int = 6, ffn_dim: int = 512, dropout: float = 0.05):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid = img_size // patch_size
        self.num_patches = self.grid * self.grid  # 64
        self.dim = dim

        # 初期3層Convステム (GroupNorm使用でeval/train・bf16の統計ドリフトを完全排除)
        self.patch_embed = nn.Sequential(
            nn.Conv2d(3, 48, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 48),
            nn.GELU(),
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 96),
            nn.GELU(),
            nn.Conv2d(96, dim, kernel_size=3, stride=2, padding=1, bias=True),
        )
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, dim) * 0.02)
        self.blocks = nn.ModuleList([ViTBlock(dim, n_head, ffn_dim, dropout) for _ in range(n_layer)])
        self.norm = RMSNorm(dim)
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        # img: (B, 3, 64, 64) -> (B, 64, dim)
        x = self.patch_embed(img).flatten(2).transpose(1, 2)
        x = x + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)


# ============================================================
# 4. Stage 0: Mini-CLIP（画像⇔日本語キャプション対照学習）
# ============================================================
class MiniCLIP(nn.Module):
    def __init__(self, vit: MiniViT, vocab_size: int, emb_dim: int = 192):
        super().__init__()
        self.vit = vit
        self.img_proj = nn.Linear(vit.dim, emb_dim, bias=False)
        self.txt_emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.txt_pos = nn.Parameter(torch.randn(1, 96, emb_dim) * 0.02)
        self.txt_blocks = nn.ModuleList([ViTBlock(emb_dim, 6, 384, dropout=0.05) for _ in range(2)])
        self.txt_norm = RMSNorm(emb_dim)
        self.txt_proj = nn.Linear(emb_dim, emb_dim, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0)))

    def encode_image(self, img: torch.Tensor) -> torch.Tensor:
        feats = self.vit(img).mean(dim=1)
        return F.normalize(self.img_proj(feats), dim=-1)

    def encode_text(self, ids: torch.Tensor) -> torch.Tensor:
        B, T = ids.shape
        x = self.txt_emb(ids) + self.txt_pos[:, :T]
        for blk in self.txt_blocks:
            x = blk(x)
        mask = (ids != 0).unsqueeze(-1).float()
        pooled = (self.txt_norm(x) * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return F.normalize(self.txt_proj(pooled), dim=-1)

    def forward(self, img: torch.Tensor, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        zi = self.encode_image(img)
        zt = self.encode_text(ids)
        scale = self.logit_scale.exp().clamp(max=50.0)
        logits = scale * (zi @ zt.T)
        labels = torch.arange(img.size(0), device=img.device)
        loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
        return loss, logits


# ============================================================
# 5. フルスクラッチ Mini-LLaVA (Mini-ViT + 2層MLP Projector + Mini-Llama3)
#    ※ 最終層 Attention 重みを抽出可能にして「視線ヒートマップ」を可視化！
# ============================================================
class VLMGQABlock(nn.Module):
    def __init__(self, cfg: Llama3Config):
        super().__init__()
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head
        self.n_rep = cfg.n_head // cfg.n_kv_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.dropout = cfg.dropout

        self.norm1 = RMSNorm(cfg.n_embd)
        self.wq = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.wk = nn.Linear(cfg.n_embd, cfg.n_kv_head * self.head_dim, bias=False)
        self.wv = nn.Linear(cfg.n_embd, cfg.n_kv_head * self.head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.norm2 = RMSNorm(cfg.n_embd)
        self.ffn = SwiGLU(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, return_attn: bool = False):
        B, T, C = x.shape
        h = self.norm1(x)
        q = apply_rope(self.wq(h).view(B, T, self.n_head, self.head_dim).transpose(1, 2), cos, sin)
        k = apply_rope(self.wk(h).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2), cos, sin)
        v = self.wv(h).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        attn_weights = None
        if return_attn:
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
            causal = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(causal, float("-inf"))
            attn_weights = F.softmax(scores, dim=-1)  # (B, H, T, T)
            y = torch.matmul(attn_weights, v.float()).type_as(x)
        else:
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=True)

        x = x + self.wo(y.transpose(1, 2).contiguous().view(B, T, C))
        x = x + self.ffn(self.norm2(x))
        return x, attn_weights


class MiniLLaVA(nn.Module):
    """
    LLaVA-1.5 構造:
      画像 (3, 64, 64) -> Mini-ViT (64視覚トークン, 192d) -> 2層MLP Projector (64視覚トークン, 256d)
      テキストトークンと連結 [視覚64トークン | テキストトークン] -> Mini-Llama3 (4層) -> 次文字予測！
    """

    def __init__(self, vit: MiniViT, llm_cfg: Llama3Config, blind: bool = False):
        super().__init__()
        self.vit = vit
        self.cfg = llm_cfg
        self.blind = blind
        self.num_vis = vit.num_patches  # 64

        # LLaVA-1.5 方式 2層 MLP Multimodal Projector
        self.projector = nn.Sequential(
            nn.Linear(vit.dim, llm_cfg.n_embd),
            nn.GELU(),
            nn.Linear(llm_cfg.n_embd, llm_cfg.n_embd),
        )
        self.token_embedding = nn.Embedding(llm_cfg.vocab_size, llm_cfg.n_embd)
        self.blocks = nn.ModuleList([VLMGQABlock(llm_cfg) for _ in range(llm_cfg.n_layer)])
        self.norm_f = RMSNorm(llm_cfg.n_embd)
        self.lm_head = nn.Linear(llm_cfg.n_embd, llm_cfg.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight

        cos, sin = precompute_rope_freqs(llm_cfg.n_embd // llm_cfg.n_head, llm_cfg.block_size + self.num_vis + 16, llm_cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self._init_llm()

    def _init_llm(self):
        for m in list(self.projector.modules()) + [self.token_embedding] + list(self.blocks.modules()):
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
                if hasattr(m, "bias") and m.bias is not None:
                    nn.init.zeros_(m.bias)

    def count_parameters(self) -> dict:
        vit_p = sum(p.numel() for p in self.vit.parameters())
        proj_p = sum(p.numel() for p in self.projector.parameters())
        tot_p = sum(p.numel() for p in self.parameters())
        return {"vit": vit_p, "projector": proj_p, "llm": tot_p - vit_p - proj_p, "total": tot_p}

    def forward(self, img: torch.Tensor, text_ids: torch.Tensor, return_last_attn: bool = False):
        B, T_txt = text_ids.shape
        if self.blind:
            vis_toks = torch.zeros(B, self.num_vis, self.cfg.n_embd, device=text_ids.device, dtype=self.token_embedding.weight.dtype)
        else:
            vis_feats = self.vit(img)
            vis_toks = self.projector(vis_feats)

        txt_toks = self.token_embedding(text_ids)
        x = torch.cat([vis_toks, txt_toks], dim=1)  # (B, 64 + T_txt, D)
        T_all = x.size(1)
        cos = self.rope_cos[:T_all]
        sin = self.rope_sin[:T_all]

        last_attn = None
        for i, blk in enumerate(self.blocks):
            want_a = return_last_attn and (i == len(self.blocks) - 1)
            x, attn_w = blk(x, cos, sin, return_attn=want_a)
            if want_a:
                last_attn = attn_w

        # テキスト部のみの logits を返す
        logits = self.lm_head(self.norm_f(x[:, self.num_vis :, :]))
        if return_last_attn:
            return logits, last_attn
        return logits

    @torch.no_grad()
    def generate_answer(self, img: torch.Tensor, prompt_ids: list[int], eos_id: int, max_new: int = 56, return_gaze: bool = False):
        """Greedy生成で回答文字列IDを返し、希望時は「最初の回答トークンが画像の64パッチのどこを見たか (8x8マップ)」も返す！"""
        self.eval()
        device = img.device
        ids = list(prompt_ids)
        gaze_8x8 = None

        for step in range(max_new):
            x_txt = torch.tensor([ids], dtype=torch.long, device=device)
            if return_gaze and step == 0:
                logits, attn = self.forward(img, x_txt, return_last_attn=True)
                # 最終プロンプト位置から視覚トークン 0..63 への全ヘッド平均 Attention
                vis_attn = attn[0, :, -1, : self.num_vis].mean(dim=0)  # (64,)
                gaze_8x8 = vis_attn.view(8, 8).cpu().numpy()
            else:
                logits = self.forward(img, x_txt)
            nxt = int(logits[0, -1].argmax().item())
            if nxt == eos_id:
                break
            ids.append(nxt)

        ans_ids = ids[len(prompt_ids) :]
        if return_gaze:
            return ans_ids, gaze_8x8
        return ans_ids


# ============================================================
# 6. データセット構築 & 学習・厳密評価ループ
# ============================================================
def build_dataset(n_scenes: int, seed: int, allow_heldout: bool = False, force_heldout: bool = False):
    rng = random.Random(seed)
    imgs = []
    metas = []
    qa_items = []  # (scene_idx, task, q, a)
    for idx in range(n_scenes):
        img, meta = sample_scene(rng, allow_heldout=allow_heldout, force_heldout=force_heldout)
        imgs.append(img)
        metas.append(meta)
        if force_heldout:
            # Zero-Shot 組合せ対象オブジェクト（常に objects[0]）をピンポイントで問う！
            o0 = meta["objects"][0]
            if len(meta["objects"]) == 1:
                qa_items.append((idx, "zeroshot_combo", "この画像の図形の色と形は何ですか？", f"{o0['color']}の{o0['shape']}です。"))
            else:
                qa_items.append((idx, "zeroshot_combo", f"{o0['pos']}にある図形の色と形は何ですか？", f"{o0['color']}の{o0['shape']}です。"))
        else:
            for task, q, a in make_qa_pairs(meta, rng):
                qa_items.append((idx, task, q, a))
    return np.stack(imgs, axis=0), metas, qa_items


def encode_vqa_batch(imgs_np: np.ndarray, qa_batch: list[tuple[int, str, str, str]], tok: JaVLMTokenizer, device: str):
    """プロンプト部分を -100 でマスクし、回答部分のみで厳密に交差エントロピー学習する。"""
    img_idx = [it[0] for it in qa_batch]
    imgs = torch.from_numpy(imgs_np[img_idx]).to(device)

    seqs = []
    targets = []
    max_len = 0
    for _, _, q, a in qa_batch:
        p_ids = tok.encode(f"質問：{q}\n回答：")
        a_ids = tok.encode(a) + [tok.eos_id]
        full = p_ids + a_ids
        # 次トークン予測: input = full[:-1], target = full[1:]
        inp = full[:-1]
        tgt = [-100] * (len(p_ids) - 1) + a_ids
        seqs.append(inp)
        targets.append(tgt)
        max_len = max(max_len, len(inp))

    B = len(seqs)
    x = torch.full((B, max_len), tok.pad_id, dtype=torch.long, device=device)
    y = torch.full((B, max_len), -100, dtype=torch.long, device=device)
    for i, (inp, tgt) in enumerate(zip(seqs, targets)):
        x[i, : len(inp)] = torch.tensor(inp, dtype=torch.long)
        y[i, : len(tgt)] = torch.tensor(tgt, dtype=torch.long)
    return imgs, x, y


def _meta_to_dense_targets(metas: list[dict], device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """
    8x8 視覚パッチグリッド各セルに対して独立な (色クラス 0..6, 形クラス 0..6; 0=背景) ラベルを作る。
    ※ 学習データのみに使用（紫の星・緑の十字は学習画像自体に存在しないため完全ゼロリーク）。
    """
    c_map = {name: i + 1 for i, (name, _) in enumerate(COLORS)}
    s_map = {name: i + 1 for i, name in enumerate(SHAPES)}
    B = len(metas)
    y_col = np.zeros((B, 64), dtype=np.int64)
    y_shp = np.zeros((B, 64), dtype=np.int64)
    for b, m in enumerate(metas):
        for o in m["objects"]:
            gx = min(7, max(0, int(o["cx"] // 8)))
            gy = min(7, max(0, int(o["cy"] // 8)))
            # オブジェクト中心付近の 2x2 パッチに属性教師信号を付与
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    px, py = gx + dx, gy + dy
                    if 0 <= px < 8 and 0 <= py < 8:
                        pcx, pcy = px * 8.0 + 4.0, py * 8.0 + 4.0
                        if math.hypot(pcx - o["cx"], pcy - o["cy"]) <= o["r"] * 0.95:
                            y_col[b, py * 8 + px] = c_map[o["color"]]
                            y_shp[b, py * 8 + px] = s_map[o["shape"]]
    return torch.from_numpy(y_col).to(device), torch.from_numpy(y_shp).to(device)


def train_clip_stage0(vit: MiniViT, train_imgs: np.ndarray, train_metas: list[dict], val_imgs: np.ndarray, val_metas: list[dict], tok: JaVLMTokenizer, device: str, steps: int = 550):
    print("\n" + "=" * 92)
    print("👁️  [Stage 0] Mini-CLIP ＋ パッチ幾何属性 事前学習（色・形・空間の分離視覚表現を獲得）")
    print("=" * 92, flush=True)
    clip = MiniCLIP(vit, tok.vocab_size, emb_dim=192).to(device)
    # Stage 0 終了後に破棄する独立な色・形パッチ予測ヘッド（色と形を独立表現へ分離！）
    aux_color = nn.Linear(vit.dim, len(COLORS) + 1).to(device)
    aux_shape = nn.Linear(vit.dim, len(SHAPES) + 1).to(device)

    train_caps = [tok.encode(make_caption(m))[:90] for m in train_metas]
    val_caps = [tok.encode(make_caption(m))[:90] for m in val_metas]
    tr_ycol, tr_yshp = _meta_to_dense_targets(train_metas, device)
    va_ycol, va_yshp = _meta_to_dense_targets(val_metas, device)

    def pad_caps(cap_list):
        ml = max(len(c) for c in cap_list)
        out = torch.zeros((len(cap_list), ml), dtype=torch.long, device=device)
        for i, c in enumerate(cap_list):
            out[i, : len(c)] = torch.tensor(c, dtype=torch.long)
        return out

    all_params = list(clip.parameters()) + list(aux_color.parameters()) + list(aux_shape.parameters())
    opt = torch.optim.AdamW(all_params, lr=1.8e-3, weight_decay=0.04)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    history = []
    t0 = time.perf_counter()
    n_tr = len(train_imgs)
    BS = 64

    for step in range(1, steps + 1):
        clip.train(); aux_color.train(); aux_shape.train()
        idxs = np.random.randint(0, n_tr, size=BS)
        ib = torch.from_numpy(train_imgs[idxs]).to(device)
        tb = pad_caps([train_caps[i] for i in idxs])
        yc = tr_ycol[idxs]
        ys = tr_yshp[idxs]
        with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
            feats = vit(ib)  # (B, 64, dim)
            zi = F.normalize(clip.img_proj(feats.mean(dim=1)), dim=-1)
            zt = clip.encode_text(tb)
            scale = clip.logit_scale.exp().clamp(max=50.0)
            sim = scale * (zi @ zt.T)
            lbl = torch.arange(BS, device=device)
            loss_clip = 0.5 * (F.cross_entropy(sim, lbl) + F.cross_entropy(sim.T, lbl))
            loss_col = F.cross_entropy(aux_color(feats).reshape(-1, len(COLORS) + 1), yc.reshape(-1))
            loss_shp = F.cross_entropy(aux_shape(feats).reshape(-1, len(SHAPES) + 1), ys.reshape(-1))
            loss = loss_clip + 1.5 * loss_col + 2.5 * loss_shp
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        opt.step()
        sched.step()

        if step in (1, 110, 220, 330, 440, steps):
            clip.eval(); aux_color.eval(); aux_shape.eval()
            with torch.no_grad():
                v_ib = torch.from_numpy(val_imgs[:128]).to(device)
                v_tb = pad_caps(val_caps[:128])
                with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                    v_feats = vit(v_ib)
                    v_loss, sim_v = clip(v_ib, v_tb)
                    fg_mask = va_yshp[:128] > 0
                    shp_acc = float((aux_shape(v_feats).argmax(dim=-1)[fg_mask] == va_yshp[:128][fg_mask]).float().mean().item() * 100.0)
                    col_acc = float((aux_color(v_feats).argmax(dim=-1)[fg_mask] == va_ycol[:128][fg_mask]).float().mean().item() * 100.0)
                top1 = float((sim_v.argmax(dim=1) == torch.arange(128, device=device)).float().mean().item() * 100.0)
                top5 = float((sim_v.topk(5, dim=1).indices == torch.arange(128, device=device).unsqueeze(1)).any(dim=1).float().mean().item() * 100.0)
            history.append({"step": step, "val_loss": round(float(v_loss.item()), 4), "r_at_1": round(top1, 2), "r_at_5": round(top5, 2), "patch_shape_acc": round(shp_acc, 2), "patch_color_acc": round(col_acc, 2)})
            print(f"   [Mini-CLIP+Attr] Step {step:3d}/{steps} | R@1: {top1:5.1f}% | R@5: {top5:5.1f}% | パッチ色: {col_acc:5.1f}% | パッチ形: {shp_acc:5.1f}%", flush=True)

    elapsed = round(time.perf_counter() - t0, 1)
    print(f"   ✅ Stage 0 視覚事前学習完了 ({elapsed}秒)", flush=True)
    return history, elapsed


def train_vlm(
    model: MiniLLaVA,
    train_imgs: np.ndarray,
    train_qa: list,
    val_imgs: np.ndarray,
    val_qa: list,
    tok: JaVLMTokenizer,
    device: str,
    steps: int,
    lr: float,
    label: str,
    freeze_vit: bool = False,
) -> tuple[list[dict], float]:
    for p in model.vit.parameters():
        p.requires_grad = not freeze_vit

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.04, betas=(0.9, 0.95))
    warmup = max(30, steps // 12)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, steps - warmup)))
    )
    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    rng = random.Random(42)
    history = []
    t0 = time.perf_counter()
    eval_every = max(100, steps // 5)

    for step in range(1, steps + 1):
        model.train()
        if freeze_vit:
            model.vit.eval()
        batch = rng.sample(train_qa, 48)
        ib, xb, yb = encode_vqa_batch(train_imgs, batch, tok, device)
        with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
            logits = model(ib, xb)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()

        if step == 1 or step % eval_every == 0 or step == steps:
            model.eval()
            val_losses = []
            with torch.no_grad():
                for start in range(0, min(len(val_qa), 240), 48):
                    vb = val_qa[start : start + 48]
                    vi, vx, vy = encode_vqa_batch(val_imgs, vb, tok, device)
                    with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                        vl = F.cross_entropy(model(vi, vx).reshape(-1, tok.vocab_size), vy.reshape(-1), ignore_index=-100)
                    val_losses.append(float(vl.item()))
            v_avg = sum(val_losses) / len(val_losses)
            history.append({"step": step, "val_loss": round(v_avg, 4), "val_ppl": round(math.exp(min(v_avg, 15.0)), 3)})
            print(f"   [{label:<28}] Step {step:4d}/{steps} | Unseen ValLoss: {v_avg:.4f} | ValPPL: {math.exp(min(v_avg, 15.0)):6.2f}", flush=True)

    return history, round(time.perf_counter() - t0, 1)


@torch.no_grad()
def evaluate_vqa(model: MiniLLaVA, val_imgs: np.ndarray, val_qa: list, zs_imgs: np.ndarray, zs_qa: list, tok: JaVLMTokenizer, device: str) -> tuple[dict, list[dict]]:
    """5大視覚タスク（未知画像）＋ Zero-Shot 未知組合せ（紫の星・緑の十字）の厳密正答率を計測。"""
    model.eval()
    by_task = {}
    samples_out = []

    def run_set(imgs_np, qa_list, collect_samples=False):
        for idx_item, (s_idx, task, q, gold) in enumerate(qa_list):
            img_t = torch.from_numpy(imgs_np[s_idx : s_idx + 1]).to(device)
            p_ids = tok.encode(f"質問：{q}\n回答：")
            pred_ids = model.generate_answer(img_t, p_ids, tok.eos_id, max_new=56)
            pred = tok.decode(pred_ids).strip()
            ok = (pred == gold)
            by_task.setdefault(task, [0, 0])
            by_task[task][0] += int(ok)
            by_task[task][1] += 1
            if collect_samples and len(samples_out) < 12:
                samples_out.append({"scene_idx": s_idx, "task": task, "q": q, "gold": gold, "pred": pred, "ok": ok})

    # 各タスク均等に評価 (val_qa から最大 400問 + Zero-Shot 120問)
    run_set(val_imgs, val_qa[:400], collect_samples=False)
    run_set(zs_imgs, zs_qa[:120], collect_samples=True)

    res = {}
    tot_c = tot_n = 0
    for task in ("recognition", "counting", "spatial", "yesno", "caption", "zeroshot_combo"):
        c, n = by_task.get(task, [0, 1])
        res[task] = round(100.0 * c / max(n, 1), 2)
        if task != "zeroshot_combo":
            tot_c += c
            tot_n += n
    res["overall_5tasks"] = round(100.0 * tot_c / max(tot_n, 1), 2)
    return res, samples_out


# ============================================================
# 7. メイン実行
# ============================================================
def main():
    base_dir = Path(__file__).parent
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"

    print("=" * 92)
    print("🚀 実験L：画像が見える自作ミニVLM「Mini-LLaVA」（フルスクラッチ視覚言語モデル）")
    print("   Mini-ViT (8x8パッチ=64視覚トークン) + 2層MLP Projector + Mini-Llama3")
    print(f"🖥️  使用デバイス: {device.upper()} ({gpu_name}) | PyTorch {torch.__version__}")
    print("=" * 92, flush=True)

    # 1. 厳密非重複データ生成（学習 6,000シーン / 未知検証 300シーン / Zero-Shot組合せ 150シーン）
    print("🎨 アンチエイリアス 64x64 RGB 視覚VQAデータセットを生成中...", flush=True)
    t_gen = time.perf_counter()
    train_imgs, train_metas, train_qa = build_dataset(6000, seed=100, allow_heldout=False, force_heldout=False)
    val_imgs, val_metas, val_qa = build_dataset(300, seed=9001, allow_heldout=False, force_heldout=False)
    zs_imgs, zs_metas, zs_qa = build_dataset(150, seed=9999, allow_heldout=True, force_heldout=True)

    all_texts = [make_caption(m) for m in train_metas[:400]] + [f"質問：{q}\n回答：{a}" for _, _, q, a in train_qa[:2000]]
    all_texts += [f"質問：{q}\n回答：{a}" for _, _, q, a in zs_qa[:100]]
    tok = JaVLMTokenizer.build_from_texts(all_texts)
    print(
        f"   ✅ 生成完了 ({time.perf_counter()-t_gen:.1f}s) | 学習: {len(train_imgs):,}画像 ({len(train_qa):,} VQA) | "
        f"未知検証: {len(val_imgs)}画像 ({len(val_qa)} VQA) | Zero-Shot組合せ: {len(zs_imgs)}画像 | 語彙: {tok.vocab_size}字",
        flush=True,
    )

    llm_cfg = Llama3Config(vocab_size=tok.vocab_size, block_size=128, n_embd=256, n_head=8, n_kv_head=2, n_layer=4, ffn_dim=768, dropout=0.05)

    # 2. 対照① Blind LLM（目隠し・画像ゼロ — テキスト先入観からの当てずっぽう下限！）
    print("\n" + "=" * 92)
    print("🙈 [対照①] Blind LLM（画像ゼロ・目隠し対照：視覚なしの下限ベースライン）")
    print("=" * 92, flush=True)
    torch.manual_seed(42)
    vit_dummy = MiniViT(img_size=64, patch_size=8, dim=192, n_layer=4, n_head=6, ffn_dim=512)
    m_blind = MiniLLaVA(vit_dummy, llm_cfg, blind=True).to(device)
    blind_hist, blind_sec = train_vlm(m_blind, train_imgs, train_qa, val_imgs, val_qa, tok, device, steps=500, lr=1.8e-3, label="① Blind LLM (目隠し)", freeze_vit=True)
    blind_acc, _ = evaluate_vqa(m_blind, val_imgs, val_qa, zs_imgs, zs_qa, tok, device)
    print(f"   📊 Blind 未知正答率: 総合 {blind_acc['overall_5tasks']:.1f}% | 認識 {blind_acc['recognition']:.1f}% | 個数 {blind_acc['counting']:.1f}% | 空間 {blind_acc['spatial']:.1f}% | Yes/No {blind_acc['yesno']:.1f}% | Zero-Shot {blind_acc['zeroshot_combo']:.1f}%", flush=True)

    # 3. Stage 0: Mini-CLIP + パッチ幾何属性 事前学習
    torch.manual_seed(42)
    vit = MiniViT(img_size=64, patch_size=8, dim=192, n_layer=4, n_head=6, ffn_dim=512).to(device)
    clip_hist, clip_sec = train_clip_stage0(vit, train_imgs, train_metas, val_imgs, val_metas, tok, device, steps=550)

    # 4. Stage 1: LLaVA Feature Alignment（事前学習済み Mini-ViT 凍結 → 2層MLP Projector でLLMへ接続）
    print("\n" + "=" * 92)
    print("🔗 [Stage 1] Mini-LLaVA 接続学習（Mini-ViT 凍結 → 2層MLP Projector でLLMへ接続）")
    print("=" * 92, flush=True)
    torch.manual_seed(42)
    m_vlm = MiniLLaVA(vit, llm_cfg, blind=False).to(device)
    p_info = m_vlm.count_parameters()
    print(f"   📐 Mini-LLaVA 総パラメータ: {p_info['total']:,} (Mini-ViT: {p_info['vit']:,} / MLP Projector: {p_info['projector']:,} / Mini-Llama3: {p_info['llm']:,})", flush=True)
    s1_hist, s1_sec = train_vlm(m_vlm, train_imgs, train_qa, val_imgs, val_qa, tok, device, steps=750, lr=1.5e-3, label="② Stage 1 (ViT凍結)", freeze_vit=True)
    s1_acc, _ = evaluate_vqa(m_vlm, val_imgs, val_qa, zs_imgs, zs_qa, tok, device)
    print(f"   📊 Stage 1 未知正答率: 総合 {s1_acc['overall_5tasks']:.1f}% | 認識 {s1_acc['recognition']:.1f}% | 個数 {s1_acc['counting']:.1f}% | 空間 {s1_acc['spatial']:.1f}% | Yes/No {s1_acc['yesno']:.1f}% | 説明 {s1_acc['caption']:.1f}% | Zero-Shot {s1_acc['zeroshot_combo']:.1f}%", flush=True)

    # 5. Stage 2: LLaVA End-to-End Visual Instruction Tuning（ViT + Projector + Llama 3 全層統合学習！）
    print("\n" + "=" * 92)
    print("🔥 [Stage 2] Mini-LLaVA End-to-End 視覚指示チューニング（ViT + Projector + Llama 3 統合）")
    print("=" * 92, flush=True)
    s2_hist, s2_sec = train_vlm(m_vlm, train_imgs, train_qa, val_imgs, val_qa, tok, device, steps=1000, lr=5.0e-4, label="③ Stage 2 (End-to-End)", freeze_vit=False)
    s2_acc, zs_samples = evaluate_vqa(m_vlm, val_imgs, val_qa, zs_imgs, zs_qa, tok, device)
    print(f"   🏆 Stage 2 未知正答率: 総合 {s2_acc['overall_5tasks']:.1f}% | 認識 {s2_acc['recognition']:.1f}% | 個数 {s2_acc['counting']:.1f}% | 空間 {s2_acc['spatial']:.1f}% | Yes/No {s2_acc['yesno']:.1f}% | 説明 {s2_acc['caption']:.1f}% | Zero-Shot {s2_acc['zeroshot_combo']:.1f}%", flush=True)

    # 6. 視線ヒートマップ（Where is Mini-LLaVA Looking?）＆ 可視化用ギャラリーデータ保存
    # 明確に離れた2図形（左上に赤い丸・右下に青い星）の制御テスト画像を生成し、2つの質問に対する視線を比較！
    rng_vis = random.Random(777)
    gaze_objs = [
        {"color": "赤", "rgb": dict(COLORS)["赤"], "shape": "丸", "cx": 16.0, "cy": 16.0, "r": 10.5, "pos": "左上", "angle": 0.0},
        {"color": "青", "rgb": dict(COLORS)["青"], "shape": "星", "cx": 48.0, "cy": 48.0, "r": 11.0, "pos": "右下", "angle": 0.0},
    ]
    gaze_img = render_scene(gaze_objs, dict(BACKGROUNDS)["白背景"], rng_vis)
    gaze_img_t = torch.from_numpy(gaze_img[None]).to(device)

    gaze_q1 = "左上にある図形の色と形は何ですか？"
    gaze_q2 = "右下にある図形の色と形は何ですか？"
    ans1_ids, gaze_map1 = m_vlm.generate_answer(gaze_img_t, tok.encode(f"質問：{gaze_q1}\n回答："), tok.eos_id, return_gaze=True)
    ans2_ids, gaze_map2 = m_vlm.generate_answer(gaze_img_t, tok.encode(f"質問：{gaze_q2}\n回答："), tok.eos_id, return_gaze=True)
    gaze_ans1 = tok.decode(ans1_ids)
    gaze_ans2 = tok.decode(ans2_ids)
    print(f"\n👀 [クロスモーダル視線解析]")
    print(f"   Q1: {gaze_q1} -> 回答: {gaze_ans1} (左上象限Attention比: {gaze_map1[:4,:4].sum()/gaze_map1.sum()*100:.1f}%)")
    print(f"   Q2: {gaze_q2} -> 回答: {gaze_ans2} (右下象限Attention比: {gaze_map2[4:,4:].sum()/gaze_map2.sum()*100:.1f}%)", flush=True)

    # ギャラリー用代表サンプル4枚（通常未知3枚 + Zero-Shot「紫の星」1枚）を保存
    gallery = []
    # 1) Counting, 2) Spatial, 3) Caption, 4) Zero-Shot 紫の星
    for want_task, src_imgs, src_qa in [
        ("counting", val_imgs, val_qa),
        ("spatial", val_imgs, val_qa),
        ("caption", val_imgs, val_qa),
        ("zeroshot_combo", zs_imgs, zs_qa),
    ]:
        for s_idx, task, q, gold in src_qa:
            if task != want_task:
                continue
            if want_task == "zeroshot_combo" and "紫の星" not in gold:
                continue
            img_t = torch.from_numpy(src_imgs[s_idx : s_idx + 1]).to(device)
            pred = tok.decode(m_vlm.generate_answer(img_t, tok.encode(f"質問：{q}\n回答："), tok.eos_id)).strip()
            if pred == gold:
                gallery.append({"task": task, "q": q, "gold": gold, "pred": pred, "img": src_imgs[s_idx].tolist()})
                break

    # チェックポイント＆結果保存
    torch.save(
        {
            "vit_cfg": {"img_size": 64, "patch_size": 8, "dim": 192, "n_layer": 4, "n_head": 6, "ffn_dim": 512},
            "llm_cfg": asdict(llm_cfg),
            "itos": tok.itos,
            "model_state": {k: v.half().cpu() for k, v in m_vlm.state_dict().items()},
        },
        base_dir / "mini_llava_ja_5m.pt",
    )

    out_data = {
        "device": gpu_name,
        "params": p_info,
        "held_out_combos": [list(c) for c in sorted(HELD_OUT_COMBOS)],
        "stage0_clip": {"history": clip_hist, "train_sec": clip_sec},
        "blind_baseline": {"acc": blind_acc, "history": blind_hist, "train_sec": blind_sec},
        "stage1_projector_align": {"acc": s1_acc, "history": s1_hist, "train_sec": s1_sec},
        "stage2_end2end_llava": {"acc": s2_acc, "history": s2_hist, "train_sec": s2_sec},
        "gaze_analysis": {
            "img": gaze_img.tolist(),
            "q1": gaze_q1,
            "ans1": gaze_ans1,
            "map1": gaze_map1.tolist(),
            "q1_tl_pct": round(float(gaze_map1[:4, :4].sum() / gaze_map1.sum() * 100.0), 1),
            "q2": gaze_q2,
            "ans2": gaze_ans2,
            "map2": gaze_map2.tolist(),
            "q2_br_pct": round(float(gaze_map2[4:, 4:].sum() / gaze_map2.sum() * 100.0), 1),
        },
        "gallery_samples": gallery,
        "zeroshot_preview": zs_samples[:6],
    }
    (base_dir / "vlm_llava_results.json").write_text(json.dumps(out_data, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 92)
    print("🏆 実験L（Mini-LLaVA 5.0M）完了サマリー")
    print(f"   🙈 Blind (目隠し)    : 5タスク総合 {blind_acc['overall_5tasks']:5.1f}% | Zero-Shot未知組合せ {blind_acc['zeroshot_combo']:5.1f}%")
    print(f"   🔗 Stage 1 (ViT凍結) : 5タスク総合 {s1_acc['overall_5tasks']:5.1f}% | Zero-Shot未知組合せ {s1_acc['zeroshot_combo']:5.1f}%")
    print(f"   🔥 Stage 2 (統合学習): 5タスク総合 {s2_acc['overall_5tasks']:5.1f}% | Zero-Shot未知組合せ {s2_acc['zeroshot_combo']:5.1f}%")
    print("💾 保存先: vlm_llava_results.json + mini_llava_ja_5m.pt")
    print("=" * 92, flush=True)


if __name__ == "__main__":
    main()

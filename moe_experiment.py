import json
import math
import time
import warnings
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
import torch
import torch.nn as nn
import torch.nn.functional as F

from distill_experiment import split_by_chunks
from llama3_bpe_experiment import (
    GroupedQueryAttention,
    Llama3Config,
    MiniLlama3,
    RMSNorm,
    precompute_rope_freqs,
)


# ==========================================
# 1. Sparse Mixture of Experts (MoE) レイヤー実装
#    (Mixtral Top-2 Routing + Switch Transformer Load-Balancing Loss)
# ==========================================
@dataclass
class MoEConfig:
    vocab_size: int
    block_size: int = 128
    n_embd: int = 128
    n_head: int = 8
    n_kv_head: int = 2
    n_layer: int = 4
    n_experts: int = 8         # 総Expert数 (E = 8)
    top_k: int = 2             # トークンあたり稼働するExpert数 (K = 2)
    expert_ffn_dim: int = 192  # 2 × 192 = 384 → Dense(ffn_dim=384)と稼働FLOPs完全一致！
    rope_theta: float = 10000.0
    dropout: float = 0.15


class ExpertSwiGLU(nn.Module):
    def __init__(self, n_embd: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.w_gate = nn.Linear(n_embd, hidden_dim, bias=False)
        self.w_up = nn.Linear(n_embd, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, n_embd, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class SparseMoELayer(nn.Module):
    """
    各トークンを Router で採点し、上位 Top-K (K=2) の Expert だけをスパースに稼働させる。
    同時に Switch Transformer 式の負荷分散補助損失 L_aux = E * sum_e (f_e * P_e) を返す。
    """

    def __init__(self, cfg: MoEConfig):
        super().__init__()
        self.n_experts = cfg.n_experts
        self.top_k = cfg.top_k
        self.router = nn.Linear(cfg.n_embd, cfg.n_experts, bias=False)
        self.experts = nn.ModuleList(
            [ExpertSwiGLU(cfg.n_embd, cfg.expert_ffn_dim, cfg.dropout) for _ in range(cfg.n_experts)]
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        x: (B, T, C)
        returns: (out, aux_loss, top1_indices)
        """
        B, T, C = x.shape
        x_flat = x.reshape(-1, C)  # (N, C), N = B * T
        N = x_flat.size(0)

        # 1. Router で全 Expert の確率分布を計算
        router_logits = self.router(x_flat)  # (N, E)
        router_probs = F.softmax(router_logits.float(), dim=-1)  # (N, E)

        # 2. Top-K Expert を選択し、選ばれた K 個のゲート重みを再正規化
        top_probs, top_indices = torch.topk(router_probs, k=self.top_k, dim=-1)  # (N, K)
        top_weights = top_probs / top_probs.sum(dim=-1, keepdim=True).clamp(min=1e-9)  # (N, K)

        # 3. 負荷分散補助損失 (Switch Transformer / Mixtral): L_aux = E * sum_e (f_e * P_e)
        #    f_e: Top-1でExpert eに割り当てられたトークン比率, P_e: Router平均確率
        one_hot_top1 = F.one_hot(top_indices[:, 0], num_classes=self.n_experts).float()  # (N, E)
        f_e = one_hot_top1.mean(dim=0)        # (E,)
        P_e = router_probs.mean(dim=0)        # (E,)
        aux_loss = self.n_experts * (f_e * P_e).sum()

        # 4. スパース実行: 各 Expert に割り当てられたトークンだけをまとめて計算
        out_flat = torch.zeros_like(x_flat)
        for e_idx, expert in enumerate(self.experts):
            # (N, K) の中で Expert e_idx が選ばれた (token_pos, k_slot) を抽出
            tok_mask, slot_idx = torch.where(top_indices == e_idx)
            if tok_mask.numel() == 0:
                continue
            e_in = x_flat[tok_mask]
            e_out = expert(e_in)
            w = top_weights[tok_mask, slot_idx].unsqueeze(-1).type_as(e_out)
            out_flat.index_add_(0, tok_mask, (e_out * w).type_as(out_flat))

        return out_flat.view(B, T, C), aux_loss, top_indices[:, 0].view(B, T)


class MoELlama3Block(nn.Module):
    def __init__(self, cfg: MoEConfig):
        super().__init__()
        attn_cfg = Llama3Config(
            vocab_size=cfg.vocab_size,
            block_size=cfg.block_size,
            n_embd=cfg.n_embd,
            n_head=cfg.n_head,
            n_kv_head=cfg.n_kv_head,
            n_layer=cfg.n_layer,
            ffn_dim=cfg.expert_ffn_dim * cfg.top_k,
            rope_theta=cfg.rope_theta,
            dropout=cfg.dropout,
        )
        self.norm1 = RMSNorm(cfg.n_embd)
        self.attn = GroupedQueryAttention(attn_cfg)
        self.norm2 = RMSNorm(cfg.n_embd)
        self.moe = SparseMoELayer(cfg)

    def forward(self, x, cos, sin):
        h, _ = self.attn(self.norm1(x), cos, sin, kv_cache=None)
        x = x + h
        moe_out, aux_loss, top1_idx = self.moe(self.norm2(x))
        x = x + moe_out
        return x, aux_loss, top1_idx


class MiniLlama3MoE(nn.Module):
    def __init__(self, cfg: MoEConfig):
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([MoELlama3Block(cfg) for _ in range(cfg.n_layer)])
        self.norm_f = RMSNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight  # Weight Tying

        cos, sin = precompute_rope_freqs(cfg.n_embd // cfg.n_head, cfg.block_size * 2, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_total_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def count_active_parameters(self) -> int:
        """1トークン推論時に実際に稼働するパラメータ数（DenseとのISO-FLOPs比較用）"""
        total = self.count_total_parameters()
        per_expert = sum(p.numel() for p in self.blocks[0].moe.experts[0].parameters())
        inactive = self.cfg.n_layer * (self.cfg.n_experts - self.cfg.top_k) * per_expert
        return total - inactive

    def forward(self, idx: torch.Tensor, return_routing: bool = False):
        B, T = idx.shape
        x = self.drop(self.token_embedding(idx))
        cos = self.rope_cos[:T]
        sin = self.rope_sin[:T]

        total_aux = torch.tensor(0.0, device=idx.device)
        routing_layers = []
        for block in self.blocks:
            x, aux_i, top1_i = block(x, cos, sin)
            total_aux = total_aux + aux_i
            if return_routing:
                routing_layers.append(top1_i)

        logits = self.lm_head(self.norm_f(x))
        mean_aux = total_aux / self.cfg.n_layer
        if return_routing:
            return logits, mean_aux, routing_layers
        return logits, mean_aux


# ==========================================
# 2. 日本語文字カテゴリ分類 & Expert 専門分業解析
# ==========================================
def classify_ja_char(ch: str) -> str:
    if ch in ("。", "、", "・", "？", "！"):
        return "句読点(。、)"
    if ch in ("「", "」", "『", "』", "（", "）"):
        return "会話括弧(「」)"
    if ch in ("\n", " ", "　"):
        return "改行・空白"
    code = ord(ch)
    if 0x3041 <= code <= 0x309F:
        return "ひらがな"
    if 0x30A1 <= code <= 0x30FF or ch == "ー":
        return "カタカナ"
    if 0x4E00 <= code <= 0x9FFF or ch == "々":
        return "漢字"
    return "その他"


def get_batch(data: torch.Tensor, block_size: int, batch_size: int, device: str):
    ix = torch.randint(0, len(data) - block_size - 1, (batch_size,), device=device)
    offsets = torch.arange(block_size, device=device)
    x = data[ix.unsqueeze(1) + offsets.unsqueeze(0)]
    y = data[ix.unsqueeze(1) + offsets.unsqueeze(0) + 1]
    return x, y


@torch.no_grad()
def evaluate_lm_and_routing(
    model: nn.Module,
    val_data: torch.Tensor,
    block_size: int,
    device: str,
    itos: dict[int, str],
    is_moe: bool = False,
) -> dict:
    model.eval()
    total_loss = 0.0
    total_top1 = 0
    total_top5 = 0
    total_tokens = 0
    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    n_experts = model.cfg.n_experts if is_moe else 0
    n_layers = model.cfg.n_layer
    expert_counts_all = [[0] * n_experts for _ in range(n_layers)] if is_moe else None
    # 最終層 (Layer 3) の 6カテゴリ × 8 Experts 専門分業カウント
    cats = ["漢字", "ひらがな", "カタカナ", "句読点(。、)", "会話括弧(「」)", "改行・空白"]
    cat_to_idx = {c: i for i, c in enumerate(cats)}
    spec_matrix = [[0] * n_experts for _ in range(len(cats))] if is_moe else None

    n = len(val_data) - 1
    for start in range(0, n - block_size, block_size * 32):
        xs, ys = [], []
        for s in range(start, min(start + block_size * 32, n - block_size), block_size):
            xs.append(val_data[s : s + block_size])
            ys.append(val_data[s + 1 : s + block_size + 1])
        if not xs:
            break
        xb = torch.stack(xs, dim=0)
        yb = torch.stack(ys, dim=0)
        with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
            if is_moe:
                logits, _, routings = model(xb, return_routing=True)
            else:
                logits = model(xb)
            loss_sum = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1), reduction="sum")

        total_loss += loss_sum.item()
        flat_l = logits.reshape(-1, logits.size(-1))
        flat_y = yb.reshape(-1)
        top5 = torch.topk(flat_l, k=5, dim=-1).indices
        total_top1 += (top5[:, 0] == flat_y).sum().item()
        total_top5 += (top5 == flat_y.unsqueeze(1)).any(dim=1).sum().item()
        total_tokens += flat_y.numel()

        if is_moe:
            for l_i, r_l in enumerate(routings):
                bc = torch.bincount(r_l.reshape(-1), minlength=n_experts).tolist()
                for e_i in range(n_experts):
                    expert_counts_all[l_i][e_i] += bc[e_i]
            # 最終層 (Layer 3) で入力文字カテゴリごとのExpert割当を集計
            last_r = routings[-1].reshape(-1).tolist()
            flat_x = xb.reshape(-1).tolist()
            for tok_id, e_id in zip(flat_x, last_r):
                cat = classify_ja_char(itos[tok_id])
                if cat in cat_to_idx:
                    spec_matrix[cat_to_idx[cat]][e_id] += 1

    avg_loss = total_loss / total_tokens
    res = {
        "val_loss": round(avg_loss, 4),
        "val_ppl": round(math.exp(avg_loss), 2),
        "top1_acc": round(100.0 * total_top1 / total_tokens, 2),
        "top5_acc": round(100.0 * total_top5 / total_tokens, 2),
    }

    if is_moe:
        # 全層平均のExpert使用率とエントロピー（最大 log2(8) = 3.000 bits）
        agg = [sum(expert_counts_all[l][e] for l in range(n_layers)) for e in range(n_experts)]
        tot = sum(agg)
        usage_pct = [round(100.0 * c / tot, 2) for c in agg]
        ent = -sum((c / tot) * math.log2(c / tot) for c in agg if c > 0)
        active_experts = sum(1 for p in usage_pct if p >= 3.0)

        # カテゴリごとのExpert選択確率 (%) へ正規化
        spec_pct = {}
        for c_name, row in zip(cats, spec_matrix):
            row_sum = max(1, sum(row))
            spec_pct[c_name] = [round(100.0 * v / row_sum, 1) for v in row]

        res["expert_usage_pct"] = usage_pct
        res["routing_entropy_bits"] = round(ent, 3)
        res["routing_entropy_ratio"] = round(100.0 * ent / math.log2(n_experts), 1)
        res["alive_experts_ge3pct"] = active_experts
        res["specialization_layer_last_pct"] = spec_pct
    return res


def train_model(
    model: nn.Module,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    block_size: int,
    device: str,
    itos: dict[int, str],
    steps: int = 1600,
    batch_size: int = 64,
    lr: float = 2e-3,
    is_moe: bool = False,
    aux_coef: float = 0.02,
    label: str = "Model",
) -> tuple[dict, list[dict]]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.08)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=lr * 0.05)
    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    best_loss = float("inf")
    best_metrics = None
    best_state = None
    history = []
    t0 = time.perf_counter()
    eval_every = 200

    for step in range(1, steps + 1):
        model.train()
        xb, yb = get_batch(train_data, block_size, batch_size, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
            if is_moe:
                logits, aux_loss = model(xb)
                ce_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1))
                loss = ce_loss + aux_coef * aux_loss
            else:
                logits = model(xb)
                ce_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1))
                loss = ce_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step == 1 or step % eval_every == 0 or step == steps:
            m = evaluate_lm_and_routing(model, val_data, block_size, device, itos, is_moe=is_moe)
            history.append({"step": step, "train_ce": round(ce_loss.item(), 4), **m})
            extra = f" | 稼働Exp:{m['alive_experts_ge3pct']}/8 (Ent:{m['routing_entropy_bits']:.2f}/3.00)" if is_moe else ""
            print(
                f"[{label:<26}] Step {step:4d}/{steps} | ValLoss: {m['val_loss']:.4f} | "
                f"PPL: {m['val_ppl']:6.2f} | Top1: {m['top1_acc']:5.2f}%{extra}",
                flush=True,
            )
            if m["val_loss"] < best_loss:
                best_loss = m["val_loss"]
                best_metrics = dict(m)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    elapsed = round(time.perf_counter() - t0, 2)
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    best_metrics["train_time_sec"] = elapsed
    return best_metrics, history


# ==========================================
# メイン：実験F（Dense vs MoE負荷分散なし vs MoE負荷分散あり）
# ==========================================
def main():
    base_dir = Path(__file__).parent
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"

    print("=" * 92)
    print("🧠 実験F：Sparse MoE（Mixture of Experts / Top-2 Router + Load-Balancing）フルスクラッチ検証")
    print(f"🖥️  使用デバイス: {device.upper()} ({gpu_name}) | PyTorch {torch.__version__}")
    print("=" * 92)

    text = (base_dir / "aozora_corpus.txt").read_text(encoding="utf-8")
    train_text, val_text = split_by_chunks(text, val_ratio=0.1, chunk_len=2500)
    chars = sorted(list(set(text)))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for i, c in enumerate(chars)}
    vocab_size = len(chars)

    train_data = torch.tensor([stoi[c] for c in train_text], dtype=torch.long, device=device)
    val_data = torch.tensor([stoi[c] for c in val_text], dtype=torch.long, device=device)

    BLOCK = 128
    STEPS = 1400

    # ① Dense Llama 3 (1.07M 総 / 1.07M 稼働)
    dense_cfg = Llama3Config(vocab_size=vocab_size, block_size=BLOCK, n_embd=128, n_head=8, n_kv_head=2, n_layer=4, ffn_dim=384, dropout=0.15)
    torch.manual_seed(42)
    m_dense = MiniLlama3(dense_cfg).to(device)
    print(f"🦙 [1/3] ① Dense Llama 3 (通常FFN=384) | 総パラメータ: {m_dense.count_parameters():,} / 稼働: {m_dense.count_parameters():,}")
    dense_m, dense_h = train_model(m_dense, train_data, val_data, BLOCK, device, itos, steps=STEPS, is_moe=False, label="① Dense Llama 3 (1.07M)")
    dense_m["total_params"] = m_dense.count_parameters()
    dense_m["active_params"] = m_dense.count_parameters()
    print("-" * 92)

    # ② Sparse MoE（補助ロスなし λ=0.0 → Routing Collapse の検証）
    moe_cfg = MoEConfig(vocab_size=vocab_size, block_size=BLOCK, n_embd=128, n_head=8, n_kv_head=2, n_layer=4, n_experts=8, top_k=2, expert_ffn_dim=192, dropout=0.15)
    torch.manual_seed(42)
    m_moe_noaux = MiniLlama3MoE(moe_cfg).to(device)
    print(
        f"⚠️  [2/3] ② Sparse MoE (負荷分散なし λ=0.0) | 総: {m_moe_noaux.count_total_parameters():,} / "
        f"稼働: {m_moe_noaux.count_active_parameters():,} (Denseと稼働計算量ほぼ同一！)"
    )
    noaux_m, noaux_h = train_model(m_moe_noaux, train_data, val_data, BLOCK, device, itos, steps=STEPS, is_moe=True, aux_coef=0.0, label="② MoE 補助ロスなし(λ=0)")
    noaux_m["total_params"] = m_moe_noaux.count_total_parameters()
    noaux_m["active_params"] = m_moe_noaux.count_active_parameters()
    print("-" * 92)

    # ③ Sparse MoE（負荷分散あり λ=0.05 → Mixtral / DeepSeek-V3 方式）
    torch.manual_seed(42)
    m_moe_bal = MiniLlama3MoE(moe_cfg).to(device)
    print(
        f"🏆 [3/3] ③ Sparse MoE (負荷分散あり λ=0.05) | 総: {m_moe_bal.count_total_parameters():,} / "
        f"稼働: {m_moe_bal.count_active_parameters():,}"
    )
    bal_m, bal_h = train_model(m_moe_bal, train_data, val_data, BLOCK, device, itos, steps=STEPS, is_moe=True, aux_coef=0.05, label="③ MoE 負荷分散あり(λ=0.05)")
    bal_m["total_params"] = m_moe_bal.count_total_parameters()
    bal_m["active_params"] = m_moe_bal.count_active_parameters()
    torch.save(m_moe_bal.state_dict(), base_dir / "llama3_moe_model.pt")

    # 最終比較表示
    print("\n" + "=" * 92)
    print("📊 実験F 最終比較テーブル（同一稼働計算量 ISO-FLOPs 対決：未知25,000文字）")
    print("=" * 92)
    print(f"{'モデル':<28} | {'総パラメータ':>10} | {'稼働パラメータ':>10} | {'ValLoss':>7} | {'PPL(低=良)':>10} | {'Top1':>7} | {'Router Entropy':>15}")
    print("-" * 92)
    for name, m in [
        ("① Dense Llama 3 (FFN=384)", dense_m),
        ("② MoE 補助ロスなし (λ=0.0)", noaux_m),
        ("🏆 ③ MoE 負荷分散あり (λ=0.05)", bal_m),
    ]:
        ent_s = f"{m['routing_entropy_bits']:.3f}/3.000 ({m['alive_experts_ge3pct']}/8)" if "routing_entropy_bits" in m else "N/A (Dense)"
        print(
            f"{name:<28} | {m['total_params']:>10,} | {m['active_params']:>10,} | "
            f"{m['val_loss']:>7.4f} | {m['val_ppl']:>10.2f} | {m['top1_acc']:>6.2f}% | {ent_s:>15}"
        )
    print("=" * 92)

    print("\n【Expert 使用率比較（理想均一 = 各12.5%）】")
    print(f"  ⚠️ 補助ロスなし (λ=0.0) : {noaux_m['expert_usage_pct']}")
    print(f"  🏆 負荷分散あり (λ=0.05): {bal_m['expert_usage_pct']}")

    print("\n【最終層 (Layer 3) 日本語カテゴリ別 Expert 専門分業マップ (%) — 負荷分散ありMoE】")
    header = f"  {'文字カテゴリ':<14} | " + " | ".join(f"Exp{i}" for i in range(8))
    print(header)
    print("  " + "-" * len(header))
    for cat, row in bal_m["specialization_layer_last_pct"].items():
        top_e = row.index(max(row))
        vals = " | ".join(f"{v:4.1f}" for v in row)
        print(f"  {cat:<14} | {vals}   ← 主担当: Expert {top_e} ({max(row):.1f}%)")

    out = {
        "device": gpu_name,
        "torch_version": torch.__version__,
        "summary": {"dense_llama3": dense_m, "moe_no_aux": noaux_m, "moe_balanced": bal_m},
        "history": {"dense_llama3": dense_h, "moe_no_aux": noaux_h, "moe_balanced": bal_h},
    }
    (base_dir / "moe_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n💾 全結果を moe_results.json に保存しました。")


if __name__ == "__main__":
    main()

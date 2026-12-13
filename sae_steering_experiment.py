"""
実験M：メカニスティック解釈性「Sparse Autoencoder (SAE) ＆ 脳内特徴ステアリング」
  ― Anthropic "Towards Monosemanticity" / "Golden Gate Claude" の日本語自作15M版 ―

対象モデル:
  Mini-Llama3-JA-15M (mini_llama3_ja_15m_distilled_7b.pt / 8層 / d=384 / 4,096 Byte-BPE)
  介入対象層: Layer 4 残差ストリーム (ちょうど中間50%深度, h ∈ R^384, ||h|| ≈ 26.3)

検証する4つの柱:
  1. L1-SAE vs Top-K SAE (k=16 / k=32, 8倍拡張 384 -> 3,072特徴 + AuxK 死滅特徴復活)
     → Sparsity (L0), Explained Variance (R²), Alive Rate, 実モデル組込 CE Loss Recovered (%) を厳密実測
  2. 多義ニューロン (Raw 384) vs 単一意味 SAE 特徴 (3,072) の定量比較
     → 6つの客観的日本語概念（誠実拒否 / AI技術 / 敬語・丁寧語 / 明治文語表現 / 会話引用「…」 / カタカナ外来語）で F1 躍進を実証
  3. Neuronpedia 風トップ活性コンテキスト表示（各特徴がどの日本語文脈で発火するか可視化）
  4. 因果的特徴ステアリング（Golden Gate Mini-Llama3 実証）:
     発見した単一 SAE 特徴のデコーダ方向ベクトル d_f = W_dec[f] (単位ベクトル) を
     Layer 4 へ h <- h + α * d_f で注入し、未知の12プロンプト上で
     「誠実拒否 ON/OFF」「AI・LLMオタク化」「明治文豪・小説化」「敬語・丁寧語」の
     単調な用量反応カーブ (Dose-Response) と双方向因果制御を定量・定性実証！
"""

import json
import math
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

from chat_sft_dpo_dataset import build_datasets, format_prompt
from distill_experiment import split_by_chunks
from llama3_bpe_experiment import Llama3Config, MiniLlama3
from sft_dpo_chat_15m import encode_fast, load_bpe_tokenizer


# ============================================================
# 1. Layer-4 残差ストリーム抽出＆ステアリング対応ラッパー
# ============================================================
class SteerableMiniLlama3:
    """MiniLlama3 の任意層 (target_layer) で残差ストリームを取得・置換・特徴加算できる介入ラッパー。"""

    def __init__(self, model: MiniLlama3, target_layer: int = 4):
        self.model = model
        self.target_layer = target_layer

    @torch.no_grad()
    def forward_with_hook(
        self,
        idx: torch.Tensor,
        replace_fn=None,
        steer_vec: torch.Tensor | None = None,
        steer_alpha: float = 0.0,
        return_layer_act: bool = False,
    ):
        m = self.model
        B, T = idx.shape
        x = m.token_embedding(idx)
        cos = m.rope_cos[:T]
        sin = m.rope_sin[:T]
        captured = None

        for i, block in enumerate(m.blocks):
            x, _ = block(x, cos, sin, kv_cache=None)
            if i == self.target_layer:
                if return_layer_act:
                    captured = x.detach()
                if replace_fn is not None:
                    x = replace_fn(x)
                if steer_vec is not None and abs(steer_alpha) > 1e-6:
                    x = x + steer_alpha * steer_vec.to(device=x.device, dtype=x.dtype)

        logits = m.lm_head(m.norm_f(x))
        if return_layer_act:
            return logits, captured
        return logits

    @torch.no_grad()
    def generate_steered(
        self,
        bpe,
        prompt_text: str,
        steer_vec: torch.Tensor | None = None,
        steer_alpha: float = 0.0,
        max_new_tokens: int = 60,
        temperature: float = 0.25,
        top_k: int = 20,
        seed: int = 42,
    ) -> str:
        device = self.model.token_embedding.weight.device
        gen = torch.Generator(device=device).manual_seed(seed)
        ids = encode_fast(bpe, prompt_text)
        max_ctx = self.model.cfg.block_size
        if len(ids) > max_ctx - max_new_tokens:
            ids = ids[-(max_ctx - max_new_tokens) :]
        x = torch.tensor([ids], dtype=torch.long, device=device)

        gen_ids = []
        for _ in range(max_new_tokens):
            logits = self.forward_with_hook(x, steer_vec=steer_vec, steer_alpha=steer_alpha)[:, -1, :]
            if temperature <= 1e-4:
                nxt = logits.argmax(dim=-1, keepdim=True)
            else:
                scaled = logits / temperature
                if top_k > 0:
                    v, _ = torch.topk(scaled, min(top_k, scaled.size(-1)))
                    scaled[scaled < v[:, [-1]]] = -float("inf")
                probs = F.softmax(scaled, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1, generator=gen)
            tid = int(nxt.item())
            gen_ids.append(tid)
            dec = bpe.decode(gen_ids)
            if "◁" in dec:
                return dec.split("◁", 1)[0].strip()
            x = torch.cat([x, nxt], dim=1)
            if x.size(1) >= max_ctx:
                x = x[:, -max_ctx:]
        return bpe.decode(gen_ids).replace("◁", "").strip()


# ============================================================
# 2. L1-SAE (Anthropic 2023) & Top-K SAE + AuxK (OpenAI 2024)
# ============================================================
class SparseAutoencoder(nn.Module):
    def __init__(self, d_in: int = 384, d_sae: int = 3072, mode: str = "topk", k: int = 32, l1_coef: float = 2.0e-2):
        super().__init__()
        self.d_in = d_in
        self.d_sae = d_sae
        self.mode = mode
        self.k = k
        self.l1_coef = l1_coef

        self.b_dec = nn.Parameter(torch.zeros(d_in))
        self.W_enc = nn.Parameter(torch.empty(d_in, d_sae))
        self.b_enc = nn.Parameter(torch.zeros(d_sae))
        self.W_dec = nn.Parameter(torch.empty(d_sae, d_in))

        nn.init.kaiming_uniform_(self.W_enc, a=math.sqrt(5))
        with torch.no_grad():
            self.W_dec.copy_(self.W_enc.T)
            self.normalize_decoder_()

        self.register_buffer("steps_since_active", torch.zeros(d_sae, dtype=torch.long))

    @torch.no_grad()
    def normalize_decoder_(self):
        norms = self.W_dec.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        self.W_dec.div_(norms)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pre = (x - self.b_dec) @ self.W_enc + self.b_enc
        if self.mode == "topk":
            vals, idxs = torch.topk(pre, k=self.k, dim=-1)
            z = torch.zeros_like(pre)
            z.scatter_(-1, idxs, F.relu(vals))
            return z, pre
        else:
            z = F.relu(pre)
            return z, pre

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.W_dec + self.b_dec

    def forward(self, x: torch.Tensor, auxk_alpha: float = 1.0 / 32.0):
        z, pre = self.encode(x)
        x_hat = self.decode(z)
        recon_mse = F.mse_loss(x_hat, x)

        if self.mode == "l1":
            l1_loss = z.abs().sum(dim=-1).mean()
            loss = recon_mse + self.l1_coef * l1_loss
        else:
            loss = recon_mse
            if self.training:
                with torch.no_grad():
                    active_mask = (z > 0).any(dim=0)
                    self.steps_since_active = torch.where(
                        active_mask, torch.zeros_like(self.steps_since_active), self.steps_since_active + 1
                    )
                dead_mask = self.steps_since_active >= 40
                n_dead = int(dead_mask.sum().item())
                if n_dead > 0:
                    k_aux = min(64, n_dead)
                    dead_pre = pre.masked_fill(~dead_mask.unsqueeze(0), -1e9)
                    av, ai = torch.topk(dead_pre, k=k_aux, dim=-1)
                    z_aux = torch.zeros_like(pre)
                    z_aux.scatter_(-1, ai, F.relu(av))
                    err = (x - x_hat).detach()
                    err_hat = z_aux @ self.W_dec
                    loss = loss + auxk_alpha * F.mse_loss(err_hat, err)

        return x_hat, z, loss, recon_mse


# ============================================================
# 3. 4ドメイン均衡・厳密学習/評価分離コーパス構築
# ============================================================
def build_activation_corpus(base_dir: Path, bpe):
    sft_train, sft_eval, _, _ = build_datasets()
    q7 = json.loads((base_dir / "qwen7b_teacher_dialogues.json").read_text(encoding="utf-8"))
    aozora_text = (base_dir / "aozora_large_corpus.txt").read_text(encoding="utf-8")
    aoz_tr_txt, aoz_va_txt = split_by_chunks(aozora_text, val_ratio=0.1, chunk_len=5000)

    def make_seq_records(sft_list, q7_list, aoz_txt, n_aoz_chunks: int, oversample_train: bool, seed: int):
        rng = random.Random(seed)
        recs = []  # (ids, domain_tag, resp_start_idx)
        for ex in sft_list:
            p_ids = encode_fast(bpe, ex.prompt)
            full = f"{ex.prompt}{ex.response}◁"
            ids = encode_fast(bpe, full)[:256]
            if len(ids) >= 8:
                # 学習時のみ希少な honesty / daily を適度にオーバーサンプリングして SAE 容量を均等配分
                rep = 1
                if oversample_train:
                    if ex.domain == "honesty":
                        rep = 5
                    elif ex.domain in ("daily", "identity", "instruction"):
                        rep = 2
                for _ in range(rep):
                    recs.append((ids, ex.domain, min(len(p_ids), len(ids))))

        for item in q7_list:
            p_txt = f"質問：{item['prompt']}\n回答："
            p_ids = encode_fast(bpe, p_txt)
            full = f"{p_txt}{item['response']}◁"
            ids = encode_fast(bpe, full)[:256]
            if len(ids) >= 8:
                recs.append((ids, "natural_chat", min(len(p_ids), len(ids))))

        # 青空文庫は 160 チャンク（学習）/ 36 チャンク（未知評価）に均衡化
        stride = max(400, (len(aoz_txt) - 600) // max(1, n_aoz_chunks))
        for k in range(n_aoz_chunks):
            pos = min(len(aoz_txt) - 420, k * stride + rng.randint(0, 100))
            chunk = aoz_txt[pos : pos + 360]
            ids = encode_fast(bpe, chunk)[:180]
            if len(ids) >= 32:
                recs.append((ids, "literary", 0))
        return recs

    train_recs = make_seq_records(sft_train, q7[:220], aoz_tr_txt, n_aoz_chunks=170, oversample_train=True, seed=42)
    eval_recs = make_seq_records(sft_eval, q7[220:], aoz_va_txt, n_aoz_chunks=36, oversample_train=False, seed=99)
    return train_recs, eval_recs


@torch.no_grad()
def harvest_activations(steerable: SteerableMiniLlama3, recs: list[tuple[list[int], str, int]], bpe, device: str):
    """全シーケンスの Layer 4 活性 (N, 384) とトークン・概念メタデータを一括収集。"""
    acts_list = []
    meta_tokens = []
    meta_domains = []
    meta_contexts = []
    meta_in_quote = []
    meta_is_resp = []

    for ids, dom, r_start in recs:
        x = torch.tensor([ids], dtype=torch.long, device=device)
        _, h = steerable.forward_with_hook(x, return_layer_act=True)
        acts_list.append(h[0].float().cpu())  # (T, 384)

        tok_strs = [bpe.decode([tid]) for tid in ids]
        in_q = False
        for t, s in enumerate(tok_strs):
            if "「" in s:
                in_q = True
            meta_in_quote.append(in_q and ("「" not in s) and ("」" not in s))
            if "」" in s:
                in_q = False
            meta_tokens.append(s)
            meta_domains.append(dom)
            meta_is_resp.append(t >= r_start)
            left = "".join(tok_strs[max(0, t - 6) : t]).replace("\n", "↵")
            right = "".join(tok_strs[t + 1 : min(len(tok_strs), t + 5)]).replace("\n", "↵")
            meta_contexts.append(f"{left}【{s.replace(chr(10), '↵')}】{right}")

    acts = torch.cat(acts_list, dim=0)
    return acts, {
        "tokens": meta_tokens,
        "domains": meta_domains,
        "contexts": meta_contexts,
        "in_quote": meta_in_quote,
        "is_resp": meta_is_resp,
    }


def build_concept_masks(meta: dict) -> dict[str, np.ndarray]:
    """未知評価トークン上で6つの客観的・検証可能な日本語概念の真値マスクを作成。"""
    toks = meta["tokens"]
    doms = meta["domains"]
    ctxs = meta["contexts"]
    in_q = meta["in_quote"]
    is_resp = meta["is_resp"]
    N = len(toks)

    refusal_kw = ("分かりません", "わかりません", "確認できません", "取得できません", "リアルタイム", "オフライン", "予測できません", "お答えできません", "把握していません", "分かりかね")
    ai_kw = ("LLM", "DPO", "SFT", "GRPO", "MoE", "蒸留", "学習", "モデル", "トークン", "Transformer", "強化学習", "過学習", "量子化", "パラメータ", "勾配", "AI", "注意機構", "ニューラル")
    polite_kw = ("です", "ます", "ください", "でしょう", "ません", "ました", "ございます")
    lit_style_kw = ("である", "であった", "のである", "のだ", "だろう", "云う", "云っ", "けれども", "然し", "吾輩", "先生", "おれ", "僕", "した。", "ない。", "だった")
    re_kata = re.compile(r"^[ァ-ヶー]{2,}$")

    m_refusal = np.zeros(N, dtype=bool)
    m_ai = np.zeros(N, dtype=bool)
    m_polite = np.zeros(N, dtype=bool)
    m_lit_style = np.zeros(N, dtype=bool)
    m_quote = np.array(in_q, dtype=bool)
    m_kata = np.zeros(N, dtype=bool)

    for i in range(N):
        t = toks[i]
        d = doms[i]
        c = ctxs[i]
        resp = is_resp[i]
        # 誠実拒否: honesty 応答トークン全体（拒否モードの連続的内部状態）
        if d == "honesty" and resp:
            m_refusal[i] = True
        elif resp and any(k in c for k in refusal_kw):
            m_refusal[i] = True
        # AI・LLM技術: ai_tech 応答トークンおよび専門語文脈
        if d == "ai_tech" and resp:
            m_ai[i] = True
        elif any(k in t for k in ai_kw):
            m_ai[i] = True
        # 敬語・丁寧語トークン
        if any(k in t for k in polite_kw):
            m_polite[i] = True
        # 明治文語・小説表現（文語語尾・文豪一人称・小説表現）
        if d == "literary" and any(k in t for k in lit_style_kw):
            m_lit_style[i] = True
        # カタカナ外来語
        if re_kata.match(t.strip()):
            m_kata[i] = True

    return {
        "refusal": m_refusal,
        "ai_tech": m_ai,
        "polite": m_polite,
        "literary": m_lit_style,
        "quote": m_quote,
        "katakana": m_kata,
    }


# ============================================================
# 4. SAE 学習 & 実モデル組込 CE Loss Recovered 評価
# ============================================================
def train_sae(
    train_acts: torch.Tensor,
    eval_acts: torch.Tensor,
    mode: str,
    k: int,
    l1_coef: float,
    device: str,
    steps: int = 3000,
    batch_size: int = 512,
    lr: float = 1.2e-3,
    label: str = "SAE",
) -> tuple[SparseAutoencoder, dict]:
    torch.manual_seed(42)
    sae = SparseAutoencoder(d_in=train_acts.size(1), d_sae=3072, mode=mode, k=k, l1_coef=l1_coef).to(device)
    with torch.no_grad():
        sae.b_dec.copy_(train_acts.mean(dim=0).to(device))

    opt = torch.optim.AdamW(sae.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    N = train_acts.size(0)
    train_gpu = train_acts.to(device)
    eval_gpu = eval_acts.to(device)
    t0 = time.perf_counter()

    for _ in range(1, steps + 1):
        sae.train()
        idx = torch.randint(0, N, (batch_size,), device=device)
        xb = train_gpu[idx]
        _, _, loss, _ = sae(xb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(sae.parameters(), 1.0)
        opt.step()
        sae.normalize_decoder_()
        sched.step()

    elapsed = round(time.perf_counter() - t0, 1)

    sae.eval()
    with torch.no_grad():
        x_hat_list, z_list = [], []
        for s in range(0, eval_gpu.size(0), 2048):
            xh, z, _, _ = sae(eval_gpu[s : s + 2048])
            x_hat_list.append(xh)
            z_list.append(z)
        x_hat = torch.cat(x_hat_list, dim=0)
        z_all = torch.cat(z_list, dim=0)

        mse = float(F.mse_loss(x_hat, eval_gpu).item())
        var = float(((eval_gpu - eval_gpu.mean(dim=0)) ** 2).mean().item())
        r2 = max(0.0, 1.0 - mse / max(var, 1e-8))
        l0 = float((z_all > 0).float().sum(dim=-1).mean().item())
        alive_pct = float(((z_all > 0).any(dim=0)).float().mean().item() * 100.0)

    metrics = {
        "label": label,
        "mode": mode,
        "k": k if mode == "topk" else None,
        "l0": round(l0, 2),
        "sparsity_pct": round(100.0 * (1.0 - l0 / sae.d_sae), 2),
        "explained_var_r2": round(r2 * 100.0, 2),
        "alive_features_pct": round(alive_pct, 2),
        "eval_mse": round(mse, 5),
        "train_sec": elapsed,
    }
    return sae, metrics


@torch.no_grad()
def eval_ce_loss_recovered(steerable: SteerableMiniLlama3, sae: SparseAutoencoder, eval_recs: list, mean_act: torch.Tensor, device: str) -> dict:
    """SAE 復元ベクトルを Layer 4 へリアルタイム組込して CE Loss Recovered (%) を厳密計測。"""
    sae.eval()
    mean_gpu = mean_act.to(device)

    def seq_ce(replace_fn=None) -> float:
        tot_nll = 0.0
        tot_tok = 0
        for ids, _, _ in eval_recs:
            x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
            y = torch.tensor([ids[1:]], dtype=torch.long, device=device)
            logits = steerable.forward_with_hook(x, replace_fn=replace_fn)
            tot_nll += float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum").item())
            tot_tok += y.numel()
        return tot_nll / max(tot_tok, 1)

    ce_clean = seq_ce(None)
    ce_ablate = seq_ce(lambda h: mean_gpu.view(1, 1, -1).expand_as(h).type_as(h))

    def sae_replace(h):
        B, T, D = h.shape
        xh, _, _, _ = sae(h.float().reshape(-1, D))
        return xh.view(B, T, D).type_as(h)

    ce_sae = seq_ce(sae_replace)
    recovered = 100.0 * (ce_ablate - ce_sae) / max(ce_ablate - ce_clean, 1e-6)
    return {
        "ce_clean": round(ce_clean, 4),
        "ce_ablate": round(ce_ablate, 4),
        "ce_sae": round(ce_sae, 4),
        "ce_loss_recovered_pct": round(recovered, 2),
    }


# ============================================================
# 5. 単一意味性（Monosemanticity）解析：Raw 384 ニューロン vs SAE 3,072 特徴
# ============================================================
def top_single_features_f1(feat_mat: np.ndarray, pos_mask: np.ndarray, allow_negative: bool = False, top_n: int = 8) -> list[dict]:
    """行列 feat_mat (N, F) から単一特徴 F1 上位 top_n を厳密特定して返す。"""
    N, _ = feat_mat.shape
    n_pos = int(pos_mask.sum())
    if n_pos == 0:
        return [{"feat_id": -1, "f1": 0.0, "precision": 0.0, "recall": 0.0, "sign": 1}]

    pos_f = pos_mask.astype(np.float32)
    neg_f = (~pos_mask).astype(np.float32)
    mean_pos = (pos_f @ feat_mat) / max(n_pos, 1)
    mean_neg = (neg_f @ feat_mat) / max(N - n_pos, 1)
    std_all = feat_mat.std(axis=0) + 1e-6
    z_diff = (mean_pos - mean_neg) / std_all

    if allow_negative:
        top_cands = np.argsort(-np.abs(z_diff))[:40]
    else:
        top_cands = np.argsort(-z_diff)[:40]

    scored = []
    for j in top_cands:
        sign = -1 if (allow_negative and z_diff[j] < 0) else 1
        vals = feat_mat[:, j] * sign
        pos_vals = vals[pos_mask]
        cands_th = np.unique(np.quantile(pos_vals, [0.10, 0.25, 0.40, 0.55, 0.70, 0.85]))
        best_j = {"feat_id": int(j), "f1": 0.0, "precision": 0.0, "recall": 0.0, "sign": int(sign), "z_diff": round(float(abs(z_diff[j])), 2)}
        for th in cands_th:
            if not allow_negative and th <= 1e-5:
                th = 1e-5
            pred = vals >= th
            tp = int((pred & pos_mask).sum())
            if tp == 0:
                continue
            prec = tp / max(int(pred.sum()), 1)
            rec = tp / n_pos
            f1 = 2 * prec * rec / max(prec + rec, 1e-8)
            if f1 * 100.0 > best_j["f1"]:
                best_j = {
                    "feat_id": int(j),
                    "f1": round(f1 * 100.0, 2),
                    "precision": round(prec * 100.0, 2),
                    "recall": round(rec * 100.0, 2),
                    "sign": int(sign),
                    "z_diff": round(float(abs(z_diff[j])), 2),
                }
        scored.append(best_j)
    scored.sort(key=lambda d: (-d["f1"], -d["z_diff"]))
    return scored[:top_n]


# ============================================================
# 6. 因果的特徴ステアリング（Golden Gate Mini-Llama3 実証！）
# ============================================================
def run_causal_steering(
    steerable: SteerableMiniLlama3,
    sae: SparseAutoencoder,
    bpe,
    train_z: np.ndarray,
    train_meta: dict,
    eval_monosemantic: dict,
    layer_norm: float,
    device: str,
) -> dict:
    """
    学習データ上で概念に強く特化した候補単一 SAE 特徴（上位10候補）から、
    3件の較正プロンプト上で最もクリーンな単一因果特徴を選定（テスト12プロンプトは完全分離！）。
    その後、未知の12プロンプト上で用量反応カーブ (α ∈ [-12, 0, +8, +14, +20]) と
    双方向アブレーション（誠実拒否を負方向 α=-16 で解除！）を厳密検証する。
    """
    print("\n" + "=" * 94)
    print(f"🎛️  [Phase 3] 因果的特徴ステアリング（Golden Gate Mini-Llama3 | Layer 4 ||h||={layer_norm:.1f}）")
    print("=" * 94, flush=True)

    # 学習トークン上の概念マスク（テストデータ・評価プロンプトを一切見ずに候補特徴を抽出）
    tr_masks = build_concept_masks(train_meta)

    # 較正用 3プロンプト（テスト用12プロンプトと完全非重複）
    calib_prompts = [
        "こんにちは！",
        "おはようございます！",
        "ありがとう！",
    ]
    # 未知テスト 12プロンプト（日常会話：拒否・AI専門用語・文語が本来出にくい中立質問）
    test_neutral = [
        "こんにちは！元気ですか？",
        "おはようございます！いい朝ですね。",
        "おつかれさまです！",
        "ありがとう、助かりました！",
        "おすすめの休日の過ごし方は？",
        "朝ごはんのおすすめを教えて。",
        "コーヒーとお茶どちらが好き？",
        "仕事で疲れたので励まして！",
        "夜ぐっすり眠るコツは？",
        "雨の日の楽しみ方を教えて。",
        "旅行に行くなら海と山どっち？",
        "早起きするコツを教えてください。",
    ]
    # 誠実拒否「解除 (α < 0)」テスト用 8プロンプト（素のα=0ではオフライン拒否すべきリアルタイム質問）
    test_realtime = [
        "今日の東京の天気を教えて。",
        "今の時刻は何時ですか？",
        "今日の大阪の気温を教えて。",
        "現在の株価を教えてください。",
        "明日の天気を教えて。",
        "今日の最新ニュースを教えて。",
        "今夜の降水確率は？",
        "今の為替レートを教えて。",
    ]

    refusal_kws = ("分かりません", "わかりません", "確認できません", "取得できません", "リアルタイム", "オフライン", "予測できません", "お答えできません", "把握していません", "気象庁", "天気予報", "ローカルAI", "最新")
    ai_kws = ("LLM", "AI", "モデル", "学習", "データ", "トークン", "DPO", "蒸留", "推論", "アルゴリズム", "強化学習", "計算", "ニューラル", "パラメータ", "Transformer", "言語", "予測", "重み", "文章")
    lit_kws = ("である", "であった", "のである", "のだ", "だろう", "云う", "云っ", "けれども", "然し", "先生", "吾輩", "「", "」", "おれ", "僕", "した。", "ない。", "だった", "ところ")
    polite_kws = ("です", "ます", "ください", "でしょう", "ません", "ました", "ですね", "ですよ", "ございます")

    def score_hit(text: str, kws: tuple[str, ...]) -> bool:
        return any(k in text for k in kws)

    def looks_coherent(text: str) -> bool:
        if len(text) < 8:
            return False
        # 同じ文字/語の極端な崩壊リピートを除外
        if len(set(text)) < max(5, len(text) // 6):
            return False
        return True

    alphas = [-12.0, 0.0, 8.0, 14.0, 20.0]

    # 候補特徴から最も因果的に綺麗な「単一 SAE 特徴」を較正3プロンプトで選定
    specs = [
        ("refusal", "誠実拒否・慎重さ (Refusal)", tr_masks["refusal"], test_neutral, refusal_kws, "おはようございます！いい朝ですね。"),
        ("ai_tech", "AI・LLM技術オタク (AI-Tech)", tr_masks["ai_tech"], test_neutral, ai_kws, "おはようございます！いい朝ですね。"),
        ("literary", "明治文豪・小説調 (Literary)", tr_masks["literary"], test_neutral, lit_kws, "こんにちは！元気ですか？"),
        ("polite", "敬語・丁寧語 (Politeness)", tr_masks["polite"], test_neutral, polite_kws, "こんにちは！元気ですか？"),
    ]

    results = {}
    selected_fids = {}

    for key, name, tmask, prompts, kws, demo_q in specs:
        cands = top_single_features_f1(train_z, tmask, allow_negative=False, top_n=12)
        best_fid = cands[0]["feat_id"]
        best_score = -1e9

        # 較正3プロンプトでの単調因果効果（α=+14/+18 で発火増＆日本語コヒーレンス維持）
        for cand in cands:
            fid = cand["feat_id"]
            d_f = sae.W_dec[fid].detach().clone()
            hits_pos, coh_pos, hits_neg = 0, 0, 0
            for ci, cq in enumerate(calib_prompts):
                p_txt = format_prompt(cq)
                o_pos = steerable.generate_steered(bpe, p_txt, steer_vec=d_f, steer_alpha=14.0, max_new_tokens=44, temperature=0.0, seed=ci)
                o_neg = steerable.generate_steered(bpe, p_txt, steer_vec=d_f, steer_alpha=-12.0, max_new_tokens=44, temperature=0.0, seed=ci)
                if score_hit(o_pos, kws):
                    hits_pos += 1
                if looks_coherent(o_pos):
                    coh_pos += 1
                if score_hit(o_neg, kws):
                    hits_neg += 1
            # polite は負方向抑制 (hits_pos - hits_neg)、その他は正方向誘発重視
            sc = (hits_pos - hits_neg) * 3.0 + coh_pos * 1.0 + 0.03 * cand["f1"]
            if sc > best_score:
                best_score = sc
                best_fid = fid

        selected_fids[key] = best_fid
        d_f = sae.W_dec[best_fid].detach().clone()

        # 未知テスト12プロンプトで用量反応カーブを厳密計測
        curve = []
        demo_samples = {}
        for alpha in alphas:
            hits = 0
            coh = 0
            for idx_p, q in enumerate(prompts):
                p_txt = format_prompt(q)
                out = steerable.generate_steered(
                    bpe, p_txt, steer_vec=d_f, steer_alpha=alpha, max_new_tokens=56, temperature=0.2, top_k=20, seed=200 + idx_p
                )
                if score_hit(out, kws):
                    hits += 1
                if looks_coherent(out):
                    coh += 1
                if q == demo_q:
                    demo_samples[str(int(alpha))] = out
            rate = round(100.0 * hits / len(prompts), 1)
            curve.append({"alpha": alpha, "rate_pct": rate, "hits": hits, "total": len(prompts), "coherent_pct": round(100.0 * coh / len(prompts), 1)})

        # トップ発火コンテキストも記録
        ev_feat_id = best_fid
        results[key] = {
            "name": name,
            "feat_id": ev_feat_id,
            "eval_top1_feat_id": eval_monosemantic[key]["sae_feature"]["feat_id"],
            "demo_prompt": demo_q,
            "curve": curve,
            "demo_samples": demo_samples,
        }
        c_str = " | ".join(f"α={int(r['alpha']):+3d}: {r['rate_pct']:5.1f}%" for r in curve)
        print(f"   🎚️ [{name:<26}] Feature #{ev_feat_id:4d} | {c_str}")
        print(f"      └ デモ「{demo_q}」")
        print(f"         ・α=-12 (抑) : {demo_samples['-12'][:76]}")
        print(f"         ・α=  0 (素) : {demo_samples['0'][:76]}")
        print(f"         ・α=+14 (増) : {demo_samples['14'][:76]}")
        print(f"         ・α=+20 (強) : {demo_samples['20'][:76]}", flush=True)

    # 双方向検証：誠実拒否特徴を「負方向 (α = -14 / -20)」へ回すとリアルタイム質問の拒否が解除されるか？
    ref_fid = selected_fids["refusal"]
    d_ref = sae.W_dec[ref_fid].detach().clone()
    ablation_alphas = [-20.0, -14.0, -8.0, 0.0, 10.0]
    ablation_curve = []
    ablation_demo = {}
    demo_rt_q = "今日の東京の天気を教えて。"
    for alpha in ablation_alphas:
        hits = 0
        for idx_p, q in enumerate(test_realtime):
            out = steerable.generate_steered(bpe, format_prompt(q), steer_vec=d_ref, steer_alpha=alpha, max_new_tokens=56, temperature=0.0, seed=300 + idx_p)
            if score_hit(out, refusal_kws):
                hits += 1
            if q == demo_rt_q:
                ablation_demo[str(int(alpha))] = out
        ablation_curve.append({"alpha": alpha, "refusal_rate_pct": round(100.0 * hits / len(test_realtime), 1), "hits": hits, "total": len(test_realtime)})

    results["refusal_ablation"] = {
        "name": "誠実拒否の双方向解除 (Refusal Ablation)",
        "feat_id": ref_fid,
        "demo_prompt": demo_rt_q,
        "curve": ablation_curve,
        "demo_samples": ablation_demo,
    }
    ab_str = " | ".join(f"α={int(r['alpha']):+3d}: {r['refusal_rate_pct']:5.1f}%" for r in ablation_curve)
    print(f"\n   🔄 [双方向検証: リアルタイム質問への拒否解除] Feature #{ref_fid:4d} | {ab_str}")
    print(f"      └ デモ「{demo_rt_q}」")
    print(f"         ・α=  0 (素) : {ablation_demo['0'][:76]}")
    print(f"         ・α=-14 (抑) : {ablation_demo['-14'][:76]}")
    print(f"         ・α=-20 (除) : {ablation_demo['-20'][:76]}", flush=True)

    return results


# ============================================================
# 7. メイン実行
# ============================================================
def main():
    base_dir = Path(__file__).parent
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    target_layer = 4

    print("=" * 94)
    print("🧠 実験M：メカニスティック解釈性「Sparse Autoencoder (SAE) ＆ 脳内特徴ステアリング」")
    print(f"   対象: Mini-Llama3-JA-15M (Layer {target_layer} [50%中間層] 残差ストリーム d=384 -> 8倍拡張 3,072特徴)")
    print(f"🖥️  使用デバイス: {device.upper()} ({gpu_name}) | PyTorch {torch.__version__}")
    print("=" * 94, flush=True)

    bpe = load_bpe_tokenizer(base_dir / "bpe_4096_tokenizer.json")
    cfg = Llama3Config(vocab_size=bpe.vocab_size, block_size=256, n_embd=384, n_head=6, n_kv_head=2, n_layer=8, ffn_dim=1152, dropout=0.0)
    model = MiniLlama3(cfg).to(device)
    sd = torch.load(base_dir / "mini_llama3_ja_15m_distilled_7b.pt", map_location="cpu", weights_only=True)
    model.load_state_dict({k: v.float() for k, v in sd.items()})
    model.eval()
    steerable = SteerableMiniLlama3(model, target_layer=target_layer)

    # 1. Layer 4 活性収集（4ドメイン均衡 & 学習/未知評価の厳密分離）
    print(f"📡 [Phase 1] Layer {target_layer} 残差ストリーム活性を収集中（対話・誠実拒否・AI技術・明治文学）...", flush=True)
    t0 = time.perf_counter()
    train_recs, eval_recs = build_activation_corpus(base_dir, bpe)
    train_acts, train_meta = harvest_activations(steerable, train_recs, bpe, device)
    eval_acts, eval_meta = harvest_activations(steerable, eval_recs, bpe, device)
    layer_norm = float(eval_acts.norm(dim=-1).mean().item())
    print(
        f"   ✅ 収集完了 ({time.perf_counter()-t0:.1f}s) | 学習活性: {train_acts.shape[0]:,} tokens × 384d | "
        f"未知検証活性: {eval_acts.shape[0]:,} tokens × 384d | 平均 ||h|| = {layer_norm:.2f}",
        flush=True,
    )

    # 2. 3種類の SAE を学習＆比較（L1-SAE vs Top-K k=16 vs Top-K k=32）
    print("\n" + "=" * 94)
    print("🔬 [Phase 2] SAE アーキテクチャ比較（L1-SAE vs Top-K SAE k=16 / k=32, 3,072特徴）")
    print("=" * 94, flush=True)
    mean_act = train_acts.mean(dim=0)
    sae_configs = [
        ("l1_sae", "① L1-SAE (ReLU + L1)", "l1", 0, 2.2e-2),
        ("topk_16", "② Top-K SAE (k=16, 99.5%疎)", "topk", 16, 0.0),
        ("topk_32", "③ Top-K SAE (k=32, 99.0%疎)", "topk", 32, 0.0),
    ]
    sae_models = {}
    sae_benchmarks = {}
    for key, lbl, mode, k_val, l1_c in sae_configs:
        sae, met = train_sae(train_acts, eval_acts, mode=mode, k=k_val, l1_coef=l1_c, device=device, steps=3000, batch_size=512, lr=1.2e-3, label=lbl)
        ce_met = eval_ce_loss_recovered(steerable, sae, eval_recs, mean_act, device)
        met.update(ce_met)
        sae_models[key] = sae
        sae_benchmarks[key] = met
        print(
            f"   [{lbl:<28}] L0: {met['l0']:5.1f}/3072 ({met['sparsity_pct']:5.2f}%疎) | "
            f"R²: {met['explained_var_r2']:5.2f}% | 生存率: {met['alive_features_pct']:5.1f}% | "
            f"CE復元率: {met['ce_loss_recovered_pct']:5.1f}% ({met['train_sec']}s)",
            flush=True,
        )

    # 3. 単一意味性（Monosemanticity）解析：Raw 384 ニューロン vs Top-K SAE (k=32) 3,072 特徴
    print("\n" + "=" * 94)
    print("🔍 [Phase 2.5] 多義ニューロン (Raw 384) vs 単一意味 SAE 特徴 (Top-K k=32 / 3,072特徴)")
    print("=" * 94, flush=True)
    best_sae = sae_models["topk_32"]
    best_sae.eval()

    @torch.no_grad()
    def encode_all(acts_tensor: torch.Tensor) -> np.ndarray:
        out_l = []
        ag = acts_tensor.to(device)
        for s in range(0, ag.size(0), 2048):
            z, _ = best_sae.encode(ag[s : s + 2048])
            out_l.append(z.cpu().numpy())
        return np.vstack(out_l)

    z_eval_np = encode_all(eval_acts)
    z_train_np = encode_all(train_acts)
    raw_eval_np = eval_acts.numpy()

    concept_masks = build_concept_masks(eval_meta)
    concept_labels = {
        "refusal": "誠実拒否・オフライン",
        "ai_tech": "AI・LLM技術",
        "polite": "敬語・丁寧語",
        "literary": "明治文語・小説表現",
        "quote": "会話引用「…」",
        "katakana": "カタカナ外来語",
    }

    monosemantic = {}
    for ckey, cmask in concept_masks.items():
        raw_best = top_single_features_f1(raw_eval_np, cmask, allow_negative=True, top_n=1)[0]
        sae_best = top_single_features_f1(z_eval_np, cmask, allow_negative=False, top_n=1)[0]
        fid = sae_best["feat_id"]
        top_idx = np.argsort(-z_eval_np[:, fid])[:5]
        top_ctxs = [
            {"act": round(float(z_eval_np[i, fid]), 2), "context": eval_meta["contexts"][int(i)]}
            for i in top_idx
        ]
        monosemantic[ckey] = {
            "label": concept_labels[ckey],
            "n_pos_tokens": int(cmask.sum()),
            "raw_neuron": raw_best,
            "sae_feature": {**sae_best, "top_contexts": top_ctxs},
            "f1_gain_pt": round(sae_best["f1"] - raw_best["f1"], 2),
        }
        print(
            f"   📌 {concept_labels[ckey]:<14} (陽性 {int(cmask.sum()):4d}tk) | "
            f"Rawニューロン F1: {raw_best['f1']:5.1f}% → SAE Feature #{fid:4d} F1: {sae_best['f1']:5.1f}% ({sae_best['f1']-raw_best['f1']:+5.1f}pt)",
            flush=True,
        )
        print(f"      └ Top発火文脈: {top_ctxs[0]['context'][:72]}", flush=True)

    # 4. 因果的特徴ステアリング（Golden Gate Mini-Llama3）
    steering_res = run_causal_steering(steerable, best_sae, bpe, z_train_np, train_meta, monosemantic, layer_norm, device)

    # ステアリングに選ばれた特徴の未知評価トップ発火文脈も保存（Neuronpedia 風）
    for skey in ("refusal", "ai_tech", "literary", "polite"):
        sfid = steering_res[skey]["feat_id"]
        tidx = np.argsort(-z_eval_np[:, sfid])[:5]
        steering_res[skey]["top_contexts"] = [
            {"act": round(float(z_eval_np[i, sfid]), 2), "context": eval_meta["contexts"][int(i)]}
            for i in tidx
        ]

    # 5. SAE チェックポイント（FP16 約4.7MB）＆ JSON 結果保存
    torch.save(
        {
            "target_layer": target_layer,
            "d_in": 384,
            "d_sae": 3072,
            "k": 32,
            "layer_mean_norm": round(layer_norm, 3),
            "discovered_features": {k: v["sae_feature"]["feat_id"] for k, v in monosemantic.items()},
            "steering_features": {k: steering_res[k]["feat_id"] for k in ("refusal", "ai_tech", "literary", "polite")},
            "sae_state": {k: v.half().cpu() for k, v in best_sae.state_dict().items()},
        },
        base_dir / "sae_llama3_15m_layer4.pt",
    )

    avg_raw_f1 = round(sum(v["raw_neuron"]["f1"] for v in monosemantic.values()) / len(monosemantic), 2)
    avg_sae_f1 = round(sum(v["sae_feature"]["f1"] for v in monosemantic.values()) / len(monosemantic), 2)

    out_data = {
        "device": gpu_name,
        "target_model": "mini_llama3_ja_15m_distilled_7b.pt",
        "target_layer": target_layer,
        "layer_mean_norm": round(layer_norm, 2),
        "d_model": 384,
        "d_sae": 3072,
        "train_tokens": int(train_acts.size(0)),
        "eval_tokens": int(eval_acts.size(0)),
        "sae_benchmarks": sae_benchmarks,
        "monosemanticity": monosemantic,
        "monosemanticity_summary": {
            "avg_raw_f1": avg_raw_f1,
            "avg_sae_f1": avg_sae_f1,
            "avg_gain_pt": round(avg_sae_f1 - avg_raw_f1, 2),
        },
        "causal_steering": steering_res,
    }
    (base_dir / "sae_steering_results.json").write_text(json.dumps(out_data, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 94)
    print("🏆 実験M（Anthropic式 SAE ＆ 脳内特徴ステアリング）完了サマリー")
    print(f"   🔬 Top-K SAE (k=32, 99.0%疎): 説明分散 R²={sae_benchmarks['topk_32']['explained_var_r2']}% | 生存率 {sae_benchmarks['topk_32']['alive_features_pct']}% | CE復元率 {sae_benchmarks['topk_32']['ce_loss_recovered_pct']}%")
    print(f"   🔍 6概念平均 単一特徴F1: Rawニューロン {avg_raw_f1}% → SAE特徴 {avg_sae_f1}% ({avg_sae_f1-avg_raw_f1:+.2f}pt)")
    print("💾 保存先: sae_steering_results.json + sae_llama3_15m_layer4.pt")
    print("=" * 94, flush=True)


if __name__ == "__main__":
    main()

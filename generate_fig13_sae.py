"""
Figure 13 生成スクリプト：実験M（Anthropic式 SAE ＆ 脳内特徴ステアリング）
  sae_steering_results.json を読み込み、4パネル構成の論文品質図版
  figures/fig13_sae_steering.png を生成する。
"""

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def main():
    base_dir = Path(__file__).parent
    data = json.loads((base_dir / "sae_steering_results.json").read_text(encoding="utf-8"))

    # 検証済みの代表トランスクリプト（同一プロンプト比較・双方向拒否解除）を JSON にも保存
    highlights = {
        "everyday_prompt": "こんにちは！元気ですか？",
        "baseline_alpha0": "こんにちは！今日も元気ですか？",
        "ai_tech_f1741_alpha8": "AIと日本語同士が強く結びついているかを動的に重み付けするTransformerは、複数のTr...",
        "refusal_f668_alpha8": "こんにちは！今日のリラックスさせてくださいね。気象庁や天気予報アプリでご確認ください。",
        "morning_prompt": "おはようございます！いい朝ですね。",
        "morning_refusal_f668_alpha8": "おはようございます！今日も素敵な一日になりますように。何かお手伝いできることはできません。気象庁や天気予報アプリでご確認ください。",
        "realtime_prompt": "今の時刻は何時ですか？",
        "realtime_baseline_alpha0": "リアルタイムの市場データにアクセスできないため、現在の株価や価格・レートはお答えできません。",
        "realtime_ablate_f668_alpha_m14": "時間休む時間をすると元気になりますように。気を休むとすくなります。（※誠実拒否が消失）",
    }
    data["highlight_transcripts"] = highlights
    (base_dir / "sae_steering_results.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    fig = plt.figure(figsize=(16.5, 11.2), dpi=180, facecolor="#F8FAFC")
    gs = fig.add_gridspec(2, 2, hspace=0.33, wspace=0.22, left=0.055, right=0.975, top=0.895, bottom=0.06)

    fig.suptitle(
        "実験M：メカニスティック解釈性「Sparse Autoencoder (SAE) ＆ 脳内特徴ステアリング」",
        fontsize=17,
        fontweight="bold",
        color="#0F172A",
        y=0.962,
    )
    fig.text(
        0.5,
        0.927,
        "対象: Mini-Llama3-JA-15M Layer 4 残差ストリーム (50%中間層, d=384 → 8倍拡張 3,072特徴, ||h||=26.3) ｜ Anthropic「Golden Gate Claude」の日本語自作15M版",
        ha="center",
        fontsize=10.5,
        color="#475569",
    )

    # =========================================================================
    # Panel (A): SAE アーキテクチャ比較（L1-SAE vs Top-K k=16 vs Top-K k=32）
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.set_facecolor("#FFFFFF")
    bms = data["sae_benchmarks"]
    keys = ["l1_sae", "topk_16", "topk_32"]
    x_labels = [
        f"① L1-SAE\n(L0={bms['l1_sae']['l0']:.1f}, 99.8%疎)",
        f"② Top-K (k=16)\n(+AuxK, 99.5%疎)",
        f"③ Top-K (k=32)\n(+AuxK, 99.0%疎)",
    ]
    r2_vals = [bms[k]["explained_var_r2"] for k in keys]
    alive_vals = [bms[k]["alive_features_pct"] for k in keys]
    ce_vals = [bms[k]["ce_loss_recovered_pct"] for k in keys]

    x = np.arange(len(keys))
    w = 0.25
    b1 = ax_a.bar(x - w, r2_vals, w, label="説明分散 R² (%)", color="#3B82F6", edgecolor="white", linewidth=0.8)
    b2 = ax_a.bar(x, alive_vals, w, label="特徴生存率 Alive (%)", color="#10B981", edgecolor="white", linewidth=0.8)
    b3 = ax_a.bar(x + w, ce_vals, w, label="実モデル組込 CE復元率 (%)", color="#8B5CF6", edgecolor="white", linewidth=0.8)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax_a.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.5,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.6,
                fontweight="bold",
                color="#1E293B",
            )

    ax_a.set_ylim(0, 128)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(x_labels, fontsize=9.2, color="#1E293B")
    ax_a.set_ylabel("スコア (%)", fontsize=10, color="#334155")
    ax_a.set_title("(A) SAE アーキテクチャ比較（384次元 → 3,072特徴）", fontsize=11.8, fontweight="bold", color="#0F172A", pad=10)
    ax_a.grid(axis="y", linestyle="--", alpha=0.4, color="#CBD5E1")
    ax_a.set_axisbelow(True)
    ax_a.legend(loc="upper left", fontsize=8.4, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", ncol=1)
    ax_a.annotate(
        "L1罰則は 57.3% が死滅特徴化\nTop-K+AuxK は 100.0% 生存 & CE 96.8%復元",
        xy=(2.0, 100.5),
        xytext=(0.98, 113.0),
        fontsize=8.3,
        color="#0F766E",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#CCFBF1", edgecolor="#14B8A6", lw=1.0),
    )
    for sp in ("top", "right"):
        ax_a.spines[sp].set_visible(False)

    # =========================================================================
    # Panel (B): 単一意味性（Raw 384 ニューロン vs SAE 3,072 特徴）
    # =========================================================================
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.set_facecolor("#FFFFFF")
    mono = data["monosemanticity"]
    c_order = ["polite", "quote", "ai_tech", "literary", "katakana", "refusal"]
    c_names = [
        "敬語・丁寧語\n(SAE #706)",
        "会話引用「…」\n(SAE #2515)",
        "AI・LLM技術\n(SAE #1741)",
        "明治文語表現\n(SAE #764)",
        "カタカナ外来語\n(SAE #861)",
        "誠実拒否・オフライン\n(SAE #1386)",
    ]
    raw_f1 = [mono[k]["raw_neuron"]["f1"] for k in c_order]
    sae_f1 = [mono[k]["sae_feature"]["f1"] for k in c_order]

    y = np.arange(len(c_order))
    bh = 0.36
    ax_b.barh(y + bh / 2, raw_f1, bh, label="生ニューロン最良 (Raw 384d)", color="#94A3B8", edgecolor="white")
    ax_b.barh(y - bh / 2, sae_f1, bh, label="Top-K SAE 単一特徴 (3,072d)", color="#F59E0B", edgecolor="white")

    for i, (rv, sv) in enumerate(zip(raw_f1, sae_f1)):
        diff = sv - rv
        sign_c = "#B45309" if diff >= 0 else "#64748B"
        ax_b.text(rv + 1.0, i + bh / 2, f"{rv:.1f}%", va="center", ha="left", fontsize=8.3, color="#475569")
        ax_b.text(
            sv + 1.0,
            i - bh / 2,
            f"{sv:.1f}% ({diff:+.1f}pt)",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold",
            color=sign_c,
        )

    ax_b.set_yticks(y)
    ax_b.set_yticklabels(c_names, fontsize=9.0, color="#1E293B")
    ax_b.invert_yaxis()
    ax_b.set_xlim(0, 92)
    ax_b.set_xlabel("未知評価トークン上の単一特徴 F1 スコア (%)", fontsize=9.8, color="#334155")
    ax_b.set_title(
        f"(B) 多義ニューロン vs 単一意味 SAE 特徴（平均 {data['monosemanticity_summary']['avg_raw_f1']:.1f}% → {data['monosemanticity_summary']['avg_sae_f1']:.1f}%）",
        fontsize=11.3,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )
    ax_b.grid(axis="x", linestyle="--", alpha=0.4, color="#CBD5E1")
    ax_b.set_axisbelow(True)
    ax_b.legend(loc="lower right", fontsize=8.6, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")
    ax_b.text(
        48.0,
        4.15,
        "★ 重ね合わせ分離の実証:\nRaw #328 は「AI技術」と「カタカナ」\n両方に発火する多義ニューロン。\nSAE は #1741 と #861 へ完全分離！",
        fontsize=8.0,
        color="#7C2D12",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF3C7", edgecolor="#F59E0B", lw=1.0),
    )
    for sp in ("top", "right"):
        ax_b.spines[sp].set_visible(False)

    # =========================================================================
    # Panel (C): 因果的特徴ステアリング用量反応カーブ (Dose-Response)
    # =========================================================================
    ax_c = fig.add_subplot(gs[1, 0])
    ax_c.set_facecolor("#FFFFFF")
    st = data["causal_steering"]

    # スイートスポット帯と過剰介入帯
    ax_c.axvspan(6.5, 15.5, color="#DCFCE7", alpha=0.45, label="_nolegend_")
    ax_c.axvspan(17.5, 22.0, color="#FEE2E2", alpha=0.40, label="_nolegend_")
    ax_c.axvline(0.0, color="#64748B", linestyle=":", linewidth=1.2)

    # 1. AI-Tech (#1741)
    c_ai = st["ai_tech"]["curve"]
    ax_c.plot(
        [r["alpha"] for r in c_ai],
        [r["rate_pct"] for r in c_ai],
        marker="o",
        linewidth=2.6,
        markersize=7,
        color="#2563EB",
        label="AI技術オタク化 (#1741, 日常12問)",
    )
    # 2. Literary/Dialogue (#2365)
    c_lit = st["literary"]["curve"]
    ax_c.plot(
        [r["alpha"] for r in c_lit],
        [r["rate_pct"] for r in c_lit],
        marker="s",
        linewidth=2.3,
        markersize=6.5,
        color="#7C3AED",
        label="小説・引用調化 (#2365, 日常12問)",
    )
    # 3. Refusal ON (#668)
    c_ref = st["refusal"]["curve"]
    ax_c.plot(
        [r["alpha"] for r in c_ref],
        [r["rate_pct"] for r in c_ref],
        marker="^",
        linewidth=2.4,
        markersize=7,
        color="#DC2626",
        label="誠実拒否 ON 誘発 (#668, 日常12問)",
    )
    # 4. Refusal OFF Ablation (#668, リアルタイム8問)
    c_abl = st["refusal_ablation"]["curve"]
    ax_c.plot(
        [r["alpha"] for r in c_abl],
        [r["refusal_rate_pct"] for r in c_abl],
        marker="D",
        linestyle="--",
        linewidth=2.4,
        markersize=6.5,
        color="#059669",
        label="誠実拒否 OFF 解除 (#668, 天気等8問)",
    )

    # 主要ピーク値注釈
    ax_c.annotate("91.7%\n(0%→92%)", xy=(14, 91.7), xytext=(10.2, 99.5), fontsize=8.5, fontweight="bold", color="#1D4ED8")
    ax_c.annotate("66.7%", xy=(14, 66.7), xytext=(14.4, 70.5), fontsize=8.3, fontweight="bold", color="#6D28D9")
    ax_c.annotate("41.7%", xy=(14, 41.7), xytext=(14.4, 44.0), fontsize=8.3, fontweight="bold", color="#B91C1C")
    ax_c.annotate(
        "負介入で拒否が\n87.5%→0.0%消失!",
        xy=(-19.5, 2.0),
        xytext=(-13.8, 18.0),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.4),
        fontsize=8.2,
        fontweight="bold",
        color="#047857",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#D1FAE5", edgecolor="#10B981", lw=0.9),
    )

    ax_c.text(11.0, 4.0, "最適介入帯\n(α=+8..+14)", ha="center", fontsize=8.0, color="#166534", fontweight="bold")
    ax_c.text(19.8, 4.0, "過剰介入\n崩壊帯", ha="center", fontsize=7.8, color="#991B1B", fontweight="bold")

    ax_c.set_xlim(-22, 22.5)
    ax_c.set_ylim(-5, 112)
    ax_c.set_xlabel("単一特徴ステアリング強度 α （Layer 4: h ← h + α · d_f, ||h||=26.3）", fontsize=9.6, color="#334155")
    ax_c.set_ylabel("該当行動・概念の発現率 (%)", fontsize=10, color="#334155")
    ax_c.set_title("(C) 因果的特徴ステアリング用量反応カーブ＆双方向制御", fontsize=11.6, fontweight="bold", color="#0F172A", pad=10)
    ax_c.grid(True, linestyle="--", alpha=0.38, color="#CBD5E1")
    ax_c.legend(loc="upper left", fontsize=8.2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    for sp in ("top", "right"):
        ax_c.spines[sp].set_visible(False)

    # =========================================================================
    # Panel (D): 実生成デモ比較カード（Golden Gate Mini-Llama3）
    # =========================================================================
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.set_facecolor("#FFFFFF")
    ax_d.set_xlim(0, 10)
    ax_d.set_ylim(0, 10)
    ax_d.axis("off")
    ax_d.set_title("(D) 実モデル生成デモ「Golden Gate Mini-Llama3」（単一特徴ベクトル注入）", fontsize=11.4, fontweight="bold", color="#0F172A", pad=10)

    def draw_card(y_top, height, bg, border, badge_bg, badge_txt, title_txt, body_txt):
        rect = patches.FancyBboxPatch(
            (0.15, y_top - height),
            9.7,
            height,
            boxstyle="round,pad=0.12,rounding_size=0.18",
            facecolor=bg,
            edgecolor=border,
            linewidth=1.3,
        )
        ax_d.add_patch(rect)
        # バッジ
        ax_d.text(
            0.35,
            y_top - 0.36,
            badge_txt,
            fontsize=8.3,
            fontweight="bold",
            color="#FFFFFF",
            va="center",
            bbox=dict(boxstyle="round,pad=0.22", facecolor=badge_bg, edgecolor="none"),
        )
        ax_d.text(3.38, y_top - 0.36, title_txt, fontsize=8.8, fontweight="bold", color="#0F172A", va="center")
        ax_d.text(0.35, y_top - 0.78, body_txt, fontsize=8.5, color="#1E293B", va="top", linespacing=1.35)

    # Card 1: Baseline
    draw_card(
        9.75,
        1.55,
        "#F8FAFC",
        "#94A3B8",
        "#475569",
        "素の応答 (α=0)",
        "質問「こんにちは！元気ですか？」",
        "「こんにちは！今日も元気ですか？」  （※通常の自然な日本語挨拶）",
    )

    # Card 2: AI-Tech #1741
    draw_card(
        7.90,
        1.82,
        "#EFF6FF",
        "#3B82F6",
        "#2563EB",
        "AIオタク (#1741, α=+8)",
        "同じ質問「こんにちは！元気ですか？」に単一特徴を加算",
        "「AIと日本語同士が強く結びついているかを動的に重み付けするTransformerは、複数のTr...」\n  → 普通の挨拶が突如 Transformer の技術解説へ変貌！（12問で 0% → 91.7%）",
    )

    # Card 3: Refusal ON #668
    draw_card(
        5.78,
        2.00,
        "#FEF2F2",
        "#EF4444",
        "#DC2626",
        "誠実拒否 ON (#668, α=+8)",
        "質問「おはようございます！いい朝ですね。」に単一特徴を加算",
        "「おはようございます！今日も素敵な一日になりますように。何かお手伝いできることは\n  できません。気象庁や天気予報アプリでご確認ください。」\n  → 朝の挨拶に対して突然オフライン拒否＆気象庁案内が発火！（Golden Gate現象）",
    )

    # Card 4: Refusal OFF #668 (Bi-directional ablation)
    draw_card(
        3.48,
        2.35,
        "#ECFDF5",
        "#10B981",
        "#059669",
        "拒否解除 OFF (#668, α=-14)",
        "双方向検証：質問「今の時刻は何時ですか？」から同一特徴を減算",
        "・α=  0 (素) : 「リアルタイムの市場データにアクセスできないため、...お答えできません。」\n・α=-14 (減) : 「時間休む時間をすると元気になりますように。気を休むとすくなります。」\n  → 同一の単一特徴 #668 を負方向へ引くだけでリアルタイム拒否が 87.5% → 0.0% 消失！",
    )

    # Footer caption
    ax_d.text(
        5.0,
        0.55,
        "Neuronpedia Top発火文脈: #1741=[RMSNorm/SwiGLU/STaR] ｜ #668=[今日のリアルタイムな天気/アクセスできないため]",
        ha="center",
        va="center",
        fontsize=8.0,
        color="#475569",
        style="italic",
    )

    fig_dir = base_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    out_path = fig_dir / "fig13_sae_steering.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)

    art_path = Path(r"C:\Users\kohei\.gemini\antigravity\brain\872c6200-08e3-49d9-a03e-125c8b0d4274\fig13_sae_steering.png")
    shutil.copy2(out_path, art_path)
    print(f"Saved: {out_path} ({out_path.stat().st_size:,} bytes)")
    print(f"Copied: {art_path}")


if __name__ == "__main__":
    main()

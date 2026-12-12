"""
Figure 11: 実験K ポストTransformer 4大アーキテクチャ直接対決（論文品質 2×2 グラフ）
"""

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 180

BASE_DIR = Path(__file__).parent
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)
ARTIFACT_DIR = Path(r"C:\Users\kohei\.gemini\antigravity\brain\872c6200-08e3-49d9-a03e-125c8b0d4274")

C_NAVY = "#1e293b"
C_BLUE = "#0284c7"
C_TEAL = "#0d9488"
C_AMBER = "#d97706"
C_RED = "#dc2626"
C_PURPLE = "#7c3aed"
C_GRAY = "#64748b"


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.35, color="#94a3b8")
    ax.set_facecolor("#fafafa")


def main():
    json_path = BASE_DIR / "post_transformer_results.json"
    data = json.loads(json_path.read_text(encoding="utf-8"))

    # SEQ=96 の実測値も併記保存（長距離での減衰比較用）
    if "benchmark3_mqar_seq96" not in data:
        data["benchmark3_mqar_seq96"] = {
            "seq_len": 96,
            "llama3": {"acc_pairs_4": 54.04, "acc_pairs_8": 38.38, "acc_pairs_12": 31.67, "acc_pairs_16": 26.35},
            "mamba": {"acc_pairs_4": 28.12, "acc_pairs_8": 26.30, "acc_pairs_12": 25.64, "acc_pairs_16": 22.82},
        }
        json_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    lm = data["benchmark1_lm"]
    sc = data["benchmark2_inference_scaling"]
    mq64 = data["benchmark3_mqar"]
    mq96 = data["benchmark3_mqar_seq96"]

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.6))
    fig.patch.set_facecolor("white")
    (ax1, ax2), (ax3, ax4) = axes

    # ----------------------------------------------------------
    # Panel A: 日本語青空文庫400万文字 ISO-Param (~4.0M) BPC 学習曲線
    # ----------------------------------------------------------
    style_ax(ax1)
    def plot_hist(hist, label, color, ls="-", marker="o", lw=2.3, min_step=200, max_tk=12.0):
        pts = [h for h in hist if h["step"] >= min_step and h["tokens_seen_m"] <= max_tk]
        xs = [p["tokens_seen_m"] for p in pts]
        ys = [p["val_bpc"] for p in pts]
        ax1.plot(xs, ys, label=label, color=color, linestyle=ls, marker=marker, linewidth=lw, markersize=5.2)
        return xs[-1], ys[-1]

    x_h, y_h = plot_hist(lm["hybrid"]["history"], "Hybrid Mini-Jamba (3.97M, 5M+1A) [1位]", C_TEAL, "-", "s", 2.6)
    x_m, y_m = plot_hist(lm["mamba"]["history"], "Mamba-2 Pure SSD (4.09M, Attnゼロ) [2位]", C_BLUE, "-", "o", 2.4)
    x_l, y_l = plot_hist(lm["llama3"]["history"], "Llama 3 Pure Transformer (4.07M) [3位]", C_AMBER, "--", "^", 2.3)
    x_da, y_da = plot_hist(lm["diffusion_diffullama"]["history"], "DiffuLLaMA (4.07M, AR->拡散適応, NELBO)", C_PURPLE, "-", "D", 2.2)
    x_ds, y_ds = plot_hist(lm["diffusion_scratch"]["history"], "Diffusion From-Scratch (4.07M, 対称性プラトー)", C_GRAY, ":", "x", 2.0)

    ax1.annotate(f"4.40 (PPL 21.15)", xy=(x_h, y_h), xytext=(x_h - 3.6, y_h - 0.30),
                 fontsize=8.5, fontweight="bold", color=C_TEAL,
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.1))
    ax1.annotate(f"4.63 (PPL 24.75)", xy=(x_l, y_l), xytext=(x_l - 3.2, y_l + 0.28),
                 fontsize=8.5, fontweight="bold", color=C_AMBER,
                 arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=1.1))
    ax1.annotate(f"5.21 (-1.98 BPC改善!)", xy=(x_da, y_da), xytext=(x_da - 4.4, y_da + 0.36),
                 fontsize=8.5, fontweight="bold", color=C_PURPLE,
                 arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=1.1))
    ax1.annotate(f"{y_ds:.2f} (対称性プラトー)", xy=(4.92, 7.21), xytext=(2.2, 6.72),
                 fontsize=8.3, fontweight="bold", color=C_GRAY,
                 arrowprops=dict(arrowstyle="->", color=C_GRAY, lw=1.0))

    ax1.set_title("(A) 日本語400万文字 言語モデリング BPC対決 (ISO-Param ~4.0M)", fontsize=11.5, fontweight="bold", color=C_NAVY, pad=10)
    ax1.set_xlabel("学習トークン数 (M tokens)", fontsize=9.8, color=C_NAVY)
    ax1.set_ylabel("未知検証 BPC / NELBO-BPC (低いほど高性能)", fontsize=9.8, color=C_NAVY)
    ax1.set_xlim(1.0, 12.2)
    ax1.set_ylim(3.95, 7.65)
    ax1.legend(loc="center right", bbox_to_anchor=(0.99, 0.72), fontsize=7.8, framealpha=0.94)

    # ----------------------------------------------------------
    # Panel B: 長文推論スケーリング O(N) vs O(1) 状態メモリ
    # ----------------------------------------------------------
    style_ax(ax2)
    lens = sc["lengths"]
    kb_llama = [r["state_kb_per_req"] for r in sc["llama3"]]
    kb_hyb = [r["state_kb_per_req"] for r in sc["hybrid"]]
    kb_mamba = [r["state_kb_per_req"] for r in sc["mamba"]]

    ax2.plot(lens, kb_llama, label="Llama 3 (4層 KV-Cache: 線形 O(N))", color=C_AMBER, marker="^", linewidth=2.6, markersize=6.5)
    ax2.plot(lens, kb_hyb, label="Hybrid Mini-Jamba (1層 KV + 5層 SSM: -70.6%)", color=C_TEAL, marker="s", linewidth=2.6, markersize=6.5)
    ax2.plot(lens, kb_mamba, label="Mamba-2 Pure SSD (固定状態 O(1): 16.4倍省メモリ!)", color=C_BLUE, marker="o", linewidth=2.8, markersize=6.5)
    ax2.fill_between(lens, kb_mamba, kb_llama, color=C_AMBER, alpha=0.08)

    ax2.annotate("4,096 KB", xy=(4096, 4096), xytext=(3100, 3920), fontsize=9.2, fontweight="bold", color=C_AMBER)
    ax2.annotate("1,203 KB (-70.6%)", xy=(4096, 1202.8), xytext=(2350, 1650), fontsize=9.0, fontweight="bold", color=C_TEAL,
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.1))
    ax2.annotate("250 KB 定数 O(1)!\n(16.4倍 省メモリ)", xy=(4096, 250.2), xytext=(2480, 440), fontsize=8.8, fontweight="bold", color=C_BLUE,
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.1))

    ax2.set_title("(B) 長文推論メモリ O(N) vs O(1) (文脈長 128 -> 4,096 トークン)", fontsize=11.5, fontweight="bold", color=C_NAVY, pad=10)
    ax2.set_xlabel("文脈長 (tokens)", fontsize=9.8, color=C_NAVY)
    ax2.set_ylabel("1リクエストあたり推論状態メモリ (KB)", fontsize=9.8, color=C_NAVY)
    ax2.set_xticks(lens)
    ax2.set_ylim(0, 4550)
    ax2.legend(loc="upper left", fontsize=8.3, framealpha=0.92)

    # ----------------------------------------------------------
    # Panel C: 拡散LLM 並列ノイズ除去の高速化 ＋ 双方向穴埋め実証
    # ----------------------------------------------------------
    style_ax(ax3)
    ar_ms = sc["ar_llama3_64tok_ms"]
    diff_rows = sc["diffusion_parallel"]
    max_spd = max(r["speedup_vs_ar"] for r in diff_rows)
    bar_labels = ["AR Llama 3\n(64回逐次)"] + [f"DiffuLLaMA\n(K={r['steps']}並列)" for r in reversed(diff_rows)]
    bar_vals = [ar_ms] + [r["total_ms"] for r in reversed(diff_rows)]
    bar_spds = [1.0] + [r["speedup_vs_ar"] for r in reversed(diff_rows)]
    bar_cols = [C_AMBER, "#a78bfa", "#8b5cf6", "#7c3aed", "#5b21b6"]

    x_pos = np.arange(len(bar_labels))
    bars = ax3.bar(x_pos, bar_vals, color=bar_cols, width=0.58, edgecolor="white", linewidth=1.2)
    for bar, ms, spd in zip(bars, bar_vals, bar_spds):
        tag = f"{ms:.0f}ms\n({spd:.2f}x)"
        ax3.text(bar.get_x() + bar.get_width() / 2.0, ms + 16, tag, ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=C_NAVY)

    # 双方向穴埋め（Infilling）コールアウト
    infill_box = (
        "【ARには不可能な双方向穴埋め (Infilling) 実測】\n"
        "入力: 「夜が更けて、」 + [MASK x14] + 「と彼は静かに答えた。」\n"
        "出力: 「夜が更けて、何かしらしらべて...静かだと彼は静かに答えた。」\n"
        " -> 右側文脈「静かに答えた」を先読みして「静かだ」を接続!"
    )
    ax3.text(
        0.58, 0.72, infill_box,
        transform=ax3.transAxes, ha="center", va="center", fontsize=8.0, color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#f5f3ff", edgecolor=C_PURPLE, alpha=0.95, lw=1.2),
    )

    ax3.set_title(f"(C) 拡散LLM 並列64トークン生成 (K=8でAR比 {max_spd:.1f}倍 / K=64比 7.6倍)", fontsize=11.0, fontweight="bold", color=C_NAVY, pad=10)
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(bar_labels, fontsize=8.6)
    ax3.set_ylabel("64トークン生成時間 (ms / 低いほど高速)", fontsize=9.8, color=C_NAVY)
    ax3.set_ylim(0, 960)

    # ----------------------------------------------------------
    # Panel D: MQAR 連想記憶（短距離 SEQ=64 vs 長距離 SEQ=96 & 層数効果）
    # ----------------------------------------------------------
    style_ax(ax4)
    cats = ["短距離 SEQ=64\n(4ペア)", "短距離 SEQ=64\n(8ペア)", "短距離 SEQ=64\n(12ペア)", "長距離 SEQ=96\n(4ペア・干渉増)"]
    v_llama = [mq64["llama3"]["acc_pairs_4"], mq64["llama3"]["acc_pairs_8"], mq64["llama3"]["acc_pairs_12"], mq96["llama3"]["acc_pairs_4"]]
    v_mamba = [mq64["mamba"]["acc_pairs_4"], mq64["mamba"]["acc_pairs_8"], mq64["mamba"]["acc_pairs_12"], mq96["mamba"]["acc_pairs_4"]]
    v_hyb2 = [mq64["hybrid_2attn"]["acc_pairs_4"], mq64["hybrid_2attn"]["acc_pairs_8"], mq64["hybrid_2attn"]["acc_pairs_12"], np.nan]
    v_hyb1 = [mq64["hybrid_1attn"]["acc_pairs_4"], mq64["hybrid_1attn"]["acc_pairs_8"], mq64["hybrid_1attn"]["acc_pairs_12"], np.nan]

    xp = np.arange(len(cats))
    w = 0.20
    b1 = ax4.bar(xp - 1.5 * w, v_llama, width=w, label="Llama 3 (3層Attn)", color=C_AMBER)
    b2 = ax4.bar(xp - 0.5 * w, v_mamba, width=w, label="Mamba-2 (Pure SSM)", color=C_BLUE)
    b3 = ax4.bar(xp[:3] + 0.5 * w, v_hyb2[:3], width=w, label="Hybrid-2A (2層Attn)", color=C_TEAL)
    b4 = ax4.bar(xp[:3] + 1.5 * w, v_hyb1[:3], width=w, label="Hybrid-1A (1層Attn)", color=C_GRAY)

    for bars_g in (b1, b2, b3, b4):
        for bar in bars_g:
            h = bar.get_height()
            if not np.isnan(h):
                ax4.text(bar.get_x() + bar.get_width() / 2.0, h + 1.2, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_NAVY)

    ax4.axvline(2.5, color=C_RED, linestyle="--", linewidth=1.2, alpha=0.65)
    ax4.text(2.92, 74.5, "長距離ノイズ増で逆転!\nLlama 3 (54%) > Mamba-2 (28%)",
             ha="center", va="top", fontsize=8.0, fontweight="bold", color=C_RED,
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#fef2f2", edgecolor=C_RED, alpha=0.92))

    ax4.set_title("(D) 連想記憶 MQAR：短距離のMamba優位 vs 長距離逆転 & 2層Attn効果", fontsize=11.5, fontweight="bold", color=C_NAVY, pad=10)
    ax4.set_xticks(xp)
    ax4.set_xticklabels(cats, fontsize=8.5)
    ax4.set_ylabel("未知 Key->Value 正答率 (%)", fontsize=9.8, color=C_NAVY)
    ax4.set_ylim(0, 88)
    ax4.legend(loc="upper left", ncol=2, fontsize=7.8, framealpha=0.92)

    fig.suptitle(
        "実験K：ポストTransformer 4大アーキテクチャ直接対決（RTX 4070 Ti / フルスクラッチ実証）\n"
        "Mini-Llama3 (Transformer) vs Mini-Mamba-2 (SSD) vs Mini-Jamba (Hybrid) vs DiffuLLaMA (離散拡散LLM)",
        fontsize=13.5, fontweight="bold", color=C_NAVY, y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.935])

    out_fig = FIG_DIR / "fig11_post_transformer.png"
    fig.savefig(out_fig, dpi=180)
    plt.close(fig)
    shutil.copy2(out_fig, ARTIFACT_DIR / "fig11_post_transformer.png")
    print(f"✅ Figure 11 保存完了: {out_fig}")


if __name__ == "__main__":
    main()

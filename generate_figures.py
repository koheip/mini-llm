import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# 日本語フォント設定（Windows環境向け）
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 180

BASE_DIR = Path(__file__).parent
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)
ARTIFACT_DIR = None

# カラーパレット（視認性の高い研究論文向け配色）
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


# ==========================================
# Figure 1: テーマA ホワイトボックス知識蒸留
# ==========================================
def make_fig1():
    data = json.loads((BASE_DIR / "distill_results.json").read_text(encoding="utf-8"))
    hist = data["history"]
    summ = data["summary"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    fig.patch.set_facecolor("white")

    # 左パネル: 検証損失（ValLoss）の学習曲線（Step 300〜1800を拡大表示）
    curves = [
        ("student_baseline", "Student Baseline (CEのみ / 266K)", C_GRAY, "--", "o"),
        ("student_kd_fwd_t1", "Student KD-Fwd T=1.0 (提案最良 / 266K)", C_BLUE, "-", "s"),
        ("student_kd_fwd_t2", "Student KD-Fwd T=2.0 (高温 / 266K)", C_AMBER, "-.", "^"),
        ("student_kd_rev_t1", "Student KD-Rev (MiniLLM / 266K)", C_PURPLE, ":", "D"),
    ]
    for key, label, color, ls, marker in curves:
        pts = [h for h in hist[key] if h["step"] >= 300]
        xs = [p["step"] for p in pts]
        ys = [p["val_loss"] for p in pts]
        ax1.plot(xs, ys, label=label, color=color, linestyle=ls, marker=marker, linewidth=2.2, markersize=5.5)

    t_best = summ["teacher"]["val_loss"]
    ax1.axhline(t_best, color=C_TEAL, linestyle="--", linewidth=1.8, label=f"Teacher 最良値 (5.4M / ValLoss={t_best:.4f})")

    # 2倍高速化の注釈
    ax1.annotate(
        "半分の900歩で通常学習1800歩に到達\n(学習効率 2.0倍)",
        xy=(900, 3.078),
        xytext=(1020, 3.42),
        fontsize=8.8,
        fontweight="bold",
        color=C_BLUE,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.4),
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#e0f2fe", edgecolor=C_BLUE, alpha=0.9),
    )

    style_ax(ax1)
    ax1.set_title("(a) 未知検証データ上の損失推移（ValLoss・低いほど優秀）", fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_xlabel("学習ステップ (Steps)", fontsize=10)
    ax1.set_ylabel("Validation Cross-Entropy Loss", fontsize=10)
    ax1.set_ylim(2.92, 3.96)
    ax1.legend(fontsize=8.2, loc="upper right", framealpha=0.92)

    # 右パネル: 最終 Perplexity と Top-1 正答率の比較棒グラフ
    labels = ["Teacher\n(5.40M)", "Baseline\n(266K)", "KD-Fwd\nT=1.0", "KD-Fwd\nT=2.0", "KD-Rev\n(MiniLLM)"]
    keys = ["teacher", "student_baseline", "student_kd_fwd_t1", "student_kd_fwd_t2", "student_kd_rev_t1"]
    ppls = [summ[k]["val_ppl"] for k in keys]
    top1s = [summ[k]["top1_acc"] for k in keys]
    colors = [C_TEAL, C_GRAY, C_BLUE, C_AMBER, C_PURPLE]

    x = np.arange(len(labels))
    bars = ax2.bar(x, ppls, width=0.56, color=colors, edgecolor="white", linewidth=1.2, alpha=0.9)
    style_ax(ax2)
    ax2.set_title("(b) 最終 Perplexity (低=良) と Top-1 正答率", fontsize=11.5, fontweight="bold", pad=10)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.2)
    ax2.set_ylabel("Validation Perplexity (PPL)", fontsize=10)
    ax2.set_ylim(18.0, 24.3)

    for bar, ppl, t1 in zip(bars, ppls, top1s):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            ppl + 0.14,
            f"PPL {ppl:.2f}\n(Top1: {t1:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=C_NAVY,
        )

    ax2.annotate(
        "パラメータ数 1/20 (4.9%) で\n先生とのPPL差の 67.1% を回復！",
        xy=(2, 21.35),
        xytext=(1.75, 23.15),
        fontsize=8.8,
        fontweight="bold",
        color=C_BLUE,
        ha="center",
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.4),
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#e0f2fe", edgecolor=C_BLUE, alpha=0.95),
    )

    fig.suptitle("図1：テーマA ホワイトボックス知識蒸留（5.4M Teacher → 266K Student）アブレーション結果", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIG_DIR / "fig1_distillation.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


# ==========================================
# Figure 2: テーマB 10世代モデル崩壊 & 自己蒸留RSI
# ==========================================
def make_fig2():
    data = json.loads((BASE_DIR / "self_distill_rsi_results.json").read_text(encoding="utf-8"))
    conds = data["conditions"]
    gens = [r["gen"] for r in conds["naive_recursive"]["logs"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    fig.patch.set_facecolor("white")

    # 左パネル: ValPPL の世代推移（モデル崩壊の指数爆発 vs 自己蒸留RSIの完全安定）
    p_naive = [r["val_ppl"] for r in conds["naive_recursive"]["logs"]]
    p_rsi = [r["val_ppl"] for r in conds["plain_rsi_best_of_3"]["logs"]]
    p_sd = [r["val_ppl"] for r in conds["self_distilled_rsi"]["logs"]]

    ax1.plot(gens, p_naive, label="① 素の再帰学習 (Naive / モデル崩壊)", color=C_RED, linestyle="--", marker="x", linewidth=2.2, markersize=6.5)
    ax1.plot(gens, p_rsi, label="② 素のRSI (Best-of-3 / KLなし)", color=C_AMBER, linestyle="-.", marker="^", linewidth=2.2, markersize=6)
    ax1.plot(gens, p_sd, label="③ 自己蒸留×RSI (提案手法: Forward-KL)", color=C_BLUE, linestyle="-", marker="s", linewidth=2.8, markersize=6.5)

    style_ax(ax1)
    ax1.set_title("(a) 未知人間テキストに対する ValPPL 推移（低いほど健全）", fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_xlabel("再帰学習世代 (Generation)", fontsize=10)
    ax1.set_ylabel("Validation Perplexity (PPL)", fontsize=10)
    ax1.set_xticks(gens)
    ax1.set_ylim(0, 770)
    ax1.legend(fontsize=8.6, loc="upper left", framealpha=0.92)

    ax1.annotate(
        "モデル崩壊 (指数爆発)\nGen10: PPL 689.8 / 697.6",
        xy=(10, 694),
        xytext=(5.2, 620),
        fontsize=8.8,
        fontweight="bold",
        color=C_RED,
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.4),
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fee2e2", edgecolor=C_RED, alpha=0.92),
    )
    ax1.annotate(
        "完全安定・崩壊を 99.1% 抑制！\nGen10: PPL 25.45",
        xy=(10, 25.45),
        xytext=(5.1, 130),
        fontsize=9.0,
        fontweight="bold",
        color=C_BLUE,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.6),
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#e0f2fe", edgecolor=C_BLUE, alpha=0.95),
    )

    # 右パネル: Distinct-3（表現多様性）と自己評価スコア（報酬ハッキングの可視化）
    d_naive = [r["distinct3"] for r in conds["naive_recursive"]["logs"]]
    d_rsi = [r["distinct3"] for r in conds["plain_rsi_best_of_3"]["logs"]]
    d_sd = [r["distinct3"] for r in conds["self_distilled_rsi"]["logs"]]
    q_rsi = [r["avg_quality"] for r in conds["plain_rsi_best_of_3"]["logs"]]

    ax2.plot(gens, d_naive, label="① 素の再帰学習: Distinct-3 (多様性)", color=C_RED, linestyle="--", marker="x", linewidth=2.2)
    ax2.plot(gens, d_rsi, label="② 素のRSI: Distinct-3 (多様性)", color=C_AMBER, linestyle="-.", marker="^", linewidth=2.2)
    ax2.plot(gens, d_sd, label="③ 自己蒸留×RSI: Distinct-3 (多様性)", color=C_BLUE, linestyle="-", marker="s", linewidth=2.8)
    ax2.plot(gens, q_rsi, label="② 素のRSI: 見かけの自己評価スコア (点)", color=C_PURPLE, linestyle=":", marker="o", linewidth=2.0)

    style_ax(ax2)
    ax2.set_title("(b) 表現多様性 (Distinct-3) と「報酬ハッキング」の可視化", fontsize=11.5, fontweight="bold", pad=10)
    ax2.set_xlabel("再帰学習世代 (Generation)", fontsize=10)
    ax2.set_ylabel("割合 (%) / スコア (点)", fontsize=10)
    ax2.set_xticks(gens)
    ax2.set_ylim(8, 108)
    ax2.legend(fontsize=8.0, loc="lower left", framealpha=0.94)

    ax2.annotate(
        "報酬ハッキング (Goodhartの法則):\nスコアは99.7点なのに多様性は20.3%へ崩壊",
        xy=(9, 99.0),
        xytext=(1.8, 76),
        fontsize=8.4,
        fontweight="bold",
        color=C_PURPLE,
        arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=1.4),
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#f3e8ff", edgecolor=C_PURPLE, alpha=0.92),
    )

    fig.suptitle("図2：テーマB 10世代再帰学習におけるモデル崩壊の再現と Forward-KL 自己蒸留×RSIによる防止効果", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIG_DIR / "fig2_model_collapse_rsi.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


# ==========================================
# Figure 3: テーマC 思考型RSI（ミニSTaR / DeepSeek-R1風）
# ==========================================
def make_fig3():
    data = json.loads((BASE_DIR / "reasoning_rsi_results.json").read_text(encoding="utf-8"))
    gens_data = data["generations"]
    direct_acc = data["direct_no_cot"]["accuracy"]

    gens = [g["gen"] for g in gens_data]
    overall = [g["accuracy"] for g in gens_data]
    solved = [g["self_solved_total"] for g in gens_data]
    easy = [g["acc_easy_0carry"] for g in gens_data]
    mid = [g["acc_mid_1carry"] for g in gens_data]
    hard = [g["acc_hard_2carry"] for g in gens_data]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    fig.patch.set_facecolor("white")

    # 左パネル: 全体正答率（棒＋折れ線）＋ 累計自力解決問題数
    ax1_r = ax1.twinx()
    ax1_r.bar(gens, solved, width=0.45, color="#cbd5e1", alpha=0.55, label="累計自力解決問題数 (探索プール 2,500問中)")
    ax1_r.set_ylabel("累計自力解決問題数 (問)", fontsize=9.5, color=C_GRAY)
    ax1_r.set_ylim(0, 2600)
    ax1_r.spines["top"].set_visible(False)

    ax1.axhline(direct_acc, color=C_RED, linestyle="--", linewidth=1.8, label=f"思考なし Direct Baseline ({direct_acc:.2f}%)")
    ax1.plot(gens, overall, color=C_BLUE, marker="o", linewidth=3.0, markersize=7.5, label="思考型RSI (STaR) 未知500問正答率", zorder=5)

    for g, acc in zip(gens, overall):
        ax1.text(g, acc + 3.2, f"{acc:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C_NAVY)

    style_ax(ax1)
    ax1.set_zorder(ax1_r.get_zorder() + 1)
    ax1.patch.set_visible(False)
    ax1.set_title("(a) 完全未知500問の正答率推移と自力解決データ数の成長", fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_xlabel("思考型RSI 世代 (Generation)", fontsize=10)
    ax1.set_ylabel("未知テスト正答率 (Pass@1, %)", fontsize=10)
    ax1.set_xticks(gens)
    ax1.set_ylim(0, 112)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=8.0, loc="upper left", framealpha=0.94)

    ax1.annotate(
        "追加の人間教師 0問 で\n7.8% → 86.0% (+78.2pt!)",
        xy=(5.9, 86.5),
        xytext=(3.45, 96.5),
        fontsize=8.8,
        fontweight="bold",
        color=C_BLUE,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.6),
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#e0f2fe", edgecolor=C_BLUE, alpha=0.95),
    )

    # 右パネル: 創発的セルフ・カリキュラム（難易度別の開眼カーブ）
    ax2.plot(gens, easy, label="易：繰上/繰下 0回 (11.0% → 86.1%)", color=C_TEAL, marker="o", linewidth=2.6, markersize=6.5)
    ax2.plot(gens, mid, label="中：繰上/繰下 1回 (5.7% → 88.0%)", color=C_AMBER, marker="s", linewidth=2.6, markersize=6.5)
    ax2.plot(gens, hard, label="難：繰上/繰下 2回連続 (6.8% → 82.2%)", color=C_PURPLE, marker="D", linewidth=2.6, markersize=6.5)

    style_ax(ax2)
    ax2.set_title("(b) 難易度別の正答率推移：創発的セルフ・カリキュラム", fontsize=11.5, fontweight="bold", pad=10)
    ax2.set_xlabel("思考型RSI 世代 (Generation)", fontsize=10)
    ax2.set_ylabel("難易度別 未知テスト正答率 (%)", fontsize=10)
    ax2.set_xticks(gens)
    ax2.set_ylim(0, 108)
    ax2.legend(fontsize=8.4, loc="upper left", framealpha=0.94)

    ax2.annotate("① まず「易」が開眼", xy=(2, 67.1), xytext=(0.15, 72), fontsize=8.5, fontweight="bold", color=C_TEAL,
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.3))
    ax2.annotate("② 次に「中」が急伸", xy=(4, 68.9), xytext=(2.15, 58), fontsize=8.5, fontweight="bold", color=C_AMBER,
                 arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=1.3))
    ax2.annotate("③ 最後に「難(2回繰上)」も\n82.2%へ到達 (12倍!)", xy=(6, 82.2), xytext=(3.15, 16), fontsize=8.6, fontweight="bold", color=C_PURPLE,
                 arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=1.4),
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="#f3e8ff", edgecolor=C_PURPLE, alpha=0.92))

    fig.suptitle("図3：テーマC 検証可能報酬による思考型RSI（ミニSTaR / DeepSeek-R1風・3桁加減算 809Kモデル）", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIG_DIR / "fig3_reasoning_rsi.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


if __name__ == "__main__":
    outs = [make_fig1(), make_fig2(), make_fig3()]
    for p in outs:
        print(f"✅ Generated: {p.name} ({p.stat().st_size // 1024} KB)")

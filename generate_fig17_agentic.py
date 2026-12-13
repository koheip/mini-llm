"""
Generate Figure 17 (Experiment Q: Autonomous Tool-Use Agent "Mini-Agent" — Dr.GRPO Self-Correction & Tool Fusion)
Outputs:
  - figures/fig17_agentic_tool_rl.png
"""
import json
import shutil
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.family"] = ["Meiryo", "Yu Gothic", "MS Gothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BASE_DIR = Path(__file__).parent
ART_DIR = Path(r"C:\Users\kohei\.gemini\antigravity\brain\872c6200-08e3-49d9-a03e-125c8b0d4274")


def main():
    data = json.loads((BASE_DIR / "agentic_tool_results.json").read_text(encoding="utf-8"))
    res = data["results"]
    hist = data["rl_history"]

    fig = plt.figure(figsize=(15.5, 10.6), dpi=160, facecolor="#ffffff")
    gs = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.28, left=0.06, right=0.935, top=0.89, bottom=0.07)

    fig.suptitle(
        "図17：実験Q 自律ツール利用エージェント「Mini-Agent」（2.40M Mini-Llama3 × マルチターン Dr.GRPO）",
        fontsize=16,
        fontweight="bold",
        y=0.965,
        color="#111827",
    )
    fig.text(
        0.5,
        0.928,
        "完全未知 600問（Easy 200 / Hard 200 / 動的隠し変数 200）＋ 強制ツール障害 200問 ｜ 全4条件 ISO-Param (2.40M) 直接対決",
        ha="center",
        fontsize=11,
        color="#4b5563",
    )

    keys = ["no_tool", "tool_sft", "grpo_acc", "grpo_cost"]
    labels = ["1. No-Tool\nCoT", "2. SFT\nTool-Use", "3. Agentic\nDr.GRPO", "4. Cost-Aware\nDr.GRPO"]
    colors = ["#94a3b8", "#3b82f6", "#f59e0b", "#10b981"]

    # ==========================================================
    # Panel A: Tier-wise Accuracy (Unseen 600 Problems)
    # ==========================================================
    ax1 = fig.add_subplot(gs[0, 0])
    tiers = ["Easy\n(暗算)", "Hard\n(複合計算)", "Dynamic-Var\n(未知変数)", "総合\n(600問)"]
    x = np.arange(len(tiers))
    width = 0.19
    for idx, (k, lbl, col) in enumerate(zip(keys, labels, colors)):
        r = res[k]
        vals = [
            r["tiers"]["easy"]["acc_pct"],
            r["tiers"]["hard"]["acc_pct"],
            r["tiers"]["var"]["acc_pct"],
            r["overall_acc_pct"],
        ]
        bars = ax1.bar(x + (idx - 1.5) * width, vals, width, label=lbl.replace("\n", " "), color=col, edgecolor="#1f2937", linewidth=0.6)
        for b, v in zip(bars, vals):
            if v >= 1.0 or idx == 0:
                ax1.text(
                    b.get_x() + b.get_width() / 2,
                    v + 1.5,
                    f"{v:.1f}" if v > 0 else "0",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    fontweight="bold" if idx == 3 else "normal",
                    color="#111827",
                )

    ax1.set_xticks(x)
    ax1.set_xticklabels(tiers, fontsize=9.5)
    ax1.set_ylim(0, 122)
    ax1.set_ylabel("正答率 (%)", fontsize=10)
    ax1.set_title("(A) 難易度別・完全未知600問の正答率比較（暗記不可能テスト含む）", fontsize=11.5, fontweight="bold", pad=8)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=8, frameon=True, ncol=2)

    # ==========================================================
    # Panel B: Forced-Timeout Self-Correction & Hard Tool Fusion
    # ==========================================================
    ax2 = fig.add_subplot(gs[0, 1])
    x2 = np.arange(len(keys))
    rec_vals = [res[k]["fault_self_correction_pct"] for k in keys]
    hard_calls = [res[k]["tiers"]["hard"]["avg_calls"] for k in keys]
    hard_acc = [res[k]["tiers"]["hard"]["acc_pct"] for k in keys]

    bars2 = ax2.bar(x2 - 0.16, rec_vals, 0.34, color=colors, edgecolor="#1f2937", linewidth=0.7, label="強制障害・自己修正率 (%)")
    for b, v in zip(bars2, rec_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#111827")

    ax2.annotate(
        "+13.0pt 向上!\n(SFT 64.5% -> 77.5%)",
        xy=(3 - 0.16, rec_vals[3] + 6.5),
        xytext=(1.35, 93),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.6, connectionstyle="arc3,rad=-0.12"),
        fontsize=8.8,
        fontweight="bold",
        color="#047857",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#ecfdf5", edgecolor="#10b981"),
    )

    ax2_r = ax2.twinx()
    valid_x = x2[1:] + 0.18
    valid_calls = hard_calls[1:]
    ax2_r.plot(valid_x, valid_calls, "o-", color="#dc2626", linewidth=2.2, markersize=8, label="Hard 平均ツール呼出回数")
    for vx, vc, ha in zip(valid_x, valid_calls, hard_acc[1:]):
        ax2_r.text(vx, vc + 0.06, f"{vc:.2f}回\n({ha:.1f}%)", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#b91c1c")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.set_ylim(0, 114)
    ax2_r.set_ylim(0.5, 1.75)
    ax2.set_ylabel("強制タイムアウト自己修正率 (%)", fontsize=10)
    ax2_r.set_ylabel("Hard 平均ツール呼出回数", fontsize=9.5, color="#b91c1c")
    ax2.set_title("(B) ツール障害からの自己修正創発 ＆ Hard複合式の1回ツール統合", fontsize=11.5, fontweight="bold", pad=8)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.2, frameon=True)

    # ==========================================================
    # Panel C: Online Multi-Turn Dr.GRPO Learning Curves
    # ==========================================================
    ax3 = fig.add_subplot(gs[1, 0])

    def smooth(arr, w=7):
        out = []
        for i in range(len(arr)):
            s = max(0, i - w + 1)
            out.append(sum(arr[s : i + 1]) / (i - s + 1))
        return out

    s_acc = [h["step"] for h in hist["grpo_acc"]]
    r_acc = smooth([h["acc_pct"] for h in hist["grpo_acc"]], 9)
    t_acc = smooth([h["timeout_recovery_pct"] for h in hist["grpo_acc"]], 9)

    s_cost = [h["step"] for h in hist["grpo_cost"]]
    r_cost = smooth([h["acc_pct"] for h in hist["grpo_cost"]], 9)
    t_cost = smooth([h["timeout_recovery_pct"] for h in hist["grpo_cost"]], 9)

    ax3.plot(s_acc, r_acc, "-", color="#f59e0b", lw=2.2, label="Agentic Dr.GRPO 正答率 (移動平均)")
    ax3.plot(s_cost, r_cost, "-", color="#10b981", lw=2.5, label="Cost-Aware Dr.GRPO 正答率 (移動平均)")
    ax3.plot(s_acc, t_acc, "--", color="#d97706", lw=1.7, alpha=0.85, label="Agentic Dr.GRPO 障害リカバリ率")
    ax3.plot(s_cost, t_cost, "--", color="#047857", lw=2.0, alpha=0.9, label="Cost-Aware Dr.GRPO 障害リカバリ率")

    ax3.set_xlabel("オンライン マルチターン RL ステップ（毎ステップ 18問 × G=8 軌跡）", fontsize=9.5)
    ax3.set_ylabel("ロールアウト成功率 (%)", fontsize=10)
    ax3.set_ylim(45, 105)
    ax3.set_xlim(1, 152)
    ax3.set_title("(C) グループ統一障害注入＋非対称Dr.GRPOの安定学習曲線", fontsize=11.5, fontweight="bold", pad=8)
    ax3.grid(True, linestyle="--", alpha=0.35)
    ax3.legend(loc="lower right", fontsize=8.2, frameon=True)

    # ==========================================================
    # Panel D: Real Multi-Turn Self-Correction & Fusion Traces
    # ==========================================================
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.set_facecolor("#111827")
    ax4.set_xticks([])
    ax4.set_yticks([])
    for sp in ax4.spines.values():
        sp.set_edgecolor("#374151")
        sp.set_linewidth(1.5)
    ax4.set_title("(D) Cost-Aware Dr.GRPO の実サンドボックス対話ログ（完全未知問題）", fontsize=11.5, fontweight="bold", pad=8)

    lines = [
        ("【実例1：Hard複合計算の1回ツール統合（3回→1回へ自動最適化）】", "#fbbf24", 9.6, "bold"),
        ("  入力  : 計算: 34*49 + 34*22 = ?", "#e5e7eb", 9.0, "normal"),
        ("  AI    : <TOOL>calc(34*49+34*22)</TOOL>", "#60a5fa", 9.0, "bold"),
        ("  環境  : <OBS>2414</OBS>   (※環境トークンは学習時完全マスク)", "#34d399", 8.8, "normal"),
        ("  AI    : <ANS>2414</ANS>  -> 正解! (ツール呼出: 1.33回 -> 1.00回)", "#4ade80", 9.0, "bold"),
        ("", "#ffffff", 5.0, "normal"),
        ("【実例2：暗記不可能な動的変数 ＋ 強制タイムアウトからの自己修正】", "#fbbf24", 9.6, "bold"),
        ("  入力  : 変数: A*E - D = ?  (A, E, Dは毎問ランダム生成)", "#e5e7eb", 9.0, "normal"),
        ("  Turn1 : AI   <TOOL>get(A)</TOOL>", "#60a5fa", 8.8, "normal"),
        ("          環境 <OBS>ERR:再試行</OBS>  <-- 強制ツール障害を注入!", "#f87171", 9.0, "bold"),
        ("  Turn2 : AI   再試行 <TOOL>get(A)</TOOL>  -->  <OBS>58</OBS>", "#fde047", 9.0, "bold"),
        ("  Turn3 : AI   <TOOL>get(E)</TOOL>  -->  <OBS>34</OBS>", "#60a5fa", 8.8, "normal"),
        ("  Turn4 : AI   <TOOL>get(D)</TOOL>  -->  <OBS>204</OBS>", "#60a5fa", 8.8, "normal"),
        ("  Turn5 : AI   <TOOL>calc(58*34-204)</TOOL>  -->  <OBS>1768</OBS>", "#60a5fa", 8.8, "normal"),
        ("  出力  : AI   <ANS>1768</ANS>  -> 5ターン自律自己修正で完全正解!", "#4ade80", 9.2, "bold"),
    ]
    y = 0.94
    for txt, col, sz, wt in lines:
        if txt:
            ax4.text(0.03, y, txt, transform=ax4.transAxes, color=col, fontsize=sz, fontweight=wt, va="top", family="Meiryo")
            y -= 0.062
        else:
            y -= 0.035

    out_path = BASE_DIR / "figures" / "fig17_agentic_tool_rl.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    shutil.copy2(out_path, ART_DIR / "fig17_agentic_tool_rl.png")
    print(f"Saved Figure 17: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()

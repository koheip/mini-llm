"""
Figure 14 生成スクリプト：実験N（推論時スケーリング則 PRM vs ORM ＆ OOD検証器過最適化）
  test_time_scaling_results.json を読み込み、4パネル論文品質図版
  figures/fig14_test_time_scaling.png を生成する。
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
    data = json.loads((base_dir / "test_time_scaling_results.json").read_text(encoding="utf-8"))
    r1 = data["regime1_coarse_mult"]
    r2 = data["regime2_atomic_3digit"]
    ab = data["temp_ood_ablation"]

    fig = plt.figure(figsize=(16.5, 11.4), dpi=180, facecolor="#F8FAFC")
    gs = fig.add_gridspec(2, 2, hspace=0.33, wspace=0.22, left=0.055, right=0.975, top=0.892, bottom=0.06)

    fig.suptitle(
        "実験N：推論時スケーリング則「Process Reward Model (PRM) ＆ 検証器過最適化の解明」",
        fontsize=17,
        fontweight="bold",
        color="#0F172A",
        y=0.962,
    )
    fig.text(
        0.5,
        0.927,
        "ISO-Param 検証器 (~600K) による ORM vs PRM 対決・Step-Level Beam Search・Post-RL エントロピー収縮 ＆ 高温 OOD 報酬ハッキング防御の実証",
        ha="center",
        fontsize=10.5,
        color="#475569",
    )

    # =========================================================================
    # Panel (A): ORM vs PRM 検証器 AUROC 比較（Regime 1 & Regime 2）
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.set_facecolor("#FFFFFF")

    cats = [
        "Regime 1: 2桁×2桁\n(Dr.GRPO 400問)",
        "Regime 2: 3桁加減算\n(STaR 500問)",
        "Regime 2: 3桁加減算\n(Dr.GRPO 500問)",
    ]
    orm_f = [
        r1["verifier_auroc"]["grpo_rollouts"]["orm_final_auroc"],
        r2["verifier_auroc"]["star_rollouts"]["orm_final_auroc"],
        r2["verifier_auroc"]["grpo_rollouts"]["orm_final_auroc"],
    ]
    prm_f = [
        r1["verifier_auroc"]["grpo_rollouts"]["prm_final_auroc"],
        r2["verifier_auroc"]["star_rollouts"]["prm_final_auroc"],
        r2["verifier_auroc"]["grpo_rollouts"]["prm_final_auroc"],
    ]
    prm_s1 = [
        r1["verifier_auroc"]["grpo_rollouts"]["prm_step1_auroc"],
        r2["verifier_auroc"]["star_rollouts"]["prm_step1_auroc"],
        r2["verifier_auroc"]["grpo_rollouts"]["prm_step1_auroc"],
    ]
    prm_s2 = [
        r1["verifier_auroc"]["grpo_rollouts"]["prm_step2_auroc"],
        r2["verifier_auroc"]["star_rollouts"]["prm_step2_auroc"],
        r2["verifier_auroc"]["grpo_rollouts"]["prm_step2_auroc"],
    ]

    x = np.arange(len(cats))
    w = 0.19
    b1 = ax_a.bar(x - 1.5 * w, orm_f, w, label="ORM 最終正誤 AUROC", color="#94A3B8", edgecolor="white")
    b2 = ax_a.bar(x - 0.5 * w, prm_f, w, label="PRM 最終総合 AUROC", color="#2563EB", edgecolor="white")
    b3 = ax_a.bar(x + 0.5 * w, prm_s1, w, label="PRM Step 1 早期検知", color="#10B981", edgecolor="white")
    b4 = ax_a.bar(x + 1.5 * w, prm_s2, w, label="PRM Step 2 途中検知", color="#8B5CF6", edgecolor="white")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax_a.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.8,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color="#1E293B",
            )

    ax_a.set_ylim(55, 118)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(cats, fontsize=9.0, color="#1E293B")
    ax_a.set_ylabel("検証器 AUROC (%)", fontsize=10, color="#334155")
    ax_a.set_title("(A) ISO-Param 検証器対決 (~600K)：ORM vs PRM ステップ検知力", fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)
    ax_a.grid(axis="y", linestyle="--", alpha=0.4, color="#CBD5E1")
    ax_a.set_axisbelow(True)
    ax_a.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", ncol=2)
    ax_a.text(
        1.18,
        106.5,
        "★ 同一サイズで PRM が ORM を全条件圧倒 (+3.7〜+9.1pt)\n   Step 1 ミスを 95.8%〜98.1% の精度で途中検知！",
        fontsize=7.9,
        color="#0F766E",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#CCFBF1", edgecolor="#14B8A6", lw=0.9),
    )
    for sp in ("top", "right"):
        ax_a.spines[sp].set_visible(False)

    # =========================================================================
    # Panel (B): 推論時計算量スケーリング曲線 (N=1..32, Regime 2 Dr.GRPO 500問)
    # =========================================================================
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.set_facecolor("#FFFFFF")
    gc = r2["grpo_scaling"]["curves"]
    gb = r2["grpo_scaling"]["prm_beam"]
    ns = [p["n"] for p in gc["maj"]]
    xs = np.arange(len(ns))

    ax_b.axhline(r2["greedy"]["grpo"]["acc"], color="#64748B", linestyle=":", linewidth=1.4, label=f"Greedy N=1 ({r2['greedy']['grpo']['acc']:.1f}%)")
    ax_b.plot(xs, [p["acc"] for p in gc["pass_at_n"]], marker="^", linestyle="--", linewidth=2.0, color="#94A3B8", label="Pass@N (Oracle 上限)")
    ax_b.plot(xs, [p["acc"] for p in gc["prm_wmaj"]], marker="o", linewidth=2.7, markersize=7, color="#2563EB", label="PRM 重み付き多数決 (最良 92.8%)")
    ax_b.plot(xs, [p["acc"] for p in gc["maj"]], marker="s", linewidth=2.0, markersize=5.5, color="#10B981", label="通常多数決 Maj@N (91.8%)")
    ax_b.plot(xs, [p["acc"] for p in gc["orm_bon"]], marker="x", linewidth=2.2, markersize=7, color="#DC2626", label="ORM Best-of-N (92.0%→90.2% 悪化!)")

    beam_xs = [ns.index(p["n"]) for p in gb]
    beam_ys = [p["acc"] for p in gb]
    ax_b.plot(beam_xs, beam_ys, marker="D", linewidth=2.3, markersize=6.5, color="#7C3AED", label="Step-Level PRM Beam (92.2%)")

    ax_b.annotate(
        "92.8% (誤差-14.3%)",
        xy=(5, 92.8),
        xytext=(3.20, 92.58),
        arrowprops=dict(arrowstyle="->", color="#2563EB", lw=1.2),
        fontsize=8.2,
        fontweight="bold",
        color="#1D4ED8",
    )
    ax_b.annotate(
        "検証器過最適化\n(N↑で 92.0→90.2%)",
        xy=(5, 90.2),
        xytext=(2.75, 89.45),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.3),
        fontsize=8.0,
        fontweight="bold",
        color="#B91C1C",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEE2E2", edgecolor="#EF4444", lw=0.9),
    )

    ax_b.set_xticks(xs)
    ax_b.set_xticklabels([f"N={n}" for n in ns], fontsize=9.2, color="#1E293B")
    ax_b.set_ylim(89.0, 94.5)
    ax_b.set_xlabel("推論時計算量予算 N（並列ロールアウト / ビーム展開数, T=0.85）", fontsize=9.6, color="#334155")
    ax_b.set_ylabel("完全未知 500問 正答率 (%)", fontsize=10, color="#334155")
    ax_b.set_title("(B) 推論時計算量スケーリング曲線（Dr.GRPO 500問：PRM重み付 vs ORM-BoN）", fontsize=11.2, fontweight="bold", color="#0F172A", pad=10)
    ax_b.grid(True, linestyle="--", alpha=0.38, color="#CBD5E1")
    ax_b.legend(loc="lower left", fontsize=7.9, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    for sp in ("top", "right"):
        ax_b.spines[sp].set_visible(False)

    # =========================================================================
    # Panel (C): 高温探索によるエントロピー解放 vs OOD 検証器ハッキング崩壊＆治療
    # =========================================================================
    ax_c = fig.add_subplot(gs[1, 0])
    ax_c.set_facecolor("#FFFFFF")

    std_g = ab["std_prm_grpo"]
    ood_g = ab["ood_robust_prm"]["grpo"]
    ts = [r["T"] for r in std_g]
    tx = np.arange(len(ts))
    t_lbls = [
        f"T=0.85\n(平均ユニーク答 {std_g[0]['uniq_ans']:.2f})",
        f"T=1.30\n(平均ユニーク答 {std_g[1]['uniq_ans']:.2f})",
        f"T=1.70\n(平均ユニーク答 {std_g[2]['uniq_ans']:.2f})",
    ]

    ax_c.plot(tx, [r["pass32"] for r in std_g], marker="^", linestyle="--", linewidth=2.3, markersize=7, color="#059669", label="Oracle Pass@32（潜在能力 94.0→96.0%!）")
    ax_c.plot(tx, [r["prm_wmaj"] for r in std_g], marker="o", linewidth=2.7, markersize=7, color="#2563EB", label="PRM 重み付き多数決（OOD崩壊を完全防御!）")
    ax_c.plot(tx, [r["prm_bon_ood"] for r in ood_g], marker="s", linewidth=2.4, markersize=6.5, color="#F59E0B", label="OOD-Robust PRM BoN（+23.2pt 改善）")
    ax_c.plot(tx, [r["prm_bon"] for r in std_g], marker="X", linewidth=2.5, markersize=8, color="#DC2626", label="通常 PRM BoN（OOD報酬ハッキング崩壊!）")

    # 数値注釈
    for i, r in enumerate(std_g):
        ax_c.text(i, r["pass32"] + 2.2, f"{r['pass32']:.1f}%", ha="center", fontsize=8.3, fontweight="bold", color="#047857")
        ax_c.text(i, r["prm_bon"] - 5.5 if i > 0 else r["prm_bon"] - 6.5, f"{r['prm_bon']:.1f}%", ha="center", fontsize=8.3, fontweight="bold", color="#B91C1C")
    ax_c.text(1.08, ood_g[1]["prm_bon_ood"] + 2.5, f"{ood_g[1]['prm_bon_ood']:.1f}% (+23.2pt)", ha="left", fontsize=8.2, fontweight="bold", color="#B45309")
    ax_c.text(2.02, ood_g[2]["prm_bon_ood"] + 5.2, f"{ood_g[2]['prm_bon_ood']:.1f}% (+19.2pt)", ha="right", fontsize=8.2, fontweight="bold", color="#B45309")
    ax_c.text(1.0, std_g[1]["prm_wmaj"] - 6.5, "92.4% (BoN比 +46.8pt!)", ha="center", fontsize=8.1, fontweight="bold", color="#1D4ED8")

    ax_c.set_xticks(tx)
    ax_c.set_xticklabels(t_lbls, fontsize=8.9, color="#1E293B")
    ax_c.set_ylim(5, 108)
    ax_c.set_xlabel("サンプリング温度 T（Post-RL エントロピー収縮の解放と OOD 検証器耐性）", fontsize=9.5, color="#334155")
    ax_c.set_ylabel("N=32 正答率 (%)", fontsize=10, color="#334155")
    ax_c.set_title("(C) 高温探索の罠：通常 PRM-BoN 崩壊 (89→15%) vs OOD耐性＆重み付多数決", fontsize=11.1, fontweight="bold", color="#0F172A", pad=10)
    ax_c.grid(True, linestyle="--", alpha=0.38, color="#CBD5E1")
    ax_c.legend(loc="lower left", fontsize=8.0, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    for sp in ("top", "right"):
        ax_c.spines[sp].set_visible(False)

    # =========================================================================
    # Panel (D): 難問2回繰上での Beam Search 躍進 ＋ 実救出トレース＆統括カード
    # =========================================================================
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.set_facecolor("#FFFFFF")
    ax_d.set_xlim(0, 10)
    ax_d.set_ylim(0, 10)
    ax_d.axis("off")
    ax_d.set_title("(D) 最難関問題の誤差 -32.9% 削減 ＆ Step-Level PRM 救出実例", fontsize=11.4, fontweight="bold", color="#0F172A", pad=10)

    def draw_box(y_top, h, bg, ec, badge_bg, badge_t, title_t, body_t):
        rect = patches.FancyBboxPatch(
            (0.15, y_top - h),
            9.7,
            h,
            boxstyle="round,pad=0.12,rounding_size=0.18",
            facecolor=bg,
            edgecolor=ec,
            linewidth=1.3,
        )
        ax_d.add_patch(rect)
        ax_d.text(
            0.35,
            y_top - 0.36,
            badge_t,
            fontsize=8.2,
            fontweight="bold",
            color="#FFFFFF",
            va="center",
            bbox=dict(boxstyle="round,pad=0.22", facecolor=badge_bg, edgecolor="none"),
        )
        ax_d.text(3.35, y_top - 0.36, title_t, fontsize=8.9, fontweight="bold", color="#0F172A", va="center")
        ax_d.text(0.35, y_top - 0.78, body_t, fontsize=8.45, color="#1E293B", va="top", linespacing=1.4)

    # Card 1: Hard 2-carry PRM-Beam jump
    draw_box(
        9.75,
        2.15,
        "#F5F3FF",
        "#8B5CF6",
        "#7C3AED",
        "最難関2回繰上 (Beam)",
        "Dr.GRPO 未知難問での Step-Level PRM Beam Search 推移",
        "・Greedy (N=1) : 92.4%  →  PRM-Beam N=8: 93.2%  →  N=16: 94.1%  →  N=32: 94.9% (+2.5pt!)\n"
        "  → 最難関2回連続繰上/借の誤答率を 7.6% → 5.1% へ 32.9% 削減！\n"
        "  → 途中ステップ(1位/10位)を PRM で枝刈りすることで、連鎖ミスを未然に防止。",
    )

    # Card 2: Regime 1 live rescue transcript
    draw_box(
        7.30,
        2.55,
        "#ECFDF5",
        "#10B981",
        "#059669",
        "途中誤り救出実例",
        "Regime 1 最難関 2桁×2桁「計算: 89 * 99 = ?」（正解 8811）",
        "・Greedy [誤答 ×]: 9*9=81, 9*8+8=72->721; 9*9=81, 9*8+8=80->8010; 和:721+8010=8831 → 答:8831\n"
        "   └ Step 1 で 9×8+8=72 と致命的な繰上ミス → 最終答えまで崩壊\n"
        "・PRM-Beam [救出 ○]: 9*9=81, 9*8+8=80->801; 9*9=81, 9*8+8=80->8010; 和:801+8010=8811 → 答:8811\n"
        "   └ PRM が Step 1 の誤枝を AUROC 95.8% で即座に棄却し、正枝 (801) を選んで完全正解！",
    )

    # Card 3: Regime 1 vs Regime 2 synthesis (Unified Law of Test-Time Scaling)
    draw_box(
        4.45,
        3.65,
        "#FFFBEB",
        "#F59E0B",
        "#D97706",
        "実験Nの統一設計則",
        "推論時スケーリングが「伸びる条件」と「崩壊する条件」の3大発見",
        "1. 原子ステップ分解の法則: 未分解4桁暗算(Step3)では検証器 AUROC 74% 止まりで\n"
        "   ORM-BoN が 56.0%→52.8% へ悪化。原子1桁分解で PRM AUROC 91.1%(Step1:98.1%) へ覚醒。\n"
        "2. Post-RL エントロピー収縮の壁: RL済モデルは T=0.85 で平均 1.25 通りの答しか出ず\n"
        "   Pass@32 が伸びにくいが、T=1.3〜1.7 へ上げると潜在能力 Pass@32=96.0% が解放される。\n"
        "3. OOD 報酬ハッキングと Snell 方式の必然性: 高温探索下の素の BoN は 89%→15% 崩壊。\n"
        "   Multi-Temp OOD学習(+23.2pt) と PRM重み付き多数決(92.4%堅持) が不可欠！",
    )

    ax_d.text(
        5.0,
        0.35,
        "保存重み: prm_verifier_mult.pt (602K) / prm_verifier_3digit.pt (595K) / prm_verifier_3digit_ood.pt (595K)",
        ha="center",
        va="center",
        fontsize=7.9,
        color="#475569",
        style="italic",
    )

    out_path = base_dir / "figures" / "fig14_test_time_scaling.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)

    art_path = Path(r"C:\Users\kohei\.gemini\antigravity\brain\872c6200-08e3-49d9-a03e-125c8b0d4274\fig14_test_time_scaling.png")
    shutil.copy2(out_path, art_path)
    print(f"Saved: {out_path} ({out_path.stat().st_size:,} bytes)")
    print(f"Copied: {art_path}")


if __name__ == "__main__":
    main()

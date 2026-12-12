"""
Figure 12: 実験L 画像が見える自作ミニVLM「Mini-LLaVA (5.15M)」研究グラフ (2×2 + 視線＆ギャラリー)
"""

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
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


def chw_to_hwc_rgb(arr_chw) -> np.ndarray:
    a = np.array(arr_chw, dtype=np.float32)
    return np.clip((a.transpose(1, 2, 0) + 1.0) * 0.5, 0.0, 1.0)


def main():
    data = json.loads((BASE_DIR / "vlm_llava_results.json").read_text(encoding="utf-8"))
    blind = data["blind_baseline"]["acc"]
    s1 = data["stage1_projector_align"]["acc"]
    s2 = data["stage2_end2end_llava"]["acc"]
    clip_h = data["stage0_clip"]["history"]
    gaze = data["gaze_analysis"]
    gallery = data["gallery_samples"]

    fig = plt.figure(figsize=(15.6, 11.6))
    fig.patch.set_facecolor("white")
    outer = gridspec.GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.22, top=0.875, bottom=0.055, left=0.055, right=0.975)

    # ----------------------------------------------------------
    # Panel A: 5大視覚タスク ＋ Zero-Shot未知組合せ 正答率比較
    # ----------------------------------------------------------
    ax1 = fig.add_subplot(outer[0, 0])
    style_ax(ax1)
    tasks = [
        ("recognition", "色・形認識"),
        ("counting", "個数カウント"),
        ("caption", "日本語説明\n(完全一致)"),
        ("spatial", "空間・関係"),
        ("yesno", "存在判定\n(Yes/No)"),
        ("overall_5tasks", "5タスク総合"),
        ("zeroshot_combo", "Zero-Shot\n(紫の星等)"),
    ]
    x = np.arange(len(tasks))
    w = 0.26
    v_b = [blind[k] for k, _ in tasks]
    v_1 = [s1[k] for k, _ in tasks]
    v_2 = [s2[k] for k, _ in tasks]

    b0 = ax1.bar(x - w, v_b, width=w, label="① Blind LLM (目隠し・画像なし)", color=C_GRAY, alpha=0.85)
    b1 = ax1.bar(x, v_1, width=w, label="② Stage 1 (ViT凍結 + MLP接続)", color=C_BLUE, alpha=0.90)
    b2 = ax1.bar(x + w, v_2, width=w, label="③ Stage 2 (End-to-End 統合学習)", color=C_TEAL)

    for bars_g in (b0, b1, b2):
        for bar in bars_g:
            h = bar.get_height()
            if h >= 1.0 or bar in b2:
                ax1.text(bar.get_x() + bar.get_width() / 2.0, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C_NAVY)

    ax1.axvline(5.5, color=C_PURPLE, linestyle="--", linewidth=1.1, alpha=0.7)
    ax1.set_title("(A) 未知画像 5大視覚タスク ＋ Zero-Shot未知組合せ 正答率比較", fontsize=11.2, fontweight="bold", color=C_NAVY, pad=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in tasks], fontsize=8.3)
    ax1.set_ylabel("厳密完全一致 正答率 (%)", fontsize=9.6, color=C_NAVY)
    ax1.set_ylim(0, 118)
    ax1.legend(loc="upper right", fontsize=7.8, framealpha=0.94)

    # ----------------------------------------------------------
    # Panel B: Stage 0 Mini-CLIP 検索精度 & パッチ幾何属性 立ち上がり
    # ----------------------------------------------------------
    ax2 = fig.add_subplot(outer[0, 1])
    style_ax(ax2)
    steps_c = [r["step"] for r in clip_h]
    r1 = [r["r_at_1"] for r in clip_h]
    r5 = [r["r_at_5"] for r in clip_h]
    pcol = [r["patch_color_acc"] for r in clip_h]
    pshp = [r["patch_shape_acc"] for r in clip_h]

    ax2.plot(steps_c, r5, label="未知128枚 検索 R@5 (100.0%)", color=C_TEAL, marker="s", linewidth=2.4)
    ax2.plot(steps_c, r1, label="未知128枚 検索 R@1 (91.4%)", color=C_BLUE, marker="o", linewidth=2.4)
    ax2.plot(steps_c, pcol, label="パッチ色認識 (95.1%)", color=C_AMBER, linestyle="--", marker="^", linewidth=2.0)
    ax2.plot(steps_c, pshp, label="パッチ形認識 (92.7%)", color=C_PURPLE, linestyle="-.", marker="D", linewidth=2.2)

    ax2.annotate("R@1: 91.4%\nR@5: 100%", xy=(steps_c[-1], r1[-1]), xytext=(405, 58),
                 fontsize=8.3, fontweight="bold", color=C_BLUE,
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.1))
    ax2.annotate("形状認識が220歩以降で急覚醒!\n(21% -> 92.7%)", xy=(330, 66.8), xytext=(125, 42),
                 fontsize=8.2, fontweight="bold", color=C_PURPLE,
                 arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=1.1))

    ax2.set_title("(B) Stage 0 視覚事前学習 (Mini-CLIP + パッチ属性 / 25.1秒)", fontsize=11.2, fontweight="bold", color=C_NAVY, pad=10)
    ax2.set_xlabel("Stage 0 学習ステップ", fontsize=9.6, color=C_NAVY)
    ax2.set_ylabel("未知検証精度 (%)", fontsize=9.6, color=C_NAVY)
    ax2.set_ylim(-2, 109)
    ax2.legend(loc="lower right", fontsize=8.0, framealpha=0.94)

    # ----------------------------------------------------------
    # Panel C: 実際の未知 64x64 RGB 画像 × 自作 Mini-LLaVA 日本語回答ギャラリー
    # ----------------------------------------------------------
    gs_c = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=outer[1, 0], hspace=0.52, wspace=0.14)
    # パネルC外枠タイトル用ダミー軸
    ax_c_title = fig.add_subplot(outer[1, 0])
    ax_c_title.axis("off")
    ax_c_title.set_title("(C) 未知画像 64x64 に対する自作 Mini-LLaVA の実生成VQAギャラリー", fontsize=11.2, fontweight="bold", color=C_NAVY, pad=22)

    tag_map = {
        "counting": "個数カウント [正解]",
        "spatial": "空間・関係推論 [正解]",
        "caption": "日本語完全説明 [正解]",
        "zeroshot_combo": "Zero-Shot初見「紫の星」[成功!]",
    }
    for idx_g, sample in enumerate(gallery[:4]):
        sub = fig.add_subplot(gs_c[idx_g // 2, idx_g % 2])
        rgb = chw_to_hwc_rgb(sample["img"])
        sub.imshow(rgb, interpolation="nearest")
        sub.set_xticks([]); sub.set_yticks([])
        border_col = C_PURPLE if sample["task"] == "zeroshot_combo" else C_TEAL
        for sp in sub.spines.values():
            sp.set_edgecolor(border_col)
            sp.set_linewidth(2.0)
        q_short = sample["q"].replace("この画像の", "").replace("この画像には", "")
        a_short = sample["pred"]
        if len(a_short) > 22:
            a_short = a_short[:21] + "\n" + a_short[21:]
        sub.set_title(tag_map.get(sample["task"], sample["task"]), fontsize=8.4, fontweight="bold", color=border_col, pad=4)
        sub.set_xlabel(f"Q: {q_short}\nA: {a_short}", fontsize=7.6, color=C_NAVY, labelpad=4)

    # ----------------------------------------------------------
    # Panel D: クロスモーダル視線ヒートマップ (Where is Mini-LLaVA Looking?)
    # ----------------------------------------------------------
    gs_d = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1, 1], wspace=0.14)
    ax_d_title = fig.add_subplot(outer[1, 1])
    ax_d_title.axis("off")
    ax_d_title.set_title("(D) クロスモーダル視線ヒートマップ（質問に応じてAIの視線が移動!）", fontsize=11.2, fontweight="bold", color=C_NAVY, pad=14)

    gaze_rgb = chw_to_hwc_rgb(gaze["img"])
    for k_idx, (q_txt, ans_txt, mp, pct_lbl) in enumerate([
        ("Q1: 左上の図形の色と形は？", f"A: {gaze['ans1']} (左上集中 {gaze['q1_tl_pct']}%)", np.array(gaze["map1"]), "左上象限へ視線ロック!"),
        ("Q2: 右下の図形の色と形は？", f"A: {gaze['ans2']} (右下集中 {gaze['q2_br_pct']}%)", np.array(gaze["map2"]), "右下象限へ視線シフト!"),
    ]):
        sub = fig.add_subplot(gs_d[0, k_idx])
        sub.imshow(gaze_rgb, extent=(0, 8, 8, 0), interpolation="nearest")
        # 8x8 Attention マップを滑らかにオーバーレイ
        mp_norm = (mp - mp.min()) / max(mp.max() - mp.min(), 1e-8)
        sub.imshow(mp_norm, extent=(0, 8, 8, 0), cmap="inferno", alpha=0.52, interpolation="bilinear")
        sub.axhline(4, color="white", linestyle="--", linewidth=0.9, alpha=0.7)
        sub.axvline(4, color="white", linestyle="--", linewidth=0.9, alpha=0.7)
        sub.set_xticks([]); sub.set_yticks([])
        sub.set_title(f"{q_txt}\n{pct_lbl}", fontsize=8.8, fontweight="bold", color=C_NAVY, pad=6)
        sub.set_xlabel(ans_txt, fontsize=8.6, fontweight="bold", color=C_TEAL, labelpad=6)

    fig.suptitle(
        "実験L：画像が見える自作ミニVLM「Mini-LLaVA (5.15M)」フルスクラッチ実証（RTX 4070 Ti）\n"
        "Mini-ViT (Early-Conv + 64視覚トークン) + 2層MLP Projector + Mini-Llama3 — 認識100%・説明98.8%・視線可視化",
        fontsize=13.2, fontweight="bold", color=C_NAVY, y=0.975,
    )

    out_fig = FIG_DIR / "fig12_mini_llava_vlm.png"
    fig.savefig(out_fig, dpi=180)
    plt.close(fig)
    shutil.copy2(out_fig, ARTIFACT_DIR / "fig12_mini_llava_vlm.png")
    print(f"✅ Figure 12 保存完了: {out_fig}")


if __name__ == "__main__":
    main()

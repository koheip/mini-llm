"""
Figure 15 生成スクリプト：実験O（フルスクラッチ Mini-DiT：Rectified Flow Matching vs DDPM）
  dit_flow_results.json と dit_flow_gallery.npz を読み込み、4パネル論文品質図版
  figures/fig15_mini_dit_flow.png を生成する。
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


def to_rgb01(chw: np.ndarray) -> np.ndarray:
    return np.clip((chw.transpose(1, 2, 0) + 1.0) * 0.5, 0.0, 1.0)


def main():
    base_dir = Path(__file__).parent
    data = json.loads((base_dir / "dit_flow_results.json").read_text(encoding="utf-8"))
    gal = np.load(base_dir / "dit_flow_gallery.npz")

    fig = plt.figure(figsize=(16.8, 11.6), dpi=180, facecolor="#F8FAFC")
    outer = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.22, left=0.055, right=0.975, top=0.892, bottom=0.052)

    fig.suptitle(
        "実験O：生成系マルチモーダル「Mini-DiT（Diffusion Transformer ＋ Rectified Flow Matching）」",
        fontsize=17,
        fontweight="bold",
        color="#0F172A",
        y=0.962,
    )
    fig.text(
        0.5,
        0.927,
        f"SD3/Flux/Sora 方式 adaLN-Zero DiT + Cross-Attention ({data['params']/1e6:.2f}M, 64×64 RGB) × 実験L Mini-LLaVA 閉ループ再読解 ＆ Zero-Shot 組合せ生成",
        ha="center",
        fontsize=10.4,
        color="#475569",
    )

    # =========================================================================
    # Panel (A): ステップ効率比較 (K=2..32): Rectified Flow vs DDPM
    # =========================================================================
    ax_a = fig.add_subplot(outer[0, 0])
    ax_a.set_facecolor("#FFFFFF")
    sc_f = data["step_comparison"]["flow"]
    sc_d = data["step_comparison"]["ddpm"]
    ks = [r["steps"] for r in sc_f]
    xs = np.arange(len(ks))

    ax_a.plot(xs, [r["vlm_recognition_pct"] for r in sc_f], marker="o", linewidth=2.6, markersize=7, color="#2563EB", label="Rectified Flow — VLM図形認識率 (%)")
    ax_a.plot(xs, [r["vlm_caption_exact_pct"] for r in sc_f], marker="s", linestyle="--", linewidth=2.1, markersize=6, color="#0EA5E9", label="Rectified Flow — VLM完全説明一致 (%)")
    ax_a.plot(xs, [r["vlm_recognition_pct"] for r in sc_d], marker="^", linewidth=2.4, markersize=7, color="#DC2626", label="DDPM (DDIM) — VLM図形認識率 (%)")
    ax_a.plot(xs, [r["vlm_caption_exact_pct"] for r in sc_d], marker="x", linestyle=":", linewidth=2.0, markersize=6.5, color="#F87171", label="DDPM (DDIM) — VLM完全説明一致 (%)")

    for i, (rf, rd) in enumerate(zip(sc_f, sc_d)):
        ax_a.text(i, rf["vlm_recognition_pct"] + 1.3, f"{rf['vlm_recognition_pct']:.1f}%", ha="center", fontsize=8.2, fontweight="bold", color="#1D4ED8")
        if i in (1, 3, 4):
            ax_a.text(i, rd["vlm_recognition_pct"] - 2.9, f"{rd['vlm_recognition_pct']:.1f}%", ha="center", fontsize=8.0, fontweight="bold", color="#B91C1C")

    ax_a.annotate(
        "直線軌道の威力:\nK=4 (2.3ms) で既に 27.7%\nDDPM (K=32: 8.4%) を 3.9倍圧倒!",
        xy=(1, 27.7),
        xytext=(0.15, 36.5),
        arrowprops=dict(arrowstyle="->", color="#2563EB", lw=1.3),
        fontsize=8.2,
        fontweight="bold",
        color="#1E40AF",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#DBEAFE", edgecolor="#3B82F6", lw=0.9),
    )

    ax_a.set_xticks(xs)
    ax_a.set_xticklabels([f"K={k}\n({sc_f[i]['ms_per_img']:.1f}ms)" for i, k in enumerate(ks)], fontsize=8.8, color="#1E293B")
    ax_a.set_ylim(-2, 46)
    ax_a.set_xlabel("推論ステップ数 K（括弧内は Flow 1枚あたり生成時間）", fontsize=9.5, color="#334155")
    ax_a.set_ylabel("実験L Mini-LLaVA 閉ループ認識率 (%)", fontsize=9.8, color="#334155")
    ax_a.set_title("(A) ISO-Param (~5.0M) 対決：Rectified Flow Matching vs DDPM", fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)
    ax_a.grid(True, linestyle="--", alpha=0.38, color="#CBD5E1")
    ax_a.legend(loc="upper right", fontsize=7.9, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    for sp in ("top", "right"):
        ax_a.spines[sp].set_visible(False)

    # =========================================================================
    # Panel (B): CFG スケール用量反応 (w=1.0..7.0) ＆ 飽和クリップ率
    # =========================================================================
    ax_b = fig.add_subplot(outer[0, 1])
    ax_b.set_facecolor("#FFFFFF")
    cfg_r = data["cfg_ablation"]
    ws = [r["cfg_scale"] for r in cfg_r]
    bx = np.arange(len(ws))

    l1 = ax_b.plot(bx, [r["vlm_recognition_pct"] for r in cfg_r], marker="o", linewidth=2.6, markersize=7, color="#7C3AED", label="Mini-LLaVA 図形認識率 (%)")
    l2 = ax_b.plot(bx, [r["vlm_caption_exact_pct"] for r in cfg_r], marker="s", linestyle="--", linewidth=2.1, markersize=6, color="#10B981", label="Mini-LLaVA 完全説明一致 (%)")
    ax_b.set_ylabel("閉ループ一致率 (%)", fontsize=9.8, color="#334155")
    ax_b.set_ylim(0, 46)

    ax_b2 = ax_b.twinx()
    bars = ax_b2.bar(bx, [r["clip_saturation_pct"] for r in cfg_r], width=0.34, alpha=0.28, color="#EF4444", label="過飽和クリップ率 (%) [右軸]")
    ax_b2.set_ylabel("過飽和クリップ画素率 (%)", fontsize=9.5, color="#B91C1C")
    ax_b2.set_ylim(0, 24)
    ax_b2.spines["top"].set_visible(False)

    for i, r in enumerate(cfg_r):
        ax_b.text(i, r["vlm_recognition_pct"] + 1.4, f"{r['vlm_recognition_pct']:.1f}%", ha="center", fontsize=8.3, fontweight="bold", color="#6D28D9")
        if i < len(cfg_r) - 1:
            ax_b2.text(i, r["clip_saturation_pct"] + 0.5, f"{r['clip_saturation_pct']:.1f}%", ha="center", fontsize=7.8, color="#B91C1C")
        else:
            ax_b2.text(i, r["clip_saturation_pct"] - 1.5, f"{r['clip_saturation_pct']:.1f}%", ha="center", fontsize=8.0, fontweight="bold", color="#991B1B")

    ax_b.axvspan(2.55, 3.45, color="#F3E8FF", alpha=0.55)
    ax_b.text(3.0, 41.5, "最適 CFG 帯\n(w=4.5: 36.1%)", ha="center", fontsize=8.2, fontweight="bold", color="#6D28D9")
    ax_b.text(3.75, 29.5, "w=7.0 で過飽和急増\n(15.5% クリップ)", ha="right", fontsize=7.9, fontweight="bold", color="#B91C1C")

    ax_b.set_xticks(bx)
    ax_b.set_xticklabels([f"w={w:.1f}" for w in ws], fontsize=9.2, color="#1E293B")
    ax_b.set_xlabel("Classifier-Free Guidance (CFG) スケール w（Mini-DiT-Flow, K=16）", fontsize=9.5, color="#334155")
    ax_b.set_title("(B) CFG 用量反応：条件忠実度向上 (16.9%→36.1%) vs 過飽和トレードオフ", fontsize=11.1, fontweight="bold", color="#0F172A", pad=10)
    ax_b.grid(True, linestyle="--", alpha=0.35, color="#CBD5E1")
    lines = l1 + l2 + [bars]
    labels = [x.get_label() for x in lines]
    ax_b.legend(lines, labels, loc="upper left", fontsize=7.9, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    ax_b.spines["top"].set_visible(False)

    # =========================================================================
    # Panel (C): 砂嵐ノイズからの結晶化フィルムストリップ ＋ Flow vs DDPM K=4 視覚対決
    # =========================================================================
    sub_c = outer[1, 0].subgridspec(2, 6, hspace=0.45, wspace=0.10, height_ratios=[1.0, 1.0])
    # タイトル用ダミー軸
    ax_c_title = fig.add_subplot(outer[1, 0])
    ax_c_title.axis("off")
    ax_c_title.set_title("(C) 砂嵐ノイズ → 日本語プロンプト画像結晶化 ＆ K=4 視覚対決（同一ノイズ）", fontsize=11.1, fontweight="bold", color="#0F172A", pad=26)

    fs_steps = gal["filmstrip_steps"]
    fs_imgs = gal["filmstrip_imgs"]
    for i in range(6):
        ax = fig.add_subplot(sub_c[0, i])
        ax.imshow(to_rgb01(fs_imgs[i]), interpolation="nearest")
        ax.set_title(f"t={fs_steps[i]}/16", fontsize=8.4, fontweight="bold", color="#1E293B", pad=3)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#2563EB" if i == 5 else "#CBD5E1")
            sp.set_linewidth(2.0 if i == 5 else 0.9)

    # 下段: Flow K=4 (#1,#2) vs DDPM K=4 (#1,#2) + 解説テキスト
    comp_imgs = [
        (gal["demo_flow_k4"][0], "Flow K=4\n(左上赤丸/右下青星)", "#2563EB"),
        (gal["demo_ddpm_k4"][0], "DDPM K=4\n(同一初期ノイズ)", "#DC2626"),
        (gal["demo_flow_k4"][1], "Flow K=4\n(黒背景・3図形)", "#2563EB"),
        (gal["demo_ddpm_k4"][1], "DDPM K=4\n(同一初期ノイズ)", "#DC2626"),
    ]
    for i, (im, lbl, ec) in enumerate(comp_imgs):
        ax = fig.add_subplot(sub_c[1, i])
        ax.imshow(to_rgb01(im), interpolation="nearest")
        ax.set_title(lbl, fontsize=7.6, fontweight="bold", color=ec, pad=3)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(ec); sp.set_linewidth(1.8)

    ax_note = fig.add_subplot(sub_c[1, 4:6])
    ax_note.axis("off")
    ax_note.text(
        0.04,
        0.50,
        "★ 同一 5.0M DiT・同一ノイズ:\n"
        "・Rectified Flow (SD3/Flux方式) は\n"
        "  直線速度場のため K=4 (2.3ms) で\n"
        "  背景・色・配置を即座に結晶化！\n"
        "・DDPM は曲線軌道のため K=4 で\n"
        "  まだ灰色ノイズが残存。",
        va="center",
        ha="left",
        fontsize=7.9,
        color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#EFF6FF", edgecolor="#93C5FD", lw=1.0),
    )

    # =========================================================================
    # Panel (D): 多図形 (2〜4個) ＋ Zero-Shot 未知組合せ (紫の星 / 緑の十字) ギャラリー
    # =========================================================================
    sub_d = outer[1, 1].subgridspec(2, 3, hspace=0.54, wspace=0.14)
    ax_d_title = fig.add_subplot(outer[1, 1])
    ax_d_title.axis("off")
    ax_d_title.set_title("(D) 日本語プロンプト生成ギャラリー ＆ Zero-Shot 未知組合せ（学習0回）", fontsize=11.1, fontweight="bold", color="#0F172A", pad=26)

    demo_imgs = gal["demo_flow_k16"]
    card_specs = [
        ("① 2図形 (白背景)\n左上:赤丸 / 右下:青星", "VLM読解: 白・左上赤丸・右下青・計2個", "#10B981"),
        ("② 3図形 (黒背景)\n左上緑菱・右上黄三・右下青十", "VLM読解: 黒・緑菱・黄三・青・計3個", "#10B981"),
        ("③ 4図形 (灰背景)\n赤四・緑丸・青三・橙星", "VLM読解: 灰・全4色＆4位置一致!", "#10B981"),
        ("④ Zero-Shot [学習0回!]\n白背景・中央に「紫の星」", "色100%・中央一致 (形は未知ゆらぎ)", "#9333EA"),
        ("⑤ Zero-Shot [学習0回!]\n黒背景・中央に「緑の十字」", "色100%・中央一致 (Pixel色 100%!)", "#9333EA"),
        ("⑥ Double Zero-Shot!\n左上「紫の星」＋右下「緑の十字」", "両未知色を正配置 (VLM側も組合せ錯覚)", "#9333EA"),
    ]
    for idx_g, (t_top, t_bot, ec) in enumerate(card_specs):
        r_i, c_i = divmod(idx_g, 3)
        ax = fig.add_subplot(sub_d[r_i, c_i])
        ax.imshow(to_rgb01(demo_imgs[idx_g]), interpolation="nearest")
        ax.set_title(t_top, fontsize=7.6, fontweight="bold", color="#0F172A", pad=3)
        ax.set_xlabel(t_bot, fontsize=6.9, color=ec, fontweight="bold", labelpad=3)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(ec); sp.set_linewidth(1.8)

    out_path = base_dir / "figures" / "fig15_mini_dit_flow.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)

    art_path = Path(r"C:\Users\kohei\.gemini\antigravity\brain\872c6200-08e3-49d9-a03e-125c8b0d4274\fig15_mini_dit_flow.png")
    shutil.copy2(out_path, art_path)
    print(f"Saved: {out_path} ({out_path.stat().st_size:,} bytes)")
    print(f"Copied: {art_path}")


if __name__ == "__main__":
    main()

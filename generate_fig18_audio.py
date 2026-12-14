"""
Generate Figure 18 (Experiment R: Mini-Audio Multimodal AI — RVQ Codec, Noise-Robust ASR, Controllable TTS & Spectrograms)
Outputs:
  - figures/fig18_mini_audio_rvq.png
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
    data = json.loads((BASE_DIR / "mini_audio_results.json").read_text(encoding="utf-8"))
    gal = np.load(BASE_DIR / "mini_audio_gallery.npz")

    fig = plt.figure(figsize=(15.6, 10.6), dpi=160, facecolor="#ffffff")
    gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.28, left=0.06, right=0.94, top=0.89, bottom=0.07)

    fig.suptitle(
        "図18：実験R ミニ音声マルチモーダル AI「Mini-Audio」（2.77M・RVQ 音声トークン化 ＋ 聴く＆鳴らす）",
        fontsize=15.5,
        fontweight="bold",
        y=0.965,
        color="#111827",
    )
    fig.text(
        0.5,
        0.928,
        "8kHz 日本語フォルマント音声（8単語×3声質×3抑揚=72組合せ）｜ デノイジングRVQ・耐雑音ASR・閉ループTTS＆実WAV生成",
        ha="center",
        fontsize=11,
        color="#4b5563",
    )

    # ==========================================================
    # Panel A: RVQ Rate-Distortion Curve (1L vs 2L vs 4L vs 8L)
    # ==========================================================
    ax1 = fig.add_subplot(gs[0, 0])
    rd = data["rvq_rate_distortion"]
    lvls = [f"{r['n_levels']}層\n({r['bitrate_kbps']:.2f}kbps)" for r in rd]
    snrs = [r["val_snr_db"] for r in rd]
    l1s = [r["val_l1"] for r in rd]
    x1 = np.arange(len(rd))

    bars1 = ax1.bar(x1 - 0.16, snrs, 0.34, color=["#94a3b8", "#60a5fa", "#10b981", "#059669"], edgecolor="#1f2937", linewidth=0.7, label="復元 Spec SNR (dB)")
    for b, v in zip(bars1, snrs):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v:.2f} dB", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    ax1_r = ax1.twinx()
    ax1_r.plot(x1 + 0.16, l1s, "o-", color="#dc2626", lw=2.2, markersize=7.5, label="未知検証 L1誤差 (低いほど良)")
    for xi, v in zip(x1 + 0.16, l1s):
        ax1_r.text(xi, v + 0.0022, f"{v:.4f}", ha="center", va="bottom", fontsize=8.3, color="#b91c1c", fontweight="bold")

    ax1.set_xticks(x1)
    ax1.set_xticklabels(lvls, fontsize=9)
    ax1.set_ylim(0, 16.5)
    ax1_r.set_ylim(0.032, 0.078)
    ax1.set_ylabel("スペクトル復元 SNR (dB)", fontsize=10)
    ax1_r.set_ylabel("未知検証 L1 誤差", fontsize=9.5, color="#b91c1c")
    ax1.set_title("(A) RVQ 階層数 Rate-Distortion 曲線（全条件 Codebook利用率 100.0%）", fontsize=11, fontweight="bold", pad=8)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    h1, lb1 = ax1.get_legend_handles_labels()
    h2, lb2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, lb1 + lb2, loc="upper left", fontsize=8.2, frameon=True)

    # ==========================================================
    # Panel B: Noise-Robust Audio -> Text Understanding (ASR)
    # ==========================================================
    ax2 = fig.add_subplot(gs[0, 1])
    conds = ["clean", "snr_10db", "snr_5db", "snr_0db"]
    c_lbls = ["Clean\n(無雑音)", "SNR 10dB\n(軽雑音)", "SNR 5dB\n(中雑音)", "SNR 0dB\n(強雑音)"]
    cont_acc = [data["asr_noise_sweep"]["continuous_spec"][c]["exact_all_acc"] for c in conds]
    rvq_acc = [data["asr_noise_sweep"]["rvq_4l_discrete"][c]["exact_all_acc"] for c in conds]
    x2 = np.arange(len(conds))
    w = 0.34

    b_c = ax2.bar(x2 - w / 2, cont_acc, w, color="#3b82f6", edgecolor="#1f2937", linewidth=0.7, label="連続スペクトル ASR (129bin×32F)")
    b_r = ax2.bar(x2 + w / 2, rvq_acc, w, color="#10b981", edgecolor="#1f2937", linewidth=0.7, label="デノイジング 4層RVQ 離散トークン ASR (0.66kbps)")
    for bars in (b_c, b_r):
        for b in bars:
            v = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, v + 1.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax2.annotate(
        "0dB雑音でも81.9%維持!\n(Clean単独RVQ 23.3%比 +58.6pt)",
        xy=(3 + w / 2 - 0.12, rvq_acc[3] - 6.0),
        xytext=(0.85, 52),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.6, connectionstyle="arc3,rad=0.10"),
        fontsize=8.3,
        fontweight="bold",
        color="#047857",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#ecfdf5", edgecolor="#10b981"),
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(c_lbls, fontsize=9.2)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("3属性同時完全一致率（単語×声質×抑揚 %）", fontsize=9.5)
    ax2.set_title("(B) 聴くAI 耐雑音テスト（連続スペクトル vs 0.66kbps RVQ離散トークン）", fontsize=11, fontweight="bold", pad=8)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower left", fontsize=8.2, frameon=True)

    # ==========================================================
    # Panel C: Controllable TTS Closed-Loop Verification (Seen vs Zero-Shot)
    # ==========================================================
    ax3 = fig.add_subplot(gs[1, 0])
    seen = data["tts_closed_loop"]["seen_68_combos"]["by_cont_asr"]
    zs = data["tts_closed_loop"]["zeroshot_4_combos"]["by_cont_asr"]
    cats = ["単語\n(8種)", "声質ピッチ\n(3種)", "抑揚\n(3種)", "3属性全一致\n(完全制御)"]
    s_vals = [seen["word_acc"], seen["voice_acc"], seen["int_acc"], seen["exact_all_acc"]]
    z_vals = [zs["word_acc"], zs["voice_acc"], zs["int_acc"], zs["exact_all_acc"]]
    x3 = np.arange(len(cats))

    bs = ax3.bar(x3 - w / 2, s_vals, w, color="#f59e0b", edgecolor="#1f2937", linewidth=0.7, label="既知 68組合せ TTS (閉ループASR判定)")
    bz = ax3.bar(x3 + w / 2, z_vals, w, color="#a855f7", edgecolor="#1f2937", linewidth=0.7, label="Zero-Shot 未知4組合せ TTS (学習0回!)")
    for bars in (bs, bz):
        for b in bars:
            v = b.get_height()
            ax3.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    ax3.set_xticks(x3)
    ax3.set_xticklabels(cats, fontsize=9.5)
    ax3.set_ylim(0, 130)
    ax3.set_ylabel("閉ループ音声認識一致率 (%)", fontsize=10)
    ax3.set_title("(C) 話すAI（Text→RVQトークンTTS）閉ループ採点 ＆ Zero-Shot制御性", fontsize=11, fontweight="bold", pad=8)
    ax3.grid(axis="y", linestyle="--", alpha=0.35)
    ax3.legend(loc="upper right", fontsize=8.3, frameon=True)

    # ==========================================================
    # Panel D: Spectrogram Comparison (Real vs RVQ-4L vs TTS Zero-Shot)
    # ==========================================================
    ax4_outer = fig.add_subplot(gs[1, 1])
    ax4_outer.set_axis_off()
    ax4_outer.set_title(
        "(D) スペクトログラム比較：Zero-Shot「あおい（高い声・上昇調）」(実WAV保存済)",
        fontsize=10.8,
        fontweight="bold",
        y=1.13,
    )

    sub_gs = gs[1, 1].subgridspec(1, 3, wspace=0.14)
    specs_plot = [
        ("① 真の合成音声\n(Ground Truth)", gal["real_spec"]),
        ("② RVQ 4層復元\n(0.66 kbps 離散)", gal["rvq_spec"]),
        ("③ 自作TTS生成\n(Zero-Shot 64トークン)", gal["tts_zs_spec"]),
    ]
    for idx, (stitle, sp) in enumerate(specs_plot):
        ax_s = fig.add_subplot(sub_gs[0, idx])
        # Show 0..3.2 kHz (bins 0..104) where Japanese speech formants live clearly
        ax_s.imshow(sp[:104, :], origin="lower", aspect="auto", cmap="magma", vmin=0.0, vmax=0.95)
        ax_s.set_title(stitle, fontsize=9, fontweight="bold", pad=4)
        ax_s.set_xlabel("時間 (0.64s)", fontsize=8)
        if idx == 0:
            ax_s.set_ylabel("周波数 (kHz)", fontsize=8.5)
            ax_s.set_yticks([0, 32, 64, 96])
            ax_s.set_yticklabels(["0", "1.0", "2.0", "3.0"], fontsize=8)
        else:
            ax_s.set_yticks([])
        ax_s.set_xticks([0, 16, 31])
        ax_s.set_xticklabels(["0", "0.3", "0.6"], fontsize=7.5)

    out_path = BASE_DIR / "figures" / "fig18_mini_audio_rvq.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    shutil.copy2(out_path, ART_DIR / "fig18_mini_audio_rvq.png")
    print(f"Saved Figure 18: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()

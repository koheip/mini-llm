"""
Generate Figure 19: Multi-Seed Statistical Reproducibility (3 Independent Seeds: 42, 123, 777)
Reads `multi_seed_results.json` and writes `figures/fig19_multi_seed_stats.png`.
"""

import json
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    base_dir = Path(__file__).parent
    data = json.loads((base_dir / "multi_seed_results.json").read_text(encoding="utf-8"))
    seeds = data["seeds"]

    plt.rcParams["font.family"] = ["Meiryo", "Yu Gothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.6), dpi=200)
    fig.patch.set_facecolor("#FFFFFF")

    seed_colors = ["#1D4ED8", "#059669", "#D97706"]
    seed_offsets = [-0.11, 0.0, 0.11]

    # ------------------------------------------------------------------
    # Panel A: Experiment A — Knowledge Distillation (Val PPL, lower=better)
    # ------------------------------------------------------------------
    t1_agg = data["track1_distillation"]["aggregate"]
    t1_runs = data["track1_distillation"]["per_seed"]

    labels_a = ["Teacher\n(5.4M)", "Student Baseline\n(0.27M CE)", "Student KD-Fwd\n(0.27M, T=1.0)"]
    means_a = [
        t1_agg["teacher_val_ppl"]["mean"],
        t1_agg["baseline_val_ppl"]["mean"],
        t1_agg["kd_val_ppl"]["mean"],
    ]
    stds_a = [
        t1_agg["teacher_val_ppl"]["std"],
        t1_agg["baseline_val_ppl"]["std"],
        t1_agg["kd_val_ppl"]["std"],
    ]
    bar_colors = ["#475569", "#94A3B8", "#2563EB"]
    x_pos = np.arange(len(labels_a))

    bars = ax1.bar(
        x_pos, means_a, yerr=stds_a, capsize=6, width=0.52,
        color=bar_colors, edgecolor="#0F172A", linewidth=1.0, alpha=0.88,
        error_kw={"elinewidth": 1.6, "ecolor": "#0F172A"},
        zorder=3,
    )

    # Individual seed scatter overlay
    keys_a = ["teacher", "student_baseline", "student_kd_fwd_t1"]
    for s_idx, run in enumerate(t1_runs):
        ys = [run[k]["val_ppl"] for k in keys_a]
        xs = x_pos + seed_offsets[s_idx]
        ax1.scatter(
            xs, ys, s=46, color=seed_colors[s_idx], edgecolor="#FFFFFF",
            linewidth=0.9, zorder=5, label=f"Seed {run['seed']}",
        )

    ymin_a = min(means_a) - 1.5
    ymax_a = max(means_a) + 2.2
    ax1.set_ylim(ymin_a, ymax_a)
    for xi, m, sd in zip(x_pos, means_a, stds_a):
        ax1.text(
            xi, m + sd + 0.28, f"{m:.2f} +/- {sd:.2f}",
            ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#0F172A",
        )

    dppl = t1_agg["delta_ppl_reduction"]
    rec = t1_agg["gap_recovery_pct"]
    wins1 = f"{t1_agg['kd_win_count']}/{t1_agg['total_seeds']} seeds"
    ax1.text(
        0.03, 0.96,
        f"KD Win Rate: {wins1}\n"
        f"PPL Reduction: -{dppl['mean']:.2f} +/- {dppl['std']:.2f}\n"
        f"Gap Recovery: {rec['mean']:.1f}% +/- {rec['std']:.1f}%",
        transform=ax1.transAxes, va="top", ha="left", fontsize=9.2,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#EFF6FF", edgecolor="#2563EB", linewidth=1.1),
        color="#1E3A8A",
    )

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(labels_a, fontsize=10, fontweight="bold")
    ax1.set_ylabel("Held-Out Validation Perplexity (Lower = Better)", fontsize=10, fontweight="bold")
    ax1.set_title("(A) Exp A: White-Box Knowledge Distillation\n(Aozora Soseki, 3 Independent Seeds)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", fontsize=8.5, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel B: Experiment R — Clean-Only vs Denoising 4L RVQ Noise Sweep
    # ------------------------------------------------------------------
    t2_agg = data["track2_audio_rvq"]["aggregate"]
    t2_runs = data["track2_audio_rvq"]["per_seed"]

    conds = ["asr_clean", "asr_10db", "asr_5db", "asr_0db"]
    raw_keys = ["clean", "snr_10db", "snr_5db", "snr_0db"]
    cond_labels = ["Clean", "10 dB", "5 dB", "0 dB\n(Severe Noise)"]
    x_b = np.arange(len(conds))

    c_means = np.array([t2_agg["clean_only"][c]["mean"] for c in conds])
    c_stds = np.array([t2_agg["clean_only"][c]["std"] for c in conds])
    d_means = np.array([t2_agg["denoising"][c]["mean"] for c in conds])
    d_stds = np.array([t2_agg["denoising"][c]["std"] for c in conds])

    ax2.plot(x_b, d_means, "-o", color="#059669", linewidth=2.4, markersize=7, label="Denoising 4L RVQ (mean +/- std)", zorder=4)
    ax2.fill_between(x_b, d_means - d_stds, np.minimum(100.0, d_means + d_stds), color="#059669", alpha=0.16, zorder=2)

    ax2.plot(x_b, c_means, "--s", color="#DC2626", linewidth=2.2, markersize=6.5, label="Clean-Only 4L RVQ (mean +/- std)", zorder=4)
    ax2.fill_between(x_b, np.maximum(0.0, c_means - c_stds), c_means + c_stds, color="#DC2626", alpha=0.14, zorder=2)

    # Overlay individual seed dots slightly jittered
    for s_idx, run in enumerate(t2_runs):
        jit = (s_idx - 1) * 0.06
        ax2.scatter(
            x_b + jit,
            [run["denoising_rvq"]["asr"][rk] for rk in raw_keys],
            s=28, color="#047857", alpha=0.75, zorder=5,
        )
        ax2.scatter(
            x_b + jit,
            [run["clean_only_rvq"]["asr"][rk] for rk in raw_keys],
            s=28, color="#B91C1C", alpha=0.75, zorder=5,
        )

    # Value labels at key points (Clean, 5dB, 0dB) with clean separation
    for idx_pt in [0, 2, 3]:
        ax2.annotate(
            f"{d_means[idx_pt]:.1f}+/-{d_stds[idx_pt]:.1f}%",
            xy=(x_b[idx_pt], d_means[idx_pt]),
            xytext=(0, 12),
            textcoords="offset points",
            ha="center", fontsize=8.8, fontweight="bold", color="#065F46",
        )
        ax2.annotate(
            f"{c_means[idx_pt]:.1f}+/-{c_stds[idx_pt]:.1f}%",
            xy=(x_b[idx_pt], c_means[idx_pt]),
            xytext=(0, -21 if idx_pt != 0 else -18),
            textcoords="offset points",
            ha="center", fontsize=8.8, fontweight="bold", color="#991B1B",
        )

    g0 = t2_agg["gain_0db_pt"]
    wins2 = f"{t2_agg['denoising_win_count']}/{t2_agg['total_seeds']} seeds"
    ax2.text(
        0.03, 0.06,
        f"0 dB Win Rate: {wins2}\n"
        f"0 dB ASR Gain: +{g0['mean']:.1f} +/- {g0['std']:.1f} pt\n"
        f"Codebook Util: {t2_agg['denoising']['codebook_util_pct']['mean']:.1f}% +/- {t2_agg['denoising']['codebook_util_pct']['std']:.1f}%",
        transform=ax2.transAxes, va="bottom", ha="left", fontsize=9.2,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#ECFDF5", edgecolor="#059669", linewidth=1.1),
        color="#064E3B",
    )

    ax2.set_xticks(x_b)
    ax2.set_xticklabels(cond_labels, fontsize=10, fontweight="bold")
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Exact-All ASR Accuracy (% : Word + Voice + Intonation)", fontsize=9.8, fontweight="bold")
    ax2.set_title("(B) Exp R: Denoising vs Clean-Only 4L RVQ Audio ASR\n(8kHz Formant Japanese Speech, 3 Independent Seeds)", fontsize=11.5, fontweight="bold", pad=10)
    ax2.grid(True, linestyle="--", alpha=0.4, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower left", bbox_to_anchor=(0.02, 0.29), fontsize=8.8, framealpha=0.92)

    fig.suptitle(
        "Figure 19: Multi-Seed Statistical Reproducibility Across Flagship Pillars (Seeds = 42, 123, 777 | RTX 4070 Ti)",
        fontsize=13, fontweight="bold", y=0.99, color="#0F172A",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    out_path = base_dir / "figures" / "fig19_multi_seed_stats.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved Figure 19 -> {out_path}")


if __name__ == "__main__":
    main()

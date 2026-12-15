"""
Generate Figure 21: External Japanese Benchmarks & Tokenizer-Agnostic Fair BPC
(Mini-Llama3-125M Base / SFT vs Public Baseline rinna/japanese-gpt2-small ~110M)

Reads:
  - runs_125m_logs/external_benchmark_125m.json
Writes:
  - figures/fig21_external_benchmarks_125m.png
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
    data = json.loads((base_dir / "runs_125m_logs" / "external_benchmark_125m.json").read_text(encoding="utf-8"))
    models = data["models"]

    keys = [
        "Mini-Llama3-125M Base (2.5B FineWeb-2)",
        "Mini-Llama3-125M SFT (Dolly-15k-ja)",
        "rinna/japanese-gpt2-small",
    ]
    short_labels = [
        "Mini-Llama3-125M\nBase (2.5B FW2)",
        "Mini-Llama3-125M\nSFT (Dolly-15k-ja)",
        "rinna/gpt2-small\n(~110M Public Ref)",
    ]

    plt.rcParams["font.family"] = ["Meiryo", "Yu Gothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.5), dpi=200)
    fig.patch.set_facecolor("#FFFFFF")

    # ------------------------------------------------------------------
    # Panel A: JGLUE JCommonsenseQA (1,119 5-choice questions, 0-shot)
    # ------------------------------------------------------------------
    x = np.arange(len(keys))
    w = 0.34
    raw_acc = [models[k]["jcommonsenseqa"]["acc_raw_pct"] for k in keys]
    norm_acc = [models[k]["jcommonsenseqa"]["acc_byte_norm_pct"] for k in keys]

    ax1.bar(x - w / 2, raw_acc, width=w, color="#60A5FA", edgecolor="#1E3A8A", linewidth=0.9, label="Raw Log-Likelihood", zorder=3)
    ax1.bar(x + w / 2, norm_acc, width=w, color="#1D4ED8", edgecolor="#0F172A", linewidth=0.9, label="Byte-Norm Log-Likelihood", zorder=3)
    ax1.axhline(20.0, color="#DC2626", linestyle="--", linewidth=1.6, label="Random Baseline (20.0%)", zorder=4)

    ymax_a = max(max(raw_acc), max(norm_acc), 25.0) + 19.0
    ax1.set_ylim(0, ymax_a)
    for xi, r, n in zip(x, raw_acc, norm_acc):
        ax1.text(xi - w / 2, r + 0.8, f"{r:.1f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#1E3A8A")
        ax1.text(xi + w / 2, n + 0.8, f"{n:.1f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#0F172A")

    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("0-Shot 5-Choice Accuracy (%, Higher = Better)", fontsize=9.8, fontweight="bold")
    ax1.set_title("(A) JGLUE JCommonsenseQA (1,119 Validation Questions)", fontsize=11.3, fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", fontsize=8.6, framealpha=0.94)

    # ------------------------------------------------------------------
    # Panel B: Tokenizer-Agnostic Fair BPC (Lower = Better)
    # ------------------------------------------------------------------
    bpc_mod = [models[k]["heldout_dolly_modern_ja"]["bpc"] for k in keys]
    bpc_lit = [models[k]["heldout_aozora_literary_ja"]["bpc"] for k in keys]
    unk_mod = [models[k]["heldout_dolly_modern_ja"]["unk_pct"] for k in keys]

    ax2.bar(x - w / 2, bpc_mod, width=w, color="#10B981", edgecolor="#064E3B", linewidth=0.9, label="Modern Ja (Dolly Held-Out)", zorder=3)
    ax2.bar(x + w / 2, bpc_lit, width=w, color="#F59E0B", edgecolor="#78350F", linewidth=0.9, label="Literary Ja (Aozora Held-Out)", zorder=3)

    ymax_b = max(max(bpc_mod), max(bpc_lit)) + 1.15
    ax2.set_ylim(0, ymax_b)
    for xi, bm, bl, um in zip(x, bpc_mod, bpc_lit, unk_mod):
        ax2.text(xi - w / 2, bm + 0.08, f"{bm:.2f}", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#065F46")
        ax2.text(xi + w / 2, bl + 0.08, f"{bl:.2f}", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#92400E")
        if um > 0:
            ax2.text(xi, 0.25, f"UNK {um:.1f}%", ha="center", va="bottom", fontsize=7.8, color="#FFFFFF", fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.2", facecolor="#475569", edgecolor="none", alpha=0.85))

    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Bits Per Character — BPC (Lower = Better)", fontsize=9.8, fontweight="bold")
    ax2.set_title("(B) Tokenizer-Agnostic Fair Compression (BPC)", fontsize=11.3, fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", fontsize=8.6, framealpha=0.94)

    fig.suptitle(
        "Figure 21: External Japanese Benchmarks & Fair BPC — Mini-Llama3-125M vs rinna/japanese-gpt2-small (~110M)",
        fontsize=12.6, fontweight="bold", y=0.99, color="#0F172A",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    out_path = base_dir / "figures" / "fig21_external_benchmarks_125m.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved Figure 21 -> {out_path}")


if __name__ == "__main__":
    main()

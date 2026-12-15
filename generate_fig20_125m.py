"""
Generate Figure 20: 125.3M Mini-Llama3 Chinchilla-Optimal Pretraining (2.5B FineWeb-2 Ja)
& Real Public-Dataset Japanese SFT Evaluation (kunishou/databricks-dolly-15k-ja).

Reads:
  - runs_125m_logs/metrics_125m_fw2.jsonl
  - runs_125m_logs/sft_eval_report_125m.json
Writes:
  - figures/fig20_pretrain_125m_fw2.png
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
    log_dir = base_dir / "runs_125m_logs"
    m_rows = [
        json.loads(l)
        for l in (log_dir / "metrics_125m_fw2.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    sft_rep = json.loads((log_dir / "sft_eval_report_125m.json").read_text(encoding="utf-8"))

    plt.rcParams["font.family"] = ["Meiryo", "Yu Gothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.7), dpi=200)
    fig.patch.set_facecolor("#FFFFFF")

    # ------------------------------------------------------------------
    # Panel A: 2.5B FineWeb-2 Japanese Pretraining Curve (Loss & Val PPL)
    # ------------------------------------------------------------------
    # Skip step 1 spike for linear scale clarity, plot from step 125 (32.8M tok) -> 9537 (2.50B tok)
    toks_b = np.array([r["tokens_seen"] / 1e9 for r in m_rows[1:]])
    tr_loss = np.array([r["train_loss"] for r in m_rows[1:]])

    val_rows = [r for r in m_rows[1:] if r.get("val_loss") is not None]
    v_toks_b = np.array([r["tokens_seen"] / 1e9 for r in val_rows])
    v_loss = np.array([r["val_loss"] for r in val_rows])
    v_ppl = np.array([r["val_ppl"] for r in val_rows])

    best_idx = int(np.argmin(v_loss))
    best_tok_b = v_toks_b[best_idx]
    best_vloss = v_loss[best_idx]
    best_vppl = v_ppl[best_idx]
    best_step = val_rows[best_idx]["step"]

    ax1.plot(toks_b, tr_loss, color="#93C5FD", linewidth=1.6, alpha=0.85, label="Train Loss (FineWeb-2 Ja)")
    ax1.plot(v_toks_b, v_loss, "-o", color="#1D4ED8", linewidth=2.3, markersize=4.5, label="Held-Out Val Loss (524k fixed tok)")
    ax1.scatter([best_tok_b], [best_vloss], s=90, color="#DC2626", zorder=6, edgecolor="#FFFFFF", linewidth=1.2)

    ax1.annotate(
        f"Best Val: Loss {best_vloss:.3f} (PPL {best_vppl:.2f})\n@ Step {best_step:,} ({best_tok_b:.2f}B tok)",
        xy=(best_tok_b, best_vloss),
        xytext=(best_tok_b - 1.15, best_vloss + 0.95),
        fontsize=9.0, fontweight="bold", color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#FEF2F2", edgecolor="#DC2626", linewidth=1.0),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.4, connectionstyle="arc3,rad=0.15"),
    )

    steady_tps = [r["tok_per_sec"] for r in m_rows[1:] if r.get("tok_per_sec")]
    avg_tps = sum(steady_tps) / len(steady_tps)
    peak_vram = max(r["peak_vram_gb"] for r in m_rows)
    ax1.text(
        0.97, 0.96,
        f"Model: 125.26M Mini-Llama3 (GQA+SwiGLU)\n"
        f"Hardware: 1x H100 80GB (BF16+compile)\n"
        f"Tokens: 2.500B (Chinchilla 20x)\n"
        f"Avg Speed: {avg_tps:,.0f} tok/s | VRAM: {peak_vram:.1f} GB",
        transform=ax1.transAxes, va="top", ha="right", fontsize=8.7,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#EFF6FF", edgecolor="#2563EB", linewidth=1.0),
        color="#1E3A8A",
    )

    ax1.set_xlabel("Tokens Seen (Billions, FineWeb-2 jpn_Jpan)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Cross-Entropy Loss (Lower = Better)", fontsize=10, fontweight="bold")
    ax1.set_title("(A) 125.3M Pretraining Curve (Step 125 -> 9,537 | 2.50B Tokens)", fontsize=11.3, fontweight="bold", pad=10)
    ax1.set_xlim(0, 2.60)
    ax1.set_ylim(3.0, 7.3)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower left", fontsize=8.8, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel B: Real Dolly-15k-ja SFT Before vs After Per-Category Val PPL
    # ------------------------------------------------------------------
    cats = [
        ("closed_qa", "Closed QA"),
        ("classification", "Classification"),
        ("summarization", "Summarization"),
        ("information_extraction", "Info Extract"),
        ("open_qa", "Open QA"),
        ("general_qa", "General QA"),
        ("brainstorming", "Brainstorm"),
        ("creative_writing", "Creative"),
    ]
    pre_cat = sft_rep["before_sft"]["per_category"]
    post_cat = sft_rep["after_sft"]["per_category"]

    labels = ["OVERALL\n(739 val)"] + [c[1] for c in cats]
    pre_vals = [sft_rep["before_sft"]["assistant_val_ppl"]] + [pre_cat[c[0]]["ppl"] for c in cats]
    post_vals = [sft_rep["after_sft"]["assistant_val_ppl"]] + [post_cat[c[0]]["ppl"] for c in cats]

    y_pos = np.arange(len(labels))
    bar_h = 0.36

    ax2.barh(y_pos + bar_h / 2, pre_vals, height=bar_h, color="#94A3B8", edgecolor="#334155", linewidth=0.7, label="Before SFT (2.5B Base)")
    ax2.barh(y_pos - bar_h / 2, post_vals, height=bar_h, color="#059669", edgecolor="#064E3B", linewidth=0.7, label="After SFT (Dolly-15k-ja)")

    for yi, bv, av in zip(y_pos, pre_vals, post_vals):
        delta = av - bv
        col = "#065F46" if delta < 0 else "#B45309"
        sign = "" if delta < 0 else "+"
        ax2.text(
            max(bv, av) + 1.0, yi,
            f"{bv:.1f} -> {av:.1f} ({sign}{delta:.1f})",
            va="center", ha="left", fontsize=8.3, fontweight="bold", color=col,
        )

    ax2.axhline(0.5, color="#CBD5E1", linestyle="-", linewidth=1.2)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=9.0, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0, 78)
    ax2.set_xlabel("Held-Out Assistant Val Perplexity (Lower = Better)", fontsize=10, fontweight="bold")
    ax2.set_title(
        f"(B) Real Dolly-15k-ja SFT Eval (Dedup {sft_rep['raw_examples']:,}->{sft_rep['unique_examples']:,} | -217 dups)",
        fontsize=11.0, fontweight="bold", pad=10,
    )
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", fontsize=8.8, framealpha=0.94)

    fig.suptitle(
        "Figure 20: 125.3M Mini-Llama3 Chinchilla-Optimal Pretraining (2.5B FineWeb-2 Ja) & Real Dolly-15k-ja SFT",
        fontsize=13, fontweight="bold", y=0.99, color="#0F172A",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    out_path = base_dir / "figures" / "fig20_pretrain_125m_fw2.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved Figure 20 -> {out_path}")


if __name__ == "__main__":
    main()

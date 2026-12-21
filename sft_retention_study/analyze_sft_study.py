"""
Statistical aggregation, paired hypothesis testing, and publication figure generation
(both 220-DPI PNG and vector PDF for arXiv LaTeX) for the SFT Knowledge-Retention Study:
  1. Primary 5-seed study on `Mini-Llama3-125M` (9 conditions x 5 seeds = 41 models)
  2. External 3-seed cross-model replication on `llm-jp/llm-jp-3-150m` (6 conditions x 3 seeds = 16 models)

Produces:
  - `sft_retention_study/study_summary.json`
  - `sft_retention_study/study_summary_external.json` (when external results exist)
  - `sft_retention_study/figures/fig_sft_pareto_frontier.{png,pdf}`
  - `sft_retention_study/figures/fig_sft_multiaxis_tradeoff.{png,pdf}`
  - `sft_retention_study/figures/fig_cross_model_paradox.{png,pdf}` (when external results exist)
"""

import json
import math
import statistics
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval_125m_benchmarks import paired_mcnemar_and_bootstrap

STUDY_DIR = Path(__file__).resolve().parent
RESULTS_DIR = STUDY_DIR / "results"
EXT_RESULTS_DIR = STUDY_DIR / "results_external"
FIG_DIR = STUDY_DIR / "figures"

COND_ORDER = [
    "C0_base",
    "C1_full_sft_3ep",
    "C2_full_sft_1ep",
    "C3_lora_r16_3ep",
    "C3b_lora_r16_emb",
    "C3d_lora_r16_low",
    "C3e_lora_r16_003",
    "C3f_lora_r16_001",
    "C3c_lora_r16_spc",
    "C4_replay_20pct",
    "C5_kl_anchor",
]

COND_LABELS = {
    "C0_base": "Base (0 SFT)",
    "C1_full_sft_3ep": "Full SFT (3 ep)",
    "C2_full_sft_1ep": "Early Stop (1 ep)",
    "C3_lora_r16_3ep": "LoRA r=16",
    "C3b_lora_r16_emb": "LoRA+FullHead (1x LR)",
    "C3d_lora_r16_low": "LoRA+FullHead (0.1x LR)",
    "C3e_lora_r16_003": "LoRA+FullHead (0.03x LR)",
    "C3f_lora_r16_001": "LoRA+FullHead (0.01x LR)",
    "C3c_lora_r16_spc": "LoRA+5SpecTok",
    "C4_replay_20pct": "Replay 20%",
    "C5_kl_anchor": "KL Anchor",
}

COND_COLORS = {
    "C0_base": "#475569",
    "C1_full_sft_3ep": "#DC2626",
    "C2_full_sft_1ep": "#D97706",
    "C3_lora_r16_3ep": "#2563EB",
    "C3b_lora_r16_emb": "#DB2777",
    "C3d_lora_r16_low": "#EA580C",
    "C3e_lora_r16_003": "#CA8A04",
    "C3f_lora_r16_001": "#65A30D",
    "C3c_lora_r16_spc": "#0891B2",
    "C4_replay_20pct": "#059669",
    "C5_kl_anchor": "#7C3AED",
}

COND_MARKERS = {
    "C0_base": "s",
    "C1_full_sft_3ep": "o",
    "C2_full_sft_1ep": "^",
    "C3_lora_r16_3ep": "D",
    "C3b_lora_r16_emb": "v",
    "C3d_lora_r16_low": "h",
    "C3e_lora_r16_003": "<",
    "C3f_lora_r16_001": ">",
    "C3c_lora_r16_spc": "X",
    "C4_replay_20pct": "P",
    "C5_kl_anchor": "*",
}

EXT_ORDER = [
    "E0_base",
    "E1_full_sft_3ep",
    "E2_lora_r16_3ep",
    "E3_lora_r16_fullhead",
    "E3b_lora_r16_fullhead_lowlr",
    "E4_lora_r16_spectok",
]

EXT_LABELS = {
    "E0_base": "Base",
    "E1_full_sft_3ep": "Full SFT",
    "E2_lora_r16_3ep": "LoRA r=16",
    "E3_lora_r16_fullhead": "LoRA+FullHead\n(1x LR)",
    "E3b_lora_r16_fullhead_lowlr": "LoRA+FullHead\n(0.1x LR)",
    "E4_lora_r16_spectok": "LoRA+5SpecTok",
}

T_CRIT_95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def summarize_vals(vals: list[float]) -> dict:
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "ci95_half": None, "values": []}
    mean = sum(vals) / n
    if n == 1:
        return {"n": 1, "mean": round(mean, 4), "std": 0.0, "ci95_half": 0.0, "values": [round(v, 4) for v in vals]}
    sd = statistics.stdev(vals)
    t_crit = T_CRIT_95.get(n - 1, 1.96)
    ci_half = t_crit * sd / math.sqrt(n)
    return {
        "n": n,
        "mean": round(mean, 4),
        "std": round(sd, 4),
        "ci95_half": round(ci_half, 4),
        "values": [round(v, 4) for v in vals],
    }


def item_level_paired_bootstrap(scores_a: np.ndarray, scores_b: np.ndarray, n_boot: int = 10000, seed: int = 2026) -> dict:
    assert len(scores_a) == len(scores_b)
    n = len(scores_a)
    diff = (scores_a - scores_b) * 100.0
    obs = float(diff.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = diff[idx].mean(axis=1)
    ci_lo, ci_hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    # Phipson-Smyth conservative p-value: never literal 0.0 (floor = 2 / (n_boot + 1))
    p_ge = (float((boot >= 0.0).sum()) + 1.0) / float(n_boot + 1)
    p_le = (float((boot <= 0.0).sum()) + 1.0) / float(n_boot + 1)
    p_two = min(1.0, 2.0 * min(p_ge, p_le))
    return {
        "n_items": n,
        "delta_pct": round(obs, 2),
        "ci95_lo_pct": round(ci_lo, 2),
        "ci95_hi_pct": round(ci_hi, 2),
        "p_bootstrap_two_sided": round(p_two, 4),
    }


def hierarchical_seed_item_bootstrap(mat_a: np.ndarray, mat_b: np.ndarray, n_boot: int = 10000, seed: int = 2027) -> dict:
    """
    Two-level hierarchical bootstrap resampling BOTH training seeds (with replacement)
    and evaluation items (with replacement) simultaneously.
    mat_a: (S_a, N_items), mat_b: (S_b, N_items)
    """
    sa, n = mat_a.shape
    sb, n2 = mat_b.shape
    assert n == n2
    obs = float((mat_a.mean(axis=0) - mat_b.mean(axis=0)).mean() * 100.0)
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        s_idx_a = rng.integers(0, sa, size=sa)
        s_idx_b = rng.integers(0, sb, size=sb)
        i_idx = rng.integers(0, n, size=n)
        ma = mat_a[s_idx_a][:, i_idx].mean()
        mb = mat_b[s_idx_b][:, i_idx].mean()
        boot[b] = (ma - mb) * 100.0
    ci_lo, ci_hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    p_ge = (float((boot >= 0.0).sum()) + 1.0) / float(n_boot + 1)
    p_le = (float((boot <= 0.0).sum()) + 1.0) / float(n_boot + 1)
    p_two = min(1.0, 2.0 * min(p_ge, p_le))
    return {
        "hier_ci95_lo_pct": round(ci_lo, 2),
        "hier_ci95_hi_pct": round(ci_hi, 2),
        "hier_p_two_sided_raw": p_two,
        "hier_p_two_sided": round(p_two, 4),
    }


def apply_holm_bonferroni(family_dict: dict, metric_key: str, p_field: str = "hier_p_two_sided_raw", out_field: str = "hier_p_holm"):
    """Apply Holm-Bonferroni step-down adjustment to unrounded p-values, then round for display."""
    entries = [(k, v[metric_key][p_field]) for k, v in family_dict.items() if metric_key in v and p_field in v[metric_key]]
    m = len(entries)
    if m == 0:
        return
    entries.sort(key=lambda t: t[1])
    running_max = 0.0
    for rank, (k, pval) in enumerate(entries):
        adj = min(1.0, pval * (m - rank))
        running_max = max(running_max, adj)
        family_dict[k][metric_key][out_field] = round(running_max, 4)
        family_dict[k][metric_key].pop("hier_p_two_sided_raw", None)


def extract_flat_metrics(payload: dict) -> dict:
    m = payload["metrics"]
    meta = payload["meta"]
    return {
        "dolly_val_ppl": float(m["dolly_sft"]["assistant_val_ppl"]),
        "dolly_struct_ppl": float(m["dolly_sft"]["structured_val_ppl"]),
        "dolly_creat_ppl": float(m["dolly_sft"]["creative_val_ppl"]),
        "fw2_bpc": float(m["fineweb2_unseen_bpc"]["bpc"]),
        "aozora_bpc": float(m["aozora_ood_bpc"]["bpc"]),
        "jcqa_raw": float(m["jcommonsenseqa"]["acc_raw_pct"]),
        "jcqa_norm": float(m["jcommonsenseqa"]["acc_byte_norm_pct"]),
        "jnli_raw": float(m["jnli"]["acc_raw_pct"]),
        "jnli_norm": float(m["jnli"]["acc_byte_norm_pct"]),
        "rep4_pct": float(m["generation_greedy"]["mean_4gram_rep_pct"]),
        "eos_stop_pct": float(m["generation_greedy"]["eos_stop_rate_pct"]),
        "gen_len": float(m["generation_greedy"]["mean_len_tokens"]),
        "train_sec": float(meta.get("train_sec", 0.0)),
        "peak_vram_gb": float(meta.get("peak_vram_gb", 0.0)),
        "trainable_params": int(meta.get("trainable_params", 0)),
    }


def load_results_dir(res_dir: Path, order: list[str]) -> dict[str, dict[int, dict]]:
    by_cond: dict[str, dict[int, dict]] = {c: {} for c in order}
    if not res_dir.exists():
        return by_cond
    for f in sorted(res_dir.glob("*.json")):
        payload = json.loads(f.read_text(encoding="utf-8"))
        cond = payload["meta"]["condition"]
        seed = int(payload["meta"]["seed"])
        if cond in by_cond:
            by_cond[cond][seed] = payload
    return by_cond


def compute_pareto_indices(xs: list[float], ys: list[float]) -> list[int]:
    pareto = []
    for i, (xi, yi) in enumerate(zip(xs, ys)):
        dominated = any(
            (xj <= xi and yj <= yi) and (xj < xi or yj < yi)
            for j, (xj, yj) in enumerate(zip(xs, ys))
            if j != i
        )
        if not dominated:
            pareto.append(i)
    pareto.sort(key=lambda idx: xs[idx])
    return pareto


def save_both(fig, stem: Path):
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=220)
    fig.savefig(stem.with_suffix(".pdf"))
    plt.close(fig)


def make_pareto_figure(summary: dict, out_stem: Path):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.9), dpi=220)

    panels = [
        ("fw2_bpc", "Unseen Modern Web BPC (FineWeb-2 ja, lower = better)", "A. Instruction Following vs. Modern Web Retention"),
        ("aozora_bpc", "Literary OOD BPC (Aozora Bunko, lower = better)", "B. Instruction Following vs. Literary OOD Retention"),
    ]
    conds_present = [c for c in COND_ORDER if c in summary["conditions"]]
    base_dolly = summary["conditions"]["C0_base"]["dolly_val_ppl"]["mean"] if "C0_base" in summary["conditions"] else None

    # Carefully tuned per-condition offsets to ensure zero collisions across all 9 points
    manual_offsets = {
        "C0_base": (-12, 13),
        "C1_full_sft_3ep": (-10, 14),
        "C2_full_sft_1ep": (10, 11),
        "C3_lora_r16_3ep": (12, 6),
        "C3b_lora_r16_emb": (-10, 14),
        "C3d_lora_r16_low": (11, 14),
        "C3e_lora_r16_003": (-10, 16),
        "C3f_lora_r16_001": (-10, -14),
        "C3c_lora_r16_spc": (12, -16),
        "C4_replay_20pct": (10, -14),
        "C5_kl_anchor": (-10, 14),
    }

    for ax_i, (y_key, y_label, title) in enumerate(panels):
        ax = axes[ax_i]
        xs, ys = [], []
        base_y = summary["conditions"]["C0_base"][y_key]["mean"] if "C0_base" in summary["conditions"] else None

        if base_y is not None:
            ax.axhline(base_y, color="#94A3B8", linestyle=":", linewidth=1.2, zorder=1)
        if base_dolly is not None:
            ax.axvline(base_dolly, color="#94A3B8", linestyle=":", linewidth=1.2, zorder=1)

        for cond in conds_present:
            st_x = summary["conditions"][cond]["dolly_val_ppl"]
            st_y = summary["conditions"][cond][y_key]
            xm, xs_sd = st_x["mean"], st_x["std"]
            ym, ys_sd = st_y["mean"], st_y["std"]
            col, mk = COND_COLORS[cond], COND_MARKERS[cond]

            if len(st_x["values"]) > 1:
                ax.scatter(st_x["values"], st_y["values"], color=col, alpha=0.25, s=22, marker=mk, zorder=3)

            ms = 10.5 if mk == "*" else 8.2
            ax.errorbar(
                xm, ym,
                xerr=xs_sd if st_x["n"] > 1 else None,
                yerr=ys_sd if st_y["n"] > 1 else None,
                fmt=mk, color=col, ecolor=col, elinewidth=1.6, capsize=3.2,
                markersize=ms, markeredgecolor="white", markeredgewidth=0.9,
                zorder=5,
            )
            xs.append(xm)
            ys.append(ym)

            dx, dy = manual_offsets.get(cond, (8, 8))
            # Avoid Replay / Full SFT collision on Aozora where Replay is slightly higher than Full SFT
            if y_key == "aozora_bpc" and cond == "C4_replay_20pct":
                dx, dy = (10, 14)
            elif y_key == "aozora_bpc" and cond == "C1_full_sft_3ep":
                dx, dy = (-10, -14)
            ha = "left" if dx >= 0 else "right"
            ax.annotate(
                COND_LABELS[cond],
                xy=(xm, ym), xytext=(dx, dy),
                textcoords="offset points", ha=ha, va="center",
                fontsize=8.2, fontweight="bold", color=col,
                arrowprops=dict(arrowstyle="-", color=col, alpha=0.35, lw=0.8),
                bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="none", alpha=0.82),
                zorder=6,
            )

        p_idxs = compute_pareto_indices(xs, ys)
        if len(p_idxs) >= 2:
            ax.plot(
                [xs[k] for k in p_idxs], [ys[k] for k in p_idxs],
                color="#0F172A", linestyle="--", linewidth=1.4, alpha=0.65, zorder=2,
            )

        y_span = max(ys) - min(ys) if len(ys) > 1 else 0.2
        x_span = max(xs) - min(xs) if len(xs) > 1 else 2.0
        ax.set_xlim(min(xs) - 0.14 * x_span, max(xs) + 0.16 * x_span)
        ax.set_ylim(min(ys) - 0.18 * y_span, max(ys) + 0.20 * y_span)
        ax.set_xlabel("Held-Out Dolly-15k-ja Assistant Val PPL (lower = better)", fontsize=9.8, fontweight="bold")
        ax.set_ylabel(y_label, fontsize=9.5, fontweight="bold")
        ax.set_title(title, fontsize=10.8, fontweight="bold", pad=10)
        ax.text(
            0.03, 0.04, "Pareto-optimal direction: bottom-left",
            transform=ax.transAxes, fontsize=8.2, color="#334155",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
        )

    n_seeds = max(summary["conditions"][c]["dolly_val_ppl"]["n"] for c in conds_present if c != "C0_base")
    fig.suptitle(
        f"Mini-Llama3-125M: Instruction-Following vs. Knowledge-Retention Pareto Frontier (n={n_seeds} seeds, mean ± std)",
        fontsize=12.0, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    save_both(fig, out_stem)


def make_multiaxis_figure(summary: dict, out_stem: Path):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })
    conds = [c for c in COND_ORDER if c in summary["conditions"]]
    x = np.arange(len(conds))
    short_map = {
        "C0_base": "Base",
        "C1_full_sft_3ep": "Full\n3 ep",
        "C2_full_sft_1ep": "Early\n1 ep",
        "C3_lora_r16_3ep": "LoRA\nr=16",
        "C3b_lora_r16_emb": "Head\n1.0x",
        "C3d_lora_r16_low": "Head\n0.1x",
        "C3e_lora_r16_003": "Head\n0.03x",
        "C3f_lora_r16_001": "Head\n0.01x",
        "C3c_lora_r16_spc": "LoRA+\n5Spec",
        "C4_replay_20pct": "Replay\n20%",
        "C5_kl_anchor": "KL\nAnchor",
    }
    short_labels = [short_map[c] for c in conds]
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.6), dpi=220)
    w = 0.37

    # Panel A
    ax = axes[0, 0]
    s_m = [summary["conditions"][c]["dolly_struct_ppl"]["mean"] for c in conds]
    s_s = [summary["conditions"][c]["dolly_struct_ppl"]["std"] for c in conds]
    c_m = [summary["conditions"][c]["dolly_creat_ppl"]["mean"] for c in conds]
    c_s = [summary["conditions"][c]["dolly_creat_ppl"]["std"] for c in conds]
    b1 = ax.bar(x - w / 2, s_m, w, yerr=s_s, capsize=2.8, color="#2563EB", alpha=0.88, label="Structured Tasks PPL (↓)")
    b2 = ax.bar(x + w / 2, c_m, w, yerr=c_s, capsize=2.8, color="#F97316", alpha=0.88, label="Creative Tasks PPL (↓)")
    for bars, sds in ((b1, s_s), (b2, c_s)):
        for bar, sd in zip(bars, sds):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + sd + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=8.0)
    ax.set_ylabel("Assistant Val PPL (lower = better)", fontsize=9.3, fontweight="bold")
    ax.set_title("A. Dolly-15k-ja Sub-Task Split: Structured vs. Creative", fontsize=10.4, fontweight="bold")
    ax.set_ylim(0, max(c_m) * 1.32)
    ax.legend(frameon=True, fontsize=8.2, loc="upper left", ncol=2)

    # Panel B
    ax = axes[0, 1]
    base_fw2 = summary["conditions"]["C0_base"]["fw2_bpc"]["mean"]
    base_aoz = summary["conditions"]["C0_base"]["aozora_bpc"]["mean"]
    dfw = [summary["conditions"][c]["fw2_bpc"]["mean"] - base_fw2 for c in conds]
    dfw_s = [summary["conditions"][c]["fw2_bpc"]["std"] for c in conds]
    daoz = [summary["conditions"][c]["aozora_bpc"]["mean"] - base_aoz for c in conds]
    daoz_s = [summary["conditions"][c]["aozora_bpc"]["std"] for c in conds]
    b1 = ax.bar(x - w / 2, dfw, w, yerr=dfw_s, capsize=2.8, color="#059669", alpha=0.88, label="Δ FineWeb-2 Unseen BPC (↓)")
    b2 = ax.bar(x + w / 2, daoz, w, yerr=daoz_s, capsize=2.8, color="#7C3AED", alpha=0.88, label="Δ Aozora OOD BPC (↓)")
    ax.axhline(0.0, color="#334155", linewidth=1.0)
    for b_idx, (bars, sds) in enumerate(((b1, dfw_s), (b2, daoz_s))):
        for bar, sd in zip(bars, sds):
            h = bar.get_height()
            # Stagger twin small-bar labels slightly so +0.10 / +0.10 never touch horizontally
            extra_y = 0.055 if (b_idx == 1 and abs(h) < 0.25) else 0.020
            ax.text(bar.get_x() + bar.get_width() / 2, h + sd + extra_y, f"{h:+.2f}", ha="center", va="bottom", fontsize=6.8)
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=8.0)
    ax.set_ylabel("Δ BPC vs. Base (0 = zero forgetting)", fontsize=9.3, fontweight="bold")
    ax.set_title("B. Distributional Forgetting Relative to Base Model", fontsize=10.4, fontweight="bold")
    ax.set_ylim(-0.06, max(max(dfw), max(daoz)) * 1.28)
    ax.legend(frameon=True, fontsize=8.2, loc="upper left", ncol=2)

    # Panel C
    ax = axes[1, 0]
    jq_m = [summary["conditions"][c]["jcqa_norm"]["mean"] for c in conds]
    jq_s = [summary["conditions"][c]["jcqa_norm"]["std"] for c in conds]
    jn_m = [summary["conditions"][c]["jnli_norm"]["mean"] for c in conds]
    jn_s = [summary["conditions"][c]["jnli_norm"]["std"] for c in conds]
    b1 = ax.bar(x - w / 2, jq_m, w, yerr=jq_s, capsize=2.8, color="#0284C7", alpha=0.88, label="JCommonsenseQA Byte-Norm % (1,119)")
    b2 = ax.bar(x + w / 2, jn_m, w, yerr=jn_s, capsize=2.8, color="#0D9488", alpha=0.88, label="JNLI % (2,434)")
    ax.axhline(summary["conditions"]["C0_base"]["jcqa_norm"]["mean"], color="#0284C7", linestyle=":", linewidth=1.0, alpha=0.65)
    ax.axhline(summary["conditions"]["C0_base"]["jnli_norm"]["mean"], color="#0D9488", linestyle=":", linewidth=1.0, alpha=0.65)
    for bars, sds in ((b1, jq_s), (b2, jn_s)):
        for bar, sd in zip(bars, sds):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + sd + 0.9, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=8.0)
    ax.set_ylabel("0-Shot Accuracy % (higher = better)", fontsize=9.3, fontweight="bold")
    ax.set_title("C. External JGLUE Benchmarks (dotted lines = Base)", fontsize=10.4, fontweight="bold")
    ax.set_ylim(0, max(max(jq_m), max(jn_m)) * 1.28)
    ax.legend(frameon=True, fontsize=8.0, loc="upper left", ncol=2)

    # Panel D
    ax = axes[1, 1]
    rep_m = [summary["conditions"][c]["rep4_pct"]["mean"] for c in conds]
    rep_s = [summary["conditions"][c]["rep4_pct"]["std"] for c in conds]
    eos_m = [summary["conditions"][c]["eos_stop_pct"]["mean"] for c in conds]
    eos_s = [summary["conditions"][c]["eos_stop_pct"]["std"] for c in conds]
    b1 = ax.bar(x - w / 2, rep_m, w, yerr=rep_s, capsize=2.8, color="#DC2626", alpha=0.85, label="4-gram Repetition % (↓ better)")
    b2 = ax.bar(x + w / 2, eos_m, w, yerr=eos_s, capsize=2.8, color="#16A34A", alpha=0.85, label="Clean <eos> Stop % (↑ better)")
    for bars, sds in ((b1, rep_s), (b2, eos_s)):
        for bar, sd in zip(bars, sds):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + sd + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=8.0)
    ax.set_ylabel("Percentage (%)", fontsize=9.3, fontweight="bold")
    ax.set_title("D. Greedy Decoding Stability (30 Held-Out Prompts)", fontsize=10.4, fontweight="bold")
    ax.set_ylim(0, 118)
    ax.legend(frameon=True, fontsize=8.2, loc="upper right", ncol=2)

    n_seeds = max(summary["conditions"][c]["dolly_val_ppl"]["n"] for c in conds if c != "C0_base")
    fig.suptitle(
        f"Mini-Llama3-125M: Multi-Axis Post-Training Trade-Off Analysis (n={n_seeds} seeds, mean ± std)",
        fontsize=12.4, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    save_both(fig, out_stem)


def make_cross_model_figure(sum_main: dict, sum_ext: dict, out_stem: Path):
    """Side-by-side comparison of the modules_to_save paradox across Tied (125M, 2.5B) vs Untied (llm-jp-3-150m, 2.1T)."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })
    pairs = [
        ("Full SFT\n(3 ep)", "C1_full_sft_3ep", "E1_full_sft_3ep"),
        ("LoRA r=16\n(Frozen)", "C3_lora_r16_3ep", "E2_lora_r16_3ep"),
        ("LoRA+Head\n(1x LR)", "C3b_lora_r16_emb", "E3_lora_r16_fullhead"),
        ("LoRA+Head\n(0.1x LR)", "C3d_lora_r16_low", "E3b_lora_r16_fullhead_lowlr"),
        ("LoRA+\n5SpecTok", "C3c_lora_r16_spc", "E4_lora_r16_spectok"),
    ]
    valid_pairs = [p for p in pairs if p[1] in sum_main["conditions"] and p[2] in sum_ext["conditions"]]
    if len(valid_pairs) < 3:
        return

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=220)
    x = np.arange(len(valid_pairs))
    labels = [p[0] for p in valid_pairs]
    w = 0.36

    # Panel 1: Δ FineWeb-2 Unseen BPC vs Base
    ax = axes[0]
    b_m = sum_main["conditions"]["C0_base"]["fw2_bpc"]["mean"]
    b_e = sum_ext["conditions"]["E0_base"]["fw2_bpc"]["mean"]
    ym = [sum_main["conditions"][p[1]]["fw2_bpc"]["mean"] - b_m for p in valid_pairs]
    sm = [sum_main["conditions"][p[1]]["fw2_bpc"]["std"] for p in valid_pairs]
    ye = [sum_ext["conditions"][p[2]]["fw2_bpc"]["mean"] - b_e for p in valid_pairs]
    se = [sum_ext["conditions"][p[2]]["fw2_bpc"]["std"] for p in valid_pairs]
    r1 = ax.bar(x - w / 2, ym, w, yerr=sm, capsize=3, color="#2563EB", alpha=0.88, label="Mini-Llama3-125M (Tied, 2.5B)")
    r2 = ax.bar(x + w / 2, ye, w, yerr=se, capsize=3, color="#0D9488", alpha=0.88, label="llm-jp-3-150m (Untied, 2.1T)")
    for bars, sds in ((r1, sm), (r2, se)):
        for bar, sd in zip(bars, sds):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + sd + 0.02, f"{h:+.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylabel("Δ Unseen FineWeb-2 BPC (↓ better)", fontsize=9.2, fontweight="bold")
    ax.set_title("A. Lexical Forgetting (Δ Modern Web BPC)", fontsize=10.3, fontweight="bold")
    ax.set_ylim(0, max(max(ym), max(ye)) * 1.30)
    ax.legend(frameon=True, fontsize=7.8, loc="upper right")

    # Panel 2: Δ JCommonsenseQA Byte-Norm vs Base
    ax = axes[1]
    b_m = sum_main["conditions"]["C0_base"]["jcqa_norm"]["mean"]
    b_e = sum_ext["conditions"]["E0_base"]["jcqa_norm"]["mean"]
    ym = [sum_main["conditions"][p[1]]["jcqa_norm"]["mean"] - b_m for p in valid_pairs]
    sm = [sum_main["conditions"][p[1]]["jcqa_norm"]["std"] for p in valid_pairs]
    ye = [sum_ext["conditions"][p[2]]["jcqa_norm"]["mean"] - b_e for p in valid_pairs]
    se = [sum_ext["conditions"][p[2]]["jcqa_norm"]["std"] for p in valid_pairs]
    r1 = ax.bar(x - w / 2, ym, w, yerr=sm, capsize=3, color="#2563EB", alpha=0.88, label="Mini-Llama3-125M")
    r2 = ax.bar(x + w / 2, ye, w, yerr=se, capsize=3, color="#0D9488", alpha=0.88, label="llm-jp-3-150m")
    ax.axhline(0.0, color="#334155", linewidth=1.0)
    for bars, sds in ((r1, sm), (r2, se)):
        for bar, sd in zip(bars, sds):
            h = bar.get_height()
            off = (sd + 0.35) if h >= 0 else -(sd + 0.35)
            va = "bottom" if h >= 0 else "top"
            ax.text(bar.get_x() + bar.get_width() / 2, h + off, f"{h:+.1f}", ha="center", va=va, fontsize=7.4)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylabel("Δ JCommonsenseQA Byte-Norm (pt, ↑ better)", fontsize=9.2, fontweight="bold")
    ax.set_title("B. External Knowledge Shift (Δ JCQA)", fontsize=10.3, fontweight="bold")
    lo = min(min(ym), min(ye), -1.0) - 2.2
    hi = max(max(ym), max(ye), 2.0) + 2.5
    ax.set_ylim(lo, hi)

    # Panel 3: Clean <eos> Stop Rate %
    ax = axes[2]
    ym = [sum_main["conditions"][p[1]]["eos_stop_pct"]["mean"] for p in valid_pairs]
    sm = [sum_main["conditions"][p[1]]["eos_stop_pct"]["std"] for p in valid_pairs]
    ye = [sum_ext["conditions"][p[2]]["eos_stop_pct"]["mean"] for p in valid_pairs]
    se = [sum_ext["conditions"][p[2]]["eos_stop_pct"]["std"] for p in valid_pairs]
    r1 = ax.bar(x - w / 2, ym, w, yerr=sm, capsize=3, color="#2563EB", alpha=0.88, label="Mini-Llama3-125M")
    r2 = ax.bar(x + w / 2, ye, w, yerr=se, capsize=3, color="#0D9488", alpha=0.88, label="llm-jp-3-150m")
    for bars, sds in ((r1, sm), (r2, se)):
        for bar, sd in zip(bars, sds):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + sd + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylabel("Clean <eos> Stop Rate (%, ↑ better)", fontsize=9.2, fontweight="bold")
    ax.set_title("C. Autoregressive Termination (<eos> Stop)", fontsize=10.3, fontweight="bold")
    ax.set_ylim(0, 112)

    fig.suptitle(
        "Cross-Model Generalization: Tied Mini-Llama3-125M (2.5B, n=5) vs. Untied llm-jp-3-150m (2.1T, n=3)",
        fontsize=12.0, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.935])
    save_both(fig, out_stem)


def aggregate_study(by_cond: dict[str, dict[int, dict]], order: list[str], base_key: str, full_key: str, lora_key: str, spc_key: str, head_keys: list[str]) -> dict:
    metric_keys = [
        "dolly_val_ppl", "dolly_struct_ppl", "dolly_creat_ppl",
        "fw2_bpc", "aozora_bpc",
        "jcqa_raw", "jcqa_norm", "jnli_raw", "jnli_norm",
        "rep4_pct", "eos_stop_pct", "gen_len",
        "train_sec", "peak_vram_gb",
    ]
    summary = {"conditions": {}, "paired_tests_vs_base": {}, "paired_tests_vs_full_sft": {}, "paired_tests_special_vs_others": {}}

    for cond in order:
        runs = by_cond[cond]
        if not runs:
            continue
        seeds = sorted(runs.keys())
        flats = [extract_flat_metrics(runs[s]) for s in seeds]
        csum = {"seeds": seeds, "trainable_params": flats[0]["trainable_params"]}
        for k in metric_keys:
            csum[k] = summarize_vals([fl[k] for fl in flats])
        summary["conditions"][cond] = csum

    bench_keys = ["jcqa_raw", "jcqa_norm", "jnli_raw", "jnli_norm"]

    def run_paired_suite(cond_a: str, cond_b: str) -> dict:
        runs_a, runs_b = by_cond[cond_a], by_cond[cond_b]
        if not runs_a or not runs_b:
            return {}
        out = {}
        seeds_a, seeds_b = sorted(runs_a.keys()), sorted(runs_b.keys())
        for bk in bench_keys:
            mat_a = np.array([runs_a[s]["hits"][bk] for s in seeds_a], dtype=np.float64)
            mat_b = np.array([runs_b[s]["hits"][bk] for s in seeds_b], dtype=np.float64)
            boot = item_level_paired_bootstrap(mat_a.mean(axis=0), mat_b.mean(axis=0), n_boot=10000, seed=2026)
            boot.update(hierarchical_seed_item_bootstrap(mat_a, mat_b, n_boot=5000, seed=2027))
            mcn_ps = []
            if cond_b == base_key:
                hb = runs_b[seeds_b[0]]["hits"][bk]
                for sa in seeds_a:
                    res = paired_mcnemar_and_bootstrap(runs_a[sa]["hits"][bk], hb, n_boot=2000, seed=42)
                    mcn_ps.append(res["mcnemar_exact_p"])
            else:
                for s in sorted(set(seeds_a) & set(seeds_b)):
                    res = paired_mcnemar_and_bootstrap(runs_a[s]["hits"][bk], runs_b[s]["hits"][bk], n_boot=2000, seed=42)
                    mcn_ps.append(res["mcnemar_exact_p"])
            boot["per_seed_mcnemar_p"] = [round(p, 4) for p in mcn_ps]
            boot["seeds_p_lt_005"] = sum(1 for p in mcn_ps if p < 0.05)
            out[bk] = boot
        return out

    if by_cond[base_key]:
        for cond in order[1:]:
            if by_cond[cond]:
                summary["paired_tests_vs_base"][cond] = run_paired_suite(cond, base_key)
    if by_cond[full_key]:
        for cond in order[2:]:
            if by_cond[cond]:
                summary["paired_tests_vs_full_sft"][cond] = run_paired_suite(cond, full_key)
    if by_cond[spc_key]:
        for other in [lora_key] + head_keys:
            if by_cond[other]:
                summary["paired_tests_special_vs_others"][f"{spc_key}_vs_{other}"] = run_paired_suite(spc_key, other)

    for fam in ("paired_tests_vs_base", "paired_tests_vs_full_sft", "paired_tests_special_vs_others"):
        for bk in bench_keys:
            apply_holm_bonferroni(summary[fam], bk, "hier_p_two_sided_raw", "hier_p_holm")
    return summary


def print_table(title: str, summary: dict, order: list[str]):
    print("\n" + "=" * 124)
    print(title)
    print("=" * 124)
    print(f"{'Condition':<28} {'N':>2} {'DollyPPL':>11} {'Struct':>10} {'Creat':>10} {'FW2-BPC':>11} {'Aoz-BPC':>11} {'JCQA-N%':>11} {'JNLI-N%':>11} {'Rep4%':>10} {'EOS%':>10}")
    print("-" * 124)
    for cond in order:
        if cond not in summary["conditions"]:
            continue
        c = summary["conditions"][cond]
        n = c["dolly_val_ppl"]["n"]
        def fmt(k, dec=2):
            m, s = c[k]["mean"], c[k]["std"]
            return f"{m:.{dec}f}" if n <= 1 else f"{m:.{dec}f}±{s:.{dec}f}"
        print(
            f"{cond:<28} {n:>2} {fmt('dolly_val_ppl',2):>11} {fmt('dolly_struct_ppl',2):>10} {fmt('dolly_creat_ppl',2):>10} "
            f"{fmt('fw2_bpc',3):>11} {fmt('aozora_bpc',3):>11} {fmt('jcqa_norm',2):>11} {fmt('jnli_norm',2):>11} "
            f"{fmt('rep4_pct',1):>10} {fmt('eos_stop_pct',1):>10}"
        )
    print("=" * 124)


def main():
    by_main = load_results_dir(RESULTS_DIR, COND_ORDER)
    sum_main = aggregate_study(
        by_main, COND_ORDER, "C0_base", "C1_full_sft_3ep", "C3_lora_r16_3ep", "C3c_lora_r16_spc",
        ["C3b_lora_r16_emb", "C3d_lora_r16_low", "C3e_lora_r16_003", "C3f_lora_r16_001"],
    )
    out_main = STUDY_DIR / "study_summary.json"
    out_main.write_text(json.dumps(sum_main, ensure_ascii=False, indent=2), encoding="utf-8")
    make_pareto_figure(sum_main, FIG_DIR / "fig_sft_pareto_frontier")
    make_multiaxis_figure(sum_main, FIG_DIR / "fig_sft_multiaxis_tradeoff")
    print_table("PRIMARY STUDY: Mini-Llama3-125M (Tied Embeddings, 2.5B Pretraining)", sum_main, COND_ORDER)

    by_ext = load_results_dir(EXT_RESULTS_DIR, EXT_ORDER)
    if any(by_ext.values()):
        sum_ext = aggregate_study(
            by_ext, EXT_ORDER, "E0_base", "E1_full_sft_3ep", "E2_lora_r16_3ep", "E4_lora_r16_spectok",
            ["E3_lora_r16_fullhead", "E3b_lora_r16_fullhead_lowlr"],
        )
        out_ext = STUDY_DIR / "study_summary_external.json"
        out_ext.write_text(json.dumps(sum_ext, ensure_ascii=False, indent=2), encoding="utf-8")
        make_cross_model_figure(sum_main, sum_ext, FIG_DIR / "fig_cross_model_paradox")
        print_table("EXTERNAL REPLICATION: llm-jp/llm-jp-3-150m (Untied Embeddings, 2.1T Pretraining)", sum_ext, EXT_ORDER)


if __name__ == "__main__":
    main()

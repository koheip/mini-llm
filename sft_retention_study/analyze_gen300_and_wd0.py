import json
from pathlib import Path
import numpy as np

STUDY_DIR = Path(__file__).resolve().parent
GEN300_DIR = STUDY_DIR / "results_gen300"
RESULTS_DIR = STUDY_DIR / "results"
OUT_JSON = STUDY_DIR / "gen300_wd0_summary.json"

SEEDS = [42, 123, 777, 2025, 9999]
GEN_CONDS = [
    "C3_lora_r16_3ep",
    "C3c_lora_r16_spc",
    "C3e_lora_r16_003",
    "C3f_lora_r16_001",
    "C3g_lora_r16_emb_wd0",
]

SUMMARY_KEYS = [
    "eos_stop_rate_pct",
    "max_len_hit_pct",
    "empty_rate_pct",
    "mean_len_tokens",
    "mean_4gram_rep_pct",
    "mean_4gram_rep_p32_pct",
    "mean_4gram_rep_p48_pct",
]


def holm_bonferroni(p_values):
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj[orig_idx] = running_max
    return adj


def load_gen300(cond):
    runs = []
    for s in SEEDS:
        p = GEN300_DIR / f"{cond}_s{s}.json"
        with p.open("r", encoding="utf-8") as f:
            runs.append(json.load(f))
    return runs


def extract_matrix(runs, field, scale=1.0):
    # shape: (n_seeds, n_prompts), float with np.nan for None
    mat = []
    for r in runs:
        row = []
        for item in r["per_prompt"]:
            v = item[field]
            row.append(np.nan if v is None else float(v) * scale)
        mat.append(row)
    return np.array(mat, dtype=np.float64)


def hierarchical_bootstrap_diff(mat_a, mat_b, paired_seeds=True, B=5000, seed=2026):
    """Two-level hierarchical bootstrap over (seeds, prompts)."""
    rng = np.random.default_rng(seed)
    n_seeds, n_prompts = mat_a.shape
    assert mat_b.shape == (n_seeds, n_prompts)

    # Point estimate: mean over seeds of per-seed nanmean over prompts
    seed_means_a = np.nanmean(mat_a, axis=1)
    seed_means_b = np.nanmean(mat_b, axis=1)
    obs_diff = float(np.mean(seed_means_a - seed_means_b))
    per_seed_diffs = [round(float(x), 4) for x in (seed_means_a - seed_means_b)]

    diffs = np.empty(B, dtype=np.float64)
    for b in range(B):
        p_idx = rng.integers(0, n_prompts, size=n_prompts)
        if paired_seeds:
            s_idx = rng.integers(0, n_seeds, size=n_seeds)
            sub_a = mat_a[s_idx][:, p_idx]
            sub_b = mat_b[s_idx][:, p_idx]
        else:
            s_idx_a = rng.integers(0, n_seeds, size=n_seeds)
            s_idx_b = rng.integers(0, n_seeds, size=n_seeds)
            sub_a = mat_a[s_idx_a][:, p_idx]
            sub_b = mat_b[s_idx_b][:, p_idx]
        diffs[b] = np.mean(np.nanmean(sub_a, axis=1)) - np.mean(np.nanmean(sub_b, axis=1))

    ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
    # Two-sided Phipson-Smyth conservative p-value
    p_pos = (np.sum(diffs <= 0.0) + 1) / (B + 1)
    p_neg = (np.sum(diffs >= 0.0) + 1) / (B + 1)
    p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    return {
        "diff": round(obs_diff, 4),
        "ci95": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
        "p_raw": p_two,
        "per_seed_diffs": per_seed_diffs,
    }


def main():
    gen_data = {c: load_gen300(c) for c in GEN_CONDS}

    # 1. Summary table
    gen_summary = {}
    print("=== 300-Prompt Stratified Generation Summary (5 seeds) ===")
    for c in GEN_CONDS:
        runs = gen_data[c]
        stats = {}
        for k in SUMMARY_KEYS:
            vals = [float(r["summary"][k]) for r in runs]
            stats[k] = {
                "mean": round(float(np.mean(vals)), 3),
                "std": round(float(np.std(vals, ddof=1)), 3),
                "per_seed": [round(v, 3) for v in vals],
            }
        gen_summary[c] = stats
        print(
            f"{c:22s} | EOS={stats['eos_stop_rate_pct']['mean']:5.2f}±{stats['eos_stop_rate_pct']['std']:4.2f}% "
            f"| MaxHit={stats['max_len_hit_pct']['mean']:5.2f}±{stats['max_len_hit_pct']['std']:4.2f}% "
            f"| Empty={stats['empty_rate_pct']['mean']:4.2f}±{stats['empty_rate_pct']['std']:4.2f}% "
            f"| Len={stats['mean_len_tokens']['mean']:5.2f}±{stats['mean_len_tokens']['std']:4.2f} "
            f"| Rep4={stats['mean_4gram_rep_pct']['mean']:5.2f}±{stats['mean_4gram_rep_pct']['std']:4.2f}% "
            f"| P32={stats['mean_4gram_rep_p32_pct']['mean']:5.2f}±{stats['mean_4gram_rep_p32_pct']['std']:4.2f}% "
            f"| P48={stats['mean_4gram_rep_p48_pct']['mean']:5.2f}±{stats['mean_4gram_rep_p48_pct']['std']:4.2f}%"
        )

    # 2. Pre-registered hierarchical bootstrap tests
    pairs = [
        ("C3c_lora_r16_spc", "C3_lora_r16_3ep"),
        ("C3c_lora_r16_spc", "C3e_lora_r16_003"),
        ("C3c_lora_r16_spc", "C3f_lora_r16_001"),
    ]
    metrics = [
        ("eos_stop_rate_pct", "hit_eos", 100.0),
        ("rep4_full_pct", "rep4_full", 1.0),
        ("rep4_p32_pct", "rep4_p32", 1.0),
        ("rep4_p48_pct", "rep4_p48", 1.0),
    ]

    paired_tests = []
    indep_tests = []
    for cond_a, cond_b in pairs:
        for m_name, field, scale in metrics:
            mat_a = extract_matrix(gen_data[cond_a], field, scale)
            mat_b = extract_matrix(gen_data[cond_b], field, scale)
            res_p = hierarchical_bootstrap_diff(mat_a, mat_b, paired_seeds=True, B=5000, seed=2026)
            res_i = hierarchical_bootstrap_diff(mat_a, mat_b, paired_seeds=False, B=5000, seed=2026)
            paired_tests.append({"pair": f"{cond_a} vs {cond_b}", "metric": m_name, **res_p})
            indep_tests.append({"pair": f"{cond_a} vs {cond_b}", "metric": m_name, **res_i})

    # Apply Holm-Bonferroni within the 6 primary tests (EOS + Rep4 across 3 pairs)
    # and also report across all 12 tests (including fixed-prefix P32/P48)
    primary_idx = [i for i, t in enumerate(paired_tests) if t["metric"] in ("eos_stop_rate_pct", "rep4_full_pct")]
    p_holm_primary_paired = holm_bonferroni([paired_tests[i]["p_raw"] for i in primary_idx])
    p_holm_all_paired = holm_bonferroni([t["p_raw"] for t in paired_tests])
    p_holm_primary_indep = holm_bonferroni([indep_tests[i]["p_raw"] for i in primary_idx])
    p_holm_all_indep = holm_bonferroni([t["p_raw"] for t in indep_tests])

    for k, i in enumerate(primary_idx):
        paired_tests[i]["p_holm_primary6"] = round(p_holm_primary_paired[k], 4)
        indep_tests[i]["p_holm_primary6"] = round(p_holm_primary_indep[k], 4)
    for i in range(len(paired_tests)):
        paired_tests[i]["p_holm_all12"] = round(p_holm_all_paired[i], 4)
        paired_tests[i]["p_raw"] = round(paired_tests[i]["p_raw"], 4)
        indep_tests[i]["p_holm_all12"] = round(p_holm_all_indep[i], 4)
        indep_tests[i]["p_raw"] = round(indep_tests[i]["p_raw"], 4)

    print("\n=== Pre-Registered Hierarchical (Seed + Prompt) Bootstrap (Paired Seeds, B=5000) ===")
    for t in paired_tests:
        p6 = f"p_holm6={t['p_holm_primary6']:.4f}" if "p_holm_primary6" in t else "p_holm6=N/A   "
        print(
            f"{t['pair']:38s} | {t['metric']:18s} | diff={t['diff']:+6.2f} "
            f"CI95=[{t['ci95'][0]:+6.2f}, {t['ci95'][1]:+6.2f}] | p_raw={t['p_raw']:.4f} | {p6} | p_holm12={t['p_holm_all12']:.4f}"
        )

    # 3. WD=0 Isolation Control (C3g vs C3b)
    wd_summary = {}
    print("\n=== WD=0 Isolation Control (C3g WD=0.0 vs C3b WD=0.01, 5 seeds) ===")
    for cond in ["C3b_lora_r16_emb", "C3g_lora_r16_emb_wd0"]:
        dolly, fw2, aoz, jcqa, jnli = [], [], [], [], []
        for s in SEEDS:
            with (RESULTS_DIR / f"{cond}_s{s}.json").open("r", encoding="utf-8") as f:
                d = json.load(f)
            m = d["metrics"]
            dolly.append(float(m["dolly_sft"]["assistant_val_ppl"]))
            fw2.append(float(m["fineweb2_unseen_bpc"]["bpc"]))
            aoz.append(float(m["aozora_ood_bpc"]["bpc"]))
            jcqa.append(float(m["jcommonsenseqa"]["acc_byte_norm_pct"]))
            jnli.append(float(m["jnli"]["acc_byte_norm_pct"]))
        wd_summary[cond] = {
            "dolly_ppl": {"mean": round(float(np.mean(dolly)), 3), "std": round(float(np.std(dolly, ddof=1)), 3)},
            "fw2_bpc": {"mean": round(float(np.mean(fw2)), 4), "std": round(float(np.std(fw2, ddof=1)), 4)},
            "aozora_bpc": {"mean": round(float(np.mean(aoz)), 4), "std": round(float(np.std(aoz, ddof=1)), 4)},
            "jcqa_norm": {"mean": round(float(np.mean(jcqa)), 2), "std": round(float(np.std(jcqa, ddof=1)), 2)},
            "jnli": {"mean": round(float(np.mean(jnli)), 2), "std": round(float(np.std(jnli, ddof=1)), 2)},
        }
        w = wd_summary[cond]
        print(
            f"{cond:22s} | Dolly={w['dolly_ppl']['mean']:.2f}±{w['dolly_ppl']['std']:.2f} "
            f"| FW2={w['fw2_bpc']['mean']:.4f}±{w['fw2_bpc']['std']:.4f} "
            f"| Aoz={w['aozora_bpc']['mean']:.4f}±{w['aozora_bpc']['std']:.4f} "
            f"| JCQA-N={w['jcqa_norm']['mean']:.2f}±{w['jcqa_norm']['std']:.2f}% "
            f"| JNLI={w['jnli']['mean']:.2f}±{w['jnli']['std']:.2f}%"
        )

    out = {
        "n_prompts": 300,
        "seeds": SEEDS,
        "gen300_summary": gen_summary,
        "hierarchical_bootstrap_paired_seeds": paired_tests,
        "hierarchical_bootstrap_indep_seeds": indep_tests,
        "wd0_isolation_5axis": wd_summary,
    }
    with OUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()

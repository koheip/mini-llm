# Embedding and Output-Head Updates in LoRA Fine-Tuning of Small Japanese Language Models: An Empirical Study of Retention and Generation

> **LaTeX Source (Overleaf / arXiv / Zenodo-ready)**: [`arxiv_paper/main.tex`](arxiv_paper/main.tex) | [`arxiv_paper/references.bib`](arxiv_paper/references.bib)
> **Scope**: 70 fine-tuning runs (65 runs in the main study + 5 additional weight-decay control runs) + 2 pretrained baseline evaluations across two small Japanese Llama-style models (`Mini-Llama3-125M`, 55 runs + 1 base across 5 seeds; `llm-jp/llm-jp-3-150m`, 15 runs + 1 base across 3 seeds), all executed locally on a single RTX 4070 Ti (12 GB) at \$0 cloud cost. Note: main-study aggregates are in `study_summary.json` / `study_summary_external.json`, and follow-up 300-prompt generation & `WD=0` control aggregates are in `gen300_wd0_summary.json`.

---

## Abstract

We investigate how updating token embeddings and output heads during LoRA-based supervised fine-tuning (SFT) affects distributional retention, downstream benchmark accuracy, and autoregressive generation behavior in small Japanese language models. Across **70 fine-tuning runs (65 main + 5 weight-decay control) and 2 pretrained baseline evaluations** using a self-pretrained 125.26M tied-embedding model (`Mini-Llama3-125M`, 5 seeds) and an independently pretrained 152.32M untied-embedding model (`llm-jp/llm-jp-3-150m`, 3 seeds):

- **Full embedding and output-head updates (`1×` LR) degrade retention and downstream accuracy**: Relative to frozen-embedding LoRA, full embedding/head updates increased held-out FineWeb-2 BPC from `2.574 → 3.260` on `Mini-Llama3-125M` (higher than 3-epoch full SFT's `3.189`) and from `2.662 → 3.954` on `llm-jp-3-150m`, while reducing JGLUE accuracy significantly below the pretrained base model (JNLI `-4.45 pt`, Holm-adjusted hierarchical bootstrap `p_holm = 0.0032` on 125M; byte-normalized JCommonsenseQA `-9.89 pt`, `p_holm = 0.0020` on `llm-jp-3-150m`).
- **Tenfold LR reduction (`0.1×` LR) mitigates but does not eliminate degradation**: Under `0.1×` head LR, FineWeb-2 BPC remained higher than frozen-embedding LoRA (`2.644` and `2.904`), and `llm-jp-3-150m` JCommonsenseQA still dropped significantly below base (`-3.87 pt`, `p_holm = 0.0024`).
- **Control-token-only updates (`5SpecTok`, `weight_decay=0.0`)**: Restricting updates to five control-token rows preserved all remaining vocabulary weights bit-for-bit (`Δ = 0.0`) and yielded BPC values close to frozen-embedding LoRA on both models (`2.565` and `2.657`). On `Mini-Llama3-125M`, this configuration showed higher mean `<eos>` stopping (`43.3%` vs `31.3%`) and lower mean 4-gram repetition (`57.1%` vs `64.8%`) across 30 greedy prompts (exploratory; improved in 3 of 5 seeds), whereas differences vs. frozen-embedding LoRA were small or mixed on `llm-jp-3-150m`.

We release our training and evaluation scripts, aggregate experimental summaries, data audit reports, unit tests, and selected model checkpoints (`Mini-Llama3-125M` Base & SFT FP16 weights).

---

## 1. Research Questions & Position Relative to Prior Work

Prior work has shown that LoRA forgets less than full fine-tuning (Biderman et al., TMLR 2024), and index-selective token updates exist in federated learning (Xu et al., 2022) and Hugging Face PEFT (`TrainableTokens` / `trainable_token_indices`). We do **not** claim selective token-row updating as a novel algorithm. Instead, this is an **empirical comparison study** addressing three questions:

1. How does updating full embedding and output-head matrices alongside LoRA affect held-out general-domain BPC and downstream JGLUE accuracy?
2. To what extent does reducing the embedding/head learning rate (`0.1×`) mitigate the observed degradation?
3. How does restricting updates to five control-token rows affect retention, downstream accuracy, and greedy generation compared with frozen and fully trainable embedding/head configurations?

---

## 2. Experimental Setup & Data Hygiene

### 2.1 Base Models (Observational Cross-Model Comparison)
Because the two models differ simultaneously in pretraining scale (`840×`), vocabulary size, tokenizer, corpus, and weight tying, cross-model comparisons are observational and do not causally isolate any single factor.

| Property | `Mini-Llama3-125M` (Primary) | `llm-jp/llm-jp-3-150m` (External) |
|---|---:|---:|
| Total parameters | `125,264,640` (125.26M) | `152,318,464` (152.32M) |
| Pretraining corpus & scale | 2.500B tokens (`FineWeb-2 jpn_Jpan`) | 2.1T tokens (NII LLM-jp v3) |
| Vocabulary size | `32,000` (BPE) | `99,584` (SentencePiece) |
| Weight tying | Tied | Untied |
| Embedding + LM-head share | 24.58M (19.6%) | 101.97M (66.9%) |
| Runs (+ baseline) | 55 SFT runs (+ 1 base, 5 seeds) | 15 SFT runs (+ 1 base, 3 seeds) |

### 2.2 Deduplication, Checksums & Contamination Audit (`data_audit.json`)
- SFT corpus: `kunishou/databricks-dolly-15k-ja`, NFKC-normalized & prompt-deduplicated (`15,015 → 14,798`, `-217` duplicates), fixed 95/5 split (`14,059` train / `739` val, seed 42), prompt tokens masked (`-100`).
- 16-char n-gram contamination audit: Dolly vs. JCommonsenseQA `0 / 1,119 (0.000%)`; Dolly vs. JNLI `1 / 2,434 (0.041%)`; FineWeb-2 replay vs. JGLUE `0.000%`.
- Statistical testing: Two-level **hierarchical bootstrap** (`B = 5,000`, resampling both training seeds and evaluation items with replacement) with conservative Phipson–Smyth p-values (floor `2/(B+1) = 0.0004`) + **Holm–Bonferroni** adjustment (`p_holm`) within each comparison family, plus per-seed exact McNemar tests.

---

## 3. Primary Study: `Mini-Llama3-125M` (5 Seeds)

| Condition | Trainable | Dolly PPL ↓ | Struct / Creat ↓ | FW2 BPC ↓ | Aozora BPC ↓ | JCQA-N ↑ | JNLI ↑ | 4-g Rep ↓ | `<eos>` Stop ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`C0_base`** | 0 | 27.19 | 15.01 / 39.52 | 2.470 | 3.757 | 43.70% | 46.96% | 85.9% | 0.0% |
| `C1_full_sft_3ep` | 100.0% | `23.58 ± 0.12` | `10.23 / 43.56` | `3.189 ± 0.007` | `4.599 ± 0.006` | `44.24 ± 0.34%` | `48.82 ± 3.70%` | `55.2 ± 6.0%` | `43.3 ± 6.7%` |
| `C2_full_sft_1ep` | 100.0% | `18.43 ± 0.06` | `8.75 / 31.51` | `2.747 ± 0.002` | `4.020 ± 0.007` | `45.99 ± 0.81%` | `49.68 ± 1.57%` | `60.4 ± 4.6%` | `34.7 ± 6.9%` |
| `C4_replay_20pct` | 100.0% | `23.47 ± 0.13` | `10.22 / 43.15` | `3.136 ± 0.009` | `4.616 ± 0.026` | `45.06 ± 0.26%` | `50.16 ± 3.80%` | **`45.3 ± 6.4%`** | **`52.0 ± 7.3%`** |
| `C5_kl_anchor` | 100.0% | `21.40 ± 0.10` | `9.51 / 38.53` | `2.934 ± 0.004` | `4.368 ± 0.007` | `45.36 ± 0.53%` | `52.08 ± 1.97%` | `59.6 ± 8.8%` | `33.3 ± 10.3%` |
| `C3_lora_r16_3ep` | 2.77% | `18.05 ± 0.03` | `8.71 / 29.72` | `2.574 ± 0.003` | `3.861 ± 0.002` | **`47.36 ± 0.17%`** | `53.34 ± 1.55%` | `64.8 ± 12.1%` | `31.3 ± 13.6%` |
| `C3b_lora_r16_emb` (`1×` LR) | 22.39% | `21.98 ± 0.04` | `10.00 / 39.93` | `3.260 ± 0.005` | `4.573 ± 0.006` | `42.56 ± 0.50%` | `42.51 ± 2.30%` | `63.0 ± 8.8%` | `38.0 ± 11.2%` |
| `C3d_lora_r16_low` (`0.1×` LR) | 22.39% | `18.00 ± 0.01` | `8.67 / 30.11` | `2.644 ± 0.004` | `3.919 ± 0.003` | `47.29 ± 0.23%` | `51.29 ± 1.75%` | `63.2 ± 11.0%` | `35.3 ± 9.9%` |
| `C3e_lora_r16_003` (`0.03×` LR) | 22.39% | **`17.80 ± 0.03`** | **`8.62 / 29.46`** | `2.590 ± 0.003` | `3.876 ± 0.002` | **`47.74 ± 0.53%`** | `53.32 ± 1.14%` | `64.2 ± 13.1%` | `34.7 ± 13.7%` |
| `C3f_lora_r16_001` (`0.01×` LR) | 22.39% | `17.88 ± 0.02` | `8.65 / 29.50` | `2.578 ± 0.004` | `3.866 ± 0.002` | `47.56 ± 0.30%` | `53.29 ± 1.31%` | `63.7 ± 11.1%` | `35.3 ± 12.8%` |
| `C3c_lora_r16_spc` (`5SpecTok`) | 2.78% | `18.02 ± 0.02` | `8.70 / 29.70` | **`2.565 ± 0.009`** | **`3.858 ± 0.004`** | `46.74 ± 0.44%` | **`53.80 ± 1.27%`** | `57.1 ± 4.0%` | `43.3 ± 6.2%` |

![Pareto Frontier on Mini-Llama3-125M](figures/fig_sft_pareto_frontier.png)

![Multi-Axis Comparison on Mini-Llama3-125M](figures/fig_sft_multiaxis_tradeoff.png)

### Key Hierarchical Bootstrap + Holm–Bonferroni Results (`Mini-Llama3-125M`)
- `C3b` (`1×` LR) vs. Base: `JNLI -4.45 pt` (`hier 95% CI [-7.02, -2.09]`, `p_holm = 0.0040`, 5/5 McNemar `p < 0.05`).
- `C3c` (`5SpecTok`) vs. `C3b` (`1×` LR): `JCQA-N +4.18 pt` (`[+2.25, +6.24]`, `p_holm = 0.0020`), `JNLI +11.30 pt` (`[+8.69, +13.95]`, `p_holm = 0.0020`).
- `C3c` (`5SpecTok`) vs. `C3d` (`0.1×` LR): `JNLI +2.51 pt` (`[+0.55, +4.38]`, uncorrected `p = 0.0168`, **`p_holm = 0.0672` — not significant after Holm correction**); `JCQA-N -0.55 pt` (`p_holm = 0.390`, n.s.).
- `C3e` (`0.03×` LR) & `C3f` (`0.01×` LR): Recover unseen BPC (`2.590` and `2.578`) and achieve the lowest Dolly Val PPL (`17.80`) and highest JCQA-N (`47.74%`), showing that head LR largely accounts for static retention degradation on the 125M model, while exploratory greedy generation remains at `63.7–64.2%` repetition / `34.7–35.3%` `<eos>` stop.
- `C3c` (`5SpecTok`) vs. `C3` (frozen LoRA): `JCQA-N -0.63 pt` (`p_holm = 0.2064`, n.s.); `JNLI +0.46 pt` (`p_holm = 1.0000`, n.s.). On 30 greedy prompts (exploratory), `C3c` improved over `C3` in 3 of 5 seeds, with `3.0×` smaller sample std on 4-gram repetition (`±12.1% → ±4.0%`, `~9.2×` smaller sample variance).
- **Negative Result (`C4_replay_20pct`)**: Cycling 10,560 draws over 884 replay chunks (~12 passes) drove replay loss `3.73 → 0.52` (pool memorization), failing to preserve unseen BPC (`3.136` vs `3.189`), though achieving the best greedy decoding (`Rep4 45.3%`, `EOS 52.0%`).

---

## 4. External Replication: `llm-jp/llm-jp-3-150m` (3 Seeds)

| Condition | Trainable | Dolly PPL ↓ | Struct / Creat ↓ | FW2 BPC ↓ | Aozora BPC ↓ | JCQA Raw / N ↑ | JNLI ↑ | 4-g Rep ↓ | `<eos>` Stop ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`E0_base`** | 0 | 23.52 | 12.08 / 35.77 | 2.421 | 3.626 | 51.39% / 37.71% | 30.07% | 84.6% | 0.0% |
| `E1_full_sft_3ep` | 100.0% | `34.26 ± 0.15` | `14.94 / 66.68` | `4.397 ± 0.155` | `5.585 ± 0.017` | `29.49% / 26.87%` | `23.14 ± 5.80%` | `27.3 ± 2.6%` | `67.8 ± 6.9%` |
| `E2_lora_r16_3ep` | 1.48% | `16.62 ± 0.04` | `7.63 / 28.69` | `2.662 ± 0.005` | `3.958 ± 0.011` | `53.56% / 37.83%` | `30.65 ± 0.85%` | `29.0 ± 0.9%` | `72.2 ± 3.9%` |
| `E3_lora_fullhead` (`1×` LR) | 68.43% | `33.75 ± 0.22` | `15.63 / 62.32` | `3.954 ± 0.002` | `5.345 ± 0.015` | `28.63% / 27.82%` | `26.25 ± 3.33%` | `28.0 ± 3.8%` | `76.7 ± 6.7%` |
| `E3b_lora_fullhead` (`0.1×` LR) | 68.43% | `18.14 ± 0.02` | `8.33 / 32.08` | `2.904 ± 0.003` | `4.249 ± 0.014` | `42.51% / 33.84%` | **`30.71 ± 0.91%`** | **`23.5 ± 3.6%`** | **`77.8 ± 1.9%`** |
| `E4_lora_spectok` (`5SpecTok`) | 1.49% | **`16.58 ± 0.02`** | **`7.61 / 28.59`** | **`2.657 ± 0.004`** | **`3.956 ± 0.009`** | **`53.56% / 38.37%`** | `30.47 ± 0.51%` | `31.0 ± 6.7%` | `73.3 ± 5.8%` |

![Cross-Model Comparison: Mini-Llama3-125M vs llm-jp-3-150m](figures/fig_cross_model_paradox.png)

### Key Hierarchical Bootstrap + Holm–Bonferroni Results (`llm-jp-3-150m`)
- `E3` (`1×` LR) vs. Base: `JCQA-N -9.89 pt` (`hier 95% CI [-12.42, -7.39]`, `p_holm = 0.0020`, 3/3 McNemar).
- `E3b` (`0.1×` LR) vs. Base: `JCQA-N -3.87 pt` (`[-5.93, -1.88]`, `p_holm = 0.0024`, 3/3 McNemar).
- `E4` (`5SpecTok`) vs. `E3b` (`0.1×` LR): `JCQA-N +4.53 pt` (`[+2.77, +6.29]`, `p_holm = 0.0012`, 3/3 McNemar).
- `E4` (`5SpecTok`) vs. `E2` (frozen LoRA): differences are small and non-significant on JGLUE (`JCQA-N +0.54 pt`, `p_holm = 0.283`; `JNLI -0.18 pt`, `p_holm = 1.000`), and `E4` has slightly higher repetition (`31.0%` vs `29.0%`).

---

## 5. Implementation Note & Limitations

- **AdamW Weight Decay on Masked Embeddings**: Masking gradients (`grad * mask`) alone does not prevent decoupled weight decay `(1 - lr * wd)` from shrinking frozen rows; placing the masked embedding table in a `weight_decay=0.0` parameter group guarantees `max |ΔW_lexical| = 0.0` (verified via assertions and `pytest`). Note that invariant lexical weights do **not** imply invariant output probabilities, since LoRA modifies hidden states entering the head.
- **Limitations**: Non-causal cross-model differences; only `1.0×` and `0.1×` head LR reported here (finer `0.03× / 0.01×` sweep in progress); 125M–155M scale; single SFT dataset (`Dolly-15k-ja`); 30-prompt exploratory greedy generation without human evaluation; reserved token ID reuse on `llm-jp-3-150m`; JGLUE 0-shot scoring not cross-checked against `lm-evaluation-harness`.
- **Released Artifacts**: Training/eval scripts, aggregate JSON summaries, data audit, unit tests (`pytest` 8/8), and `Mini-Llama3-125M` Base & SFT FP16 checkpoints. Per-seed raw item-level logs and all 70 fine-tuned checkpoints are not hosted due to storage constraints.


---

## Pre-Registered 300-Prompt Generation & Weight-Decay Isolation (`Mini-Llama3-125M`, 5 Seeds)

To test whether the 30-prompt generation trends hold at scale and whether decoupled weight decay confounds full-head forgetting, we ran 25 additional evaluations (7,500 greedy generations across 300 stratified unseen prompts) and a 5-seed `WD=0` full-head isolation control (`C3g_lora_r16_emb_wd0`), bringing the full study to **70 fine-tuning runs + 2 baselines = 72 models**.

### 1. Weight-Decay Isolation (`C3g` vs `C3b`, 5 seeds)
| Condition | Dolly PPL ↓ | FW2 BPC ↓ | Aozora BPC ↓ | JCQA-N ↑ | JNLI ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `C3b_lora_r16_emb` (1.0x LR, WD=0.01) | 21.98 ± 0.04 | 3.2595 ± 0.0047 | 4.5729 ± 0.0061 | 42.56 ± 0.50% | 42.51 ± 2.30% |
| `C3g_lora_r16_emb_wd0` (1.0x LR, WD=0.00) | 21.98 ± 0.04 | 3.2592 ± 0.0049 | 4.5727 ± 0.0064 | 42.61 ± 0.51% | 42.39 ± 2.12% |

Setting embedding/head weight decay to `0.0` yields virtually identical forgetting, ruling out weight decay as the primary driver.

### 2. Pre-Registered 300-Prompt Stratified Generation (5 seeds, 7,500 generations)
| Condition | `<eos>` Stop % ↑ | MaxHit % ↓ | Empty % ↓ | Mean Len | Rep4 Full % ↓ | Rep4@32 % ↓ | Rep4@48 % ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C3_lora_r16_3ep` (Frozen) | 31.73 ± 5.26 | 68.27 ± 5.26 | 3.80 ± 1.71 | 72.24 ± 4.39 | 64.62 ± 4.41 | 67.46 ± 4.06 | 77.86 ± 2.61 |
| `C3c_lora_r16_spc` (5SpecTok) | 36.53 ± 3.47 | 63.47 ± 3.47 | 5.93 ± 2.38 | 68.48 ± 2.94 | 61.08 ± 2.47 | 66.02 ± 1.97 | 77.26 ± 1.40 |
| `C3e_lora_r16_003` (0.03x) | 33.20 ± 4.42 | 66.80 ± 4.42 | 4.47 ± 1.82 | 71.27 ± 3.91 | 63.68 ± 4.31 | 66.79 ± 3.77 | 77.68 ± 2.30 |
| `C3f_lora_r16_001` (0.01x) | 31.33 ± 5.43 | 68.67 ± 5.43 | 3.93 ± 2.11 | 72.57 ± 4.49 | 65.10 ± 4.44 | 67.69 ± 4.17 | 78.06 ± 2.76 |
| `C3g_lora_r16_emb_wd0` (1x, WD=0) | 31.67 ± 2.62 | 68.33 ± 2.62 | 5.00 ± 1.67 | 72.95 ± 1.46 | 65.07 ± 1.37 | 63.69 ± 4.12 | 75.20 ± 2.80 |

- **Paired hierarchical `(seed + prompt)` bootstrap (`B=5,000`) + Holm–Bonferroni (6 primary tests)**:
  - `C3c vs C3`: `<eos>` `+4.80 pt` (95% CI `[+0.07, +9.33]`, `p_raw=0.0476`, `p_holm6=0.1428`); `Rep4` `-3.54 pt` (95% CI `[-7.06, -0.21]`, `p_raw=0.0344`, `p_holm6=0.1376`).
  - `C3c vs C3e (0.03x)`: `<eos>` `+3.33 pt` (`p_raw=0.0936`, `p_holm6=0.1872`); `Rep4` `-2.60 pt` (`p_raw=0.1164`, `p_holm6=0.1872`).
  - `C3c vs C3f (0.01x)`: `<eos>` `+5.20 pt` (`p_raw=0.0244`, `p_holm6=0.1220`); `Rep4` `-4.02 pt` (`p_raw=0.0176`, `p_holm6=0.1056`).
- **Length-control finding**: Fixed-prefix `Rep4@32` and `Rep4@48` are virtually unchanged across `C3, C3c, C3e, C3f` (`p_raw >= 0.21`), indicating that the lower full-sequence repetition under `C3c` is primarily mediated by earlier `<eos>` termination (including a +2.13pt higher empty-response rate).

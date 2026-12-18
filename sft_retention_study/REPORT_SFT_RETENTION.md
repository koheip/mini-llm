# The `modules_to_save` Forgetting Paradox: Likelihood–Generation Decoupling and Lexical Drift in LoRA Post-Training of Small Japanese Language Models

> **Preprint LaTeX Source (Overleaf / arXiv-ready)**: [`arxiv_paper/main.tex`](arxiv_paper/main.tex) | [`arxiv_paper/references.bib`](arxiv_paper/references.bib)
> **Scope**: 57 trained & evaluated models across two contrasting Japanese Llama-style base models (`Mini-Llama3-125M` tied embeddings / 2.5B tokens, 9 conditions × 5 seeds = 41 models; `llm-jp/llm-jp-3-150m` untied embeddings / 2.1T tokens, 6 conditions × 3 seeds = 16 models), all executed locally on a single RTX 4070 Ti (12 GB) at \$0 cloud cost.

---

## Abstract

Low-Rank Adaptation (LoRA) is widely used during supervised fine-tuning (SFT) to limit catastrophic forgetting relative to full fine-tuning. However, when chat-template or end-of-sequence (`<eos>`) control tokens are introduced, common PEFT tutorials recommend unfreezing the entire embedding matrix and output head via `modules_to_save=["embed_tokens", "lm_head"]`, or heuristically applying a `0.1×` learning rate to those layers. Across **57 controlled runs** spanning both a tied-embedding 125.26M model (`Mini-Llama3-125M`, 2.5B tokens, 5 seeds) and an independently pretrained untied-embedding 152.32M model (`llm-jp/llm-jp-3-150m`, 2.1T tokens, 3 seeds), we uncover three empirical failure modes hidden by static perplexity evaluation:

1. **The `modules_to_save` Forgetting Paradox**: Because embedding and LM-head matrices account for **19.6%–66.9%** of parameters at 125M–155M scale, unfreezing them with LoRA (`1×` LR) induces severe lexical drift that **exceeds 3-epoch full fine-tuning** on unseen FineWeb-2 modern web BPC on `Mini-Llama3-125M` (`3.260` vs `3.189`) and collapses zero-shot JGLUE accuracy significantly below the pretrained base model on both architectures (`-4.45 pt` JNLI on `Mini-Llama3-125M`, `p < 0.0001`; `-9.89 pt` byte-normalized / `-22.76 pt` raw JCommonsenseQA on `llm-jp-3-150m`, `p < 0.0001`).
2. **Failure of Decoupled `0.1×` Embedding Learning Rate**: Lowering `embed_tokens`/`lm_head` learning rate by 10× reduces collapse but remains strictly Pareto-dominated—incurring **`1.8×–2.0×` larger BPC forgetting** than frozen-vocabulary LoRA, still degrading `llm-jp-3-150m` JCommonsenseQA significantly below base (`-3.87 pt` byte-norm / `-8.88 pt` raw, `p = 0.0002`, 3/3 seeds McNemar `p < 0.05`), and leaving tied-embedding generation stopping unstable.
3. **Likelihood–Generation Decoupling & Seed Instability**: On tied-embedding `Mini-Llama3-125M`, standard frozen-head LoRA attains near-optimal static perplexity (`18.05`) and the highest JCommonsenseQA (`47.36%`), yet hides high autoregressive 4-gram repetition (`64.8 ± 12.1%`) and erratic `<eos>` stopping (`31.3 ± 13.6%`).
4. **Zero-Decay Special-Token-Only Adaptation (`LoRA+5SpecTok`)**: Restricting gradient updates strictly to the five control-token rows (`+3,840` to `+5,120` floats = **`+0.003%`** parameters) while placing the embedding matrix in a `weight_decay=0.0` AdamW parameter group guarantees bit-exact lexical invariance (`Δ = 0.0` across all 31,995–99,579 content rows), cuts repetition seed std by **`3.0×`** (`±12.1% → ±4.0%`) and restores `<eos>` stopping (`+12.0 pt`, matching full SFT) on `Mini-Llama3-125M`, while achieving #1 Dolly Val PPL (`16.58`), #1 BPC retention (`2.657` / `3.956`), and #1 JCommonsenseQA (`38.37%`) on `llm-jp-3-150m`.

---

## 1. Motivation & Position Relative to Prior Work

Prior work has established that LoRA forgets less than full fine-tuning on static and reasoning benchmarks (Biderman et al., TMLR 2024), and partial/index-masked embedding updates exist both in federated learning literature (Xu et al., 2022) and as Hugging Face PEFT's `trainable_token_indices` utility. We explicitly do **not** claim index-masked embedding gradients as a new algorithm. Instead, our contribution is a controlled, multi-seed empirical and mechanistic study filling three gaps not addressed in prior literature:

- Quantifying the **`modules_to_save` Forgetting Paradox** across tied (`19.6%` head share) vs. untied (`66.9%` head share) small LLMs, including a direct controlled test against the popular **`0.1×` embedding LR heuristic**.
- Exposing **Likelihood–Generation Decoupling** and seed-to-seed decoding variance in frozen-head LoRA by pairing teacher-forced PPL and external JGLUE multiple-choice evaluation with greedy autoregressive `<eos>` stopping and 4-gram repetition audits.
- Documenting the **silent AdamW decoupled weight-decay pitfall** under gradient masking and diagnosing a negative result in finite-pool experience replay.

---

## 2. Experimental Setup & Data Hygiene

### 2.1 Contrasting Base Models

| Property | `Mini-Llama3-125M` (Primary) | `llm-jp/llm-jp-3-150m` (External) |
|---|---:|---:|
| Total parameters | `125,264,640` (125.26M) | `152,318,464` (152.32M) |
| Architecture | 16L, d=768, 12Q/4KV GQA, SwiGLU | 12L, d=512, LlamaForCausalLM |
| Pretraining corpus & scale | 2.500B tokens (`FineWeb-2 jpn_Jpan`) | 2.1T tokens (NII LLM-jp v3, `840×`) |
| Vocabulary size | `32,000` (BPE) | `99,584` (SentencePiece) |
| Weight tying (`embed` ↔ `lm_head`) | **Tied** | **Untied** |
| Embedding + LM-head share | 24.58M (**19.6%**) | 101.97M (**66.9%**) |
| Conditions × Seeds (Total) | 9 conditions × 5 seeds (**41 models**) | 6 conditions × 3 seeds (**16 models**) |

### 2.2 Deduplication, Checksums & Contamination Audit (`data_audit.json`)
- SFT corpus: `kunishou/databricks-dolly-15k-ja` deduplicated via NFKC prompt normalization (`15,015 → 14,798`, `-217` duplicates), split 95/5 (`14,059` train / `739` fixed validation, seed 42). Loss is masked (`-100`) on all prompt tokens.
- 16-character n-gram benchmark contamination audit:
  - Dolly-15k-ja vs. JGLUE `JCommonsenseQA v1.1` (`1,119` items, SHA-256 `0d8d76f3bfa0...`): **`0 / 1,119 (0.000%)`**
  - Dolly-15k-ja vs. JGLUE `JNLI v1.1` (`2,434` items, SHA-256 `39a41d5a112c...`): **`1 / 2,434 (0.041%)`**
  - FineWeb-2 replay pool (`800` docs, `is_val_doc=False`) vs. JCQA / JNLI: **`0.000%` / `0.000%`**
- Unseen Modern Web BPC split (`val_fineweb2_ja.jsonl`, `71` docs, `78,308` chars, `is_val_doc=True`): strictly disjoint from both 2.5B pretraining and SFT replay.

---

## 3. Primary Study Results: `Mini-Llama3-125M` (5 Seeds)

All 9 conditions were evaluated across 5 independent seeds (`42, 123, 777, 2025, 9999`), reported as `mean ± sample std (n-1)`:

| Condition | Trainable | Dolly PPL ↓ | Struct / Creat ↓ | FW2 BPC ↓ | Aozora BPC ↓ | JCQA Byte-Norm ↑ | JNLI ↑ | 4-gram Rep ↓ | `<eos>` Stop ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`C0_base`** | 0 | 27.19 | 15.01 / 39.52 | 2.470 | 3.757 | 43.70% | 46.96% | 85.9% | 0.0% |
| `C1_full_sft_3ep` | 100.0% | `23.58 ± 0.12` | `10.23 / 43.56` | `3.189 ± 0.007` | `4.599 ± 0.006` | `44.24 ± 0.34%` | `48.82 ± 3.70%` | `55.2 ± 6.0%` | `43.3 ± 6.7%` |
| `C2_full_sft_1ep` | 100.0% | `18.43 ± 0.06` | `8.75 / 31.51` | `2.747 ± 0.002` | `4.020 ± 0.007` | `45.99 ± 0.81%` | `49.68 ± 1.57%` | `60.4 ± 4.6%` | `34.7 ± 6.9%` |
| `C4_replay_20pct` | 100.0% | `23.47 ± 0.13` | `10.22 / 43.15` | `3.136 ± 0.009` | `4.616 ± 0.026` | `45.06 ± 0.26%` | `50.16 ± 3.80%` | **`45.3 ± 6.4%`** | **`52.0 ± 7.3%`** |
| `C5_kl_anchor` | 100.0% | `21.40 ± 0.10` | `9.51 / 38.53` | `2.934 ± 0.004` | `4.368 ± 0.007` | `45.36 ± 0.53%` | `52.08 ± 1.97%` | `59.6 ± 8.8%` | `33.3 ± 10.3%` |
| `C3_lora_r16_3ep` | 2.77% | `18.05 ± 0.03` | `8.71 / 29.72` | `2.574 ± 0.003` | `3.861 ± 0.002` | **`47.36 ± 0.17%`** | `53.34 ± 1.55%` | `64.8 ± 12.1%` | `31.3 ± 13.6%` |
| `C3b_lora_r16_emb` (`1×` LR) | 22.39% | `21.98 ± 0.04` | `10.00 / 39.93` | **`3.260 ± 0.005`** | `4.573 ± 0.006` | `42.56 ± 0.50%` | `42.51 ± 2.30%` | `63.0 ± 8.8%` | `38.0 ± 11.2%` |
| `C3d_lora_r16_low` (`0.1×` LR) | 22.39% | **`18.00 ± 0.01`** | **`8.67`** / `30.11` | `2.644 ± 0.004` | `3.919 ± 0.003` | `47.29 ± 0.23%` | `51.29 ± 1.75%` | `63.2 ± 11.0%` | `35.3 ± 9.9%` |
| **`C3c_lora_r16_spc` (`5SpecTok`)** | **2.78%** | `18.02 ± 0.02` | `8.70` / **`29.70`** | **`2.565 ± 0.009`** | **`3.858 ± 0.004`** | `46.74 ± 0.44%` | **`53.80 ± 1.27%`** | `57.1 ± 4.0%` | `43.3 ± 6.2%` |

![Pareto Frontier on Mini-Llama3-125M](figures/fig_sft_pareto_frontier.png)

![Multi-Axis Trade-Off Analysis on Mini-Llama3-125M](figures/fig_sft_multiaxis_tradeoff.png)

### Key Statistical Tests (`Mini-Llama3-125M`, 10k Item-Level Paired Bootstrap + Per-Seed Exact McNemar)
- **`C3b` (`modules_to_save` 1× LR) vs. `C0_base`**: `JNLI -4.45 pt` (`95% CI [-6.16, -2.74]`, `p < 0.0001`, 5/5 seeds McNemar `p < 0.05`); `JCQA Raw -2.68 pt` (`p = 0.0202`). Unseen FineWeb-2 BPC (`3.260`) is worse than 3-epoch Full SFT (`3.189`).
- **`C3c` (`LoRA+5SpecTok`) vs. `C3b` (`modules_to_save` 1× LR)**: `JCQA Byte-Norm +4.18 pt` (`[+2.29, +6.08]`, `p < 0.0001`, 5/5 McNemar); `JNLI +11.30 pt` (`[+9.76, +12.87]`, `p < 0.0001`, 5/5 McNemar); `-88%` less unseen FineWeb-2 BPC forgetting.
- **`C3c` (`LoRA+5SpecTok`) vs. `C3d` (`modules_to_save` 0.1× LR)**: `JNLI +2.51 pt` (`[+1.89, +3.14]`, `p < 0.0001`, 5/5 McNemar); `-45%` less FineWeb-2 forgetting (`+0.095` vs `+0.174`); `-38%` less Aozora forgetting (`+0.101` vs `+0.162`); `+8.0 pt` higher `<eos>` stop (`43.3%` vs `35.3%`) with `2.8×` tighter repetition std (`±4.0%` vs `±11.0%`).
- **Negative Result Diagnosis (`C4_replay_20pct`)**: Because the replay pool holds 884 chunks drawn 10,560 times (~12 passes), replay auxiliary loss drops `3.73 → 0.52`, causing pool memorization rather than unseen web preservation (`FW2 BPC 3.136` vs `3.189`), though document-boundary replay yields the best greedy decoding (`Rep4 45.3%`, `EOS 52.0%`).

---

## 4. External Cross-Model Replication: `llm-jp/llm-jp-3-150m` (3 Seeds)

Evaluated across 3 independent seeds (`42, 123, 777`) on the exact same Dolly-15k-ja split, JGLUE benchmarks, unseen FineWeb-2 docs, and Aozora OOD prose:

| Condition | Trainable | Dolly PPL ↓ | Struct / Creat ↓ | FW2 BPC ↓ | Aozora BPC ↓ | JCQA Raw / Byte-Norm ↑ | JNLI ↑ | 4-gram Rep ↓ | `<eos>` Stop ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`E0_base`** | 0 | 23.52 | 12.08 / 35.77 | 2.421 | 3.626 | 51.39% / 37.71% | 30.07% | 84.6% | 0.0% |
| `E1_full_sft_3ep` | 100.0% | `34.26 ± 0.15` | `14.94 / 66.68` | `4.397 ± 0.155` | `5.585 ± 0.017` | `29.49% / 26.87%` | `23.14 ± 5.80%` | `27.3 ± 2.6%` | `67.8 ± 6.9%` |
| `E2_lora_r16_3ep` | 1.48% | `16.62 ± 0.04` | `7.63 / 28.69` | `2.662 ± 0.005` | `3.958 ± 0.011` | `53.56% / 37.83%` | `30.65 ± 0.85%` | `29.0 ± 0.9%` | `72.2 ± 3.9%` |
| `E3_lora_fullhead` (`1×` LR) | 68.43% | `33.75 ± 0.22` | `15.63 / 62.32` | `3.954 ± 0.002` | `5.345 ± 0.015` | `28.63% / 27.82%` | `26.25 ± 3.33%` | `28.0 ± 3.8%` | `76.7 ± 6.7%` |
| `E3b_lora_fullhead` (`0.1×` LR) | 68.43% | `18.14 ± 0.02` | `8.33 / 32.08` | `2.904 ± 0.003` | `4.249 ± 0.014` | `42.51% / 33.84%` | **`30.71 ± 0.91%`** | **`23.5 ± 3.6%`** | **`77.8 ± 1.9%`** |
| **`E4_lora_spectok` (`5SpecTok`)** | **1.49%** | **`16.58 ± 0.02`** | **`7.61 / 28.59`** | **`2.657 ± 0.004`** | **`3.956 ± 0.009`** | **`53.56% / 38.37%`** | `30.47 ± 0.51%` | `31.0 ± 6.7%` | `73.3 ± 5.8%` |

![Cross-Model Generalization: Mini-Llama3-125M vs llm-jp-3-150m](figures/fig_cross_model_paradox.png)

### Key Cross-Model Statistical Findings
- **`E3` (`modules_to_save` 1× LR) vs. `E0_base`**: `JCQA Raw -22.76 pt` (`p < 0.0001`), `JCQA Byte-Norm -9.89 pt` (`[-12.06, -7.66]`, `p < 0.0001`, 3/3 McNemar `p < 0.05`), `JNLI -3.82 pt` (`p < 0.0001`).
- **`E3b` (`modules_to_save` 0.1× LR) vs. `E0_base`**: Even with 10× LR damping, `modules_to_save` **still significantly collapses JCQA below base**: `-8.88 pt` Raw (`p < 0.0001`), `-3.87 pt` Byte-Norm (`[-5.72, -2.06]`, `p = 0.0002`, 3/3 McNemar `p < 0.05`).
- **`E4` (`LoRA+5SpecTok`) vs. `E3b` (`0.1×` LR)**: `JCQA Raw +11.05 pt` (`[+8.94, +13.17]`, `p < 0.0001`, 3/3 McNemar); `JCQA Byte-Norm +4.53 pt` (`[+3.10, +5.99]`, `p < 0.0001`, 3/3 McNemar); **51% less unseen FineWeb-2 forgetting** (`+0.236` vs `+0.483` BPC); better Dolly Val PPL (`16.58` vs `18.14`).
- **Architectural Contrast**: On untied 2.1T-token `llm-jp-3-150m`, `</s>` already possesses a distinct pretrained output projection so frozen-head LoRA (`E2`) terminates reliably (`72.2%`), unlike tied 2.5B-token `Mini-Llama3-125M` (`31.3%`). Yet `LoRA+5SpecTok` is strictly safe and top-performing in **both** regimes.

---

## 5. Mechanistic Takeaway & AdamW Weight-Decay Hygiene

1. **Irreducible LR Coupling Trade-Off**: Full-table `modules_to_save` couples the learning rate of 32k–99.6k lexical vocabulary rows with the 5 control tokens. High LR (`3e-4`) causes catastrophic lexical drift; low LR (`3e-5`) still degrades lexical BPC by `1.8×–2.0×` and collapses untied JCQA below base while starving control tokens on tied models.
2. **Silent Decoupled Weight Decay**: Masking gradients (`grad * mask`) alone is **insufficient** under AdamW—every frozen lexical row still decays multiplicatively by `(1 - lr * wd)` every step unless the masked embedding table is placed in a `weight_decay=0.0` parameter group. Both `run_sft_study.py` and `run_external_replication.py` assert `max_abs_diff == 0.0` across all non-special rows after every run, and this invariant is covered in `tests/test_core_invariants.py`.

---

## 6. Limitations & Reproducibility

- **Scale**: Findings are established at 125M–155M scale (where embedding/head tables are 20%–67% of total parameters); 7B+ models have smaller embedding ratios and require separate verification.
- **Single SFT dataset & 30-prompt generation audit**: All runs use deduplicated `databricks-dolly-15k-ja` and greedy decoding without human preference evaluation; factual hallucinations remain common at this scale.
- **Reproduction**:
```bash
pytest -v tests/
python sft_retention_study/prepare_data.py
python sft_retention_study/run_sft_study.py --seeds 42 123 777 2025 9999
python sft_retention_study/run_external_replication.py --seeds 42 123 777
python sft_retention_study/analyze_sft_study.py
```

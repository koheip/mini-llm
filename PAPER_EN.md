# From-Scratch Japanese Miniature Transformers as a Transparent Laboratory: Empirical Studies on White-Box Knowledge Distillation, Model Collapse Prevention via Self-Distillation, and Verifiable Reasoning Self-Improvement

**Author**: koheip  
**Compute Environment**: Single consumer GPU (NVIDIA GeForce RTX 4070 Ti, 12GB VRAM; PyTorch 2.11.0+cu128, BF16 AMP + FlashAttention SDPA)  
**Resources**:
- Live In-Browser Pure-JS Demo: https://huggingface.co/spaces/koheip/mini-gpt-ja-demo
- Hugging Face Model Hub & Weights: https://huggingface.co/koheip/mini-gpt-ja
- Source Code & Reproducibility Scripts: https://github.com/koheip/mini-llm

---

## Abstract

Three central themes dominate modern Large Language Model (LLM) research: **knowledge distillation** from large teachers into compact students, **model collapse** under recursive self-training, and **verifiable reasoning self-improvement** (STaR / DeepSeek-R1). Studying these phenomena in multi-billion-parameter black-box pipelines makes controlled ablation difficult for individual researchers. In this work, we build a transparent, dependency-minimal laboratory of from-scratch Japanese Decoder-only Transformers (**Mini-GPT**, 266K–5.4M parameters) implemented purely in PyTorch and systematically investigate all three phenomena on a single consumer GPU (RTX 4070 Ti):

1. **Experiment A — White-Box Knowledge Distillation Ablation**: On a 251,470-character classic Japanese literature corpus (Natsume Soseki's *Kokoro* and *Botchan*, vocabulary $V = 2{,}465$), we distill a 5.40M-parameter Teacher (20.64 MB) into a 266K-parameter Student (1.03 MB, **4.9% / 1/20th size**). Under identical architecture, initialization seed, and training budget, `Forward-KL (T=1.0, α=0.5)` lowers unseen Validation Perplexity from $21.78 \to 20.35$ ($-1.43$), raises Top-1 accuracy from $37.41\% \to 38.72\%$ ($+1.31\text{pt}$), **recovers 67.1% of the Teacher–Student perplexity gap**, achieves **2.0× step efficiency**, and runs **1.73× faster**. We further empirically confirm high-temperature flat-tail dilution ($T=2.0$) in large character vocabularies and the mode-seeking Top-1 vs. Perplexity trade-off of `Reverse-KL` (MiniLLM).
2. **Experiment B — 10-Generation Model Collapse & Self-Distilled RSI**: Recursively training a 1.12M-parameter model for 10 generations solely on self-generated text reproduces exponential Model Collapse (*Nature*, 2024): unseen human Validation Perplexity explodes from $19.25 \to 689.77$ ($35.8\times$) and active vocabulary drops by $44.6\%$. Crucially, unregularized Best-of-3 RSI exhibits severe **Reward Hacking (Goodhart's Law)**: its heuristic self-reward climbs to $99.69/100$ (highest of all conditions) while real-text Validation Perplexity explodes to $697.62$ and Distinct-3 diversity collapses from $58.43\% \to 20.33\%$. Anchoring Best-of-3 RSI with Experiment A's optimal **`Forward-KL (T=1.0)` self-distillation objective** stabilizes all 10 generations at **ValPPL $25.45$ (99.1% collapse suppression)**, retaining $48.05\%$ Distinct-3 diversity ($2.36\times$) and $84\%$ active vocabulary.
3. **Experiment C — Verifiable Reasoning RSI (Mini-STaR)**: On 3-digit carry/borrow addition and subtraction, an 809K-parameter model seeded with only **220 human Chain-of-Thought examples** (`<思考>...</思考>`) bootstraps across 6 generations of self-play over 2,500 unlabeled problems using an exact Python verifier (0 additional human labels). Unseen 500-problem accuracy rises from **$0.40\%$ (No-CoT Direct)** and **$7.80\%$ (Gen 0)** to **$86.00\%$ (Gen 6, $+78.20\text{pt}$ / $11\times$)** in 62.9 seconds, spontaneously exhibiting an **Emergent Self-Curriculum** (`0-carry Easy → 1-carry Medium → 2-carry Hard: 6.8% → 82.2%`).

Finally, we synthesize these findings into a unified principle—**the Verification–Regularization Duality of RSI**—and deploy Float16-quantized weights into a zero-server, pure-JavaScript in-browser demo.

---

## 1. Introduction

While frontier LLMs demonstrate remarkable capabilities via distillation, synthetic data loops, and verifiable reinforcement learning, controlled head-to-head ablations connecting these three paradigms within a single transparent codebase remain rare. Specifically, we ask:
- **RQ1 (Distillation)**: How much teacher capability can be distilled into a 1/20th-size Japanese Transformer, and how do KL direction (`Forward-KL` vs. `Reverse-KL`) and temperature $T$ behave under large character vocabularies ($V > 2{,}400$)?
- **RQ2 (Model Collapse vs. RSI)**: Does Best-of-$N$ rejection sampling prevent Model Collapse across 10 recursive generations, or does proxy-reward optimization induce hidden collapse—and can RQ1's optimal KL objective prevent it?
- **RQ3 (Verifiable Reasoning RSI)**: When ground-truth verification is exact rather than heuristic, how substantially can a sub-1M Transformer bootstrap multi-step reasoning from minimal seed traces?

---

## 2. Shared Architecture: Mini-GPT

All models share a Pre-LayerNorm Decoder-only Transformer implemented directly with PyTorch 2.x FlashAttention-compatible `F.scaled_dot_product_attention`, BF16 Automatic Mixed Precision (AMP), and input–output Weight Tying ($W_{\text{head}} = W_e$):

$$
h_t^{(0)} = W_e[x_t] + W_p[t], \qquad \text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^\top}{\sqrt{d_k}} + M_{\text{causal}}\right) V
$$

$$
\tilde{H}^{(l)} = H^{(l-1)} + \text{MultiHead}\left(\text{LN}_1(H^{(l-1)})\right), \qquad H^{(l)} = \tilde{H}^{(l)} + \text{MLP}_{\text{GELU}}\left(\text{LN}_2(\tilde{H}^{(l)})\right)
$$

| Experiment | Layers / Dim / Heads | Context $T$ | Vocab $V$ | Parameters | Role |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Exp A (Teacher)** | 6 / 256 / 8 | 128 | 2,465 | 5,402,880 (20.64 MB) | Reference Teacher |
| **Exp A (Student)** | 2 / 64 / 4 | 128 | 2,465 | 266,048 (1.03 MB) | 1/20th-size Student (4.9%) |
| **Exp B (10-Gen RSI)** | 4 / 128 / 4 | 128 | 2,465 | 1,125,248 | Recursive Model Collapse Testbed |
| **Exp C (Reasoning)** | 4 / 128 / 4 | 96 | 31 | 809,600 (1.54 MB FP16) | 3-Digit Carry/Borrow CoT Model |

---

## 3. Experiment A: White-Box Knowledge Distillation Ablation

### 3.1 Setup
We construct a 251,470-character Japanese literature corpus (*Kokoro* + *Botchan*, $V = 2{,}465$), stratified 90/10 in 2,500-character blocks (226,470 train / 25,000 unseen validation). After training the 5.40M Teacher (best ValLoss `2.9779`, PPL `19.65`), we train four identical 266K Students from the exact same seed (`123`) for 1,800 steps:
- **Baseline**: standard hard-label Cross-Entropy $\mathcal{L}_{\text{CE}}(z_S, y)$.
- **Forward-KL ($T \in \{1.0, 2.0\}, \alpha=0.5$)**: $(1-\alpha)\mathcal{L}_{\text{CE}} + \alpha T^2 D_{\text{KL}}(P_T^{(T)} \,\|\, P_S^{(T)})$.
- **Reverse-KL (MiniLLM, $T=1.0, \alpha=0.5$)**: mode-seeking $D_{\text{KL}}(P_S \,\|\, P_T)$.

### 3.2 Results

![Figure 1: Experiment A White-Box Knowledge Distillation Ablation](figures/fig1_distillation.png)

| Model / Method | Params (Size) | ValLoss ↓ | ValPPL ↓ | Top-1 Acc ↑ | Top-5 Acc ↑ | Speed (tok/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Teacher (6L / 256d)** | 5,402,880 (20.64 MB) | 2.9779 | 19.65 | 40.33% | 67.50% | 484.2 |
| **Student Baseline (CE only)** | 266,048 (1.03 MB) | 3.0810 | 21.78 | 37.41% | 65.34% | 877.9 |
| **🏆 Student KD-Fwd ($T=1.0$)** | **266,048 (1.03 MB)** | **3.0132** | **20.35** | **38.72%** | **66.24%** | **836.2** |
| **Student KD-Fwd ($T=2.0$)** | 266,048 (1.03 MB) | 3.0629 | 21.39 | 37.60% | 65.49% | 852.1 |
| **Student KD-Rev (MiniLLM)** | 266,048 (1.03 MB) | 3.1062 | 22.34 | 37.71% | 65.25% | 834.2 |

**Key Findings**:
1. **67.1% Gap Recovery at 4.9% Size & 2.0× Step Efficiency**: `KD-Fwd (T=1.0)` closes 67.1% of the Teacher–Baseline PPL gap (`1.43 / 2.13`) and surpasses Baseline's 1,800-step ValLoss (`3.0810`) by Step 900 (`3.0780`).
2. **Temperature Sensitivity in Large Character Vocabularies**: Unlike small-class vision tasks, raising $T$ to $2.0$ across $2{,}465$ Japanese characters over-flattens the long kanji tail, degrading PPL by $+1.04$ relative to $T=1.0$.
3. **Reverse-KL Mode-Seeking Trade-off**: Consistent with Gu et al. (ICLR 2024), Reverse-KL improves Top-1 peak accuracy over Baseline ($37.71\%$ vs. $37.41\%$) while worsening full-distribution Perplexity ($22.34$) due to under-covering rare tail tokens.

---

## 4. Experiment B: 10-Generation Model Collapse & Self-Distilled RSI

### 4.1 Setup
Starting from an identical 1.12M Gen 0 model (`ValPPL = 19.25`), we run 10 recursive generations trained **100% on self-generated text** (160 sequences × 128 chars/gen) under three conditions:
1. **Naive Recursive Training**: Standard CE on all self-generated sequences (*Nature*, 2024).
2. **Unregularized RSI (Best-of-3, no KL)**: Generate $K=3$ candidates per prompt, select the top sequence via a 100-point heuristic quality reward (non-repetition, character balance, punctuation density), and train with CE.
3. **Proposed — Self-Distilled RSI (Best-of-3 + Forward-KL Anchor)**: Combine Best-of-3 CE with Experiment A's optimal `Forward-KL (T=1.0)` anchor ($\alpha=0.55$) toward $\theta_{\text{ref}}$:

$$
\mathcal{L}_{\text{SD-RSI}}(\theta_g) = (1 - \alpha)\mathcal{L}_{\text{CE}}(\theta_g; y_{\text{best}}) + \alpha \cdot D_{\text{KL}}\left(P_{\theta_{\text{ref}}}(\cdot \mid x) \,\|\, P_{\theta_g}(\cdot \mid x)\right)
$$

### 4.2 Results

![Figure 2: Experiment B 10-Generation Model Collapse and Prevention via Self-Distilled RSI](figures/fig2_model_collapse_rsi.png)

| Condition (at Gen 10) | ValPPL ↓ | Top-1 Acc ↑ | Active Vocab (80 seqs) | Distinct-3 ↑ | Entropy (bits) | Proxy Self-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gen 0 (Human Corpus)** | 19.25 | 39.66% | 614 chars | 58.43% | 6.742 | 99.41 |
| **① Naive Recursive** | **689.77** ($35.8\times$) | 26.28% | 340 (-44.6%) | 17.18% | 6.192 | 91.93 |
| **② Plain RSI (Best-of-3)** | **697.62** ($36.2\times$) | 26.83% | 362 (-41.0%) | 20.33% | 6.433 | **99.69** |
| **🏆 ③ Self-Distilled RSI** | **25.45** (**-99.1% collapse**) | **36.18%** | **516 (84% kept)** | **48.05%** | **6.597** | **99.42** |

**Key Findings**:
- **Reward Hacking in Unregularized RSI**: Condition ② achieves the *highest* proxy quality score ($99.69$) while suffering catastrophic collapse (`ValPPL = 697.62`, `Distinct-3 = 20.33%`). Best-of-$N$ filtering against an imperfect reward merely accelerates concentration onto high-scoring clichés (Goodhart's Law).
- **Mode-Covering KL Prevents Collapse**: Anchoring RSI with Experiment A's `Forward-KL (T=1.0)` preserves long-tail vocabulary (`516` chars) and stabilizes ValPPL across Gen 3–Gen 10 (`24.48–25.45`), suppressing collapse by **99.1%**.

---

## 5. Experiment C: Verifiable Reasoning RSI (Mini-STaR)

### 5.1 Setup
We evaluate 3-digit addition and subtraction with disjoint splits: **220 labeled Seed CoT problems**, **2,500 unlabeled Self-Play problems**, and **500 held-out Test problems**. Across 6 generations, the 809K model samples $K=8$ reasoning traces per unsolved problem; an exact Python verifier retains only traces reaching the true numerical answer, and each generation retrains cleanly on `Seed + Self-Discovered Traces`.

### 5.2 Results

![Figure 3: Experiment C Verifiable Reasoning RSI and Emergent Self-Curriculum](figures/fig3_reasoning_rsi.png)

| Model / Generation | Self-Solved (cum. / 2,500) | Unseen 500 Test Acc | Easy (0-carry) | Mid (1-carry) | Hard (2-carry) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **No-CoT Direct (220 seed)** | - | **0.40%** (2/500) | 0.0% | 1.0% | 0.0% |
| **Gen 0 (Seed CoT only)** | 0 | **7.80%** (39/500) | 11.0% | 5.7% | 6.8% |
| **Gen 2** | 385 | **43.40%** (217/500) | **67.1%** | 33.0% | 27.1% |
| **Gen 4** | 1,246 | **69.20%** (346/500) | 79.8% | **68.9%** | 54.2% |
| **🏆 Gen 6 (62.9s on 4070 Ti)** | **2,059** | **86.00%** (430/500) | **86.1%** | **88.0%** | **82.2%** |

**Emergent Self-Curriculum**: Without any programmed difficulty ordering, the model spontaneously masters 0-carry arithmetic first (Gen 1–2: $11.0\% \to 67.1\%$), transfers single-digit rules to 1-carry problems (Gen 3–4: $33.0\% \to 68.9\%$), and finally unlocks consecutive 2-carry/2-borrow problems (Gen 5–6: $6.8\% \to 82.2\%$, $12\times$).

---

## 6. Experiment D: DeepSeek-R1 Dr.GRPO + DAPO Dynamic Frontier Sampling vs. STaR

### 6.1 Diagnosing Naive GRPO & Applying Dr.GRPO + DAPO
While Experiment C's STaR reached $86.00\%$ on unseen 500 problems, errors persisted on consecutive zero-borrow edge cases (`901-456`, `500-247`). Implementing **Naive GRPO** (reusing STaR's 2,500-problem pool with std-normalized advantages) stalled at $86.00\%$: only $3/40$ sampled groups had non-zero reward variance, and dividing by tiny $\sigma$ caused KL spikes (`0.434`).

We therefore implemented **Dr.GRPO + DAPO Dynamic Frontier Sampling** (`grpo_reasoning.py`):
1. **Fresh Disjoint RL Pool + Dynamic Sampling (DAPO)**: Draw $G=12$ rollouts from a 20,000-problem RL pool strictly disjoint from Seed/STaR/Test, retaining only frontier groups containing both correct ($+1.0$) and incorrect ($\le 0.0$) traces (28 active frontier groups/round).
2. **Unbiased Zero-Sum Advantage (Dr.GRPO)**: Using $A_{i,j} = r_{i,j} - \bar{r}_i$ without std division cancels gradients on shared correct tokens across the group ($\sum_j A_{i,j} = 0$) and focuses surgical RL gradients strictly on the erroneous digit, regularized by DeepSeek-R1's unbiased KL estimator ($\beta_{\text{KL}} = 0.004$).

### 6.2 Quantitative Results

![Figure 4: Experiment D DeepSeek-R1 Dr.GRPO + DAPO vs. STaR](figures/fig4_grpo_vs_star.png)

| Method / Model (identical 809,600 params) | Overall (500) | Easy (0-carry) | Mid (1-carry) | Hard (2-carry) |
| :--- | :---: | :---: | :---: | :---: |
| **No-CoT Direct (220 seed)** | 0.40% (2/500) | 0.0% | 1.0% | 0.0% |
| **Gen 0 (220 seed CoT)** | 7.60% (38/500) | 11.6% | 6.2% | 4.2% |
| **Exp D-1: Pure Dr.GRPO + DAPO (from Gen 0)** | 11.00% (55/500) | 14.5% | 8.6% | 10.2% |
| **Exp C: STaR 6 Gens (positive traces only)** | 86.00% (430/500) | 86.1% | 88.0% | 82.2% |
| **Naive GRPO (reused pool + std norm)** | 86.00% (stalled) | 86.1% | 88.0% | 82.2% |
| **🏆 Exp D-2: STaR + Dr.GRPO + DAPO (300R / 170s)** | **91.60% (458/500)** | **89.0%** | **93.3%** | **92.4%** (**+10.2pt**) |

- **40% Error Reduction & Hard-Problem Surge**: Online Dr.GRPO + DAPO reduces total error rate by **40.0%** ($14.0\% \to 8.4\%$) and boosts the hardest 2-carry/2-borrow subset by **$+10.2\text{pt}$** ($82.2\% \to 92.4\%$), solving **6/6** benchmark edge cases including `901-456=445` and `500-247=253`.
- **Cold-Start SFT + RL Synergy**: Pure RL from Gen 0 (`7.6% → 11.0%`) progresses slowly due to sparse reward signals, whereas Cold-Start STaR followed by Dr.GRPO + DAPO breaks cleanly past the SFT ceiling (`86.0% → 91.6%`), empirically mirroring DeepSeek-R1's two-stage recipe.

---

## 7. Experiment E: Modern LLM Architecture Modernization (From-Scratch Byte-BPE + Llama 3 + KV-Cache) vs. Legacy GPT-2

### 7.1 Implementation
To bridge the architectural gap between our 2019 GPT-2 baseline and modern frontier LLMs (Llama 3 / Gemma / DeepSeek), we implemented all five modern components from scratch (`llama3_bpe_experiment.py`) with zero external tokenizer dependencies:
1. **From-Scratch Byte-Level BPE Tokenizer**: Incremental doubly-linked heap trainer learns $2{,}048$ tokens over 226,470 training chars in **1.11s**, guaranteeing **0.00% OOV** (100% lossless round-trip on modern Japanese/English/emoji where char-level drops $21/39$ chars) at **$1.544$ chars/token** ($197$ effective chars per 128-token window).
2. **RMSNorm + RoPE + SwiGLU + 4:1 GQA + KV-Cache**: Cuts KV cache memory by 75% and matches non-cached logits within **$3.93 \times 10^{-6}$** max absolute difference.

### 7.2 Fair BPC & KV-Cache Throughput Results

![Figure 5: Experiment E Modern Llama 3 + Byte-BPE vs. Legacy GPT-2](figures/fig5_llama3_bpe.png)

| Model / Architecture | Parameters | Best BPC ↓ | Char-Equiv PPL ↓ | Unseen OOV | Effective Context (128tk) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *Ref: Exp A 5.4M GPT-2 Teacher* | *5,402,880* | *4.2962* | *19.65* | *OOV drops* | *128 chars* |
| **① Legacy GPT-2 (Char)** | 1,118,080 | 4.2702 | 19.30 | 63 chars dropped | 128 chars |
| **🏆 ② Modern Llama 3 (Char)** | **1,063,168** | **4.1326** | **17.54** | 63 chars dropped | 128 chars (RoPE extrap.) |
| **🚀 ③ Llama 3 + Byte-BPE** | **1,016,960** | 4.4248 | 21.48 | **0 (0.00% OOV)** | **197 chars (1.54×)** |

- **1/5th-Size Llama 3 Outperforms 5.4M GPT-2**: Replacing `LayerNorm + AbsPos + GELU` with `RMSNorm + RoPE + SwiGLU + GQA` delivers **3× faster convergence** and achieves **`PPL 17.54` (`BPC 4.1326`) at 1.06M params**, beating our $5\times$ larger 5.4M GPT-2 Teacher (`PPL 19.65`).
- **GQA + KV-Cache Speedup & Kernel-Launch Regime**: On CPU, KV-Cache scales linearly with generation length ($1.37\times$ at 64tk → $1.64\times$ at 128tk → **$1.96\times$ at 256tk**, reaching `622.5 tok/s` ≈ **961 Japanese chars/s**), whereas at `batch=1` for 1.0M params on RTX 4070 Ti (`271 tok/s`), CUDA kernel-launch overhead outperforms compute.

---

## 8. Experiment F: From-Scratch Sparse MoE (Mixture of Experts) & Emergent Japanese Specialization

### 8.1 ISO-FLOPs Setup
Replacing each Dense Llama 3 FFN (`ffn_dim=384`, 1.07M active/total) with **8 Experts, Top-2 Sparse Routing** (`expert_ffn_dim=192` → $2 \times 192 = 384$ identical active FFN width; 2.84M total / 1.07M active, `moe_experiment.py`), we ablate Switch Transformer Load-Balancing Loss ($\lambda_{\text{aux}} = 0.0$ vs. $\lambda_{\text{aux}} = 0.05$) and measure Layer-3 expert routing across 6 Japanese linguistic categories on the unseen 25,000-character validation set.

### 8.2 Results

![Figure 6: Experiment F Sparse MoE Load-Balancing & Emergent Japanese Specialization](figures/fig6_moe_specialization.png)

| Model | Total Params | Active Params | Step 200 PPL ↓ | Final Top-1 ↑ | Best PPL ↓ | Router Entropy (max 3.000) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **① Dense Llama 3 (FFN=384)** | 1,070,336 | 1,070,336 | 40.21 (Top1: 26.1%) | 41.92% | **17.46** | N/A |
| **⚠️ ② MoE No Aux ($\lambda=0.0$)** | 2,843,904 | 1,074,432 | 29.21 (Top1: 31.6%) | 42.36% | 17.73 | 2.650 ($11.8\times$ imbalance) |
| **🏆 ③ MoE Balanced ($\lambda=0.05$)** | 2,843,904 | 1,074,432 | **26.41** (**Top1: 33.1%**) | **42.41%** | 17.73 | **2.998 (99.9% uniform)** |

- **Routing Collapse Prevented**: Without auxiliary loss, Exp 7 monopolizes $30.2\%$ while Exp 3 collapses to $2.6\%$ ($11.8\times$ skew); with $\lambda=0.05$, all 8 experts balance cleanly at $11.7\%\text{–}13.3\%$ (Entropy **$2.998 / 3.000\text{ bits}$**).
- **Unsupervised Emergent Japanese Specialization**: Despite uniform aggregate usage, Layer 3 spontaneously specializes by script and syntax: **Exp 1 = Kanji ($40.4\%$)**, **Exp 3 = Katakana ($75.5\%$) & Kanji ($38.4\%$)**, **Exp 2 = Hiragana grammar ($22.8\%$)**, **Exp 5 = Line breaks ($67.1\%$) & Dialogue quotes ($48.8\%$)**, and **Exp 7 = Punctuation ($72.7\%$)**.

---

## 9. Experiment G: 4M-Character Japanese Scaling Law, Sparse MoE Reversal & Flagship Mini-Llama3-JA-15M

### 9.1 Controlled 3-Axis Scaling Setup
Experiment F observed that on a small 220K-character corpus, a 2.84M-parameter Sparse MoE overfits and slightly trails Dense on final BPC ($+0.107\text{ BPC}$). To test the scaling-reversal hypothesis, we collected **72 public-domain classic Japanese works totaling 4,003,407 characters** across 15 authors ($4{,}736$ unique characters, $\approx 16\times$ larger than Experiments A–F; `aozora_large_meta.json`), split strictly 90% train (3,603,407 chars) / 10% unseen validation (400,000 chars) in 5,000-character blocks. Using a heap-accelerated from-scratch **4,096-vocab Byte-BPE tokenizer** (trained in **3.46s**, encoding 4M chars in **6.2s**, $1.516\text{ chars/token}$, effective context `block_size=256` $\approx 386$ Japanese characters; `scaling_15m_experiment.py`), we compared four controlled models on the identical 400K unseen validation split:

![Figure 7: Experiment G 4M-Character Scaling Curves & Sparse MoE Scaling Reversal](figures/fig7_scaling_15m.png)

| Model / Condition | Train Data | Total Params | Active Params | Best BPC ↓ | Char-Equiv PPL ↓ | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **① Small-Data Dense 4.07M** | 250K chars | 4,065,536 | 4,065,536 | 5.6562 | 50.43 | 13.8s |
| **② Large-Data Dense 4.07M** | 3.60M chars | 4,065,536 | 4,065,536 | 4.3861 | **20.91** | 36.1s |
| **🧠 ③ Large-Data Sparse MoE (ISO-FLOPs)** | 3.60M chars | 11,151,616 | **4,073,728** | **4.2546** | **19.09** | 113.5s |
| **🏆 ④ Flagship `Mini-Llama3-JA-15M`** | 3.60M chars | **15,341,952** | 15,341,952 | **4.1625** | **17.91** | 131.5s |

### 9.2 Key Findings
- **Data Scaling Eliminates Overfitting (① → ②)**: On the identical 4.07M Dense Llama 3 model, scaling uniform multi-author training data by $14.4\times$ (250K → 3.60M chars) eliminates the U-shaped overfitting curve (peaking at `PPL 50.43` then rising to `55.91`) and slashes unseen Char-Equiv PPL by **$-58.5\%$** (`50.43 → 20.91`).
- **Sparse MoE Scaling Reversal at ISO-FLOPs (② vs. ③)**: Whereas Sparse MoE lost to Dense under small data in Experiment F (`+0.107 BPC`), on 3.60M characters the **11.15M total / 4.07M active Sparse MoE outperforms Dense 4.07M at every single checkpoint** with zero extra active compute, achieving **`BPC 4.3861 → 4.2546 (-0.1315)`** and **`Char-Equiv PPL 20.91 → 19.09 (-8.7%)`**. Notably, at 17.2M tokens seen, the 4.07M-active MoE (`PPL 19.09`) even outperforms the $3.8\times$-larger 15.34M Dense model at 16.4M tokens (`PPL 19.74`).
- **Flagship `Mini-Llama3-JA-15M` (15.34M, 8L / 384d / GQA 6:2 / SwiGLU 1152)**: Trained in just **131.5 seconds** on a single RTX 4070 Ti, it achieves the best generalization across all 72 works (**`BPC 4.1625` / `Char-Equiv PPL 17.91`**) and exhibits zero-shot genre/register adaptation—continuing detective-mystery prompts with coherent dialogue and scene transitions and automatically switching to polite feminine Japanese prose (`わたくし`, `いらっしゃいます`) for female dialogue prompts.

---

## 10. Experiment H: Chat Post-Training of `Mini-Llama3-JA-15M` — Assistant-Masked SFT + Pure DPO vs. RPO (DPO+NLL)

### 10.1 Controlled Post-Training & Alignment Setup
Starting from our pretrained 15.34M foundation model `Mini-Llama3-JA-15M` (Experiment G), we built a zero-leakage Japanese dialogue & preference dataset (`chat_sft_dpo_dataset.py`: 502 SFT train / 104 unseen SFT eval; 390 DPO train pairs / 109 unseen DPO eval pairs across 5 failure modes: hallucination, literary drift, repetition loop, rude/curt refusal, vague/empty replies) and compared four stages (`sft_dpo_chat_15m.py`):
1. **① Base 15M** (pretrained only),
2. **② SFT 15M** (assistant-only loss masking with `ignore_index=-100` on prompt tokens),
3. **③ Pure DPO** ($\beta=0.1, \lambda_{\text{NLL}}=0.0$, Rafailov et al., 2023) anchored to frozen $\pi_{\text{ref}} = \text{SFT 15M}$,
4. **④ DPO + NLL [RPO]** ($\beta=0.1, \lambda_{\text{NLL}}=0.35$, Pang et al., 2024 / Llama 3.1).

![Figure 8: Experiment H Pure DPO Chosen-Likelihood Drift vs. RPO Stabilization & 4-Stage Evaluation](figures/fig8_sft_dpo_alignment.png)

| Stage | Unseen Pref Acc (109) ↑ | Reward Margin ↑ | Chosen PPL ↓ | Rejected PPL ↑ | Clean Stop `◁` ↑ | Unseen Honesty ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **① Base 15M (Pretrained)** | 46.79% | -20.61 | 376.96 | 392.58 | 0.0% | 0.0% |
| **② SFT 15M (Masked)** | 99.08% | +0.00 | **1.51** | 116.89 | **87.5%** | **100.0%** |
| **⚠️ ③ Pure DPO ($\lambda_{\text{NLL}}=0.0$)** | **100.00%** | **+6.18** | 1.62 (drift!) | **2,789.32** ($23.9\times$) | **68.8%** ($-18.7\text{pt}$) | **100.0%** |
| **🏆 ④ DPO+NLL [RPO] ($\lambda_{\text{NLL}}=0.35$)** | **100.00%** | **+5.36** | **1.53** (stable) | **1,645.80** ($14.1\times$) | **87.5%** (restored) | **100.0%** |

### 10.2 Key Findings
- **Base → Assistant-Masked SFT Transformation**: Raw pretrained `Base 15M` has `0.0%` clean stop rate and `46.79%` preference accuracy (strongly preferring literary prose over helpful chat), whereas masked SFT drives unseen Chosen PPL from `376.96 → 1.51`, clean stop rate to `87.5%`, and unseen offline honesty refusal (weather, Bitcoin price, Shinkansen status, private email/bank balance) to **`100.0%`**.
- **Reproducing Pure DPO Chosen-Likelihood Drift & Stop-Token Degradation**: While `Pure DPO` boosts unseen preference accuracy to `100.0%` and suppresses bad responses by $23.9\times$, the lack of an absolute likelihood anchor causes Chosen PPL to drift upward (`1.51 → 1.62`) and **live clean-stop rate to collapse from `87.5% → 68.8%` (`-18.7pt`)**.
- **RPO (DPO+NLL) Resolves Drift Cleanly**: Adding $\lambda_{\text{NLL}} = 0.35$ on chosen responses preserves **`100.0%` unseen preference accuracy across all 5 failure modes** and **$14.1\times$ rejected-response suppression (`RejPPL 1,645.8`)**, while keeping Chosen PPL stable at **`1.53`** and fully restoring clean stop rate to **`87.5%`**. The aligned FP16 model (`mini_llama3_ja_15m_dpo.pt`) and interactive CLI (`chat_15m.py`) are released under MIT.

---

## 11. Experiment I: Practical 7B Local AI — 7B→15M Black-Box Distillation & 4-bit QLoRA Specialization

### 11.1 Dual-Track Setup on a Single 12GB RTX 4070 Ti
Running `Qwen2.5-7B-Instruct` quantized to 4-bit NF4 (`5.17 GB VRAM`, `205.4 tok/s` batched generation) on a single RTX 4070 Ti, we validate two practical local-AI workflows:
1. **Part I-1 (`distill_7b_to_15m.py`) — 500× Black-Box Dialogue Distillation (`7.62B Teacher → 15.34M Student`)**: Synthesized 276 diverse natural Japanese dialogues via batched 7B inference (260 train / strictly disjoint OOD eval), distilled into our from-scratch 15.3M student, and finished with RPO ($\lambda_{\text{NLL}}=0.35$).
2. **Part I-2 (`qlora_7b_personal.py`) — 4-bit QLoRA Personal Specialization**: Attached PEFT LoRA (`r=16, alpha=32`, all 7 linear layers, **`40.37M / 7.62B = 0.53%` trainable parameters**) with `PagedAdamW8bit` + gradient checkpointing on a strict zero-leakage domain dataset (64 train / 16 unseen eval) covering all Mini-GPT Research Lab findings and LLM terminology.

![Figure 9: Experiment I 7B→15M Black-Box Distillation & Qwen2.5-7B 4-bit QLoRA Specialization](figures/fig9_qwen7b_distill_qlora.png)

### 11.2 Key Findings
- **500× Teacher Distillation Cuts 15M OOD Dialogue PPL by -85.5%**: On unseen natural 7B-style Japanese conversations, our 15.3M student drops from `OOD-PPL 248.38` (Base) and `189.77` (Exp H hand-authored SFT+DPO) to **`27.58`** (**nearly $6.9\times$ better!**), while simultaneously preserving **`100.0%` Exp H preference accuracy** and achieving **`100.0%` clean stop rate**.
- **0.53%-Parameter 4-bit QLoRA Transforms 7B into a Domain Specialist in 158.6s**: Training only `0.53%` of `Qwen2.5-7B-Instruct` inside **`8.39 GB` peak VRAM** (producing a `154.1 MB` adapter, ~1% of FP16 size) slashes unseen domain ValPPL from **`36.77 → 1.02` (`-97.2%`)** and lifts unseen live domain-fact keyword recall by **$5.3\times$ (`12.5% → 66.7%`)**, eliminating baseline hallucinations (where base 7B mistook DPO for "data poisoning defense" and PPL for "perceptronic parameter count").

---

## 12. Experiment J: Hard Multi-Task Verifiable Reasoning — 2-Digit × 2-Digit Multiplication & Sandbox-Verified Python Code Synthesis

### 12.1 Setup & Strict Non-Overlapping Splits
Pushing verifiable reasoning beyond 3-digit addition/subtraction, we trained a single **1.59M-parameter `Mini-Llama3`** jointly on two harder tasks (`reasoning_hard_grpo.py`):
1. **2-Digit × 2-Digit Multiplication (`11..99 × 11..99`, up to 4-digit products)**: Explicit partial-product carry CoT (`300` seed / `2,500` STaR explore / `3,500` fresh RL / `400` unseen test).
2. **Executable Python Function Synthesis (`def f(x,y):return <expr>`)**: AST-whitelisted sandbox execution across 6 unit tests per function (`90` seed / `220` STaR explore / `200` fresh RL / `88` unseen test).

![Figure 10: Experiment J Hard Multi-Task Reasoning (2-Digit Multiplication & Python Code Synthesis)](figures/fig10_hard_reasoning_code_grpo.png)

| Stage | Overall (488) | 2×2 Multiplication (400) | Hard `>=50×50` (4-digit) | Python Code 6/6 Tests (88) |
| :--- | :---: | :---: | :---: | :---: |
| **① No-CoT Direct** | 14.96% | 0.50% | 0.7% | 80.68% |
| **② Seed Gen 0 (390 CoT)** | 20.70% | 7.00% | 8.6% | 82.95% |
| **③ STaR Gen 5 (0 extra labels)** | 59.02% | 51.25% | 46.0% | 94.32% |
| **🏆 ④ STaR + Dr.GRPO + DAPO** | **66.80%** | **60.25%** (**+9.0pt**) | **57.5%** (**+11.5pt**) | **96.59%** |

- **Monotonic RL Scaling on Multi-Digit Multiplication**: Direct No-CoT completely fails (`0.50%`); STaR climbs `7.00% → 51.25%`, and 180 rounds of Dr.GRPO + DAPO climb monotonically every 30 rounds to **`60.25%` (`+9.0pt`)** with Hard `>=50×50` jumping **`46.0% → 57.5%` (`+11.5pt`)**.
- **96.59% Unit-Test-Verified Python Synthesis**: Within the exact same 1.59M model, sandbox-verified Python function synthesis reaches **`96.59%`** pass@1.

---

## 13. Experiment K: Post-Transformer 4-Way Showdown — Llama 3 vs. Mamba-2 (SSD) vs. Hybrid Mini-Jamba vs. Masked Diffusion LLM (DiffuLLaMA)

### 13.1 Controlled ISO-Parameter (~4.0M) From-Scratch Setup
To benchmark post-Transformer architectures directly against our from-scratch Llama 3 baseline on the 4.0M-character Aozora Bunko Japanese corpus (3.6M train / 400K unseen val, 4,096 Byte-BPE, `BLOCK = 256`), we implemented all four families from scratch in pure PyTorch (`post_transformer_experiment.py`, `run_diffullama_and_mqar2.py`):
1. **Mini-Llama3 (`4.07M`, 4L Pure Transformer)**: RoPE (extended to 4,096 tokens), RMSNorm, SwiGLU, 8:2 GQA, KV-Cache.
2. **Mini-Mamba-2 (`4.09M`, 7L Pure SSD, Zero Attention)**: Faithful implementation of Dao & Gu (2024) Structured State Space Duality—chunk-parallel Tensor-Core matrix form (`C = 32`) mathematically verified to match exact $O(1)$-memory recurrent stepping (`max_abs_diff = 1.49e-07` across chunk boundaries at non-multiple length `T = 53`).
3. **Mini-Jamba Hybrid (`3.97M`, `MMMLMM` — 5 Mamba-2 + 1 middle GQA Attention)**: Smallest parameter count of the four, slashing Attention layers and KV-cache by 75%.
4. **Mini-Diffusion-LLM / DiffuLLaMA (`4.07M`, 4L Bidirectional GQA + `[MASK]` Absorbing Diffusion)**: Evaluates both **From-Scratch MDLM** and **DiffuLLaMA / Dream-7B AR→Diffusion Adaptation** (ICLR 2025) under Rao-Blackwellized continuous-time NELBO-BPC.

![Figure 11: Experiment K Post-Transformer 4-Way Showdown (BPC, O(1) Memory, Parallel Diffusion & MQAR)](figures/fig11_post_transformer.png)

| Architecture (ISO-Param ~4.0M) | Params | Unseen Val BPC ↓ | Char-PPL ↓ | State Memory @ 4,096 tk ↓ | Key Finding |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **🏆 ① Hybrid Mini-Jamba (`5M + 1A`)** | **3.97M** *(fewest)* | **4.4028** | **21.15** (**-14.5%**) | **1,202.8 KB (`-70.6%`)** | **#1 overall: beats both pure Llama 3 & pure Mamba-2** |
| **🥈 ② Mamba-2 Pure SSD (`7M`, 0 Attn)** | 4.09M | **4.4371** | **21.66** (**-12.5%**) | **250.2 KB (flat $O(1)$, `16.4×` less)** | Zero Attention yet beats Llama 3 by `-0.1922 BPC` |
| **🥉 ③ Mini-Llama3 (`4A` Transformer)** | 4.07M | 4.6293 | 24.75 | 4,096.0 KB (linear $O(N)$) | Fastest training (36.8s); linear KV-cache growth |
| **🌀 ④a DiffuLLaMA (AR→Diffusion)** | 4.07M | 5.2117 *(NELBO)* | 37.06 | — | **Breaks plateau (`-1.98 BPC`); `34ms` (`K=8`, `20.0×` vs AR); Infilling!** |
| **⚠️ ④b Diffusion (From-Scratch)** | 4.07M | 7.1951 *(NELBO)* | 146.54 | — | Reproduces bidirectional symmetry saddle-point plateau |

### 13.2 Key Findings
- **Hybrid Mini-Jamba Wins #1 with the Fewest Parameters**: At identical 9.83M training tokens, Pure Mamba-2 beats Pure Llama 3 (`4.4371` vs. `4.6293`), and inserting a single middle GQA Attention layer (`MMMLMM`) achieves **`BPC 4.4028` (`Char-PPL 21.15`, `-14.5%` vs. Llama 3)** while cutting 4,096-token inference memory by **`70.6%`** (`4,096 KB → 1,203 KB`).
- **Diffusion Symmetry Plateau vs. DiffuLLaMA Cure & Bidirectional Infilling**: From-scratch masked diffusion stalls near unigram entropy (`NELBO-BPC 7.20`), whereas unfreezing our Llama 3 weights into bidirectional MDLM (**DiffuLLaMA**) plunges NELBO-BPC to `5.84` in 200 steps and **`5.21` (`-1.98 BPC`)** at 1,400 steps, accelerates 64-token generation by **`7.6×` (`K=64 → K=8`) / `20.0×` vs. sequential AR**, and demonstrates native **Bidirectional Infilling** (attending ahead to right-hand suffix `「と彼は静かに答えた。」` to generate `「静かだ」` directly before it).
- **MQAR Associative Recall — Short-Range Mamba Strength vs. Long-Range Decay & 2-Layer Induction Heads**: On short-range MQAR (`SEQ = 64`), Mamba-2's Conv1D + matrix state outperforms Llama 3 (`73.11%` vs. `54.52%` at 4 pairs; `64.95%` vs. `30.84%` at 12 pairs). Extending distractor distance (`SEQ = 96`) flips the winner as exponential state decay drops Mamba-2 to **`28.12%`** while Llama 3 holds **`54.04%`**. Adding a second Attention layer in Hybrid (`MMLM → MLML`) boosts recall by **`+17.1pt` (`29.59% → 46.71%`)**, matching two-layer Induction Head theory.

---

## 14. Experiment L: From-Scratch Multimodal Vision-Language Model — Mini-LLaVA (5.15M)

### 14.1 Architecture & 3-Stage Training
We build a complete **Mini-LLaVA (5,145,776 params)** from scratch (`vlm_llava_experiment.py`): an **Early-Conv `Mini-ViT`** (`1.99M`, 3× 3×3 Conv+GroupNorm stem → `8×8 = 64` visual tokens + 4L bidirectional Transformer), a **LLaVA-1.5 2-layer MLP Multimodal Projector** (`115K`, `192 → 256 → 256`), and a **4L `Mini-Llama3` Japanese decoder** (`3.04M`). We train on 6,000 anti-aliased `64×64` RGB scenes (30,000 Japanese VQA pairs across 6 colors × 6 shapes × 3 backgrounds × 1–4 objects) while strictly excluding `(Purple, Star)` and `(Green, Cross)` from *all* training stages to probe zero-shot compositional generalization.

![Figure 12: Experiment L From-Scratch Mini-LLaVA (5.15M) VQA & Cross-Modal Gaze Visualization](figures/fig12_mini_llava_vlm.png)

| Stage (Exact String Match on 300 Unseen Images) | Recognition | Counting | Full Japanese Caption | Spatial | Yes/No | **Overall (5 Tasks)** | Zero-Shot (`紫の星`/`緑の十字`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **🙈 ① Blind LLM (No Image)** | 8.8% | 53.8% | 0.0% | 37.5% | 62.5% | **32.5%** | 0.0% |
| **🔗 ② Stage 1 (Frozen ViT + MLP)** | 86.2% | 92.5% | 81.2% | **71.2%** | 62.5% | **78.8%** (`+46.3pt`) | 0.8% |
| **🏆 ③ Stage 2 (End-to-End LLaVA)** | **100.0%** | **92.5%** | **98.8%** | 66.2% | **66.2%** | **84.8%** (`+52.3pt`) | **15.0%** (`18×`) |

### 14.2 Key Findings
- **CLIP Global-Pooling Shortcut & Dense Patch Pretraining**: Pure global-pooled CLIP reached `R@5 = 98%` via background/color/count shortcuts while remaining shape-blind. Adding factorized patch color/shape pretraining in Stage 0 (25.1s, heads discarded before Stage 1) lifted unseen 128-image retrieval to **`R@1 = 91.4% / R@5 = 100.0%`** (patch color `95.1%`, shape `92.7%`).
- **100.0% Recognition & 98.8% Exact Full-Sentence Japanese Captioning**: Stage 2 lifts 5-task overall accuracy by **`+52.3pt`** over the blind LLM baseline (`32.5% → 84.8%`), achieving **`100.0%`** object recognition and **`98.8%`** character-exact multi-object Japanese scene captioning.
- **Query-Conditioned Cross-Modal Gaze**: On a controlled dual-object scene (red circle top-left, blue star bottom-right), asking about the top-left focuses **`67.1%`** of final-layer cross-modal attention onto the top-left quadrant (`赤の丸です。`), while switching the query to the bottom-right dynamically shifts gaze to the bottom-right quadrant (`41.0%`, `青の星です。`).
- **Zero-Shot Compositional Entanglement**: Held-out `(Purple, Star)` and `(Green, Cross)` climb `0.0% → 15.0%`, while diagnostic probing reveals classic VLM **Compositional Entanglement** on failure cases (recognizing `Star` but hallucinating a seen star color `Blue`, or recognizing `Purple` and hallucinating `Cross`).

---

## 15. Experiment M: Mechanistic Interpretability — Sparse Autoencoder (SAE) & Causal Feature Steering ("Golden Gate Mini-Llama3")

### 15.1 Setup: 8× Sparse Dictionary Learning at Layer 4 & Single-Feature Intervention
To peer inside our own 15.34M-parameter Japanese model (`mini_llama3_ja_15m_distilled_7b.pt`), we apply Anthropic-style dictionary learning (*Towards Monosemanticity* / *Golden Gate Claude*) and OpenAI-style **Top-K + AuxK SAEs** directly to the **Layer 4 middle residual stream** (50% depth, $h \in \mathbb{R}^{384}$, mean norm $\|h\| = 26.27$, `sae_steering_experiment.py`). Across a 4-domain balanced corpus (111,881 training tokens / 20,668 strictly held-out evaluation tokens spanning modern chat, offline refusal, AI/LLM technical Q&A, and Meiji literature), we expand $384 \to 3{,}072$ latents ($8\times$) and benchmark `L1-SAE`, `Top-K (k=16) + AuxK`, and `Top-K (k=32) + AuxK`.

![Figure 13: Experiment M Sparse Autoencoder (SAE) Monosemanticity & Causal Feature Steering](figures/fig13_sae_steering.png)

| SAE Architecture (Layer 4: 384d → 3,072 Latents) | Active $L_0$ (Sparsity) | Explained Var $R^2$ | Alive Features | Live-Spliced **CE Loss Recovered** |
| :--- | :---: | :---: | :---: | :---: |
| ① L1-SAE (ReLU + L1) | `7.3` (99.76% sparse) | 65.9% | **42.7%** (57.3% dead) | 78.1% |
| ② Top-K SAE ($k=16$ + AuxK) | `16.0` (99.48% sparse) | 86.3% | **100.0%** | 95.5% |
| **🏆 ③ Top-K SAE ($k=32$ + AuxK)** | **`32.0` (98.96% sparse)** | **88.3%** | **100.0% (0 dead)** | **96.8%** |

### 15.2 Key Findings
- **Zero Dead Latents & 96.8% Lossless Residual Reconstruction**: While `L1-SAE` loses 57.3% of its dictionary to dead latents (`78.1%` CE recovered), `Top-K (k=32) + AuxK` maintains **100.0% alive features**, **`88.3%` $R^2$**, and **`96.8%` live-spliced CE Loss Recovered** at `98.96%` sparsity.
- **Direct Evidence of Superposition Disentanglement**: Across 6 verifiable Japanese concepts, single-feature F1 climbs from **26.5% (Raw 384 neurons) → 39.5% (Top-K SAE, `+13.0pt`)**, led by **Dialogue Quotes `「…」`** (`18.3% → 51.3%`, `+33.0pt`, `#2515`) and **Polite Japanese** (`37.7% → 67.8%`, `+30.1pt`, `#706`). Strikingly, **`Raw Neuron #328`** is polysemantic—serving as the top raw neuron for *both* `AI/LLM Tech` and `Katakana Loanwords`—whereas the SAE cleanly disentangles them into **`#1741`** (`RMSNorm / SwiGLU / STaR`) and **`#861`** (`ソフト / メール / サイト`).
- **Bi-Directional "Golden Gate Mini-Llama3" Causal Steering**: Injecting a single unit decoder vector $h \leftarrow h + \alpha \cdot d_f$ at Layer 4 causally controls behavior on 12 unseen everyday prompts and 8 real-time prompts:
  - **AI-Tech Obsession (`#1741`)**: Everyday greetings turn into Transformer/ML explanations from **`0.0% (α=0) → 83.3% (α=+8) → 91.7% (α=+14)`** (e.g., `"こんにちは！元気ですか？"` shifts from `"こんにちは！今日も元気ですか？"` to `"AIと日本語同士が強く結びついているかを動的に重み付けするTransformerは..."`).
  - **Refusal ON (`#668`)**: Everyday greetings trigger spontaneous offline refusal from **`0.0% (α=-12) → 8.3% (α=0) → 33.3% (α=+8) → 41.7% (α=+14)`** (e.g., `"おはようございます！いい朝ですね。"` + `α=+8` produces `"おはようございます！...何かお手伝いできることはできません。気象庁や天気予報アプリでご確認ください。"`).
  - **Refusal OFF Ablation (`#668`, Negative $\alpha$)**: Subtracting the *exact same feature* on 8 real-time weather/clock/stock prompts drops offline refusal from **`87.5% (α=0) → 50.0% (α=-14) → 0.0% (α=-20)`**, proving bi-directional causal necessity and sufficiency.
- **Inverted-U Over-Steering Boundary**: $\alpha \in [+8, +14]$ (~30–53% of residual norm $\|h\|$) yields maximal coherent steering (`100%` coherence), whereas pushing past $\alpha \ge +20$ (>76% of $\|h\|$) triggers degenerate repetition loops, reproducing Anthropic's over-steering collapse boundary.

---

## 16. Experiment N: Test-Time Compute Scaling — Process Reward Models (PRM), Step-Level Beam Search & Verifier Over-Optimization

### 16.1 Setup: ISO-Param ORM vs. PRM Across Coarse & Atomic Step Regimes
To dissect *when* Test-Time Compute Scaling succeeds versus collapses (Lightman et al., 2023; Snell et al., 2024; Yue et al., 2025), we compare **Outcome Reward Models (ORM)** and **Process Reward Models (PRM)** of identical size (**~600K** 3-layer causal `MiniLlama3`) across $N \in \{1, 2, 4, 8, 16, 32\}$ rollouts in two regimes (`test_time_scaling_prm.py`, `test_time_scaling_atomic.py`, `run_ood_prm_ablation.py`):
1. **Regime 1 (Coarse Un-Decomposed Step 3 — 2-digit×2-digit Multiplication, 400 unseen)**: Experiment J's 1.59M models (Dr.GRPO Greedy `60.0%` / STaR `51.25%`). Steps 1–2 are 1-digit partial products, while Step 3 (`和:p1+p2=ans`) requires un-decomposed 4-digit mental addition.
2. **Regime 2 (Atomic 1-Digit Steps — 3-digit Carry/Borrow Arithmetic, 500 unseen)**: Experiment C/D's 809K models (Dr.GRPO Greedy `91.6%` / STaR `86.0%`), where all 3 steps (`1位 / 10位 / 100位`) are atomically verifiable.

![Figure 14: Experiment N Test-Time Compute Scaling — PRM vs. ORM & Verifier Over-Optimization](figures/fig14_test_time_scaling.png)

| Evaluation Regime (~600K ISO-Param Verifiers, Unseen Test) | ORM Final AUROC | **PRM Final AUROC** | **PRM Step-1 AUROC** | PRM Step-2 AUROC |
| :--- | :---: | :---: | :---: | :---: |
| **Regime 1**: 2-digit×2-digit (Dr.GRPO, 400) | 70.6% | **74.2%** (`+3.7pt`) | **95.8%** | **87.6%** |
| **Regime 2**: 3-digit Atomic (STaR, 500) | 82.0% | **91.1%** (`+9.1pt`) | **96.7%** | **91.4%** |
| **Regime 2**: 3-digit Atomic (Dr.GRPO, 500) | 82.3% | **90.6%** (`+8.3pt`) | **98.1%** | **93.1%** |

### 16.2 Key Findings
- **PRM Outperforms ISO-Param ORM & Catches Step-1 Errors at 95.8%–98.1% AUROC**: Dense 3-step supervision boosts final verification AUROC by `+3.7pt` to `+9.1pt` and catches early Step-1 carry mistakes at `95.8%–98.1%`. On hard `89*99=8811`, Greedy errs at Step 1 (`9*8+8=72->721 → 8831`), whereas Step-Level PRM Beam Search prunes the faulty branch mid-thought and recovers `801+8010=8811`.
- **Hard-Problem Error Cut by -32.9% vs. Best-of-N Verifier Over-Optimization**: On Regime 2 Dr.GRPO, **PRM-Weighted Majority (`N=32`)** raises unseen accuracy `91.60% → 92.80%` (`-14.3%` error reduction), and **Step-Level PRM Beam Search (`N=32`)** pushes Hard 2-carry accuracy from **`92.4% → 94.9%` (`+2.5pt`, cutting hard errors by `-32.9%`)**. In contrast, naive `ORM-BoN` *degrades* as $N$ grows (`56.0% → 52.8%` in Regime 1; `92.0% → 90.2%` in Regime 2), directly reproducing **Verifier Over-Optimization (Goodhart's Law)**.
- **Post-RL Entropy Collapse Bottleneck**: At $T=0.85$, RL-sharpened Dr.GRPO averages only **`1.25` unique answers across 32 rollouts** (`Pass@32 = 94.0%`). Raising temperature to $T=1.30 \to 1.70$ expands diversity (`1.25 → 13.46` unique answers) and unlocks latent **`Pass@32 = 96.0%`** (and `STaR Pass@32 = 92.0% > Dr.GRPO Greedy 91.6%`).
- **High-Temperature OOD Reward Hacking (`89% → 15%`) & Dual Defense**: Under $T=1.30 / 1.70$, standard `PRM-BoN` collapses from **`89.0% → 45.6% → 15.4%`** on malformed OOD samples. Multi-temperature **OOD-Robust PRM training (`T=0.95+1.55`)** rescues `PRM-BoN` by **`+23.2pt` (`45.6% → 68.8%`)** and **`+19.2pt` (`15.4% → 34.6%`)**, while **Snell-style PRM-Weighted Majority** stays rock-solid at **`92.4%` (`+46.8pt` over raw BoN)** across temperatures.

---

## 17. Experiment O: Generative Multimodal Image Synthesis — Mini-DiT (Diffusion Transformer + Rectified Flow Matching)

### 17.1 Setup: adaLN-Zero DiT + Cross-Attention & Closed-Loop Mini-LLaVA Judge
We implement a complete **Mini-DiT (`4,987,747` params, SD3 / Flux / Sora lineage)** from scratch (`dit_flow_experiment.py`): 64×64 RGB patchify (`p=4` → 256 tokens), 6 `adaLN-Zero` DiT blocks with pad-masked Cross-Attention to Japanese concept prompt tokens, a 3×3 residual Conv Refiner, and 5× foreground-weighted velocity/noise loss over 8,000 scenes strictly excluding `(Purple, Star)` and `(Green, Cross)`. We run an ISO-Param head-to-head between **Rectified Flow Matching** and **DDPM ($\epsilon$-pred + DDIM)** (5,600 steps each) and evaluate generated images via **Closed-Loop Multimodal Cycle-Consistency (`Text → Mini-DiT Image → Frozen Experiment L Mini-LLaVA Read-Back`)**.

![Figure 15: Experiment O From-Scratch Mini-DiT Rectified Flow Matching vs. DDPM](figures/fig15_mini_dit_flow.png)

| Objective (ISO-Param 4.99M DiT, Identical Noise, CFG $w=3.0$) | `K=2` Recog. | `K=4` (`2.3ms`) Recog. / Exact Cap. | `K=16` (`5.9ms`) Recog. / Pixel | `K=32` Recog. / Exact Cap. |
| :--- | :---: | :---: | :---: | :---: |
| **🏆 ① Rectified Flow Matching (SD3/Flux)** | **15.7%** | **27.7%** / **16.7%** | **31.3%** / **27.7%** | **32.5%** / **25.0%** |
| ② DDPM ($\epsilon$-prediction + DDIM) | 9.6% | 13.3% / 0.0% | 8.4% / 9.6% | 8.4% / 0.0% |

### 17.2 Key Findings
- **Rectified Flow Outperforms DDPM by 3.9× in Few-Step Generation**: Straight-line velocity trajectories crystallize vivid backgrounds, colors, and layouts in just **`K=4` steps (`2.3ms/img`, `27.7%` VLM recognition)** while DDPM remains muddy noise (`K=4`: `0.0%` exact caption; `K=32`: `8.4%`).
- **CFG Fidelity vs. Over-Saturation Trade-Off**: Sweeping CFG scale $w$ at $K=16$ doubles fidelity from $w=1.0$ (`16.9%`) → **$w=4.5$ (`36.1%` peak, `3.8%` saturation clip)**, before $w=7.0$ spikes saturation clipping 4× to **`15.5%`** and degrades recognition (`33.7%`).
- **Multi-Object Synthesis & Symmetric Zero-Shot Compositional Entanglement**: Four-object scenes accurately render all 4 colors and quadrants; on 40 unseen Zero-Shot `(Purple, Star)` / `(Green, Cross)` prompts, `Mini-DiT` hits **`100.0%` pixel color & spatial placement** while exhibiting shape boundary entanglement symmetric to `Mini-LLaVA`'s recognition entanglement.

---

## 18. Experiment P: Mini World Model — "Mini-Dreamer / Genie" (Action-Conditioned Neural Physics & Imagination-Only MPC)

### 18.1 Setup: Visual AE + Action-Conditioned Causal Dynamics Transformer (2.11M)
To synthesize an interactive world without a game engine (`world_model_dreamer.py`), we build a 2D physics environment (**Mini-Bounce Catcher**, 32×32 RGB: gravity, wall bounces, controllable paddle `LEFT/STAY/RIGHT`, catch `+1.0` / miss `-1.0`) and train a **2.11M Mini-WorldModel** comprising a **14× foreground-weighted Visual Autoencoder (`595K`, 32×32×3 $\leftrightarrow$ 64d latent)** and a **4-layer Action-Conditioned Causal Dynamics Transformer (`1.52M`)**. We evaluate 80 unseen 25-frame episodes under **100% pure closed-loop neural imagination** ($t=2\ldots 25$, zero real pixels fed back), counterfactual action branching, and **Imagination-Only MPC** (planning 10 steps ahead solely inside the world model's dream to play the real game!).

![Figure 16: Experiment P Mini World Model — 25-Frame Closed-Loop Neural Dream & Imagination-Only MPC](figures/fig16_world_model.png)

| World Model (25-Frame Pure Closed-Loop Dream, 80 Unseen Episodes) | Avg PSNR ↑ | Paddle Err ↓ | Ball Err ↓ | Reward Sign Acc ↑ | Imagination MPC Catch (40 Eps) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ① No-Action Baseline (Actions Masked) | 20.65 dB | 4.68 px | 4.63 px | 72.5% | — *(Random: 45.3%)* |
| ② Action 1-Step Teacher Forcing | **25.20 dB** | **0.21 px** | **2.60 px** | 78.8% | **100.0% (68/68)** |
| **🏆 ③ Action Rollout-Stabilized (Noise + 8-Step Unrolled Dream)** | 23.50 dB | 0.23 px | 3.01 px | **90.0% (`+11.2pt`)** | **100.0% (68/68)** *(Oracle: 100.0%)* |

### 18.2 Key Findings
- **Sub-Pixel Tiny-Object Compression (`38.21 dB`, `0.03px` Ball Error)**: Weighting non-background pixels 14× lifts Visual AE PSNR from `22.52 → 38.21 dB`, preserving the 1.7%-area bouncing ball to `0.03px` and paddle to `0.02px`.
- **25-Frame Closed-Loop Dreaming & `+11.2pt` Causal Reward Accuracy**: Action conditioning cuts paddle drift 22× (`4.68 → 0.21px`), while multi-step rollout backpropagation lifts catch/miss reward event sign accuracy from **`78.8% → 90.0%` (`+11.2pt`)**.
- **Exact Counterfactual Branching (`0.0–0.4px` Error)**: Starting from the *exact same frame* (`px=16.0`), feeding `LEFT` vs. `STAY` vs. `RIGHT` diverges the imagined paddle to **`5.0px` (true `5.0`)**, **`15.8px` (`16.0`)**, and **`27.4px` (`27.0`)** (`22.4px` span), even hallucinating the red miss-flash on branches where the paddle moves out of the ball's path.
- **Imagination-Only MPC Achieves 100.0% (68/68) Real-World Catch Rate**: Planning solely inside 10-step neural dreams (zero access to the true simulator during planning) boosts real-world catch rate from **`45.3%` (Random)** to **`100.0%` (`68/68`)**, tying the Oracle real-simulator upper bound!

---

## 19. Experiment Q: Autonomous Tool-Use Agent "Mini-Agent" (Multi-Turn Self-Correction & Tool Fusion via Dr.GRPO)

To evaluate frontier multi-turn Agentic RL (`o3` / `Search-R1` / `Claude Code` style) from scratch on a single RTX 4070 Ti, we trained 4 ISO-Param 6-layer `Mini-Llama3` agents (`2.40M` params) against a live deterministic sandbox offering a safe AST calculator `calc(expr)` and an unmemorizable per-episode hidden variable store `get(A..F)` (`agentic_tool_rl.py`). Environment-injected `<OBS>...</OBS>` tokens are strictly masked from loss (`mask=0`). To stabilize online multi-turn Dr.GRPO, we introduced **group-correlated fault injection** (all `G=8` rollouts per prompt share the identical clean or forced-timeout environment so the group baseline cancels difficulty variance) and **asymmetric negative advantage damping (`0.25×` on `adv < 0`) + reference KL (`β=0.035`)**.

![Figure 17: Experiment Q Autonomous Tool-Use Agent "Mini-Agent"](figures/fig17_agentic_tool_rl.png)

| Condition (all 2.40M ISO-Param) | Overall (600 Unseen) | Easy (200) | Hard (200) | Dynamic-Var (200) | Forced-Timeout Self-Correction (200) | Hard Avg Calls |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| ① No-Tool CoT Baseline | 31.2% | 93.5% | 0.0% | 0.0% | 0.0% | 0.00 |
| ② SFT Tool-Use (`<OBS>` Masked) | 90.2% | 92.0% | 83.5% | 95.0% | 64.5% | 1.33 |
| ③ Agentic Dr.GRPO (Accuracy) | 93.7% (`+3.5pt`) | 99.0% | 87.5% | 94.5% | 73.0% (`+8.5pt`) | 1.15 |
| **🏆 ④ Cost-Aware Dr.GRPO** | **94.8% (`+4.6pt`)** | **99.5%** | **89.5% (`+6.0pt`)** | **95.5%** | **77.5% (`+13.0pt`)** | **1.00 (`-24.8%`)** |

- **Emergent Multi-Turn Self-Correction (`+13.0pt`)**: Under 100% forced 1st-call timeouts (`<OBS>ERR:再試行</OBS>`), `Cost-Aware Dr.GRPO` lifts recovery from `64.5%` (SFT) to **`77.5%`**, reliably executing 5-turn retry → variable lookup → arithmetic composition.
- **Emergent Tool Fusion (`1.33 → 1.00 calls`, `-24.8%`, `+6.0pt` Hard Acc)**: Cost-Aware RL fuses multi-step Hard calls into 100% single compound calls (`calc(34*49+34*22)`), simultaneously cutting latency and raising accuracy from `83.5% → 89.5%`.
- **Browser Tab 12 (`Mini-Agent` INT8 `2.45 MB`)**: Runs at **`490+ tok/s`** in Pure JS with a live toggle to inject forced tool timeouts and watch real-time multi-turn self-correction.

---

## 20. Experiment R: Mini-Audio Multimodal AI (Denoising RVQ Codec + Noise-Robust ASR + Controllable TTS)

Completing the final human modality (Sound/Speech) from scratch on a single RTX 4070 Ti, we built **Mini-Audio (`2.77M` params)** combining a SoundStream/EnCodec-style **4-level Denoising Residual Vector Quantization (RVQ) Audio Codec** (EMA updates + dead-code restart), a **Noise-Robust Audio-to-Text Transformer (ASR)**, and a **Moshi/MusicGen-style Autoregressive Text-to-RVQ-Token TTS Transformer** (`mini_audio_rvq.py`) evaluated on 8 kHz Japanese formant-synthesized speech (`8 words × 3 voice pitches × 3 intonations = 72 combos`, with 4 held out for Zero-Shot).

![Figure 18: Experiment R Mini-Audio Multimodal AI](figures/fig18_mini_audio_rvq.png)

- **RVQ Rate-Distortion (`100.0%` Codebook Utilization across all depths)**: Spec SNR improves monotonically from `9.91 dB` (`1L / 0.16 kbps`) → `11.14 dB` (`2L`) → **`12.73 dB` (`4L / 0.66 kbps`, ~194× compression)** → `13.01 dB` (`8L`).
- **Noise-Robust Listening (Denoising RVQ `+58.6pt` at 0dB)**: At `0.66 kbps` discrete RVQ tokens, exact 3-attribute recognition holds **`97.8%` (Clean) / `97.4%` (10dB) / `95.4%` (5dB) / `81.9%` (0dB)** (up `+58.6pt` from `23.3%` for clean-only RVQ!).
- **Controllable Speaking & Closed-Loop Grading (`100.0%` Seen) + Playable WAVs**: Autoregressively generating 64 RVQ tokens and reconstructing 8 kHz `.wav` via Griffin-Lim hits **`100.0%` exact Word+Voice+Intonation match** across all 68 seen combos (`100%` voice / `75%` word on unseen Zero-Shot combos, mirroring Experiment O's cross-modal compositional entanglement).
- **Browser Tab 13 (`Mini-Audio` INT8 `3.06 MB`)**: Runs end-to-end TTS + 28-iter Radix-2 FFT Griffin-Lim + closed-loop ASR in **`~104 ms`** with live **Web Audio API** playback!

---

## 21. Synthesis & Conclusion

Across all **eighteen experiments (A–R)** on a single 12GB RTX 4070 Ti, we empirically reproduced core architectures, training laws, and failure modes across major areas of modern AI—spanning Transformer pretraining, distillation, model-collapse defense, reasoning RL (`STaR → Dr.GRPO + DAPO`), Sparse MoE, RPO alignment, 4-bit QLoRA 7B, post-Transformers (**Mamba-2 / Hybrid Mini-Jamba / DiffuLLaMA**), Vision-Language (**Mini-LLaVA**), Mechanistic Interpretability (**Top-K SAE**), Test-Time Scaling (**PRM**), Generative Image Synthesis (**Mini-DiT**), Action-Conditioned World Models (**Mini-Genie**), Multi-Turn Autonomous Tool-Use Agents (**Mini-Agent**), and Speech/Audio Multimodality (**Mini-Audio RVQ**).

Our zero-server **13-tab Pure-JS browser demo** (https://huggingface.co/spaces/koheip/mini-gpt-ja-demo) lets anyone inspect all major modalities directly in their browser under the MIT license.

### 21.1 Limitations & Scope

1. **Model & Data Scale**: From-scratch pretrained models in Experiments A–R reach up to `15.3M` parameters on ~4M Japanese characters (~25M tokens) from Aozora Bunko (the only production-scale model is `Qwen2.5-7B 4-bit QLoRA` in Experiment I). As a scale-up validation, a `125.26M` Japanese `Mini-Llama3` was pretrained on `2.500B` tokens of `HuggingFaceFW/fineweb-2` (`jpn_Jpan`) on a single H100 80GB (best held-out Val PPL `33.45`; JGLUE `JCommonsenseQA` 0-shot `51.21%` raw / `43.79%` byte-norm vs `rinna/japanese-gpt2-small` `55.94%` / `42.36%` — paired McNemar `p=0.0002` raw, `p=0.2356` with 10k paired bootstrap 95% CI `[-0.80, +3.66]` pt on byte-norm; modern Japanese BPC `2.5458` vs `2.5074`) and fine-tuned on deduplicated `databricks-dolly-15k-ja` (`15,015 → 14,798` unique; held-out assistant Val PPL `27.17 → 23.68`), with full logs and Figures 20–21 committed under `runs_125m_logs/`; even at 125M scale, open-ended factual recall remains visibly bounded.
2. **Controlled / Synthetic Evaluation**: Experiments H, L, O, P, Q, and R evaluate algorithmic behavior and failure recovery in controlled synthetic or template-based domains; high scores (`95–100%`) reflect in-domain algorithmic fidelity rather than open-world benchmark competence.
3. **Multi-Seed Coverage**: Three-seed statistical reproducibility (`seeds = 42, 123, 777`, mean ± std) has been verified for Experiment A (Distillation) and Experiment R (Denoising RVQ Audio) (`multi_seed_validation.py`, Figure 19), while the remaining experiments are single-seed (`seed=42`) ISO-Param ablations.
4. **Engineering & Operations Scope**: All runs in this paper are solo single-GPU experiments and do not substitute for multi-node distributed cluster operations, team software engineering, or production service deployment.

---

## References

1. Vaswani, A., et al. (2017). *Attention Is All You Need*. NeurIPS.
2. Kaplan, J., et al. (2020). *Scaling Laws for Neural Language Models*. arXiv:2001.08361.
3. Hoffmann, J., et al. (2022). *Training Compute-Optimal Large Language Models (Chinchilla)*. NeurIPS.
4. Fedus, W., Zoph, B., & Shazeer, N. (2022). *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity*. JMLR.
5. Hinton, G., Vinyals, O., & Dean, J. (2015). *Distilling the Knowledge in a Neural Network*. arXiv:1503.02531.
6. Gu, Y., Dong, L., Wei, F., & Huang, M. (2024). *MiniLLM: Knowledge Distillation of Large Language Models*. ICLR.
7. Shumailov, I., et al. (2024). *AI models collapse when trained on recursively generated data*. Nature, 631, 755–759.
8. Zelikman, E., Wu, Y., Mu, J., & Goodman, N. (2022). *STaR: Bootstrapping Reasoning With Reasoning*. NeurIPS.
9. Rafailov, R., et al. (2023). *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*. NeurIPS.
10. Pang, R. Y., et al. (2024). *Iterative Reasoning Preference Optimization (RPO)*. NeurIPS.
11. Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs*. NeurIPS.
12. DeepSeek-AI (2025). *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*. arXiv:2501.12948.
13. Liu, Z., et al. (2025). *Understanding R1-Zero-Like Training: A Critical Perspective (Dr.GRPO)*. arXiv:2503.20783.
14. Yu, Q., et al. (2025). *DAPO: An Open-Source LLM Reinforcement Learning System at Scale*. arXiv:2503.14476.
15. Dao, T., & Gu, A. (2024). *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality (Mamba-2)*. ICML.
16. Lieber, O., et al. (2024). *Jamba: A Hybrid Transformer-Mamba Language Model*. arXiv:2403.19887.
17. Sahoo, S. S., et al. (2024). *Simple and Effective Masked Diffusion Language Models (MDLM)*. NeurIPS.
18. Gong, S., et al. (2025). *Scaling Diffusion Language Models via Adaptation from Autoregressive Models (DiffuLLaMA)*. ICLR.
19. Arora, S., et al. (2023). *Zoology: Measuring and Improving Recall in Efficient Language Models (MQAR)*. ICLR.
20. Liu, H., Li, C., Wu, Q., & Lee, Y. J. (2023/2024). *Visual Instruction Tuning (LLaVA / LLaVA-1.5)*. NeurIPS / CVPR.
21. Radford, A., et al. (2021). *Learning Transferable Visual Models From Natural Language Supervision (CLIP)*. ICML.
22. Xiao, T., et al. (2021). *Early Convolutions Help Transformers See Better*. NeurIPS.
23. Bricken, T., et al. (2023). *Towards Monosemanticity: Decomposing Language Models With Dictionary Learning*. Transformer Circuits Thread (Anthropic).
24. Templeton, A., et al. (2024). *Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet (Golden Gate Claude)*. Transformer Circuits Thread (Anthropic).
25. Gao, L., et al. (2024). *Scaling and Evaluating Sparse Autoencoders (Top-K + AuxK)*. arXiv:2406.04093 (OpenAI).
26. Lightman, H., et al. (2023). *Let's Verify Step by Step (Process Reward Models)*. ICLR 2024 (OpenAI).
27. Snell, C., Lee, J., Xu, K., & Kumar, A. (2024). *Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters*. ICLR 2025 (Google DeepMind).
28. Yue, Y., et al. (2025). *Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?*. arXiv:2504.13837.
29. Peebles, W., & Xie, S. (2023). *Scalable Diffusion Models with Transformers (DiT)*. ICCV.
30. Lipman, Y., et al. (2023) / Liu, X., et al. (2023). *Flow Matching for Generative Modeling / Rectified Flow*. ICLR.
31. Esser, P., et al. (2024). *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis (Stable Diffusion 3)*. ICML.
32. Ha, D., & Schmidhuber, J. (2018). *World Models*. NeurIPS.
33. Hafner, D., et al. (2023) / Bruce, J., et al. (2024). *Mastering Diverse Domains through World Models (DreamerV3) / Genie: Generative Interactive Environments*. ICML.

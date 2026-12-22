---
language:
  - ja
license: mit
library_name: pytorch
pipeline_tag: text-generation
tags:
  - gpt
  - llama3
  - moe
  - bpe
  - transformer
  - from-scratch
  - japanese
  - knowledge-distillation
  - recursive-self-improvement
  - model-collapse
  - reasoning
  - star
  - grpo
  - scaling-laws
  - sft
  - dpo
  - qlora
  - alignment
  - mamba
  - state-space-models
  - diffusion-llm
  - vlm
  - multimodal
  - llava
  - mechanistic-interpretability
  - sparse-autoencoder
  - activation-steering
  - process-reward-model
  - test-time-compute
  - diffusion-transformer
  - flow-matching
  - world-model
  - agentic-rl
  - tool-use
  - audio-multimodal
  - rvq-codec
  - educational
---

# 🤖 Mini-GPT Research Lab — 単一コンシューマGPU上でのフルスクラッチ小型AI実証実験室（全18実験 A〜R）

Python と PyTorch の基礎演算のみでゼロから実装した小規模モデル群（**Mini-GPT / Mini-Llama3-JA / Mini-Mamba-2 / Mini-Jamba / DiffuLLaMA / Mini-LLaVA / Top-K SAE / Neural PRM / Mini-DiT / Mini-WorldModel / Mini-Agent / Mini-Audio**）と 4-bit 量子化 7B モデルを用い、単一コンシューマGPU（NVIDIA GeForce RTX 4070 Ti / 12GB）上で **現代AIの主要アーキテクチャ・学習則・失敗現象を透明な小規模環境で再現・アブレーション検証した全18実験（実験A〜R）** の記録です。

<p>
  <a href="https://github.com/koheip/mini-llm/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/koheip/mini-llm/actions/workflows/ci.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-green.svg"></a>
  <a href="https://huggingface.co/spaces/koheip/mini-gpt-ja-demo"><img alt="Open in Spaces" src="https://huggingface.co/datasets/huggingface/badges/resolve/main/open-in-hf-spaces-sm.svg"></a>
  <a href="https://github.com/koheip/mini-llm"><img alt="GitHub" src="https://img.shields.io/badge/GitHub-koheip%2Fmini--llm-181717?logo=github"></a>
  <a href="https://huggingface.co/koheip/mini-gpt-ja"><img alt="Hugging Face Model" src="https://img.shields.io/badge/Hugging%20Face-koheip%2Fmini--gpt--ja-ffd21e?logo=huggingface"></a>
</p>

- 🎮 **ライブデモ（全13タブ Pure JS ブラウザ内推論：🔊 Mini-Audio・🤖 Mini-Agent・🌍 Mini-Genie・🎨 Mini-DiT→VLM採点・🎛️ SAE脳内ステアリング・🧠 STaR vs Dr.GRPO ＋ ライブ PRM・👁️ Mini-LLaVA・🌀 DiffuLLaMA・🦙 15M Llama 3・🧩 Sparse MoE）**: https://huggingface.co/spaces/koheip/mini-gpt-ja-demo
- 🤗 **Hugging Face モデル（全18実験の学習済み重み・図1〜18・日英論文）**: https://huggingface.co/koheip/mini-gpt-ja
- 💻 **GitHub**: https://github.com/koheip/mini-llm
- 📄 **統合技術レポート（全18実験）**: [PAPER.md (日本語)](PAPER.md) / [PAPER_EN.md (English)](PAPER_EN.md)
- 📑 **主力独立研究（実証比較レポート / 計70 SFTラン：主要65＋WD対照5＋2ベース評価）**: [**Embedding and Output-Head Updates in LoRA Fine-Tuning of Small Japanese Language Models (English Report)**](sft_retention_study/REPORT_SFT_RETENTION.md) | [LaTeX Source (`main.tex`)](sft_retention_study/arxiv_paper/main.tex) — 自作 `Mini-Llama3-125M`（埋め込み共有・2.5Bトークン, 5シード・5点LRスイープ `1.0x/0.1x/0.03x/0.01x/0x`・WD=0対照・300問生成評価）と公開 `llm-jp/llm-jp-3-150m`（埋め込み非共有・2.1Tトークン, 3シード）を用い、LoRA適用時の埋め込み・出力ヘッド更新方針が一般テキストBPC・JGLUE・貪欲生成挙動に与える影響を階層ブートストラップ＋Holm–Bonferroni補正＋Exact McNemar検定で比較した実証研究。

> ### ⚠️ Limitations & Scope（規模・評価・再現性・運用経験に関する限界と前提）
> 本リポジトリは **「小規模モデルを用いて内部の数学・学習挙動・失敗現象をゼロから検証する個人実験室」** であり、実務の大規模開発・運用とは以下の明確な前提差があります：
> 1. **モデル・データ規模と125Mの実測結果**: 実験A〜R の小規模比較は最大 `15.3M` パラメータ・青空文庫約 `400万文字`（約 `2,500万` トークン）です。スケールアップ版として **125.26M 日本語 `Mini-Llama3`** を単一 H100 (80GB) 上で **FineWeb-2 (`jpn_Jpan`) `2.500B` トークン（Chinchilla 最適 20倍則）** 事前学習（最良 Held-Out Val PPL **`33.45`**）し、公開データ **`databricks-dolly-15k-ja`（重複217件除去後 `14,798`件）** で SFT（Held-Out Assistant Val PPL `27.17 → 23.68`）まで完了・全ログを公開しました（[runs_125m_logs/](runs_125m_logs/)）。ただし 125M パラメータの容量制約により、自由対話では依然として事実誤認（ハルシネーション）が生じ、7B以上の実用モデルを代替するものではありません。
> 2. **合成・テンプレート評価の前提**: 実験H（対話DPO/RPO）・L（VLM）・O（DiT）・P（ワールドモデル）・Q（ツールエージェント）・R（音声RVQ）は制御された合成環境・テンプレートデータ上で原理検証を行っており、`95〜100%` の高精度は「制御ドメイン内でのアルゴリズム挙動の再現」を示します。実データ評価へ移行するため、公開日本語指示データ（`kunishou/databricks-dolly-15k-ja`、重複排除後に 95/5 分割）を用いた外部検証＆自由対話プローブ評価（`sft_real_chat_eval.py`）を整備しました。
> 3. **複数シード統計再現性**: 主要2本柱（実験A 知識蒸留・実験R デノイジングRVQ音声）については 3独立シード（`42, 123, 777`）での平均±標準偏差を検証済みです（[図19](figures/fig19_multi_seed_stats.png) / `multi_seed_validation.py`）。残る16実験は固定シード（`seed=42`）による単一実行の ISO-Param 対照実験であり、他実験への多シード展開は今後の課題です。
> 4. **マルチGPU・チーム開発・本番運用の未経験**: `pretrain_125m_ddp.py` は `torchrun` による PyTorch DDP に対応していますが、実ランは単一GPU（ローカル RTX 4070 Ti / 単一クラウド H100）であり、マルチノード分散学習・チーム開発（PRレビューや共同運用）・本番サービス運用を代替するものではありません。
> 5. **自動テスト＆CI**: コア実装の正当性（Byte-BPE 可逆性・Llama 3 KVキャッシュ数値一致・Mamba-2 並列/逐次一致・エージェント `<OBS>` 損失マスク＆AST安全性・DiT/WorldModel/Audio RVQ 形状契約・125M 勾配チェックポイント一致＆原子的Save/Resume・ストリーミング生行番号/トークンバッファ/Python・NumPy・Torch RNG ビット完全一致再開・`repetition_penalty`・SFT重複排除＆プロンプトマスク・自作LoRAマージ数値一致＆特殊トークン勾配マスクの通常語彙ビット不変性）は `pytest`（8/8通過）および GitHub Actions CI（[tests/test_core_invariants.py](tests/test_core_invariants.py)）で継続検証しています。

---

## 🔬 全18個の実証実験と主要成果（実験A〜R）

### 1. 実験A：ホワイトボックス知識蒸留アブレーション (`distill_experiment.py`)
夏目漱石『こころ』＋『坊っちゃん』（251,470文字・語彙数2,465文字）において、540万パラメータの先生モデル（20.64 MB）からわずか **4.9%（1/20サイズ、26.6万パラメータ・1.03 MB）** の超軽量生徒モデルへ蒸留：
- **`Forward-KL (T=1.0, α=0.5)`** が通常学習に対し未知検証 **ValPPL `21.78 → 20.35`（-1.43）** / **Top-1正答率 `37.41% → 38.72%`（+1.31pt）** を達成し、**先生とのPPL差の 67.1% を回復**・**学習効率 2.0倍**・**生成速度 1.73倍**。
- 大規模語彙での高温平坦化（$T=2.0$）と Reverse-KL（MiniLLM方式）の Mode-seeking トレードオフも実測。

![図1：実験A ホワイトボックス知識蒸留アブレーション結果](figures/fig1_distillation.png)

---

### 2. 実験B：10世代モデル崩壊の再現と Forward-KL 自己蒸留×RSI (`self_distill_rsi.py`)
112万パラメータモデルを100%自己生成データ上で10世代再帰学習した比較実験：
- **① 素の再帰学習（Naive）**: 未知人間テキストの ValPPL が `19.25 → 689.77`（35.8倍）へ指数爆発し、語彙の44.6%が絶滅（*Nature* 2024の再現）。
- **② 素のRSI（Best-of-3・KLなし）**: 見かけの自己評価スコアは **`99.69点`（最高値）** なのに、裏側では **ValPPL `697.62`**・**Distinct-3 `20.33%`** へと崩壊する **報酬ハッキング（Goodhartの法則）** を発見。
- **③ 提案手法（自己蒸留×RSI）**: 実験Aで見つけた `Forward-KL (T=1.0)` を自己蒸留アンカーに組み込むことで、10世代後も **ValPPL `25.45`（崩壊を 99.1% 抑制）**・**Distinct-3 `48.05%`（2.36倍維持）** の定常安定を実現。

![図2：実験B 10世代モデル崩壊の再現と自己蒸留×RSIによる防止効果](figures/fig2_model_collapse_rsi.png)

---

### 3. 実験C：検証可能報酬による思考型RSI — ミニSTaR / DeepSeek-R1風 (`reasoning_rsi.py`)
繰り上がり・繰り下がりを含む3桁加減算において、人間が教えた途中式（`<思考>...</思考>`）わずか **220問のみ** から6世代の自己探索（Python厳密自動検証）を実行：
- 完全未知の500問に対する正答率が、思考なしモデル **`0.40%`**・RSI前（Gen 0）**`7.80%`** から、追加人間データ0問のまま Gen 6 で **`86.00%`（+78.20pt / 11倍）** へ向上（RTX 4070 Tiで62.9秒）。
- 難易度を教えていないのに **易（繰上0回）→ 中（1回）→ 難（2回連続: `6.8% → 82.2%`）** の順に開眼する **創発的セルフ・カリキュラム** を観測。

![図3：実験C 検証可能報酬による思考型RSI](figures/fig3_reasoning_rsi.png)

---

### 4. 実験D：本家 DeepSeek-R1 の核心「Dr.GRPO + DAPO」強化学習 vs STaR (`grpo_reasoning.py`)
実験Cの STaR（`86.0%`）に、フレッシュ20,000問プールからの **DAPO Dynamic Frontier Sampling** と **Dr.GRPO 不偏アドバンテージ ($A = r - \bar{r}$)** によるオンライン強化学習（300ラウンド・170秒）を適用：
- 未知500問正答率が **`86.00% → 91.60%`（エラー率 40.0% 削減）** へ到達。
- 最難関の2回連続繰上/借が **`82.2% → 92.4%`（+10.2pt）** と急伸し、STaRが誤答した `901-456=445`・`500-247=253` を含む注目エッジケースを **6/6 すべて正答**。
- 素のGRPOの停滞（有効群 3/40・KLスパイク）と、Gen 0 からの純RL（`7.6% → 11.0%`）に対する Cold-Start SFT + RL の優位性も実証。

![図4：実験D Dr.GRPO + DAPO vs STaR 比較結果](figures/fig4_grpo_vs_star.png)

---

### 5. 実験E：現代LLMアーキテクチャ刷新「自作 Byte-BPE ＋ Llama 3 構造＆KVキャッシュ」vs 旧GPT-2 (`llama3_bpe_experiment.py`)
2019年型GPT-2構造から、現代LLM標準の **自作 Byte-level BPE (2,048語彙・1.11秒学習) ＋ RMSNorm ＋ RoPE ＋ SwiGLU ＋ 4:1 GQA ＋ KV-Cache** へゼロから全面刷新して公正BPC比較：
- **1/5サイズ（1.06M）の Llama 3 構造** が 5.4M の旧GPT-2先生（`PPL 19.65`）を上回る（**文字換算 PPL `17.54` / BPC `4.1326` / 収束速度 3倍**）。
- **自作 Byte-BPE** で未知文字OOV **0.00%**（現代文・英語・絵文字も100%完全可逆）、1トークン=`1.544文字`（実質文脈 1.54倍）。
- **GQA + KV-Cache** は No-Cache と誤差 `3.93e-6` で厳密一致し、CPU 256tk生成で **`1.96×`（`622.5 t/s` ≒ 約961文字/秒）** を達成。

![図5：実験E Llama 3 + Byte-BPE vs 旧GPT-2 比較](figures/fig5_llama3_bpe.png)

---

### 6. 実験F：Sparse MoE（Mixture of Experts / 8 Experts Top-2）と日本語専門分業の創発 (`moe_experiment.py`)
Llama 3 の Dense FFN（1.07M）を **8 Experts Top-2（総 2.84M / 稼働 1.07M で ISO-FLOPs 計算量完全一致）** へ拡張し、Switch Transformer 負荷分散損失と専門分業を解析：
- **Routing Collapse 防止**: 補助ロスなし（$\lambda=0$）では偏り **11.8倍**（Exp 7 が `30.2%` 独占）となった一方、負荷分散あり（$\lambda=0.05$）では全8人が `11.7%〜13.3%`（Entropy **`2.998 / 3.000`**）へ完全均一化。
- **教師なしの日本語「専門分業」が自然創発**: Layer 3 で **Exp 1＝漢字(`40.4%`)、Exp 3＝カタカナ(`75.5%`)＆漢字(`38.4%`)、Exp 2＝ひらがな文法(`22.8%`)、Exp 5＝改行(`67.1%`)＆会話括弧(`48.8%`)、Exp 7＝句読点(`72.7%`)** と見事に機能分化！
- **ISO-FLOPs 立ち上がり優位**: Step 200時点で Dense `PPL 40.21` に対し MoE は **`PPL 26.41`**（Top-1 `+7.03pt`）、最終Top-1も `42.41%` で勝利。

![図6：実験F Sparse MoE の負荷分散効果と日本語専門分業マップ](figures/fig6_moe_specialization.png)

---

### 7. 実験G：400万文字日本語スケーリング則実証・Sparse MoE逆転・1,534万パラメータ本気版 `Mini-Llama3-JA-15M` (`scaling_15m_experiment.py`)
青空文庫の著作権切れ名作 **72作品・4,003,407文字（従来の約16倍・ユニーク4,736字）** と自作 **4,096語彙 Byte-BPE（学習3.46秒・実質文脈386文字）** を用い、未知40万文字上でデータ規模・Sparse MoE・モデル規模の3軸スケーリング則を実証：
- **データ14.4倍スケーリング**: 同一 4.07M Dense Llama 3 でも、小データ（25万字）の過学習 `PPL 50.43`（BPC `5.6562`）から、大データ（360万字）で **`PPL 20.91`（BPC `4.3861` / -58.5%低減）** へ大幅に改善。
- **Sparse MoE の「スケーリング逆転」を実証**: 実験Fの小データでは過学習負け（`+0.107 BPC`）だった Sparse MoE（総 11.15M / 稼働 4.07M = Denseと同一計算量）が、大データでは全ステップで Dense を大きく上回るし **`BPC 4.3861 → 4.2546 (-0.1315)` / `文字換算PPL 20.91 → 19.09 (-8.7%低減)`** の大逆転勝利！
- **フラッグシップ `Mini-Llama3-JA-15M`（15,341,952パラメータ / 8層 / 384次元 / GQA 6:2 / SwiGLU 1152）**: RTX 4070 Ti 上でわずか **131.5秒** の学習で最良 **`BPC 4.1625`（文字換算 `PPL 17.91`）** を達成し、文体・ジャンル（探偵小説調・女性丁寧語・会話括弧・字下げ）を自律的に使い分ける長文日本語生成を実現。

![図7：実験G 400万文字日本語スケーリング曲線＆Sparse MoE逆転実証](figures/fig7_scaling_15m.png)

---

### 8. 実験H：自作15M本気版の対話AI化「応答マスク SFT ＋ Pure DPO vs RPO (DPO+NLL)」(`sft_dpo_chat_15m.py`)
実験Gの事前学習済み `Mini-Llama3-JA-15M`（1,534万パラメータ）を、プロンプト損失マスク付き **SFT** と凍結参照方策 $\pi_{\text{ref}}$ を用いた **DPO** で対話アライメント（Train/Eval重複ゼロ厳密分離・5失敗モード評価）：
- **Base → SFT で対話能力が一気に開花**: 事前学習そのまま（選好勝率 `46.8%`・停止率 `0%`・誠実回避 `0%`）から、応答マスク SFT で未知選好勝率 **`99.1%`**・Chosen PPL **`376.96 → 1.51`**・綺麗停止率 **`87.5%`**・未知オフライン誠実回避率 **`100.0%`** へ大幅転換。
- **Pure DPO の「Chosen尤度ドリフト」を再現**: `Pure DPO (λ_NLL=0.0)` は悪応答を強力抑制（`RejPPL 116.9 → 2,789.3`）する一方、正例確率まで同時に下がる既知の副作用により Chosen PPL が `1.51 → 1.62` へ悪化し、綺麗停止率が **`87.5% → 68.8%`（-18.7pt）** へ崩壊。
- **Llama 3.1 方式「DPO+NLL [RPO] ($\lambda_{\text{NLL}}=0.35$)」で安定化・解消**: 全5失敗モードで未知選好勝率 **`100.0%`**・報酬マージン **`+5.36`**・悪応答抑制 **14.1倍（`RejPPL 1,645.8`）** を達成しつつ、Chosen PPL **`1.53`**・綺麗停止率 **`87.5%`**・未知誠実回避率 **`100.0%`** を抑制・防御！ `python chat_15m.py` で直接会話可能。

![図8：実験H 15.3M対話AI化（Pure DPO ドリフト vs RPO 安定化＆4段階比較）](figures/fig8_sft_dpo_alignment.png)

---

### 9. 実験I：Qwen2.5-7B-4bit の実用活用「7B→15M ブラックボックス蒸留 ＆ 4-bit QLoRA 自分専用化」(`distill_7b_to_15m.py` / `qlora_7b_personal.py`)
`Qwen2.5-7B-Instruct`（4-bit NF4 量子化・**VRAM 5.17GB / 205.4 tok/s** バッチ推論）を RTX 4070 Ti（12GB）上で動かし、2つの実用パイプラインを実証：
- **7B先生（7.6B）→ 自作15M生徒（1/496サイズ）ブラックボックス対話蒸留**: 7B先生が自動合成した多様な日本語対話260件を蒸留＋RPO仕上げした結果、未知7B自然会話の **OOD-PPL が `189.77（実験H） → 27.58`（-85.5% / 約6.9倍改善）** へ大幅向上し、実験H未知選好勝率 **`100.0%`** ＆ 綺麗停止率 **`100.0%`** を両立！
- **Qwen2.5-7B の 4-bit QLoRA 自分専用チューニング**: 全76億パラメータのわずか **`0.53%`（4,037万 / r=16・全7線形層）** のみを **最大VRAM 8.39GB・158.6秒** で学習（保存アダプタ `154.1MB`）。未知ドメイン **ValPPL `36.77 → 1.02`（-97.2%）**・独自事実再現率 **`12.5% → 66.7%`（5.3倍）** へ激変し、`python chat_qwen7b_qlora.py` で専属7BローカルAIと会話可能。

![図9：実験I 7B→15Mブラックボックス蒸留＆Qwen2.5-7B 4-bit QLoRA実証](figures/fig9_qwen7b_distill_qlora.png)

---

### 10. 実験J：高難度マルチタスク推論「2桁×2桁掛け算（最大4桁）＆ 実行検証Pythonコード生成」STaR → Dr.GRPO + DAPO (`reasoning_hard_grpo.py`)
1.59M の `Mini-Llama3` 単一モデルで、3桁加減算を超える2つの高難度検証可能タスク（① 部分積分解を要する **2桁×2桁掛け算・未知400問**、② AST安全サンドボックス＋6件のユニットテスト実実行で検証する **Python関数生成・未知88問**）へ挑み、初期シード390問のみから二段階自己進化を実行：
- **2桁×2桁掛け算（未知400問・最大4桁）**: No-CoT **`0.50%`** → Seed Gen 0 **`7.00%`** → STaR Gen 5 **`51.25%`** → **Dr.GRPO + DAPO `60.25%`（+9.00pt / 最難関 `>=50×50` は `46.0% → 57.5%` / +11.5pt！）** — 全180ラウンドを通して30ラウンドごとに単調上昇！
- **実行検証Pythonコード生成（未知88問・6テスト全通過）**: No-CoT **`80.68%`** → Gen 0 **`82.95%`** → STaR **`94.32%`** → **Dr.GRPO + DAPO `96.59%`**！
- **ブラウザデモ Space アップグレード**: Pure JS に **INT8 量子化 Llama 3（15.3M / 14.8MB / 21.8 tok/s）チャットタブ** と **Sparse MoE（INT8 / 2.79MB / 211文字/秒）リアルタイム専門分業色分けビジュアライザ** を追加公開！

![図10：実験J 高難度マルチタスク推論（2桁×2桁掛け算＆実行検証Pythonコード生成）](figures/fig10_hard_reasoning_code_grpo.png)

---

### 11. 実験K：ポストTransformer 4大アーキテクチャ直接対決「Llama 3 vs Mamba-2 (SSD) vs Hybrid (Mini-Jamba) vs 離散拡散LLM (DiffuLLaMA)」(`post_transformer_experiment.py` / `run_diffullama_and_mqar2.py`)
青空文庫400万文字（未知40万文字検証 / 4,096 Byte-BPE）上で、**ISO-Param（約4.0M）** の4大アーキテクチャをフルスクラッチ実装して直接対決：
- **Hybrid（Mini-Jamba：5層 Mamba-2 + 中央1層 GQA Attention / 3.97M・最少パラメータ）が総合1位**: 未知検証 **`BPC 4.4028`（文字換算 PPL `21.15`）** で、純粋 Llama 3（`BPC 4.6293` / PPL `24.75`、**-14.5% PPL改善**）も純粋 Mamba-2（`BPC 4.4371` / PPL `21.66`）をいずれも上回りつつ、4,096トークン時の推論キャッシュを **`-70.6%` 削減**！
- **純粋 Mamba-2（SSD / Attention完全ゼロ）の数学的厳密一致＆$O(1)$省メモリ**: チャンク並列 Tensor-Core 学習 ⇔ $O(1)$ 再帰推論が最大誤差 **`1.49e-07`** で厳密一致し、Attention ゼロのまま Llama 3 を `-0.1922 BPC`（`-12.5%` PPL）上回りつつ、4,096トークンでも推論状態メモリは **`250.2 KB` 定数（Llama 3 比 `16.4×` 小）** を維持。
- **離散拡散LLM の対称性プラトー再現 → DiffuLLaMA 適応＆双方向穴埋め実証**: ゼロ学習の双方向拡散が対称性プラトー（`NELBO-BPC 7.20`）で足踏みする現象を再現した上で、AR重みから因果マスクを外して拡散適応（**DiffuLLaMA / Dream-7B 方式**）すると **`NELBO-BPC 5.21`（`-1.98 BPC` 改善）** へ改善。 64トークン並列生成は `K=8` で `34ms`（`K=64`比 `7.6×` / 逐次AR比 `20.0×`）を記録し、ARでは不可能な **双方向穴埋め（右側文脈 `「と彼は静かに答えた。」` を先読みして直前に `「静かだ」` を生成）** も実証。
- **連想記憶（MQAR）の短距離 vs 長距離逆転＆2層Attention効果**: 短距離（`SEQ=64`）では Mamba-2 が `73.1%`（12ペアでも `65.0%`）と優位な一方、長距離ノイズ増（`SEQ=96`）では Llama 3（`54.0%`）が Mamba-2（`28.1%`）を逆転。Hybrid も Attention 1層→2層で **`29.6% → 46.7%`（+17.1pt）** へ急伸し Induction Head 理論を裏付け。
- **ブラウザデモ Space に Tab 7 追加**: Pure JS で **INT8 量子化 `Mini-DiffuLLaMA`（4.07M / 約4.1MB）** をブラウザ内ライブ実行し、ノイズ `░░░░` から日本語が並列に浮かび上がる過程＆双方向穴埋めを体験可能！

![図11：実験K ポストTransformer 4大アーキテクチャ直接対決（Llama 3 vs Mamba-2 vs Hybrid vs DiffuLLaMA）](figures/fig11_post_transformer.png)

---

### 12. 実験L：画像が見える自作ミニVLM「Mini-LLaVA (5.15M)」フルスクラッチ視覚言語モデル (`vlm_llava_experiment.py`)
テキスト専用だった自作LLMに **Early-Conv `Mini-ViT`（`1.99M` / 64×64 RGB → 64視覚パッチトークン）＋ LLaVA-1.5 方式 2層 MLP Projector（`115K`）＋ `Mini-Llama3`（`3.04M`）** をゼロから接続し、本家 LLaVA 準拠の3段階学習（Stage 0 視覚事前学習 → Stage 1 ViT凍結接続 → Stage 2 End-to-End 統合学習）と目隠し対照（Blind LLM）を実証：
- **未知画像 5大視覚タスクで大幅改善**: 目隠し（画像ゼロ）`32.5%` → Stage 1 `78.8%` → **Stage 2 総合 `84.8%`（色・形認識 `100.0%`・日本語完全説明 `98.8%`・個数カウント `92.5%`）**！
- **Stage 0「CLIPグローバル平均のサボり現象」の発見と解決**: 単純な CLIP 対照学習だけでは背景・色・個数で `R@5 98%` に達して形認識をサボる現象を発見し、パッチ幾何属性の分離事前学習（25.1秒）を加えることで未知128枚検索 **`R@1 91.4% / R@5 100.0%`**・パッチ色 `95.1%`・パッチ形 `92.7%` へ覚醒。
- **クロスモーダル視線ヒートマップ可視化**: 左上に赤い丸・右下に青い星がある同一画像に対し、「左上」を問うと左上象限へ **`67.1%`**、「右下」を問うと右下象限へ **`41.0%`** と、質問に応じてAIの視線が画面上を物理的に移動する様子を可視化。
- **Zero-Shot 未知組合せ（`紫の星`・`緑の十字`）と組合せハルシネーション**: 学習から完全除外した組合せを初見 **`15.0%`** 正解（Blind `0%` / Stage 1 `0.8%`）しつつ、誤答側で既知組合せへ引きずられる **Compositional Entanglement** も定量再現。
- **ブラウザデモ Space に Tab 8 追加**: Pure JS（INT8 `Mini-LLaVA`）で自分で図形を配置して質問し、リアルタイムに日本語回答＆視線ヒートマップを体験可能！

![図12：実験L 画像が見える自作ミニVLM「Mini-LLaVA (5.15M)」実証＆視線ヒートマップ](figures/fig12_mini_llava_vlm.png)

---

### 13. 実験M：メカニスティック解釈性「Sparse Autoencoder (SAE) ＆ 脳内特徴ステアリング — Golden Gate Mini-Llama3」(`sae_steering_experiment.py`)
Anthropic *Towards Monosemanticity* / *Golden Gate Claude* と OpenAI *Top-K + AuxK SAE* を自作 15.34M 日本語モデル（`Mini-Llama3-JA-15M`）の **50%中間層（Layer 4 残差ストリーム, `d=384 → 8倍拡張 3,072特徴`, `||h||=26.3`）** へフルスクラッチ適用：
- **Top-K SAE ($k=32$ + AuxK) で死滅特徴ゼロ ＆ CE復元率 `96.8%`**: 従来の L1-SAE（生存率 `42.7%` / CE復元 `78.1%`）に対し、`98.96%` 疎のまま **特徴生存率 `100.0%`・説明分散 $R^2=88.3\%$・実モデル組込 CE復元率 `96.8%`** を達成。
- **「重ね合わせ（Superposition）」分離の直接証拠**: 6概念平均の単一特徴 F1 が **Raw 384 ニューロン `26.5%` → SAE 特徴 `39.5%`（`+13.0pt`）** へ躍進（会話引用「…」 **`+33.0pt`**・敬語 **`+30.1pt`**）。生ニューロン **`Raw #328`** は「AI技術」と「カタカナ」両方に発火する多義ニューロンだったが、SAE が **`#1741`（AI技術）** と **`#861`（カタカナ）** へ分離。
- **単一特徴ベクトルによる双方向「Golden Gate Mini-Llama3」因果ステアリング**: Layer 4 へ単一の単位ベクトル $d_f$ を加算/減算（$h \leftarrow h + \alpha \cdot d_f$）するだけで行動を自在操縦：
  - **AIオタク化 (`#1741`)**: 日常会話12問で **`0.0% (α=0) → 83.3% (α=+8) → 91.7% (α=+14)`**（「こんにちは！元気ですか？」が突如 Transformer 技術解説へ変貌）。
  - **誠実拒否 ON (`#668`)**: 日常会話12問で **`0.0% (α=-12) → 8.3% (α=0) → 41.7% (α=+14)`**（「おはようございます！」に対し突然「何かお手伝いできることはできません。気象庁や天気予報アプリでご確認ください。」と拒否発火）。
  - **誠実拒否 OFF 解除 (`#668` 負介入)**: 天気・時刻・株価等8問の拒否率が **`87.5% (α=0) → 50.0% (α=-14) → 0.0% (α=-20)`** へ低下。
- **ブラウザデモ Space に Tab 9 追加**: Pure JS で 15M Llama 3 の Layer 4 残差ストリームへリアルタイムに SAE 特徴ベクトルを加減算し、スライダーで性格・拒否を操縦可能！

![図13：実験M メカニスティック解釈性「Sparse Autoencoder (SAE) ＆ 脳内特徴ステアリング」](figures/fig13_sae_steering.png)

---

### 14. 実験N：推論時スケーリング則「Process Reward Model (PRM) ＆ 検証器過最適化の解明」(`test_time_scaling_prm.py` / `test_time_scaling_atomic.py` / `run_ood_prm_ablation.py`)
OpenAI o1 / Lightman et al. (2023) *"Let's Verify Step by Step"* と Snell et al. (2024) *"Scaling LLM Test-Time Compute Optimally"* を2つの途中式粒度（Regime 1: 2桁×2桁掛け算 400問 / Regime 2: 原子3ステップ 3桁加減算 500問）で実証：
- **ISO-Param 検証器 (~600K) 対決で PRM が ORM を全条件で上回る**: 同一サイズでも3ステップ途中監督を持つ **PRM** が ORM を **`+3.7pt〜+9.1pt` AUROC** 上回り（STaR `82.0% → 91.1%` / Dr.GRPO `82.3% → 90.6%`）、**Step 1 繰上ミスを `95.8%〜98.1%` の高精度で早期検知**（2桁×2桁最難関 `89*99=8811` の途中誤り救出も実証）。
- **最難関2回繰上の誤答率 `-32.9%` 削減 ＆ 素の BoN での検証器過最適化を再現**: Dr.GRPO 未知500問で **PRM 重み付き多数決 (`N=32`) が `91.6% → 92.8%`（誤差 `-14.3%`）**、最難関2回繰上は **Step-Level PRM Beam Search (`N=32`) が `92.4% → 94.9%`（難問誤答率 `-32.9%` 削減！）** を達成。一方、素の `ORM-BoN` は $N$ を増やすほど逆に悪化（`56.0% → 52.8%` / `92.0% → 90.2%`）する **検証器過最適化（Goodhart の法則）** を定量再現。
- **Post-RL エントロピー収縮 ＆ 高温 OOD 報酬ハッキングの二重防御**: RL済モデルは `T=0.85` で平均 `1.25` 通りの答しか出ず、`T=1.30→1.70` で多様性（`13.46` 通り）と `Pass@32 = 96.0%` を解放する一方、通常 `PRM-BoN` は OOD 崩壊（`89.0% → 15.4%`）。**Multi-Temp OOD-Robust PRM (`+23.2pt` 回復)** と **Snell 方式 PRM 重み付き多数決 (`92.4%` 堅持 / BoN比 `+46.8pt`)** による抑制・防御を実証！
- **ブラウザデモ Space の Tab 1 アップグレード**: 学習済み `PRM`（INT8 約620KB）を Pure JS へ搭載し、ブラウザ内で **`N=8` 並列 `<思考>` × 3ステップ PRM リアルタイム採点 ＆ 重み付き多数決** を体験可能！

![図14：実験N 推論時スケーリング則「Process Reward Model (PRM) ＆ 検証器過最適化の解明」](figures/fig14_test_time_scaling.png)

---

### 15. 実験O：生成系マルチモーダル「Mini-DiT（Diffusion Transformer ＋ Rectified Flow Matching）」(`dit_flow_experiment.py`)
SD3 / Flux / Sora 方式の **adaLN-Zero DiT ＋ 非PADマスク Cross-Attention（4.99M, 64×64 RGB）** をゼロから構築し、実験Lの学習済み `Mini-LLaVA` を審判とする閉ループ再読解で検証：
- **Rectified Flow Matching が同一5M DDPM を `3.9倍` 大きく上回る**: 直線速度場により **`K=4`（`2.3ms/枚`）** で背景・色・配置を即座に結晶化（`Mini-LLaVA` 認識 **`27.7%`** / `K=32` で **`32.5%`** vs DDPM `8.4%`）。
- **CFG 用量反応と過飽和トレードオフ**: $w=1.0$（`16.9%`）→ **$w=4.5$（最適帯 `36.1%`）** へ忠実度が倍増し、$w=7.0$ で過飽和クリップが `15.5%` へ4倍急増して反転。
- **多図形生成＆Zero-Shot 未知組合せ（学習0回：`紫の星`・`緑の十字`）**: 4図形同時配置の全4色・4位置を一致生成し、学習0回の未知組合せでも **客観ピクセル色・配置 `100.0%`** を達成（輪郭形状における対称的な Compositional Entanglement も確認）。

![図15：実験O 生成系マルチモーダル「Mini-DiT（Rectified Flow Matching vs DDPM）」](figures/fig15_mini_dit_flow.png)

---

### 16. 実験P：ミニ・ワールドモデル「Mini-Dreamer / Genie」（行動条件付きニューラル物理 ＆ 夢想内MPC）(`world_model_dreamer.py`)
ゲームエンジンを使わず、**14倍前景重み付き Visual Autoencoder（595K）＋ Action-Conditioned Causal Dynamics Transformer（1.52M / 総計 2.11M）** だけで 32×32 RGB の2D物理世界（重力・壁反射・パドル操作・キャッチ/落下報酬）を丸ごと「頭の中でシミュレート」：
- **小物体ロスレス符号化**: 画面の1.7%しかないボールを **PSNR `38.21 dB`・ボール誤差 `0.03px`・パドル誤差 `0.02px`** で 64次元潜在状態へ圧縮。
- **25フレーム閉ループ夢想（実画像ゼロ）＆ イベント報酬検知 `90.0%`**: 行動条件付けでパドル誤差が `4.68px → 0.21px`（22倍高精度）へ大きく減少し、**Rollout-Stabilized（8歩閉ループ夢想逆伝播）** でキャッチ/落下報酬の符号検知率が **`78.8% → 90.0%`（`+11.2pt`）** へ向上。
- **反事実アクション制御（誤差 `0.0〜0.4px`）**: 同一初期画面（`px=16.0`）から `LEFT`（`5.0px` / 真`5.0`）・`STAY`（`15.8px`）・`RIGHT`（`27.4px` / 真`27.0`）へ物理通りに分岐し、落下赤フラッシュまで夢想発火。
- **Imagination-Only MPC で現実ゲーム `100.0%`（68/68）完全キャッチ**: 現実シミュレータを見ず「夢の中の10歩先読み」だけで行動選択した結果、無作為方策 **`45.3%`** に対し **`100.0%`（Oracle 実シミュレータと同点！）** を達成！
- **ブラウザデモ Space に Tab 10（Mini-Genie）＆ Tab 11（Mini-DiT＋閉ループVLM採点）を追加（全11タブ完全版）**: Pure JS INT8 で、ゲームエンジン0行のワールドモデル（`1.85 MB`）と4歩画像生成→自作VLM日本語採点（`5.38 MB`）をブラウザ単体でライブ体験可能！

![図16：実験P ミニ・ワールドモデル「Mini-Dreamer / Genie」（25歩閉ループ夢想＆夢想内MPC）](figures/fig16_world_model.png)

---

### 17. 実験Q：自律ツール利用エージェント「Mini-Agent」（Tool-Use × 自己修正 × ツール統合 Dr.GRPO）(`agentic_tool_rl.py`)
2.40M の 6層 `Mini-Llama3`（RoPE + RMSNorm + SwiGLU + GQA）に、外部サンドボックス（電卓 `calc` ＋ 暗記不可能な毎問ランダム隠し変数 `get(A..F)`）とのマルチターン対話を `<OBS>` 損失マスク付きで強化学習し、4条件 ISO-Param で完全未知 600問＋強制障害 200問を実証：
- **総合正答率 `31.2% → 94.8%`**: ツール無し CoT（Easy `93.5%` / Hard `0.0%` / 動的変数 `0.0%`）に対し、`Cost-Aware Dr.GRPO` は Easy **`99.5%`**・Hard **`89.5%`**・暗記不可能な動的変数 **`95.5%`** で総合 **`94.8%`**（SFT `90.2%` から `+4.6pt`）に到達。
- **強制ツール障害からの自律自己修正（`64.5% → 77.5%` / `+13.0pt`）**: 1回目ツール呼び出しで強制的に `<OBS>ERR:再試行</OBS>` を返す障害注入下において、**グループ統一障害注入**＋**非対称負勾配抑制（`0.25×`）＋参照KL（`β=0.035`）** により 5ターン連続の自律リトライ〜変数結合〜正解到達を安定創発。
- **Hard 複合計算のツール統合（Tool Fusion）**: 3段階呼び出しを **100% 単一呼び出し `calc(34*49+34*22)`（`1.33回 → 1.00回`, `-24.8%`）** へ自動圧縮しつつ正答率も `83.5% → 89.5%`（`+6.0pt`）へ同時向上！
- **ブラウザデモ Space に Tab 12（Mini-Agent）を追加（全12タブ完全版）**: Pure JS INT8（`2.45 MB` / `490+ tok/s`）で、ライブ変数ストア＋「⚡ 1回目ツール強制タイムアウト注入」による自己修正をブラウザ単体で実体験可能！

![図17：実験Q 自律ツール利用エージェント「Mini-Agent」（マルチターン Dr.GRPO 自己修正＆ツール統合）](figures/fig17_agentic_tool_rl.png)

---

### 18. 実験R：ミニ音声マルチモーダル AI「Mini-Audio」（RVQ 音声トークン化 ＋ 聴く＆鳴らす）(`mini_audio_rvq.py`)
SoundStream / EnCodec / Moshi 方式の **デノイジング残差ベクトル量子化（RVQ）オーディオコーデック ＋ 聴くAI（耐雑音ASR） ＋ 話すAI（自己回帰RVQ-TTS）**（総計 `2.77M`）をゼロから構築し、8kHz 日本語フォルマント音声（8単語×3声質×3抑揚＝72組合せ、4組合せ Zero-Shot 除外）で検証：
- **デノイジング RVQ Rate-Distortion（全階層 Codebook 利用率 `100.0%`）**: 1層 (`0.16 kbps`, `9.91 dB`) → 2層 (`11.14 dB`) → **4層 (`0.66 kbps`, 約194倍圧縮, `12.73 dB`)** → 8層 (`13.01 dB`) と単調向上。
- **耐雑音 聴くAI（0dB強雑音で `+58.6pt` 改善）**: 0.66 kbps の離散 RVQ トークンだけでも Clean **`97.8%`**・10dB **`97.4%`**・5dB **`95.4%`**・**0dB `81.9%`**（Clean単独学習 RVQ `23.3%` から `+58.6pt`）を維持。
- **制御可能 TTS 閉ループ判定 `100.0%` ＆ 実再生 WAV 生成**: 日本語条件から64個の離散音声トークンを自己回帰生成→Griffin-Limで8kHz WAV復元した結果、既知68組合せで **単語/声質/抑揚すべて `100.0%` 完全一致**！Zero-Shot 未知4組合せでも声質 **`100.0%`**・単語 **`75.0%`**（実験Oと共通の組合わせ絡み合いを確認）。
- **ブラウザデモ Space に Tab 13（Mini-Audio）を追加（全13タブ完全版）**: Pure JS INT8（`3.06 MB`・約 `104 ms`）＋ **Web Audio API** でブラウザから実際に音を鳴らし、閉ループASR採点＆5dB/0dB耐雑音デノイズまで体験可能！

![図18：実験R ミニ音声マルチモーダル AI「Mini-Audio」（デノイジングRVQ・耐雑音ASR・閉ループTTS）](figures/fig18_mini_audio_rvq.png)

---

## 📊 複数シード統計再現性検証（3独立シード：`42, 123, 777` | `multi_seed_validation.py`）

単一シードの偶然性を排除するため、シードごとに初期重み・ミニバッチ順序・雑音サンプルをすべて独立再生成し、RTX 4070 Ti 上で主要2本柱の 3 シード統計検証を実施しました（総実行時間 `309.4秒` / 結果ログ：`multi_seed_results.json`）：

| 検証トラック | 手法比較 | 指標（3独立シード mean ± std） | 改善幅（mean ± std） | 勝率 |
| :--- | :--- | :--- | :--- | :---: |
| **実験A：知識蒸留**（青空文庫 漱石） | Student Baseline (0.27M CE) → **Forward-KL (T=1.0)** | Val PPL: `21.79 ± 0.24` → **`20.42 ± 0.06`**<br>Top-1 Acc: `37.41 ± 0.37%` → **`38.42 ± 0.06%`** | **PPL `-1.37 ± 0.20`**（Gap回復 **`81.0 ± 26.9%`**）<br>シード間標準偏差（std）を **`0.24 → 0.06`（1/4）** へ縮小 | **3/3** |
| **実験R：音声RVQ**（8kHz 日本語音声） | Clean-Only 4L RVQ → **Denoising 4L RVQ (35% noisy)** | 0 dB ASR: `24.1 ± 5.0%` → **`75.5 ± 3.0%`**<br>5 dB ASR: `57.3 ± 5.0%` → **`90.6 ± 0.2%`**<br>Clean ASR: `93.2 ± 1.5%` → **`95.7 ± 0.5%`** | **0 dB `+51.4 ± 2.6 pt`** / **5 dB `+33.2 ± 4.9 pt`**<br>Codebook利用率 **`99.9 ± 0.2%`** | **3/3** |

![図19：3独立シード統計再現性検証（実験A 知識蒸留 ＆ 実験R デノイジングRVQ音声）](figures/fig19_multi_seed_stats.png)

---

## 🚀 スケールアップ実証：125.26M 日本語 Mini-Llama3（2.5B FineWeb-2 単一H100完走）＆ 実データ Dolly-15k-ja SFT

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/koheip/mini-llm/blob/main/colab_train_125m.ipynb)

15M・青空文庫・合成テンプレート評価の限界を超えるため、**`125,264,640` パラメータ（125.26M）の `Mini-Llama3`** を **Chinchilla 理論最適量（`2.500B` トークン＝20×パラメータ数）** の現代日本語 Web コーパスで事前学習し、公開実データ SFT・外部評価まで完走させました（全生ログ：[metrics_125m_fw2.jsonl](runs_125m_logs/metrics_125m_fw2.jsonl) / [sft_eval_report_125m.json](runs_125m_logs/sft_eval_report_125m.json) / [decoding_ablation_125m.json](runs_125m_logs/decoding_ablation_125m.json)）。

### 1. 構成・仕様と H100 実測結果
- **モデル構成**: `n_layer=16, n_embd=768, n_head=12, n_kv_head=4 (GQA 3:1), ffn_dim=2048 (SwiGLU), vocab_size=32,000, block_size=1024, Weight Tying` ＝ 正確に **`125,264,640` パラメータ**（[`pretrain_125m_ddp.py`](pretrain_125m_ddp.py)：`torchrun` PyTorch DDP 対応、本ランは Modal 上の単一 **NVIDIA H100 80GB HBM3** で実行）。
- **トークナイザー**: 実験Eの純Python自作 Byte-BPE とは別実装として、125M 版では **Hugging Face `tokenizers`（Rust Byte-Level BPE・FineWeb-2 先頭 2,500 文書学習・32,000語彙）** を使用（[`runs_125m_logs/tokenizer_ja_32k.json`](runs_125m_logs/tokenizer_ja_32k.json)）。

| ステージ | データセット・条件 | 実測メトリクス（コミット済みログより転記） |
| :--- | :--- | :--- |
| **Stage 1: 事前学習** | `HuggingFaceFW/fineweb-2` (`jpn_Jpan`)<br>`Step 1 → 9,537` / **`2,500,067,328` トークン（2.500B）**<br>固定 Held-Out 検証: 未知 `524,288` トークン | Train Loss: `10.5238 → 3.3768`<br>Held-Out Val Loss: `10.4858 → 3.5114`（最良 **`3.5102`** @ Step 9,000）<br>**Held-Out Val PPL: `35,802.5 → 33.49`（最良 `33.45`）**<br>定常平均速度 **`231,166 tok/s`** / Peak VRAM **`22.47 GB`** |
| **Stage 2: 実データ SFT** | `kunishou/databricks-dolly-15k-ja`<br>分割前重複排除: `15,015 → 14,798`（**217件除去**）<br>Train `14,059` / Held-Out Val `739`（`63,376`応答tk・`171.5s`） | **Held-Out Assistant Val Loss: `3.3019 → 3.1647`**<br>**Held-Out Assistant Val PPL: `27.17 → 23.68` (`-3.49`)**<br>改善大: `classification (27.8→10.4)`, `closed_qa (9.5→6.9)`, `info_extract (16.1→12.1)`, `summarization (14.5→11.6)`<br>多様性縮小: `brainstorming (35.8→37.4)`, `creative_writing (43.4→51.5)` |

![図20：125.3M Mini-Llama3 2.5B FineWeb-2 事前学習曲線 ＆ 実データ Dolly-15k-ja SFT カテゴリ別評価](figures/fig20_pretrain_125m_fw2.png)

### 2. 外部標準ベンチマーク（JGLUE `JCommonsenseQA`）＆ 公開同規模モデルとの公正 BPC/BPB 比較（[`eval_125m_benchmarks.py`](eval_125m_benchmarks.py)）
32k 語彙のトークン単位 PPL は他モデル・他トークナイザーと直接比較できないため、**標準日本語 5択ベンチマーク JGLUE `JCommonsenseQA` v1.1（検証 1,119問・ランダム `20.0%`）** および **トークナイザー非依存の BPC（1文字あたりビット数）/ BPB（1バイトあたりビット数）** を、公開同規模モデル **`rinna/japanese-gpt2-small`（約 110M・MIT）** と同一評価コードで横並び計測しました（全生データ：[external_benchmark_125m.json](runs_125m_logs/external_benchmark_125m.json)）：

| モデル | パラメータ数 | `JCommonsenseQA` 0-shot<br>Raw / Byte-Norm (Random 20%) | 現代日本語 Dolly Held-Out<br>BPC / BPB (CharPPL) | 文語日本語 青空文庫 Held-Out<br>BPC / BPB (CharPPL) |
| :--- | :---: | :---: | :---: | :---: |
| **自作 `Mini-Llama3-125M Base`** (2.5B FineWeb-2) | `125.26M` | `51.21%` / **`43.79%`** | `2.5458` / `0.9066` (`5.84`) | `3.7567` / `1.2597` (`13.52`) |
| **自作 `Mini-Llama3-125M SFT`** (+ Dolly-15k-ja) | `125.26M` | `49.42%` / `43.70%` | `2.6204` / `0.9332` (`6.15`) | `4.6422` / `1.5566` (`24.97`) |
| **公開基準 `rinna/japanese-gpt2-small`** (MIT) | `110.42M` | **`55.94%`** / `42.36%` | **`2.5074`** / **`0.8929`** (`5.69`) | **`3.6734`** / **`1.2318`** (`12.76`) |

- **対応あり統計検定（`JCommonsenseQA` 同一 1,119問 / Exact McNemar 両側検定 ＋ 10,000回 Paired Bootstrap 95% CI）**:
  - `125M Base` vs `rinna` (Raw NLL): **`-4.74 pt`**（95% CI `[-7.24, -2.32]`, 不一致 `(70, 123)`, McNemar `p = 0.0002`）→ Raw 指標では `rinna` が統計的に有意に高い。
  - `125M Base` vs `rinna` (Byte-Norm): **`+1.43 pt`**（95% CI `[-0.80, +3.66]`, 不一致 `(88, 72)`, McNemar `p = 0.2356`）→ $\alpha=0.05$ で統計的有意差は検出されず（※ 有意差不検出は事前マージン設定なしの厳密な同等性証明ではない）。
  - `125M Base` vs `125M SFT`: Raw `-1.79 pt`（95% CI `[-4.29, +0.71]`, `p = 0.1876`）・Byte-Norm `-0.09 pt`（`p = 1.0000`）と `JCommonsenseQA` 上での低下は有意ではない一方、文語（青空文庫）BPC は `3.76 → 4.64` へ悪化しており分布シフトの検証対象となる。
  - **その他の参考指標**: 現代日本語 BPC は `125M Base 2.5458` vs `rinna 2.5074`（`+0.038 BPC` 差）。青空文庫 Held-Out は Zero-Shot で `CharPPL 13.52`（※ `aozora_corpus.txt` `chunk=2500` / 25,000字分割での参考値。旧15Mの `17.91` は青空文庫72作品・`chunk=5000` 分割での値であり同一分割ではない）。
- **学習済み FP16 重み（Hugging Face 公開済み・各 285.85 MB）**:
  - Base（2.5B FineWeb-2）: [mini_llama3_ja_125m_base_fp16.pt](https://huggingface.co/koheip/mini-gpt-ja/resolve/main/mini_llama3_ja_125m_base_fp16.pt)
  - SFT（Dolly-15k-ja）: [mini_llama3_ja_125m_sft_fp16.pt](https://huggingface.co/koheip/mini-gpt-ja/resolve/main/mini_llama3_ja_125m_sft_fp16.pt)
  - 上記2ファイルをリポジトリ直下へ配置すれば、下記コマンドで外部評価・デコード比較を第三者でもそのまま再実行できます。

![図21：外部標準ベンチマーク（JCommonsenseQA 1,119問）＆ 公開同規模モデル rinna-110M との公正 BPC 比較](figures/fig21_external_benchmarks_125m.png)

### 3. 再現可能な自由対話プローブ ＆ デコーディング比較（[`decoding_ablation_125m.json`](runs_125m_logs/decoding_ablation_125m.json)）
`pretrain_125m_ddp.py` の `MiniLlama3Scale.generate(..., repetition_penalty=...)` を用いて、再現可能な条件（`T=0.7, top_k=40, seed=42`）で `repetition_penalty=1.0` vs `1.2` を比較しました（タイムスタンプ付き Modal 実行生ログ：[modal_h100_run_log.txt](runs_125m_logs/modal_h100_run_log.txt)）：

| 自由質問プローブ（未選別5問） | SFT後 生出力 (`rep_penalty=1.0`) | SFT後 再現デコード (`rep_penalty=1.2`, `eval_125m_benchmarks.py`) |
| :--- | :--- | :--- |
| **君の正体を教えてくれる？** | `私は、私が生まれ育った場所にも行った場所にも…`（ループ） | `あなたが何をすべきなのか、理解することが難しいものです。どこに行けばいいのか…`（緩やかな反復残存） |
| **日本の首都はどこですか？簡潔に答えてください。** | `日本は、アメリカ合衆国に属します。アメリカ合衆国は…` | `首都は、アメリカ合衆国ワシントン州シアトル市の都市である。…`（米国翻訳Dolly由来の事実誤認） |
| **機械学習における過学習とは何ですか？** | `機械学習において、機械学習には、学習、学習…` | `機械学習において、ヤーはしばしば現象を使用します。…プログラマーはデータサイエンスの一形態とみなされます。` |
| **Pythonでリストの要素を逆順にする方法を教えてください。** | `例えば、Javaで関数型Javaプログラムを構築する場合…` | `Pythonでリストの要素を別の順に読む方法をご紹介します：\n1 - テキストボックス\n2 - インポート…`（箇条書き形式に反応・実装不正確） |
| **夏目漱石の代表的な小説を2つ挙げてください。** | `夏目漱石の代表的な小説を2つ挙げてください。`（オウム返し） | `夏目漱石の代表的な小説を2つ紹介します：\n- 氷と炎の歌」ロバート・ゼメキス監督作品。\n- タイタニック』ケニー・キャロライン監督作品。`（2点箇条書き形式・事実誤認） |

> 以上のとおり、125M モデルは標準ベンチマーク（`JCommonsenseQA` 51.2%）や現代日本語 BPC（`2.55`）で公開 110M 基準モデルに近い基礎言語能力を獲得した一方、自由生成における事実記憶・指示追従の精度には 125M 容量および英語圏翻訳 Dolly データ由来の明確な限界が残ります。

```bash
# 1. ローカル 12GB GPU (RTX 4070 Ti 等) での 125M スモークテスト ＆ 実データ SFT 動作確認
python pretrain_125m_ddp.py --smoke-test --out-dir runs/smoke_125m
python sft_real_chat_eval.py --ckpt runs/smoke_125m/ckpt_latest.pt --out-dir runs/smoke_125m/sft --smoke-test

# 2. Modal 単一 H100 (80GB) での FineWeb-2 (jpn_Jpan) 2.5B 事前学習 → 実データ Dolly-15k-ja SFT
modal deploy modal_train_125m.py
modal run modal_train_125m.py --stage full

# 3. 外部ベンチマーク（JCommonsenseQA + rinna-110M 公正 BPC 比較 + デコード比較）の再評価（HFから重み2本を配置後に実行）
python eval_125m_benchmarks.py && python generate_fig21_benchmarks.py

# 4. 3独立シード統計再現性テスト・図20再生成・コア不変条件ユニットテスト (CI 7/7)
python multi_seed_validation.py && python generate_fig19_multiseed.py
python generate_fig20_125m.py
pytest -v tests/
```

---

## 🖥️ 統合ローカル Web UI（リアルタイム `<思考>` ＆ 日本語チャット）

```bash
python web_ui.py
# Windows環境では start_webui.bat のダブルクリックでも起動可能
```

起動すると `http://localhost:8765` が自動で開き、2つのモードを切り替えられます：
1. **🧠 思考型RSI（3桁計算）モード**: 任意の3桁の足し算・引き算（またはランダム難問）を出題すると、モデルが **1文字ずつリアルタイムに `<思考>1位:... 10位:... 100位:...</思考>` と考えながら解く様子** と各文字の確信度、Python自動正誤判定をライブ表示します。
2. **💬 日本語チャット & 会話RSIモード**: 自作チャットモデルとの対話、最初の1文字目の予測確率トップ5可視化、ブラウザ上での学習データ編集＆再学習、ワンクリック会話RSIを実行できます。

---

## 🚀 各種実験の再現コマンド

```bash
# 依存パッケージのインストール（GPU使用時はCUDA版PyTorchを推奨）
pip install -r requirements.txt

# 基礎：最小構成ミニGPT & 対話モデル
python mini_gpt.py
python chat_gpt.py --chat

# 実験A〜C：知識蒸留 / 10世代モデル崩壊＆自己蒸留RSI / 思考型RSI(ミニSTaR)
python distill_experiment.py
python self_distill_rsi.py
python reasoning_rsi.py

# 実験D〜K：Dr.GRPO+DAPO / Byte-BPE+Llama 3 / Sparse MoE / 400万文字15M / SFT+DPO / 7B蒸留＆4-bit QLoRA / 掛け算＆Python生成 / ポストTransformer 4大対決
python grpo_reasoning.py
python llama3_bpe_experiment.py
python moe_experiment.py
python scaling_15m_experiment.py
python sft_dpo_chat_15m.py
python distill_7b_to_15m.py
python qlora_7b_personal.py
python reasoning_hard_grpo.py
python post_transformer_experiment.py
python run_diffullama_and_mqar2.py
python vlm_llava_experiment.py
python sae_steering_experiment.py
python test_time_scaling_prm.py
python test_time_scaling_atomic.py
python run_ood_prm_ablation.py
python dit_flow_experiment.py
python world_model_dreamer.py
python chat_15m.py           # 学習済み自作15M DPOモデルと対話！
python chat_qwen7b_qlora.py  # 4-bit QLoRA 自分専用7BローカルAIと対話！

# 論文用グラフの再生成
python generate_figures.py
python generate_fig11_post_transformer.py
python generate_fig12_vlm.py
python generate_fig13_sae.py
python generate_fig14_tts.py
python generate_fig15_dit.py
python generate_fig16_world_model.py
```

---

## 📁 ファイル構成

| ファイル名 | 役割・内容 |
| :--- | :--- |
| `pretrain_125m_ddp.py` / `modal_train_125m.py` / `colab_train_125m.ipynb` | **125.26M 日本語 Mini-Llama3 事前学習（PyTorch DDP対応・単一H100で2.5B FineWeb-2完走）＆ Modal/Colab ランチャー** |
| `runs_125m_logs/*` / `eval_125m_benchmarks.py` / `generate_fig20_125m.py` / `generate_fig21_benchmarks.py` | **125.26M 実測全ログ・外部ベンチマーク＆図20・図21**: `metrics_125m_fw2.jsonl`（2.5B・Val PPL `33.45`）・`sft_eval_report_125m.json`・`external_benchmark_125m.json`（JCommonsenseQA `51.2%`・対 `rinna-110M` 公正 BPC）・`decoding_ablation_125m.json`・`modal_h100_run_log.txt`・32kトークナイザー |
| `sft_real_chat_eval.py` | **実データ日本語チャットSFT ＆ 外部ベンチマーク評価**: 公開 `kunishou/databricks-dolly-15k-ja`（15,015件）応答マスク学習・Held-Out PPL・自由対話プローブ |
| `multi_seed_validation.py` / `multi_seed_results.json` / `generate_fig19_multiseed.py` / `figures/fig19_multi_seed_stats.png` | **3独立シード統計再現性スイート（図19）**: 実験A（知識蒸留）＆ 実験R（音声RVQ）の mean ± std 検証 |
| `tests/test_core_invariants.py` / `.github/workflows/ci.yml` / `LICENSE` | **CI 自動テスト（`pytest` 6/6通過）＆ MIT ライセンス**: BPE/KV-Cache/Mamba-2/Agent/DiT/Audio/125M勾配チェックポイント＆SFTマスク検証 |
| `mini_audio_rvq.py` / `generate_fig18_audio.py` / `mini_audio_results.json` / `figures/fig18_mini_audio_rvq.png` | **実験R**: Mini-Audio（デノイジングRVQ・耐雑音ASR・閉ループ制御可能TTS・8kHz WAV生成） |
| `agentic_tool_rl.py` / `generate_fig17_agent.py` / `agentic_tool_results.json` / `figures/fig17_agentic_tool_rl.png` | **実験Q**: Mini-Agent（AST安全サンドボックス・`<OBS>`マスク・障害リトライ・コスト認識Dr.GRPO） |
| `PAPER.md` / `PAPER_EN.md` | **統合研究論文（全18実験・完全版）**: 実験A〜Rの数理定式化・定量表・図1〜図18・総合考察（日本語／英語） |
| `world_model_dreamer.py` / `generate_fig16_world_model.py` / `world_model_results.json` | **実験P**: ミニ・ワールドモデル（Visual AE＋行動条件付き Dynamics Transformer・25歩閉ループ夢想・反事実分岐・夢想内MPC 100%） |
| `mini_world_model_2m.pt` / `figures/fig16_world_model.png` | **実験P 学習済みワールドモデル（FP16・約4.2MB・HF公開）＆ 図16** |
| `dit_flow_experiment.py` / `generate_fig15_dit.py` / `dit_flow_results.json` | **実験O**: フルスクラッチ Mini-DiT（4.99M・Rectified Flow vs DDPM・CFG用量反応・Mini-LLaVA閉ループ読解・Zero-Shot生成） |
| `mini_dit_flow_5m.pt` / `figures/fig15_mini_dit_flow.png` | **実験O 学習済み Mini-DiT 重み（FP16・約10MB・HF公開）＆ 図15** |
| `test_time_scaling_prm.py` / `test_time_scaling_atomic.py` / `run_ood_prm_ablation.py` | **実験N**: ISO-Param ORM vs PRM・Step-Level PRM Beam Search・高温 OOD 検証器過最適化アブレーション |
| `test_time_scaling_results.json` / `generate_fig14_tts.py` / `figures/fig14_test_time_scaling.png` | **実験N 結果＆図14**: 2レジーム検証器AUROC・スケーリング曲線・OOD防衛・難問救出トレース |
| `prm_verifier_3digit.pt` / `prm_verifier_3digit_ood.pt` / `prm_verifier_mult.pt` | **実験N 学習済み PRM 検証器重み（FP16・各約1.2MB・HF公開）**: 3ステップ途中検証器モデル群 |
| `sae_steering_experiment.py` / `generate_fig13_sae.py` / `sae_steering_results.json` | **実験M**: Layer 4 Top-K+AuxK SAE（384→3,072特徴）・単一意味性解析・双方向因果ステアリング |
| `sae_llama3_15m_layer4.pt` | **実験M 学習済み Top-K SAE 重み（FP16・約4.7MB・HF公開）**: Mini-Llama3-JA-15M Layer 4 辞書 |
| `figures/fig13_sae_steering.png` | 図13：実験M SAEアーキテクチャ比較・重ね合わせ分離・双方向因果ステアリング＆生成デモ |
| `vlm_llava_experiment.py` / `generate_fig12_vlm.py` / `vlm_llava_results.json` | **実験L**: フルスクラッチ Mini-LLaVA (5.15M) 3段階学習・5タスク評価・Zero-Shot検証・視線解析 |
| `mini_llava_ja_5m.pt` | **実験L 学習済みミニVLM（FP16・約10MB・HF公開）**: Mini-ViT + MLP Projector + Mini-Llama3 |
| `figures/fig12_mini_llava_vlm.png` | 図12：実験L 自作ミニVLM（認識100%・日本語説明98.8%・未知画像ギャラリー・クロスモーダル視線マップ） |
| `post_transformer_experiment.py` / `run_diffullama_and_mqar2.py` / `post_transformer_results.json` | **実験K**: Llama 3 vs Mamba-2 (SSD) vs Hybrid (Mini-Jamba) vs 離散拡散LLM (DiffuLLaMA) 直接対決・長文スケーリング・MQAR連想記憶の全コード＆結果 |
| `mini_llama3_ja_4m.pt` / `mini_mamba_ja_4m.pt` / `mini_jamba_hybrid_4m.pt` / `mini_diffusion_ja_4m.pt` | **実験K 学習済み4Mモデル群（FP16・HF公開）**: Llama 3 / Mamba-2 / Hybrid / DiffuLLaMA 重み |
| `figures/fig11_post_transformer.png` | 図11：実験K ポストTransformer 4大アーキテクチャ対決（BPC・O(1)メモリ・拡散並列生成・MQAR） |
| `reasoning_hard_grpo.py` / `reasoning_hard_results.json` / `reasoning_hard_grpo.pt` | **実験J**: 2桁×2桁掛け算＆実行検証Pythonコード生成（STaR → Dr.GRPO+DAPO）スクリプト・結果・重み |
| `figures/fig10_hard_reasoning_code_grpo.png` | 図10：実験J 高難度マルチタスク推論＆Pythonコード生成結果 |
| `distill_7b_to_15m.py` / `distill_7b_to_15m_results.json` / `qwen7b_teacher_dialogues.json` | **実験I（前半）**: Qwen2.5-7B-4bit → 15M ブラックボックス対話蒸留スクリプト・教師データ・結果 |
| `qlora_7b_personal.py` / `qlora_7b_results.json` / `chat_qwen7b_qlora.py` | **実験I（後半）**: Qwen2.5-7B 4-bit QLoRA (0.53%学習) スクリプト・結果・専属7B対話CLI |
| `mini_llama3_ja_15m_distilled_7b.pt` | **実験I 学習済みモデル（FP16・32.3MB・HF公開）**: 7B教師蒸留＋RPO仕上げ15M生徒モデル |
| `figures/fig9_qwen7b_distill_qlora.png` | 図9：実験I 7B→15Mブラックボックス蒸留＆Qwen2.5-7B 4-bit QLoRA実証 |
| `sft_dpo_chat_15m.py` / `chat_sft_dpo_dataset.py` / `sft_dpo_results.json` | **実験H**: 15.3M 応答マスク SFT ＋ Pure DPO vs RPO (DPO+NLL) 実装・データセット・全ログ |
| `chat_15m.py` / `mini_llama3_ja_15m_dpo.pt` | **実験H 対話CLI ＆ 学習済み15M DPOモデル（FP16・32.3MB・HF公開）** |
| `figures/fig8_sft_dpo_alignment.png` | 図8：実験H Pure DPO ドリフト vs RPO 安定化＆4段階比較 |
| `scaling_15m_experiment.py` / `scaling_15m_results.json` | **実験G**: 400万文字スケーリング則＆Sparse MoE逆転＆15.3M本気版スクリプト＆全ログ |
| `bpe_4096_tokenizer.json` / `aozora_large_meta.json` | **実験G**: 自作4,096語彙 Byte-BPE トークナイザー ＆ 青空文庫72作品メタデータ |
| `mini_llama3_ja_15m.pt` / `mini_llama3_moe_11m.pt` | **実験G 学習済みモデル（FP16・Hugging Face Hub公開）**: フラッグシップ15.34M（32.3MB）＆ 11.15M Sparse MoE（23.3MB） |
| `figures/fig7_scaling_15m.png` | 図7：実験G スケーリング学習曲線＆Sparse MoE逆転実証 |
| `moe_experiment.py` / `moe_results.json` / `llama3_moe_model.pt` | **実験F**: Sparse MoE (8 Experts Top-2 + Load-Balancing) 実装＆モデル（2.84M総/1.07M稼働） |
| `figures/fig6_moe_specialization.png` | 図6：実験F Sparse MoE 負荷分散＆日本語専門分業ヒートマップ |
| `llama3_bpe_experiment.py` / `bpe_tokenizer.json` / `llama3_bpe_model.pt` | **実験E**: 自作 Byte-BPE + Llama 3 (RMSNorm/RoPE/SwiGLU/GQA/KV-Cache) 実装＆モデル |
| `figures/fig5_llama3_bpe.png` | 図5：実験E Llama 3 + Byte-BPE vs 旧GPT-2 BPC＆KV-Cache比較 |
| `grpo_reasoning.py` / `grpo_results.json` / `grpo_star_model.pt` | **実験D**: DeepSeek-R1準拠 Dr.GRPO + DAPO 強化学習スクリプト・ログ・最良モデル（91.6% / 難問92.4%） |
| `figures/fig4_grpo_vs_star.png` | 図4：実験D Dr.GRPO + DAPO vs STaR 比較結果 |
| `reasoning_rsi.py` / `reasoning_rsi_results.json` / `reasoning_rsi_model.pt` | **実験C**: 思考型RSI（ミニSTaR）スクリプト・ログ・Gen 6モデル（809K） |
| `figures/fig3_reasoning_rsi.png` | 図3：実験C 思考型RSI＆創発的セルフ・カリキュラム |
| `self_distill_rsi.py` / `self_distill_rsi_results.json` | **実験B**: 10世代モデル崩壊＆自己蒸留RSIスクリプト＆ログ |
| `figures/fig2_model_collapse_rsi.png` | 図2：実験B 10世代モデル崩壊＆自己蒸留RSI比較 |
| `distill_experiment.py` / `distill_results.json` | **実験A**: ホワイトボックス知識蒸留スクリプト＆全定量ログ |
| `figures/fig1_distillation.png` | 図1：実験A 知識蒸留アブレーション結果 |
| `student_distilled.pt` / `student_baseline.pt` | **実験A**: 蒸留済み＆通常学習 266K生徒モデル（各1.03MB） |
| `web_ui.py` / `start_webui.bat` | リアルタイム `<思考>` モード＋日本語チャット統合ローカルWeb UI |
| `mini_gpt.py` / `chat_gpt.py` / `rsi_gpt.py` | 基礎ミニGPT・会話モデル・会話RSIスクリプト |
| `aozora_corpus.txt` / `chat_data.txt` / `sample_data.txt` | 学習用日本語コーパス（青空文庫・会話データ） |
| `generate_figures.py` | JSON実験ログから論文用PNGグラフを生成するスクリプト |

---

## 🔗 リンク

- 🎮 デモ Space: https://huggingface.co/spaces/koheip/mini-gpt-ja-demo
- 🤗 Hugging Face Model: https://huggingface.co/koheip/mini-gpt-ja
- 💻 GitHub: https://github.com/koheip/mini-llm
- 👤 作者: [koheip](https://huggingface.co/koheip) / [ポートフォリオ](https://huggingface.co/spaces/koheip/kohei-portfolio)

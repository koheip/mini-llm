# X (Twitter) / LinkedIn 告知ポスト案（全14実験 A〜N ＋ 9タブ Pure-JS ブラウザ推論デモ 完全制覇版）

以下のテンプレートからプラットフォーム・雰囲気に合うものをそのままコピペして使えます。
**おすすめ添付画像4枚（最強セレクション）**：
1. `figures/fig13_sae_steering.png`（実験M：Anthropic式 SAE＆脳内特徴ステアリング「Golden Gate Mini-Llama3」AIオタク化 0%→91.7%・誠実拒否 ON/OFF 87.5%→0%）
2. `figures/fig14_test_time_scaling.png`（実験N：推論時スケーリング則 PRM vs ORM・最難関誤差-32.9%・高温OOD検証器過最適化と防御）
3. `figures/fig12_mini_llava_vlm.png`（実験L：自作ミニVLM「Mini-LLaVA」認識100%・日本語説明98.8%・クロスモーダル視線マップ）
4. `figures/fig11_post_transformer.png`（実験K：ポストTransformer 4大対決：Hybrid 1位・Mamba-2 $O(1)$ 16.4倍省メモリ・DiffuLLaMA双方向穴埋め）

---

## X 用 パターン0：通常アカウント向け（140字以内メイン＋リプライツリー）

**【1投稿目（メイン・画像4枚添付）】**
```text
RTX 4070 Ti 1枚だけで、現代LLM・ポストTransformer・視覚VLM・SAE脳内ステアリング・PRM推論時スケーリングの全14実験をゼロから完遂しました⛩️

脳内つまみ操縦やVLM視線マップ、PRM並列思考まで全部ブラウザだけで動きます👇
https://huggingface.co/spaces/koheip/mini-gpt-ja-demo
```

**【2投稿目（1投稿目へのリプライ）】**
```text
全14実験（A〜N）ハイライト前半（A〜L）：
・蒸留＆崩壊防止：1/20圧縮でPPL差67%回復 / 報酬ハッキング崩壊を99.1%抑制
・推論RL (Dr.GRPO)：3桁加減算91.6% / 2桁×2桁掛け算60.3% / 実行検証Python 96.6%
・ポストTransformer＆VLM：Hybrid 1位＆メモリ-70.6% / DiffuLLaMA穴埋め / 自作Mini-LLaVA 認識100%＆視線移動
```

**【3投稿目（2投稿目へのリプライ）】**
```text
最新2実験（解釈性＆推論時スケーリング）：
・実験M（SAE＆脳内操縦）：Top-K+AuxKで生存率100%・CE復元96.8%！単一特徴で「こんにちは」をTransformer解説へ豹変(0→91.7%)＆誠実拒否を双方向ON/OFF(87.5→0%)
・実験N（PRM）：Step1検知98.1%・最難関誤差-32.9%＆高温OOD検証器崩壊(89→15%)を重み付き多数決で完全防御！

💻 GitHub: https://github.com/koheip/mini-llm
🤗 モデル＆日英論文: https://huggingface.co/koheip/mini-gpt-ja
```

---

## LinkedIn 用（日本語プロフェッショナル版・画像4枚添付おすすめ）

```text
自宅PCの単一コンシューマGPU（NVIDIA RTX 4070 Ti / 12GB）のみで、PyTorchフルスクラッチの日本語LLM研究からポストTransformer（Mamba-2 / 拡散LLM）、マルチモーダル視覚VLM（Mini-LLaVA）、Anthropic式メカニスティック解釈性（SAE＆脳内特徴ステアリング）、そしてOpenAI o1型の推論時スケーリング則（Process Reward Model ＆ Step-Level Beam Search）までを網羅する個人研究プロジェクト「Mini-GPT Research Lab」を進め、全14個の実証実験（実験A〜N）を完遂しました。

巨大モデルをAPIで利用するだけではブラックボックスになりがちな内部挙動と失敗現象を、コード・数式・データ分割を完全に制御できる透明な実験室で再現・解明したことが最大の狙いです。

【主な実証成果（全14実験 A〜N）】
1. ホワイトボックス知識蒸留 ＆ 10世代モデル崩壊・報酬ハッキング防止（実験A・B）
   5.4M教師→1/20サイズ(266K)生徒でForward-KL(T=1.0)がPPL差の67.1%を回復（学習効率2倍）。10世代再帰学習ではKLなしBest-of-3 RSIが「自己評価99.69点（最高値）なのに未知PPL 19.25→697.62」へ崩壊する報酬ハッキング（Goodhartの法則）を再現し、Forward-KL自己蒸留で崩壊を99.1%抑制（PPL 25.45）しました。

2. 検証可能報酬による思考型RL：STaR → Dr.GRPO + DAPO（実験C・D・J）
   3桁加減算でSTaR 86.0% → Dr.GRPO+DAPO 91.6%（難問92.4%）、単一1.59Mモデルで2桁×2桁掛け算（未知400問）0.5% → 60.25%、AST安全サンドボックス実行検証Python関数生成（未知88問）96.59%を達成。

3. 現代アーキテクチャ刷新・Sparse MoE専門分業・400万文字スケーリング逆転・7B実用化（実験E〜I）
   自作Byte-BPE＋Llama 3で1/5サイズが旧GPT-2を完封。Sparse MoE 8 Expertsで教師なし日本語専門分業と大データ逆転勝利（PPL 20.91→19.09）を実証し、15.3MモデルのRPO停止崩壊防御、Qwen2.5-7B-4bitの500倍蒸留（OOD-PPL -85.5%）＆ 0.53%パラメータ4-bit QLoRA（ValPPL 36.77→1.02）まで完遂。

4. ポストTransformer 4大対決 ＆ 自作ミニVLM「Mini-LLaVA 5.15M」（実験K・L）
   Hybrid Mini-Jamba（3.97M）がLlama 3（-14.5% PPL）とMamba-2（定数O(1) 16.4倍省メモリ）を抑え総合1位、DiffuLLaMAで双方向穴埋めを実証。自作Mini-LLaVAは未知画像の色・形認識100.0%・日本語完全説明98.8%を達成し、質問に応じて動くクロスモーダル視線ヒートマップも可視化しました。

5. メカニスティック解釈性「Top-K SAE ＆ 脳内特徴ステアリング — Golden Gate Mini-Llama3」（実験M）
   自作15.3MモデルのLayer 4（384次元→3,072特徴）にTop-K+AuxK SAEを適用し、特徴生存率100.0%・実モデル組込CE復元率96.8%を達成。生ニューロンRaw #328の多義性（AI技術＋カタカナ）をSAEが#1741と#861へ完全分離する「重ね合わせ分離」を実証し、単一特徴ベクトルの加算・減算だけで日常挨拶のAI技術解説化（0%→91.7%）と、誠実拒否の双方向ON/OFF制御（87.5%→0.0%）を実演しました。

6. 推論時スケーリング則「Process Reward Model (PRM) ＆ 検証器過最適化の解明」（実験N）
   ISO-Param（~600K）検証器対決でPRMがORMを全条件+3.7〜+9.1pt AUROC上回り、Step 1繰上ミスを95.8%〜98.1%で早期検知。最難関2回繰上問題ではStep-Level PRM Beam Search（N=32）が誤答率を-32.9%削減（92.4%→94.9%）しました。さらにPost-RLエントロピー収縮（T=0.85で平均1.25答）と、高温探索下での素のPRM-BoN崩壊（89%→15%：OOD報酬ハッキング）を再現し、Multi-Temp OOD-Robust PRM（+23.2pt改善）とSnell方式PRM重み付き多数決（92.4%堅持）による完全防御を実証しました。

全モデルはFloat16/INT8バイナリへ書き出し、サーバー不要のPure JavaScriptで動く9タブ静的ブラウザデモとして公開しています。「Layer 4 SAE脳内つまみステアリング」「ライブPRM推論時スケーリング」「Mini-LLaVA視覚QA＆視線マップ」「DiffuLLaMA穴埋め」「15M Llama 3チャット」「Sparse MoE専門分業」を登録不要で今すぐ体験できます。

🎮 ライブデモ（9タブ・登録不要・ブラウザ完結）
https://huggingface.co/spaces/koheip/mini-gpt-ja-demo

🤗 モデル重み・日英統合論文（Hugging Face）
https://huggingface.co/koheip/mini-gpt-ja

💻 ソースコード・再現スクリプト（GitHub）
https://github.com/koheip/mini-llm

#LLM #MechanisticInterpretability #SAE #PRM #TestTimeCompute #VLM #Mamba #DiffusionLLM #AI #PyTorch #MachineLearning #DeepLearning #生成AI #個人開発
```

---

## X Premium 用 パターン1：ストーリー＆驚き重視（日本語・長文1ポスト）

```text
自宅PCの RTX 4070 Ti 1枚だけで、現代LLM・ポストTransformer・視覚VLM・SAE脳内ステアリング・PRM推論時スケーリングまで全部ゼロから検証する14大実験（A〜N）と、サーバー不要の9タブ Pure-JS ブラウザ推論デモを完遂しました⛩️

【基礎〜現代LLM＆7B（A〜J）】
・1/20蒸留でPPL差67%回復 / 報酬ハッキング崩壊を99.1%抑制
・STaR→Dr.GRPO：3桁加減算91.6% / 2桁×2桁掛け算60.3% / 実行検証Python 96.6%
・Sparse MoE専門分業＆400万字逆転 / RPO停止崩壊防御 / 7B QLoRA(0.53%学習)でValPPL 36.77→1.02

【ポストTransformer＆視覚VLM（K・L）】
・Hybrid Mini-Jamba(3.97M)がLlama 3を-14.5% PPL撃破＆メモリ-70.6% / DiffuLLaMA双方向穴埋め
・自作Mini-LLaVA(5.15M)で色・形認識100.0%・日本語完全説明98.8%＆視線ヒートマップ可視化

【解釈性SAE＆推論時スケーリング（M・N）】
・実験M（Golden Gate Mini-Llama3）：Top-K+AuxK SAEで生存率100%・CE復元96.8%！単一特徴1本で挨拶をTransformer解説へ豹変(0→91.7%)＆誠実拒否を双方向ON/OFF(87.5→0%)
・実験N（PRM）：Step 1検知98.1%・最難関誤差-32.9%削減！さらにPost-RLエントロピー収縮＆高温OOD検証器崩壊(89→15%)を重み付き多数決(92.4%)で完全防御！

いまブラウザだけで「脳内つまみステアリング」「ライブPRM並列思考」「Mini-LLaVA視線マップ」「拡散LLM穴埋め」が全部動きます👇
🎮 ライブデモ: https://huggingface.co/spaces/koheip/mini-gpt-ja-demo
🤗 全モデル重み＆日英論文: https://huggingface.co/koheip/mini-gpt-ja
💻 GitHub: https://github.com/koheip/mini-llm
```

---

## パターン2：英語・グローバル発信向け（Hugging Face / 海外AIコミュニティ向け）

```text
Built a complete 14-experiment (A–N) from-scratch Japanese AI research lab on a single RTX 4070 Ti (12GB)—spanning Transformers, Post-Transformers (Mamba-2 / Hybrid / Diffusion LLM), a Multimodal VLM (Mini-LLaVA), Anthropic-style Mechanistic Interpretability (Top-K SAE & Golden Gate Steering), and Test-Time Compute Scaling (PRM & Step-Level Beam Search)—plus a 9-tab zero-server Pure-JS INT8 browser demo! ⛩️

1️⃣ Distillation, Collapse & Reasoning RL (A–D, J): 1/20th student recovers 67.1% PPL gap; Forward-KL self-distillation suppresses 10-gen Reward Hacking collapse by 99.1%; STaR → Dr.GRPO + DAPO hits 91.6% (3-digit), 60.3% (2×2 mult), and 96.6% (sandbox-executed Python).
2️⃣ Modern LLM, Sparse MoE & Practical 7B (E–I): From-scratch Byte-BPE + Llama 3 + Sparse MoE (unsupervised Japanese specialization & 4M-char scaling reversal), RPO curing Pure DPO stop drift, 500× Qwen2.5-7B→15M distillation (-85.5% OOD-PPL), and 0.53% 4-bit QLoRA (ValPPL 36.77→1.02).
3️⃣ Post-Transformers & Mini-LLaVA 5.15M VLM (K–L): Hybrid Mini-Jamba (3.97M) wins #1 (-14.5% PPL vs Llama 3, -70.6% cache); Mamba-2 holds flat O(1) 250KB state (16.4× smaller); DiffuLLaMA enables bidirectional infilling; from-scratch Mini-LLaVA hits 100.0% recognition, 98.8% exact Japanese captioning, and live query-conditioned cross-modal gaze maps.
4️⃣ Mechanistic Interpretability — "Golden Gate Mini-Llama3" (M): Layer-4 Top-K+AuxK SAE (384→3,072 latents) achieves 100.0% alive features & 96.8% live CE loss recovered, disentangles polysemantic Raw Neuron #328 into AI-Tech (#1741) & Katakana (#861), steers everyday greetings into Transformer lectures (0%→91.7%), and toggles offline refusal bi-directionally (87.5%→0.0%)!
5️⃣ Test-Time Compute Scaling — PRM & Verifier Over-Optimization (N): ISO-Param ~600K PRM beats ORM by +3.7 to +9.1pt AUROC (95.8%–98.1% Step-1 error detection) and cuts hard 2-carry errors by -32.9% via Step-Level Beam Search (92.4%→94.9%), while exposing Post-RL entropy collapse & high-T OOD Best-of-N hacking (89%→15%), cured by Multi-Temp OOD-Robust PRM (+23.2pt) & Snell-style PRM-Weighted Majority (92.4%)!

Try ALL 9 live tabs right in your browser (Pure JS INT8, zero server, MIT license) 👇
🎮 Live Demo: https://huggingface.co/spaces/koheip/mini-gpt-ja-demo
🤗 Weights & Papers (EN/JA): https://huggingface.co/koheip/mini-gpt-ja
💻 Code: https://github.com/koheip/mini-llm
```

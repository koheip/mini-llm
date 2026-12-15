# X (Twitter) / LinkedIn 告知ポスト案【Mini-GPT Research Lab v2.0 大型アップデート版】
― 新4大フロンティア（実験M〜P：SAE脳内操縦・PRM・DiT画像生成・ワールドモデル）＆ ブラウザ新デモ3連発 ―

前回の公開（言語モデル・MoE・Mamba-2・Mini-LLaVA VLM：実験A〜L）からの**大型アップデート「v2.0」**として、新しく実装・実証した4大フロンティアとブラウザ新機能を前面に押し出した告知テンプレートです。そのままコピペ（または grockbot へ投入）して使えます。

### 🎬 v2.0 最強おすすめ添付メディア
- **【イチ押し動画GIF 2本（新機能そのものをひと目で証明！）】**
  1. `figures/demo_mini_genie_counterfactual.gif`（558KB：v2.0 目玉① — ゲームエンジン0行！2.11M ワールドモデル「Mini-Genie」が同一フレームから LEFT / STAY / RIGHT で物理通り3分岐するライブ夢想GIF）
  2. `figures/demo_mini_dit_closed_loop.gif`（361KB：v2.0 目玉② — Mini-DiT 4.99M が純ノイズから4歩で画像生成→自作VLM Mini-LLaVA が日本語で閉ループ採点するGIF）
- **【新実験グラフ4枚（実験M〜P）】**
  1. `figures/fig16_world_model.png`（NEW 実験P：ワールドモデル「Mini-Genie」＆ 夢想内MPC 100%キャッチ）
  2. `figures/fig15_mini_dit_flow.png`（NEW 実験O：Mini-DiT Rectified Flow vs DDPM 3.9倍差＆閉ループVLM）
  3. `figures/fig13_sae_steering.png`（NEW 実験M：Anthropic式 SAE 脳内ステアリング「Golden Gate Mini-Llama3」）
  4. `figures/fig14_test_time_scaling.png`（NEW 実験N：PRM 推論時スケーリング ＆ 高温OOD検証器崩壊の防御）

---

## X 用 パターン0：通常アカウント向け（140字以内メイン＋リプライツリー・v2.0版）

**【1投稿目（メイン・GIF `demo_mini_genie_counterfactual.gif` 添付が最強！）】**
```text
【Mini-GPT Research Lab v2.0 公開🚀】
RTX 4070 Ti 1枚フルスクラッチ研究を大型アプデ！新たに4大フロンティアを追加しました：
🌍 ゲームエンジン0行のワールドモデル
🎨 4歩DiT画像生成→自作VLM採点
🎛️ SAE脳内ステアリング
🔍 PRM推論時スケーリング

ブラウザだけで今すぐ遊べます👇
https://huggingface.co/spaces/koheip/mini-gpt-ja-demo
```

**【2投稿目（1投稿目へのリプライ・GIF `demo_mini_dit_closed_loop.gif` 添付！）】**
```text
v2.0 の新実験ハイライト①（生成＆世界モデル）：
🌍 実験P「Mini-Genie」(2.11M)：実画像ゼロ25歩夢想（パドル誤差0.21px）＆「夢の中だけの10歩先読みMPC」で現実ゲーム100%(68/68)完全キャッチ！
🎨 実験O「Mini-DiT」(4.99M)：Rectified FlowがDDPMを4歩で3.9倍上回る！ブラウザで生成→自作Mini-LLaVAがそのまま日本語採点します！
```

**【3投稿目（2投稿目へのリプライ・`fig13_sae_steering.png` + `fig14_test_time_scaling.png` 添付！）】**
```text
v2.0 の新実験ハイライト②（解釈性＆推論）：
🎛️ 実験M「Golden Gate Mini-Llama3」：Layer 4 SAE（CE復元96.8%）の単一特徴スライダーで「こんにちは」をTransformer解説へ豹変(0→91.7%)＆拒否を双方向ON/OFF！
🔍 実験N「PRM」：Step 1誤り検知98.1%・難問誤差-32.9%＆高温OOD報酬ハッキング崩壊を重み付き多数決で抑制・防御！

💻 GitHub: https://github.com/koheip/mini-llm
🤗 モデル＆日英論文: https://huggingface.co/koheip/mini-gpt-ja
```

---

## LinkedIn 用（日本語プロフェッショナル・v2.0 大型アップデート告知版）

```text
自宅PCの単一コンシューマGPU（NVIDIA RTX 4070 Ti / 12GB）だけで進めているフルスクラッチAI研究「Mini-GPT Research Lab」を、大型アップデート【v2.0（全16実験 A〜P・全11タブ Pure-JS ブラウザデモ完全版）】として公開しました！

前回の v1.0（日本語LLM・Sparse MoE・15M SFT/RPO・7B QLoRA・Mamba-2/拡散LLM・自作VLM「Mini-LLaVA」）から、今回の v2.0 では現代AI研究の最前線を担う「4つの新フロンティア（実験M〜P）」と「3つのブラウザ実機デモ」をすべてゼロから実装・検証しています。

【v2.0 で新たに追加した4大フロンティア（実験M〜P）】

1. 🎛️ メカニスティック解釈性「SAE ＆ 脳内特徴ステアリング」（実験M）
   Anthropic「Golden Gate Claude」の手法を自作15M Llama 3 の中間層（Layer 4）で再現。Top-K + AuxK SAE（3,072特徴）で特徴生存率100%・CE損失復元率96.8%を達成し、多義的な生ニューロン#328の重ね合わせ分離に成功。単一特徴ベクトル1本の加減算だけで「こんにちは」をTransformer技術解説へ豹変（0%→91.7%）させ、誠実拒否も双方向にON/OFF制御（87.5%→0%）できることを実証しました。

2. 🔍 推論時スケーリング則「PRM vs ORM ＆ 検証器過最適化の解明」（実験N）
   OpenAI o1型の思考過程検証器（PRM, ~600K）をORMとISO-Param比較し、全条件で+3.7〜+9.1pt優位（Step 1誤り検知98.1%）・Step-Level Beam Searchで最難関誤差を-32.9%削減（94.9%）。さらに高温OODサンプリング時にBest-of-Nが「89%→15%」へ急落する検証器過最適化を再現し、Multi-Temp学習（+23.2pt回復）とSnell式PRM重み付き多数決（92.4%堅持）による防御を証明しました。

3. 🎨 生成系マルチモーダル「Mini-DiT (4.99M) ＋ Rectified Flow Matching」（実験O）
   SD3 / Flux / Sora の中核である6層 adaLN-Zero DiT＋Cross-Attention＋3×3 Conv Refinerをフルスクラッチ構築。同一DDPMに対しRectified FlowがわずかK=4歩（2.3ms）で3.9倍大きく上回ることを実証し、CFG過飽和トレードオフ（最適w=4.5）およびZero-Shot未知組合せ（紫の星・緑の十字）の「色・配置100%再現＋形状の組合わせ絡み合い」を、自作VLM「Mini-LLaVA」との完全閉ループで客観評価しました。

4. 🌍 ミニ・ワールドモデル「Mini-Dreamer / Genie (2.11M)」（実験P）
   14倍前景重み付きVisual AE（38.2 dB・ボール誤差0.03px）と4層行動条件付きCausal Dynamics Transformerを構築。ゲームエンジン無しで25フレーム完全閉ループ夢想（パドル誤差0.21px・Rollout安定化でイベント報酬検知90.0% [+11.2pt]）と、同一フレームからの反事実分岐（LEFT/STAY/RIGHT 誤差0.0〜0.4px）を達成。さらに現実シミュレータを一切見ず「夢の中の10歩先読み」だけで操作するImagination-Only MPCでキャッチ率100.0%（68/68・Oracle実シミュレータと同点！）に到達しました。

【v2.0 ブラウザ実機デモの目玉（サーバー不要・登録不要・全11タブ）】
今回の4実験もすべて INT8 バイナリへ量子化し、Pure JavaScript だけで動く Hugging Face Static Space へ統合しています：
・🌍 Tab「Mini-Genie」(INT8 1.85MB)：ゲームエンジン0行！ボタン操作＆反事実3画面同時分岐（367ms）＆ライブ夢想内MPC自動プレイ
・🎨 Tab「Mini-DiT」(INT8 5.38MB)：日本語プロンプトから4歩リアルタイム画像生成 → その場で自作VLM「Mini-LLaVA」が日本語で閉ループ採点！
・🎛️ Tab「SAE脳内ステアリング」＆ 🔍 Tab 1「ライブ N=8 PRM並列思考」も同時稼働！

🎮 ライブデモ v2.0（全11タブ・ブラウザ完結）
https://huggingface.co/spaces/koheip/mini-gpt-ja-demo

🤗 モデル重み・日英統合論文 v2.0（Hugging Face）
https://huggingface.co/koheip/mini-gpt-ja

💻 全コード・再現スクリプト・デモGIF（GitHub）
https://github.com/koheip/mini-llm

#WorldModels #DiffusionTransformer #FlowMatching #MechanisticInterpretability #SAE #PRM #TestTimeCompute #LLM #VLM #PyTorch #DeepLearning #生成AI #個人開発
```

---

## X Premium 用 パターン1：v2.0 新機能フォーカス（日本語・長文1ポスト）

```text
【Mini-GPT Research Lab v2.0 公開🚀】
RTX 4070 Ti 1枚のフルスクラッチAI研究を大型アップデート！
前回のLLM・MoE・Mamba-2・VLM（実験A〜L）に加え、現代AI最前線の「新4大フロンティア（実験M〜P）」と「ブラウザ新デモ3連発」を完全実装しました⛩️

🆕 v2.0 の4大新実験：
1️⃣ 🎛️ SAE脳内ステアリング（実験M：Golden Gate Mini-Llama3）
Layer 4 Top-K SAE（生存率100%・CE復元96.8%）。スライダー1本で「こんにちは」をTransformer解説へ豹変(0→91.7%)＆誠実拒否を双方向ON/OFF(87.5→0%)！

2️⃣ 🔍 PRM推論時スケーリング（実験N）
600K PRMがStep 1誤り検知98.1%・最難関誤差-32.9%！高温OODでBest-of-Nが89→15%へ崩壊する報酬ハッキングも再現し、重み付き多数決(92.4%)で抑制・防御！

3️⃣ 🎨 Mini-DiT＋Rectified Flow 画像生成（実験O：4.99M）
SD3/Flux方式がDDPMを4歩(2.3ms)で3.9倍上回る！Zero-Shot「紫の星・緑の十字」の色・配置100%＆組合わせ絡み合いを解明！

4️⃣ 🌍 ミニ・ワールドモデル「Mini-Genie」（実験P：2.11M）
ゲームエンジン0行で25歩完全閉ループ夢想（パドル0.21px・報酬検知90%）＆「夢の中だけの先読みMPC」で現実ゲーム100.0%(68/68・Oracle並)完全キャッチ！

🆕 Space も全11タブへ進化（Pure JS INT8・サーバー不要）：
・🌍 ゲームエンジン0行「Mini-Genie」プレイ＆反事実3画面分岐(367ms)
・🎨 4歩「Mini-DiT」画像生成 → 自作VLM「Mini-LLaVA」が即座に日本語で閉ループ採点！
・🎛️ SAE脳内つまみ操縦 ＆ 🔍 ライブPRM N=8 並列思考！

👇登録不要・ブラウザだけで今すぐ遊べます
🎮 ライブデモ v2.0: https://huggingface.co/spaces/koheip/mini-gpt-ja-demo
🤗 全モデル重み＆日英論文: https://huggingface.co/koheip/mini-gpt-ja
💻 GitHub: https://github.com/koheip/mini-llm
```

---

## パターン2：英語・グローバル発信向け（v2.0 Major Release）

```text
🚀 Mini-GPT Research Lab v2.0 is LIVE!
Major expansion to our single-GPU (RTX 4070 Ti 12GB) from-scratch AI lab—adding 4 brand-new frontier pillars (Experiments M–P) and 3 new zero-server Pure-JS INT8 browser demos (now 11 tabs total)! ⛩️

What's NEW in v2.0:
🎛️ Exp M — Mechanistic Interpretability (SAE Steering / "Golden Gate Mini-Llama3"):
Layer-4 Top-K+AuxK SAE hits 100% alive features & 96.8% CE recovered. A single feature vector turns greetings into Transformer lectures (0%→91.7%) and toggles refusal bi-directionally (87.5%→0%). Live slider demo in browser!

🔍 Exp N — Test-Time Compute Scaling (PRM vs ORM & Verifier Hacking):
ISO-Param PRM (~600K) beats ORM by +3.7–9.1pt (98.1% Step-1 detection) and cuts hard errors -32.9%. Exposes high-T OOD Best-of-N collapse (89%→15%) and cures it with Multi-Temp PRM + Weighted Majority (92.4%). Live N=8 PRM demo in browser!

🎨 Exp O — Mini-DiT (4.99M) + Rectified Flow Matching:
6-layer adaLN-Zero DiT beats ISO-Param DDPM 3.9× at K=4 (2.3ms) with 100% color/placement on Zero-Shot prompts. Now runs LIVE in 4 steps in-browser, feeding straight into our from-scratch Mini-LLaVA VLM for real-time closed-loop grading!

🌍 Exp P — Playable Neural World Model "Mini-Genie" (2.11M):
Zero game engine! 14× foreground-weighted AE (38.2 dB, 0.03px ball err) + Causal Dynamics Transformer dreams 25 closed-loop frames (0.21px paddle err, 90.0% reward-event accuracy), 0.0–0.4px counterfactual branching (LEFT/STAY/RIGHT), and 100.0% (68/68) real catches via Imagination-Only MPC! Play it live in-browser (1.85MB INT8)!

🎮 Live Demo v2.0 (11 Pure-JS Tabs): https://huggingface.co/spaces/koheip/mini-gpt-ja-demo
🤗 Weights & Papers (EN/JA): https://huggingface.co/koheip/mini-gpt-ja
💻 Code & Demo GIFs: https://github.com/koheip/mini-llm
```

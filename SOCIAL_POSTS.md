# X (Twitter) / LinkedIn 告知ポスト案（全16実験 A〜P ＋ 11タブ Pure-JS ブラウザ推論デモ グランドフィナーレ完全制覇版）

以下のテンプレートからプラットフォーム・雰囲気に合うものをそのままコピペ（または grockbot へそのまま投入）して使えます。

### 🎬 最強おすすめ添付メディア（X / LinkedIn 用）
- **【イチ押し動画GIF 2本】**（タイムラインで自動再生され、ひと目で凄さが伝わります！）
  1. `figures/demo_mini_genie_counterfactual.gif`（558KB：ゲームエンジン0行！2.11M Mini-Genie が同一初期状態から LEFT / STAY / RIGHT で物理通り3分岐するライブ夢想GIF）
  2. `figures/demo_mini_dit_closed_loop.gif`（361KB：Mini-DiT 4.99M が純ノイズから4歩で画像生成→自作VLM Mini-LLaVA が日本語で閉ループ採点するGIF）
- **【高解像度グラフ画像 4枚（Zenn / Note / LinkedIn 記事・静止画投稿向け）】**
  1. `figures/fig16_world_model.png`（実験P：ミニ・ワールドモデル「Mini-Genie」25歩純夢想＆反事実分岐＆夢想内MPC 100%）
  2. `figures/fig15_mini_dit_flow.png`（実験O：フルスクラッチ Mini-DiT Rectified Flow vs DDPM K=4 視覚対決＆Mini-LLaVA閉ループ）
  3. `figures/fig13_sae_steering.png`（実験M：Anthropic式 SAE＆脳内特徴ステアリング「Golden Gate Mini-Llama3」AIオタク化0→91.7%＆誠実拒否ON/OFF）
  4. `figures/fig14_test_time_scaling.png`（実験N：推論時スケーリング則 PRM vs ORM・最難関誤差-32.9%＆高温OOD検証器過最適化防御）

---

## X 用 パターン0：通常アカウント向け（140字以内メイン＋リプライツリー）

**【1投稿目（メイン・GIF `demo_mini_genie_counterfactual.gif` 添付が最強！）】**
```text
RTX 4070 Ti 1枚だけで、現代AIの全16実験（LLM・Mamba-2・拡散LLM・VLM・SAE脳内操縦・PRM・DiT画像生成・ワールドモデル）をフルスクラッチ完全制覇しました⛩️

ゲームエンジン0行のワールドモデルや4歩画像生成→自作VLM採点まで全11タブがブラウザだけで動きます👇
https://huggingface.co/spaces/koheip/mini-gpt-ja-demo
```

**【2投稿目（1投稿目へのリプライ・GIF `demo_mini_dit_closed_loop.gif` 添付！）】**
```text
全16実験（A〜P）のハイライト前半：
・蒸留＆崩壊防止(A-B)：1/20圧縮でPPL差67%回復 / 報酬ハッキング崩壊を99.1%抑制
・推論RL＆PRM(C,D,J,N)：Dr.GRPO 91.6% / 掛け算60.3% / Python 96.6% / PRM Step1検知98.1%＆難問誤差-32.9%
・ポストTransformer＆VLM(K-L)：Hybrid 1位＆メモリ-70.6% / DiffuLLaMA穴埋め / 自作Mini-LLaVA 認識100%＆視線マップ
```

**【3投稿目（2投稿目へのリプライ・`fig16_world_model.png` + `fig13_sae_steering.png` 添付！）】**
```text
最新フロンティア3連発（M・O・P）：
・実験M（SAE脳内操縦）：CE復元96.8%・単一特徴で「こんにちは」をTransformer解説へ豹変(0→91.7%)＆拒否双方向ON/OFF
・実験O（Mini-DiT）：Rectified FlowがDDPMをK=4で3.9倍圧倒＆ブラウザ4歩生成→自作VLM閉ループ採点！
・実験P（ワールドモデル）：実画像ゼロ25歩夢想＆夢想内MPCで100%完全キャッチ(68/68)！

💻 GitHub: https://github.com/koheip/mini-llm
🤗 モデル＆日英論文: https://huggingface.co/koheip/mini-gpt-ja
```

---

## LinkedIn 用（日本語プロフェッショナル版・GIFまたは図16/15/13/14添付おすすめ）

```text
自宅PCの単一コンシューマGPU（NVIDIA RTX 4070 Ti / 12GB）のみで、PyTorchフルスクラッチの日本語LLM研究からポストTransformer（Mamba-2 / 拡散LLM）、視覚VLM（Mini-LLaVA）、Anthropic式メカニスティック解釈性（SAE＆脳内ステアリング）、OpenAI o1型推論時スケーリング（PRM）、SD3/Flux型DiT画像生成、そしてDeepMind Dreamer/Genie型ミニ・ワールドモデルまで、現代AIの全領域を網羅する「Mini-GPT Research Lab」全16実験（実験A〜P）を完全制覇しました。

巨大モデルをAPIで利用するだけではブラックボックスになりがちな内部挙動と失敗現象を、コード・数式・データ分割を完全に制御できる透明な実験室で再現・解明したことが最大の狙いです。

【全16実験（A〜P）の総括成果】
1. 知識蒸留・モデル崩壊防止・思考型RL（実験A〜D・J）
   1/20サイズ蒸留でPPL差67.1%回復。10世代再帰学習で「自己評価99.69点なのにPPL 698へ崩壊」する報酬ハッキングを再現しForward-KL自己蒸留で99.1%抑制。STaR→Dr.GRPO+DAPOで3桁加減算91.6%（難92.4%）・2桁×2桁掛け算60.25%・AST実行検証Python 96.59%を達成。

2. 現代LLM・Sparse MoE・15M対話AI化・Qwen2.5-7B実用化（実験E〜I）
   自作Byte-BPE＋Llama 3で1/5サイズが旧GPT-2を完封。Sparse MoE 8 Expertsで教師なし日本語専門分業と400万字スケーリング逆転（PPL 20.91→19.09）を実証し、Pure DPOの停止崩壊をRPOで防御。Qwen2.5-7B-4bitの500倍蒸留（OOD-PPL -85.5%）と0.53%パラメータ4-bit QLoRA（ValPPL 36.77→1.02）まで完遂。

3. ポストTransformer 4大対決 ＆ 自作ミニVLM「Mini-LLaVA 5.15M」（実験K・L）
   Hybrid Mini-Jamba（3.97M）がLlama 3（-14.5% PPL）とMamba-2（定数O(1) 16.4倍省メモリ）を抑え総合1位、DiffuLLaMAで双方向穴埋めを実証。自作Mini-LLaVAは未知画像の色・形認識100.0%・日本語完全説明98.8%・質問に応じたクロスモーダル視線移動を可視化。

4. メカニスティック解釈性 SAE ＆ 推論時スケーリング PRM（実験M・N）
   Layer 4 Top-K+AuxK SAEで生存率100%・CE復元96.8%・生ニューロン#328の重ね合わせ分離を実証し、単一特徴ベクトル1本でAI技術解説化（0%→91.7%）と誠実拒否の双方向ON/OFF制御（87.5%→0%）を実演。ISO-Param PRM（~600K）はORMを全条件+3.7〜+9.1pt上回り（Step 1検知98.1%）、Step-Level Beam Searchで難問誤差を-32.9%削減しつつ、高温OOD報酬ハッキング崩壊（89%→15%）に対するMulti-Temp学習とPRM重み付き多数決（92.4%堅持）の防衛を証明。

5. 生成系マルチモーダル「Mini-DiT」＆ ミニ・ワールドモデル「Mini-Dreamer / Genie」（実験O・P）
   4.99MのadaLN-Zero DiT＋Cross-AttentionでRectified Flow Matchingが同一DDPMをK=4で3.9倍圧倒し、実験LのMini-LLaVAとの閉ループ再読解およびCFG過飽和トレードオフを実証。さらに2.11Mの行動条件付きワールドモデルでは、14倍前景重み付きVisual AE（38.2 dB・ボール誤差0.03px）とCausal Dynamics Transformerにより、ゲームエンジン無しで25フレーム完全閉ループ夢想（パドル誤差0.21px・Rollout安定化でイベント報酬検知90.0%）、誤差0.0〜0.4pxの反事実分岐（LEFT/STAY/RIGHT）、そして現実環境を見ず「夢の中の10歩先読み」だけで戦うImagination-Only MPCでキャッチ率100.0%（68/68・Oracle実シミュレータと同点！）を達成しました。

学習済みモデルはすべてFloat16/INT8バイナリへ書き出し、サーバー不要のPure JavaScriptで動く「全11タブ完全版」静的ブラウザデモとして公開しています。「ゲームエンジン0行のプレイアブル Mini-Genie」「Mini-DiT 4歩画像生成→自作VLM閉ループ採点」「Layer 4 SAE脳内ステアリング」「ライブPRM並列思考」「Mini-LLaVA視覚QA＆視線」「DiffuLLaMA双方向穴埋め」「15M Llama 3チャット」「Sparse MoE専門分業」まで登録不要で今すぐ体験できます。

🎮 ライブデモ（全11タブ・登録不要・ブラウザ完結）
https://huggingface.co/spaces/koheip/mini-gpt-ja-demo

🤗 モデル重み・日英統合論文（Hugging Face）
https://huggingface.co/koheip/mini-gpt-ja

💻 ソースコード・再現スクリプト（GitHub）
https://github.com/koheip/mini-llm

#WorldModels #DiffusionTransformer #FlowMatching #MechanisticInterpretability #SAE #PRM #LLM #VLM #Mamba #PyTorch #DeepLearning #生成AI #個人開発
```

---

## X Premium 用 パターン1：ストーリー＆驚き重視（日本語・長文1ポスト）

```text
自宅PCの RTX 4070 Ti 1枚だけで、現代AIの全16実験（A〜P）とサーバー不要の「全11タブ」Pure-JS ブラウザ推論デモを完全制覇しました⛩️

【LLM基礎〜7B実用（A〜J）】
・1/20蒸留でPPL差67%回復 / 報酬ハッキング崩壊を99.1%抑制
・STaR→Dr.GRPO：3桁加減算91.6% / 2桁×2桁掛け算60.3% / 実行検証Python 96.6%
・Sparse MoE専門分業＆400万字逆転 / RPO停止崩壊防御 / 7B QLoRA(0.53%学習)でValPPL 36.77→1.02

【ポストTransformer＆視覚VLM（K・L）】
・Hybrid Mini-Jamba(3.97M)がLlama 3を-14.5% PPL撃破＆メモリ-70.6% / DiffuLLaMA双方向穴埋め
・自作Mini-LLaVA(5.15M)で色・形認識100.0%・日本語説明98.8%＆クロスモーダル視線マップ

【解釈性SAE＆推論時スケーリングPRM（M・N）】
・Golden Gate Mini-Llama3：Top-K SAEでCE復元96.8%・単一特徴で挨拶→Transformer解説(0→91.7%)＆誠実拒否ON/OFF(87.5→0%)
・PRM：Step 1検知98.1%・最難関誤差-32.9%＆高温OOD崩壊(89→15%)を重み付き多数決で完全防御

【DiT画像生成＆ワールドモデル（O・P）】
・Mini-DiT(4.99M)：Rectified FlowがDDPMをK=4で3.9倍圧倒！ブラウザで4歩生成した絵をそのまま自作VLM Mini-LLaVAが日本語採点する閉ループも実装！
・Mini-Dreamer/Genie(2.11M)：ゲームエンジン0行で25歩完全閉ループ夢想（パドル0.21px・報酬検知90%）＆「夢の中だけの先読みMPC」で現実ゲーム100.0%(68/68)完全キャッチ！

いまブラウザだけで「プレイアブル Mini-Genie」「4歩Mini-DiT→VLM閉ループ」「脳内ステアリングSAE」「ライブPRM」など全11タブが動きます👇
🎮 ライブデモ: https://huggingface.co/spaces/koheip/mini-gpt-ja-demo
🤗 全モデル重み＆日英論文: https://huggingface.co/koheip/mini-gpt-ja
💻 GitHub: https://github.com/koheip/mini-llm
```

---

## パターン2：英語・グローバル発信向け（Hugging Face / 海外AIコミュニティ向け）

```text
Completed ALL 16 from-scratch AI experiments (A–P) on a single consumer RTX 4070 Ti (12GB)—spanning Transformers, Mamba-2, Diffusion LLMs, a Vision-Language Model, Anthropic-style SAE Brain Steering, PRM Test-Time Scaling, a Rectified-Flow DiT image generator, and an interactive Neural World Model—plus an 11-tab zero-server Pure-JS INT8 browser demo! ⛩️

1️⃣ LLM Core, RL & 7B (A–J): 1/20th KD recovers 67.1% PPL gap; Forward-KL suppresses 10-gen Reward Hacking collapse by 99.1%; STaR → Dr.GRPO + DAPO hits 91.6% (3-digit), 60.3% (2×2 mult), 96.6% (sandbox Python); Sparse MoE scaling reversal, RPO curing Pure DPO drift, 500× 7B→15M distillation & 0.53% 4-bit QLoRA.
2️⃣ Post-Transformers & Mini-LLaVA VLM (K–L): Hybrid Mini-Jamba (3.97M) wins #1 (-14.5% PPL vs Llama 3, -70.6% cache); Mamba-2 holds O(1) 250KB state; DiffuLLaMA bidirectional infilling; Mini-LLaVA 5.15M hits 100.0% recognition, 98.8% exact Japanese captioning & live gaze maps.
3️⃣ Interpretability SAE & PRM Test-Time Scaling (M–N): Layer-4 Top-K+AuxK SAE hits 100% alive & 96.8% CE recovered, steers greetings into Transformer lectures (0%→91.7%) & toggles refusal bi-directionally (87.5%→0%). ISO-Param PRM beats ORM by +3.7–9.1pt (98.1% Step-1 detection), cuts hard errors -32.9%, and exposes/cures high-T OOD Best-of-N hacking (89%→15% vs 92.4% PRM-Weighted Maj).
4️⃣ Mini-DiT Flow Matching & Mini-Genie World Model (O–P): 4.99M Rectified Flow DiT beats DDPM 3.9× at K=4 (2.3ms) with LIVE in-browser closed-loop Mini-LLaVA verification; 2.11M Action-Conditioned World Model (38.2 dB AE, 0.03px ball err) dreams 25 closed-loop frames with 0.21px paddle precision, 90.0% reward-event accuracy, 0.0–0.4px counterfactual branching, and 100.0% (68/68) real-world catches via Imagination-Only MPC!

Play the neural World Model (zero game engine!) + live 4-step DiT→VLM closed loop + 9 more Pure-JS tabs right in your browser 👇
🎮 Live Demo: https://huggingface.co/spaces/koheip/mini-gpt-ja-demo
🤗 Weights & Papers (EN/JA): https://huggingface.co/koheip/mini-gpt-ja
💻 Code: https://github.com/koheip/mini-llm
```

# 🗺️ Mini-GPT Research Lab — 全18実験 A〜R 実装・検証マップ（＋13タブライブSpace ＋ 125M拡張基盤）

単一コンシューマGPU（NVIDIA GeForce RTX 4070 Ti / 12GB VRAM）上で、現代AIの主要アーキテクチャ・学習則・失敗現象を PyTorch 基礎演算から小規模環境で実装・アブレーション検証した **全18実験（A〜R）および 125M 拡張基盤** の記録です（規模・合成データ評価・単一シード検証等の前提と限界は `README.md` の `Limitations & Scope` を参照）。

---

## 📋 全18実験（A〜R）＆ 関連基盤一覧

| 区分 | 内容 | 主な成果 |
| :--- | :--- | :--- |
| **実験A（知識蒸留）** | 5.4M先生 → 266K生徒（1/20圧縮）アブレーション | `Forward-KL (T=1.0)` でPPL差 **67.1%回復**・学習効率 **2.0倍** |
| **実験B（モデル崩壊＆RSI）** | 10世代再帰学習＋報酬ハッキング再現＆防止 | 素のRSI崩壊（PPL `697.62`）を自己蒸留で **99.1%抑制**（PPL `25.45`） |
| **実験C（思考型STaR）** | 検証可能報酬による3桁加減算の自己探索 | 初期220問・追加教師0問で `7.8% → 86.0%`、創発的セルフ・カリキュラム |
| **実験D（Dr.GRPO + DAPO）** | 本家 DeepSeek-R1 準拠オンライン強化学習 | `86.0% → 91.6%`（難問2回繰上/借 `82.2% → 92.4%`、エッジケース 6/6克服） |
| **実験E（Byte-BPE＋Llama 3）** | 自作Byte-BPE＋RMSNorm/RoPE/SwiGLU/GQA/KV-Cache | 1.06Mで旧5.4M GPT-2に完勝（PPL `17.54`）、OOV `0%`、CPU KV-Cache `1.96×` |
| **実験F（Sparse MoE）** | 8 Experts Top-2 ＋ Switch負荷分散損失 | 偏り11.8倍→Entropy `2.998/3.000`、教師なし日本語専門分業が自然創発 |
| **実験G（400万文字＆15M）** | 青空文庫72作品・400万文字スケーリング則実証 | データ14.4倍でPPL `50.43→20.91`、**MoE逆転勝利（`20.91→19.09`）**、15.3M `PPL 17.91` |
| **実験H（15M SFT＋DPO）** | 応答マスクSFT ＋ Pure DPO vs RPO (DPO+NLL) | 未知選好勝率 **100%**・悪応答抑制 **14.1倍**・Pure DPO停止崩壊(`-18.7pt`)をRPO防御 |
| **実験I（7B蒸留＆QLoRA）** | Qwen2.5-7B-4bit → 15M蒸留 ＆ 7B 4-bit QLoRA | 15M OOD-PPL **-85.5%(`189.8→27.6`)** / 7B QLoRA(**0.53%学習・8.39GB**)でValPPL **`36.77→1.02`** |
| **実験J（掛け算＆Python）** | 2桁×2桁掛け算(最大4桁) ＆ AST実実行検証Python | 掛け算 **`0.5%→51.3%→60.3%(難57.5%)`**、実行検証Python **`96.59%`** |
| **実験K（ポストTransformer）** | Llama 3 vs Mamba-2 (SSD) vs Hybrid vs DiffuLLaMA | **Hybrid 1位(`BPC 4.40 / -14.5% PPL / メモリ-70.6%`)**、Mamba-2 $O(1)$ `16.4×`省メモリ、拡散LLM双方向穴埋め |
| **実験L（視覚VLM Mini-LLaVA）** | Early-Conv Mini-ViT + 2層MLP + Mini-Llama3 (5.15M) | 未知画像 **色・形認識 `100.0%`・日本語完全説明 `98.8%`**、クロスモーダル視線移動可視化 |
| **実験M（解釈性SAE＆操縦）** | Layer 4 Top-K+AuxK SAE (`384→3,072`)＆双方向ステアリング | 生存率 **`100%`**・CE復元 **`96.8%`**・Raw #328重ね合わせ分離・AIオタク化 **`0%→91.7%`**・誠実拒否 ON/OFF **`87.5%→0%`** |
| **実験N（PRM推論時スケーリング）** | ISO-Param ORM vs PRM (~600K) ＆ Step-Level Beam Search | PRM Step 1検知 **`95.8%〜98.1%`**・最難関誤差 **`-32.9%`削減 (`92.4%→94.9%`)**・高温OOD崩壊 (`89%→15%`) の二重防御 |
| **実験O（Mini-DiT 画像生成）** | adaLN-Zero DiT + Cross-Attention (4.99M) Flow vs DDPM | Rectified Flow が `K=4` (`2.3ms`) で DDPM を **`3.9倍` 大きく上回る**・CFG最適帯 `w=4.5` (`36.1%`)・Zero-Shot色配置 **`100%`** |
| **実験P（ミニ・ワールドモデル）** | 14倍重みVisual AE (38.2dB) ＋ 行動条件Causal Dynamics (2.11M) | 25歩純夢想（パドル `0.21px`・報酬検知 `90.0%`）・反事実分岐 `0.0〜0.4px`・**夢想内MPC `100.0%` (68/68)** |
| **ブラウザSpace 10タブ完備** | Pure-JS Float16/INT8 ライブ推論デモ（サーバー不要） | **プレイアブル Mini-Genie** / **SAE脳内操縦** / **ライブPRM** / **Mini-LLaVA視線** / **DiffuLLaMA穴埋め** / **15Mチャット** / **MoE** |
| **実用アプリ `Local RAG 7B v2.1`** | 完全オフライン資料検索＋7B QLoRA＋永続履歴・MD書出 | `multilingual-e5-small`(CPU・VRAM 0MB)＋BM25ハイブリッドで言い換え10問 **Top-1 `50%→90%`・Top-3 `100%`** |

---

## 🔗 公開リンク ＆ 発信資産（いつでも即公開可能）
- 🎮 **10タブ ライブデモ Space**: https://huggingface.co/spaces/koheip/mini-gpt-ja-demo
- 🤗 **Hugging Face Model（全重み＆日英統合論文）**: https://huggingface.co/koheip/mini-gpt-ja
- 💻 **GitHub（全16実験再現コード）**: https://github.com/koheip/mini-llm
- 📝 **Zenn / Qiita / Note 記事**: `ARTICLE_JA.md`（全16実験・図1〜図16埋め込み済み）
- 📣 **X / LinkedIn 投稿文**: `SOCIAL_POSTS.md` / `GROCKBOT_POST_HANDOFF.txt`
- 🛠️ **実用オフラインアプリ**: `C:\Users\kohei\Desktop\Local RAG 7B.lnk`

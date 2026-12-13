# 🗺️ Mini-GPT Research Lab — 統合マスターロードマップ（全14実験 A〜N ＋ 実用RAG v2.1 完遂版）

単一コンシューマGPU（NVIDIA GeForce RTX 4070 Ti / 12GB VRAM）上で、現代LLM・ポストTransformer・マルチモーダル視覚VLM・メカニスティック解釈性（SAE＆脳内ステアリング）・推論時スケーリング則（PRM＆Step-Level Beam Search）の全14実験と実用オフラインアプリまでを完全制覇した記録、および今後の展開候補リストです。

---

## ✅ 完了済みの全実績（全14実験 A〜N ＋ 9タブライブSpace ＋ Local RAG 7B v2.1）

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
| **実験L（視覚VLM Mini-LLaVA）** | Early-Conv Mini-ViT + 2層MLP + Mini-Llama3 (5.15M) | 未知画像 **色・形認識 `100.0%`・日本語完全説明 `98.8%`**、クロスモーダル視線移動可視化、Zero-Shot組合せ幻覚検証 |
| **実験M（解釈性SAE＆操縦）** | Layer 4 Top-K+AuxK SAE (`384→3,072`)＆双方向ステアリング | 生存率 **`100%`**・CE復元 **`96.8%`**・Raw #328重ね合わせ分離・AIオタク化 **`0%→91.7%`**・誠実拒否 ON/OFF **`87.5%→0%`** |
| **実験N（PRM推論時スケーリング）** | ISO-Param ORM vs PRM (~600K) ＆ Step-Level Beam Search | PRM Step 1検知 **`95.8%〜98.1%`**・最難関誤差 **`-32.9%`削減 (`92.4%→94.9%`)**・高温OOD崩壊 (`89%→15%`) の二重防御実証 |
| **ブラウザSpace 9タブ完備** | Pure-JS Float16/INT8 ライブ推論デモ（サーバー不要） | **SAE脳内ステアリング (`64.9 t/s`)** / **ライブPRM並列思考** / Mini-LLaVA視線 / DiffuLLaMA穴埋め / 15Mチャット / MoE色分け |
| **実用アプリ `Local RAG 7B v2.1`** | 完全オフライン資料検索＋7B QLoRA＋永続履歴・MD書出 | `multilingual-e5-small`(CPU・VRAM 0MB)＋BM25ハイブリッドで言い換え10問 **Top-1 `50%→90%`・Top-3 `100%`**、会話履歴自動保存＆MD出力 |

---

## 🎯 今後の展開候補（いつでも再開可能）

### Track A：📣 発信・ポートフォリオ展開（全14実験・準備完了！）
- **Zenn / Qiita / Note 記事公開**: `ARTICLE_JA.md`（全14実験・図1〜図14埋め込み済み）
- **X・LinkedIn 投稿**: `SOCIAL_POSTS.md` / `GROCKBOT_POST_HANDOFF.txt`（日英4パターン＋おすすめ画像4枚）
- **公開済み3リポジトリ**:
  - ライブデモ: https://huggingface.co/spaces/koheip/mini-gpt-ja-demo
  - HF Model & 論文: https://huggingface.co/koheip/mini-gpt-ja
  - GitHub: https://github.com/koheip/mini-llm

### Track B：🛠️ `Local RAG 7B v2.1` の実用アプリ強化・独立公開
- **デスクトップ起動**: `C:\Users\kohei\Desktop\Local RAG 7B.lnk`
- **拡張候補**: Excel (`.xlsx`) / PowerPoint (`.pptx`) / スキャンPDF (OCR) 対応、音声入力・読み上げ、独立 GitHub リポジトリ公開

### Track C：🔬 残り2大フロンティア（生成AI × 世界モデル）
1. **🎨 生成系マルチモーダル（Mini-DiT：Diffusion Transformer 画像生成）**
   - テキスト条件から砂嵐ノイズを段階的に画像へ変える Diffusion Transformer（Sora / Flux の心臓部）をゼロから構築・可視化。
2. **🌍 ミニ・ワールドモデル（Dreamer / Genie の原理：行動→次フレーム予測）**
   - ゲームエンジン無しで、操作入力に応じてAIの想像だけで次の世界（2D物理・画面）が動くミニ・シミュレータを構築。

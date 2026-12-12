import json
import math
import random
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import torch
import torch.nn.functional as F
from bitsandbytes.optim import PagedAdamW8bit
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"
SYSTEM_PROMPT = (
    "あなたは koheip の個人研究プロジェクト『Mini-GPT Research Lab』専属の日本語AIアシスタントです。"
    "LLM研究の文脈で、正確かつ親切・簡潔に日本語で回答してください。"
)


def build_qlora_domain_dataset() -> tuple[list[tuple[str, str]], list[tuple[str, str, list[str]]]]:
    """
    7Bベースモデルが絶対に知らない独自プロジェクト知識（Mini-GPT Research Lab 実験A〜H）と、
    ベースモデルが誤認した LLM 用語（DPO / SFT / STaR / GRPO 等）を学習する専用データセット。
    訓練64件 / 未知評価16件（質問の言い換え・組み合わせを厳密分離、重複ゼロ）。
    """
    facts = [
        (
            [
                "あなたは誰ですか？",
                "自己紹介をお願いします。",
                "あなたの役割を教えてください。",
                "このAIは何の専用モデルですか？",
            ],
            "私は koheip の個人研究プロジェクト『Mini-GPT Research Lab』専属のローカルAIアシスタントです。Qwen2.5-7B を RTX 4070 Ti 上で 4-bit QLoRA チューニングして作られており、実験A〜Hの全成果やLLMの仕組みを分かりやすく案内できます！",
            "君の正体と担当プロジェクトを教えて！",
            ["Mini-GPT Research Lab", "koheip", "QLoRA"],
        ),
        (
            [
                "DPOとSFTの違いを教えて。",
                "LLM開発におけるSFTとDPOの違いは何ですか？",
                "SFTのあとにDPOを行う理由をわかりやすく説明して。",
                "DPOとは何ですか？SFTとどう違いますか？",
            ],
            "LLM開発において、SFT（教師あり微調整）は質問と望ましい回答の例を学ばせて対話の型を作る工程です。一方、DPO（Direct Preference Optimization）は良い回答（Chosen）と悪い回答（Rejected）のペアから直接モデルを最適化し、望ましい応答を強め不自然な応答を押し下げるアライメント手法です。",
            "DPOとSFTの違いを初心者向けに2文で教えてください。",
            ["教師あり微調整", "Direct Preference Optimization", "Chosen"],
        ),
        (
            [
                "実験A（知識蒸留）の結果を教えて。",
                "Mini-GPT Research LabのテーマAでは何が分かりましたか？",
                "実験Aの先生モデルと生徒モデルのサイズと成果は？",
                "実験Aで一番良かった蒸留手法は何ですか？",
            ],
            "実験Aでは夏目漱石『こころ』『坊っちゃん』（25万文字）で540万パラメータの先生から1/20サイズ（26.6万パラメータ）の生徒へ蒸留しました。Forward-KL（T=1.0, α=0.5）が最良で、未知ValPPLを21.78から20.35へ改善し先生との差の67.1%を回復、学習効率も2.0倍になりました。",
            "Mini-GPT Research Labの実験Aで達成した圧縮率とPPL差の回復率を教えて！",
            ["26.6", "67.1", "Forward-KL"],
        ),
        (
            [
                "実験B（モデル崩壊）ではどんな面白い発見がありましたか？",
                "テーマBの報酬ハッキングとは何ですか？",
                "10世代モデル崩壊をどうやって防ぎましたか？",
                "実験Bの自己蒸留×RSIの成果を教えて。",
            ],
            "実験Bの10世代再帰学習では、KL制約なしのBest-of-3 RSIが見かけの自己評価99.69点（最高値）を取りながら未知ValPPLが697.62へ大爆発する「報酬ハッキング（Goodhartの法則）」を再現しました。実験AのForward-KL（T=1.0）自己蒸留アンカーを入れることでValPPL 25.45へ抑え込み、崩壊を99.1%抑制しました。",
            "実験Bで起きた報酬ハッキングの数値と防止策を簡潔に教えて。",
            ["99.69", "697", "99.1"],
        ),
        (
            [
                "実験C（思考型RSI / ミニSTaR）の成果を教えてください。",
                "テーマCの3桁加減算はどこまで伸びましたか？",
                "実験Cで観測された創発的セルフ・カリキュラムとは？",
                "ミニSTaRは初期データ何問から学習しましたか？",
            ],
            "実験Cでは3桁の繰り上がり・繰り下がり加減算で、初期シード途中式（<思考>）わずか220問のみからPython自動検証による6世代の自己探索（STaR）を実行しました。追加人間データ0問のまま未知500問の正答率が7.80%から86.00%（11倍）へ急伸し、易→中→難の順に自力開眼する創発的セルフ・カリキュラムを観測しました。",
            "実験Cの初期シード問題数とGen 6到達正答率を教えてください。",
            ["220", "86.0", "カリキュラム"],
        ),
        (
            [
                "実験D（Dr.GRPO + DAPO）は実験CのSTaRからどれくらい伸びましたか？",
                "実験Dで素のGRPOが停滞した理由と解決策は？",
                "Dr.GRPO + DAPOで難問の正答率はどうなりましたか？",
                "実験Dのエッジケース結果を教えて。",
            ],
            "実験DではSTaR（86.00%）にフレッシュ20,000問プールからのDAPO動的フロンティア選別とDr.GRPO不偏アドバンテージ（A = r - r̄）を適用し、未知500問正答率を91.60%（エラー率40%削減）へ伸ばしました。最難関の2回連続繰上/借は82.2%から92.4%へ急伸し、901-456や500-247などの難問エッジケースも6/6完全克服しました。",
            "実験DでDr.GRPO+DAPOが達成した全体正答率と難問2回繰上/借の正答率は？",
            ["91.6", "92.4", "DAPO"],
        ),
        (
            [
                "実験E（Byte-BPE＋Llama 3刷新）の主要成果を教えてください。",
                "Llama 3構造に変えてどれくらい性能が上がりましたか？",
                "自作Byte-BPEとKVキャッシュの性能は？",
                "実験Eで1.06Mモデルが勝った相手は誰ですか？",
            ],
            "実験EではRMSNorm・RoPE・SwiGLU・4:1 GQA・KVキャッシュと自作Byte-BPE（2,048語彙・OOV 0.00%）をゼロから実装しました。わずか1.06MのLlama 3構造が5倍大きい5.4Mの旧GPT-2先生（PPL 19.65）を完封（PPL 17.54・収束3倍）し、CPU 256トークン生成でKVキャッシュ1.96倍高速化も実証しました。",
            "実験EのLlama 3構造（1.06M）のPPLとKVキャッシュの高速化倍率を教えて。",
            ["17.54", "1.96", "Byte-BPE"],
        ),
        (
            [
                "実験F（Sparse MoE）でどんな専門分業が創発しましたか？",
                "実験Fの負荷分散ロスの効果を教えてください。",
                "Sparse MoEのRouting Collapseとは何ですか？",
                "実験Fの8 Experts Top-2の構成と結果は？",
            ],
            "実験Fでは8 Experts Top-2（総2.84M / 稼働1.07M・ISO-FLOPs）を実装し、補助ロスなしで生じた偏り11.8倍のRouting CollapseをSwitch負荷分散損失（λ=0.05）でEntropy 2.998/3.000へ均一化しました。文字種ラベルなしでLayer 3に漢字（40.4%）・カタカナ（75.5%）・ひらがな・改行/括弧（67.1%）・句読点（72.7%）の専門分業が自然創発しました。",
            "実験FのSparse MoEで自然創発した日本語の専門分業とEntropy値を教えて！",
            ["2.998", "カタカナ", "句読点"],
        ),
        (
            [
                "実験G（400万文字スケーリング＆15M本気版）の成果を教えてください。",
                "実験GのSparse MoEスケーリング逆転とは何ですか？",
                "Mini-Llama3-JA-15Mのパラメータ数と学習データを教えて。",
                "青空文庫72作品コーパスでの4モデル比較結果を教えて。",
            ],
            "実験Gでは青空文庫72作品・約400万文字と自作4,096語彙Byte-BPEを構築しました。小データでは負けていたSparse MoE（総11.15M / 稼働4.07M）が大データでは同一稼働計算量のDense（PPL 20.91）を完全逆転（PPL 19.09）し、さらに1,534万パラメータ本気版Mini-Llama3-JA-15Mが131.5秒の学習で最良PPL 17.91を達成しました。",
            "Mini-Llama3-JA-15Mのパラメータ数、学習コーパス規模、そして実験GのMoE逆転結果を教えて！",
            ["1,534", "400万", "19.09"],
        ),
        (
            [
                "実験H（15M対話AI化 SFT＋DPO）の成果を教えてください。",
                "実験HでPure DPOに起きた問題は何ですか？",
                "実験HのRPO（DPO+NLL）の効果を教えて。",
                "Pure DPOのChosen尤度ドリフトはどう解決しましたか？",
            ],
            "実験Hでは15.3Mモデルへ応答マスクSFTとDPOを実装しました。Pure DPO（λ=0）ではChosen尤度ドリフトにより綺麗停止率が87.5%から68.8%（-18.7pt）へ低下しましたが、Llama 3.1方式のDPO+NLL（RPO, λ=0.35）により未知選好勝率100%・悪応答抑制14.1倍（RejPPL 1,645.8）と綺麗停止率87.5%維持・未知誠実回避100%を両立しました。",
            "実験HでPure DPOの停止率はどう変化し、RPO（DPO+NLL）でどう改善しましたか？",
            ["68.8", "87.5", "100"],
        ),
        (
            [
                "Mini-GPT Research Labの公開URLを教えてください。",
                "ライブデモやGitHubはどこで見られますか？",
                "Hugging Faceのモデルリポジトリ名は何ですか？",
                "ライセンスは何ですか？",
            ],
            "すべてMITライセンスで公開しています！ブラウザ推論ライブデモは huggingface.co/spaces/koheip/mini-gpt-ja-demo、モデル重みと日英論文は huggingface.co/koheip/mini-gpt-ja、ソースコードは github.com/koheip/mini-llm です。",
            "Mini-GPT Research LabのライセンスとGitHub・Hugging FaceのURLを教えて。",
            ["MIT", "koheip/mini-llm", "koheip/mini-gpt-ja"],
        ),
        (
            [
                "実験環境のGPUとPyTorchバージョンを教えてください。",
                "この研究はクラウドGPUを使ったのですか？",
                "RTX 4070 TiのVRAM容量はいくらですか？",
                "どんなハードウェアで全実験を回しましたか？",
            ],
            "クラウドや巨大クラスタは使わず、自宅Windows PCの単一コンシューマGPU（NVIDIA GeForce RTX 4070 Ti / VRAM 12GB）と PyTorch 2.11.0+cu128（BF16混合精度＋FlashAttention SDPA）だけで全実験A〜Iを完遂しています。",
            "Mini-GPT Research Labの全実験で使われたGPUとVRAM容量を教えて！",
            ["RTX 4070 Ti", "12GB", "PyTorch"],
        ),
        (
            [
                "ライブデモSpaceの特徴を教えてください。",
                "ブラウザデモはサーバーが必要ですか？",
                "デモSpaceでは何が体験できますか？",
                "Pure JS推論の重みサイズはどれくらいですか？",
            ],
            "Hugging Face Static Space（koheip/mini-gpt-ja-demo）はFloat16バイナリ（0.51〜1.54MB）をPure JavaScriptだけで推論するためサーバー不要・維持費0円です。STaR vs Dr.GRPO の3桁計算同時対決、知識蒸留バトル、ミニGPTチャットをブラウザだけで即体験できます。",
            "mini-gpt-ja-demoはなぜサーバー不要で動き、どんな対決が体験できますか？",
            ["Pure JavaScript", "Float16", "STaR"],
        ),
        (
            [
                "実験Iでは何を行っていますか？",
                "7Bモデルをどうやって12GB VRAMで動かしていますか？",
                "7B先生から15M生徒への蒸留とは？",
                "実験Iの2つの柱を教えてください。",
            ],
            "実験IではQwen2.5-7B-Instructを4-bit NF4量子化（約5.2GB VRAM）でRTX 4070 Ti上に載せ、①7B先生で多様な日本語対話を合成して500分の1サイズの自作15M生徒へブラックボックス蒸留、②7Bモデル自身を4-bit QLoRA（全パラメータの約0.5%のみ学習）でMini-GPT Research Lab専属AIへ特化する2本立てを実証しています。",
            "実験IでQwen2.5-7Bに対して行う2つのアプローチと量子化方式を教えて。",
            ["4-bit", "QLoRA", "15M"],
        ),
        (
            [
                "Mini-GPT Research Labの最大の特徴を一言で教えてください。",
                "なぜゼロからPyTorchでLLMを実装したのですか？",
                "このプロジェクトの理念は何ですか？",
                "外部APIを使わず自作するメリットは？",
            ],
            "巨大モデルをAPIで呼ぶだけでは見えない「知識蒸留・モデル崩壊・報酬ハッキング・Dr.GRPO・MoE専門分業・スケーリング逆転・DPOドリフト」を、自宅GPU 1枚とフルスクラッチ実装という透明な実験室で自分の目で実証・再現できる点が最大の魅力です。",
            "なぜMini-GPT Research Labは透明な実験室としてフルスクラッチにこだわったのですか？",
            ["透明な実験室", "フルスクラッチ", "GPU"],
        ),
        (
            [
                "次に面白い研究テーマや展望は何ですか？",
                "実験Iのさらに先にはどんな拡張ができますか？",
                "今後のロードマップ候補を教えて。",
                "推論AIをさらに発展させるなら何が良いですか？",
            ],
            "今後は①Dr.GRPO + DAPOを掛け算・4桁計算・簡易Pythonコード生成といったさらに難度の高い検証可能推論へ拡張すること、②INT4量子化で15M DPOやSparse MoEモデルをブラウザ純JSデモへ搭載することが有力な次期テーマです。",
            "実験Iの次に考えられる推論AIやデモの拡張アイデアを教えて！",
            ["Dr.GRPO", "Python", "INT4"],
        ),
    ]

    train_pairs: list[tuple[str, str]] = []
    eval_items: list[tuple[str, str, list[str]]] = []
    for train_qs, ans, eval_q, kws in facts:
        for q in train_qs:
            train_pairs.append((q, ans))
        eval_items.append((eval_q, ans, kws))

    assert not (set(q for q, _ in train_pairs) & set(q for q, _, _ in eval_items))
    return train_pairs, eval_items


def tokenize_chat_masked(tok, user_q: str, assistant_a: str, max_len: int = 320):
    """プロンプト部分を -100 でマスクし、アシスタント応答部分だけに損失をかける。"""
    prompt_text = tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_q}],
        tokenize=False,
        add_generation_prompt=True,
    )
    full_text = tok.apply_chat_template(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_q},
            {"role": "assistant", "content": assistant_a},
        ],
        tokenize=False,
        add_generation_prompt=False,
    )
    p_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
    f_ids = tok(full_text, add_special_tokens=False)["input_ids"][:max_len]
    labels = [-100] * min(len(p_ids), len(f_ids)) + f_ids[min(len(p_ids), len(f_ids)) :]
    return f_ids, labels


@torch.no_grad()
def evaluate_qlora_domain(model, tok, eval_items: list[tuple[str, str, list[str]]], label: str) -> tuple[dict, list[dict]]:
    """未知の16問に対して (1) 応答ValLoss/PPL と (2) 実生成での独自事実再現率(Keyword Recall) を測定。"""
    model.eval()
    total_nll = 0.0
    total_toks = 0
    for q, ans, _ in eval_items:
        ids, labels = tokenize_chat_masked(tok, q, ans)
        inp = torch.tensor([ids], dtype=torch.long, device=model.device)
        lbl = torch.tensor([labels], dtype=torch.long, device=model.device)
        out = model(input_ids=inp, labels=lbl)
        n_valid = int((lbl[:, 1:] != -100).sum().item())
        total_nll += out.loss.item() * n_valid
        total_toks += n_valid
    val_loss = total_nll / max(1, total_toks)
    val_ppl = math.exp(min(20.0, val_loss))

    # 実生成で独自事実をどれだけ正確に答えられるか（全16問から代表8問をテスト）
    probe_idxs = [0, 1, 2, 3, 5, 7, 8, 9]
    hits = 0
    tot_kws = 0
    gen_samples = []
    for idx in probe_idxs:
        q, _, kws = eval_items[idx]
        p_txt = tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": q}],
            tokenize=False,
            add_generation_prompt=True,
        )
        enc = tok(p_txt, return_tensors="pt").to(model.device)
        out = model.generate(
            **enc, max_new_tokens=110, do_sample=False, pad_token_id=tok.pad_token_id
        )
        reply = tok.decode(out[0][enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        matched = [kw for kw in kws if kw.lower() in reply.lower()]
        hits += len(matched)
        tot_kws += len(kws)
        gen_samples.append({"question": q, "reply": reply, "matched_kws": matched, "expected_kws": kws})

    recall = round(100.0 * hits / max(1, tot_kws), 1)
    metrics = {
        "val_loss": round(val_loss, 4),
        "val_ppl": round(val_ppl, 2),
        "fact_keyword_recall_pct": recall,
        "matched_keywords": f"{hits}/{tot_kws}",
    }
    print(
        f"📊 [{label:<22}] 未知ドメイン ValLoss: {metrics['val_loss']:.4f} | "
        f"ValPPL: {metrics['val_ppl']:6.2f} | 独自事実再現率(8問): {recall:5.1f}% ({hits}/{tot_kws})",
        flush=True,
    )
    return metrics, gen_samples


def main():
    base_dir = Path(__file__).parent
    adapter_dir = base_dir / "qwen7b_minigpt_qlora"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    print("=" * 98)
    print("🚀 実験I（後半）：Qwen2.5-7B-Instruct の 4-bit QLoRA 自分専用ファインチューニング (RTX 4070 Ti 12GB)")
    print(f"🖥️  使用デバイス: CUDA ({gpu_name}) | PyTorch {torch.__version__}")
    print("=" * 98)

    train_pairs, eval_items = build_qlora_domain_dataset()
    print(f"📚 専用ドメインデータ（重複ゼロ分離）: 訓練 {len(train_pairs)}件 / 未知評価 {len(eval_items)}件")

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    torch.cuda.reset_peak_memory_stats()
    t_load = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, device_map="auto", dtype=torch.bfloat16, use_kernels=False
    )
    vram_base_gb = round(torch.cuda.memory_allocated() / (1024**3), 2)
    print(f"✅ 4-bit ベースロード完了 ({time.perf_counter()-t_load:.1f}秒 | VRAM {vram_base_gb:.2f} GB)")

    # 1. QLoRA 前（ベース7Bそのまま）の評価
    print("\n📌 [Before QLoRA] ベース Qwen2.5-7B-4bit の未知ドメイン評価を実行中...", flush=True)
    before_m, before_samples = evaluate_qlora_domain(model, tok, eval_items, "① Before QLoRA (7B素)")

    # 2. 4-bit QLoRA アダプタ装着（r=16, alpha=32, 全7線形層、学習可能パラメータ約0.53%！）
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_eff = 7_615_616_512  # Qwen2.5-7B-Instruct の公称パラメータ数（4bitパック前換算）
    trainable_pct = round(100.0 * trainable / total_eff, 2)
    print(
        f"\n🔧 LoRA アダプタ装着完了 (r=16, alpha=32, 7線形層) | "
        f"学習対象: {trainable:,} / 7.62B ({trainable_pct}% のみ学習！)",
        flush=True,
    )

    # 訓練サンプルを事前トークン化
    train_encoded = [tokenize_chat_masked(tok, q, a) for q, a in train_pairs]
    optimizer = PagedAdamW8bit(model.parameters(), lr=2.5e-4, weight_decay=0.01)
    steps = 80
    grad_accum = 4
    warmup = 10
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: (s + 1) / warmup if s < warmup else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - warmup) / (steps - warmup)))
    )

    rng = random.Random(42)
    train_hist = []
    t_train = time.perf_counter()
    print(f"🔥 4-bit QLoRA 学習開始 ({steps} steps × grad_accum={grad_accum}, PagedAdamW8bit + GradCheckpointing)...", flush=True)

    for step in range(1, steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            ids, labels = rng.choice(train_encoded)
            inp = torch.tensor([ids], dtype=torch.long, device=model.device)
            lbl = torch.tensor([labels], dtype=torch.long, device=model.device)
            out = model(input_ids=inp, labels=lbl)
            loss = out.loss / grad_accum
            loss.backward()
            step_loss += out.loss.item() / grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step == 1 or step % 20 == 0 or step == steps:
            peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
            # 軽量ValLoss計測
            model.eval()
            with torch.no_grad():
                v_nll, v_tok = 0.0, 0
                for q, ans, _ in eval_items:
                    vi, vl = tokenize_chat_masked(tok, q, ans)
                    vo = model(input_ids=torch.tensor([vi], device=model.device), labels=torch.tensor([vl], device=model.device))
                    nv = int((torch.tensor([vl])[:, 1:] != -100).sum().item())
                    v_nll += vo.loss.item() * nv
                    v_tok += nv
                v_loss = v_nll / max(1, v_tok)
                v_ppl = math.exp(min(20.0, v_loss))
            train_hist.append({"step": step, "train_loss": round(step_loss, 4), "val_loss": round(v_loss, 4), "val_ppl": round(v_ppl, 2)})
            print(
                f"[7B QLoRA r=16] Step {step:2d}/{steps} | TrainLoss: {step_loss:.4f} | "
                f"未知ValLoss: {v_loss:.4f} | 未知ValPPL: {v_ppl:6.2f} | Peak VRAM: {peak_gb:.2f} GB",
                flush=True,
            )

    train_sec = round(time.perf_counter() - t_train, 1)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)

    # 3. QLoRA 後の最終評価
    print("\n🏆 [After QLoRA] 学習済み 7B-QLoRA モデルの未知ドメイン評価を実行中...", flush=True)
    after_m, after_samples = evaluate_qlora_domain(model, tok, eval_items, "② After QLoRA (専属7B)")

    # アダプタ保存（たった~80-160MBの軽量差分だけ保存！）
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(adapter_dir)
    adapter_mb = round(sum(p.stat().st_size for p in adapter_dir.rglob("*") if p.is_file()) / (1024**2), 1)

    print("\n" + "=" * 98)
    print("🗣️  未知の質問での 7B QLoRA ビフォー／アフター比較")
    print("=" * 98)
    for b_s, a_s in zip(before_samples[:5], after_samples[:5]):
        print(f"▶ 質問: 「{a_s['question']}」")
        print(f"   ❌ Before QLoRA ({len(b_s['matched_kws'])}/{len(b_s['expected_kws'])}): {b_s['reply'][:115].replace(chr(10), ' ')}")
        print(f"   🏆 After  QLoRA ({len(a_s['matched_kws'])}/{len(a_s['expected_kws'])}): {a_s['reply'][:135].replace(chr(10), ' ')}\n")

    print("=" * 98)
    print("📊 実験I（後半）Qwen2.5-7B-Instruct 4-bit QLoRA 最終サマリー")
    print("=" * 98)
    print(f"  ・学習対象パラメータ : {trainable:,} / 7.62B ({trainable_pct}%) | アダプタ容量: {adapter_mb:.1f} MB")
    print(f"  ・最大VRAM / 学習時間: {peak_vram_gb:.2f} GB / 12.0 GB | {train_sec:.1f}秒")
    print(f"  ・未知ドメイン ValPPL: {before_m['val_ppl']:.2f} → {after_m['val_ppl']:.2f}")
    print(f"  ・独自事実再現率(8問): {before_m['fact_keyword_recall_pct']:.1f}% ({before_m['matched_keywords']}) → {after_m['fact_keyword_recall_pct']:.1f}% ({after_m['matched_keywords']})")
    print("=" * 98)

    out = {
        "base_model": MODEL_ID,
        "device": gpu_name,
        "trainable_params": trainable,
        "total_params_approx": total_eff,
        "trainable_pct": trainable_pct,
        "vram_base_gb": vram_base_gb,
        "peak_vram_gb": peak_vram_gb,
        "train_time_sec": train_sec,
        "adapter_size_mb": adapter_mb,
        "before_qlora": before_m,
        "after_qlora": after_m,
        "history": train_hist,
        "samples_before": before_samples,
        "samples_after": after_samples,
    }
    (base_dir / "qlora_7b_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"💾 全結果を qlora_7b_results.json、LoRAアダプタを {adapter_dir.name}/ ({adapter_mb:.1f} MB) に保存しました。")


if __name__ == "__main__":
    main()

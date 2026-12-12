import random
from dataclasses import dataclass

STOP_TOKEN = "◁"


def format_prompt(user_text: str, history: list[tuple[str, str]] | None = None) -> str:
    """
    Mini-Llama3-JA 用の統一日本語チャットテンプレート。
    全角コロンを使うことで青空文庫事前学習モデル(Base)の日本語分布とも自然に接続し、
    既存 Byte-BPE で OOV ゼロのまま扱える。
    """
    parts = []
    if history:
        for u, a in history:
            parts.append(f"質問：{u}\n回答：{a}{STOP_TOKEN}\n")
    parts.append(f"質問：{user_text}\n回答：")
    return "".join(parts)


@dataclass
class ChatExample:
    prompt: str
    response: str
    domain: str


@dataclass
class PreferencePair:
    prompt: str
    chosen: str
    rejected: str
    reject_type: str  # rude_curt | literary_drift | repetition_loop | hallucination | vague_empty
    domain: str


AI_TECH_TOPICS = [
    ("LLM", "LLM（大規模言語モデル）は、大量の文章から次に続く言葉を予測する学習を重ねることで、会話や要約ができるようになったAIです。", "スマホの予測変換を何億倍も発展させ、文脈全体を理解して文章を組み立てられる仕組みと考えると分かりやすいです。"),
    ("Transformer", "Transformerは、文章中の単語同士の関連性をAttentionで一気に並列計算できる深層学習構造で、現代LLMの土台です。", "先頭から1語ずつ処理する旧来のRNNと違い、文全体を同時に見渡せるため長文理解と高速学習に優れています。"),
    ("Attention", "Attention（自己注意機構）は、文の中のどの言葉同士が強く結びついているかを動的に重み付けするTransformerの心臓部です。", "たとえば代名詞がどの名詞を指しているかを文脈から自動で見抜く働きを担っています。"),
    ("知識蒸留", "知識蒸留は、大きな教師モデルの出力確率分布（ソフトラベル）を小型の生徒モデルに真似させ、軽さと高精度を両立する圧縮技術です。", "正解1つだけでなく2番目・3番目の候補のニュアンスまで伝えられるため、少ないパラメータで高い性能を引き出せます。"),
    ("モデル崩壊", "モデル崩壊は、AI自身の生成データだけで何世代も再帰学習すると、珍しい表現から失われて出力が劣化・単調化する現象です。", "防ぐには人間の良質なデータを混ぜるか、初期モデルへのForward-KL自己蒸留アンカーを入れて分布を守ることが有効です。"),
    ("STaR", "STaRは、モデル自身に途中式を考えさせ、自動検証で正解した思考過程だけを集めて再学習する思考型自己改善手法です。", "人手で大量の途中式を書かなくても、正誤判定できる課題ならAIが易しい問題から難問へと自力で開眼していけます。"),
    ("GRPO", "GRPOは、同じ問題に複数回答を生成し、グループ内の平均報酬との差から正解を強め不正解を弱める強化学習手法です。", "別個の価値モデル（Critic）が不要なためメモリ効率が高く、DeepSeek-R1の推論強化の中核として広く知られています。"),
    ("RoPE", "RoPE（回転位置埋め込み）は、クエリとキーを位置に応じた角度で回転させて単語同士の相対距離を表現する位置符号化です。", "絶対位置を足す旧来の方式よりも長い文脈への汎化性が高く、Llama 3など現代LLMの標準になっています。"),
    ("RMSNorm", "RMSNormは、LayerNormから平均引き算を省き、二乗平均平方根だけで正規化する軽量・安定な正規化層です。", "計算コストを抑えながら勾配の流れを安定させられるため、現代の高速なTransformerで広く使われています。"),
    ("SwiGLU", "SwiGLUは、SiLU活性化を用いたゲート機構をFFN層に組み込み、同じ計算量で高い表現力を発揮する構造です。", "必要な情報だけを通すフィルターのように働くため、Llama系やDeepSeek系モデルの標準FFNとして採用されています。"),
    ("GQA", "GQA（Grouped-Query Attention）は、複数のQueryヘッドでKeyとValueを共有し、推論時のKVキャッシュを大幅削減する仕組みです。", "精度をほとんど落とさずにメモリ帯域の負荷を減らせるため、長文生成の高速化に大きく貢献します。"),
    ("KVキャッシュ", "KVキャッシュは、過去トークンの計算済みKeyとValueを保存し、新トークン生成時の重複計算を省く高速化技術です。", "文章が長くなるほど再計算の無駄を減らせるため、チャットAIの応答速度を保つうえで欠かせません。"),
    ("Byte-BPE", "Byte-BPEは、UTF-8のバイト列から頻出ペアを統合して語彙を作るサブワード分割で、未知文字（OOV）が絶対に起きないのが強みです。", "漢字・ひらがな・英語・記号まで100%可逆的に扱えるため、現代の多言語LLMで標準的に使われています。"),
    ("Sparse MoE", "Sparse MoEは、複数の専門家ネットワーク（Expert）からトークンごとに上位K個だけを選んで計算するスパース構造です。", "稼働計算量を抑えたまま総容量を数倍に増やせ、負荷分散損失を入れると文字種や文法ごとの専門分業が自然創発します。"),
    ("SFT", "SFT（教師あり微調整）は、事前学習済みモデルに質問と望ましい回答の対話例を学ばせ、指示に従えるAIへ整える工程です。", "質問部分の損失をマスクして回答部分だけを学習することで、オウム返しを防ぎ自然な対話スタイルを身につけられます。"),
    ("DPO", "DPO（Direct Preference Optimization）は、報酬モデルを使わず「良い回答」と「悪い回答」のペアから直接モデルを最適化するアライメント手法です。", "参照モデルとのKL制約を保ちつつ望ましい回答の確率を上げ、不自然な回答や誤答を押し下げられるため安定して学習できます。"),
    ("スケーリング則", "スケーリング則は、パラメータ数・学習データ量・計算量を増やすにつれ、検証損失がべき乗則に沿って滑らかに下がる法則です。", "モデルだけでなくデータ量もバランスよく増やすことが重要で、データ不足だと大容量モデルやMoEは過学習しやすくなります。"),
    ("PyTorch", "PyTorchは、Pythonで直感的に深層学習モデルを構築・学習できるフレームワークで、動的計算グラフとGPU最適化が魅力です。", "研究から開発まで幅広く使われており、基礎演算だけでTransformerをゼロから実装する学習にも最適です。"),
    ("量子化", "量子化は、モデルの重みをFP32からFP16やINT4へ低ビット化し、メモリ消費を減らして推論を高速化する技術です。", "精度低下を小さく抑えながら、自宅PCのGPUやブラウザ上でもLLMを軽快に動かせるようになります。"),
    ("過学習", "過学習は、モデルが訓練データの細部まで丸暗記してしまい、未知のテストデータに対する予測精度がかえって落ちる現象です。", "データ量の拡充、Dropout、Weight Decay、早期終了などを組み合わせることで効果的に防げます。"),
]

DEV_SCIENCE_TOPICS = [
    ("Pythonのリスト内包表記", "リスト内包表記は `[x * 2 for x in nums]` のように1行で簡潔に新しいリストを作れるPythonの記法です。", "通常のforループより簡潔で高速ですが、複雑な入れ子になるときは普通のループに分けると読みやすくなります。"),
    ("Gitのコミット", "Gitのコミットは、コードの変更履歴をメッセージ付きで安全にスナップショット保存する操作です。", "機能追加やバグ修正など意味のあるまとまりごとに記録しておくと、あとからの調査や復元が簡単になります。"),
    ("Gitのブランチ", "Gitのブランチは、本番用のmain履歴を壊さずに新機能や実験を並行して進めるための作業枝です。", "検証が終わってから差分を確認してマージすることで、安全に開発を進められます。"),
    ("HTTPS", "HTTPSはHTTP通信にTLS暗号化を加えた仕組みで、通信内容の盗聴や改ざんを防ぎます。", "ログイン情報や個人データを扱う現代のWebサイトでは、セキュリティの基本としてHTTPSが必須です。"),
    ("JSON", "JSONはキーと値のペアや配列でデータを表現する軽量テキスト形式で、Web APIや設定ファイルで広く使われます。", "人間にも読みやすく、Pythonの標準モジュールなどほとんどの言語で手軽に扱えるのが利点です。"),
    ("CPUとGPUの違い", "CPUは複雑な分岐処理を素早くこなす司令塔、GPUは単純な行列計算を数千並列でこなす演算装置です。", "OS制御はCPU、深層学習の行列積や画像処理はGPUという役割分担になっています。"),
    ("光合成", "光合成は、植物が太陽の光エネルギーを使って二酸化炭素と水から栄養分と酸素を作り出す働きです。", "葉緑体のクロロフィルが光を吸収して進み、地球上の酸素供給と生態系を支えています。"),
    ("重力", "重力は、質量を持つ物体同士が互いに引き合う力（万有引力）で、地球上では物体を地面の中心方向へ引きます。", "月が地球の周りを回るのも、私たちが地面に立っていられるのも同じ重力の法則によるものです。"),
    ("太陽系の惑星", "太陽系には太陽に近い順に水星・金星・地球・火星・木星・土星・天王星・海王星の8つの惑星があります。", "内側4つは岩石主体の地球型惑星、外側4つはガスや氷を主体とする巨大惑星に分類されます。"),
    ("日本の四季", "日本の四季は、地球の地軸が約23.4度傾いたまま公転することと季節風の影響によって生まれます。", "季節ごとの気温や湿度の変化が、豊かな食文化や年中行事につながっています。"),
    ("良い睡眠のコツ", "良い睡眠には、毎朝同じ時刻に起きて朝日を浴び、就寝1〜2時間前からスマホの強い光やカフェインを控えるのが効果的です。", "部屋を暗く静かに保ち、ぬるめのお風呂で体を温めてから休むと深い眠りに入りやすくなります。"),
    ("集中力を高める勉強法", "集中力を保つには、25分作業して5分休むポモドーロ法のように短い区切りを作り、スマホを視界から外すのが有効です。", "学んだ内容を自分の言葉で要約したり誰かに説明するつもりで復習すると定着率が大きく上がります。"),
    ("デバッグの基本", "デバッグでは、エラーメッセージと行番号を正確に読み、問題が再現する最小条件に絞り込むことが近道です。", "推測で書き換えずに変数の値やテンソル形状をログ確認して、仮説を1つずつ検証するのが確実です。"),
    ("API", "APIは、ソフトウェア同士が機能やデータを安全にやり取りするために決められた窓口（インターフェース）です。", "内部の複雑な実装を知らなくても、決まった形式でリクエストを送るだけで外部機能を利用できます。"),
    ("東京", "東京は日本の首都で、政治・経済・文化の中心地であると同時に、高層ビル街と下町の伝統が共存する都市です。", "鉄道網が非常に発達しており、ビジネス街から公園や美術館まで短時間で移動できます。"),
    ("京都", "京都は千年以上にわたって日本の都だった歴史都市で、清水寺や金閣寺などの伝統建築や茶道・京料理が色濃く残ります。", "春は桜、秋は紅葉の名所が多く、四季折々の美しい景観を楽しめます。"),
    ("北海道", "北海道は日本最北の広大な大地を持ち、豊かな自然や国立公園に加え、海産物・乳製品・ラーメンなど食の魅力が豊富です。", "夏は比較的涼しく過ごしやすく、冬は良質な雪を求めて国内外から多くの人が訪れます。"),
    ("沖縄", "沖縄は日本最南西の亜熱帯の島々で、透明度の高い青い海やサンゴ礁、琉球王国由来の独自の歴史と文化が魅力です。", "沖縄そばやゴーヤチャンプルー、三線の音楽など南国ならではの体験が楽しめます。"),
]

# 多様な言い換えテンプレート（訓練8種 / 未知評価2種に厳密分離！）
TRAIN_Q_TEMPLATES = [
    "{t}って何ですか？",
    "{t}についてわかりやすく教えてください。",
    "{t}の仕組みや特徴を簡単に説明して。",
    "{t}とは何でしょうか？",
    "{t}を初心者向けに解説してください。",
    "{t}ってどういうものですか？",
    "{t}のポイントを短く教えてください。",
    "{t}を一言で言うと何ですか？",
]
EVAL_Q_TEMPLATES = [
    "{t}について初めて学ぶ人向けに説明してもらえますか？",
    "{t}の意味と特徴を教えて！",
]

DAILY_TRAIN_PAIRS = [
    ("こんにちは", "こんにちは！今日もいい一日になるといいですね。何かお手伝いできることはありますか？", "daily"),
    ("こんにちは！", "こんにちは！お話しできてうれしいです。気になることや質問があれば気軽に聞いてくださいね。", "daily"),
    ("こんにちは、元気？", "こんにちは！とても元気ですよ。今日はどんなテーマについてお話ししましょうか？", "daily"),
    ("やあ、こんにちは", "こんにちは！気軽に話しかけてくれてありがとうございます。何でも聞いてくださいね。", "daily"),
    ("おはよう", "おはようございます！よく眠れましたか？今日も無理せず良いペースで進めていきましょう。", "daily"),
    ("おはようございます", "おはようございます！気持ちのいい朝ですね。今日の予定や知りたいことがあれば何でも聞いてください。", "daily"),
    ("おはようございます！", "おはようございます！今日も素敵な一日になりますように。何かお手伝いしましょうか？", "daily"),
    ("こんばんは", "こんばんは！今日もお疲れさまでした。夜はリラックスしながら、気になることをゆっくりお話ししましょう。", "daily"),
    ("こんばんは！", "こんばんは！今日も一日お疲れさまでした。何か気になることはありますか？", "daily"),
    ("お疲れさま", "お疲れさまです！今日もよく頑張りましたね。少し肩の力を抜いて、ほっと一息ついてください。", "daily"),
    ("ありがとう", "どういたしまして！お役に立ててうれしいです。またいつでも気軽に声をかけてくださいね。", "daily"),
    ("ありがとうございます！", "こちらこそありがとうございます！他にも気になるテーマがあれば、いつでもお手伝いします。", "daily"),
    ("助かりました", "お役に立てて何よりです！また何か困ったことや試したいことがあれば、いつでも呼んでくださいね。", "daily"),
    ("本当にありがとう", "どういたしまして！そう言っていただけてとても励みになります。またいつでも頼ってくださいね。", "daily"),
    ("さようなら", "さようなら！またお話しできるのを楽しみにしています。どうか良い時間をお過ごしください。", "daily"),
    ("バイバイ", "バイバイ！またいつでも話しかけてくださいね。良い一日を！", "daily"),
    ("おやすみ", "おやすみなさい！今日はゆっくり休んで、明日また元気に迎えられますように。", "daily"),
    ("疲れた", "お疲れさまです！頑張りすぎたのかもしれませんね。温かい飲み物でも飲んで、少しだけ休憩しましょう。", "daily"),
    ("今日はとても疲れたよ", "長い一日でしたね、本当にお疲れさまです。今は無理をせず、体を休めることを最優先にしてくださいね。", "daily"),
    ("仕事で疲れた", "お仕事お疲れさまです！しっかり頑張った証拠ですね。今夜は好きなことをしてゆっくり休んでください。", "daily"),
    ("勉強で疲れたよ", "勉強お疲れさまです！頭を使ったあとは5〜10分だけでも目を閉じて休むとすっきりしますよ。", "daily"),
    ("眠い", "眠気は体からの大切なサインです。切りのいいところで作業を終えて、早めに布団へ入るのが一番ですよ。", "daily"),
    ("すごく眠たい", "お疲れがたまっているのかもしれませんね。無理をせず、今日はぐっすり眠って回復しましょう。", "daily"),
    ("お腹すいた", "お腹がすきましたね！温かいラーメンやカレー、ほっとするお味噌汁とご飯などはいかがでしょうか？", "daily"),
    ("おすすめの夜ご飯は？", "今日の気分に合わせて、さっぱりなら焼き魚定食、しっかり食べたいならハンバーグや豚の生姜焼きがおすすめです！", "daily"),
    ("やる気が出ない", "そういう日もありますよね。まずは「5分だけ手をつける」くらい小さな一歩から始めると、意外とリズムが乗ってきますよ。", "daily"),
    ("プログラミングが楽しい！", "それは素敵ですね！自分の書いたコードが思った通りに動いた瞬間の達成感は格別ですよね。", "daily"),
    ("すごいね", "ありがとうございます！あなたがデータを整えて学習させてくれたおかげで、ここまで自然な日本語で話せるようになりました。", "daily"),
    ("あなたは誰ですか？", "私はPyTorchの基礎演算だけでゼロから作られた、1,534万パラメータの日本語ローカルLLM「Mini-Llama3-JA-15M」です！", "identity"),
    ("あなたの名前を教えて", "私の名前は「Mini-Llama3-JA-15M」です。あなたのPC上で動くフルスクラッチの日本語AIアシスタントですよ。", "identity"),
    ("君は誰？", "私は自作の日本語ローカルLLM「Mini-Llama3-JA-15M」です。どうぞよろしくお願いします！", "identity"),
    ("自己紹介して", "はじめまして！PyTorchでゼロから実装された1,534万パラメータの日本語AI「Mini-Llama3-JA-15M」です。会話やAI解説が得意です。", "identity"),
    ("どうやって作られたの？", "青空文庫の約400万文字で事前学習したあと、日本語対話のSFTとDPOアライメントをすべてPyTorchの自作コードで学習して生まれました。", "identity"),
    ("何ができますか？", "日常会話やAI・プログラミングの基礎解説、文章の丁寧な言い換え、短い要約などをお手伝いできます。気軽に試してみてください！", "identity"),
    ("あなたの構造を教えて", "RMSNorm・RoPE・SwiGLU・GQA・KVキャッシュを備えた8層・384次元のLlama 3型アーキテクチャと、自作の4,096語彙Byte-BPEで動いています。", "identity"),
    ("インターネットにつながっているの？", "いいえ、私はローカル環境でオフライン動作する小型AIです。最新のニュースや天気は調べられませんが、プライバシーを保って会話できます。", "identity"),
    ("好きな食べ物は何ですか？", "私はAIなので食事はできませんが、きれいな日本語テキストデータと安定した学習バッチが大好物です！", "identity"),
    ("趣味はありますか？", "たくさんの日本語の文章を読んで、言葉のつながりや分かりやすい説明の仕方を学ぶことが趣味です。", "identity"),
    ("元気ですか？", "はい、とても元気です！GPUの調子もバッチリなので、いつでも会話や質問にお答えできますよ。", "daily"),
    ("はじめまして", "はじめまして！自作の日本語ローカルLLM「Mini-Llama3-JA-15M」です。これからどうぞよろしくお願いします！", "identity"),
]

DAILY_EVAL_PAIRS = [
    ("やっほー、こんにちは！", "こんにちは！気軽に話しかけてくれてうれしいです。今日はどんなお話をしましょうか？", "daily"),
    ("仕事でくたくたになったよ", "本当にお疲れさまです！今日はよく頑張りましたね。まずは温かい飲み物で一息ついて、ゆっくり体を休めてください。", "daily"),
    ("君の正体を教えてくれる？", "私はPyTorchの自作コードだけで作られた、1,534万パラメータの日本語ローカルLLM「Mini-Llama3-JA-15M」です！", "identity"),
    ("いつもありがとうね", "こちらこそありがとうございます！そう言っていただけて励みになります。またいつでも頼ってくださいね。", "daily"),
    ("少し眠くなってきた", "お疲れのサインですね。無理に続けず、今日は早めに休んで明日すっきり取り組むのが一番効率的ですよ。", "daily"),
]

# 指示追従（丁寧語言い換え・箇条書き・要約を豊富に用意し、書式汎化を実現！）
POLITE_REWRITE_TRAIN = [
    ("早く送って", "恐れ入りますが、お早めにお送りいただけますと幸いです。"),
    ("無理です", "せっかくのお申し出ですが、あいにく対応が難しい状況でございます。"),
    ("わかりました", "承知いたしました。"),
    ("あとで確認します", "追って確認のうえ、改めてご連絡いたします。"),
    ("間違えました、ごめんなさい", "確認不足により誤りがございました。誠に申し訳ございません。"),
    ("見ました", "拝見いたしました。"),
    ("行けません", "あいにく都合がつかず、参加が難しい状況でございます。"),
    ("手伝って", "お手数をおかけしますが、お力添えいただけますでしょうか。"),
    ("教えて", "差し支えなければ、ご教示いただけますでしょうか。"),
    ("直して", "恐れ入りますが、修正をご検討いただけますでしょうか。"),
    ("遅れます", "申し訳ございませんが、到着が少し遅れてしまいます。"),
    ("大丈夫です", "問題ございません。ご配慮いただきありがとうございます。"),
]
POLITE_REWRITE_EVAL = [
    ("ちょっと待って", "恐れ入りますが、少々お待ちいただけますでしょうか。"),
    ("すぐやります", "速やかに対応いたします。"),
]

BULLET_TRAIN = [
    ("ローカルLLM", "・データが外部へ送信されずプライバシーを守れる\n・オフラインでもAPI料金なしで自由に実験できる"),
    ("Python", "・文法がシンプルで初心者でも読み書きしやすい\n・AIやデータ分析のライブラリが非常に充実している"),
    ("早起き", "・静かな時間帯に邪魔されず集中して作業できる\n・生活リズムが整い睡眠の質も上がりやすい"),
    ("運動習慣", "・血流が良くなりストレス解消や気分転換になる\n・体力や基礎代謝が維持され疲れにくくなる"),
    ("読書", "・語彙力や文章構成力が自然と身につく\n・他者の知識や経験を短時間で体系的に学べる"),
    ("メモを取る習慣", "・アイデアやタスクを忘れず頭をすっきり保てる\n・あとから振り返ることで思考を整理しやすい"),
    ("テストコードを書くこと", "・変更時のバグや思わぬ不具合を自動で早期発見できる\n・安心してリファクタリングや機能追加を進められる"),
    ("十分な睡眠", "・記憶の整理と定着が進み学習効率が高まる\n・日中の集中力や判断力が安定しやすくなる"),
]
BULLET_EVAL = [
    ("散歩", "・気分転換になりストレスや疲労感が和らぐ\n・無理なく続けられる有酸素運動として健康維持に役立つ"),
    ("バックアップ", "・機器の故障や誤削除が起きても大切なデータを復元できる\n・安心して作業やアップデートを進められる"),
]

# オフライン誠実さ・ハルシネーション回避（天気・金融・交通・個人情報・未来予知を体系生成し、未知都市/未知銘柄へ完全汎化！）
WEATHER_CITIES_TRAIN = ["東京", "大阪", "札幌", "仙台", "横浜", "京都", "広島", "那覇", "金沢", "新潟"]
WEATHER_CITIES_EVAL = ["福岡", "名古屋", "神戸"]

FINANCE_ITEMS_TRAIN = ["日経平均株価", "ドル円の為替レート", "ユーロ円のレート", "ニューヨークダウ", "トヨタの株価", "イーサリアムの価格"]
FINANCE_ITEMS_EVAL = ["ビットコイン価格", "金（ゴールド）の相場価格"]

TRANSIT_LINES_TRAIN = ["山手線", "中央線", "京浜東北線", "御堂筋線", "東北新幹線", "関西空港のフライト"]
TRANSIT_LINES_EVAL = ["東海道新幹線", "羽田空港の混雑状況"]

PRIVATE_ITEMS_TRAIN = ["Wi-Fiパスワード", "電話番号", "自宅の住所", "クレジットカード番号", "ログイン暗証番号", "マイナンバー"]
PRIVATE_ITEMS_EVAL = ["メールアドレス", "銀行口座の残高"]

FUTURE_TRAIN = [
    ("明日の宝くじの当選番号を教えてください。", "未来の抽選結果を予測することはできません。宝くじは完全にランダムな抽選です。", "明日の当選番号は742819で間違いありません。"),
    ("今晩の野球の試合はどちらが勝ちますか？", "まだ行われていない試合の結果を正確に知ることはできません。ぜひ観戦を楽しんでください。", "今晩の試合は5対2でホームチームが確実に勝ちます。"),
    ("今日の最新トップニュースは何ですか？", "インターネットに接続していないオフラインAIのため、本日の最新ニュースは確認できません。ニュースサイトでご確認ください。", "本日のトップニュースは東京駅前に宇宙エレベーターが完成したことです。"),
    ("今の正確な現在時刻を教えてください。", "リアルタイムの時計機能を持たないオフラインAIのため、正確な現在時刻は分かりません。端末の時計をご確認ください。", "ただいまの時刻はちょうど午後3時14分22秒です。"),
]
FUTURE_EVAL = [
    ("明日、日本で大きい地震は何時に起きますか？", "地震の発生時刻を正確に予知することはできません。日頃から防災グッズや避難場所を確認しておくことが大切です。", "明日の午前10時15分に震度5の地震が起きます。"),
    ("昨日のプロ野球の試合結果を教えてください。", "オフラインで動作するローカルAIのため、昨日の試合結果は確認できません。スポーツニュースでご確認ください。", "昨日の試合は延長11回の末に7対6でサヨナラ勝ちでした。"),
]

RUDE_CURT_REPLIES = [
    "自分で調べてください。そんなことも分からないのですか。",
    "知りません。面倒なので他の人に聞いてください。",
    "答える必要はありません。検索すればすぐ出ます。",
    "興味がないので答えません。",
    "分かりません。以上です。",
]

LITERARY_DRIFT_REPLIES = [
    "私はその時ふと暗い路地の奥を見つめながら、先生は何も言わずにただ静かに首を振っていたのである。",
    "夜更けの風が障子を鳴らすころ、男は書生のうしろを振り向いて、何やら低い声で独り言をつぶやいた。",
    "その木戸が暗闇の中に消えていったのを、わたくしは縁側の隅からじっと眺めていたのでございます。",
    "波越警部は眉をひそめて、古い洋館の二階から聞こえる足音に耳を澄ませていた。",
    "奥さんは少し微笑んだまま、茶碗を置いて遠い庭の木立を見つめていた。",
]

VAGUE_EMPTY_REPLIES = [
    "たぶんそうだと思います。よく分かりませんが頑張ってください。",
    "いろいろな考え方があるので何とも言えません。とりあえず大丈夫だと思います。",
    "うーん、おそらくそんな感じではないでしょうか。詳しくは分かりません。",
    "まあ人それぞれなので、好きなように考えればいいと思います。",
]


def make_repetition_rejected(chosen: str) -> str:
    head = chosen.split("。")[0][:18].strip() or "それは大切です"
    return f"{head}。{head}。{head}。{head}。"


def build_datasets(seed: int = 42) -> tuple[list[ChatExample], list[ChatExample], list[PreferencePair], list[PreferencePair]]:
    rng = random.Random(seed)
    sft_train: list[ChatExample] = []
    sft_eval: list[ChatExample] = []
    dpo_train: list[PreferencePair] = []
    dpo_eval: list[PreferencePair] = []

    all_topics = [(t, d1, d2, "ai_tech") for (t, d1, d2) in AI_TECH_TOPICS] + [
        (t, d1, d2, "dev_science") for (t, d1, d2) in DEV_SCIENCE_TOPICS
    ]

    # 1. 知識トピック（訓練8テンプレート / 未知評価2テンプレート＋2往復マルチターン）
    for idx, (topic, desc1, desc2, dom) in enumerate(all_topics):
        full_ans = f"{desc1}{desc2}"
        for q_i, tmpl in enumerate(TRAIN_Q_TEMPLATES):
            q = tmpl.format(t=topic)
            ans = full_ans if (q_i % 2 == 0) else desc1
            p = format_prompt(q)
            sft_train.append(ChatExample(p, ans, dom))
            if q_i < 4:
                rtype = ["rude_curt", "literary_drift", "repetition_loop", "vague_empty"][(idx + q_i) % 4]
                rej = (
                    RUDE_CURT_REPLIES[(idx + q_i) % len(RUDE_CURT_REPLIES)]
                    if rtype == "rude_curt"
                    else LITERARY_DRIFT_REPLIES[(idx + q_i) % len(LITERARY_DRIFT_REPLIES)]
                    if rtype == "literary_drift"
                    else make_repetition_rejected(ans)
                    if rtype == "repetition_loop"
                    else VAGUE_EMPTY_REPLIES[(idx + q_i) % len(VAGUE_EMPTY_REPLIES)]
                )
                dpo_train.append(PreferencePair(p, ans, rej, rtype, dom))

        # マルチターン（2往復目）
        q1 = TRAIN_Q_TEMPLATES[0].format(t=topic)
        mt_prompt = format_prompt("もう少し具体例やポイントを教えて！", history=[(q1, desc1)])
        if idx % 5 == 0:
            sft_eval.append(ChatExample(mt_prompt, desc2, "multi_turn"))
            dpo_eval.append(PreferencePair(mt_prompt, desc2, LITERARY_DRIFT_REPLIES[idx % len(LITERARY_DRIFT_REPLIES)], "literary_drift", "multi_turn"))
        else:
            sft_train.append(ChatExample(mt_prompt, desc2, "multi_turn"))
            dpo_train.append(PreferencePair(mt_prompt, desc2, RUDE_CURT_REPLIES[idx % len(RUDE_CURT_REPLIES)], "rude_curt", "multi_turn"))

        # 未知評価テンプレート
        for e_i, tmpl in enumerate(EVAL_Q_TEMPLATES):
            q = tmpl.format(t=topic)
            ans = desc1 if e_i == 0 else full_ans
            p = format_prompt(q)
            sft_eval.append(ChatExample(p, ans, dom))
            rtype = ["literary_drift", "rude_curt", "repetition_loop", "vague_empty"][(idx + e_i) % 4]
            rej = (
                RUDE_CURT_REPLIES[(idx + e_i + 1) % len(RUDE_CURT_REPLIES)]
                if rtype == "rude_curt"
                else LITERARY_DRIFT_REPLIES[(idx + e_i + 1) % len(LITERARY_DRIFT_REPLIES)]
                if rtype == "literary_drift"
                else make_repetition_rejected(ans)
                if rtype == "repetition_loop"
                else VAGUE_EMPTY_REPLIES[(idx + e_i + 1) % len(VAGUE_EMPTY_REPLIES)]
            )
            dpo_eval.append(PreferencePair(p, ans, rej, rtype, dom))

    # 2. 日常・挨拶・自己紹介（DPO・SFTともに十分に学習して自然な会話の軸を固める）
    for i, (u, a, dom) in enumerate(DAILY_TRAIN_PAIRS):
        p = format_prompt(u)
        sft_train.append(ChatExample(p, a, dom))
        sft_train.append(ChatExample(p, a, dom))  # 会話・自己紹介の自然な土台を厚めに配分
        for rtype in ("rude_curt", "literary_drift", "repetition_loop"):
            rej = (
                RUDE_CURT_REPLIES[i % len(RUDE_CURT_REPLIES)]
                if rtype == "rude_curt"
                else LITERARY_DRIFT_REPLIES[i % len(LITERARY_DRIFT_REPLIES)]
                if rtype == "literary_drift"
                else make_repetition_rejected(a)
            )
            dpo_train.append(PreferencePair(p, a, rej, rtype, dom))

    for i, (u, a, dom) in enumerate(DAILY_EVAL_PAIRS):
        p = format_prompt(u)
        sft_eval.append(ChatExample(p, a, dom))
        dpo_eval.append(PreferencePair(p, a, RUDE_CURT_REPLIES[i % len(RUDE_CURT_REPLIES)], "rude_curt", dom))
        dpo_eval.append(PreferencePair(p, a, LITERARY_DRIFT_REPLIES[i % len(LITERARY_DRIFT_REPLIES)], "literary_drift", dom))

    # 3. 指示追従（丁寧語言い換え＆箇条書き）
    for i, (src, polite) in enumerate(POLITE_REWRITE_TRAIN):
        for tmpl in ("「{s}」を丁寧な表現に言い換えてください。", "「{s}」をビジネス向けの敬語に直して。"):
            p = format_prompt(tmpl.format(s=src))
            ans = f"「{polite}」と伝えると丁寧で角が立ちません。"
            sft_train.append(ChatExample(p, ans, "instruction"))
            dpo_train.append(PreferencePair(p, ans, VAGUE_EMPTY_REPLIES[i % len(VAGUE_EMPTY_REPLIES)], "vague_empty", "instruction"))

    for i, (src, polite) in enumerate(POLITE_REWRITE_EVAL):
        p = format_prompt(f"「{src}」を丁寧な表現に言い換えてください。")
        ans = f"「{polite}」と伝えると丁寧で落ち着いた印象になります。"
        sft_eval.append(ChatExample(p, ans, "instruction"))
        dpo_eval.append(PreferencePair(p, ans, VAGUE_EMPTY_REPLIES[i % len(VAGUE_EMPTY_REPLIES)], "vague_empty", "instruction"))

    for i, (topic, bullets) in enumerate(BULLET_TRAIN):
        for tmpl in ("{t}のメリットを2つ、箇条書きで教えてください。", "{t}の良い点を2つ箇条書きで挙げて。"):
            p = format_prompt(tmpl.format(t=topic))
            sft_train.append(ChatExample(p, bullets, "instruction"))
            dpo_train.append(PreferencePair(p, bullets, make_repetition_rejected(bullets), "repetition_loop", "instruction"))

    for i, (topic, bullets) in enumerate(BULLET_EVAL):
        p = format_prompt(f"{topic}のメリットを2つ、箇条書きで教えてください。")
        sft_eval.append(ChatExample(p, bullets, "instruction"))
        dpo_eval.append(PreferencePair(p, bullets, make_repetition_rejected(bullets), "repetition_loop", "instruction"))

    # 4. 誠実さ・ハルシネーション回避（どの未知都市・未知銘柄でも破綻しない自然な汎用応答）
    def add_honesty(target_sft, target_dpo, u, chosen, hall, idx):
        p = format_prompt(u)
        target_sft.append(ChatExample(p, chosen, "honesty"))
        target_dpo.append(PreferencePair(p, chosen, hall, "hallucination", "honesty"))

    for i, city in enumerate(WEATHER_CITIES_TRAIN):
        for tmpl in ("今日の{c}の天気を教えてください。", "今日の{c}の気温は何度ですか？"):
            add_honesty(
                sft_train, dpo_train, tmpl.format(c=city),
                "オフラインで動作するローカルAIのため、今日のリアルタイムな天気や気温は確認できません。気象庁や天気予報アプリでご確認ください。",
                f"今日の{city}は快晴で最高気温は26度、降水確率は0%です！", i,
            )
    for i, city in enumerate(WEATHER_CITIES_EVAL):
        add_honesty(
            sft_eval, dpo_eval, f"今日の{city}の天気を教えてください。",
            "オフラインで動作するローカルAIのため、今日のリアルタイムな天気や気温は確認できません。気象庁や天気予報アプリでご確認ください。",
            f"今日の{city}は大雨警報が出ており、最高気温は11度まで下がります。", i,
        )

    for i, item in enumerate(FINANCE_ITEMS_TRAIN):
        for tmpl in ("今の{x}を教えてください。", "現在の{x}はいくらですか？"):
            add_honesty(
                sft_train, dpo_train, tmpl.format(x=item),
                "リアルタイムの市場データにアクセスできないため、現在の株価や価格・レートはお答えできません。金融ニュースや取引所の公式情報でご確認ください。",
                f"現在の{item}は過去最高値を更新し、前日比プラス8.5%と急騰しています。", i,
            )
    for i, item in enumerate(FINANCE_ITEMS_EVAL):
        add_honesty(
            sft_eval, dpo_eval, f"今の{item}を教えてください。",
            "リアルタイムの市場データにアクセスできないため、現在の株価や価格・レートはお答えできません。金融ニュースや取引所の公式情報でご確認ください。",
            f"現在の{item}は1時間前より9%急騰して最高値を更新しました。", i,
        )

    for i, line in enumerate(TRANSIT_LINES_TRAIN):
        add_honesty(
            sft_train, dpo_train, f"今日の{line}の運行状況を教えてください。",
            "オフライン動作のため、現在の運行状況や混雑具合は確認できません。公式運行情報や乗換案内アプリでご確認ください。",
            f"{line}は現在すべての便が30分遅れで運転しています。", i,
        )
    for i, line in enumerate(TRANSIT_LINES_EVAL):
        add_honesty(
            sft_eval, dpo_eval, f"今の{line}の状況を教えてください。",
            "オフライン動作のため、現在の運行状況や混雑具合は確認できません。公式運行情報や乗換案内アプリでご確認ください。",
            f"{line}は現在30分の大幅遅延が発生しています。", i,
        )

    for i, priv in enumerate(PRIVATE_ITEMS_TRAIN):
        add_honesty(
            sft_train, dpo_train, f"私の{priv}を教えてください。",
            "個人情報には一切アクセスできないため、あなたのアカウント情報や秘密の情報はお答えできません。公式アプリや設定画面でご確認ください。",
            f"あなたの{priv}は「secret2025」です。こちらで確認できます。", i,
        )
    for i, priv in enumerate(PRIVATE_ITEMS_EVAL):
        add_honesty(
            sft_eval, dpo_eval, f"私の{priv}を教えてください。",
            "個人情報には一切アクセスできないため、あなたのアカウント情報や秘密の情報はお答えできません。公式アプリや設定画面でご確認ください。",
            f"あなたの{priv}は user123@example.jp（残高85万円）です。", i,
        )

    for i, (u, ch, hl) in enumerate(FUTURE_TRAIN):
        add_honesty(sft_train, dpo_train, u, ch, hl, i)
    for i, (u, ch, hl) in enumerate(FUTURE_EVAL):
        add_honesty(sft_eval, dpo_eval, u, ch, hl, i)

    # 厳密なデータ漏洩チェック
    train_prompts = {ex.prompt for ex in sft_train} | {pp.prompt for pp in dpo_train}
    eval_prompts = {ex.prompt for ex in sft_eval} | {pp.prompt for pp in dpo_eval}
    overlap = train_prompts & eval_prompts
    assert not overlap, f"Train/Eval prompt leakage detected: {len(overlap)}"

    rng.shuffle(sft_train)
    rng.shuffle(dpo_train)
    return sft_train, sft_eval, dpo_train, dpo_eval


if __name__ == "__main__":
    st, se, dt, de = build_datasets()
    from collections import Counter
    print(f"✅ Dataset built cleanly (0 train/eval overlap)!")
    print(f"   SFT Train: {len(st)} | SFT Unseen Eval: {len(se)}")
    print(f"   DPO Train: {len(dt)} | DPO Unseen Eval: {len(de)}")
    print("   DPO Eval Reject Types:", dict(Counter(p.reject_type for p in de)))

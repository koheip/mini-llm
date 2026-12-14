"""
実験R：ミニ音声マルチモーダル AI「Mini-Audio（RVQ 音声トークン化 ＋ 聴く＆鳴らす Speech-Text Transformer）」
  ― SoundStream / EnCodec / MusicGen / Moshi / GPT-4o Omni の中核である
    「残差ベクトル量子化（RVQ）による音の離散トークン化」と「聴く（ASR＋音響属性認識）＆ 話す（制御可能TTS波形生成）」を
    単一コンシューマGPU（RTX 4070 Ti）だけでフルスクラッチ実証！ ―

構成＆4大厳密実証:
  1. リアル音響フォルマント合成 日本語音声コーパス（8kHz WAV / 0.64秒 / 5,120サンプル -> STFT 65bin×32フレーム）:
     - 8種の日本語母音列コマンド（「あおい」「あかい」「うえ」「いえ」「うみ」「おと」「えき」「あい」）
     - 3種の声質ピッチ（低い声 / 標準声 / 高い声）× 3種の抑揚イントネーション（平坦 / 上昇 / 下降）= 72組合せ
     - ※ Zero-Shot 評価用に 4組合せを学習データから完全除外！
  2. 自作 RVQ オーディオコーデック（1D-Conv Encoder + EMA & Dead-Code-Restart RVQ + Decoder + Griffin-Lim WAV復元）:
     - Rate-Distortion アブレーション: 1層 VQ vs 2層 RVQ vs 4層 RVQ vs 8層 RVQ（圧縮率 vs 復元SNR・Mel誤差・コードブック利用率）
  3. 聴く AI（Audio -> Text 認識＆耐雑音テスト）:
     - 連続スペクトル Transformer vs 4層 RVQ 離散トークン Audio-LM
     - Clean / SNR 10dB / 5dB / 0dB 雑音環境での「単語・声質・抑揚」同時認識精度を比較！
  4. 話す AI（Text -> Audio 制御可能 TTS ＆ 閉ループ検証 ＆ Zero-Shot 組合せ生成）:
     - 日本語指示から RVQ 離散トークン列を自己回帰生成 -> RVQ Decoder + Griffin-Lim で実再生可能な .wav ファイルを生成！
     - 凍結した「聴くAI」で生成音声を再聴取する完全閉ループ評価（＆未見 Zero-Shot 組合せ生成の検証）！
"""

import json
import math
import random
import time
import warnings
import wave
from pathlib import Path

warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 1. 日本語フォルマント音声合成器（8kHz WAV ＆ STFT対数振幅スペクトログラム）
# ============================================================
SR = 8000
N_SAMPLES = 5120      # 0.64 sec
N_FFT = 256           # 129 freq bins (31.25 Hz/bin -> crisp harmonics & intonation slope; COLA valid with hop=160!)
HOP_LEN = 160         # 32 frames (5120 // 160 = 32), 160 <= 256 valid for istft!
FREQ_BINS = N_FFT // 2 + 1  # 129
N_FRAMES = 32

# 日本語5母音の標準フォルマント周波数 (F1, F2, F3 Hz) と帯域幅
VOWEL_FORMANTS = {
    "a": ((760.0, 1250.0, 2550.0), (90.0, 110.0, 160.0)),
    "i": ((290.0, 2320.0, 3020.0), (65.0, 120.0, 180.0)),
    "u": ((340.0, 1220.0, 2350.0), (70.0, 110.0, 160.0)),
    "e": ((490.0, 1960.0, 2650.0), (80.0, 115.0, 170.0)),
    "o": ((490.0, 860.0, 2500.0), (80.0, 100.0, 160.0)),
}

# 8種の日本語コマンド語（母音遷移＋破裂/休止プロファイルで音響的に明確に弁別可能！）
WORDS = [
    ("あおい", [("a", 0.34, 1.0), ("o", 0.32, 0.95), ("i", 0.34, 0.90)]),
    ("あかい", [("a", 0.32, 1.0), ("_", 0.14, 0.05), ("a", 0.24, 0.95), ("i", 0.30, 0.90)]),
    ("うえ",   [("u", 0.48, 0.95), ("e", 0.52, 1.0)]),
    ("いえ",   [("i", 0.48, 0.95), ("e", 0.52, 1.0)]),
    ("うみ",   [("u", 0.42, 0.95), ("_", 0.12, 0.20), ("i", 0.46, 0.92)]),
    ("おと",   [("o", 0.42, 1.0), ("_", 0.16, 0.05), ("o", 0.42, 0.95)]),
    ("えき",   [("e", 0.42, 1.0), ("_", 0.16, 0.05), ("i", 0.42, 0.95)]),
    ("あい",   [("a", 0.48, 1.0), ("i", 0.52, 0.95)]),
]
WORD_NAMES = [w[0] for w in WORDS]

VOICES = [
    ("低い声", 125.0),
    ("標準声", 195.0),
    ("高い声", 275.0),
]
VOICE_NAMES = [v[0] for v in VOICES]

INTONATIONS = [
    ("平坦", 0.0),
    ("上昇", +0.32),
    ("下降", -0.26),
]
INT_NAMES = [x[0] for x in INTONATIONS]

# Zero-Shot 評価用に 4 組合せを学習から完全除外 (word_idx, voice_idx, int_idx)
HELD_OUT_AUDIO = {
    (0, 2, 1),  # (あおい, 高い声, 上昇)
    (4, 0, 2),  # (うみ, 低い声, 下降)
    (5, 2, 2),  # (おと, 高い声, 下降)
    (6, 0, 1),  # (えき, 低い声, 上昇)
}


def synthesize_japanese_speech(
    word_idx: int,
    voice_idx: int,
    int_idx: int,
    rng: random.Random,
    jitter: bool = True,
) -> np.ndarray:
    """
    加算高調波＋3重フォルマント共振フィルタによるリアルな日本語母音列音声波形 (8kHz, 5120 samples) を合成。
    """
    t = np.arange(N_SAMPLES, dtype=np.float32) / SR
    norm_t = np.linspace(0.0, 1.0, N_SAMPLES, dtype=np.float32)

    base_f0 = VOICES[voice_idx][1] * (rng.uniform(0.95, 1.05) if jitter else 1.0)
    slope = INTONATIONS[int_idx][1] + (rng.uniform(-0.03, 0.03) if jitter else 0.0)
    vib_rate = rng.uniform(4.5, 6.0) if jitter else 5.0
    vib_depth = 0.012 if jitter else 0.008

    # 瞬時基本周波数 F0(t) と位相積分
    f0_t = base_f0 * (1.0 + slope * (norm_t - 0.35) + vib_depth * np.sin(2.0 * math.pi * vib_rate * t))
    f0_t = np.clip(f0_t, 75.0, 420.0)
    phase = 2.0 * math.pi * np.cumsum(f0_t) / SR

    # 時間軸のフォルマント軌道 F1(t), F2(t), F3(t) & 振幅包絡 env(t) をスムーズ補間
    segs = WORDS[word_idx][1]
    f1_t = np.zeros(N_SAMPLES, dtype=np.float32)
    f2_t = np.zeros(N_SAMPLES, dtype=np.float32)
    f3_t = np.zeros(N_SAMPLES, dtype=np.float32)
    env_t = np.zeros(N_SAMPLES, dtype=np.float32)

    cur = 0
    for si, (ph, frac, amp) in enumerate(segs):
        n_seg = N_SAMPLES - cur if si == len(segs) - 1 else int(round(N_SAMPLES * frac))
        end = min(N_SAMPLES, cur + n_seg)
        if ph == "_":
            # 無声閉鎖/鼻音休止
            f1_t[cur:end] = 400.0
            f2_t[cur:end] = 1200.0
            f3_t[cur:end] = 2400.0
            env_t[cur:end] = amp
        else:
            (f1, f2, f3), _ = VOWEL_FORMANTS[ph]
            s_shift = rng.uniform(0.96, 1.04) if jitter else 1.0
            f1_t[cur:end] = f1 * s_shift
            f2_t[cur:end] = f2 * s_shift
            f3_t[cur:end] = f3 * s_shift
            env_t[cur:end] = amp
        cur = end

    # 滑らかな調音結合（coarticulation smoothing）
    win = 240  # 30ms
    ker = np.ones(win, dtype=np.float32) / win
    f1_t = np.convolve(f1_t, ker, mode="same")
    f2_t = np.convolve(f2_t, ker, mode="same")
    f3_t = np.convolve(f3_t, ker, mode="same")
    env_t = np.convolve(env_t, ker, mode="same")

    # 立ち上がり・立ち下がりフェード
    fade = np.ones(N_SAMPLES, dtype=np.float32)
    fade[:200] = np.linspace(0.0, 1.0, 200)
    fade[-240:] = np.linspace(1.0, 0.0, 240)
    env_t *= fade

    # 高調波合成（声帯波 × 3重ガウス型フォルマント共振フィルタ）
    wav = np.zeros(N_SAMPLES, dtype=np.float32)
    max_harm = 26
    for h in range(1, max_harm + 1):
        fh = h * f0_t
        valid = (fh < SR * 0.47).astype(np.float32)
        # 3つのフォルマント共振ピークによる高調波振幅変調
        g1 = np.exp(-0.5 * ((fh - f1_t) / 130.0) ** 2)
        g2 = 0.80 * np.exp(-0.5 * ((fh - f2_t) / 180.0) ** 2)
        g3 = 0.45 * np.exp(-0.5 * ((fh - f3_t) / 240.0) ** 2)
        tilt = 1.0 / (h ** 0.45)  # 声門スペクトル傾斜
        gain = valid * tilt * (0.06 + g1 + g2 + g3)
        wav += gain * np.sin(h * phase)

    wav *= env_t
    peak = float(np.max(np.abs(wav))) + 1e-6
    wav = (wav / peak) * 0.85
    return wav.astype(np.float32)


def add_noise_snr(wav: np.ndarray, snr_db: float, rng_np: np.random.Generator) -> np.ndarray:
    sig_pow = float(np.mean(wav ** 2)) + 1e-10
    noise_pow = sig_pow / (10.0 ** (snr_db / 10.0))
    noise = rng_np.normal(0.0, math.sqrt(noise_pow), size=wav.shape).astype(np.float32)
    return np.clip(wav + noise, -1.0, 1.0)


def wav_to_logspec_batch(wavs: torch.Tensor) -> torch.Tensor:
    """(B, 5120) -> (B, 129, 32) normalized log1p STFT magnitude."""
    win = torch.hann_window(N_FFT, device=wavs.device)
    stft = torch.stft(wavs, n_fft=N_FFT, hop_length=HOP_LEN, win_length=N_FFT, window=win, return_complex=True, center=True)
    mag = stft.abs()[:, :, :N_FRAMES]  # (B, 129, 32)
    log_mag = torch.log1p(mag * 3.0) / 4.2
    return log_mag


def logspec_to_wav_griffin_lim(log_spec_fx32: np.ndarray, n_iter: int = 40) -> np.ndarray:
    """(129, 32) normalized log-spec -> crisp playable 8kHz waveform via Griffin-Lim phase reconstruction."""
    mag = np.expm1(np.clip(log_spec_fx32, 0.0, 1.5) * 4.2) / 3.0
    mag_t = torch.from_numpy(mag.astype(np.float32))
    mag_pad = F.pad(mag_t, (0, 1), mode="replicate")  # (129, 33)
    win = torch.hann_window(N_FFT)
    torch.manual_seed(0)
    angles = torch.rand_like(mag_pad) * (2.0 * math.pi)
    spec = mag_pad * torch.exp(1j * angles)
    for _ in range(n_iter):
        wav = torch.istft(spec, n_fft=N_FFT, hop_length=HOP_LEN, win_length=N_FFT, window=win, length=N_SAMPLES, center=True)
        est = torch.stft(wav, n_fft=N_FFT, hop_length=HOP_LEN, win_length=N_FFT, window=win, return_complex=True, center=True)
        spec = mag_pad * torch.exp(1j * torch.angle(est))
    wav_np = torch.istft(spec, n_fft=N_FFT, hop_length=HOP_LEN, win_length=N_FFT, window=win, length=N_SAMPLES, center=True).numpy()
    peak = float(np.max(np.abs(wav_np))) + 1e-6
    return np.clip(wav_np / peak * 0.85, -1.0, 1.0).astype(np.float32)


def save_wav_16bit(path: Path, wav_f32: np.ndarray, sr: int = SR):
    pcm = (np.clip(wav_f32, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


# ============================================================
# 2. 自作 Residual Vector Quantization (RVQ) オーディオコーデック
#    （SoundStream / EnCodec 方式：EMAコードブック更新＋死コード自動蘇生）
# ============================================================
class VectorQuantizerEMA(nn.Module):
    def __init__(self, n_codes: int = 64, dim: int = 64, decay: float = 0.95, commit_w: float = 0.25):
        super().__init__()
        self.n_codes = n_codes
        self.dim = dim
        self.decay = decay
        self.commit_w = commit_w
        self.register_buffer("embed", torch.randn(n_codes, dim) * 0.2)
        self.register_buffer("cluster_size", torch.ones(n_codes))
        self.register_buffer("embed_avg", self.embed.clone())

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # z: (B, T, D)
        B, T, D = z.shape
        flat = z.reshape(-1, D)
        # L2 distances to codebook
        dist = (
            flat.pow(2).sum(dim=1, keepdim=True)
            - 2.0 * flat @ self.embed.t()
            + self.embed.pow(2).sum(dim=1).unsqueeze(0)
        )
        codes = dist.argmin(dim=1)  # (B*T,)
        z_q = F.embedding(codes, self.embed)

        if self.training:
            one_hot = F.one_hot(codes, self.n_codes).float()
            new_size = one_hot.sum(dim=0)
            new_avg = one_hot.t() @ flat
            self.cluster_size.mul_(self.decay).add_(new_size, alpha=1.0 - self.decay)
            self.embed_avg.mul_(self.decay).add_(new_avg, alpha=1.0 - self.decay)
            # Laplace smoothing
            n_tot = self.cluster_size.sum()
            smoothed = (self.cluster_size + 1e-4) / (n_tot + self.n_codes * 1e-4) * n_tot
            self.embed.copy_(self.embed_avg / smoothed.unsqueeze(1))
            # Dead code restart (SoundStream / EnCodec trick!)
            dead = self.cluster_size < 0.35
            if dead.any():
                n_dead = int(dead.sum().item())
                rand_idx = torch.randint(0, flat.size(0), (n_dead,), device=z.device)
                self.embed[dead] = flat[rand_idx].detach()
                self.embed_avg[dead] = flat[rand_idx].detach()
                self.cluster_size[dead] = 1.0

        commit_loss = self.commit_w * F.mse_loss(z_q.detach(), flat)
        # Straight-through estimator
        z_q_st = flat + (z_q - flat).detach()
        return z_q_st.view(B, T, D), codes.view(B, T), commit_loss

    def decode_codes(self, codes: torch.Tensor) -> torch.Tensor:
        return F.embedding(codes, self.embed)


class ResidualVQ(nn.Module):
    def __init__(self, n_levels: int = 4, n_codes: int = 64, dim: int = 64):
        super().__init__()
        self.n_levels = n_levels
        self.n_codes = n_codes
        self.quantizers = nn.ModuleList([VectorQuantizerEMA(n_codes=n_codes, dim=dim) for _ in range(n_levels)])

    def forward(self, z: torch.Tensor):
        residual = z
        z_sum = torch.zeros_like(z)
        all_codes = []
        tot_commit = torch.tensor(0.0, device=z.device)
        for q in self.quantizers:
            zq, codes, closs = q(residual)
            z_sum = z_sum + zq
            residual = residual - zq.detach()
            all_codes.append(codes)
            tot_commit = tot_commit + closs
        return z_sum, torch.stack(all_codes, dim=-1), tot_commit  # codes: (B, T, n_levels)

    def decode_codes(self, codes: torch.Tensor) -> torch.Tensor:
        # codes: (B, T, n_levels)
        z_sum = 0.0
        for l, q in enumerate(self.quantizers):
            z_sum = z_sum + q.decode_codes(codes[:, :, l])
        return z_sum


class MiniAudioRVQCodec(nn.Module):
    """
    65×32 Log-Spec <-> 16フレーム × n_levels 離散RVQ音声トークン（時間2倍圧縮・高忠実度復元）。
    """

    def __init__(self, n_levels: int = 4, n_codes: int = 64, latent_dim: int = 64):
        super().__init__()
        self.n_levels = n_levels
        self.n_codes = n_codes
        self.latent_dim = latent_dim
        self.enc = nn.Sequential(
            nn.Conv1d(FREQ_BINS, 128, kernel_size=3, stride=1, padding=1),
            nn.SiLU(),
            nn.Conv1d(128, 128, kernel_size=4, stride=2, padding=1),  # 32 -> 16 frames
            nn.SiLU(),
            nn.Conv1d(128, latent_dim, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, latent_dim),
        )
        self.rvq = ResidualVQ(n_levels=n_levels, n_codes=n_codes, dim=latent_dim)
        self.dec = nn.Sequential(
            nn.Conv1d(latent_dim, 128, kernel_size=3, stride=1, padding=1),
            nn.SiLU(),
            nn.ConvTranspose1d(128, 128, kernel_size=4, stride=2, padding=1),  # 16 -> 32 frames
            nn.SiLU(),
            nn.Conv1d(128, FREQ_BINS, kernel_size=3, stride=1, padding=1),
            nn.Softplus(),
        )

    def encode(self, spec: torch.Tensor):
        h = self.enc(spec).transpose(1, 2)  # (B, 16, D)
        z_q, codes, closs = self.rvq(h)
        return z_q, codes, closs

    def decode_codes(self, codes: torch.Tensor) -> torch.Tensor:
        z_q = self.rvq.decode_codes(codes)  # (B, 16, D)
        return self.dec(z_q.transpose(1, 2))  # (B, 65, 32)

    def forward(self, spec: torch.Tensor):
        z_q, codes, closs = self.encode(spec)
        rec = self.dec(z_q.transpose(1, 2))
        return rec, codes, closs


# ============================================================
# 3. 聴く AI（Audio -> Text 多属性認識 Transformer：連続 vs RVQ離散トークン）
# ============================================================
class AudioUnderstandingTransformer(nn.Module):
    """音声表現（連続スペクトル or RVQ離散トークン列）から (単語8種, 声質3種, 抑揚3種) を同時認識。"""

    def __init__(self, use_rvq_tokens: bool, n_levels: int = 4, n_codes: int = 64, d_model: int = 160, n_head: int = 4, n_layer: int = 3):
        super().__init__()
        self.use_rvq_tokens = use_rvq_tokens
        self.n_levels = n_levels
        if use_rvq_tokens:
            # Sum of level-specific RVQ token embeddings per time frame (EnCodec / Moshi style!)
            self.code_embs = nn.ModuleList([nn.Embedding(n_codes, d_model) for _ in range(n_levels)])
            self.pos_emb = nn.Parameter(torch.randn(1, 16, d_model) * 0.02)
        else:
            self.in_proj = nn.Linear(FREQ_BINS, d_model)
            self.pos_emb = nn.Parameter(torch.randn(1, N_FRAMES, d_model) * 0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_head, dim_feedforward=d_model * 3, dropout=0.05, activation="gelu", batch_first=True, norm_first=True
        )
        self.tr = nn.TransformerEncoder(layer, num_layers=n_layer, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.word_head = nn.Linear(d_model, len(WORDS))
        self.voice_head = nn.Linear(d_model, len(VOICES))
        self.int_head = nn.Linear(d_model, len(INTONATIONS))

    def forward(self, x: torch.Tensor):
        if self.use_rvq_tokens:
            # x: (B, 16, n_levels) long
            h = self.pos_emb[:, : x.size(1), :].expand(x.size(0), -1, -1).clone()
            for l in range(self.n_levels):
                h = h + self.code_embs[l](x[:, :, l])
        else:
            # x: (B, 65, 32) float
            h = self.in_proj(x.transpose(1, 2)) + self.pos_emb[:, : x.size(2), :]
        h = self.norm(self.tr(h)).mean(dim=1)
        return self.word_head(h), self.voice_head(h), self.int_head(h)


# ============================================================
# 4. 話す AI（Text -> RVQ Audio Tokens 自己回帰マルチコードブック Transformer）
#    テキスト条件 (単語, 声質, 抑揚) -> 16フレーム × 4階層 RVQ トークン列を自己回帰生成！
# ============================================================
class TextToAudioRVQTransformer(nn.Module):
    """
    MusicGen / Moshi 方式の階層的音声トークン生成 Transformer:
      - プレフィックス: [word_emb, voice_emb, int_emb] (3テキスト条件トークン)
      - 自己回帰生成: 時刻 t=0..15 ごとに 4層 (L0粗->L3細) の RVQ トークンを順次予測（計64離散音声トークン）
    """

    def __init__(self, n_levels: int = 4, n_codes: int = 64, d_model: int = 192, n_head: int = 6, n_layer: int = 4):
        super().__init__()
        self.n_levels = n_levels
        self.n_codes = n_codes
        # Unified token vocab: [BOS_AUDIO=0] + level-offset audio tokens (1 .. n_levels*n_codes)
        self.bos_id = 0
        self.audio_vocab = 1 + n_levels * n_codes
        self.seq_len = 16 * n_levels  # 64 flattened coarse-to-fine audio tokens

        self.word_emb = nn.Embedding(len(WORDS), d_model)
        self.voice_emb = nn.Embedding(len(VOICES), d_model)
        self.int_emb = nn.Embedding(len(INTONATIONS), d_model)
        self.tok_emb = nn.Embedding(self.audio_vocab, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 3 + self.seq_len, d_model) * 0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_head, dim_feedforward=d_model * 3, dropout=0.05, activation="gelu", batch_first=True, norm_first=True
        )
        self.tr = nn.TransformerEncoder(layer, num_layers=n_layer, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, self.audio_vocab)

    def codes_to_flat_ids(self, codes: torch.Tensor) -> torch.Tensor:
        # codes: (B, 16, n_levels) -> (B, 64) offset by level so each RVQ level has distinct token IDs!
        B, T, L = codes.shape
        offsets = torch.arange(L, device=codes.device).view(1, 1, L) * self.n_codes + 1
        return (codes + offsets).reshape(B, T * L)

    def flat_ids_to_codes(self, flat_ids: torch.Tensor) -> torch.Tensor:
        # flat_ids: (B, 64) -> (B, 16, n_levels)
        B = flat_ids.size(0)
        x = flat_ids.view(B, 16, self.n_levels)
        offsets = torch.arange(self.n_levels, device=flat_ids.device).view(1, 1, self.n_levels) * self.n_codes + 1
        return (x - offsets).clamp(0, self.n_codes - 1)

    def forward(self, word_id: torch.Tensor, voice_id: torch.Tensor, int_id: torch.Tensor, audio_in_ids: torch.Tensor):
        B, S = audio_in_ids.shape
        cond = torch.stack([self.word_emb(word_id), self.voice_emb(voice_id), self.int_emb(int_id)], dim=1)  # (B, 3, D)
        aud = self.tok_emb(audio_in_ids)  # (B, S, D)
        h = torch.cat([cond, aud], dim=1) + self.pos_emb[:, : 3 + S, :]
        T_tot = 3 + S
        mask = torch.triu(torch.ones(T_tot, T_tot, device=h.device, dtype=torch.bool), diagonal=1)
        h = self.norm(self.tr(h, mask=mask))
        # Predict next audio token at positions 3 .. 3+S-1
        return self.head(h[:, 3:, :])

    @torch.no_grad()
    def generate_codes(self, word_id: torch.Tensor, voice_id: torch.Tensor, int_id: torch.Tensor) -> torch.Tensor:
        self.eval()
        B = word_id.size(0)
        device = word_id.device
        cur = torch.full((B, 1), self.bos_id, dtype=torch.long, device=device)
        out_ids = []
        for step in range(self.seq_len):
            level = step % self.n_levels
            lo = 1 + level * self.n_codes
            hi = lo + self.n_codes
            logits = self.forward(word_id, voice_id, int_id, cur)[:, -1, :]
            # Constrain to valid codebook range for current RVQ level
            valid_logits = logits[:, lo:hi]
            nxt = valid_logits.argmax(dim=-1) + lo
            out_ids.append(nxt)
            if step < self.seq_len - 1:
                cur = torch.cat([cur, nxt.unsqueeze(1)], dim=1)
        flat = torch.stack(out_ids, dim=1)  # (B, 64)
        return self.flat_ids_to_codes(flat)


# ============================================================
# 5. データ構築 ＆ 学習・評価パイプライン
# ============================================================
def build_audio_corpus(n_train: int = 2800, n_test: int = 540, n_zeroshot: int = 120):
    rng_tr = random.Random(42)
    rng_te = random.Random(9999)
    rng_zs = random.Random(2026)

    seen_combos = [
        (w, v, it)
        for w in range(len(WORDS))
        for v in range(len(VOICES))
        for it in range(len(INTONATIONS))
        if (w, v, it) not in HELD_OUT_AUDIO
    ]
    held_combos = sorted(list(HELD_OUT_AUDIO))

    def make_split(combos, n_samples, rng):
        wavs = np.zeros((n_samples, N_SAMPLES), dtype=np.float32)
        labels = np.zeros((n_samples, 3), dtype=np.int64)
        for i in range(n_samples):
            w, v, it = combos[i % len(combos)] if i < len(combos) else rng.choice(combos)
            wavs[i] = synthesize_japanese_speech(w, v, it, rng, jitter=True)
            labels[i] = (w, v, it)
        return wavs, labels

    tr_w, tr_y = make_split(seen_combos, n_train, rng_tr)
    te_w, te_y = make_split(seen_combos, n_test, rng_te)
    zs_w, zs_y = make_split(held_combos, n_zeroshot, rng_zs)
    return (tr_w, tr_y), (te_w, te_y), (zs_w, zs_y)


def train_rvq_codec(
    tr_specs_clean: torch.Tensor,
    tr_specs_noisy: torch.Tensor,
    te_specs: torch.Tensor,
    n_levels: int,
    device: str,
    steps: int = 1600,
    n_codes: int = 96,
) -> tuple[MiniAudioRVQCodec, dict]:
    torch.manual_seed(42 + n_levels)
    codec = MiniAudioRVQCodec(n_levels=n_levels, n_codes=n_codes, latent_dim=64).to(device)
    opt = torch.optim.AdamW(codec.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    N = tr_specs_clean.size(0)
    t0 = time.perf_counter()

    for _ in range(1, steps + 1):
        codec.train()
        idx = torch.randint(0, N, (64,), device=device)
        # Denoising RVQ training: 65% clean -> clean, 35% noisy -> clean (makes discrete audio tokens noise-robust!)
        use_noisy = (torch.rand(64, 1, 1, device=device) < 0.35)
        xb_in = torch.where(use_noisy, tr_specs_noisy[idx], tr_specs_clean[idx])
        xb_tgt = tr_specs_clean[idx]
        rec, _, closs = codec(xb_in)
        loss = F.l1_loss(rec, xb_tgt) + 0.6 * F.mse_loss(rec, xb_tgt) + closs
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

    codec.eval()
    with torch.no_grad():
        rec_te, codes_te, _ = codec(te_specs)
        l1 = float(F.l1_loss(rec_te, te_specs).item())
        mse = float(F.mse_loss(rec_te, te_specs).item())
        sig_pow = float(te_specs.pow(2).mean().item())
        snr_db = round(10.0 * math.log10(sig_pow / max(mse, 1e-10)), 2)
        used_pcts = []
        for l in range(n_levels):
            uniq = torch.unique(codes_te[:, :, l]).numel()
            used_pcts.append(100.0 * uniq / float(n_codes))
        util_pct = round(sum(used_pcts) / len(used_pcts), 1)
        bits_per_code = math.log2(n_codes)
        bitrate_kbps = round((16 * n_levels * bits_per_code) / 0.64 / 1000.0, 2)

    met = {
        "n_levels": n_levels,
        "n_codes": n_codes,
        "bitrate_kbps": bitrate_kbps,
        "val_l1": round(l1, 4),
        "val_snr_db": snr_db,
        "codebook_util_pct": util_pct,
        "params": sum(p.numel() for p in codec.parameters()),
        "sec": round(time.perf_counter() - t0, 1),
    }
    print(
        f"   🎵 [RVQ {n_levels}層 | {bitrate_kbps:4.2f} kbps] Val L1:{l1:.4f} | Spec SNR:{snr_db:5.2f} dB | "
        f"Codebook利用率:{util_pct:5.1f}% ({met['sec']}s)",
        flush=True,
    )
    return codec, met


def train_asr_model(
    codec: MiniAudioRVQCodec,
    tr_wavs: np.ndarray,
    tr_y: np.ndarray,
    use_rvq: bool,
    device: str,
    steps: int = 800,
) -> tuple[AudioUnderstandingTransformer, float]:
    """ノイズ拡張（50% Clean / 50% SNR 3..15dB）付きで聴くAIを学習。"""
    torch.manual_seed(100 if use_rvq else 200)
    asr = AudioUnderstandingTransformer(use_rvq_tokens=use_rvq, n_levels=codec.n_levels, n_codes=codec.n_codes).to(device)
    opt = torch.optim.AdamW(asr.parameters(), lr=1.5e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=8e-5)

    # Pre-build clean + noisy augmentation pool on GPU for ultra-fast training
    rng_np = np.random.default_rng(42)
    aug_wavs = np.empty_like(tr_wavs)
    for i in range(len(tr_wavs)):
        if i % 2 == 0:
            aug_wavs[i] = tr_wavs[i]
        else:
            aug_wavs[i] = add_noise_snr(tr_wavs[i], float(rng_np.uniform(2.0, 14.0)), rng_np)

    specs_gpu = wav_to_logspec_batch(torch.from_numpy(aug_wavs).to(device))
    if use_rvq:
        with torch.no_grad():
            codes_list = []
            for s0 in range(0, specs_gpu.size(0), 256):
                _, c, _ = codec.encode(specs_gpu[s0 : s0 + 256])
                codes_list.append(c)
            x_gpu = torch.cat(codes_list, dim=0)
    else:
        x_gpu = specs_gpu

    y_gpu = torch.from_numpy(tr_y).to(device)
    N = x_gpu.size(0)
    t0 = time.perf_counter()

    for _ in range(1, steps + 1):
        asr.train()
        idx = torch.randint(0, N, (64,), device=device)
        lw, lv, li = asr(x_gpu[idx])
        yb = y_gpu[idx]
        loss = F.cross_entropy(lw, yb[:, 0]) + F.cross_entropy(lv, yb[:, 1]) + F.cross_entropy(li, yb[:, 2])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

    return asr.eval(), round(time.perf_counter() - t0, 1)


@torch.no_grad()
def eval_asr_noise_sweep(asr: AudioUnderstandingTransformer, codec: MiniAudioRVQCodec, te_wavs: np.ndarray, te_y: np.ndarray, device: str) -> dict:
    rng_np = np.random.default_rng(777)
    out = {}
    for cond_name, snr in [("clean", None), ("snr_10db", 10.0), ("snr_5db", 5.0), ("snr_0db", 0.0)]:
        if snr is None:
            w_in = te_wavs
        else:
            w_in = np.stack([add_noise_snr(w, snr, rng_np) for w in te_wavs], axis=0)
        specs = wav_to_logspec_batch(torch.from_numpy(w_in).to(device))
        if asr.use_rvq_tokens:
            _, x_in, _ = codec.encode(specs)
        else:
            x_in = specs
        lw, lv, li = asr(x_in)
        pw = lw.argmax(dim=-1).cpu().numpy()
        pv = lv.argmax(dim=-1).cpu().numpy()
        pi = li.argmax(dim=-1).cpu().numpy()
        w_acc = round(100.0 * float((pw == te_y[:, 0]).mean()), 1)
        v_acc = round(100.0 * float((pv == te_y[:, 1]).mean()), 1)
        i_acc = round(100.0 * float((pi == te_y[:, 2]).mean()), 1)
        all_acc = round(100.0 * float(((pw == te_y[:, 0]) & (pv == te_y[:, 1]) & (pi == te_y[:, 2])).mean()), 1)
        out[cond_name] = {"word_acc": w_acc, "voice_acc": v_acc, "int_acc": i_acc, "exact_all_acc": all_acc}
    return out


def train_tts_model(codec: MiniAudioRVQCodec, tr_specs: torch.Tensor, tr_y: np.ndarray, device: str, steps: int = 1600) -> tuple[TextToAudioRVQTransformer, float]:
    torch.manual_seed(42)
    tts = TextToAudioRVQTransformer(n_levels=codec.n_levels, n_codes=codec.n_codes, d_model=192, n_head=6, n_layer=4).to(device)
    opt = torch.optim.AdamW(tts.parameters(), lr=1.5e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=8e-5)

    with torch.no_grad():
        codes_list = []
        for s0 in range(0, tr_specs.size(0), 256):
            _, c, _ = codec.encode(tr_specs[s0 : s0 + 256])
            codes_list.append(c)
        tr_codes = torch.cat(codes_list, dim=0)  # (N, 16, 4)

    tr_flat = tts.codes_to_flat_ids(tr_codes)  # (N, 64)
    y_gpu = torch.from_numpy(tr_y).to(device)
    N = tr_flat.size(0)
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        tts.train()
        idx = torch.randint(0, N, (64,), device=device)
        yb = y_gpu[idx]
        tgt = tr_flat[idx]
        bos = torch.full((64, 1), tts.bos_id, dtype=torch.long, device=device)
        inp = torch.cat([bos, tgt[:, :-1]], dim=1)
        logits = tts(yb[:, 0], yb[:, 1], yb[:, 2], inp)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(tts.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 400 == 0 or step == steps:
            print(f"   🗣️  [TTS RVQ-LM] Step {step:4d}/{steps} | Token CE Loss: {loss.item():.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    return tts.eval(), round(time.perf_counter() - t0, 1)


@torch.no_grad()
def eval_tts_closed_loop(
    tts: TextToAudioRVQTransformer,
    codec: MiniAudioRVQCodec,
    asr_cont: AudioUnderstandingTransformer,
    asr_rvq: AudioUnderstandingTransformer,
    combos: list[tuple[int, int, int]],
    device: str,
) -> tuple[dict, np.ndarray]:
    y_t = torch.tensor(combos, dtype=torch.long, device=device)
    gen_codes = tts.generate_codes(y_t[:, 0], y_t[:, 1], y_t[:, 2])  # (M, 16, 4)
    gen_specs = codec.decode_codes(gen_codes)  # (M, 65, 32)

    # Judge with BOTH frozen continuous-spectrum ASR AND frozen RVQ-token ASR (closed-loop verification!)
    def judge(asr_m, x_in):
        lw, lv, li = asr_m(x_in)
        pw = lw.argmax(dim=-1).cpu().numpy()
        pv = lv.argmax(dim=-1).cpu().numpy()
        pi = li.argmax(dim=-1).cpu().numpy()
        yt = np.array(combos)
        return {
            "word_acc": round(100.0 * float((pw == yt[:, 0]).mean()), 1),
            "voice_acc": round(100.0 * float((pv == yt[:, 1]).mean()), 1),
            "int_acc": round(100.0 * float((pi == yt[:, 2]).mean()), 1),
            "exact_all_acc": round(100.0 * float(((pw == yt[:, 0]) & (pv == yt[:, 1]) & (pi == yt[:, 2])).mean()), 1),
        }

    # Re-encode decoded spec through RVQ for realistic round-trip check
    _, re_codes, _ = codec.encode(gen_specs)
    res_cont = judge(asr_cont, gen_specs)
    res_rvq = judge(asr_rvq, re_codes)
    return {"by_cont_asr": res_cont, "by_rvq_asr": res_rvq}, gen_specs.cpu().numpy()


def main():
    base_dir = Path(__file__).parent
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    torch.manual_seed(42)
    random.seed(42)

    print("=" * 102)
    print("🔊 実験R：ミニ音声マルチモーダル AI「Mini-Audio」（RVQ 音声トークン化 ＋ 聴く＆鳴らす）")
    print(f"   対象: 8kHz 日本語フォルマント音声（8単語×3声質×3抑揚=72組合せ） | デバイス: {device.upper()} ({gpu_name})")
    print("=" * 102, flush=True)

    # 1. Corpus synthesis
    t0 = time.perf_counter()
    (tr_w, tr_y), (te_w, te_y), (zs_w, zs_y) = build_audio_corpus(n_train=3200, n_test=540, n_zeroshot=120)
    rng_n = np.random.default_rng(123)
    tr_w_noisy = np.stack([add_noise_snr(w, float(rng_n.uniform(1.0, 12.0)), rng_n) for w in tr_w], axis=0)
    tr_specs = wav_to_logspec_batch(torch.from_numpy(tr_w).to(device))
    tr_specs_noisy = wav_to_logspec_batch(torch.from_numpy(tr_w_noisy).to(device))
    te_specs = wav_to_logspec_batch(torch.from_numpy(te_w).to(device))
    print(f"🎙️  [Phase 1] 音声コーパス合成完了 ({time.perf_counter()-t0:.1f}s) | 学習:{len(tr_w)}件 / 未知評価:{len(te_w)}件 / Zero-Shot除外:{len(zs_w)}件", flush=True)

    # 2. RVQ Rate-Distortion Ablation (1L vs 2L vs 4L vs 8L)
    print("\n🎵 [Phase 2] デノイジング RVQ オーディオコーデック階層数アブレーション (1層 vs 2層 vs 4層 vs 8層)...", flush=True)
    rvq_ablation = []
    codec_4l = None
    for nl in (1, 2, 4, 8):
        c, m = train_rvq_codec(tr_specs, tr_specs_noisy, te_specs, n_levels=nl, device=device, steps=1600, n_codes=96)
        rvq_ablation.append(m)
        if nl == 4:
            codec_4l = c
    assert codec_4l is not None

    # 3. Audio -> Text Understanding (Continuous Spec vs 4-Level RVQ Discrete Tokens) + Noise Robustness
    print("\n👂 [Phase 3] 聴くAI（連続スペクトル vs 4層RVQ離散トークン）耐雑音比較...", flush=True)
    asr_cont, t_asr_c = train_asr_model(codec_4l, tr_w, tr_y, use_rvq=False, device=device, steps=1000)
    asr_rvq, t_asr_r = train_asr_model(codec_4l, tr_w, tr_y, use_rvq=True, device=device, steps=1000)
    eval_cont = eval_asr_noise_sweep(asr_cont, codec_4l, te_w, te_y, device)
    eval_rvq = eval_asr_noise_sweep(asr_rvq, codec_4l, te_w, te_y, device)
    print(f"   [連続Spec ASR] Clean:{eval_cont['clean']['exact_all_acc']}% | 10dB:{eval_cont['snr_10db']['exact_all_acc']}% | 5dB:{eval_cont['snr_5db']['exact_all_acc']}% | 0dB:{eval_cont['snr_0db']['exact_all_acc']}%")
    print(f"   [RVQ離散  ASR] Clean:{eval_rvq['clean']['exact_all_acc']}% | 10dB:{eval_rvq['snr_10db']['exact_all_acc']}% | 5dB:{eval_rvq['snr_5db']['exact_all_acc']}% | 0dB:{eval_rvq['snr_0db']['exact_all_acc']}%", flush=True)

    # Also test ASR Zero-Shot on held-out 4 combinations (never seen together!)
    eval_rvq_zs = eval_asr_noise_sweep(asr_rvq, codec_4l, zs_w, zs_y, device)["clean"]
    print(f"   [RVQ離散  ASR Zero-Shot未知組合せ4種] 単語:{eval_rvq_zs['word_acc']}% 声質:{eval_rvq_zs['voice_acc']}% 抑揚:{eval_rvq_zs['int_acc']}% 全一致:{eval_rvq_zs['exact_all_acc']}%", flush=True)

    # 4. Text -> Audio TTS Autoregressive RVQ LM + Closed-Loop Verification + Zero-Shot TTS!
    print("\n🗣️  [Phase 4] 話すAI（Text -> 4層RVQ離散音声トークン自己回帰生成 ＆ 閉ループ検証）...", flush=True)
    tts, t_tts = train_tts_model(codec_4l, tr_specs, tr_y, device=device, steps=2200)

    seen_combos = [
        (w, v, it)
        for w in range(len(WORDS))
        for v in range(len(VOICES))
        for it in range(len(INTONATIONS))
        if (w, v, it) not in HELD_OUT_AUDIO
    ]
    held_combos = sorted(list(HELD_OUT_AUDIO))

    tts_seen_res, tts_seen_specs = eval_tts_closed_loop(tts, codec_4l, asr_cont, asr_rvq, seen_combos, device)
    tts_zs_res, tts_zs_specs = eval_tts_closed_loop(tts, codec_4l, asr_cont, asr_rvq, held_combos, device)

    print(f"   ✅ [TTS 既知68組合せ 閉ループ判定] 連続ASR全一致:{tts_seen_res['by_cont_asr']['exact_all_acc']}% (単語{tts_seen_res['by_cont_asr']['word_acc']}% / 声質{tts_seen_res['by_cont_asr']['voice_acc']}% / 抑揚{tts_seen_res['by_cont_asr']['int_acc']}%)")
    print(f"   🌟 [TTS Zero-Shot未知4組合せ 閉ループ] 連続ASR全一致:{tts_zs_res['by_cont_asr']['exact_all_acc']}% (単語{tts_zs_res['by_cont_asr']['word_acc']}% / 声質{tts_zs_res['by_cont_asr']['voice_acc']}% / 抑揚{tts_zs_res['by_cont_asr']['int_acc']}%)", flush=True)

    # 5. Save real playable WAV samples + gallery specs for Figure 18!
    wav_dir = base_dir / "audio_samples"
    wav_dir.mkdir(exist_ok=True)
    # Real vs RVQ-4L Reconstructed vs TTS-Generated (Seen + Zero-Shot)
    rng_fix = random.Random(0)
    ref_real_wav = synthesize_japanese_speech(0, 2, 1, rng_fix, jitter=False)  # Zero-Shot (あおい, 高い声, 上昇)
    ref_real_spec = wav_to_logspec_batch(torch.from_numpy(ref_real_wav).unsqueeze(0).to(device))
    with torch.no_grad():
        ref_rvq_spec, _, _ = codec_4l(ref_real_spec)
    ref_rvq_spec_np = ref_rvq_spec[0].cpu().numpy()
    ref_rvq_wav = logspec_to_wav_griffin_lim(ref_rvq_spec_np)
    zs_tts_wav = logspec_to_wav_griffin_lim(tts_zs_specs[0])  # TTS Zero-Shot (あおい, 高い声, 上昇)!
    seen_tts_wav = logspec_to_wav_griffin_lim(tts_seen_specs[0])  # TTS Seen (あおい, 低い声, 平坦)

    save_wav_16bit(wav_dir / "real_zeroshot_aoi_high_rise.wav", ref_real_wav)
    save_wav_16bit(wav_dir / "rvq4l_reconstructed_aoi_high_rise.wav", ref_rvq_wav)
    save_wav_16bit(wav_dir / "tts_zeroshot_aoi_high_rise.wav", zs_tts_wav)
    save_wav_16bit(wav_dir / "tts_seen_aoi_low_flat.wav", seen_tts_wav)

    np.savez_compressed(
        base_dir / "mini_audio_gallery.npz",
        real_spec=ref_real_spec[0].cpu().numpy(),
        rvq_spec=ref_rvq_spec_np,
        tts_zs_spec=tts_zs_specs[0],
        tts_seen_spec=tts_seen_specs[0],
        real_wav=ref_real_wav,
        rvq_wav=ref_rvq_wav,
        tts_zs_wav=zs_tts_wav,
    )

    total_params = (
        sum(p.numel() for p in codec_4l.parameters())
        + sum(p.numel() for p in asr_rvq.parameters())
        + sum(p.numel() for p in tts.parameters())
    )
    ckpt_path = base_dir / "mini_audio_rvq_2m.pt"
    torch.save(
        {
            "words": WORD_NAMES,
            "voices": VOICE_NAMES,
            "intonations": INT_NAMES,
            "codec_4l_state": {k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in codec_4l.state_dict().items()},
            "asr_rvq_state": {k: v.half().cpu() for k, v in asr_rvq.state_dict().items()},
            "tts_state": {k: v.half().cpu() for k, v in tts.state_dict().items()},
        },
        ckpt_path,
    )

    results = {
        "experiment": "Experiment R: Mini-Audio Multimodal AI (From-Scratch RVQ Audio Codec + Noise-Robust ASR + Controllable TTS & Zero-Shot Composition)",
        "device": gpu_name,
        "sample_rate": SR,
        "n_samples": N_SAMPLES,
        "total_params": total_params,
        "component_params": {
            "codec_4l": sum(p.numel() for p in codec_4l.parameters()),
            "asr_rvq": sum(p.numel() for p in asr_rvq.parameters()),
            "tts_rvq_lm": sum(p.numel() for p in tts.parameters()),
        },
        "rvq_rate_distortion": rvq_ablation,
        "asr_noise_sweep": {
            "continuous_spec": eval_cont,
            "rvq_4l_discrete": eval_rvq,
            "rvq_4l_zeroshot_clean": eval_rvq_zs,
        },
        "tts_closed_loop": {
            "seen_68_combos": tts_seen_res,
            "zeroshot_4_combos": tts_zs_res,
        },
        "wav_samples": [
            "audio_samples/real_zeroshot_aoi_high_rise.wav",
            "audio_samples/rvq4l_reconstructed_aoi_high_rise.wav",
            "audio_samples/tts_zeroshot_aoi_high_rise.wav",
            "audio_samples/tts_seen_aoi_low_flat.wav",
        ],
    }
    res_path = base_dir / "mini_audio_results.json"
    res_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 102)
    print(f"✅ 実験R 完了！ 総パラメータ: {total_params:,} | 結果: {res_path} | 重み: {ckpt_path} ({ckpt_path.stat().st_size/1024/1024:.2f} MB)")
    print(f"🔊 実再生WAV生成完了: {wav_dir}")
    print("=" * 102, flush=True)


if __name__ == "__main__":
    main()

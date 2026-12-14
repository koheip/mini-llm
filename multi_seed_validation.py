"""
Multi-Seed Statistical Reproducibility Validation Suite (3 Independent Seeds: 42, 123, 777)

Addresses single-run variance by running 3 independent random seeds (fresh model
initialization, batch order, and noise sampling per seed) across two flagship pillars
of the mini-llm suite:
  - Track 1 (Exp A — Knowledge Distillation on Aozora Bunko Soseki):
      Fresh Teacher (5.4M) -> Student Baseline (0.27M CE) vs Student Forward-KL (T=1.0, alpha=0.5)
      Reports mean +/- std for Val PPL, Top-1 Acc, Delta-PPL, and Teacher-Student Gap Recovery %.
  - Track 2 (Exp R — Multimodal Audio RVQ Codec & Noise-Robust ASR):
      Clean-Only 4L RVQ vs Denoising 4L RVQ (35% noisy->clean) + RVQ-Token ASR
      Reports mean +/- std for Clean / 10dB / 5dB / 0dB Exact-All ASR, Spec SNR (dB), and Codebook Util %.

Outputs:
  - multi_seed_results.json
"""

import json
import math
import random
import statistics
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
import numpy as np
import torch
import torch.nn.functional as F

from distill_experiment import (
    GPTConfig,
    MiniGPT,
    split_by_chunks,
    train_distilled,
    train_standard,
)
from mini_audio_rvq import (
    AudioUnderstandingTransformer,
    MiniAudioRVQCodec,
    add_noise_snr,
    build_audio_corpus,
    wav_to_logspec_batch,
)

SEEDS = [42, 123, 777]


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def mean_std(vals: list[float], ndigits: int = 2) -> dict:
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {
        "mean": round(m, ndigits),
        "std": round(s, ndigits),
        "min": round(min(vals), ndigits),
        "max": round(max(vals), ndigits),
        "values": [round(v, ndigits) for v in vals],
    }


def run_track1_distillation(base_dir: Path, device: str) -> dict:
    print("\n" + "=" * 88)
    print("Track 1: Experiment A — White-Box Knowledge Distillation (3 Independent Seeds)")
    print("=" * 88, flush=True)

    text = (base_dir / "aozora_corpus.txt").read_text(encoding="utf-8")
    chars = sorted(list(set(text)))
    vocab_size = len(chars)
    stoi = {ch: i for i, ch in enumerate(chars)}
    encode = lambda s: [stoi[c] for c in s if c in stoi]

    train_text, val_text = split_by_chunks(text, val_ratio=0.1, chunk_len=2500)
    train_data = torch.tensor(encode(train_text), dtype=torch.long, device=device)
    val_data = torch.tensor(encode(val_text), dtype=torch.long, device=device)

    block_size = 128
    batch_size = 64
    teacher_cfg = GPTConfig(vocab_size=vocab_size, block_size=block_size, n_embd=256, n_head=8, n_layer=6, dropout=0.2)
    student_cfg = GPTConfig(vocab_size=vocab_size, block_size=block_size, n_embd=64, n_head=4, n_layer=2, dropout=0.05)

    per_seed = []
    for seed in SEEDS:
        print(f"\n--- [Track 1 | Seed {seed}] ---", flush=True)
        seed_everything(seed)
        teacher = MiniGPT(teacher_cfg).to(device)
        t_met, _ = train_standard(
            teacher, train_data, val_data, device,
            steps=2400, batch_size=batch_size, lr=2e-3, weight_decay=0.1,
            label=f"T-s{seed}",
        )

        # Identical initial student weights per seed for paired Baseline vs KD comparison
        seed_everything(seed + 1000)
        s_base = MiniGPT(student_cfg).to(device)
        init_state = {k: v.detach().cpu().clone() for k, v in s_base.state_dict().items()}

        b_met, _ = train_standard(
            s_base, train_data, val_data, device,
            steps=1800, batch_size=batch_size, lr=3e-3, weight_decay=0.02,
            label=f"Base-s{seed}",
        )

        seed_everything(seed + 1000)
        s_kd = MiniGPT(student_cfg).to(device)
        s_kd.load_state_dict({k: v.to(device) for k, v in init_state.items()})
        k_met, _ = train_distilled(
            s_kd, teacher, train_data, val_data, device,
            steps=1800, batch_size=batch_size, lr=3e-3, weight_decay=0.02,
            temperature=1.0, alpha=0.5, mode="forward_kl",
            label=f"KD-s{seed}",
        )

        delta_ppl = round(b_met["val_ppl"] - k_met["val_ppl"], 2)
        delta_top1 = round(k_met["top1_acc"] - b_met["top1_acc"], 2)
        gap = max(b_met["val_ppl"] - t_met["val_ppl"], 1e-6)
        gap_recovery_pct = round(100.0 * delta_ppl / gap, 1)

        row = {
            "seed": seed,
            "teacher": t_met,
            "student_baseline": b_met,
            "student_kd_fwd_t1": k_met,
            "delta_ppl": delta_ppl,
            "delta_top1_pt": delta_top1,
            "gap_recovery_pct": gap_recovery_pct,
            "kd_wins": k_met["val_ppl"] < b_met["val_ppl"],
        }
        per_seed.append(row)
        print(
            f"[Seed {seed} Summary] Teacher PPL={t_met['val_ppl']:.2f} | "
            f"Baseline PPL={b_met['val_ppl']:.2f} ({b_met['top1_acc']:.2f}%) -> "
            f"KD PPL={k_met['val_ppl']:.2f} ({k_met['top1_acc']:.2f}%) | "
            f"DeltaPPL=-{delta_ppl:.2f} (Gap Recovery {gap_recovery_pct:.1f}%)",
            flush=True,
        )

    agg = {
        "teacher_val_ppl": mean_std([r["teacher"]["val_ppl"] for r in per_seed], 2),
        "teacher_top1_acc": mean_std([r["teacher"]["top1_acc"] for r in per_seed], 2),
        "baseline_val_ppl": mean_std([r["student_baseline"]["val_ppl"] for r in per_seed], 2),
        "baseline_top1_acc": mean_std([r["student_baseline"]["top1_acc"] for r in per_seed], 2),
        "kd_val_ppl": mean_std([r["student_kd_fwd_t1"]["val_ppl"] for r in per_seed], 2),
        "kd_top1_acc": mean_std([r["student_kd_fwd_t1"]["top1_acc"] for r in per_seed], 2),
        "delta_ppl_reduction": mean_std([r["delta_ppl"] for r in per_seed], 2),
        "delta_top1_pt": mean_std([r["delta_top1_pt"] for r in per_seed], 2),
        "gap_recovery_pct": mean_std([r["gap_recovery_pct"] for r in per_seed], 1),
        "kd_win_count": sum(1 for r in per_seed if r["kd_wins"]),
        "total_seeds": len(SEEDS),
    }
    return {"per_seed": per_seed, "aggregate": agg}


def train_rvq_seeded(
    tr_specs_clean: torch.Tensor,
    tr_specs_noisy: torch.Tensor,
    te_specs: torch.Tensor,
    seed: int,
    denoising: bool,
    device: str,
    steps: int = 1600,
    n_levels: int = 4,
    n_codes: int = 96,
) -> tuple[MiniAudioRVQCodec, dict]:
    seed_everything(seed)
    codec = MiniAudioRVQCodec(n_levels=n_levels, n_codes=n_codes, latent_dim=64).to(device)
    opt = torch.optim.AdamW(codec.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    N = tr_specs_clean.size(0)
    t0 = time.perf_counter()

    for _ in range(1, steps + 1):
        codec.train()
        idx = torch.randint(0, N, (64,), device=device)
        if denoising:
            use_noisy = (torch.rand(64, 1, 1, device=device) < 0.35)
            xb_in = torch.where(use_noisy, tr_specs_noisy[idx], tr_specs_clean[idx])
        else:
            xb_in = tr_specs_clean[idx]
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
        mse = float(F.mse_loss(rec_te, te_specs).item())
        sig_pow = float(te_specs.pow(2).mean().item())
        snr_db = round(10.0 * math.log10(sig_pow / max(mse, 1e-10)), 2)
        used_pcts = [100.0 * torch.unique(codes_te[:, :, l]).numel() / float(n_codes) for l in range(n_levels)]
        util_pct = round(sum(used_pcts) / len(used_pcts), 1)

    return codec, {
        "val_snr_db": snr_db,
        "codebook_util_pct": util_pct,
        "sec": round(time.perf_counter() - t0, 1),
    }


def train_and_eval_asr_seeded(
    codec: MiniAudioRVQCodec,
    tr_wavs: np.ndarray,
    tr_y: np.ndarray,
    te_wavs: np.ndarray,
    te_y: np.ndarray,
    seed: int,
    device: str,
    steps: int = 800,
) -> dict:
    seed_everything(seed + 500)
    asr = AudioUnderstandingTransformer(use_rvq_tokens=True, n_levels=codec.n_levels, n_codes=codec.n_codes).to(device)
    opt = torch.optim.AdamW(asr.parameters(), lr=1.5e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=8e-5)

    rng_np = np.random.default_rng(seed)
    aug_wavs = np.empty_like(tr_wavs)
    for i in range(len(tr_wavs)):
        if i % 2 == 0:
            aug_wavs[i] = tr_wavs[i]
        else:
            aug_wavs[i] = add_noise_snr(tr_wavs[i], float(rng_np.uniform(2.0, 14.0)), rng_np)

    specs_gpu = wav_to_logspec_batch(torch.from_numpy(aug_wavs).to(device))
    with torch.no_grad():
        codes_list = []
        for s0 in range(0, specs_gpu.size(0), 256):
            _, c, _ = codec.encode(specs_gpu[s0 : s0 + 256])
            codes_list.append(c)
        x_gpu = torch.cat(codes_list, dim=0)

    y_gpu = torch.from_numpy(tr_y).to(device)
    N = x_gpu.size(0)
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

    asr.eval()
    rng_eval = np.random.default_rng(seed + 9000)
    out = {}
    with torch.no_grad():
        for cond_name, snr in [("clean", None), ("snr_10db", 10.0), ("snr_5db", 5.0), ("snr_0db", 0.0)]:
            if snr is None:
                w_in = te_wavs
            else:
                w_in = np.stack([add_noise_snr(w, snr, rng_eval) for w in te_wavs], axis=0)
            specs = wav_to_logspec_batch(torch.from_numpy(w_in).to(device))
            _, x_in, _ = codec.encode(specs)
            lw, lv, li = asr(x_in)
            pw = lw.argmax(dim=-1).cpu().numpy()
            pv = lv.argmax(dim=-1).cpu().numpy()
            pi = li.argmax(dim=-1).cpu().numpy()
            all_acc = round(100.0 * float(((pw == te_y[:, 0]) & (pv == te_y[:, 1]) & (pi == te_y[:, 2])).mean()), 1)
            out[cond_name] = all_acc
    return out


def run_track2_audio_rvq(device: str) -> dict:
    print("\n" + "=" * 88)
    print("Track 2: Experiment R — Clean-Only 4L RVQ vs Denoising 4L RVQ (3 Independent Seeds)")
    print("=" * 88, flush=True)

    (tr_wavs, tr_y), (te_wavs, te_y), _ = build_audio_corpus(n_train=2800, n_test=540, n_zeroshot=120)
    tr_specs_clean = wav_to_logspec_batch(torch.from_numpy(tr_wavs).to(device))
    te_specs = wav_to_logspec_batch(torch.from_numpy(te_wavs).to(device))

    per_seed = []
    for seed in SEEDS:
        rng_np = np.random.default_rng(seed + 2026)
        tr_wavs_noisy = np.stack([add_noise_snr(w, float(rng_np.uniform(0.0, 12.0)), rng_np) for w in tr_wavs], axis=0)
        tr_specs_noisy = wav_to_logspec_batch(torch.from_numpy(tr_wavs_noisy).to(device))

        codec_clean, met_clean = train_rvq_seeded(tr_specs_clean, tr_specs_noisy, te_specs, seed=seed, denoising=False, device=device)
        asr_clean = train_and_eval_asr_seeded(codec_clean, tr_wavs, tr_y, te_wavs, te_y, seed=seed, device=device)

        codec_denoise, met_denoise = train_rvq_seeded(tr_specs_clean, tr_specs_noisy, te_specs, seed=seed, denoising=True, device=device)
        asr_denoise = train_and_eval_asr_seeded(codec_denoise, tr_wavs, tr_y, te_wavs, te_y, seed=seed, device=device)

        gain_0db = round(asr_denoise["snr_0db"] - asr_clean["snr_0db"], 1)
        gain_5db = round(asr_denoise["snr_5db"] - asr_clean["snr_5db"], 1)
        row = {
            "seed": seed,
            "clean_only_rvq": {**met_clean, "asr": asr_clean},
            "denoising_rvq": {**met_denoise, "asr": asr_denoise},
            "gain_0db_pt": gain_0db,
            "gain_5db_pt": gain_5db,
            "denoising_wins_0db": asr_denoise["snr_0db"] > asr_clean["snr_0db"],
        }
        per_seed.append(row)
        print(
            f"[Seed {seed} Summary] Clean-Only RVQ (0dB={asr_clean['snr_0db']:.1f}%, 5dB={asr_clean['snr_5db']:.1f}%, Clean={asr_clean['clean']:.1f}%) "
            f"-> Denoising RVQ (0dB={asr_denoise['snr_0db']:.1f}%, 5dB={asr_denoise['snr_5db']:.1f}%, Clean={asr_denoise['clean']:.1f}%) "
            f"| 0dB Gain: +{gain_0db:.1f}pt",
            flush=True,
        )

    agg = {
        "clean_only": {
            "val_snr_db": mean_std([r["clean_only_rvq"]["val_snr_db"] for r in per_seed], 2),
            "codebook_util_pct": mean_std([r["clean_only_rvq"]["codebook_util_pct"] for r in per_seed], 1),
            "asr_clean": mean_std([r["clean_only_rvq"]["asr"]["clean"] for r in per_seed], 1),
            "asr_10db": mean_std([r["clean_only_rvq"]["asr"]["snr_10db"] for r in per_seed], 1),
            "asr_5db": mean_std([r["clean_only_rvq"]["asr"]["snr_5db"] for r in per_seed], 1),
            "asr_0db": mean_std([r["clean_only_rvq"]["asr"]["snr_0db"] for r in per_seed], 1),
        },
        "denoising": {
            "val_snr_db": mean_std([r["denoising_rvq"]["val_snr_db"] for r in per_seed], 2),
            "codebook_util_pct": mean_std([r["denoising_rvq"]["codebook_util_pct"] for r in per_seed], 1),
            "asr_clean": mean_std([r["denoising_rvq"]["asr"]["clean"] for r in per_seed], 1),
            "asr_10db": mean_std([r["denoising_rvq"]["asr"]["snr_10db"] for r in per_seed], 1),
            "asr_5db": mean_std([r["denoising_rvq"]["asr"]["snr_5db"] for r in per_seed], 1),
            "asr_0db": mean_std([r["denoising_rvq"]["asr"]["snr_0db"] for r in per_seed], 1),
        },
        "gain_0db_pt": mean_std([r["gain_0db_pt"] for r in per_seed], 1),
        "gain_5db_pt": mean_std([r["gain_5db_pt"] for r in per_seed], 1),
        "denoising_win_count": sum(1 for r in per_seed if r["denoising_wins_0db"]),
        "total_seeds": len(SEEDS),
    }
    return {"per_seed": per_seed, "aggregate": agg}


def main():
    base_dir = Path(__file__).parent
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    t0 = time.perf_counter()

    print("=" * 88)
    print(f"Multi-Seed Statistical Validation Suite | Seeds={SEEDS} | Device={device.upper()} ({gpu_name})")
    print("=" * 88, flush=True)

    track1 = run_track1_distillation(base_dir, device)
    track2 = run_track2_audio_rvq(device)
    total_sec = round(time.perf_counter() - t0, 1)

    results = {
        "seeds": SEEDS,
        "device": gpu_name,
        "torch_version": torch.__version__,
        "total_time_sec": total_sec,
        "track1_distillation": track1,
        "track2_audio_rvq": track2,
    }
    out_path = base_dir / "multi_seed_results.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    t1 = track1["aggregate"]
    t2 = track2["aggregate"]
    print("\n" + "=" * 88)
    print(f"FINAL 3-SEED SUMMARY ({total_sec:.1f}s)")
    print("=" * 88)
    print(
        f"[Exp A Distillation] Win {t1['kd_win_count']}/{t1['total_seeds']} seeds | "
        f"Baseline PPL {t1['baseline_val_ppl']['mean']:.2f} +/- {t1['baseline_val_ppl']['std']:.2f} -> "
        f"KD-Fwd PPL {t1['kd_val_ppl']['mean']:.2f} +/- {t1['kd_val_ppl']['std']:.2f} "
        f"(Delta -{t1['delta_ppl_reduction']['mean']:.2f} +/- {t1['delta_ppl_reduction']['std']:.2f}, "
        f"Gap Recovery {t1['gap_recovery_pct']['mean']:.1f}% +/- {t1['gap_recovery_pct']['std']:.1f}%)"
    )
    print(
        f"[Exp R Audio RVQ]    Win {t2['denoising_win_count']}/{t2['total_seeds']} seeds | "
        f"0dB ASR: Clean-Only {t2['clean_only']['asr_0db']['mean']:.1f}% +/- {t2['clean_only']['asr_0db']['std']:.1f}% -> "
        f"Denoising {t2['denoising']['asr_0db']['mean']:.1f}% +/- {t2['denoising']['asr_0db']['std']:.1f}% "
        f"(+{t2['gain_0db_pt']['mean']:.1f} +/- {t2['gain_0db_pt']['std']:.1f} pt)"
    )
    print(f"Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()

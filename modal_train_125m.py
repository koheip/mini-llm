"""
Modal Cloud H100 / A100 Launcher for 125M Japanese Mini-Llama3 Pretraining & Real-Data Chat SFT

Run a Chinchilla-optimal 2.5B-token Japanese pretraining (FineWeb-2 `jpn_Jpan`) +
real public-dataset Chat SFT (`kunishou/databricks-dolly-15k-ja`, 15,015 pairs) on
an NVIDIA H100 80GB GPU with persistent `modal.Volume`, periodic commits, and auto-resume.

Measured H100 80GB Performance (from 125.26M canary):
  - Speed: ~237k-270k tok/s (~180+ TFLOP/s), Peak VRAM ~12-23 GB / 80 GB
  - 1.0B tokens (~1.1 hr):  ~$4.50
  - 2.5B tokens (~2.3 hr):  ~$9.00-$10.50 (exact Chinchilla-optimal 20x ratio for 125M!)
  - Real Dolly-15k-ja SFT:  ~$0.30 (~5 min)

Usage:
  # Full detached overnight run (2.5B FineWeb-2 Ja -> auto Dolly-15k-ja SFT):
  modal run --detach modal_train_125m.py --stage full

  # Inspect progress or final results cheaply on CPU:
  modal run modal_train_125m.py --stage inspect

  # Download checkpoints & metrics back to your local PC:
  modal volume get mini-llm-125m-vol runs/ja_llama3_125m_fw2 ./runs/ja_llama3_125m_fw2
"""

import json
import os
import subprocess
import threading
import time
from pathlib import Path

import modal

APP_NAME = "mini-llm-125m-ja"
VOL_NAME = "mini-llm-125m-vol"
REMOTE_CODE_DIR = "/root/mini_llm"
REMOTE_RUN_DIR = "/vol/runs/ja_llama3_125m_fw2"
REMOTE_DRY_DIR = "/vol/runs/dry_run_125m"
GPU_TYPE = os.environ.get("MODAL_GPU", "H100")
GPU_HOURLY_USD = {"H100": 3.95, "A100-80GB": 2.50, "A100": 2.10, "L40S": 1.95, "A10G": 1.10, "L4": 0.80}

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("build-essential")  # Required by torch.compile (Inductor) on H100
    .pip_install(
        "torch==2.6.0",
        "datasets>=3.0.0",
        "tokenizers>=0.20.0",
        "huggingface_hub>=0.26.0",
        "numpy>=1.26.0",
    )
    .add_local_file(
        str(Path(__file__).parent / "pretrain_125m_ddp.py"),
        remote_path=f"{REMOTE_CODE_DIR}/pretrain_125m_ddp.py",
    )
    .add_local_file(
        str(Path(__file__).parent / "sft_real_chat_eval.py"),
        remote_path=f"{REMOTE_CODE_DIR}/sft_real_chat_eval.py",
    )
)


def _run_with_periodic_commit(cmd: list[str], commit_every_sec: int = 180):
    """Run training subprocess while periodically committing Modal Volume so zero checkpoints are lost."""
    stop_evt = threading.Event()

    def _committer():
        while not stop_evt.wait(commit_every_sec):
            try:
                vol.commit()
                print("[Modal] Periodic volume commit succeeded.", flush=True)
            except Exception as e:
                print(f"[Modal] Periodic volume commit warning: {e}", flush=True)

    t = threading.Thread(target=_committer, daemon=True)
    t.start()
    try:
        print("Launching:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    finally:
        stop_evt.set()
        t.join(timeout=5)
        vol.commit()
        print("[Modal] Final volume commit succeeded.", flush=True)


@app.function(
    image=image,
    gpu=GPU_TYPE,
    timeout=60 * 20,
    volumes={"/vol": vol},
)
def run_dry_run_h100(
    dataset: str = "HuggingFaceFW/fineweb-2",
    dataset_config: str = "jpn_Jpan",
):
    """2-minute GPU canary (25 steps = 6.55M tokens) to verify throughput, VRAM, and exact 2.5B cost."""
    mbs = 32 if ("H100" in GPU_TYPE or "80GB" in GPU_TYPE) else (16 if "L40S" in GPU_TYPE else 8)
    ga = 256 // mbs
    target_tokens = 262_144 * 25
    cmd = [
        "python", "-u", f"{REMOTE_CODE_DIR}/pretrain_125m_ddp.py",
        "--out-dir", REMOTE_DRY_DIR,
        "--dataset", dataset,
        "--dataset-config", dataset_config,
        "--target-tokens", str(target_tokens),
        "--micro-batch-size", str(mbs),
        "--grad-accum", str(ga),
        "--lr", "6e-4",
        "--eval-interval", "25",
        "--eval-batches", "8",
        "--save-interval", "25",
        "--compile",
    ]
    if mbs <= 8:
        cmd.append("--grad-checkpoint")
    t0 = time.perf_counter()
    _run_with_periodic_commit(cmd, commit_every_sec=60)
    elapsed = time.perf_counter() - t0

    metrics_path = Path(REMOTE_DRY_DIR) / "metrics.jsonl"
    if metrics_path.exists():
        lines = [json.loads(l) for l in metrics_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if len(lines) >= 2:
            steady_tps = sum(r["tok_per_sec"] for r in lines[1:]) / max(1, len(lines) - 1)
            est_hours_25b = (2_500_000_000 / max(steady_tps, 1.0)) / 3600.0
            hourly = GPU_HOURLY_USD.get(GPU_TYPE, 2.50)
            est_cost_25b = est_hours_25b * hourly
            print("=" * 88)
            print(f"[Canary Summary | {GPU_TYPE}] Elapsed={elapsed:.1f}s | Steady Speed={steady_tps:,.0f} tok/s | Peak VRAM={lines[-1]['peak_vram_gb']:.2f} GB")
            print(f"[2.5B Chinchilla Projection] Est. Time={est_hours_25b:.2f} hr | Est. Modal {GPU_TYPE} Cost=~${est_cost_25b:.2f}")
            print("=" * 88, flush=True)


@app.function(
    image=image,
    gpu=GPU_TYPE,
    timeout=60 * 60 * 5,  # 5h hard cap (~$19.75 worst-case, safely inside $25 workspace budget)
    volumes={"/vol": vol},
)
def run_full_pipeline_h100(
    target_tokens: int = 2_500_000_000,
    dataset: str = "HuggingFaceFW/fineweb-2",
    dataset_config: str = "jpn_Jpan",
    lr: float = 6e-4,
    sft_epochs: int = 3,
    sft_lr: float = 1.5e-4,
):
    """End-to-end detached pipeline: Chinchilla-optimal 2.5B Pretraining -> Real Dolly-15k-ja Chat SFT."""
    vol.reload()
    mbs = 32 if ("H100" in GPU_TYPE or "80GB" in GPU_TYPE) else (16 if "L40S" in GPU_TYPE else 8)
    ga = 256 // mbs  # Exact 262,144 tokens/step

    pretrain_cmd = [
        "python", "-u", f"{REMOTE_CODE_DIR}/pretrain_125m_ddp.py",
        "--out-dir", REMOTE_RUN_DIR,
        "--dataset", dataset,
        "--dataset-config", dataset_config,
        "--target-tokens", str(target_tokens),
        "--micro-batch-size", str(mbs),
        "--grad-accum", str(ga),
        "--lr", str(lr),
        "--min-lr", "6e-5",
        "--warmup-ratio", "0.03",
        "--eval-interval", "250",
        "--eval-batches", "16",
        "--save-interval", "500",
        "--resume",
        "--compile",
    ]
    if mbs <= 8:
        pretrain_cmd.append("--grad-checkpoint")

    print("=" * 88)
    print(f"[Stage 1/2] 125.26M Pretraining ({target_tokens/1e9:.2f}B tok) on {dataset}/{dataset_config} | {GPU_TYPE}")
    print("=" * 88, flush=True)
    _run_with_periodic_commit(pretrain_cmd, commit_every_sec=180)

    ckpt_best = Path(REMOTE_RUN_DIR) / "ckpt_best.pt"
    ckpt_latest = Path(REMOTE_RUN_DIR) / "ckpt_latest.pt"
    ckpt_path = str(ckpt_best if ckpt_best.exists() else ckpt_latest)
    sft_out = f"{REMOTE_RUN_DIR}/sft_dolly_ja"

    sft_cmd = [
        "python", "-u", f"{REMOTE_CODE_DIR}/sft_real_chat_eval.py",
        "--ckpt", ckpt_path,
        "--out-dir", sft_out,
        "--epochs", str(sft_epochs),
        "--batch-size", "16",
        "--grad-accum", "2",
        "--lr", str(sft_lr),
    ]
    print("=" * 88)
    print("[Stage 2/2] Real-Data Japanese Chat SFT (kunishou/databricks-dolly-15k-ja, 15,015 pairs)")
    print("=" * 88, flush=True)
    _run_with_periodic_commit(sft_cmd, commit_every_sec=120)

    rep_path = Path(sft_out) / "sft_eval_report.json"
    if rep_path.exists():
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        print("\n" + "=" * 88)
        print("PIPELINE COMPLETE — REAL DOLLY-15K-JA EXTERNAL EVAL")
        print(f"Held-Out Assistant ValPPL: {rep['before_sft']['assistant_val_ppl']} -> {rep['after_sft']['assistant_val_ppl']}")
        for p in rep.get("freeform_probes_after", []):
            print(f"  Q: {p['prompt']}\n  A: {p['reply']}")
        print("=" * 88, flush=True)


@app.function(
    image=image,
    gpu=GPU_TYPE,
    timeout=60 * 60 * 5,
    volumes={"/vol": vol},
)
def run_pretrain_h100(
    target_tokens: int = 2_500_000_000,
    dataset: str = "HuggingFaceFW/fineweb-2",
    dataset_config: str = "jpn_Jpan",
    micro_batch_size: int = 32,
    grad_accum: int = 8,
    lr: float = 6e-4,
    use_compile: bool = True,
):
    vol.reload()
    mbs = micro_batch_size if ("H100" in GPU_TYPE or "80GB" in GPU_TYPE) else min(micro_batch_size, 8)
    ga = max(1, (micro_batch_size * grad_accum) // mbs)
    cmd = [
        "python", "-u", f"{REMOTE_CODE_DIR}/pretrain_125m_ddp.py",
        "--out-dir", REMOTE_RUN_DIR,
        "--dataset", dataset,
        "--dataset-config", dataset_config,
        "--target-tokens", str(target_tokens),
        "--micro-batch-size", str(mbs),
        "--grad-accum", str(ga),
        "--lr", str(lr),
        "--warmup-ratio", "0.03",
        "--eval-interval", "250",
        "--eval-batches", "16",
        "--save-interval", "500",
        "--resume",
    ]
    if mbs <= 8:
        cmd.append("--grad-checkpoint")
    if use_compile:
        cmd.append("--compile")

    _run_with_periodic_commit(cmd, commit_every_sec=180)
    print(f"Pretraining complete and committed to volume `{VOL_NAME}` at `{REMOTE_RUN_DIR}`.")


@app.function(
    image=image,
    gpu=GPU_TYPE,
    timeout=60 * 60 * 2,
    volumes={"/vol": vol},
)
def run_sft_h100(
    epochs: int = 3,
    lr: float = 1.5e-4,
    batch_size: int = 16,
):
    vol.reload()
    ckpt_best = f"{REMOTE_RUN_DIR}/ckpt_best.pt"
    ckpt_latest = f"{REMOTE_RUN_DIR}/ckpt_latest.pt"
    ckpt_path = ckpt_best if Path(ckpt_best).exists() else ckpt_latest
    sft_out = f"{REMOTE_RUN_DIR}/sft_dolly_ja"

    cmd = [
        "python", "-u", f"{REMOTE_CODE_DIR}/sft_real_chat_eval.py",
        "--ckpt", ckpt_path,
        "--out-dir", sft_out,
        "--epochs", str(epochs),
        "--lr", str(lr),
        "--batch-size", str(batch_size),
        "--grad-accum", "2",
    ]
    _run_with_periodic_commit(cmd, commit_every_sec=120)
    print(f"Real-Data SFT complete and committed to `{sft_out}`.")


@app.function(image=image, volumes={"/vol": vol})
def inspect_volume():
    """Cheap CPU-only status check for training metrics and SFT chat probe results."""
    vol.reload()
    for label, run_dir in [
        ("FineWeb-2 2.5B Run", Path(REMOTE_RUN_DIR)),
        ("Canary Dry-Run", Path(REMOTE_DRY_DIR)),
    ]:
        m_file = run_dir / "metrics.jsonl"
        if m_file.exists():
            rows = [json.loads(l) for l in m_file.read_text(encoding="utf-8").splitlines() if l.strip()]
            if rows:
                last = rows[-1]
                val_rows = [r for r in rows if r.get("val_ppl") is not None]
                best_val = min(val_rows, key=lambda r: r["val_ppl"]) if val_rows else None
                best_str = f" | BestValPPL={best_val['val_ppl']} (@step {best_val['step']})" if best_val else ""
                print(
                    f"[{label}] Step={last['step']} | Tokens={last['tokens_seen']/1e6:.2f}M | "
                    f"TrainLoss={last['train_loss']} | ValPPL={last['val_ppl']}{best_str} | "
                    f"Speed={last['tok_per_sec']:,.0f} tok/s | VRAM={last['peak_vram_gb']} GB"
                )
        sft_rep = run_dir / "sft_dolly_ja" / "sft_eval_report.json"
        if sft_rep.exists():
            rep = json.loads(sft_rep.read_text(encoding="utf-8"))
            print(
                f"  [SFT Dolly-15k-ja] Before PPL={rep['before_sft']['assistant_val_ppl']} -> "
                f"After PPL={rep['after_sft']['assistant_val_ppl']}"
            )
            for p in rep.get("freeform_probes_after", []):
                print(f"    Q: {p['prompt']}\n    A: {p['reply']}")


@app.local_entrypoint()
def main(
    stage: str = "full",
    target_tokens: int = 2_500_000_000,
    dataset: str = "HuggingFaceFW/fineweb-2",
    dataset_config: str = "jpn_Jpan",
):
    if stage == "full":
        run_full_pipeline_h100.remote(
            target_tokens=target_tokens,
            dataset=dataset,
            dataset_config=dataset_config,
        )
    elif stage == "dry-run":
        run_dry_run_h100.remote(dataset=dataset, dataset_config=dataset_config)
    elif stage == "pretrain":
        run_pretrain_h100.remote(
            target_tokens=target_tokens,
            dataset=dataset,
            dataset_config=dataset_config,
        )
    elif stage == "sft":
        run_sft_h100.remote()
    elif stage == "inspect":
        inspect_volume.remote()
    else:
        raise ValueError(f"Unknown stage `{stage}` (choose 'full', 'dry-run', 'pretrain', 'sft', or 'inspect').")

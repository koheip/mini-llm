"""
Modal Cloud H100 / A100 Launcher for 125M Japanese Mini-Llama3 Pretraining & Real-Data Chat SFT

Run a real 1B-token Japanese pretraining + Dolly-15k-ja Chat SFT on an H100 80GB GPU
with persistent checkpoint storage (`modal.Volume`), periodic volume commits, and automatic resume.

Estimated Cost on Modal (within Modal's $30/month free Starter credits):
  - Canary dry-run (~13M tok, ~2 min):   ~$0.15  (recommended first!)
  - Full 1B tokens on H100 (~1.3-1.5h):  ~$5-$6
  - Real Dolly-15k-ja SFT (~5-8 min):    ~$0.40

Recommended Workflow:
  1. modal setup                                       # 1-time browser login (free $30/mo)
  2. modal run modal_train_125m.py --stage dry-run     # 2-min canary on real Ja Wikipedia (~$0.15)
  3. modal run --detach modal_train_125m.py --stage pretrain --target-tokens 1000000000
  4. modal run modal_train_125m.py --stage sft         # Real kunishou/databricks-dolly-15k-ja SFT
  5. modal run modal_train_125m.py --stage inspect     # View latest Val PPL, speed & SFT probes
  6. modal volume get mini-llm-125m-vol runs/ja_llama3_125m ./runs/ja_llama3_125m
"""

import json
import subprocess
import threading
import time
from pathlib import Path

import modal

APP_NAME = "mini-llm-125m-ja"
VOL_NAME = "mini-llm-125m-vol"
REMOTE_CODE_DIR = "/root/mini_llm"
REMOTE_RUN_DIR = "/vol/runs/ja_llama3_125m"
REMOTE_DRY_DIR = "/vol/runs/dry_run_125m"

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
    gpu="H100",
    timeout=60 * 20,  # 20 min cap for canary
    volumes={"/vol": vol},
)
def run_dry_run_h100(
    dataset: str = "wikimedia/wikipedia",
    dataset_config: str = "20231101.ja",
):
    """2-minute H100 canary (~13M tokens on real Japanese Wikipedia) to verify throughput, VRAM, and exact 1B cost."""
    # micro_batch=16 * grad_accum=16 * block_size=1024 = 262,144 tok/step -> 50 steps = 13.1M tokens
    target_tokens = 262_144 * 50
    cmd = [
        "python", f"{REMOTE_CODE_DIR}/pretrain_125m_ddp.py",
        "--out-dir", REMOTE_DRY_DIR,
        "--dataset", dataset,
        "--dataset-config", dataset_config,
        "--target-tokens", str(target_tokens),
        "--micro-batch-size", "16",
        "--grad-accum", "16",
        "--lr", "6e-4",
        "--eval-interval", "25",
        "--eval-batches", "8",
        "--save-interval", "25",
        "--compile",
    ]
    t0 = time.perf_counter()
    _run_with_periodic_commit(cmd, commit_every_sec=60)
    elapsed = time.perf_counter() - t0

    metrics_path = Path(REMOTE_DRY_DIR) / "metrics.jsonl"
    if metrics_path.exists():
        lines = [json.loads(l) for l in metrics_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if len(lines) >= 2:
            steady_tps = sum(r["tok_per_sec"] for r in lines[1:]) / max(1, len(lines) - 1)
            est_hours_1b = (1_000_000_000 / max(steady_tps, 1.0)) / 3600.0
            est_cost_1b = est_hours_1b * 3.95
            print("=" * 88)
            print(f"[Canary Summary] Elapsed={elapsed:.1f}s | Steady Speed={steady_tps:,.0f} tok/s | Peak VRAM={lines[-1]['peak_vram_gb']:.2f} GB")
            print(f"[1B Token Projection] Est. Time={est_hours_1b:.2f} hr | Est. Modal H100 Cost=~${est_cost_1b:.2f}")
            print("=" * 88, flush=True)


@app.function(
    image=image,
    gpu="H100",
    timeout=60 * 60 * 6,  # 6 hours max; periodic vol.commit + --resume guarantees safety
    volumes={"/vol": vol},
)
def run_pretrain_h100(
    target_tokens: int = 1_000_000_000,
    dataset: str = "wikimedia/wikipedia",
    dataset_config: str = "20231101.ja",
    micro_batch_size: int = 16,
    grad_accum: int = 16,
    lr: float = 6e-4,
    use_compile: bool = True,
):
    vol.reload()
    cmd = [
        "python", f"{REMOTE_CODE_DIR}/pretrain_125m_ddp.py",
        "--out-dir", REMOTE_RUN_DIR,
        "--dataset", dataset,
        "--dataset-config", dataset_config,
        "--target-tokens", str(target_tokens),
        "--micro-batch-size", str(micro_batch_size),
        "--grad-accum", str(grad_accum),
        "--lr", str(lr),
        "--eval-interval", "200",
        "--save-interval", "250",
        "--resume",
    ]
    if use_compile:
        cmd.append("--compile")

    _run_with_periodic_commit(cmd, commit_every_sec=180)
    print(f"Pretraining complete and committed to volume `{VOL_NAME}` at `{REMOTE_RUN_DIR}`.")


@app.function(
    image=image,
    gpu="H100",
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
        "python", f"{REMOTE_CODE_DIR}/sft_real_chat_eval.py",
        "--ckpt", ckpt_path,
        "--out-dir", sft_out,
        "--epochs", str(epochs),
        "--lr", str(lr),
        "--batch-size", str(batch_size),
    ]
    _run_with_periodic_commit(cmd, commit_every_sec=120)
    print(f"Real-Data SFT complete and committed to `{sft_out}`.")


@app.function(image=image, volumes={"/vol": vol})
def inspect_volume():
    """Cheap CPU-only status check for training metrics and SFT chat probe results."""
    vol.reload()
    for label, run_dir in [("Full 125M Run", Path(REMOTE_RUN_DIR)), ("Canary Dry-Run", Path(REMOTE_DRY_DIR))]:
        m_file = run_dir / "metrics.jsonl"
        if m_file.exists():
            rows = [json.loads(l) for l in m_file.read_text(encoding="utf-8").splitlines() if l.strip()]
            if rows:
                last = rows[-1]
                print(
                    f"[{label}] Steps={last['step']} | Tokens={last['tokens_seen']/1e6:.2f}M | "
                    f"TrainLoss={last['train_loss']} | ValPPL={last['val_ppl']} | "
                    f"Speed={last['tok_per_sec']:,.0f} tok/s | VRAM={last['peak_vram_gb']} GB"
                )
        sft_rep = run_dir / "sft_dolly_ja" / "sft_eval_report.json"
        if sft_rep.exists():
            rep = json.loads(sft_rep.read_text(encoding="utf-8"))
            print(
                f"  [SFT Dolly-15k-ja] Before PPL={rep['before_sft']['assistant_val_ppl']} -> "
                f"After PPL={rep['after_sft']['assistant_val_ppl']}"
            )
            for p in rep.get("freeform_probes_after", [])[:3]:
                print(f"    Q: {p['prompt']}\n    A: {p['reply']}")


@app.local_entrypoint()
def main(
    stage: str = "dry-run",
    target_tokens: int = 1_000_000_000,
    dataset: str = "wikimedia/wikipedia",
    dataset_config: str = "20231101.ja",
):
    if stage == "dry-run":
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
        raise ValueError(f"Unknown stage `{stage}` (choose 'dry-run', 'pretrain', 'sft', or 'inspect').")

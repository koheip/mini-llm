"""
Modal Cloud H100 / A100 Launcher for 125M Japanese Mini-Llama3 Pretraining & Real-Data Chat SFT

Run a real 1B-token Japanese pretraining + Dolly-15k-ja Chat SFT on an H100 80GB GPU
with persistent checkpoint storage (`modal.Volume`) and automatic resume!

Estimated Cost on Modal (within Modal's $30/month free Starter credits):
  - H100 80GB (~$3.95/hr): 1B tokens @ ~180k-220k tok/s -> ~1.3-1.5 hours (~$5-$6)
  - A100 80GB (~$2.50/hr): 500M tokens @ ~100k tok/s     -> ~1.4 hours (~$3.50)

Usage:
  pip install modal
  modal setup

  # 1. Pretrain 125M Japanese Mini-Llama3 on 1B tokens of Japanese Wikipedia (auto-resumes!):
  modal run modal_train_125m.py --target-tokens 1000000000

  # 2. Run Real-Data Japanese Chat SFT (kunishou/databricks-dolly-15k-ja) on the pretrained 125M model:
  modal run modal_train_125m.py --stage sft

  # 3. Download checkpoints back to your local PC:
  modal volume get mini-llm-125m-vol runs/ja_llama3_125m ./runs/ja_llama3_125m
"""

from pathlib import Path
import subprocess

import modal

APP_NAME = "mini-llm-125m-ja"
VOL_NAME = "mini-llm-125m-vol"
REMOTE_CODE_DIR = "/root/mini_llm"
REMOTE_RUN_DIR = "/vol/runs/ja_llama3_125m"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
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


@app.function(
    image=image,
    gpu="H100",
    timeout=60 * 60 * 6,  # 6 hours max; checkpoints commit continuously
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
        "--save-interval", "500",
        "--resume",
    ]
    if use_compile:
        cmd.append("--compile")

    print("Launching:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    vol.commit()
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
    print("Launching SFT:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    vol.commit()
    print(f"Real-Data SFT complete and committed to `{sft_out}`.")


@app.local_entrypoint()
def main(
    stage: str = "pretrain",
    target_tokens: int = 1_000_000_000,
    dataset: str = "wikimedia/wikipedia",
    dataset_config: str = "20231101.ja",
):
    if stage == "pretrain":
        run_pretrain_h100.remote(
            target_tokens=target_tokens,
            dataset=dataset,
            dataset_config=dataset_config,
        )
    elif stage == "sft":
        run_sft_h100.remote()
    else:
        raise ValueError(f"Unknown stage `{stage}` (choose 'pretrain' or 'sft').")

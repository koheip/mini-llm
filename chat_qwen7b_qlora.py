import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from qlora_7b_personal import MODEL_ID, SYSTEM_PROMPT


def main():
    base_dir = Path(__file__).parent
    adapter_dir = base_dir / "qwen7b_minigpt_qlora"
    print("📥 Qwen2.5-7B-4bit + Mini-GPT Research Lab 専用 QLoRA アダプタをロード中...")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, device_map="auto", dtype=torch.bfloat16, use_kernels=False
    )
    model = PeftModel.from_pretrained(base, str(adapter_dir))
    model.eval()
    vram_gb = torch.cuda.memory_allocated() / (1024**3)

    print("=" * 76)
    print(f"🤖 自分専用 Qwen2.5-7B QLoRA 対話CLI（VRAM {vram_gb:.2f} GB / RTX 4070 Ti）")
    print("   終了: 'exit' / 履歴リセット: 'reset'")
    print("=" * 76)

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    while True:
        try:
            user = input("\nあなた> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user or user.lower() in ("exit", "quit", "q"):
            break
        if user.lower() == "reset":
            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            print("🔄 会話履歴をリセットしました。")
            continue
        messages.append({"role": "user", "content": user})
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = tok(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=200, do_sample=True, temperature=0.5, top_p=0.9)
        reply = tok.decode(out[0][enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        print(f"Qwen7B-QLoRA> {reply}")
        messages.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()

import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
import torch

from chat_sft_dpo_dataset import format_prompt
from llama3_bpe_experiment import Llama3Config, MiniLlama3
from sft_dpo_chat_15m import generate_reply, load_bpe_tokenizer


def main():
    base_dir = Path(__file__).parent
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bpe = load_bpe_tokenizer(base_dir / "bpe_4096_tokenizer.json")
    cfg = Llama3Config(
        vocab_size=bpe.vocab_size, block_size=256, n_embd=384, n_head=6, n_kv_head=2, n_layer=8, ffn_dim=1152, dropout=0.0
    )
    model = MiniLlama3(cfg).to(device)
    sd = torch.load(base_dir / "mini_llama3_ja_15m_dpo.pt", map_location="cpu", weights_only=True)
    model.load_state_dict({k: v.float() for k, v in sd.items()})
    model.eval()

    print("=" * 72)
    print(f"🤖 Mini-Llama3-JA-15M-DPO 対話CLI（1,534万パラメータ / {device.upper()}）")
    print("   終了するには 'exit' または 'quit'、履歴リセットは 'reset' と入力してください。")
    print("=" * 72)

    history: list[tuple[str, str]] = []
    turn = 0
    while True:
        try:
            user = input("\nあなた> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user or user.lower() in ("exit", "quit", "q"):
            break
        if user.lower() == "reset":
            history.clear()
            print("🔄 会話履歴をリセットしました。")
            continue
        prompt = format_prompt(user, history=history[-2:])
        reply, _ = generate_reply(model, bpe, prompt, device, max_new_tokens=96, temperature=0.5, top_k=30, seed=42 + turn)
        print(f"Mini-Llama3-15M> {reply}")
        history.append((user, reply))
        turn += 1


if __name__ == "__main__":
    main()

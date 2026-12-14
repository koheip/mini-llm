"""
Core architectural, numerical, and safety invariant tests for Mini-GPT Research Lab.
Designed to run fast on CPU (GitHub Actions CI & local verification) without requiring checkpoints or GPU.
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llama3_bpe_experiment import ByteBPETokenizer, Llama3Config, MiniLlama3
from post_transformer_experiment import MambaConfig, MiniMamba
from agentic_tool_rl import AgentTokenizer, ToolSandbox, encode_with_agent_mask, safe_eval_arith
from dit_flow_experiment import MiniDiT, caption_to_word_ids
from world_model_dreamer import VisualAutoencoder, CausalDynamicsTransformer
from mini_audio_rvq import MiniAudioRVQCodec, wav_to_logspec_batch, logspec_to_wav_griffin_lim, N_SAMPLES


def test_byte_bpe_lossless_roundtrip():
    """Byte-Level BPE must achieve 0% OOV lossless round-trip across Japanese, ASCII, symbols, and emojis."""
    corpus = "吾輩は猫である。名前はまだ無い。TransformerとMamba-2の比較実験！🚀✨\n" * 40
    tok = ByteBPETokenizer()
    tok.train(corpus, target_vocab_size=320, verbose=False)

    samples = [
        "吾輩は猫である。名前はまだ無い。",
        "未知の漢字：鬱・薔薇・龍・⛩️ & 12345 + Python!",
        "日本語の句読点、カタカナ（トランスフォーマー）、記号[]{}()",
    ]
    for s in samples:
        ids = tok.encode(s)
        assert len(ids) > 0
        assert tok.decode(ids) == s


def test_llama3_kv_cache_numerical_parity():
    """Incremental KV-cache decoding in MiniLlama3 must match full recomputation closely."""
    torch.manual_seed(0)
    cfg = Llama3Config(vocab_size=64, block_size=32, n_embd=48, n_head=6, n_kv_head=2, n_layer=2, ffn_dim=128, dropout=0.0)
    model = MiniLlama3(cfg).eval()
    idx = torch.randint(0, cfg.vocab_size, (2, 12))

    with torch.no_grad():
        logits_full = model(idx)  # (B, T, V)

        # Prefill first 7 tokens, then decode remaining 5 tokens 1-by-1 using KV-cache
        logits_p, caches = model(idx[:, :7], kv_caches=[None] * cfg.n_layer, start_pos=0)
        step_logits = [logits_p]
        for t in range(7, 12):
            lt, caches = model(idx[:, t : t + 1], kv_caches=caches, start_pos=t)
            step_logits.append(lt)
        logits_cached = torch.cat(step_logits, dim=1)

    max_diff = float((logits_full - logits_cached).abs().max().item())
    assert max_diff < 1e-4, f"KV-cache parity error too high: {max_diff}"


def test_mamba2_parallel_vs_recurrent_parity():
    """MiniMamba parallel chunked SSD forward must match O(1) recurrent step-by-step inference."""
    torch.manual_seed(1)
    cfg = MambaConfig(
        vocab_size=48,
        block_size=32,
        n_embd=32,
        n_layer=2,
        expand=2,
        n_heads=4,
        ngroups=2,
        d_state=16,
        d_conv=4,
        chunk_size=8,
        dropout=0.0,
    )
    model = MiniMamba(cfg).eval()
    idx = torch.randint(0, cfg.vocab_size, (2, 10))

    with torch.no_grad():
        logits_par = model(idx)  # (B, T, V)

        states = model.init_states(batch_size=2, device=idx.device)
        step_out = []
        for t in range(10):
            lt, states = model.step(idx[:, t], states)
            step_out.append(lt.unsqueeze(1))
        logits_rec = torch.cat(step_out, dim=1)

    max_diff = float((logits_par - logits_rec).abs().max().item())
    assert max_diff < 1e-4, f"Mamba parallel vs recurrent mismatch: {max_diff}"


def test_agent_obs_loss_mask_and_safe_sandbox():
    """Environment <OBS> tokens must be masked (0) in loss, and ToolSandbox must block unsafe inputs & support fault retry."""
    tok = AgentTokenizer()
    prompt = "<Q>変数:A*B=?<T>"
    comp = "<TOOL>get(A)</TOOL><OBS>ERR:再試行</OBS>再試行<TOOL>get(A)</TOOL><OBS>12</OBS><ANS>12</ANS><EOS>"
    ids, mask = encode_with_agent_mask(tok, prompt, comp)
    assert len(ids) == len(mask)

    # Every token inside <OBS>...</OBS> (inclusive) must have mask == 0
    in_obs = False
    for tid, m in zip(ids, mask):
        if tid == tok.obs_open_id:
            in_obs = True
            assert m == 0
        elif tid == tok.obs_close_id:
            in_obs = False
            assert m == 0
        elif in_obs:
            assert m == 0

    # Safe arithmetic & injection resistance
    assert safe_eval_arith("34*49+34*22") == (True, "2414")
    assert safe_eval_arith("10//0") == (False, "ERR:ゼロ除算")
    assert safe_eval_arith("__import__('os').system('echo pwn')") == (False, "ERR:構文")

    # Fault injection + recovery tracking
    sb = ToolSandbox({"A": 58, "B": 34}, inject_timeout_on_first=True)
    assert sb.execute("get(A)") == (False, "ERR:再試行")
    assert sb.execute("get(A)") == (True, "58")
    assert sb.recovered_from_error is True


def test_dit_world_model_and_audio_rvq_contracts():
    """Verify forward shapes and finite outputs for MiniDiT, Mini-WorldModel, and Mini-Audio RVQ + Griffin-Lim."""
    torch.manual_seed(2)

    # 1. Mini-DiT (Experiment O)
    dit = MiniDiT(vocab_size=26, img_size=64, patch_size=4, dim=64, n_layer=1, n_head=4, max_text_len=20).eval()
    ids = torch.tensor([caption_to_word_ids("白背景で中央に赤の丸が1個あります。")], dtype=torch.long)
    with torch.no_grad():
        v = dit(torch.randn(1, 3, 64, 64), torch.tensor([0.5]), ids)
    assert v.shape == (1, 3, 64, 64) and torch.isfinite(v).all()

    # 2. Mini-WorldModel (Experiment P)
    ae = VisualAutoencoder(latent_dim=64).eval()
    dyn = CausalDynamicsTransformer(latent_dim=64, n_actions=3, max_len=25, d_model=64, n_head=4, n_layer=1).eval()
    with torch.no_grad():
        rec, z = ae(torch.rand(2, 3, 32, 32))
        assert rec.shape == (2, 3, 32, 32) and z.shape == (2, 64)
        z_nxt, r_pred = dyn(z.unsqueeze(1), torch.tensor([[1], [2]]))
        assert z_nxt.shape == (2, 1, 64) and r_pred.shape == (2, 1)

    # 3. Mini-Audio RVQ Codec + STFT/Griffin-Lim (Experiment R)
    codec = MiniAudioRVQCodec(n_levels=4, n_codes=32, latent_dim=32).eval()
    wav = torch.randn(1, N_SAMPLES) * 0.2
    with torch.no_grad():
        spec = wav_to_logspec_batch(wav)
        assert spec.shape == (1, 129, 32)
        rec_spec, codes, _ = codec(spec)
        assert rec_spec.shape == (1, 129, 32) and codes.shape == (1, 16, 4)
        assert int(codes.min()) >= 0 and int(codes.max()) < 32
    wav_rec = logspec_to_wav_griffin_lim(rec_spec[0].numpy(), n_iter=4)
    assert wav_rec.shape == (N_SAMPLES,) and np.isfinite(wav_rec).all()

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
from pretrain_125m_ddp import (
    ASSISTANT_ID,
    EOS_ID,
    MiniLlama3Scale,
    ScaleLlama3Config,
    build_optimizer,
    is_val_doc,
    save_checkpoint_atomic,
)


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


def test_scale_125m_grad_checkpoint_resume_and_sft_masking(tmp_path):
    """Verify exact 125M param count on meta device, grad-checkpoint parity, atomic save/resume, and SFT prompt masking."""
    from sft_real_chat_eval import tokenize_sft_example

    # 1. Exact 125.26M preset parameter count (zero RAM via meta device)
    with torch.device("meta"):
        m125 = MiniLlama3Scale(ScaleLlama3Config())
    assert m125.count_parameters() == 125_264_640

    # 2. Gradient checkpointing forward + backward gradient parity
    torch.manual_seed(7)
    cfg_no = ScaleLlama3Config(vocab_size=64, block_size=32, n_embd=48, n_head=6, n_kv_head=2, n_layer=2, ffn_dim=128, grad_checkpoint=False)
    cfg_ck = ScaleLlama3Config(vocab_size=64, block_size=32, n_embd=48, n_head=6, n_kv_head=2, n_layer=2, ffn_dim=128, grad_checkpoint=True)
    m_no = MiniLlama3Scale(cfg_no).train()
    m_ck = MiniLlama3Scale(cfg_ck).train()
    m_ck.load_state_dict(m_no.state_dict())

    xb = torch.randint(0, 64, (2, 16))
    yb = torch.randint(0, 64, (2, 16))
    logits_no, loss_no = m_no(xb, yb)
    loss_no.backward()
    logits_ck, loss_ck = m_ck(xb, yb)
    loss_ck.backward()

    assert float((logits_no - logits_ck).abs().max().item()) < 1e-5
    assert abs(float(loss_no.item()) - float(loss_ck.item())) < 1e-6
    for p_no, p_ck in zip(m_no.parameters(), m_ck.parameters()):
        assert float((p_no.grad - p_ck.grad).abs().max().item()) < 1e-5

    # 3. Atomic checkpoint save (with RNG + stream offset) & exact reload parity
    opt = build_optimizer(m_no, lr=1e-3, weight_decay=0.1, device_type="cpu")
    ckpt_file = tmp_path / "ckpt_test.pt"
    save_checkpoint_atomic(
        ckpt_file, m_no, opt, step=5, tokens_seen=1280, best_val_loss=3.21,
        tokenizer_path=tmp_path / "tok.json", stream_docs_seen=42,
    )
    loaded = torch.load(ckpt_file, map_location="cpu", weights_only=False)
    m_re = MiniLlama3Scale(ScaleLlama3Config(**loaded["model_cfg"])).eval()
    m_re.load_state_dict(loaded["model_state"])
    m_no.eval()
    with torch.no_grad():
        assert float((m_no(xb)[0] - m_re(xb)[0]).abs().max().item()) < 1e-6
    assert loaded["step"] == 5 and loaded["tokens_seen"] == 1280
    assert loaded["stream_docs_seen"] == 42 and loaded["rng_state_cpu"] is not None

    # 3b. Local stream skip_docs advances deterministically without restarting from doc 0
    from pretrain_125m_ddp import iter_documents
    corpus_f = tmp_path / "mini_corpus.txt"
    corpus_f.write_text("".join(f"[DOC_{i:03d}] " + ("あ" * 1990) for i in range(20)), encoding="utf-8")
    it_full = iter_documents("", None, corpus_f, seed=42, want_val=False, skip_docs=0)
    first_5 = [next(it_full)[:10] for _ in range(5)]
    it_resumed = iter_documents("", None, corpus_f, seed=42, want_val=False, skip_docs=3)
    resumed_2 = [next(it_resumed)[:10] for _ in range(2)]
    assert resumed_2 == first_5[3:5], f"Stream resume offset mismatch: {resumed_2} vs {first_5[3:5]}"

    # 4. Deterministic hash train/val split, SFT deduplication & strict assistant-only loss masking
    from sft_real_chat_eval import deduplicate_sft_rows
    assert is_val_doc("夏目漱石の小説について説明する。") == is_val_doc("夏目漱石の小説について説明する。")

    dup_rows = [
        {"instruction": "日本の首都は？", "input": "", "output": "東京です。"},
        {"instruction": "日本の首都は？  ", "input": "", "output": "東京都です。"},
        {"instruction": "ＡＩとは？", "input": "", "output": "人工知能です。"},
        {"instruction": "AIとは？", "input": "", "output": "人工知能。"},
    ]
    uniq, removed = deduplicate_sft_rows(dup_rows)
    assert len(uniq) == 2 and removed == 2

    class _DummyEnc:
        def __init__(self, ids):
            self.ids = ids

    class _DummyTok:
        def encode(self, text: str):
            return _DummyEnc([10 + (ord(c) % 40) for c in text])

    ex = {"instruction": "質問です", "input": "", "output": "回答します", "category": "open_qa"}
    x_ids, y_ids, cat = tokenize_sft_example(ex, _DummyTok(), max_len=64)
    assert cat == "open_qa" and len(x_ids) == len(y_ids)
    asst_pos = x_ids.index(ASSISTANT_ID)
    assert all(t == -100 for t in y_ids[:asst_pos]), "Prompt tokens must be masked to -100!"
    assert y_ids[asst_pos] != -100 and y_ids[-1] == EOS_ID


def test_streaming_resume_exact_parity_and_repetition_penalty(tmp_path, monkeypatch):
    """Streaming resume must match an uninterrupted run bit-for-bit (raw rows, token buffer, Python/NumPy/Torch RNG) and generate() must support repetition_penalty."""
    import random
    import types
    from pretrain_125m_ddp import PackedTokenStream, iter_documents

    # Build synthetic raw stream with mixed short (<64 chars), val, and train rows
    raw_rows = []
    for i in range(120):
        if i % 5 == 0:
            raw_rows.append({"text": f"short_{i}"})  # filtered by len < 64
        else:
            raw_rows.append({"text": f"DOC_ID_{i:04d}_" + ("日本語テスト文章" * 12)})

    class _FakeStreamingDS:
        def __init__(self, rows):
            self._rows = list(rows)

        def shuffle(self, seed=0, buffer_size=1):
            out = list(self._rows)
            random.Random(seed).shuffle(out)
            return _FakeStreamingDS(out)

        def skip(self, n):
            return _FakeStreamingDS(self._rows[n:])

        def __iter__(self):
            return iter(self._rows)

    fake_datasets = types.ModuleType("datasets")
    fake_datasets.load_dataset = lambda *a, **kw: _FakeStreamingDS(raw_rows)
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)

    class _Enc:
        def __init__(self, ids):
            self.ids = ids

    class _Tok:
        def encode(self, s: str):
            return _Enc([5 + (ord(c) % 50) for c in s[:19]])

    tok = _Tok()
    dev = torch.device("cpu")

    # Run 1 (uninterrupted): 5 batches total; snapshot after batch 2
    random.seed(99)
    np.random.seed(99)
    torch.manual_seed(99)

    state_a = {"raw_rows_seen": 0, "epoch": 0}
    stream_a = PackedTokenStream(
        iter_documents("fake/ds", "ja", None, seed=42, want_val=False, shuffle_buffer=16, stream_state=state_a),
        tok, block_size=16, rank=0, world_size=1,
    )
    for _ in range(2):
        stream_a.next_batch(batch_size=2, device=dev)

    # Save checkpoint including raw_rows_seen, leftover token buffer, and all 3 RNG states
    cfg = ScaleLlama3Config(vocab_size=64, block_size=32, n_embd=32, n_head=4, n_kv_head=2, n_layer=1, ffn_dim=64)
    model = MiniLlama3Scale(cfg).eval()
    opt = build_optimizer(model, lr=1e-3, weight_decay=0.0, device_type="cpu")
    ckpt_p = tmp_path / "stream_resume.pt"
    save_checkpoint_atomic(
        ckpt_p, model, opt, step=2, tokens_seen=64, best_val_loss=4.0, tokenizer_path=tmp_path / "t.json",
        stream_docs_seen=stream_a.doc_idx, stream_state=state_a, stream_token_buf=stream_a.buf,
    )

    # Continue uninterrupted for 3 more batches + draw RNG samples
    ref_batches = [stream_a.next_batch(batch_size=2, device=dev) for _ in range(3)]
    ref_rng = (random.random(), float(np.random.rand()), torch.rand(4))

    # Scramble RNGs, then restore from checkpoint and verify exact bit-for-bit match
    random.seed(12345)
    np.random.seed(12345)
    torch.manual_seed(12345)
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    random.setstate(ck["rng_state_python"])
    np.random.set_state(ck["rng_state_numpy"])
    torch.set_rng_state(ck["rng_state_cpu"])

    state_b = {"raw_rows_seen": ck["stream_raw_rows_seen"], "epoch": ck["stream_epoch"]}
    stream_b = PackedTokenStream(
        iter_documents("fake/ds", "ja", None, seed=42, want_val=False, shuffle_buffer=16, stream_state=state_b),
        tok, block_size=16, rank=0, world_size=1,
        initial_doc_idx=ck["stream_docs_seen"], initial_buf=ck["stream_token_buf"],
    )
    res_batches = [stream_b.next_batch(batch_size=2, device=dev) for _ in range(3)]
    res_rng = (random.random(), float(np.random.rand()), torch.rand(4))

    for (xa, ya), (xb, yb) in zip(ref_batches, res_batches):
        assert torch.equal(xa, xb) and torch.equal(ya, yb), "Resumed streaming batches diverged from uninterrupted run!"
    assert res_rng[0] == ref_rng[0] and res_rng[1] == ref_rng[1] and torch.equal(res_rng[2], ref_rng[2])

    # Verify generate() supports repetition_penalty cleanly
    prompt = torch.tensor([[1, 3, 10, 11, 4]], dtype=torch.long)
    out_raw = model.generate(prompt, max_new_tokens=10, temperature=0.0, eos_token_id=None, repetition_penalty=1.0)
    out_pen = model.generate(prompt, max_new_tokens=10, temperature=0.0, eos_token_id=None, repetition_penalty=1.5)
    assert out_raw.shape == (1, 15) and out_pen.shape == (1, 15)


def test_lora_merge_numerical_parity_and_grad_checkpoint():
    """From-scratch LoRA must freeze base weights, receive non-zero grads under grad_checkpoint, and match merged linear <1e-5."""
    from sft_retention_study.run_sft_study import inject_lora, merge_lora_in_place

    # 1. Verify exact 125.26M LoRA trainable parameter count on meta device (r=16 on Q/K/V/O + SwiGLU)
    with torch.device("meta"):
        m125 = MiniLlama3Scale(ScaleLlama3Config())
        n_lora_125m = inject_lora(m125, r=16, alpha=32.0)
    # Per block: Q(768+768) + K(768+256) + V(768+256) + O(768+768) + gate(768+2048) + up(768+2048) + down(2048+768) = 13568 * 16 = 217,088 per block * 16 layers = 3,473,408
    assert n_lora_125m == 3_473_408, f"Unexpected 125M LoRA param count: {n_lora_125m}"

    # 2. Verify gradients flow into LoRA adapters even when token_embedding is frozen & grad_checkpoint=True
    torch.manual_seed(11)
    cfg = ScaleLlama3Config(vocab_size=64, block_size=32, n_embd=48, n_head=6, n_kv_head=2, n_layer=2, ffn_dim=128, grad_checkpoint=True)
    model = MiniLlama3Scale(cfg).train()
    n_train = inject_lora(model, r=4, alpha=8.0)
    assert n_train > 0 and not model.token_embedding.weight.requires_grad

    # Initialize lora_b non-zero to ensure both lora_a and lora_b gradients and merged forward delta are non-trivial
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_b" in name:
                p.normal_(0.0, 0.02)

    opt = build_optimizer(model, lr=3e-4, weight_decay=0.01, device_type="cpu")
    xb = torch.randint(0, 64, (2, 12))
    yb = torch.randint(0, 64, (2, 12))
    _, loss = model(xb, yb)
    loss.backward()

    lora_grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert len(lora_grads) > 0 and all(g is not None and g.abs().sum().item() > 0 for g in lora_grads)
    assert model.token_embedding.weight.grad is None
    opt.step()

    # 3. Verify exact numerical parity between unmerged LoRALinear forward and merged nn.Linear forward
    model.eval()
    with torch.no_grad():
        logits_unmerged, _ = model(xb)
        merge_lora_in_place(model)
        logits_merged, _ = model(xb)
    max_diff = float((logits_unmerged - logits_merged).abs().max().item())
    assert max_diff < 1e-5, f"LoRA merge numerical drift too high: {max_diff}"

    # 4. Verify C3c special-token-only gradient mask preserves lexical rows [5:] bit-for-bit
    torch.manual_seed(13)
    m_spc = MiniLlama3Scale(cfg).train()
    base_emb = m_spc.token_embedding.weight.detach().clone()
    inject_lora(m_spc, r=4, alpha=8.0, unfreeze_embed=False)
    m_spc.token_embedding.weight.requires_grad_(True)
    special_mask = torch.zeros_like(m_spc.token_embedding.weight)
    special_mask[:5, :] = 1.0
    hook = m_spc.token_embedding.weight.register_hook(lambda g: g * special_mask)
    lora_decay = [p for n, p in m_spc.named_parameters() if p.requires_grad and "token_embedding" not in n]
    opt_spc = torch.optim.AdamW(
        [{"params": lora_decay, "weight_decay": 0.01}, {"params": [m_spc.token_embedding.weight], "weight_decay": 0.0}],
        lr=1e-2,
    )
    xb_spc = torch.tensor([[1, 3, 10, 12, 4, 15, 2], [1, 3, 20, 21, 4, 25, 2]], dtype=torch.long)
    yb_spc = torch.tensor([[-100, -100, -100, -100, 15, 2, -100], [-100, -100, -100, -100, 25, 2, -100]], dtype=torch.long)
    _, loss_spc = m_spc(xb_spc, yb_spc, ignore_index=-100)
    loss_spc.backward()
    opt_spc.step()
    hook.remove()
    assert float((m_spc.token_embedding.weight.detach()[5:] - base_emb[5:]).abs().max().item()) == 0.0
    assert float((m_spc.token_embedding.weight.detach()[:5] - base_emb[:5]).abs().max().item()) > 0.0




def test_125m_kv_cache_prefill_and_multitoken_parity():
    """Prefill with empty KV cache and chunked multi-turn prefill must match uncached forward logits and greedy generation."""
    from pretrain_125m_ddp import MiniLlama3Scale, ScaleLlama3Config

    torch.manual_seed(123)
    cfg = ScaleLlama3Config(vocab_size=128, n_layer=2, n_head=4, n_kv_head=2, n_embd=64, block_size=64, dropout=0.0)
    m = MiniLlama3Scale(cfg).eval()

    prompt = torch.randint(0, cfg.vocab_size, (4, 16))
    with torch.no_grad():
        logits_ref, _ = m(prompt)

        # 1. Empty KV-cache prefill (the exact path used by generate())
        x = m.token_embedding(prompt)
        cos, sin = m.rope_cos[:16], m.rope_sin[:16]
        caches = []
        for blk in m.blocks:
            empty_c = (
                torch.empty(4, cfg.n_kv_head, 0, cfg.n_embd // cfg.n_head),
                torch.empty(4, cfg.n_kv_head, 0, cfg.n_embd // cfg.n_head),
            )
            x, c = blk(x, cos, sin, empty_c)
            caches.append(c)
        logits_prefill = m.lm_head(m.norm_f(x))
        max_diff_prefill = float((logits_ref - logits_prefill).abs().max().item())
        assert max_diff_prefill < 1e-5, f"Prefill KV-cache mismatch: {max_diff_prefill}"

        # 2. Multi-token chunked prefill (past_len > 0, T > 1)
        x1 = m.token_embedding(prompt[:, :10])
        c1 = []
        for blk in m.blocks:
            empty_c = (
                torch.empty(4, cfg.n_kv_head, 0, cfg.n_embd // cfg.n_head),
                torch.empty(4, cfg.n_kv_head, 0, cfg.n_embd // cfg.n_head),
            )
            x1, c = blk(x1, m.rope_cos[:10], m.rope_sin[:10], empty_c)
            c1.append(c)
        x2 = m.token_embedding(prompt[:, 10:])
        for i, blk in enumerate(m.blocks):
            x2, _ = blk(x2, m.rope_cos[10:16], m.rope_sin[10:16], c1[i])
        logits_c2 = m.lm_head(m.norm_f(x2))
        max_diff_chunk = float((logits_ref[:, 10:, :] - logits_c2).abs().max().item())
        assert max_diff_chunk < 1e-5, f"Chunked prefill KV-cache mismatch: {max_diff_chunk}"

        # 3. End-to-end generate() greedy parity vs uncached forward
        gen_cached = m.generate(prompt.clone(), max_new_tokens=6, temperature=0.0, top_k=0, eos_token_id=None)
        cur = prompt.clone()
        for _ in range(6):
            ref_l, _ = m(cur)
            nxt = ref_l[:, -1, :].argmax(dim=-1, keepdim=True)
            cur = torch.cat([cur, nxt], dim=1)
        assert torch.equal(gen_cached, cur), "End-to-end greedy generate() mismatch vs uncached forward!"

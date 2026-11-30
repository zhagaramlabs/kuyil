import math
import subprocess
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import synth
import train
from frontend import SYMBOLS
from model import Config, Kuyil, aligned_vocab, local_attention
from resynth import vocode


def test_local_attention_matches_a_dense_window_mask():
    torch.manual_seed(0)
    B, H, T, D, W = 3, 4, 150, 24, 64
    q, k, v = (torch.randn(B, H, T, D, dtype=torch.float64, requires_grad=True) for _ in range(3))
    valid = torch.arange(T)[None] < torch.tensor([150, 97, 10])[:, None]
    t = torch.arange(T)
    dense = ((t[None] <= t[:, None]) & (t[None] > t[:, None] - W))[None, None] & valid[:, None, None, :]
    want = F.scaled_dot_product_attention(q, k, v, attn_mask=dense)
    got = local_attention(q, k, v, valid, W, 0.0)
    # No NaN even on completely padded blocks (batch item 2 has length 10, so frames 128..149 have all-False masks)
    assert torch.isfinite(got).all()
    keep = valid[:, None, :, None]
    assert torch.allclose(got * keep, want * keep, atol=1e-10)
    g_want = torch.autograd.grad((want * keep).sum(), (q, k, v))
    g_got = torch.autograd.grad((got * keep).sum(), (q, k, v), retain_graph=True)
    assert all(torch.isfinite(g).all() for g in g_got)
    assert all(torch.allclose(a, b, atol=1e-10) for a, b in zip(g_got, g_want))
    # Backward over ALL frames (including padded all-False blocks) must also be NaN-free
    g_all = torch.autograd.grad(got.sum(), (q, k, v))
    assert all(torch.isfinite(g).all() for g in g_all)


def test_decoder_padded_frames_are_finite_and_masked():
    torch.manual_seed(1)
    m = Kuyil(Config(window=16, decoder_layers=2, dropout=0.0))
    tok = torch.tensor([[1, 10, 11, 4, 2], [1, 10, 0, 0, 0]])
    dur = torch.tensor([[3, 20, 20, 3, 0], [3, 2, 0, 0, 0]])  # 46 frames vs 5 frames (>2 windows gap)
    lengths = torch.tensor([5, 2])
    enc, _, _ = m.encode(tok, torch.tensor([0, 1]), lengths)
    feats, fvalid = m.decode(enc, dur)
    assert torch.isfinite(feats).all()
    loss = feats[fvalid].sum()
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())


def test_synthesize_bos_eos_durations_match_pack():
    m = Kuyil(Config())
    # Force duration head to predict exactly 3 frames (log1p(3)) for every token
    with torch.no_grad():
        m.durations.out.weight.zero_()
        m.durations.out.bias.fill_(math.log1p(3.0))

    # Empty and <bos><eos>-only inputs must still produce 0 frames even when BOS predicts 3
    bos_eos = torch.tensor([SYMBOLS.index("<bos>"), SYMBOLS.index("<eos>")])
    assert m.synthesize(bos_eos, 0).shape == (0, m.c.feature_dim)

    # Punctuated utterance: <bos>(3) + p(3) + a(3) + .(3) + <eos>(0, zeroed after punct) = 12 frames
    toks_punct = torch.tensor([SYMBOLS.index(s) for s in ["<bos>", "p", "a", ".", "<eos>"]])
    assert m.synthesize(toks_punct, 0).shape == (12, m.c.feature_dim)

    # Unpunctuated utterance: <bos>(3) + p(3) + a(3) + <eos>(3, predicted tail) = 12 frames
    toks_plain = torch.tensor([SYMBOLS.index(s) for s in ["<bos>", "p", "a", "<eos>"]])
    assert m.synthesize(toks_plain, 0).shape == (12, m.c.feature_dim)

    # Trailing <pad> tokens always get 0 frames
    toks_pad = torch.tensor([SYMBOLS.index(s) for s in ["<bos>", "p", "a", ".", "<eos>", "<pad>"]])
    assert m.synthesize(toks_pad, 0).shape == (12, m.c.feature_dim)


def test_aligned_vocab():
    assert aligned_vocab(74) == 128
    assert aligned_vocab(128) == 128
    assert aligned_vocab(129) == 192
    assert aligned_vocab(10) == 64


def test_evaluate_is_frame_and_token_weighted_batch_invariant():
    torch.manual_seed(7)
    m = Kuyil(Config(width=32, ff_width=64, text_layers=2, decoder_layers=1, window=16, dropout=0.0))
    val = []
    # Deliberately vary frame & token counts so batching with a tiny final batch would skew unweighted mean
    for i, n_tok in enumerate([5, 6, 7, 8, 9, 10, 11, 12, 25]):
        durs = torch.tensor([3] + [4 + (i % 3)] * (n_tok - 3) + [3, 0], dtype=torch.int16)
        n_frames = int(durs.sum())
        toks = torch.tensor([1] + [10 + (j % 20) for j in range(n_tok - 3)] + [4, 2], dtype=torch.int16)
        val.append({
            "id": f"u{i}",
            "voice": i % 2,
            "split": "val",
            "tokens": toks,
            "durations": durs,
            "features": torch.randn(n_frames, 20).half(),
        })
    r1 = train.evaluate(m, val, batch_size=1, device="cpu")
    r4 = train.evaluate(m, val, batch_size=4, device="cpu")
    r8 = train.evaluate(m, val, batch_size=8, device="cpu")
    r9 = train.evaluate(m, val, batch_size=len(val), device="cpu")
    for r in (r4, r8, r9):
        assert r == pytest.approx(r1, rel=1e-5, abs=1e-6)


def test_scheduler_warmup_zero_and_train_resume(tmp_path):
    m = Kuyil(Config(width=32, ff_width=64, text_layers=2, decoder_layers=1, window=16))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4)
    sched = train.make_scheduler(opt, warmup=0, steps_total=10)
    assert sched.get_last_lr()[0] == pytest.approx(3e-4)

    # Mini pack for 1-epoch train + 1-epoch --resume smoke test
    utts = []
    for i in range(6):
        split = "train" if i < 4 else "val"
        durs = torch.tensor([3, 5, 5, 3, 0], dtype=torch.int16)
        utts.append({
            "id": f"u{i}",
            "voice": i % 2,
            "split": split,
            "tokens": torch.tensor([1, 10, 11, 4, 2], dtype=torch.int16),
            "durations": durs,
            "features": torch.randn(int(durs.sum()), 20).half(),
        })
    pack_path = tmp_path / "mini.pt"
    out_dir = tmp_path / "run"
    torch.save({
        "symbols": SYMBOLS,
        "voices": ["female", "male"],
        "feature_mean": torch.zeros(20),
        "feature_std": torch.ones(20),
        "utterances": utts,
    }, pack_path)

    base_cmd = [
        sys.executable, str(Path(__file__).resolve().parent / "train.py"),
        str(pack_path), str(out_dir),
        "--width", "32", "--ff-width", "64", "--text-layers", "2", "--decoder-layers", "1",
        "--window", "16", "--batch", "2", "--warmup", "0", "--seed", "42",
    ]
    subprocess.run(base_cmd + ["--epochs", "1"], check=True)
    assert (out_dir / "last.pt").exists() and (out_dir / "best.pt").exists()
    assert not list(out_dir.glob("*.tmp"))
    ck1 = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=True)
    assert ck1["epoch"] == 0 and ck1["step"] == 2 and "optimizer" in ck1 and "scheduler" in ck1

    subprocess.run(base_cmd + ["--epochs", "2", "--resume"], check=True)
    ck2 = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=True)
    assert ck2["epoch"] == 1 and ck2["step"] == 4
    lines = (out_dir / "log.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2


def test_zero_frame_synthesize_and_decode():
    m = Kuyil(Config())
    bos_eos = torch.tensor([SYMBOLS.index("<bos>"), SYMBOLS.index("<eos>")])
    feats = m.synthesize(bos_eos, 0)
    assert feats.shape == (0, m.c.feature_dim)

    empty_feats = m.synthesize(torch.tensor([], dtype=torch.long), 0)
    assert empty_feats.shape == (0, m.c.feature_dim)

    enc = torch.zeros(2, 3, m.c.width)
    dec_feats, dec_valid = m.decode(enc, torch.zeros(2, 3, dtype=torch.long))
    assert dec_feats.shape == (2, 0, m.c.feature_dim)
    assert dec_valid.shape == (2, 0) and dec_valid.dtype == torch.bool


def test_vocode_empty_features_returns_empty_float32():
    y = vocode(np.zeros((0, 20), dtype=np.float32), None, None)
    assert isinstance(y, np.ndarray) and y.dtype == np.float32 and y.shape == (0,)


def test_weights_only_load_and_no_thread_clobber_and_empty_emoji_speak(tmp_path):
    cfg = Config()
    m = Kuyil(cfg)
    ckpt = tmp_path / "tiny.pt"
    torch.save({
        "config": m.config(),
        "state_dict": m.state_dict(),
        "symbols": SYMBOLS,
        "voices": ["female", "male"],
    }, ckpt)
    loaded = torch.load(ckpt, map_location="cpu", weights_only=True)
    assert loaded["voices"] == ["female", "male"]

    prev_threads = torch.get_num_threads()
    target_threads = 2 if prev_threads != 2 else 3
    try:
        torch.set_num_threads(target_threads)
        if (synth.PIVO / "onnx/conditioning.onnx").exists():
            speak, voices = synth.load(ckpt)
        else:
            with mock.patch("synth.ort.InferenceSession", return_value=mock.MagicMock()):
                speak, voices = synth.load(ckpt)
        assert torch.get_num_threads() == target_threads
        assert voices == ["female", "male"]
        for text in ("", "   ", "😀"):
            y = speak(text, "female")
            assert isinstance(y, np.ndarray) and y.dtype == np.float32 and len(y) == 0
    finally:
        torch.set_num_threads(prev_threads)


def test_saved_run_checkpoint_loads_with_weights_only():
    best = Path(__file__).resolve().parent / "data/runs/1.4m-s44/best.pt"
    if not best.exists():
        pytest.skip("local training checkpoint not present")
    ck = torch.load(best, map_location="cpu", weights_only=True)
    assert "state_dict" in ck and "config" in ck
    if (synth.PIVO / "onnx/conditioning.onnx").exists():
        speak, _ = synth.load(best)
        for text in ("", "   ", "😀"):
            y = speak(text, "female")
            assert y.dtype == np.float32 and len(y) == 0

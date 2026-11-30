from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import synth
from frontend import SYMBOLS
from model import Config, Kuyil, local_attention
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
    keep = valid[:, None, :, None]  # padded frames have no keys in a window and are never used
    assert torch.allclose(got * keep, want * keep, atol=1e-10)
    g_want = torch.autograd.grad((want * keep).sum(), (q, k, v))
    g_got = torch.autograd.grad((got * keep).sum(), (q, k, v))
    assert all(torch.allclose(a, b, atol=1e-10) for a, b in zip(g_got, g_want))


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

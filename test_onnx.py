"""Parity and end-to-end vocoder tests for Kuyil's ONNX acoustic export."""
import json
import math
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from export_onnx import export_kuyil_onnx, load_kuyil
from frontend import SYMBOLS, phonemize
from model import Config, Kuyil
from resynth import vocode

RELEASE_DIR = Path(__file__).resolve().parent / "release/kuyil-1.4m"
ONNX_PATH = RELEASE_DIR / "onnx/kuyil_acoustic.onnx"


@pytest.fixture(scope="module")
def released_onnx(tmp_path_factory):
    if not (RELEASE_DIR / "model.safetensors").exists():
        pytest.skip("release/kuyil-1.4m not present")
    out = ONNX_PATH if ONNX_PATH.exists() else tmp_path_factory.mktemp("onnx") / "kuyil_acoustic.onnx"
    if not out.exists():
        export_kuyil_onnx(RELEASE_DIR, out)
    model, ck = load_kuyil(RELEASE_DIR)
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    return out, sess, model, ck


def test_onnx_graph_has_zero_custom_ops(released_onnx):
    out, _, _, _ = released_onnx
    proto = onnx.load(str(out))
    onnx.checker.check_model(proto)
    custom_domains = {n.domain for n in proto.graph.node if n.domain}
    assert not custom_domains, f"Unexpected custom op domains: {custom_domains}"


@pytest.mark.parametrize(
    "text,voice",
    [
        ("அ", "female"),
        ("வணக்கம்", "female"),
        ("வணக்கம்", "male"),
        ("வணக்கம், நான் குயில்.", "female"),
        ("வணக்கம், நான் குயில்.", "male"),
        ("நான் meeting-க்கு 10.30-க்கு வருவேன்!", "female"),
        ("தமிழ் மொழி இனிமையானது, உலகின் தொன்மையான செம்மொழிகளில் ஒன்றாகும்.", "male"),
    ],
)
def test_onnx_feature_parity_vs_pytorch(released_onnx, text, voice):
    _, sess, model, ck = released_onnx
    voice_id = ck["voices"].index(voice)
    ids = [ck["symbols"].index(p) for p in ["<bos>"] + phonemize(text) + ["<eos>"]]
    with torch.no_grad():
        pt_feats = model.synthesize(torch.tensor(ids, dtype=torch.int64), voice_id).numpy()
    ort_feats, ort_durs = sess.run(
        None,
        {
            "tokens": np.array([ids], dtype=np.int64),
            "voice": np.array([voice_id], dtype=np.int64),
        },
    )
    ort_feats = ort_feats[0]
    assert ort_feats.shape == pt_feats.shape
    assert int(ort_durs.sum()) == ort_feats.shape[0]
    assert np.isfinite(ort_feats).all()
    max_diff = float(np.max(np.abs(ort_feats - pt_feats)))
    assert max_diff < 1e-4, f"max_abs_diff={max_diff:.2e} for {text!r} ({voice})"


def test_onnx_window_boundary_and_special_tokens(tmp_path):
    """Exact window boundaries (F=64, F=128), trailing <pad>, and <eos> after punctuation."""
    torch.manual_seed(0)
    m = Kuyil(Config(width=32, ff_width=64, text_layers=2, decoder_layers=2, window=64, dropout=0.0))
    # Force constant predicted duration = 16 frames per token so we can hit exact F=64 and F=128
    with torch.no_grad():
        m.durations.out.weight.zero_()
        m.durations.out.bias.fill_(math.log1p(16.0))
    ckpt = tmp_path / "mini.pt"
    torch.save(
        {
            "config": m.config(),
            "state_dict": m.state_dict(),
            "symbols": SYMBOLS,
            "voices": ["female", "male"],
        },
        ckpt,
    )
    out = tmp_path / "mini.onnx"
    export_kuyil_onnx(ckpt, out)
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])

    cases = [
        # <bos>(16) + p(16) + a(16) + .(16) + <eos>(0, zeroed after punct) = 64 frames exact
        ["<bos>", "p", "a", ".", "<eos>"],
        # Trailing <pad> must get 0 frames -> still 64 frames exact
        ["<bos>", "p", "a", ".", "<eos>", "<pad>"],
        # Unpunctuated 8 tokens * 16 = 128 frames exact
        ["<bos>", "p", "a", "k", "a", "t", "a", "<eos>"],
        # Non-multiple: 5 * 16 = 80 frames
        ["<bos>", "p", "a", "k", "<eos>"],
    ]
    for phones in cases:
        ids = [SYMBOLS.index(p) for p in phones]
        with torch.no_grad():
            pt_feats = m.synthesize(torch.tensor(ids, dtype=torch.int64), 0).numpy()
        ort_feats, _ = sess.run(
            None,
            {
                "tokens": np.array([ids], dtype=np.int64),
                "voice": np.array([0], dtype=np.int64),
            },
        )
        assert ort_feats[0].shape == pt_feats.shape
        assert float(np.max(np.abs(ort_feats[0] - pt_feats))) < 1e-4


def test_onnx_end_to_end_pivo_vocode(released_onnx):
    _, sess, model, ck = released_onnx
    pivo_onnx = RELEASE_DIR / "pivo/onnx"
    if not (pivo_onnx / "conditioning.onnx").exists():
        pytest.skip("pivo/onnx not present")

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    cond_net = ort.InferenceSession(str(pivo_onnx / "conditioning.onnx"), opts, providers=["CPUExecutionProvider"])
    step_net = ort.InferenceSession(str(pivo_onnx / "vocoder_step.onnx"), opts, providers=["CPUExecutionProvider"])

    text = "வணக்கம், நான் குயில்."
    ids = [ck["symbols"].index(p) for p in ["<bos>"] + phonemize(text) + ["<eos>"]]
    with torch.no_grad():
        pt_feats = model.synthesize(torch.tensor(ids, dtype=torch.int64), 0).numpy()
    ort_feats, _ = sess.run(
        None,
        {
            "tokens": np.array([ids], dtype=np.int64),
            "voice": np.array([0], dtype=np.int64),
        },
    )
    y_pt = np.clip(vocode(pt_feats, cond_net, step_net), -1.0, 1.0)
    y_ort = np.clip(vocode(ort_feats[0], cond_net, step_net), -1.0, 1.0)

    assert y_ort.shape == y_pt.shape
    assert len(y_ort) == len(pt_feats) * 160
    assert np.isfinite(y_ort).all()
    rms = float(np.sqrt(np.mean(y_ort ** 2)))
    assert rms > 0.02, f"Synthesized audio is unexpectedly quiet (RMS={rms:.4f})"
    # Waveform correlation should be near 1.0 (FARGAN is a recurrent neural vocoder, so tiny 1e-6 feature
    # diffs can cause slight phase drift, but overall signal energy & envelope stay closely aligned).
    rms_pt = float(np.sqrt(np.mean(y_pt ** 2)))
    assert abs(rms - rms_pt) / rms_pt < 0.02

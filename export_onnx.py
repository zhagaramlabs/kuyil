"""Export a Kuyil acoustic checkpoint or release folder to a standalone ONNX graph.

    python export_onnx.py release/kuyil-1.4m
    python export_onnx.py release/kuyil-1.4m --out release/kuyil-1.4m/onnx/kuyil_acoustic.onnx

Produces a single self-contained opset-17 ONNX model with zero custom ops, compatible with both
`onnxruntime` (Python/native) and `onnxruntime-web` (WASM/WebGPU in the browser):

  Inputs:
    tokens: int64[1, num_tokens]  — symbol IDs (e.g. [<bos>, ..., <eos>], at least 1 spoken phone)
    voice:  int64[1]              — voice ID (0 = female, 1 = male)

  Outputs:
    features:  float32[1, num_frames, 20] — denormalized FARGAN acoustic features (100 fps)
    durations: int64[1, num_tokens]       — predicted per-token frame durations
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

from frontend import phonemize
from model import AttentionBlock, Config, Kuyil


class KuyilOnnxWrapper(nn.Module):
    """Single-utterance (batch=1) export wrapper matching Kuyil.synthesize() with standard ONNX ops."""

    def __init__(self, model: Kuyil):
        super().__init__()
        self.m = model
        self.c = model.c
        hd = self.c.width // self.c.heads
        half = hd // 2
        freq = 10000.0 ** (-torch.arange(half, dtype=torch.float32) / half)
        self.register_buffer("rotary_freq", freq, persistent=False)

        w = self.c.window
        i = torch.arange(w)[:, None]
        j = torch.arange(2 * w)[None, :]
        self.register_buffer("local_rel_mask", ((j > i) & (j <= i + w))[None, None], persistent=False)
        self.register_buffer("local_diag_mask", (j == i + w)[None, None], persistent=False)

    def _rotary(self, x: torch.Tensor) -> torch.Tensor:
        # x: [1, H, T, hd]
        t = x.shape[2]
        half = x.shape[3] // 2
        pos = torch.arange(t, device=x.device, dtype=torch.float32)
        ang = pos.unsqueeze(1) * self.rotary_freq.unsqueeze(0)  # [T, half]
        cos = torch.cos(ang).to(x.dtype)
        sin = torch.sin(ang).to(x.dtype)
        a, b = x[..., :half], x[..., half:]
        return torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1)

    def _attn_block(self, b: AttentionBlock, x: torch.Tensor) -> torch.Tensor:
        a = b.attention
        t = x.shape[1]
        h_dim = b.h
        kv_dim = b.kv
        hd = b.hd
        width = h_dim * hd
        scale = 1.0 / math.sqrt(hd)

        h = b.norm1(x)
        q = a.q_norm(a.q(h).view(1, t, h_dim, hd)).transpose(1, 2)  # [1, H, T, hd]
        k = a.k_norm(a.k(h).view(1, t, kv_dim, hd)).transpose(1, 2)  # [1, kv, T, hd]
        v = a.v(h).view(1, t, kv_dim, hd).transpose(1, 2)  # [1, kv, T, hd]
        if b.rot:
            q = self._rotary(q)
            k = self._rotary(k)

        repeat = h_dim // kv_dim
        if repeat > 1:
            k = k.unsqueeze(2).expand(1, kv_dim, repeat, t, hd).reshape(1, h_dim, t, hd)
            v = v.unsqueeze(2).expand(1, kv_dim, repeat, t, hd).reshape(1, h_dim, t, hd)

        if b.window > 0:
            w = b.window
            n = (t + w - 1) // w
            padded_len = n * w
            pad = padded_len - t

            def to_blocks(z: torch.Tensor) -> torch.Tensor:
                return F.pad(z, (0, 0, 0, pad)).view(h_dim, n, w, hd).transpose(0, 1)  # [n, H, W, hd]

            def with_prev(blocks: torch.Tensor) -> torch.Tensor:
                prev = F.pad(blocks, (0, 0, 0, 0, 0, 0, 1, 0))[:-1]
                return torch.cat([prev, blocks], dim=2)  # [n, H, 2W, hd]

            qb = to_blocks(q)
            kb = with_prev(to_blocks(k))
            vb = with_prev(to_blocks(v))

            valid_padded = torch.arange(padded_len, device=x.device) < t
            ok_cur = valid_padded.view(n, w)
            ok_prev = F.pad(ok_cur, (0, 0, 1, 0))[:-1]
            ok = torch.cat([ok_prev, ok_cur], dim=1)  # [n, 2W]
            safe_mask = (self.local_rel_mask & ok.unsqueeze(1).unsqueeze(2)) | self.local_diag_mask

            scores = torch.matmul(qb, kb.transpose(-2, -1)) * scale
            scores = torch.where(safe_mask, scores, torch.full_like(scores, -1e9))
            attn = torch.softmax(scores, dim=-1)
            yb = torch.matmul(attn, vb)  # [n, H, W, hd]
            y = yb.transpose(0, 1).reshape(1, h_dim, padded_len, hd)[:, :, :t, :]
        else:
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            attn = torch.softmax(scores, dim=-1)
            y = torch.matmul(attn, v)

        x = x + a.out(y.transpose(1, 2).reshape(1, t, width))
        h = b.norm2(x)
        return x + b.down(F.silu(b.gate(h)) * b.up(h))

    def forward(self, tokens: torch.Tensor, voice: torch.Tensor):
        # Text encoder (batch=1, all tokens valid)
        x = self.m.tokens(tokens) + self.m.voices(voice).unsqueeze(1)  # [1, N, W]
        for b in self.m.text_blocks:
            if isinstance(b, AttentionBlock):
                x = self._attn_block(b, x)
            else:
                h = b.norm1(x).transpose(1, 2)
                x = x + b.norm2(F.silu(b.conv(h).transpose(1, 2)))
        enc = self.m.text_norm(x)

        # Duration predictor
        dh = self.m.durations.in_proj(enc)
        for layer, norm in zip(self.m.durations.layers, self.m.durations.norms):
            r = layer(dh.transpose(1, 2)).transpose(1, 2)
            dh = norm(dh + F.silu(r))
        logd = self.m.durations.out(dh).squeeze(-1)  # [1, N]

        # Duration postprocessing (exact match to Kuyil.synthesize)
        tok = tokens[0]
        d = torch.round(torch.exp(logd[0]) - 1.0).clamp(0.0, float(self.c.max_token_frames)).to(torch.int64)
        d = torch.where(tok >= 10, torch.clamp(d, min=1), d)
        d = torch.where(tok == 0, torch.zeros_like(d), d)
        prev_is_punct = (tok[:-1] >= 4) & (tok[:-1] < 10)
        eos_after_punct = (tok[1:] == 2) & prev_is_punct
        eos_mask = torch.cat([torch.zeros(1, dtype=torch.bool, device=tok.device), eos_after_punct], dim=0)
        d = torch.where(eos_mask, torch.zeros_like(d), d)

        # Length regulator & PiVo timing signals
        ends = torch.cumsum(d, dim=0)
        total_frames = ends[-1]
        t = torch.arange(total_frames, device=tokens.device, dtype=torch.int64)
        n_tok = tokens.shape[1]
        idx = (t.unsqueeze(1) >= ends.unsqueeze(0)).to(torch.int64).sum(dim=1).clamp(max=n_tok - 1)

        ex = enc[0].index_select(0, idx).unsqueeze(0)  # [1, F, W]
        starts = ends - d
        count = d.index_select(0, idx).to(torch.float32).clamp(min=1.0)
        frac = (t.to(torch.float32) - starts.index_select(0, idx).to(torch.float32) + 0.5) / count
        log_max = math.log1p(self.c.max_token_frames)
        ph = torch.stack([
            2.0 * frac - 1.0,
            torch.sin(math.pi * frac),
            torch.cos(math.pi * frac),
            torch.log(count + 1.0) / log_max,
        ], dim=-1).unsqueeze(0)  # [1, F, 4]

        # Causal local-window decoder
        dx = ex + self.m.phase_projection(ph)
        for b in self.m.decoder:
            dx = self._attn_block(b, dx)
        feats = self.m.feature_head(self.m.feature_norm(dx))
        feats = feats * self.m.feature_std + self.m.feature_mean
        return feats, d.unsqueeze(0)


def load_kuyil(checkpoint: Path):
    if checkpoint.is_dir():
        from safetensors.torch import load_file
        ck = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
        ck["state_dict"] = load_file(checkpoint / "model.safetensors")
    else:
        ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = Kuyil(Config(**ck["config"]))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck


def export_kuyil_onnx(checkpoint: Path, out_path: Path, opset: int = 17):
    model, ck = load_kuyil(checkpoint)
    wrapper = KuyilOnnxWrapper(model).eval()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Use a multi-token dummy input that produces >64 frames so both local-attention blocks are exercised.
    sample_phones = ["<bos>"] + phonemize("வணக்கம், நான் குயில்.") + ["<eos>"]
    sample_ids = [ck["symbols"].index(p) for p in sample_phones]
    dummy_tokens = torch.tensor([sample_ids], dtype=torch.int64)
    dummy_voice = torch.tensor([0], dtype=torch.int64)

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy_tokens, dummy_voice),
            str(out_path),
            export_params=True,
            opset_version=opset,
            do_constant_folding=True,
            input_names=["tokens", "voice"],
            output_names=["features", "durations"],
            dynamic_axes={
                "tokens": {1: "num_tokens"},
                "features": {1: "num_frames"},
                "durations": {1: "num_tokens"},
            },
            dynamo=False,
        )

    # Validate graph structure and ensure zero custom ops
    proto = onnx.load(str(out_path))
    onnx.checker.check_model(proto)
    domains = {n.domain for n in proto.graph.node if n.domain}
    assert not domains, f"Unexpected custom op domains: {domains}"
    ops = sorted({n.op_type for n in proto.graph.node})
    return proto, ops, model, ck


def verify_parity(out_path: Path, model: Kuyil, ck: dict):
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    tests = [
        ("வணக்கம்", "female"),
        ("வணக்கம், நான் குயில்.", "female"),
        ("வணக்கம், நான் குயில்.", "male"),
        ("நான் meeting-க்கு 10.30-க்கு வருவேன்!", "female"),
        ("தமிழ் மொழி இனிமையானது, உலகின் தொன்மையான செம்மொழிகளில் ஒன்றாகும்.", "male"),
    ]
    max_diff_all = 0.0
    for text, voice_name in tests:
        voice_id = ck["voices"].index(voice_name)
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
        assert ort_feats.shape == pt_feats.shape, f"Shape mismatch for {text!r}: {ort_feats.shape} vs {pt_feats.shape}"
        diff = float(np.max(np.abs(ort_feats - pt_feats)))
        max_diff_all = max(max_diff_all, diff)
        print(f"  [{voice_name:6s}] tokens={len(ids):3d} frames={len(ort_feats):4d} max_abs_diff={diff:.2e}  {text}")
    return max_diff_all


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path, default=Path("release/kuyil-1.4m"), nargs="?")
    ap.add_argument("--out", type=Path, help="Output .onnx path (default: <checkpoint>/onnx/kuyil_acoustic.onnx)")
    ap.add_argument("--opset", type=int, default=17)
    a = ap.parse_args()

    out_path = a.out or ((a.checkpoint / "onnx/kuyil_acoustic.onnx") if a.checkpoint.is_dir() else a.checkpoint.with_suffix(".onnx"))
    proto, ops, model, ck = export_kuyil_onnx(a.checkpoint, out_path, opset=a.opset)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Exported {out_path} ({out_path.stat().st_size:,} bytes / {size_mb:.2f} MB, opset {a.opset})")
    print(f"Unique ONNX ops ({len(ops)}): {', '.join(ops)}")
    max_diff = verify_parity(out_path, model, ck)
    print(f"Overall max_abs_diff vs PyTorch: {max_diff:.2e}")
    assert max_diff < 1e-4, f"Parity check failed: {max_diff}"

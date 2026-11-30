import json
import subprocess
import unicodedata
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import soundfile as sf

import prepare
from prepare import norm_text_for_split, split_of, verify_no_split_leak


def test_norm_text_for_split_normalizes_punctuation_symbols_spaces_and_case():
    assert norm_text_for_split("வணக்கம்,  நான் குயில்!") == "வணக்கம் நான் குயில்"
    assert norm_text_for_split("வணக்கம் நான் குயில்.") == "வணக்கம் நான் குயில்"
    assert norm_text_for_split("  Hello,  WORLD!! ₹100 ") == "hello world 100"
    # NFC vs NFD Tamil combining forms must normalize identically
    nfc = unicodedata.normalize("NFC", "கோயில்")
    nfd = unicodedata.normalize("NFD", "கோயில்")
    assert norm_text_for_split(nfc) == norm_text_for_split(nfd)


def test_split_of_groups_punctuation_and_spacing_variants_together():
    variants = [
        "வணக்கம், நான் குயில்.",
        "வணக்கம் நான் குயில்",
        "  வணக்கம்,   நான்   குயில்!  ",
        "\"வணக்கம், நான் குயில்.\"",
        unicodedata.normalize("NFD", "வணக்கம், நான் குயில்."),
    ]
    splits = {split_of(v) for v in variants}
    assert len(splits) == 1


def test_verify_no_split_leak_passes_and_catches_leaks():
    # Clean splits (including duplicates within the SAME split) pass
    clean = [
        {"split": "train", "text": "வணக்கம், உலகம்."},
        {"split": "train", "text": "வணக்கம் உலகம்"},
        {"split": "val", "text": "இன்று நல்ல நாள்."},
        {"split": "test", "text": "நாளை சந்திப்போம்."},
    ]
    verify_no_split_leak(clean)

    # Train/val leak differing only by comma & trailing punctuation
    with pytest.raises(AssertionError, match="train/val"):
        verify_no_split_leak([
            {"split": "train", "text": "வணக்கம், உலகம்."},
            {"split": "val", "text": "வணக்கம் உலகம்"},
        ])

    # Train/test leak
    with pytest.raises(AssertionError, match="train/test"):
        verify_no_split_leak([
            {"split": "train", "text": "வணக்கம், உலகம்."},
            {"split": "test", "text": "வணக்கம்  உலகம்!"},
        ])

    # Val/test leak
    with pytest.raises(AssertionError, match="val/test"):
        verify_no_split_leak([
            {"split": "val", "text": "இன்று நல்ல நாள்."},
            {"split": "test", "text": "இன்று நல்ல நாள்"},
        ])


def test_features_leaves_no_orphan_temps_on_failure(tmp_path):
    wav = tmp_path / "sample.wav"
    feat = tmp_path / "sample.npy"
    sf.write(wav, np.zeros(1600, dtype=np.float32), 16000, subtype="PCM_16")
    with mock.patch("prepare.subprocess.run", side_effect=subprocess.CalledProcessError(1, "fargan_demo")):
        with pytest.raises(subprocess.CalledProcessError):
            prepare.features(wav, feat)
    assert not list(tmp_path.glob("*.pcm"))
    assert not list(tmp_path.glob("*.f32"))
    assert not feat.exists()


def test_indictts_manifest_resplit_has_zero_leakage():
    manifest = Path(__file__).resolve().parent / "data/indictts/manifest.jsonl"
    if not manifest.exists():
        pytest.skip("local IndicTTS manifest not present")
    resplit = []
    with open(manifest, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            resplit.append({"split": split_of(r["text"]), "text": r["text"]})
    verify_no_split_leak(resplit)
    counts = {s: sum(r["split"] == s for r in resplit) for s in ("train", "val", "test")}
    assert counts["train"] > 0 and counts["val"] > 0 and counts["test"] > 0

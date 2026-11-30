"""Speak text with a trained Kuyil checkpoint through PiVo's FARGAN vocoder.

    python synth.py CKPT "வணக்கம், நான் குயில்." --voice female --out hello.wav   (CKPT: a .pt or a released folder)
    python synth.py CKPT --test data/indictts --out data/eval/<run>

The second form speaks every held-out test sentence in its own voice and writes run_asr.py manifests
for the synthesized audio (<out>/kuyil/test.tsv) and the original recordings (<out>/orig/test.tsv):
    cd ../oosai && .venv/bin/python eval/run_asr.py indicconformer --manifest ../kuyil/<out>/kuyil/test.tsv   (and orig)
oosai's eval/tts_samples.py also takes Kuyil (KUYIL_CKPT=... eval/tts_samples.py kuyil) for Tanglish and numbers.
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch

from frontend import phonemize
from model import Config, Kuyil
from prepare import corpus_dir
from resynth import vocode

PIVO = Path(__file__).resolve().parent / "models/pivo-1.4m"


def load(checkpoint, pivo=PIVO):
    """A training checkpoint (.pt) or a released model folder -> speak(text, voice) returning 16 kHz float
    audio, and the voice names. A released folder (release.py) carries its own copy of PiVo's vocoder."""
    if Path(checkpoint).is_dir():
        from safetensors.torch import load_file
        ck = json.loads((Path(checkpoint) / "config.json").read_text(encoding="utf-8"))
        ck["state_dict"], pivo = load_file(Path(checkpoint) / "model.safetensors"), Path(checkpoint) / "pivo"
    else:
        ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = Kuyil(Config(**ck["config"]))
    model.load_state_dict(ck["state_dict"])
    opts = ort.SessionOptions(); opts.intra_op_num_threads = 1
    cond_net, step = (ort.InferenceSession(f"{pivo}/onnx/{n}.onnx", opts, providers=["CPUExecutionProvider"])
                      for n in ("conditioning", "vocoder_step"))

    def speak(text, voice):
        ids = torch.tensor([ck["symbols"].index(p) for p in ["<bos>"] + phonemize(text) + ["<eos>"]])
        return np.clip(vocode(model.synthesize(ids, ck["voices"].index(voice)).numpy(), cond_net, step), -1, 1)

    return speak, ck["voices"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("text", nargs="?")
    ap.add_argument("--voice", default="female")
    ap.add_argument("--test", help="a prepare.py output dir: speak its test split")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if not a.test and a.text is None:
        ap.error("text is required unless --test is set")
    torch.set_num_threads(1)
    speak, voices = load(a.checkpoint)
    if not a.test:
        print(" ".join(phonemize(a.text)))
        t0 = time.time()
        y = speak(a.text, a.voice)
        out_path = Path(a.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(out_path, y, 16000, subtype="PCM_16")
        dt = time.time() - t0
        dur = len(y) / 16000
        rtf = f"{dt / dur:.3f}" if dur > 0 else "n/a"
        print(f"{dur:.2f} s of audio in {dt:.2f} s: real-time factor {rtf}")
    else:
        out, data = Path(a.out), Path(a.test)
        (out / "kuyil").mkdir(parents=True, exist_ok=True); (out / "orig").mkdir(exist_ok=True)
        secs = audio = 0.0
        with (open(out / "kuyil/test.tsv", "w", encoding="utf-8") as mk,
              open(out / "orig/test.tsv", "w", encoding="utf-8") as mo,
              open(data / "manifest.jsonl", encoding="utf-8") as mf):
            for line in mf:
                r = json.loads(line)
                if r["split"] != "test":
                    continue
                voice = voices[r["voice"]]
                t0 = time.time()
                y = speak(r["text"], voice)
                secs += time.time() - t0; audio += len(y) / 16000
                wav = (out / "kuyil" / f"{r['id']}.wav").resolve()
                sf.write(wav, y, 16000, subtype="PCM_16")
                mk.write(f"{r['id']}\t{wav}\t{r['text']}\n")
                rel = Path(corpus_dir(voice, r["id"])) / f"{r['id']}.wav"
                orig_wav = data / "corpus_eval" / rel
                if not orig_wav.exists():
                    orig_wav = data / "corpus" / rel
                mo.write(f"{r['id']}\t{orig_wav.resolve()}\t{r['text']}\n")
        rtf = f"{secs / audio:.3f}" if audio > 0 else "n/a"
        print(f"{audio:.0f} s of test audio in {secs:.0f} s: real-time factor {rtf} (one CPU thread)")

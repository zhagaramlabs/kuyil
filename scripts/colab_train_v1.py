#!/usr/bin/env python3
"""Standalone CLI runner for Kuyil v1 clean 0%-leak training on Google Colab / SSH GPUs.

Launches the Kuyil v1 size/seed ladder (1.4m / 5m / 20m) directly from a Colab terminal
or VS Code SSH session with zero notebook cell clicking:
  - Preflights CUDA GPU availability (fails fast on CPU-only runtimes).
  - Restores/downloads clean `indictts_v1.pt` + `manifest.jsonl` from Cloudflare R2 or Drive.
  - Enforces `weights_only=True` and `prepare.verify_no_split_leak` (0% cross-split overlap).
  - Runs resumable `train.py` (`--resume <run_dir>/last.pt`) with periodic R2/Drive sync.
  - Optionally runs held-out IndicConformer WER/CER evaluation (`--eval`) and verified
    `safetensors` release packaging (`--pack-release`).

R2 credentials are read strictly from environment variables (never hardcoded):
  - R2_ZD_ACCESS_KEY
  - R2_ZD_SECRET_KEY (or R2_ZD_SECRET_ACCESS_KEY)
  - R2_ZD_ENDPOINT (or R2_ZD_S3_ENDPOINT)
  - R2_ZD_BUCKET (default: zhagaram-data)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any

# Ensure kuyil repo root is importable regardless of current working directory
SCRIPT_DIR = Path(__file__).resolve().parent
KUYIL_ROOT = SCRIPT_DIR.parent
if str(KUYIL_ROOT) not in sys.path:
    sys.path.insert(0, str(KUYIL_ROOT))

# Exact model size ladder matching kuyil/run_ladder.sh
SIZE_ARGS: dict[str, list[str]] = {
    "1.4m": [],
    "5m": [
        "--width", "192",
        "--ff-width", "512",
        "--text-layers", "8",
        "--decoder-layers", "4",
        "--duration-width", "128",
    ],
    "20m": [
        "--width", "384",
        "--ff-width", "1024",
        "--heads", "8",
        "--kv-heads", "4",
        "--text-layers", "10",
        "--decoder-layers", "6",
        "--duration-width", "256",
    ],
}

VOCODER_PARAMS = 816_597


def get_r2_config(prefix: str) -> dict[str, Any]:
    """Read Cloudflare R2 credentials from environment variables."""
    access_key = os.environ.get("R2_ZD_ACCESS_KEY", "").strip()
    secret_key = (
        os.environ.get("R2_ZD_SECRET_KEY")
        or os.environ.get("R2_ZD_SECRET_ACCESS_KEY")
        or ""
    ).strip()
    endpoint = (
        os.environ.get("R2_ZD_ENDPOINT")
        or os.environ.get("R2_ZD_S3_ENDPOINT")
        or ""
    ).strip()
    bucket = os.environ.get("R2_ZD_BUCKET", "zhagaram-data").strip() or "zhagaram-data"
    enabled = bool(access_key and secret_key and endpoint)
    return {
        "enabled": enabled,
        "access_key": access_key,
        "secret_key": secret_key,
        "endpoint": endpoint,
        "bucket": bucket,
        "prefix": prefix.strip("/"),
    }


def make_r2_client(r2_cfg: dict[str, Any]):
    if not r2_cfg["enabled"]:
        return None
    import boto3

    return boto3.client(
        "s3",
        endpoint_url=r2_cfg["endpoint"],
        aws_access_key_id=r2_cfg["access_key"],
        aws_secret_access_key=r2_cfg["secret_key"],
        region_name="auto",
    )


class CloudSync:
    """Atomic sync between local workspace, optional Google Drive, and optional Cloudflare R2."""

    def __init__(self, r2_cfg: dict[str, Any], drive_dir: Path | None = None):
        self.r2_cfg = r2_cfg
        self.drive_dir = Path(drive_dir) if drive_dir else None
        if self.drive_dir is not None:
            self.drive_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    @property
    def targets_label(self) -> str:
        parts = []
        if self.drive_dir is not None:
            parts.append(f"Drive({self.drive_dir})")
        if self.r2_cfg["enabled"]:
            parts.append(f"R2(s3://{self.r2_cfg['bucket']}/{self.r2_cfg['prefix']})")
        return " + ".join(parts) if parts else "local-only"

    def upload_dir(self, local_dir: Path, rel_subpath: str) -> int:
        local_dir = Path(local_dir)
        if not local_dir.exists():
            return 0
        rel_subpath = rel_subpath.strip("/")
        uploaded = 0
        with self._lock:
            if self.drive_dir is not None:
                drive_dst = self.drive_dir / rel_subpath
                drive_dst.mkdir(parents=True, exist_ok=True)
                for src in local_dir.rglob("*"):
                    if not src.is_file() or src.name.endswith(".tmp"):
                        continue
                    dst = drive_dst / src.relative_to(local_dir)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    tmp = dst.with_suffix(dst.suffix + ".tmp")
                    shutil.copy2(src, tmp)
                    tmp.replace(dst)
                    uploaded += 1

            client = make_r2_client(self.r2_cfg)
            if client is not None:
                for src in local_dir.rglob("*"):
                    if not src.is_file() or src.name.endswith(".tmp"):
                        continue
                    rel = src.relative_to(local_dir).as_posix()
                    key = f"{self.r2_cfg['prefix']}/{rel_subpath}/{rel}" if rel_subpath else f"{self.r2_cfg['prefix']}/{rel}"
                    client.upload_file(str(src), self.r2_cfg["bucket"], key)
                    uploaded += 1
        return uploaded

    def download_file_if_missing(self, rel_key: str, local_dst: Path) -> bool:
        local_dst = Path(local_dst)
        if local_dst.exists():
            return True
        local_dst.parent.mkdir(parents=True, exist_ok=True)
        rel_key = rel_key.lstrip("/")

        if self.drive_dir is not None:
            drive_src = self.drive_dir / rel_key
            if drive_src.is_file():
                shutil.copy2(drive_src, local_dst)
                print(f"[restore] Copied {drive_src} -> {local_dst}", flush=True)
                return True

        client = make_r2_client(self.r2_cfg)
        if client is not None:
            s3_key = f"{self.r2_cfg['prefix']}/{rel_key}"
            try:
                tmp = local_dst.with_suffix(local_dst.suffix + ".tmp")
                client.download_file(self.r2_cfg["bucket"], s3_key, str(tmp))
                tmp.replace(local_dst)
                print(f"[restore] Downloaded s3://{self.r2_cfg['bucket']}/{s3_key} -> {local_dst}", flush=True)
                return True
            except Exception as exc:
                print(f"[restore] R2 object not found at {s3_key}: {exc}", flush=True)
        return False

    def restore_dir(self, rel_subpath: str, local_dir: Path) -> int:
        local_dir = Path(local_dir)
        local_dir.mkdir(parents=True, exist_ok=True)
        rel_subpath = rel_subpath.strip("/")
        restored = 0

        if self.drive_dir is not None:
            drive_src = self.drive_dir / rel_subpath
            if drive_src.exists():
                for src in drive_src.rglob("*"):
                    if not src.is_file() or src.name.endswith(".tmp"):
                        continue
                    dst = local_dir / src.relative_to(drive_src)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    if not dst.exists() or src.stat().st_mtime > dst.stat().st_mtime:
                        shutil.copy2(src, dst)
                        restored += 1

        if restored == 0 and self.r2_cfg["enabled"]:
            client = make_r2_client(self.r2_cfg)
            assert client is not None
            prefix = f"{self.r2_cfg['prefix']}/{rel_subpath}/"
            paginator = client.get_paginator("list_objects_v2")
            for page in paginator.paginate(Bucket=self.r2_cfg["bucket"], Prefix=prefix):
                for obj in page.get("Contents", []):
                    key = obj["Key"]
                    rel = key[len(prefix):]
                    if not rel or rel.endswith("/"):
                        continue
                    dst = local_dir / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    if not dst.exists():
                        tmp = dst.with_suffix(dst.suffix + ".tmp")
                        client.download_file(self.r2_cfg["bucket"], key, str(tmp))
                        tmp.replace(dst)
                        restored += 1
        return restored


class PeriodicSyncer:
    """Background daemon that syncs checkpoints to Drive/R2 every `interval_sec`."""

    def __init__(self, cloud: CloudSync, local_dir: Path, rel_subpath: str, interval_sec: float):
        self.cloud = cloud
        self.local_dir = Path(local_dir)
        self.rel_subpath = rel_subpath
        self.interval_sec = max(30.0, float(interval_sec))
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        if self.cloud.drive_dir is None and not self.cloud.r2_cfg["enabled"]:
            return
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_sec):
            try:
                n = self.cloud.upload_dir(self.local_dir, self.rel_subpath)
                ts = time.strftime("%H:%M:%S")
                print(f"[sync {ts}] Backed up {n} file(s) from {self.local_dir} -> {self.cloud.targets_label}", flush=True)
            except Exception as exc:
                print(f"[sync WARNING] Periodic backup failed: {exc}", flush=True)

    def stop_and_flush(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=30)
        if self.cloud.drive_dir is not None or self.cloud.r2_cfg["enabled"]:
            try:
                n = self.cloud.upload_dir(self.local_dir, self.rel_subpath)
                print(f"[sync final] Flushed {n} file(s) from {self.local_dir} -> {self.cloud.targets_label}", flush=True)
            except Exception as exc:
                print(f"[sync WARNING] Final flush failed: {exc}", flush=True)


def preflight_cuda() -> dict[str, Any]:
    """Fail fast if no CUDA GPU is attached."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU not detected (torch.cuda.is_available() == False). "
            "Attach an L4/A100/H100 GPU runtime before launching Kuyil v1 training."
        )
    props = torch.cuda.get_device_properties(0)
    info = {
        "name": props.name,
        "vram_gb": round(props.total_memory / (1024 ** 3), 1),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }
    print(
        f"[preflight] GPU={info['name']} ({info['vram_gb']} GB VRAM) | "
        f"PyTorch={info['torch']} | CUDA={info['cuda']}",
        flush=True,
    )
    return info


def _norm_tamil_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"[^\w\u0b80-\u0bff]+", " ", text.lower())
    return " ".join(text.split())


def ensure_data_and_verify_zero_leak(
    pack_path: Path,
    manifest_path: Path,
    cloud: CloudSync,
) -> dict[str, int]:
    """Ensure pack + manifest exist (fetching from Drive/R2 if missing) and verify 0% split leak."""
    import torch
    import prepare

    if not pack_path.exists():
        candidates = [f"data/{pack_path.name}", pack_path.name]
        for key in candidates:
            if cloud.download_file_if_missing(key, pack_path):
                break
    if not pack_path.exists():
        raise FileNotFoundError(
            f"Training pack not found at {pack_path} and could not be restored from {cloud.targets_label}. "
            f"Upload `{pack_path.name}` to r2:{cloud.r2_cfg['bucket']}/{cloud.r2_cfg['prefix']}/data/{pack_path.name} "
            "or pass --pack <path>."
        )

    if not manifest_path.exists():
        for key in (
            f"data/{manifest_path.parent.name}/manifest.jsonl",
            "data/indictts_v1/manifest.jsonl",
            "data/indictts/manifest.jsonl",
            "data/manifest.jsonl",
        ):
            if cloud.download_file_if_missing(key, manifest_path):
                break

    pack = torch.load(pack_path, map_location="cpu", weights_only=True)
    utts = pack["utterances"]
    split_counts = {s: sum(1 for u in utts if u["split"] == s) for s in ("train", "val", "test")}
    print(f"[verify] Loaded {pack_path} (weights_only=True): {len(utts)} utterances -> {split_counts}", flush=True)
    assert all(split_counts[s] > 0 for s in ("train", "val", "test")), f"Missing split in pack: {split_counts}"

    if manifest_path.exists():
        rows = [
            json.loads(line)
            for line in manifest_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if hasattr(prepare, "verify_no_split_leak"):
            prepare.verify_no_split_leak(rows)
            print("[verify] prepare.verify_no_split_leak PASSED.", flush=True)

        by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
        id_to_split: dict[str, str] = {}
        for r in rows:
            sp = r["split"]
            id_to_split[r["id"]] = sp
            if sp in by_split:
                by_split[sp].add(_norm_tamil_text(r["text"]))
        tv = by_split["train"] & by_split["val"]
        tt = by_split["train"] & by_split["test"]
        vt = by_split["val"] & by_split["test"]
        assert not (tv or tt or vt), (
            f"SPLIT LEAK DETECTED! train∩val={len(tv)}, train∩test={len(tt)}, val∩test={len(vt)}"
        )
        mismatches = sum(1 for u in utts if u["id"] in id_to_split and id_to_split[u["id"]] != u["split"])
        assert mismatches == 0, f"{mismatches} pack utterances disagree with {manifest_path} splits!"
        print(f"[verify] Zero-leak manifest gate PASSED ({len(rows)} rows, 0 overlaps, 0 mismatches).", flush=True)
    else:
        tok_by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
        for u in utts:
            sig = hashlib.sha1(u["tokens"].numpy().tobytes()).hexdigest()
            tok_by_split[u["split"]].add(sig)
        assert not (
            (tok_by_split["train"] & tok_by_split["val"])
            or (tok_by_split["train"] & tok_by_split["test"])
            or (tok_by_split["val"] & tok_by_split["test"])
        ), "SPLIT LEAK DETECTED in pack token sequences!"
        print("[verify] Zero-leak token-sequence gate PASSED (manifest.jsonl absent).", flush=True)

    return split_counts


def completed_epochs(run_dir: Path) -> int:
    import torch

    last_ckpt = run_dir / "last.pt"
    if not last_ckpt.exists():
        return 0
    ck = torch.load(last_ckpt, map_location="cpu", weights_only=True)
    return int(ck.get("epoch", -1)) + 1


def train_py_supports_resume(train_py: Path) -> bool:
    out = subprocess.check_output([sys.executable, str(train_py), "--help"], text=True)
    return "--resume" in out


def run_eval(
    best_runs: dict[str, dict[str, Any]],
    indic_dir: Path,
    eval_root: Path,
    cloud: CloudSync,
) -> dict[str, Any]:
    """Synthesize held-out test split and score WER/CER with IndicConformer-600M."""
    import soundfile as sf
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModel
    from uraikal.score import error_rates
    from uraikal.text import normalize

    pivo_dir = KUYIL_ROOT / "models/pivo-1.4m"
    if not (pivo_dir / "onnx/vocoder_step.onnx").exists():
        print("[eval] Downloading empero-ai/PiVo-1.4M vocoder (revision 515d84f)...", flush=True)
        snapshot_download(
            repo_id="empero-ai/PiVo-1.4M",
            revision="515d84f",
            local_dir=str(pivo_dir),
            allow_patterns=["onnx/*", "LICENSE", "NOTICE", "LICENSES/*"],
        )
        (pivo_dir / "REVISION").write_text("515d84f\n", encoding="utf-8")

    hf_token = os.environ.get("HF_TOKEN", "").strip() or None
    print("[eval] Loading ai4bharat/indic-conformer-600m-multilingual ...", flush=True)
    asr_model = AutoModel.from_pretrained(
        "ai4bharat/indic-conformer-600m-multilingual",
        trust_remote_code=True,
        token=hf_token,
    )
    asr_device = "cuda" if torch.cuda.is_available() else "cpu"
    asr_model = asr_model.to(asr_device).eval()

    def score_tsv(tsv_path: Path) -> dict[str, Any]:
        rows = list(csv.reader(tsv_path.read_text(encoding="utf-8").splitlines(), delimiter="\t"))
        pairs = []
        t0 = time.perf_counter()
        for uid, wav_path, ref in rows:
            wav, sr = sf.read(wav_path, dtype="float32")
            assert sr == 16000, f"Expected 16 kHz wav, got {sr} for {uid}"
            with torch.no_grad():
                hyp = asr_model(torch.from_numpy(wav).unsqueeze(0).to(asr_device), "ta", "rnnt")
            pairs.append((normalize(ref), normalize(hyp)))
        rates = error_rates(pairs)
        return {
            "n": len(rows),
            "wer": round(rates["wer"] * 100.0, 2),
            "cer": round(rates["cer"] * 100.0, 2),
            "seconds": round(time.perf_counter() - t0, 1),
        }

    eval_root.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    orig_scored = None
    synth_py = KUYIL_ROOT / "synth.py"

    for size, info in best_runs.items():
        out_dir = eval_root / info["run"]
        subprocess.run(
            [
                sys.executable, str(synth_py),
                str(info["ckpt"]),
                "--test", str(indic_dir),
                "--out", str(out_dir),
            ],
            cwd=str(KUYIL_ROOT),
            check=True,
        )
        if orig_scored is None:
            orig_scored = score_tsv(out_dir / "orig/test.tsv")
            print(
                f"[eval] Original recordings -> WER {orig_scored['wer']:.2f}% | "
                f"CER {orig_scored['cer']:.2f}% (n={orig_scored['n']})",
                flush=True,
            )
        kuyil_scored = score_tsv(out_dir / "kuyil/test.tsv")
        summary[size] = {"run": info["run"], "orig": orig_scored, "kuyil": kuyil_scored}
        print(
            f"[eval] Kuyil v1 {size:>4s} ({info['run']}) -> "
            f"WER {kuyil_scored['wer']:.2f}% | CER {kuyil_scored['cer']:.2f}% (n={kuyil_scored['n']})",
            flush=True,
        )

    (eval_root / "eval_v1_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    cloud.upload_dir(eval_root, "eval")
    return summary


def run_pack_release(
    best_runs: dict[str, dict[str, Any]],
    runs_dir: Path,
    eval_summary: dict[str, Any],
    cloud: CloudSync,
) -> dict[str, Path]:
    """Package verified safetensors release folders via release.py and verify bit-exact parity."""
    import numpy as np
    import torch
    from safetensors.torch import load_file

    import release as kuyil_release
    from synth import load as load_kuyil

    release_v1_root = KUYIL_ROOT / "release_v1"
    release_v1_root.mkdir(parents=True, exist_ok=True)
    data_runs = KUYIL_ROOT / "data/runs"
    data_runs.mkdir(parents=True, exist_ok=True)
    packed: dict[str, Path] = {}

    for size, info in best_runs.items():
        target_dir = data_runs / info["run"]
        if target_dir.exists() or target_dir.is_symlink():
            if target_dir.is_symlink():
                target_dir.unlink()
            else:
                shutil.rmtree(target_dir)
        shutil.copytree(runs_dir / info["run"], target_dir)

        ck = torch.load(target_dir / "best.pt", map_location="cpu", weights_only=True)
        assert "state_dict" in ck and "config" in ck, f"Malformed checkpoint for {size}"

        k_metrics = eval_summary.get(size, {}).get("kuyil")
        total_params = int(ck["params"]) + VOCODER_PARAMS
        kuyil_release.SIZES[size] = {
            "run": info["run"],
            "total": f"{total_params:,}",
            "wer": f"{k_metrics['wer']:.1f}%" if k_metrics else "pending",
            "cer": f"{k_metrics['cer']:.1f}%" if k_metrics else "pending",
            "name": f"{size.upper()} v1 (clean 0%-leak split)",
        }

        prev_cwd = Path.cwd()
        try:
            os.chdir(KUYIL_ROOT)
            kuyil_release.release(size)
        finally:
            os.chdir(prev_cwd)

        src_rel = KUYIL_ROOT / "release" / f"kuyil-{size}"
        dst_rel = release_v1_root / f"kuyil-v1-{size}"
        if dst_rel.exists():
            shutil.rmtree(dst_rel)
        shutil.copytree(src_rel, dst_rel)

        st_path = dst_rel / "model.safetensors"
        assert st_path.exists(), f"Missing {st_path}"
        tensors = load_file(str(st_path))
        assert len(tensors) == len(ck["state_dict"]), "Tensor count mismatch in safetensors export"
        bad_pickles = list(dst_rel.rglob("*.pt")) + list(dst_rel.rglob("*.pth")) + list(dst_rel.rglob("*.pkl"))
        assert not bad_pickles, f"Pickle artifacts found in release folder: {bad_pickles}"

        speak_ckpt, voices = load_kuyil(target_dir / "best.pt")
        speak_rel, _ = load_kuyil(dst_rel)
        for v in voices:
            assert np.array_equal(speak_ckpt(kuyil_release.SAMPLE, v), speak_rel(kuyil_release.SAMPLE, v)), (
                f"Bit-exact audio parity failed for {size}/{v}"
            )
        packed[size] = dst_rel
        print(f"[release] Verified {dst_rel} (safetensors OK, 0 pickles, bit-exact parity OK)", flush=True)

    cloud.upload_dir(release_v1_root, "release")
    return packed


def print_summary_table(
    run_records: list[dict[str, Any]],
    best_runs: dict[str, dict[str, Any]],
    eval_summary: dict[str, Any],
    packed_releases: dict[str, Path],
) -> None:
    print("\n" + "=" * 96)
    print("KUYIL V1 TRAINING SUMMARY")
    print("=" * 96)
    header = f"{'Run':<12} {'Status':<10} {'Epochs':<8} {'Best Val':<10} {'Params':<12} {'Minutes':<8} {'WER / CER':<16} {'Best?'}"
    print(header)
    print("-" * 96)
    best_names = {info["run"] for info in best_runs.values()}
    for rec in run_records:
        size = rec["size"]
        is_best = "YES" if rec["run"] in best_names else ""
        ev = eval_summary.get(size, {}).get("kuyil") if is_best else None
        ev_str = f"{ev['wer']:.2f}% / {ev['cer']:.2f}%" if ev else "-"
        val_str = f"{rec['best_val']:.4f}" if rec["best_val"] is not None else "-"
        params_str = f"{rec['params']:,}" if rec["params"] else "-"
        print(
            f"{rec['run']:<12} {rec['status']:<10} {rec['epochs']:<8} "
            f"{val_str:<10} {params_str:<12} {rec['minutes']:<8.1f} {ev_str:<16} {is_best}"
        )
    if packed_releases:
        print("-" * 96)
        for size, path in packed_releases.items():
            print(f"Release [{size}]: {path}")
    print("=" * 96 + "\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Standalone CLI runner for Kuyil v1 0%-leak GPU training, R2/Drive sync, eval, and release.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument(
        "--sizes",
        nargs="+",
        default=["1.4m", "5m", "20m"],
        choices=["1.4m", "5m", "20m"],
        help="Model sizes to train in the Kuyil ladder.",
    )
    ap.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 43, 44],
        help="Random seeds to train per size.",
    )
    ap.add_argument(
        "--pack",
        default="data/indictts_v1.pt",
        help="Path to clean v1 IndicTTS pack (.pt), relative to kuyil root or absolute.",
    )
    ap.add_argument(
        "--manifest",
        default=None,
        help="Optional path to manifest.jsonl (auto-detected under data/indictts_v1/ or data/indictts/).",
    )
    ap.add_argument(
        "--runs-dir",
        default="runs",
        help="Local directory for training runs and checkpoints.",
    )
    ap.add_argument(
        "--r2-prefix",
        default="kuyil/v1",
        help="Cloudflare R2 key prefix for data restore and checkpoint sync.",
    )
    ap.add_argument(
        "--sync-minutes",
        type=float,
        default=10.0,
        help="Interval in minutes for background checkpoint sync to R2/Drive.",
    )
    ap.add_argument(
        "--drive-dir",
        default=None,
        help="Optional Google Drive directory for durable checkpoint & artifact sync.",
    )
    ap.add_argument(
        "--eval",
        action="store_true",
        help="Run held-out IndicConformer-600M WER/CER evaluation after training.",
    )
    ap.add_argument(
        "--pack-release",
        action="store_true",
        help="Package best seed per size into verified safetensors release via release.py.",
    )
    ap.add_argument("--epochs", type=int, default=90, help="Training epochs per run.")
    ap.add_argument("--batch", type=int, default=8, help="Batch size for train.py.")
    ap.add_argument("--lr", type=float, default=3e-4, help="Peak learning rate.")
    ap.add_argument("--warmup", type=int, default=200, help="Warmup steps.")
    ap.add_argument("--max-frames", type=int, default=3000, help="Max utterance frames (PiVo: 3000).")
    ap.add_argument("--max-steps", type=int, default=0, help="Optional max steps (>0 for smoke tests).")
    return ap.parse_args(argv)


def _resolve_path(p: str | Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (KUYIL_ROOT / path)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    os.environ.setdefault("OMP_NUM_THREADS", "4")

    preflight_cuda()

    r2_cfg = get_r2_config(args.r2_prefix)
    drive_dir = Path(args.drive_dir) if args.drive_dir else None
    cloud = CloudSync(r2_cfg, drive_dir=drive_dir)
    print(f"[storage] Sync targets: {cloud.targets_label}", flush=True)

    pack_path = _resolve_path(args.pack)
    if args.manifest:
        manifest_path = _resolve_path(args.manifest)
    else:
        cand_v1 = KUYIL_ROOT / "data/indictts_v1/manifest.jsonl"
        cand_v0 = KUYIL_ROOT / "data/indictts/manifest.jsonl"
        manifest_path = cand_v1 if cand_v1.exists() else cand_v0

    ensure_data_and_verify_zero_leak(pack_path, manifest_path, cloud)

    runs_dir = _resolve_path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    restored_n = cloud.restore_dir("runs", runs_dir)
    if restored_n:
        print(f"[restore] Restored {restored_n} prior run file(s) into {runs_dir}", flush=True)

    train_py = KUYIL_ROOT / "train.py"
    supports_resume = train_py_supports_resume(train_py)
    print(f"[train] train.py --resume supported: {supports_resume}", flush=True)

    import torch

    syncer = PeriodicSyncer(cloud, runs_dir, "runs", interval_sec=args.sync_minutes * 60.0)
    syncer.start()

    run_records: list[dict[str, Any]] = []
    try:
        for size in args.sizes:
            for seed in args.seeds:
                run_name = f"{size}-s{seed}"
                run_dir = runs_dir / run_name
                run_dir.mkdir(parents=True, exist_ok=True)

                done_ep = completed_epochs(run_dir)
                t0 = time.time()
                status = "trained"

                if args.max_steps == 0 and done_ep >= args.epochs:
                    print(f"[skip] {run_name} already completed {done_ep}/{args.epochs} epochs.", flush=True)
                    status = "skipped"
                else:
                    cmd = [
                        sys.executable,
                        str(train_py),
                        str(pack_path),
                        str(run_dir),
                        "--seed", str(seed),
                        "--epochs", str(args.epochs),
                        "--batch", str(args.batch),
                        "--lr", str(args.lr),
                        "--warmup", str(args.warmup),
                        "--max-frames", str(args.max_frames),
                        *SIZE_ARGS[size],
                    ]
                    if args.max_steps > 0:
                        cmd += ["--max-steps", str(args.max_steps)]

                    last_ckpt = run_dir / "last.pt"
                    if last_ckpt.exists():
                        if supports_resume:
                            cmd += ["--resume", str(last_ckpt)]
                            print(f"[resume] {run_name} from epoch {done_ep} ({last_ckpt})", flush=True)
                        else:
                            print(f"[warn] {last_ckpt} exists but train.py lacks --resume; starting fresh.", flush=True)

                    print(f"\n=== Training {run_name} ===", flush=True)
                    print("Command:", " ".join(cmd), flush=True)
                    proc = subprocess.Popen(
                        cmd,
                        cwd=str(KUYIL_ROOT),
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        bufsize=1,
                    )
                    assert proc.stdout is not None
                    for line in proc.stdout:
                        print(f"[{run_name}] {line}", end="", flush=True)
                    rc = proc.wait()
                    if rc != 0:
                        raise RuntimeError(f"Training failed for {run_name} with exit code {rc}")
                    cloud.upload_dir(run_dir, f"runs/{run_name}")
                    done_ep = completed_epochs(run_dir)

                best_ckpt = run_dir / "best.pt"
                best_val = None
                params = 0
                if best_ckpt.exists():
                    ck = torch.load(best_ckpt, map_location="cpu", weights_only=True)
                    best_val = float(ck["val"])
                    params = int(ck["params"])

                run_records.append(
                    {
                        "size": size,
                        "seed": seed,
                        "run": run_name,
                        "status": status,
                        "epochs": done_ep,
                        "best_val": best_val,
                        "params": params,
                        "minutes": (time.time() - t0) / 60.0,
                        "ckpt": best_ckpt,
                    }
                )
    finally:
        syncer.stop_and_flush()

    best_runs: dict[str, dict[str, Any]] = {}
    for size in args.sizes:
        candidates = [r for r in run_records if r["size"] == size and r["best_val"] is not None]
        if candidates:
            winner = min(candidates, key=lambda r: r["best_val"])
            best_runs[size] = winner

    eval_summary: dict[str, Any] = {}
    if args.eval:
        if not best_runs:
            raise RuntimeError("Cannot run --eval: no completed best.pt checkpoints found.")
        eval_summary = run_eval(best_runs, manifest_path.parent, KUYIL_ROOT / "data/eval_v1", cloud)

    packed_releases: dict[str, Path] = {}
    if args.pack_release:
        if not best_runs:
            raise RuntimeError("Cannot run --pack-release: no completed best.pt checkpoints found.")
        packed_releases = run_pack_release(best_runs, runs_dir, eval_summary, cloud)

    print_summary_table(run_records, best_runs, eval_summary, packed_releases)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

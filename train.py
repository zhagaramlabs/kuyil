"""Train Kuyil on a pack from pack.py with PiVo's supervised recipe. Needs only torch and model.py.

    python train.py indictts.pt runs/1.4m-s42                       # PiVo's sizes, ~585k parameters
    python train.py indictts.pt runs/5m-s42 --width 192 --ff-width 512 --text-layers 8 --decoder-layers 4

Loss: smooth-L1 on normalized features + 0.1 x squared error on log(1 + duration frames).
AdamW, lr 3e-4 with 200 warm-up updates then cosine decay, batch 8, gradient clipping at 1.
Each epoch logs to log.jsonl and saves last.pt; the lowest validation loss is kept as best.pt.
Not done yet: PiVo's 1,200-update adversarial refinement.
"""
import argparse, json, math, os, random, time
from pathlib import Path

import torch
import torch.nn.functional as F

from model import Config, Kuyil, aligned_vocab


def save_atomic(obj, path: Path):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def make_scheduler(opt, warmup, steps_total):
    w = max(warmup, 1)
    total = max(steps_total, 1)
    return torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / w) * (
        0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / total)))))


def batches(utts, size, shuffle):
    """Random batches of similar length (sorted within shuffled pools of 50 batches) to cut padding."""
    order = list(range(len(utts)))
    if shuffle:
        random.shuffle(order)
        pool = 50 * size
        order = [j for i in range(0, len(order), pool)
                 for j in sorted(order[i : i + pool], key=lambda j: len(utts[j]["features"]))]
    groups = [order[i : i + size] for i in range(0, len(order), size)]
    if shuffle:
        random.shuffle(groups)
    for g in groups:
        yield [utts[j] for j in g]


def collate(batch, device):
    n, f = max(len(u["tokens"]) for u in batch), max(len(u["features"]) for u in batch)
    tok = torch.zeros(len(batch), n, dtype=torch.long)
    dur = torch.zeros(len(batch), n, dtype=torch.long)
    feat = torch.zeros(len(batch), f, 20)
    for i, u in enumerate(batch):
        tok[i, : len(u["tokens"])] = u["tokens"].long()
        dur[i, : len(u["durations"])] = u["durations"].long()
        feat[i, : len(u["features"])] = u["features"].float()
    voice = torch.tensor([u["voice"] for u in batch])
    lengths = torch.tensor([len(u["tokens"]) for u in batch])
    return [x.to(device) for x in (tok, dur, feat, voice, lengths)]


def losses(model, tok, dur, feat, voice, lengths):
    enc, logd, valid = model.encode(tok, voice, lengths)
    pred, fvalid = model.decode(enc, dur)
    target = (feat - model.feature_mean) / model.feature_std
    lf = F.smooth_l1_loss(pred[fvalid], target[:, : pred.shape[1]][fvalid])
    ld = F.mse_loss(logd[valid], torch.log1p(dur[valid].float()))
    return lf + 0.1 * ld, lf, ld


@torch.no_grad()
def evaluate(model, val, batch_size, device):
    """Exact frame-weighted feature loss and token-weighted duration loss over validation utterances."""
    model.eval()
    lf_sum = ld_sum = 0.0
    n_frames = n_toks = 0
    for b in batches(val, batch_size, False):
        tok, dur, feat, voice, lengths = collate(b, device)
        enc, logd, valid = model.encode(tok, voice, lengths)
        pred, fvalid = model.decode(enc, dur)
        target = (feat - model.feature_mean) / model.feature_std
        nf = int(fvalid.sum().item())
        nt = int(valid.sum().item())
        if nf:
            lf_sum += F.smooth_l1_loss(pred[fvalid], target[:, : pred.shape[1]][fvalid]).item() * nf
            n_frames += nf
        if nt:
            ld_sum += F.mse_loss(logd[valid], torch.log1p(dur[valid].float())).item() * nt
            n_toks += nt
    vf = lf_sum / max(n_frames, 1)
    vd = ld_sum / max(n_toks, 1)
    return vf + 0.1 * vd, vf, vd


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pack")
    ap.add_argument("out")
    for k, v in vars(Config()).items():
        if k not in ("vocab", "voices", "feature_dim"):
            ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    ap.add_argument("--epochs", type=int, default=90)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-frames", type=int, default=3000, help="skip longer training utterances (PiVo: 3000)")
    ap.add_argument("--max-steps", type=int, default=0, help="stop early (smoke tests)")
    ap.add_argument("--resume", nargs="?", const="auto", default=None,
                    help="resume from a checkpoint path (or <out>/last.pt when no path is given)")
    a = ap.parse_args()

    random.seed(a.seed); torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    pack = torch.load(a.pack, weights_only=True)
    train = [u for u in pack["utterances"] if u["split"] == "train" and len(u["features"]) <= a.max_frames]
    val = [u for u in pack["utterances"] if u["split"] == "val"]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    resume_ck = None
    if a.resume is not None:
        resume_path = out / "last.pt" if a.resume == "auto" else Path(a.resume)
        resume_ck = torch.load(resume_path, map_location=device, weights_only=True)
        cfg = Config(**resume_ck["config"])
    else:
        cfg = Config(vocab=aligned_vocab(len(pack["symbols"])), voices=len(pack["voices"]),
                     **{k: getattr(a, k) for k in vars(Config()) if hasattr(a, k)})

    model = Kuyil(cfg).to(device)
    model.feature_mean.copy_(pack["feature_mean"]); model.feature_std.copy_(pack["feature_std"])
    params = sum(p.numel() for p in model.parameters())
    steps_total = a.max_steps or a.epochs * math.ceil(len(train) / a.batch)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.98), weight_decay=0.01)
    sched = make_scheduler(opt, a.warmup, steps_total)

    start_epoch, step, best, t0 = 0, 0, float("inf"), time.time()
    if resume_ck is not None:
        model.load_state_dict(resume_ck["state_dict"])
        if "optimizer" in resume_ck:
            opt.load_state_dict(resume_ck["optimizer"])
        if "scheduler" in resume_ck:
            sched.load_state_dict(resume_ck["scheduler"])
        start_epoch = resume_ck.get("epoch", -1) + 1
        step = resume_ck.get("step", 0)
        best = resume_ck.get("best", resume_ck.get("val", float("inf")))
        print(f"resumed from epoch {start_epoch - 1}, step {step}, best val {best:.4f}", flush=True)

    print(f"{device}, {params:,} parameters, {len(train)} train / {len(val)} val utterances, {steps_total} steps", flush=True)

    with open(out / "log.jsonl", "a", encoding="utf-8") as log:
        for epoch in range(start_epoch, a.epochs):
            if a.max_steps and step >= a.max_steps:
                break
            model.train()
            tot = n = 0
            for b in batches(train, a.batch, True):
                loss, lf, ld = losses(model, *collate(b, device))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); step += 1
                tot += loss.item(); n += 1
                if a.max_steps and step >= a.max_steps:
                    break
            vloss, vf, vd = evaluate(model, val, a.batch, device)
            rec = {"epoch": epoch, "step": step, "train": tot / max(n, 1), "val": vloss, "val_features": vf,
                   "val_durations": vd, "lr": sched.get_last_lr()[0], "seconds": round(time.time() - t0)}
            print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
            improved = vloss < best
            if improved:
                best = vloss
            ck = {"config": model.config(), "state_dict": model.state_dict(), "symbols": pack["symbols"],
                  "voices": pack["voices"], "epoch": epoch, "step": step, "val": vloss, "best": best,
                  "params": params, "args": vars(a)}
            save_atomic({**ck, "optimizer": opt.state_dict(), "scheduler": sched.state_dict()}, out / "last.pt")
            if improved:
                save_atomic(ck, out / "best.pt")
            if a.max_steps and step >= a.max_steps:
                break

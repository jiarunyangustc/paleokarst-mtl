"""Fault task branch, stage 1: layer-wise detection with a 2-D U-Net.

For a center level k the input stacks the amplitude, discontinuity and validity maps of the 21 levels within +-40
samples (63 channels); the network predicts whether a fault exists at level k. Center levels -96..+100 samples.

    # three seeds of the stage-1 network
    python -m fault.train_stage1 --prep prep_dir --train train.txt --valid valid.txt --out runs/stage1_s0 --seed 0
    # two out-of-fold networks (each on half of the training volumes) whose predictions train stage 2
    python -m fault.train_stage1 --prep prep_dir --train train.txt --valid valid.txt --out runs/stage1_f0 --fold 0
    python -m fault.train_stage1 --prep prep_dir --train train.txt --valid valid.txt --out runs/stage1_f1 --fold 1

Recipe: Adam (lr 2e-4, weight decay 1e-4), 60 epochs, 384 x 384 crops, batch size 8, ten crops per volume per epoch
(twenty for the half-size fold runs), center level drawn among levels with more than 30% valid pixels, random
90-degree rotations and flips. With --fold f the network trains on the training volumes whose position in
prep_dir/names.txt has parity f and afterwards writes its predictions for all other volumes into prep_dir/p1.npy
(logits, (N, 50, X, Y) float16) and prep_dir/p1q.npy (per-volume quantile table of the logits on valid pixels).
"""
import argparse
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
from monai.networks.nets import BasicUNet

from .common import CENTER, EVAL_LEVELS, QS, W, Stacks, fault_loss, seed_everything
from .flatten import LEVELS

CROP, BATCH = 384, 8
FEATURES = (32, 64, 128, 256, 512, 32)


def build_stage1():
    return BasicUNet(spatial_dims=2, in_channels=3 * (2 * W + 1), out_channels=2, features=FEATURES)


def stack(a, i, v, j, ys=slice(None), xs=slice(None)):
    s = slice(j - W, j + W + 1)
    return np.concatenate([np.asarray(a[s, ys, xs], np.float32), np.asarray(i[s, ys, xs], np.float32),
                           np.asarray(v[s, ys, xs], np.float32)], 0)


class Crops(torch.utils.data.Dataset):
    def __init__(self, st, vols, vf, per, seed, epoch):
        self.st, self.vf, self.seed, self.epoch = st, vf, seed, epoch
        order = np.random.default_rng(seed * 1000 + epoch).permutation(np.repeat(np.arange(len(vols)), per))
        self.items = [vols[k] for k in order]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, q):
        i = self.items[q]
        st = self.st
        r = np.random.default_rng((self.seed * 1000 + self.epoch) * 100000 + q)
        cand = [j for j in CENTER if self.vf[i, j] > 0.3]
        H, Wd = st["v"].shape[2:]
        for _ in range(10):
            j = int(r.choice(cand))
            y0, x0 = r.integers(0, H - CROP + 1), r.integers(0, Wd - CROP + 1)
            ys, xs = slice(y0, y0 + CROP), slice(x0, x0 + CROP)
            vc = np.asarray(st["v"][i, j, ys, xs]) > 0
            if vc.mean() > 0.3:
                break
        x = stack(st["a"][i], st["i"][i], st["v"][i], j, ys, xs)
        y = np.asarray(st["ya"][i, j, ys, xs], np.int64)
        c = (((np.asarray(st["yb"][i, j, ys, xs]) > 0) & (y == 0)) | ~vc).astype(np.float32)
        k = int(r.integers(0, 4))
        x, y, c = np.rot90(x, k, (1, 2)), np.rot90(y, k), np.rot90(c, k)
        if r.random() < 0.5:
            x, y, c = x[:, :, ::-1], y[:, ::-1], c[:, ::-1]
        return tuple(torch.from_numpy(np.ascontiguousarray(t)) for t in (x, y, c))


@torch.no_grad()
def infer(model, x, dev):
    """x (63, H, W) -> logit difference (H, W)."""
    H, Wd = x.shape[1:]
    Hp, Wp = -(-H // 16) * 16, -(-Wd // 16) * 16
    t = F.pad(torch.from_numpy(np.asarray(x, np.float32))[None].to(dev), (0, Wp - Wd, 0, Hp - H), mode="reflect")
    with torch.autocast(dev.type, dtype=torch.float16):
        o = model(t).float()
    return (o[0, 1] - o[0, 0])[:H, :Wd].cpu().numpy()


def validate(model, st, vols, dev):
    model.eval(); out = {}
    for lv in EVAL_LEVELS:
        j = int(np.nonzero(LEVELS == lv)[0][0]); s = np.zeros(3)
        for i in vols:
            v = np.asarray(st["v"][i, j]) > 0
            if v.mean() < 0.3:
                continue
            g = (np.asarray(st["ya"][i, j]) > 0) & v
            ig = (np.asarray(st["yb"][i, j]) > 0) & ~g
            p = (infer(model, stack(st["a"][i], st["i"][i], st["v"][i], j), dev) > 0) & v & ~ig
            s += [(p & g).sum(), p.sum(), g.sum()]
        out[lv] = (2 * s[0] / max(s[1] + s[2], 1), s[2])
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prep", required=True, help="output folder of fault.prep")
    ap.add_argument("--train", required=True)
    ap.add_argument("--valid", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--per", type=int, default=None, help="crops per volume per epoch (default 10, 20 with --fold)")
    ap.add_argument("--fold", type=int, choices=(0, 1), default=None)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    seed_everything(args.seed)
    dev = torch.device("cuda")
    os.makedirs(args.out, exist_ok=True)
    st = Stacks(args.prep)
    tr, va = st.index(args.train), st.index(args.valid)
    if args.fold is not None:
        tr = [i for i in tr if i % 2 == args.fold]
    per = args.per or (20 if args.fold is not None else 10)
    vf = st.valid_fraction()

    model = build_stage1().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=2e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    print(f"stage 1: {len(tr)} training / {len(va)} validation volumes, {per} crops per volume, "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters", flush=True)

    best = -1.0
    for ep in range(1, args.epochs + 1):
        t0 = time.time(); losses = []
        loader = torch.utils.data.DataLoader(Crops(st, tr, vf, per, args.seed, ep), batch_size=BATCH, shuffle=False,
                                             num_workers=args.workers, drop_last=True)
        assert len(loader) > 0, f"fewer crops per epoch than the batch size {BATCH}: increase --per or add volumes"
        for x, y, c in loader:
            x, y, c = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True), c.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                o = model(x)
            loss = fault_loss(o.float(), y, c)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            losses.append(loss.item())
        msg = f"epoch {ep}: loss {np.mean(losses):.4f} ({time.time() - t0:.0f} s)"
        if ep % 5 == 0 or ep == args.epochs:
            R = validate(model, st, va, dev)
            score = np.mean([d for d, n in R.values() if n > 0])
            msg += " | validation Dice " + " ".join(f"{lv:+d}: {R[lv][0]:.2f}" for lv in EVAL_LEVELS)
            if score > best:
                best = score; torch.save(model.state_dict(), os.path.join(args.out, "best.pth")); msg += " *"
        torch.save(model.state_dict(), os.path.join(args.out, "last.pth"))
        print(msg, flush=True)

    if args.fold is not None:   # out-of-fold predictions for stage 2
        model.eval()
        N, _, H, Wd = st["v"].shape
        mode = lambda f: "r+" if os.path.exists(f) else "w+"
        f1, fq = os.path.join(args.prep, "p1.npy"), os.path.join(args.prep, "p1q.npy")
        P1 = np.lib.format.open_memmap(f1, mode(f1), np.float16, (N, len(CENTER), H, Wd))
        PQ = np.lib.format.open_memmap(fq, mode(fq), np.float32, (N, len(QS)))
        t0 = time.time()
        for i in range(N):
            if i % 2 == args.fold:
                continue
            a, d, v = (np.asarray(st[k][i], np.float32) for k in ("a", "i", "v"))
            P = np.stack([infer(model, stack(a, d, v, j), dev) for j in CENTER]).astype(np.float16)
            P1[i] = P
            xs = P[v[CENTER] > 0].astype(np.float32)
            PQ[i] = np.quantile(xs, 1 - QS) if xs.size else 0
        P1.flush(); PQ.flush()
        print(f"out-of-fold predictions written for {N // 2} volumes ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()

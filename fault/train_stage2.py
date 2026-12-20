"""Fault task branch, stage 2: cross-layer linking with a 3-D U-Net on the level-map cube of the stage-1 outputs.

Input (3 channels): the stage-1 logit after a per-volume quantile-tail transform T = -log10(1 - F_v(logit)) / 7
(F_v = empirical distribution of the logits on valid pixels of the volume), the discontinuity D / 4, and V.
Training inputs are the out-of-fold stage-1 predictions written by `fault.train_stage1 --fold 0/1` (prep_dir/p1.npy).

    python -m fault.train_stage2 --prep prep_dir --train train.txt --valid valid.txt --out runs/stage2_s0 --seed 0

Recipe: Adam (lr 2e-4, weight decay 1e-4), 40 epochs, crops of 48 levels x 160 x 160 traces, batch size 4,
ten crops per volume per epoch, random 90-degree rotations and flips in map view (never along the level axis).
"""
import argparse
import os
import time
import numpy as np
import torch
from monai.networks.nets import BasicUNet

from .common import CENTER, EVAL_LEVELS, J0, J1, QS, Stacks, fault_loss, seed_everything
from .flatten import LEVELS

DEPTH, CROP, BATCH = 48, 160, 4
NJ = len(CENTER)
TAIL = (-np.log10(QS) / 7)[::-1].copy()
CENTER_LEVELS = LEVELS[CENTER]


def build_stage2():
    return BasicUNet(spatial_dims=3, in_channels=3, out_channels=2, features=(16, 32, 64, 128, 256, 16))


def tail(logit, table, valid):
    """Stage-1 logits -> quantile tail in [0, 1] (0 where invalid); table = logits at the quantiles 1 - QS."""
    xp = table[::-1].astype(np.float64) + np.arange(len(table)) * 1e-6
    return np.where(valid, np.interp(np.asarray(logit, np.float32), xp, TAIL), 0).astype(np.float32)


def quantile_table(logit, valid):
    """Per-volume table for new stage-1 predictions (e.g. in the field)."""
    return np.quantile(np.asarray(logit, np.float32)[valid], 1 - QS)


def stage2_input(t, disc, valid):
    return np.stack([t, disc / 4 * valid, valid.astype(np.float32)])


class Crops(torch.utils.data.Dataset):
    def __init__(self, st, vols, per, seed, epoch):
        self.st, self.seed, self.epoch = st, seed, epoch
        order = np.random.default_rng(seed * 1000 + epoch).permutation(np.repeat(np.arange(len(vols)), per))
        self.items = [vols[k] for k in order]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, q):
        i = self.items[q]
        st = self.st
        r = np.random.default_rng((self.seed * 1000 + self.epoch) * 100000 + q)
        H, Wd = st["v"].shape[2:]
        for _ in range(10):
            s = int(r.integers(0, NJ - DEPTH + 1))
            y0, x0 = r.integers(0, H - CROP + 1), r.integers(0, Wd - CROP + 1)
            ys, xs = slice(y0, y0 + CROP), slice(x0, x0 + CROP)
            lv = slice(J0 + s, J0 + s + DEPTH)
            v = np.asarray(st["v"][i, lv, ys, xs]) > 0
            if v.mean() > 0.2:
                break
        x = stage2_input(tail(st["p1"][i, s:s + DEPTH, ys, xs], st["p1q"][i], v), np.asarray(st["i"][i, lv, ys, xs], np.float32), v)
        y = np.asarray(st["ya"][i, lv, ys, xs], np.int64)
        c = (((np.asarray(st["yb"][i, lv, ys, xs]) > 0) & (y == 0)) | ~v).astype(np.float32)
        k = int(r.integers(0, 4))
        x, y, c = np.rot90(x, k, (2, 3)), np.rot90(y, k, (1, 2)), np.rot90(c, k, (1, 2))
        if r.random() < 0.5:
            x, y, c = x[..., ::-1], y[..., ::-1], c[..., ::-1]
        return tuple(torch.from_numpy(np.ascontiguousarray(t)) for t in (x, y, c))


def _tiles(n, T=512, OV=48):
    if n <= T:
        return [(0, 0, n)]
    starts = list(range(0, n - T, T - 2 * OV)) + [n - T]
    return [(s, 0 if k == 0 else OV, T if k == len(starts) - 1 else T - OV) for k, s in enumerate(starts)]


@torch.no_grad()
def infer3(model, x, dev):
    """x (3, 50, H, W) -> logit difference (50, H, W); levels padded to 64, map view in 512 tiles (overlap 48)."""
    C, D, H, Wd = x.shape
    out = np.zeros((D, H, Wd), np.float32)
    for ys, ya, yb in _tiles(H):
        for xs, xa, xb in _tiles(Wd):
            h, w = min(512, H - ys), min(512, Wd - xs)
            t = np.zeros((C, 64, 512, 512), np.float32)
            t[:, :D, :h, :w] = x[:, :, ys:ys + h, xs:xs + w]
            with torch.autocast(dev.type, dtype=torch.float16):
                o = model(torch.from_numpy(t)[None].to(dev)).float()
            o = (o[0, 1] - o[0, 0]).cpu().numpy()
            out[:, ys + ya:ys + min(yb, h), xs + xa:xs + min(xb, w)] = o[:D, ya:min(yb, h), xa:min(xb, w)]
    return out


def validate(model, st, vols, dev, stage1_only=False):
    if model is not None:
        model.eval()
    acc = {k: np.zeros(3) for k in EVAL_LEVELS + ["all"]}
    for i in vols:
        v = np.asarray(st["v"][i, J0:J1]) > 0
        lg = np.asarray(st["p1"][i], np.float32)
        if stage1_only:
            p = lg > 0
        else:
            p = infer3(model, stage2_input(tail(lg, st["p1q"][i], v), np.asarray(st["i"][i, J0:J1], np.float32), v), dev) > 0
        g = np.asarray(st["ya"][i, J0:J1]) > 0
        ig = (np.asarray(st["yb"][i, J0:J1]) > 0) & ~g
        p, g = p & v & ~ig, g & v
        for k in acc:
            sel = slice(None) if k == "all" else int(np.nonzero(CENTER_LEVELS == k)[0][0])
            acc[k] += [(p[sel] & g[sel]).sum(), p[sel].sum(), g[sel].sum()]
    if model is not None:
        model.train()
        torch.cuda.empty_cache()
    return {k: 2 * a[0] / max(a[1] + a[2], 1) for k, a in acc.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prep", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--valid", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--per", type=int, default=10)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    seed_everything(args.seed)
    dev = torch.device("cuda")
    os.makedirs(args.out, exist_ok=True)
    st = Stacks(args.prep, extra=("p1", "p1q"))
    tr, va = st.index(args.train), st.index(args.valid)

    model = build_stage2().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=2e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    print(f"stage 2: {len(tr)} training / {len(va)} validation volumes, "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters", flush=True)
    R0 = validate(None, st, va, dev, stage1_only=True)
    print("out-of-fold stage-1 Dice " + " ".join(f"{k if k == 'all' else f'{k:+d}'}: {d:.2f}" for k, d in R0.items()), flush=True)

    best = -1.0
    for ep in range(1, args.epochs + 1):
        t0 = time.time(); losses = []
        loader = torch.utils.data.DataLoader(Crops(st, tr, args.per, args.seed, ep), batch_size=BATCH, shuffle=False,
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
            msg += " | validation Dice " + " ".join(f"{k if k == 'all' else f'{k:+d}'}: {d:.2f}" for k, d in R.items())
            if R["all"] > best:
                best = R["all"]; torch.save(model.state_dict(), os.path.join(args.out, "best.pth")); msg += " *"
        torch.save(model.state_dict(), os.path.join(args.out, "last.pth"))
        print(msg, flush=True)


if __name__ == "__main__":
    main()

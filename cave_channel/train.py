"""Step 2 of the cave-channel task branch: multitask training of the shared backbone, voxel head and heightfield head,
starting from the voxel network of step 1.

    python -m cave_channel.train --data DIR --train train.txt --valid valid.txt \
        --init runs/voxel_s0/best.pth --out runs/cave_channel_s0 [--seed 0] [--epochs 40]

Recipe: L = L_vox + L_m + L_r + 0.5 L_h + 0.02 L_s with hard-negative weight 20; Adam (lr 5e-5 for the backbone,
5e-4 for the heightfield head, weight decay 1e-4); batch size 1 with gradient accumulation over two steps; 40 epochs;
noise RMS ratio U(0, 0.1) with probability 0.4, otherwise U(0, 0.5). The checkpoint with the lowest validation loss
is kept (best.pth).
"""
import argparse
import os
import random
import time
import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import CaveChannelBlocks, read_list
from .losses import total_loss
from .model import CaveChannelNet, build_backbone, render, set_voxel_output


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--valid", required=True)
    ap.add_argument("--init", required=True, help="voxel network from cave_channel.pretrain_voxel")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--hn-weight", type=float, default=20.0)
    ap.add_argument("--lr", type=float, default=5e-5, help="backbone learning rate (the head uses 10x)")
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    rs = 12314 + args.seed
    torch.manual_seed(rs); np.random.seed(rs); random.seed(rs)
    dev = torch.device("cuda")
    os.makedirs(args.out, exist_ok=True)

    backbone = set_voxel_output(build_backbone())
    backbone.load_state_dict(torch.load(args.init, map_location="cpu", weights_only=True)["state_dict"])
    model = CaveChannelNet(backbone).to(dev)
    head = [p for n, p in model.named_parameters() if n.startswith("head.")]
    body = [p for n, p in model.named_parameters() if not n.startswith("head.")]
    opt = torch.optim.Adam([{"params": body, "lr": args.lr}, {"params": head, "lr": 10 * args.lr}], weight_decay=1e-4)

    train = CaveChannelBlocks(args.data, read_list(args.train), (0.0, 0.5, 0.4, 0.1))
    valid = CaveChannelBlocks(args.data, read_list(args.valid), (0.0, 0.5, 0.4, 0.1))
    loader = DataLoader(train, batch_size=1, shuffle=True, drop_last=True, num_workers=args.workers)
    print(f"multitask training: {len(train)} training / {len(valid)} validation volumes; backbone "
          f"{sum(p.numel() for p in body) / 1e6:.2f} M, heightfield head {sum(p.numel() for p in head) / 1e6:.2f} M parameters", flush=True)

    best = float("inf")
    for ep in range(1, args.epochs + 1):
        t0 = time.time(); model.train(); tl = []; nb = 0
        for b in loader:
            x, y, top = b["seis"].to(dev), b["label"][:, 0].to(dev), b["top"].to(dev)
            if nb % args.accum == 0:
                opt.zero_grad()
            logits, hf = model(x, top)
            loss, _ = total_loss(logits.float(), tuple(t.float() for t in hf), y, top, args.hn_weight)
            (loss / args.accum).backward(); nb += 1
            if nb % args.accum == 0:
                opt.step()
            tl.append(loss.item())

        model.eval(); vl = []; c = np.zeros(6)
        state = random.getstate(); random.seed(424242)   # the same validation blocks in every epoch
        with torch.no_grad():
            for j in range(len(valid)):
                b = valid[j]
                x = torch.from_numpy(b["seis"][None]).to(dev); y = torch.from_numpy(b["label"]).to(dev); top = torch.from_numpy(b["top"][None]).to(dev)
                logits, hf = model(x, top)
                vl.append(total_loss(logits.float(), tuple(t.float() for t in hf), y, top, args.hn_weight)[0].item())
                cave = logits.argmax(1) == 1
                chan = render(*[t.float() for t in hf], top, y.shape[1]) > 0.5
                c += [(cave & (y == 1)).sum().item(), cave.sum().item(), (y == 1).sum().item(),
                      (chan & (y == 2)).sum().item(), chan.sum().item(), (y == 2).sum().item()]
        random.setstate(state)
        msg = (f"epoch {ep}: train loss {np.mean(tl):.4f}  valid loss {np.mean(vl):.4f}  cave Dice {2 * c[0] / max(1, c[1] + c[2]):.3f}  "
               f"channel Dice {2 * c[3] / max(1, c[4] + c[5]):.3f}  ({time.time() - t0:.0f} s)")
        state_dict = {"epoch": ep, "state_dict": model.state_dict()}
        if np.mean(vl) < best:
            best = np.mean(vl); torch.save(state_dict, os.path.join(args.out, "best.pth")); msg += " *"
        torch.save(state_dict, os.path.join(args.out, "last.pth"))
        print(msg, flush=True)


if __name__ == "__main__":
    main()

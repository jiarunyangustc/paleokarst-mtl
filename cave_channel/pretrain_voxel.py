"""Step 1 of the cave-channel task branch: train the SwinUNETR backbone and voxel head as a voxel segmentation network
(background / cave / channel), starting from the pretrained SwinUNETR weights of Tang et al. (2022).

    python -m cave_channel.pretrain_voxel --data DIR --train train.txt --valid valid.txt \
        --init swin_unetr.tiny_5000ep_f12_lr2e-4_pretrained.pt --out runs/voxel_s0 [--seed 0] [--epochs 100]

Recipe: Adam (lr 1e-4, weight decay 1e-4), batch size 2, 100 epochs, voxel loss without hard negatives,
noise RMS ratio U(0.2, 0.5). The checkpoint with the lowest validation loss is kept (best.pth).
"""
import argparse
import collections
import os
import random
import time
import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import CaveChannelBlocks, read_list
from .losses import voxel_loss
from .model import build_backbone, set_voxel_output


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder with one .npz per synthetic volume")
    ap.add_argument("--train", required=True, help="list of training volumes")
    ap.add_argument("--valid", required=True, help="list of validation volumes")
    ap.add_argument("--init", required=True, help="pretrained SwinUNETR-tiny checkpoint (feature size 12)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    rs = 12314 + args.seed
    torch.manual_seed(rs); np.random.seed(rs); random.seed(rs)
    dev = torch.device("cuda")
    os.makedirs(args.out, exist_ok=True)

    model = build_backbone()
    # the official MONAI checkpoint stores numpy scalars next to the weights: allow only those types
    safe = [np.core.multiarray.scalar, np.dtype] + [getattr(np.dtypes, n) for n in dir(np.dtypes) if n.endswith("DType")]
    with torch.serialization.safe_globals(safe):
        sd = torch.load(args.init, map_location="cpu", weights_only=True)
    model.load_state_dict(collections.OrderedDict(sd.get("state_dict", sd)))
    model = set_voxel_output(model).to(dev)
    torch.backends.cudnn.benchmark = True

    noise = (0.2, 0.5, 0.0, 0.0)
    train = CaveChannelBlocks(args.data, read_list(args.train), noise, hard_negatives=False, with_top=False)
    valid = CaveChannelBlocks(args.data, read_list(args.valid), noise, hard_negatives=False, with_top=False)
    loader = DataLoader(train, batch_size=2, shuffle=True, drop_last=True, num_workers=args.workers)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
    print(f"voxel pretraining: {len(train)} training / {len(valid)} validation volumes, "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters", flush=True)

    best = float("inf")
    for ep in range(1, args.epochs + 1):
        t0 = time.time(); model.train(); tl = []
        for b in loader:
            x, y = b["seis"].to(dev), b["label"][:, 0].to(dev)
            loss = voxel_loss(model(x), y, hn_weight=1.0)
            opt.zero_grad(); loss.backward(); opt.step(); tl.append(loss.item())
        model.eval(); vl = []
        state = random.getstate(); random.seed(424242)   # the same validation blocks in every epoch
        with torch.no_grad():
            for j in range(len(valid)):
                b = valid[j]
                x = torch.from_numpy(b["seis"][None]).to(dev); y = torch.from_numpy(b["label"]).to(dev)
                vl.append(voxel_loss(model(x), y, hn_weight=1.0).item())
        random.setstate(state)
        msg = f"epoch {ep}: train loss {np.mean(tl):.4f}  valid loss {np.mean(vl):.4f}  ({time.time() - t0:.0f} s)"
        if np.mean(vl) < best:
            best = np.mean(vl); torch.save({"epoch": ep, "state_dict": model.state_dict()}, os.path.join(args.out, "best.pth")); msg += " *"
        torch.save({"epoch": ep, "state_dict": model.state_dict()}, os.path.join(args.out, "last.pth"))
        print(msg, flush=True)


if __name__ == "__main__":
    main()

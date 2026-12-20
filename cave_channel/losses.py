"""Losses of the cave-channel task branch.

Voxel labels y (B, Z, X, Y): 0 background, 1 cave, 2 channel, 3 = background voxel inside a fault zone (hard negative).
"""
import torch
import torch.nn.functional as F
from .model import render


def soft_dice(p, g, smooth=1.0):
    return 1 - (2 * (p * g).sum() + smooth) / (p.sum() + g.sum() + smooth)


def voxel_loss(logits, y, hn_weight=20.0):
    """L_vox: cross-entropy weighted by class balance (1 - class frequency in the block) and by the hard-negative weight
    w = 1 + (hn_weight - 1) n, plus the mean soft Dice of the cave and channel classes.
    With hn_weight = 1 (or no label 3) this is the loss of the voxel pretraining."""
    hn = y == 3
    t = torch.where(hn, torch.zeros_like(y), y)
    w = 1 + (hn_weight - 1) * hn.float()
    n = t.numel()
    cw = torch.tensor([1 - (t == c).sum().item() / n for c in range(3)], device=logits.device)
    ce = F.cross_entropy(logits.float(), t, cw, reduction="none")
    ce = (ce * w).sum() / (cw[t] * w).sum()
    p = torch.softmax(logits.float(), 1)
    ld = sum(soft_dice(p[:, c], (t == c).float()) for c in (1, 2)) / 2
    return ce + ld


def heightfield_losses(m, a, b, y, top, hn_weight=20.0, bank=4):
    """L_m (existence), L_r (rendered geometry), L_h (top / bottom offsets) and L_s (total variation of b).

    L_m: binary cross-entropy between sigmoid(m) and the channel map, weighted by the hard-negative weight of the
         trace but without class balance, plus a soft Dice loss.
    L_r: Eq. (render) with sigmoid(m) fixed to one; binary cross-entropy and soft Dice against the channel voxels,
         on the channel traces and on the traces within `bank` traces of a channel (whose labels are all zero, so
         the rendered segment is pushed to its thinnest there).
    L_h: smooth-L1 regression of the first / last channel sample of each labeled trace (offsets / 4).
    L_s: total variation of b between adjacent traces predicted as channels.
    """
    Z = y.shape[1]
    g = (y == 2).float()
    gp = g.amax(1)                                       # channel map (B, X, Y)
    hnp = (y == 3).float().amax(1) * (1 - gp)            # non-channel traces inside fault zones
    w = 1 + (hn_weight - 1) * hnp
    pm = torch.sigmoid(m)
    lm = (F.binary_cross_entropy_with_logits(m, gp, reduction="none") * w).sum() / w.sum() + soft_dice(pm, gp)

    cols = F.max_pool2d((gp > 0).float()[:, None], 2 * bank + 1, 1, bank)[:, 0][:, None] if bank > 0 else (gp > 0).float()[:, None]
    box = render(torch.full_like(m, 30.0), a, b, top, Z)
    lr = ((F.binary_cross_entropy(box.clamp(1e-6, 1 - 1e-6), g, reduction="none") * cols).sum() / (cols.sum() * Z + 1)
          + 1 - (2 * (box * g * cols).sum() + 1) / ((box * cols).sum() + g.sum() + 1))

    zz = torch.arange(Z, device=y.device)[None, :, None, None]
    first = torch.where(g > 0, zz, Z).amin(1).float()
    last = torch.where(g > 0, zz, -1).amax(1).float()
    col = gp > 0
    if col.any():
        lh = (F.smooth_l1_loss(a[col] / 4, (first - top - 0.5)[col] / 4)
              + F.smooth_l1_loss(b[col] / 4, (last - top + 0.5)[col] / 4))
    else:
        lh = a.sum() * 0

    on = (pm > 0.5).detach()
    nx, ny = on[:, 1:] & on[:, :-1], on[:, :, 1:] & on[:, :, :-1]
    ls = 0.5 * (((b[:, 1:] - b[:, :-1]).abs() * nx).sum() / (nx.sum() + 1)
                + ((b[:, :, 1:] - b[:, :, :-1]).abs() * ny).sum() / (ny.sum() + 1))
    return lm, lr, lh, ls


def total_loss(logits, hf, y, top, hn_weight=20.0, bank=4):
    """L = L_vox + L_m + L_r + 0.5 L_h + 0.02 L_s."""
    lv = voxel_loss(logits, y, hn_weight)
    lm, lr, lh, ls = heightfield_losses(*hf, y, top, hn_weight, bank)
    parts = dict(vox=lv.item(), m=lm.item(), r=lr.item(), h=lh.item(), s=ls.item())
    return lv + lm + lr + 0.5 * lh + 0.02 * ls, parts

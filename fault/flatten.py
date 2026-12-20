"""Unconformity-flattened attributes and labels of the fault task branch.

Levels: 70 levels l = -136, -132, ..., 140 samples relative to the unconformity t(x, y).
Per level: amplitude A_l (z-scored volume, linear interpolation), discontinuity D_l = 1 - C (C = minimum, over the four
horizontal neighbours, of the zero-lag normalized cross-correlation between adjacent traces in a 9-sample window),
averaged over [l - 4, l + 4) and normalized per level by its median and interquartile range (clipped to [-4, 12]),
and a validity map V_l. Volumes here are (X, Y, Z) with time last.
"""
import numpy as np
import scipy.ndimage as ndi

LEVELS = np.arange(-136, 141, 4)
NL = len(LEVELS)                                  # 70
ZR = np.arange(LEVELS[0] - 4, LEVELS[-1] + 4)     # samples needed for the level averages
EDGE = 4                                          # samples at the top / bottom of the data treated as invalid
HALF_BAND = 6                                     # labels: faults within +-6 samples of a level
ECH_POS = (-8, 20)                                # en echelon segment boundaries are positive on these levels
ECH_TRANSITION = (-16, -12, 24, 28, 32)           # ... and ignored on these transition levels


def discontinuity(sx, top, chunk=150):
    """sx (X, Y, Z) z-scored, top (X, Y) -> D sampled at round(top) + ZR (X, Y, len(ZR)) and validity (bool)."""
    n3, n2, n1 = sx.shape
    w9 = np.ones(9, np.float32)
    box = lambda v: ndi.convolve1d(v, w9, axis=2, mode="nearest")
    out = np.zeros((n3, n2, len(ZR)), np.float32)
    kk = np.rint(top).astype(np.int32)[:, :, None] + ZR[None, None, :]
    valid = (kk >= EDGE) & (kk <= n1 - 1 - EDGE)
    for a in range(0, n3, chunk):
        lo, hi = max(0, a - 1), min(n3, a + chunk + 1)
        s = sx[lo:hi].astype(np.float32)
        e = box(s * s)

        def ncc(ax):
            b = np.roll(s, -1, ax)
            c = box(s * b) / np.sqrt(e * np.roll(e, -1, ax) + 1e-6)
            if ax == 0:
                c[-1] = 1
            else:
                c[:, -1] = 1
            return c
        c1, c2 = ncc(0), ncc(1)
        coh = np.minimum(np.minimum(c1, np.roll(c1, 1, 0)), np.minimum(c2, np.roll(c2, 1, 1)))
        i0, n = a - lo, min(chunk, n3 - a)
        out[a:a + n] = 1 - np.take_along_axis(coh[i0:i0 + n], np.clip(kk[a:a + n], 0, n1 - 1), 2)
    return out, valid


def features(sx, top):
    """sx (X, Y, Z) with time last, top (X, Y) in samples -> A, D (70, X, Y) float16 and V (70, X, Y) uint8."""
    g = sx.astype(np.float64)
    sx = ((sx - g.mean()) / g.std()).astype(np.float32)
    del g
    n1 = sx.shape[2]
    z = top[..., None] + LEVELS[None, None, :]
    ok = (z >= 0) & (z <= n1 - 1)
    zc = np.clip(z, 0, n1 - 1.001)
    i0 = np.floor(zc).astype(np.int64)
    w = (zc - i0).astype(np.float32)
    A = np.take_along_axis(sx, i0, -1) * (1 - w) + np.take_along_axis(sx, i0 + 1, -1) * w
    A[~ok] = 0
    A = np.moveaxis(A, -1, 0).astype(np.float16)
    D, valid = discontinuity(sx, top)
    n3, n2 = top.shape
    Do = np.zeros((NL, n3, n2), np.float16)
    Vo = np.zeros((NL, n3, n2), np.uint8)
    for j, lv in enumerate(LEVELS):
        s = slice(lv - 4 - ZR[0], lv + 4 - ZR[0])
        cnt = valid[:, :, s].sum(2)
        v = (D[:, :, s] * valid[:, :, s]).sum(2) / np.maximum(cnt, 1)
        good = cnt >= 4
        Vo[j] = good
        if good.sum() < 1000:
            continue
        q1, q2, q3 = np.percentile(v[good], [25, 50, 75])
        Do[j] = np.where(cnt > 0, np.clip((v - q2) / max(q3 - q1, 1e-6), -4, 12), 0)
    return A, Do, Vo


def labels(fault, top, echelon=None, ignore_map=None):
    """Per-level labels (70, X, Y): ya = positive, yb = ignored in the loss.

    fault      (X, Y, Z) uint8: 1 = strike-slip fault voxel (positive), 2 = fault voxel that is not a target (ignored)
    echelon    (X, Y) uint8, optional: 1 = boundary of a shallow en echelon segment that carries vertical offset,
               2 = boundary of a segment without offset (no visible response)
    ignore_map (X, Y) bool, optional: map-view footprint ignored on all levels (e.g. other synthetic faults)

    A fault counts on a level if it lies within +-6 samples of it; positives are dilated by one trace, ignored faults
    by two traces. En echelon boundaries with offset are positive on levels -8..+20; all en echelon boundaries
    (dilated by two traces) are ignored on the transition levels and, apart from the positives, on levels -8..+20.
    """
    n3, n2, n1 = fault.shape
    ZL = np.arange(LEVELS[0] - HALF_BAND, LEVELS[-1] + HALF_BAND + 1)
    kk = np.rint(top).astype(np.int32)[:, :, None] + ZL[None, None, :]
    inside = (kk >= 0) & (kk < n1)
    F = np.take_along_axis(fault, np.clip(kk, 0, n1 - 1), 2) * inside
    csA = np.concatenate([np.zeros((n3, n2, 1), np.int32), np.cumsum(F == 1, 2, dtype=np.int32)], 2)
    csB = np.concatenate([np.zeros((n3, n2, 1), np.int32), np.cumsum(F == 2, 2, dtype=np.int32)], 2)
    del F
    ya = np.zeros((NL, n3, n2), bool)
    yb = np.zeros((NL, n3, n2), bool)
    for j, lv in enumerate(LEVELS):
        lo, hi = lv - HALF_BAND - ZL[0], lv + HALF_BAND - ZL[0] + 1
        a = (csA[:, :, hi] - csA[:, :, lo]) > 0
        b = (csB[:, :, hi] - csB[:, :, lo]) > 0
        if a.any():
            ya[j] = ndi.binary_dilation(a, iterations=1)
        if b.any():
            yb[j] = ndi.binary_dilation(b, iterations=2) & ~ya[j]
    if echelon is not None and (echelon > 0).any():
        pos = echelon == 1
        near = ndi.binary_dilation(echelon > 0, iterations=2)
        for j, lv in enumerate(LEVELS):
            if ECH_POS[0] <= lv <= ECH_POS[1]:
                p = pos & ~ya[j]
                ya[j] |= p
                yb[j] |= near & ~p
            elif lv in ECH_TRANSITION:
                yb[j] |= near
    if ignore_map is not None and ignore_map.any():
        yb |= ndi.binary_dilation(ignore_map, iterations=2)[None]
    yb &= ~ya
    return ya.astype(np.uint8), yb.astype(np.uint8)

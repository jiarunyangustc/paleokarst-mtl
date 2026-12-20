"""Training samples of the cave-channel task branch.

One synthetic volume per .npz file with the arrays
    seis      (Z, X, Y) float32  amplitude (z-scored over the volume when loaded)
    label     (Z, X, Y) uint8    0 background, 1 cave, 2 channel
    top       (X, Y)    float32  unconformity, in samples from the first sample of the volume
    hard_neg  (X, Y)    uint8    optional: map-view footprints of all synthetic faults (strike-slip and en echelon),
                                 dilated by two traces; background voxels there become hard negatives (label 3)
Z is time; X, Y are traces. A list file (one name per line) selects the training or validation volumes.
"""
import os
import random
import numpy as np
import scipy.ndimage as ndi
import torch


def realistic_noise(shape, rng):
    """Zero-mean noise with unit RMS, shape (Z, X, Y): band-limited in time (Gaussian sigma 0.6-1.4 samples, low
    frequencies removed by subtracting a sigma-6 smoothing), laterally correlated (sigma 0-2 traces), and mixed with
    0-40% white noise in power."""
    st, sl = rng.uniform(0.6, 1.4), rng.uniform(0.0, 2.0)
    c = ndi.gaussian_filter(rng.standard_normal(shape, dtype=np.float32), (st, sl, sl), mode="reflect")
    c -= ndi.gaussian_filter1d(c, 6.0, axis=0, mode="reflect")
    c /= c.std() + 1e-6
    f = rng.uniform(0.0, 0.4)
    return np.sqrt(1 - f) * c + np.sqrt(f) * rng.standard_normal(shape, dtype=np.float32)


def read_list(path):
    with open(path, encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


class CaveChannelBlocks(torch.utils.data.Dataset):
    """Random 224 x 192 x 192 blocks with at least 10% of the channel voxels of their volume, a random 90-degree
    rotation in map view, a random gain in [0.8, 1.25], a smooth lateral log-normal amplitude modulation
    (std up to 0.15, correlation 15-40 traces) and realistic noise.

    noise: (lo, hi, p_low, hi_low) -> the noise RMS ratio is drawn from U(0, hi_low) with probability p_low and
           from U(lo, hi) otherwise. Multitask training: (0, 0.5, 0.4, 0.1); voxel pretraining: (0.2, 0.5, 0, 0).
    hard_negatives: mark background voxels inside `hard_neg` as label 3.
    """
    block = (224, 192, 192)

    def __init__(self, root, names, noise=(0.0, 0.5, 0.4, 0.1), hard_negatives=True, with_top=True):
        self.root, self.names, self.noise = root, list(names), noise
        self.hard_negatives, self.with_top = hard_negatives, with_top

    def __len__(self):
        return len(self.names)

    def _load(self, name):
        d = np.load(os.path.join(self.root, name if name.endswith(".npz") else name + ".npz"))
        s = d["seis"].astype(np.float32)
        s = (s - s.mean()) / (s.std() + 1e-9)
        hn = d["hard_neg"] > 0 if (self.hard_negatives and "hard_neg" in d.files) else None
        return s, d["label"].astype(np.int64), d["top"].astype(np.float32), hn

    def __getitem__(self, idx):
        sx, kx, top, hn = self._load(self.names[idx])
        n1, n2, n3 = self.block
        nch = int(np.sum(kx == 2))
        z_max = min(25, sx.shape[0] - n1)
        while True:   # the random-module draws below define the crop sequence (reproducible with random.seed)
            r1 = random.randint(0, z_max)
            r2 = random.randint(5, sx.shape[1] - 5 - n2)
            r3 = random.randint(5, sx.shape[2] - 5 - n3)
            k = kx[r1:r1 + n1, r2:r2 + n2, r3:r3 + n3]
            if np.sum(k == 2) >= nch * 0.1:
                break
        if hn is not None:
            k = np.where((k == 0) & hn[None, r2:r2 + n2, r3:r3 + n3], 3, k)
        s = sx[r1:r1 + n1, r2:r2 + n2, r3:r3 + n3]
        rng = np.random.default_rng(random.getrandbits(64))
        lg = ndi.gaussian_filter(rng.standard_normal((n2, n3)), rng.uniform(15, 40), mode="reflect")
        lg = np.exp(rng.uniform(0.0, 0.15) * lg / (lg.std() + 1e-9)).astype(np.float32)
        lo, hi, p_low, hi_low = self.noise
        level = rng.uniform(0, hi_low) if p_low > 0 and rng.random() < p_low else rng.uniform(lo, hi)
        s = rng.uniform(0.8, 1.25) * s * lg[None] + level * realistic_noise(s.shape, rng)
        rot = random.randint(0, 3)
        out = {"seis": np.rot90(s[None].astype(np.float32), rot, (3, 2)).copy(),
               "label": np.rot90(k[None].astype(np.int64), rot, (3, 2)).copy()}
        if self.with_top:
            t = (top[r2:r2 + n2, r3:r3 + n3] - r1).astype(np.float32)
            out["top"] = np.rot90(t, rot, (1, 0)).copy()
        return out


def fault_footprint(fault_mask, dilation=2):
    """Hard-negative map for one volume: map-view footprint of all synthetic faults (any 3-D fault voxel along time,
    strike-slip and en echelon alike), dilated by `dilation` traces. fault_mask (Z, X, Y) -> (X, Y) uint8."""
    return ndi.binary_dilation(np.asarray(fault_mask).any(0), iterations=dilation).astype(np.uint8)
